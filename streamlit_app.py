import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
from pyvis.network import Network

from TRACE import TRACETrainer
from param_parser import parameter_parser


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "data/weibo/weibo_best_3.json"
DEFAULT_CHECKPOINT = ROOT / "checkpoints/weibo_relative_pos.pt"
BASELINE_CHECKPOINT = ROOT / "checkpoints/baseline_original.pt"

HORIZONS = [
    {"key": "8h", "label": "8 ч", "hours": 8, "checkpoint": ROOT / "checkpoints/weibo_8h.pt", "size_field": "activated_size_8h"},
    {"key": "16h", "label": "16 ч", "hours": 16, "checkpoint": ROOT / "checkpoints/weibo_16h.pt", "size_field": "activated_size_16h"},
    {"key": "24h", "label": "24 ч", "hours": 24, "checkpoint": ROOT / "checkpoints/weibo_relative_pos.pt", "size_field": "activated_size_24h"},
]

EXAMPLE_MANUAL_JSON = {
    "nodes": ["1027503", "6451355", "969330", "1482426", "1558958"],
    "edges": [
        ["1027503", "6451355"],
        ["1027503", "969330"],
        ["1027503", "1482426"],
        ["1027503", "1558958"],
    ],
    "node_timestamps": {
        "1027503": 0,
        "6451355": 30,
        "969330": 60,
        "1482426": 120,
        "1558958": 600,
    },
}


def validate_manual_sample(sample):
    """Validate a manually entered cascade JSON.

    Returns (sample, None) on success, (None, error_message) on failure.
    """
    if not isinstance(sample, dict):
        return None, "JSON должен быть объектом (`{...}`)."
    nodes = sample.get("nodes")
    edges = sample.get("edges")
    if not isinstance(nodes, list) or len(nodes) < 2:
        return None, "Поле `nodes` обязательно — список из ≥ 2 идентификаторов узлов."
    if not isinstance(edges, list) or len(edges) < 1:
        return None, "Поле `edges` обязательно — список из ≥ 1 ребра вида `[src, dst]`."
    node_ids = [str(n) for n in nodes]
    node_set = set(node_ids)
    if len(node_set) != len(node_ids):
        return None, "В `nodes` есть повторяющиеся идентификаторы."
    for i, edge in enumerate(edges):
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            return None, f"Ребро #{i} должно быть парой `[src, dst]`."
        u, v = str(edge[0]), str(edge[1])
        if u not in node_set:
            return None, f"Ребро #{i}: узел `{u}` отсутствует в `nodes`."
        if v not in node_set:
            return None, f"Ребро #{i}: узел `{v}` отсутствует в `nodes`."
    timestamps = sample.get("node_timestamps")
    if timestamps is not None:
        if not isinstance(timestamps, dict):
            return None, "Поле `node_timestamps` должно быть словарём `{node_id: секунд_от_начала}`."
        for node_id in node_ids:
            if node_id not in timestamps:
                return None, f"В `node_timestamps` отсутствует ключ `{node_id}`."
            try:
                float(timestamps[node_id])
            except (TypeError, ValueError):
                return None, f"`node_timestamps[{node_id}]` должно быть числом."
    return sample, None


def minimal_template_from(sample: dict) -> dict:
    """Reduce a dataset sample to the manual-input form: drop derivable features
    (nodes_embedding, in/out degree) but keep ground-truth sizes and observation
    metadata so the user sees real comparisons in the result tab.
    """
    template = {
        "nodes": list(sample.get("nodes", [])),
        "edges": [list(e) for e in sample.get("edges", [])],
        "node_timestamps": dict(sample.get("node_timestamps", {})),
    }
    for key in (
        "observed_nodes",
        "window_seconds",
        "activated_size",
        "activated_size_8h",
        "activated_size_16h",
        "activated_size_24h",
    ):
        if key in sample:
            template[key] = sample[key]
    return template


def get_default_args():
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0]]
        return parameter_parser()
    finally:
        sys.argv = old_argv


def build_args(checkpoint_path: str, dataset_path: str):
    defaults = vars(get_default_args())
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    # Parameters that were added after early checkpoints were trained.
    # If the checkpoint doesn't store them, use the safe "off" value so that
    # the model architecture matches the saved weights.
    NEW_PARAM_DEFAULTS = {
        "cascade_feature_dim": 0,
        "use_degree_features": False,
    }
    merged = dict(defaults)
    for key, safe_val in NEW_PARAM_DEFAULTS.items():
        if key not in checkpoint_args:
            merged[key] = safe_val
    merged.update(checkpoint_args)
    merged["graph_file_path"] = dataset_path
    merged["load_checkpoint_path"] = checkpoint_path
    merged["mode"] = "predict"
    merged["predict_examples"] = 0
    merged["force_cpu"] = True
    merged["require_cuda"] = False
    merged["save_checkpoint_path"] = ""
    merged["predict_output_path"] = ""
    return SimpleNamespace(**merged)


@st.cache_resource(show_spinner=False)
def load_trainer(checkpoint_path: str, dataset_path: str):
    args = build_args(checkpoint_path, dataset_path)
    return TRACETrainer(args)


@st.cache_data(show_spinner=False)
def load_dataset(dataset_path: str):
    with open(dataset_path, "r", encoding="utf-8") as fin:
        return json.load(fin)


def ensure_inference_fields(sample: dict):
    prepared = dict(sample)
    prepared.setdefault("activated_size", 0)
    prepared.setdefault("observed_nodes", len(prepared.get("nodes", [])))
    prepared.setdefault("window_seconds", 3600.0)
    if "node_timestamps" not in prepared:
        prepared["node_timestamps"] = {
            str(node_id): float(idx) for idx, node_id in enumerate(prepared.get("nodes", []))
        }
    return prepared


def predict_one(trainer: TRACETrainer, sample: dict, model=None):
    prepared = ensure_inference_fields(sample)
    m = model or trainer.model
    m.eval()
    with torch.no_grad():
        input_data, target = trainer.create_input_data(prepared, augment=False)
        output = m.forward_batch([input_data])
        pred_log = float(output[0].item())
    return {
        "pred_log": pred_log,
        "pred_size": max((2 ** pred_log) - 1.0, 0.0),
        "true_size": float(target.item()) if "activated_size" in prepared else None,
    }


def make_sample_options(dataset):
    options = []
    for idx, sample in enumerate(dataset):
        observed = int(sample.get("observed_nodes", len(sample.get("nodes", []))))
        target = int(sample.get("activated_size", 0))
        label = f"#{idx} | observed={observed} | target={target}"
        options.append((label, idx))
    return options


def _node_color(delta: float, is_root: bool) -> str:
    """Soft pastel gradient: blue (early) → amber (late). Root highlighted in emerald."""
    if is_root:
        return "#10b981"
    r = int(99 + (255 - 99) * delta)
    g = int(132 + (178 - 132) * delta)
    b = int(200 + (102 - 200) * delta)
    return f"rgb({r},{g},{b})"


def render_cascade_graph(sample: dict, height: int = 360):
    """Interactive pyvis graph of the cascade — light theme, pastel palette."""
    nodes = sample.get("nodes", [])
    edges = sample.get("edges", [])
    timestamps = sample.get("node_timestamps", {})

    if not nodes:
        st.info("Нет узлов для визуализации.")
        return

    ts_values = {}
    for node_id in nodes:
        key = str(node_id)
        if key in timestamps:
            ts_values[key] = float(timestamps[key])

    base_time = min(ts_values.values()) if ts_values else 0.0
    max_delta = max((v - base_time for v in ts_values.values()), default=1.0) or 1.0

    unique_edges = []
    seen_edges = set()
    for u, v in edges:
        edge_key = (str(u), str(v))
        if edge_key not in seen_edges:
            seen_edges.add(edge_key)
            unique_edges.append(edge_key)

    net = Network(
        height=f"{height}px",
        width="100%",
        directed=True,
        bgcolor="#f8fafc",
        font_color="#1f2937",
    )
    net.barnes_hut(gravity=-1800, central_gravity=0.25, spring_length=110)

    for node_id in nodes:
        key = str(node_id)
        delta = (ts_values.get(key, base_time) - base_time) / max_delta
        is_root = (key in ts_values and delta == 0.0)
        color = _node_color(delta, is_root)

        short_label = key[-5:]
        title = f"Node {key}"
        if key in ts_values:
            title += f"\nTime: +{ts_values[key] - base_time:.0f}s"

        net.add_node(
            key,
            label=short_label,
            title=title,
            color=color,
            size=20 if is_root else 11,
            borderWidth=2 if is_root else 1,
        )

    for u, v in unique_edges:
        net.add_edge(u, v, color="#cbd5e1", arrows="to")

    with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w") as f:
        net.save_graph(f.name)
        f.seek(0)
    html_content = Path(f.name).read_text()
    components.html(html_content, height=height + 16, scrolling=False)


def render_manual_input(dataset):
    """Render the manual JSON input UI. Returns a validated cascade dict or None."""
    if "manual_json" not in st.session_state:
        st.session_state["manual_json"] = json.dumps(EXAMPLE_MANUAL_JSON, ensure_ascii=False, indent=2)

    with st.expander("Формат JSON", expanded=False):
        st.markdown(
            "**Обязательные поля**\n\n"
            "- `nodes` — список ID узлов (≥ 2) в порядке появления в каскаде.\n"
            "- `edges` — список рёбер вида `[parent_id, child_id]`. Все ID должны присутствовать в `nodes`.\n\n"
            "**Опциональные поля**\n\n"
            "- `node_timestamps` — словарь `{node_id: секунд_от_начала}`. "
            "Если опущен, времена приравниваются к индексам узлов.\n"
            "- `observed_nodes`, `window_seconds` — параметры наблюдения. "
            "По умолчанию: `len(nodes)` и 3600.\n"
            "- `activated_size`, `activated_size_8h`, `activated_size_16h`, `activated_size_24h` — "
            "истинные размеры каскада для отображения сравнения с прогнозом (если известны)."
        )

    options = make_sample_options(dataset)

    def _load_template():
        idx = st.session_state.get("template_idx", 0)
        st.session_state["manual_json"] = json.dumps(
            minimal_template_from(dataset[idx]), ensure_ascii=False, indent=2,
        )

    def _load_minimal():
        st.session_state["manual_json"] = json.dumps(
            EXAMPLE_MANUAL_JSON, ensure_ascii=False, indent=2,
        )

    col_select, col_btn_template, col_btn_minimal = st.columns([3, 1.2, 1])
    col_select.selectbox(
        "Шаблон из готовых примеров",
        list(range(len(options))),
        format_func=lambda i: options[i][0],
        key="template_idx",
    )
    col_btn_template.button(
        "Загрузить как шаблон", on_click=_load_template, use_container_width=True,
    )
    col_btn_minimal.button(
        "Минимальный", on_click=_load_minimal, use_container_width=True,
    )

    raw = st.text_area("JSON каскада", height=420, key="manual_json")

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        st.error(f"Некорректный JSON: {exc.msg} (строка {exc.lineno}, колонка {exc.colno})")
        return None

    sample, error = validate_manual_sample(parsed)
    if error:
        st.error(error)
        return None

    st.success(f"JSON принят: узлов {len(sample['nodes'])}, рёбер {len(sample['edges'])}.")
    return sample


def render_input_tab(dataset):
    """Tab 1: data selection / JSON entry + cascade graph preview.

    Stores the validated sample in session_state['sample'] so Tab 2 can read it.
    """
    col_input, col_graph = st.columns([0.95, 1.05], gap="large")

    with col_input:
        st.markdown("#### Источник данных")
        input_mode = st.radio(
            "input_mode",
            ["Загрузить каскад", "Ручной ввод в формате JSON"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if input_mode == "Загрузить каскад":
            options = make_sample_options(dataset)
            selected_label = st.selectbox(
                "Каскад", [label for label, _ in options], index=0,
            )
            selected_idx = dict(options)[selected_label]
            sample = dataset[selected_idx]
        else:
            sample = render_manual_input(dataset)

    if sample is None:
        st.session_state["sample"] = None
        with col_graph:
            st.info("Граф появится после ввода корректного JSON.")
        return

    st.session_state["sample"] = sample

    with col_input:
        st.markdown("#### Сводка каскада")
        m1, m2 = st.columns(2)
        m1.metric("Узлов наблюдается", len(sample.get("nodes", [])))
        m2.metric("Рёбер", len(sample.get("edges", [])))

        true_24h_raw = sample.get("activated_size_24h", sample.get("activated_size"))
        true_24h = float(true_24h_raw) if true_24h_raw not in (None, 0) else None
        m3, m4 = st.columns(2)
        m3.metric("Истинный размер 24ч", f"{int(true_24h)}" if true_24h is not None else "—")
        m4.metric("Окно наблюдения, с", int(sample.get("window_seconds", 3600)))

    with col_graph:
        st.markdown("#### Граф каскада")
     #   st.caption(
     #       "Цвет узла — момент его появления (синий → амбер). "
    #        "Зелёный узел — корень каскада."
     #   )
        render_cascade_graph(sample, height=380)


def render_results_tab(horizon_trainers, baseline_trainer):
    """Tab 2: hero metrics + growth chart + per-horizon detail."""
    sample = st.session_state.get("sample")
    if sample is None:
        st.info("Сначала выберите или введите каскад в табе **1. Входные данные** ↑")
        return

    obs_nodes = int(sample.get("observed_nodes", len(sample.get("nodes", []))))

    result_24h = predict_one(horizon_trainers["24h"], sample)
    baseline_24h = predict_one(baseline_trainer, sample)

    true_24h_raw = sample.get("activated_size_24h", sample.get("activated_size"))
    true_24h = float(true_24h_raw) if true_24h_raw not in (None, 0) else None

    st.markdown(f"#### Прогноз для каскада с {len(sample.get('nodes', []))} наблюдаемыми узлами")

    has_err = true_24h is not None and true_24h > 0
    hero = st.columns(4 if has_err else 3)
    hero[0].metric(
        "TRACE · 24 ч",
        f"{result_24h['pred_size']:.0f}",
        help="Прогноз итогового размера каскада через 24 часа от начала.",
    )
    hero[1].metric(
        "Базовая модель",
        f"{baseline_24h['pred_size']:.0f}",
        help="Контрольная конфигурация без temporal/cascade-фичей.",
    )
    hero[2].metric(
        "Истинный размер",
        f"{true_24h:.0f}" if true_24h is not None else "—",
    )
    if has_err:
        err = abs(result_24h["pred_size"] - true_24h) / true_24h
        hero[3].metric("Относительная ошибка", f"{err:.1%}")

    st.divider()

    st.markdown("#### Динамика роста каскада")

    horizon_truth = []
    horizon_preds = []
    for h in HORIZONS:
        raw = sample.get(h["size_field"], sample.get("activated_size"))
        horizon_truth.append(float(raw) if raw not in (None, 0) else None)
        horizon_preds.append(predict_one(horizon_trainers[h["key"]], sample)["pred_size"])
    has_truth = any(v is not None for v in horizon_truth)

    chart_data = {
        "Время (ч)": [2] + [h["hours"] for h in HORIZONS],
        "ВКаГНС": [obs_nodes] + horizon_preds,
    }
    if has_truth:
        chart_data["Истинный"] = [obs_nodes] + [
            v if v is not None else float("nan") for v in horizon_truth
        ]

    df = pd.DataFrame(chart_data)
    y_cols = ["ВКаГНС"] + (["Истинный"] if has_truth else [])
    melted = df.melt("Время (ч)", value_vars=y_cols, var_name="Модель", value_name="Размер")
    grid_axis = alt.Axis(grid=True, gridOpacity=0.25, gridColor="#94a3b8", gridDash=[2, 3])
    chart = (
        alt.Chart(melted)
        .mark_line(point=True)
        .encode(
            x=alt.X("Время (ч):Q", axis=grid_axis),
            y=alt.Y("Размер:Q", axis=grid_axis),
            color=alt.Color("Модель:N", legend=alt.Legend(title=None, orient="top")),
        )
        .properties(height=320)
    )
    st.altair_chart(chart, use_container_width=True)

    detail_rows = []
    for h, true_size, pred in zip(HORIZONS, horizon_truth, horizon_preds):
        row = {"Горизонт": h["label"], "ВКаГНС": f"{pred:.1f}"}
        if true_size is not None:
            err = abs(pred - true_size) / true_size if true_size > 0 else None
            row["Истинный"] = f"{true_size:.0f}"
            row["Ошибка"] = f"{err:.1%}" if err is not None else "—"
        detail_rows.append(row)
    st.dataframe(detail_rows, use_container_width=True, hide_index=True)

    predictions = {f"trace_{h['key']}": round(pred, 2) for h, pred in zip(HORIZONS, horizon_preds)}
    predictions["baseline_24h"] = round(baseline_24h["pred_size"], 2)

    ground_truth = {f"size_{h['key']}": v for h, v in zip(HORIZONS, horizon_truth)}

    errors = {}
    for h, true_size, pred in zip(HORIZONS, horizon_truth, horizon_preds):
        if true_size is not None and true_size > 0:
            errors[f"trace_{h['key']}_relative_error"] = round(abs(pred - true_size) / true_size, 4)
    if true_24h is not None and true_24h > 0:
        errors["baseline_24h_relative_error"] = round(
            abs(baseline_24h["pred_size"] - true_24h) / true_24h, 4,
        )

    export_payload = {
        "cascade": {
            "observed_nodes": obs_nodes,
            "nodes_count": len(sample.get("nodes", [])),
            "edges_count": len(sample.get("edges", [])),
            "window_seconds": float(sample.get("window_seconds", 3600)),
        },
        "predictions": predictions,
        "ground_truth": ground_truth,
    }
    if errors:
        export_payload["errors"] = errors

    _, col_dl = st.columns([4, 1])
    col_dl.download_button(
        "Скачать JSON",
        data=json.dumps(export_payload, ensure_ascii=False, indent=2),
        file_name=f"forecast_obs{obs_nodes}.json",
        mime="application/json",
        use_container_width=True,
    )


def render_sidebar(dataset):
    """Sidebar: persistent context shown on both tabs."""
    with st.sidebar:
        sample = st.session_state.get("sample")
        if sample is not None:
            st.markdown("**Текущий каскад**")
            st.metric("Узлов", len(sample.get("nodes", [])))
            st.metric("Рёбер", len(sample.get("edges", [])))
            true_24h_raw = sample.get("activated_size_24h", sample.get("activated_size"))
            if true_24h_raw not in (None, 0):
                st.metric("Истинный размер 24ч", int(true_24h_raw))
        else:
            st.info("Выберите каскад в табе «1. Входные данные».")

        st.divider()
        st.caption(f"Датасет: {len(dataset)} тестовых каскадов")
        st.caption("Чекпоинты: 8h / 16h / 24h + оригинал")


def main():
    st.set_page_config(
        page_title="TRACE Demo",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    dataset_path = str(DEFAULT_DATASET)
    baseline_path = str(BASELINE_CHECKPOINT)

    baseline_trainer = load_trainer(baseline_path, dataset_path)
    horizon_trainers = {}
    for h in HORIZONS:
        horizon_trainers[h["key"]] = load_trainer(str(h["checkpoint"]), dataset_path)
    dataset = load_dataset(dataset_path)

    st.title("TRACE")

    render_sidebar(dataset)

    tab_input, tab_results = st.tabs(
        ["1. Входные данные", "2. Результат прогноза"]
    )

    with tab_input:
        render_input_tab(dataset)

    with tab_results:
        render_results_tab(horizon_trainers, baseline_trainer)



if __name__ == "__main__":
    main()
