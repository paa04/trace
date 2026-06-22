# TRACE
Temporal cascade forecasting model for the Weibo dataset.

# Dataset
The repository contains compact processed examples in `data/weibo/`.

Available files:
- `weibo_best_3.json`
- `weibo_best_20.json`

Large raw and expanded datasets are intentionally excluded from git.

# Preparation
Convert CasFlow Weibo `dataset.txt` into TRACE JSON:

```bash
python prepare_weibo_temporal.py \
  --input ./data/weibo/dataset.txt \
  --output ./data/weibo/weibo_temporal.json \
  --observation-seconds 7200 \
  --prediction-seconds 86400 \
  --min-cascade-size 10
```

# Training
```bash
python main.py \
  --graph-file-path ./data/weibo/weibo_best_20.json \
  --mode train
```

# Prediction
```bash
python main.py \
  --graph-file-path ./data/weibo/weibo_best_3.json \
  --mode predict \
  --load-checkpoint-path ./checkpoints/weibo_relative_pos.pt
```
