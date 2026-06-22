# encoding: utf-8

import copy
import json
import math
import os
import time

import networkx as nx
import numpy as np
import scipy.stats as sci
import torch

from layers import (
    PositionalGCN, PositionalGAT, MultiHeadAttention, PredictionHead, FusionGate,
)
from utils import deterministic_embedding


class TRACE(torch.nn.Module):
    def __init__(self, args):
        super(TRACE, self).__init__()
        self.args = args
        self.number_of_features = self.args.number_of_features
        self.number_of_nodes = self.args.number_of_nodes
        self.conditioning_feature_dim = self.args.conditioning_feature_dim
        self.cascade_feature_dim = self.args.cascade_feature_dim
        self.degree_feature_dim = 1 if self.args.use_degree_features else 0
        self.base_feature_dim = self.args.user_embedding_dim + self.degree_feature_dim + self.args.time_embedding_dim + self.conditioning_feature_dim + self.cascade_feature_dim
        self.community_feature_dim = self.args.community_feature_dim
        self.community_id_embedding_dim = self.args.community_id_embedding_dim
        self.context_feature_dim = self.community_feature_dim + self.community_id_embedding_dim
        self.model_input_dim = self.base_feature_dim + self.context_feature_dim
        self._setup_layers()

    def _setup_GCN_layers(self):
        self.gcn = PositionalGCN(
            in_channels=self.model_input_dim + self.args.location_embedding_dim,
            out_channels=self.args.gcn_out_channel,
            location_embedding_dim=self.args.location_embedding_dim,
            filters_1=self.args.gcn_filters_1,
            filters_2=self.args.gcn_filters_2,
            dropout=self.args.gcn_dropout,
        )

    def _setup_GAT_layers(self):
        self.gat = PositionalGAT(
            in_channels=self.model_input_dim + self.args.location_embedding_dim,
            out_channels=self.args.gcn_out_channel,
            n_heads=self.args.gat_n_heads,
            location_embedding_dim=self.args.location_embedding_dim,
            filters_1=self.args.gcn_filters_1,
            filters_2=self.args.gcn_filters_2,
            dropout=self.args.gcn_dropout,
        )

    def _setup_community_layers(self):
        if self.community_id_embedding_dim > 0:
            self.community_id_embedding = torch.nn.Embedding(
                num_embeddings=self.args.num_communities + 1,
                embedding_dim=self.community_id_embedding_dim,
            )
            torch.nn.init.normal_(self.community_id_embedding.weight, mean=0.0, std=0.02)
        else:
            self.community_id_embedding = None

        if self.context_feature_dim > 0:
            self.community_gate = torch.nn.Sequential(
                torch.nn.Linear(self.base_feature_dim + self.context_feature_dim, self.context_feature_dim),
                torch.nn.Sigmoid(),
            )
            self.context_scale_logit = torch.nn.Parameter(torch.tensor(-4.0))
            self.input_norm = torch.nn.LayerNorm(self.model_input_dim)
        else:
            self.community_gate = None
            self.context_scale_logit = None
            self.input_norm = None

    def _setup_time_encoder_layers(self):
        if self.args.time_embedding_dim > 0 and self.args.time_encoder == "learnable":
            self.time_encoder = torch.nn.Sequential(
                torch.nn.Linear(1, self.args.time_encoder_hidden_dim),
                torch.nn.SiLU(),
                torch.nn.Linear(self.args.time_encoder_hidden_dim, self.args.time_embedding_dim),
            )
        else:
            self.time_encoder = None

    def _setup_location_encoder_layers(self):
        if self.args.location_embedding_dim > 0 and self.args.location_encoder == "learnable":
            self.location_encoder = torch.nn.Embedding(
                num_embeddings=self.number_of_nodes,
                embedding_dim=self.args.location_embedding_dim,
            )
            torch.nn.init.normal_(self.location_encoder.weight, mean=0.0, std=0.02)
        elif self.args.location_embedding_dim > 0 and self.args.location_encoder == "relative":
            # MLP that maps normalized position [0,1] → location_embedding_dim.
            # Works for any number of nodes without retraining.
            dim = self.args.location_embedding_dim
            self.location_encoder = torch.nn.Sequential(
                torch.nn.Linear(1, dim),
                torch.nn.LayerNorm(dim),
                torch.nn.GELU(),
                torch.nn.Linear(dim, dim),
                torch.nn.LayerNorm(dim),
            )
        else:
            self.location_encoder = None

    def _setup_node_seq_encoder_layers(self):
        if self.args.node_seq_encoder == "transformer":
            encoder_layer = torch.nn.TransformerEncoderLayer(
                d_model=self.args.gcn_out_channel,
                nhead=self.args.att_num_heads,
                dim_feedforward=self.args.transformer_ffn_dim,
                dropout=self.args.attn_dropout,
                batch_first=True,
                norm_first=True,
            )
            self.seq_encoder = torch.nn.TransformerEncoder(
                encoder_layer=encoder_layer,
                num_layers=self.args.transformer_layers,
            )
        elif self.args.node_seq_encoder == "mha":
            self.seq_encoder = MultiHeadAttention(
                num_heads=self.args.att_num_heads,
                dim_in=self.args.gcn_out_channel,
                dim_k=self.args.att_dim_k,
                dim_v=self.args.att_dim_v,
            )
        else:
            self.seq_encoder = None

    def _setup_pooling_layers(self):
        if self.args.pooling == "attn":
            self.pooling_mlp = torch.nn.Sequential(
                torch.nn.Linear(self.args.gcn_out_channel, self.args.pooling_hidden_dim),
                torch.nn.Tanh(),
                torch.nn.Linear(self.args.pooling_hidden_dim, 1),
            )
        else:
            self.pooling_mlp = None

    def _setup_prediction_layers(self):
        self.prediction_head = PredictionHead(
            input_dim=self.args.gcn_out_channel,
            hidden_dim=self.args.dens_hiddensize,
            output_dim=self.args.dens_outsize,
            dropout=self.args.dens_dropout,
        )

    def _setup_fusion_layer(self):
        self.fusion = FusionGate()

    def _setup_layers(self):
        self._setup_time_encoder_layers()
        self._setup_location_encoder_layers()
        self._setup_community_layers()
        self._setup_GCN_layers()
        self._setup_GAT_layers()
        self._setup_node_seq_encoder_layers()
        self._setup_pooling_layers()
        self._setup_prediction_layers()
        self._setup_fusion_layer()

    def _encode_time(self, time_values):
        # time_values: [N, 1] normalized non-negative deltas.
        if self.args.time_embedding_dim <= 0:
            return time_values.new_zeros((time_values.size(0), 0))

        if self.args.time_encoder == "learnable":
            return self.time_encoder(time_values)

        # fixed sinusoidal encoding (compatible with previous behavior)
        dim = self.args.time_embedding_dim
        omega = float(self.args.time_omega)
        emb = time_values.new_zeros((time_values.size(0), dim))
        delta = time_values.squeeze(-1)
        for j in range(dim):
            freq = math.pow(omega, (j // 2) / max(dim, 1))
            if j % 2 == 0:
                emb[:, j] = torch.sin(delta * freq)
            else:
                emb[:, j] = torch.cos(delta * freq)
        return emb

    def _build_node_features(self, base_features, community_features, community_ids):
        if self.context_feature_dim == 0:
            return base_features

        context_parts = []
        if self.community_feature_dim > 0:
            context_parts.append(community_features)
        if self.community_id_embedding_dim > 0:
            context_parts.append(self.community_id_embedding(community_ids))

        context_features = torch.cat(context_parts, dim=-1)

        gate_input = torch.cat((base_features, context_features), dim=-1)
        gated_context = self.community_gate(gate_input) * context_features

        context_scale = torch.sigmoid(self.context_scale_logit)
        fused = torch.cat((base_features, context_scale * gated_context), dim=-1)

        return self.input_norm(fused)

    def _encode_location(self, position_ids, location_embedding_fixed):
        if self.args.location_embedding_dim <= 0:
            return location_embedding_fixed.new_zeros((position_ids.size(0), 0))

        if self.args.location_encoder == "learnable":
            return self.location_encoder(position_ids)

        if self.args.location_encoder == "relative":
            max_id = position_ids.max().float().clamp(min=1.0)
            rel_pos = position_ids.float() / max_id  # normalize to [0, 1]
            return self.location_encoder(rel_pos.unsqueeze(-1))

        return location_embedding_fixed

    def _encode_node_sequence(self, node_embeddings, node_mask):
        """Apply sequence encoder (MHA or Transformer) to GCN node embeddings.

        Args:
            node_embeddings: [batch, max_nodes, dim]
            node_mask: [batch, max_nodes] bool — True for real nodes.
        """
        if self.seq_encoder is None:
            return node_embeddings

        if self.args.node_seq_encoder == "transformer":
            padding_mask = ~node_mask  # Transformer expects True for padding
            return self.seq_encoder(node_embeddings, src_key_padding_mask=padding_mask)

        return self.seq_encoder(node_embeddings, mask=node_mask)

    def _pool_nodes(self, node_embeddings, node_mask):
        # node_embeddings: [batch, max_nodes, dim], node_mask: [batch, max_nodes] bool
        mask = node_mask.unsqueeze(-1)

        if self.args.pooling == "attn":
            scores = self.pooling_mlp(node_embeddings).squeeze(-1)
            scores = scores.masked_fill(~node_mask, float("-inf"))
            weights = torch.softmax(scores, dim=1).unsqueeze(-1)
            weights = torch.where(torch.isfinite(weights), weights, torch.zeros_like(weights))
            return torch.sum(weights * node_embeddings, dim=1)

        counts = node_mask.sum(dim=1, keepdim=True).clamp(min=1).to(node_embeddings.dtype)
        return torch.sum(node_embeddings * mask, dim=1) / counts

    def forward(self, data):
        n = data["true_nodes_num"]

        # --- Build node features ---
        user_features = data["user_features"][:n]
        time_emb = self._encode_time(data["time_values"][:n])
        conditioning = data["conditioning_features"][:n]
        cascade_feat = data["cascade_features"][:n]
        base_features = torch.cat((user_features, time_emb, conditioning, cascade_feat), dim=-1)

        community_feat = data["community_features"][:n]
        community_ids = data["community_ids"][:n]
        features = self._build_node_features(base_features, community_feat, community_ids)

        edges = data["edges"]
        undirected_edges = data["undirected_edges"]
        loc_fixed = data["location_embedding"][:n]
        pos_ids = data["position_ids"][:n].to(features.device, non_blocking=True)
        location_emb = self._encode_location(pos_ids, loc_fixed)

        node_mask = torch.ones((1, n), dtype=torch.bool, device=features.device)

        # --- GAT branch (directed graph) → pool → prediction ---
        gat_out = torch.nn.functional.relu(self.gat(edges, features, location_emb))
        gat_out = gat_out[:n].unsqueeze(0)
        gat_pooled = self._pool_nodes(gat_out, node_mask).squeeze(0)

        # --- GCN branch (undirected graph) → seq encoder → pool → prediction ---
        gcn_out = torch.nn.functional.relu(self.gcn(undirected_edges, features, location_emb))
        gcn_out = gcn_out[:n].unsqueeze(0)
        gcn_encoded = self._encode_node_sequence(gcn_out, node_mask)
        gcn_pooled = self._pool_nodes(gcn_encoded, node_mask).squeeze(0)

        # --- Prediction heads + fusion ---
        gat_pred, gcn_pred = self.prediction_head(gat_pooled, gcn_pooled)
        combined = torch.cat((gat_pred, gcn_pred), dim=0)
        prediction, omega_gat, omega_gcn = self.fusion(combined)

        return prediction, omega_gat, omega_gcn, gat_pred, gcn_pred

    def forward_batch(self, data_batch):
        """Batched forward pass: concatenates graphs, runs both branches, then splits."""
        device = next(self.parameters()).device
        node_counts = []
        all_base_features, all_community_feat, all_community_ids, all_location = [], [], [], []
        all_edges, all_undirected_edges = [], []
        offset = 0

        # --- Collect and shift per-sample tensors into one big graph ---
        for data in data_batch:
            n = data["true_nodes_num"]
            node_counts.append(n)

            user_feat = data["user_features"][:n].to(device, non_blocking=True)
            time_emb = self._encode_time(data["time_values"][:n].to(device, non_blocking=True))
            conditioning = data["conditioning_features"][:n].to(device, non_blocking=True)
            cascade_feat = data["cascade_features"][:n].to(device, non_blocking=True)
            base_feat = torch.cat((user_feat, time_emb, conditioning, cascade_feat), dim=-1)

            loc_fixed = data["location_embedding"][:n].to(device, non_blocking=True)
            pos_ids = data["position_ids"][:n].to(device, non_blocking=True)
            loc_emb = self._encode_location(pos_ids, loc_fixed)

            all_base_features.append(base_feat)
            all_community_feat.append(data["community_features"][:n].to(device, non_blocking=True))
            all_community_ids.append(data["community_ids"][:n].to(device, non_blocking=True))
            all_location.append(loc_emb)
            all_edges.append(data["edges"].to(device, non_blocking=True) + offset)
            all_undirected_edges.append(data["undirected_edges"].to(device, non_blocking=True) + offset)
            offset += n

        # --- Concatenate into single tensors ---
        features = self._build_node_features(
            torch.cat(all_base_features), torch.cat(all_community_feat), torch.cat(all_community_ids),
        )
        location = torch.cat(all_location)
        edges = torch.cat(all_edges, dim=1)
        undirected_edges = torch.cat(all_undirected_edges, dim=1)

        # --- Run both graph branches on the big graph ---
        gat_nodes = torch.nn.functional.relu(self.gat(edges, features, location))
        gcn_nodes = torch.nn.functional.relu(self.gcn(undirected_edges, features, location))

        # --- Split back into per-sample, pad to [batch, max_nodes, dim] ---
        max_n = max(node_counts)
        batch_size = len(node_counts)
        gat_padded = gat_nodes.new_zeros((batch_size, max_n, self.args.gcn_out_channel))
        gcn_padded = gcn_nodes.new_zeros((batch_size, max_n, self.args.gcn_out_channel))
        for i, (gat_chunk, gcn_chunk) in enumerate(
            zip(torch.split(gat_nodes, node_counts), torch.split(gcn_nodes, node_counts))
        ):
            gat_padded[i, :gat_chunk.size(0)] = gat_chunk
            gcn_padded[i, :gcn_chunk.size(0)] = gcn_chunk

        counts = torch.tensor(node_counts, device=device, dtype=torch.long).unsqueeze(1).clamp(min=1)
        node_mask = torch.arange(max_n, device=device).unsqueeze(0) < counts

        # --- Pool GAT; encode + pool GCN ---
        gat_pooled = self._pool_nodes(gat_padded, node_mask)
        gcn_encoded = self._encode_node_sequence(gcn_padded, node_mask)
        gcn_pooled = self._pool_nodes(gcn_encoded, node_mask)

        # --- Prediction heads + fusion ---
        gat_pred, gcn_pred = self.prediction_head(gat_pooled, gcn_pooled)
        combined = torch.cat((gat_pred, gcn_pred), dim=1)
        prediction, omega_gat, omega_gcn = self.fusion(combined)
        return prediction, omega_gat, omega_gcn, gat_pred, gcn_pred


class TRACETrainer(torch.nn.Module):
    def __init__(self, args):
        super(TRACETrainer, self).__init__()
        self.args = args
        self.setup_model()

    def setup_model(self):
        self.load_graph_data()
        if self._use_community_context():
            self.build_global_community_cache()
        else:
            self._init_empty_community_cache()

        if self._use_fixed_location_encoding():
            self.location_embedding_cache = self.create_location_embedding(omega=0.001)
        else:
            # Placeholder tensor; learnable encoder ignores fixed location features.
            self.location_embedding_cache = torch.zeros(
                self.number_of_nodes,
                max(int(self.args.location_embedding_dim), 0),
                dtype=torch.float32,
            )
        if self.args.require_cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required (--require-cuda), but torch.cuda.is_available() is False.")
        if self.args.require_cuda and self.args.force_cpu:
            raise RuntimeError("Conflicting flags: --require-cuda and --force-cpu cannot be used together.")

        use_cuda = torch.cuda.is_available() and not self.args.force_cpu
        self.device = torch.device("cuda" if use_cuda else "cpu")

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            print("Using device:", self.device, "| gpu_count:", torch.cuda.device_count(),
                  "| gpu_name:", torch.cuda.get_device_name(0))
        else:
            print("Using device:", self.device)

        self.model = TRACE(self.args).to(self.device)
        if self.args.load_checkpoint_path:
            self.load_checkpoint(self.args.load_checkpoint_path)

    def _use_community_context(self):
        return (int(self.args.community_feature_dim) > 0) or (int(self.args.community_id_embedding_dim) > 0)

    def _init_empty_community_cache(self):
        self.global_node_to_community = {}
        self.global_community_sizes = {}
        self.global_degree_map = {}
        self.global_intra_ratio_map = {}
        self.global_inter_ratio_map = {}
        self.global_max_degree = 1.0
        self.global_max_community_size = 1.0
        self.args.num_communities = 1
        self.unknown_community_id = 0

    def _use_fixed_location_encoding(self):
        return int(self.args.location_embedding_dim) > 0 and self.args.location_encoder == "fixed"

    def load_graph_data(self):
        with open(self.args.graph_file_path, 'r') as f:
            self.graph_data = json.load(f)
        max_nodes_in_data = max((len(sample.get("nodes", [])) for sample in self.graph_data), default=0)
        if max_nodes_in_data > int(self.args.number_of_nodes):
            print(
                "Adjusting number_of_nodes from",
                self.args.number_of_nodes,
                "to dataset max",
                max_nodes_in_data,
            )
            self.args.number_of_nodes = int(max_nodes_in_data)
        self.number_of_nodes = self.args.number_of_nodes
        self.number_of_features = self.args.number_of_features

        N = len(self.graph_data)  # the number of graphs

        self.rng = np.random.default_rng(self.args.seed)
        self.graph_data = [self.graph_data[i] for i in self.rng.permutation(N)]

        train_start, valid_start, test_start = \
            0, int(N * self.args.train_ratio), int(N * (self.args.train_ratio + self.args.valid_ratio))

        self.train_graph_data = self.graph_data[0:valid_start]  # list type [dict,dict,...]
        self.valid_graph_data = self.graph_data[valid_start:test_start]
        self.test_graph_data = self.graph_data[test_start:N]
        self.train_batches, self.valid_batches, self.test_batches = [], [], []

        for i in range(0, len(self.train_graph_data), self.args.batch_size):
            self.train_batches.append(self.train_graph_data[i:i + self.args.batch_size])
        for j in range(0, len(self.valid_graph_data), self.args.batch_size):
            self.valid_batches.append(self.valid_graph_data[j:j + self.args.batch_size])
        for k in range(0, len(self.test_graph_data), self.args.batch_size):
            self.test_batches.append(self.test_graph_data[k:k + self.args.batch_size])

    def build_global_community_cache(self):
        start_time = time.time()
        print("Building global community cache from train split...")
        print("Train cascades for community cache:", len(self.train_graph_data))
        graph = nx.Graph()
        for sample in self.train_graph_data:
            nodes = [str(node_id) for node_id in sample["nodes"]]
            graph.add_nodes_from(nodes)
            graph.add_edges_from((str(u), str(v)) for u, v in sample["edges"])

        print(
            "Community graph stats:",
            "nodes =", graph.number_of_nodes(),
            "edges =", graph.number_of_edges(),
        )

        if graph.number_of_nodes() == 0:
            self.global_node_to_community = {}
            self.global_community_sizes = {}
            self.global_degree_map = {}
            self.global_intra_ratio_map = {}
            self.global_inter_ratio_map = {}
            self.global_max_degree = 1.0
            self.global_max_community_size = 1.0
            self.args.num_communities = 1
            self.unknown_community_id = 0
            print("Community cache skipped: empty graph.")
            return

        if graph.number_of_edges() > 0:
            community_module = nx.algorithms.community
            if hasattr(community_module, "louvain_communities"):
                print("Running louvain_communities...")
                communities = list(community_module.louvain_communities(graph, seed=self.args.seed))
            else:
                print("Running greedy_modularity_communities...")
                communities = list(community_module.greedy_modularity_communities(graph))
            if not communities:
                communities = [set(graph.nodes())]
        else:
            communities = [set(graph.nodes())]

        self.global_node_to_community = {}
        self.global_community_sizes = {}
        for cid, community in enumerate(communities):
            self.global_community_sizes[cid] = len(community)
            for node_key in community:
                self.global_node_to_community[node_key] = cid

        self.unknown_community_id = len(communities)
        self.args.num_communities = len(communities)
        self.global_max_community_size = max(
            self.global_community_sizes.values()) if self.global_community_sizes else 1.0

        self.global_degree_map = dict(graph.degree())
        self.global_max_degree = max(self.global_degree_map.values()) if self.global_degree_map else 1.0
        self.global_intra_ratio_map = {}
        self.global_inter_ratio_map = {}

        for node_key in graph.nodes():
            cid = self.global_node_to_community.get(node_key, self.unknown_community_id)
            degree = self.global_degree_map.get(node_key, 0)
            if degree == 0:
                self.global_intra_ratio_map[node_key] = 0.0
                self.global_inter_ratio_map[node_key] = 0.0
                continue
            intra = 0
            for neighbor in graph.neighbors(node_key):
                if self.global_node_to_community.get(neighbor, self.unknown_community_id) == cid:
                    intra += 1
            inter = degree - intra
            self.global_intra_ratio_map[node_key] = intra / degree
            self.global_inter_ratio_map[node_key] = inter / degree

        print(
            "Community cache ready:",
            "communities =", len(communities),
            "| elapsed_seconds =", round(time.time() - start_time, 2),
        )

    def create_edges(self, data):
        """
        create an Edge matrix
        :param data:
        :return: Edge matrix
        """
        self.nodes_map = [str(nodes_id) for nodes_id in data['nodes']]
        self.nodes_to_idx = {node_id: idx for idx, node_id in enumerate(self.nodes_map)}
        self.true_nodes_num = len(data['nodes'])
        edges = [[self.nodes_to_idx[str(edge[0])], self.nodes_to_idx[str(edge[1])]] for edge in data['edges']]
        undirected_edges = edges + [[self.nodes_to_idx[str(edge[1])], self.nodes_to_idx[str(edge[0])]] for edge in
                                    data['edges']]
        if edges:
            edge_index = torch.LongTensor(edges).t().contiguous()
            undirected_index = torch.LongTensor(undirected_edges).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            undirected_index = torch.zeros((2, 0), dtype=torch.long)
        return edge_index, undirected_index

    def create_location_embedding(self, omega=0.001):
        location_dim = self.args.location_embedding_dim
        location_emb = torch.zeros(self.number_of_nodes, location_dim)
        for i in range(self.number_of_nodes):
            for j in range(location_dim):
                if j % 2 == 0:
                    location_emb[i][j] = math.sin(i * math.pow(omega, j / location_dim))
                else:
                    location_emb[i][j] = math.cos(i * math.pow(omega, (j - 1) / location_dim))
        return location_emb

    def create_target(self, data):
        return torch.tensor([data['activated_size']])

    def create_features(self, data):
        degree_dim = 1 if self.args.use_degree_features else 0
        total_dim = self.args.user_embedding_dim + degree_dim
        features = np.zeros((self.number_of_nodes, total_dim), dtype=np.float32)

        out_degree = {}
        if degree_dim > 0:
            for u, _v in data['edges']:
                key = str(u)
                out_degree[key] = out_degree.get(key, 0) + 1

        emb_dim = int(self.args.user_embedding_dim)
        for nodes_id in data['nodes']:
            node_key = str(nodes_id)
            idx = self.nodes_to_idx[node_key]
            features[idx][:emb_dim] = deterministic_embedding(node_key, emb_dim)
            if degree_dim > 0:
                features[idx][emb_dim] = float(out_degree.get(node_key, 0))
        return torch.FloatTensor(features)

    def create_conditioning_features(self, observed_data, source_data):
        dim = int(self.args.conditioning_feature_dim)
        conditioning = torch.zeros((self.number_of_nodes, max(dim, 0)), dtype=torch.float32)
        if dim <= 0:
            return conditioning

        full_observed_nodes = int(source_data.get("observed_nodes", len(source_data["nodes"])))
        obs_ratio = self.true_nodes_num / max(full_observed_nodes, 1)
        obs_count_ratio = self.true_nodes_num / max(self.args.number_of_nodes, 1)
        window_seconds = float(source_data.get("window_seconds", self.args.window_seconds_ref))
        window_norm = math.log1p(max(window_seconds, 1.0)) / math.log1p(max(self.args.window_seconds_ref, 1.0))
        values = [float(obs_ratio), float(obs_count_ratio), float(window_norm)]

        for node_id in observed_data["nodes"]:
            node_key = str(node_id)
            node_idx = self.nodes_to_idx[node_key]
            for j in range(min(dim, len(values))):
                conditioning[node_idx, j] = values[j]
        return conditioning

    def _truncate_observation(self, data, augment=False):
        if (not augment) or (not self.args.enable_observation_augmentation):
            return data

        nodes = data["nodes"]
        n = len(nodes)
        if n <= 2:
            return data

        min_ratio = min(max(self.args.obs_min_ratio, 0.05), 1.0)
        max_ratio = min(max(self.args.obs_max_ratio, min_ratio), 1.0)
        sampled_ratio = float(self.rng.uniform(min_ratio, max_ratio))
        keep_n = int(round(n * sampled_ratio))
        keep_n = max(2, min(keep_n, n))
        if keep_n >= n:
            return data

        kept_nodes = nodes[:keep_n]
        kept_set = {str(x) for x in kept_nodes}
        filtered_edges = [[u, v] for u, v in data["edges"] if str(u) in kept_set and str(v) in kept_set]
        if len(filtered_edges) < 1:
            return data

        truncated = dict(data)
        truncated["nodes"] = kept_nodes
        truncated["edges"] = filtered_edges
        return truncated

    def create_time_values(self, data):
        timestamp_map = data.get("node_timestamps", {})
        if not timestamp_map:
            timestamp_map = {str(node_id): idx for idx, node_id in enumerate(data["nodes"])}

        ordered_times = []
        for node_id in data["nodes"]:
            key = str(node_id)
            if key in timestamp_map:
                ordered_times.append(float(timestamp_map[key]))
        base_time = min(ordered_times) if ordered_times else 0.0

        time_values = torch.zeros((self.number_of_nodes, 1), dtype=torch.float32)
        scale = max(float(self.args.time_scale), 1e-6)
        for node_id in data["nodes"]:
            key = str(node_id)
            node_idx = self.nodes_to_idx[key]
            t = float(timestamp_map.get(key, base_time))
            delta_t = max(0.0, (t - base_time) / scale)
            time_values[node_idx, 0] = delta_t
        return time_values

    def create_community_features(self, data):
        dim = int(self.args.community_feature_dim)
        features = torch.zeros((self.number_of_nodes, max(dim, 0)), dtype=torch.float32)
        community_ids = torch.full((self.number_of_nodes,), self.unknown_community_id, dtype=torch.long)
        if dim <= 0 and self.args.community_id_embedding_dim <= 0:
            return features, community_ids

        cascade_count_by_community = {}
        for node_id in data["nodes"]:
            node_key = str(node_id)
            cid = self.global_node_to_community.get(node_key, self.unknown_community_id)
            cascade_count_by_community[cid] = cascade_count_by_community.get(cid, 0) + 1

        comm_size_den = math.log1p(max(self.global_max_community_size, 1.0))
        degree_den = max(self.global_max_degree, 1.0)
        for node_id in data["nodes"]:
            node_key = str(node_id)
            node_idx = self.nodes_to_idx[node_key]
            cid = self.global_node_to_community.get(node_key, self.unknown_community_id)
            community_ids[node_idx] = cid
            if dim <= 0:
                continue

            comm_size = self.global_community_sizes.get(cid, 1)
            comm_coverage = cascade_count_by_community.get(cid, 0) / max(comm_size, 1)
            degree_norm = self.global_degree_map.get(node_key, 0) / degree_den
            intra_ratio = self.global_intra_ratio_map.get(node_key, 0.0)
            inter_ratio = self.global_inter_ratio_map.get(node_key, 0.0)
            known_flag = 0.0 if cid == self.unknown_community_id else 1.0
            base_feature_values = [
                math.log1p(comm_size) / comm_size_den,
                degree_norm,
                intra_ratio,
                inter_ratio,
                comm_coverage,
                known_flag,
            ]
            for j in range(min(dim, len(base_feature_values))):
                features[node_idx, j] = base_feature_values[j]
        return features, community_ids

    def create_cascade_features(self, data):
        dim = int(self.args.cascade_feature_dim)
        features = torch.zeros((self.number_of_nodes, max(dim, 0)), dtype=torch.float32)
        if dim <= 0:
            return features

        n_nodes = len(data["nodes"])
        edges = data.get("edges", [])
        n_edges = len(edges)

        # Degree computation
        degree_map = {}
        for u, v in edges:
            su, sv = str(u), str(v)
            degree_map[su] = degree_map.get(su, 0) + 1
            degree_map[sv] = degree_map.get(sv, 0) + 1

        degrees = [degree_map.get(str(n), 0) for n in data["nodes"]]
        max_degree = max(degrees) if degrees else 0
        mean_degree = sum(degrees) / max(len(degrees), 1)
        leaf_count = sum(1 for d in degrees if d <= 1)

        # Structural features
        max_possible = n_nodes * (n_nodes - 1) / 2 if n_nodes > 1 else 1.0
        values = [
            n_edges / max_possible,                                          # edge density
            mean_degree / max(n_nodes, 1),                                   # mean degree norm
            max_degree / max(n_nodes, 1),                                    # max degree norm
            leaf_count / max(n_nodes, 1),                                    # leaf ratio
            math.log1p(n_nodes) / math.log1p(self.args.number_of_nodes),    # log node count norm
        ]

        # Temporal features (if timestamps available)
        timestamp_map = data.get("node_timestamps", {})
        if timestamp_map and len(timestamp_map) > 1:
            sorted_times = sorted(float(timestamp_map[str(n)]) for n in data["nodes"] if str(n) in timestamp_map)
            if len(sorted_times) > 1:
                inter_arrivals = [sorted_times[i + 1] - sorted_times[i] for i in range(len(sorted_times) - 1)]
                mean_iat = sum(inter_arrivals) / len(inter_arrivals)
                std_iat = (sum((x - mean_iat) ** 2 for x in inter_arrivals) / len(inter_arrivals)) ** 0.5
                scale = max(float(self.args.time_scale), 1e-6)
                values.append(math.log1p(mean_iat) / math.log1p(scale))      # mean inter-arrival
                values.append(math.log1p(std_iat) / math.log1p(scale))        # std inter-arrival
            else:
                values.extend([0.0, 0.0])
        else:
            values.extend([0.0, 0.0])

        # Broadcast graph-level features to all nodes
        for node_id in data["nodes"]:
            node_idx = self.nodes_to_idx[str(node_id)]
            for j in range(min(dim, len(values))):
                features[node_idx, j] = values[j]
        return features

    def create_input_data(self, data, augment=False):
        """
        :param data: one data in the train/valid/test graph data
        :return: to_pass_forward: Data dictionary
        """
        to_pass_forward = dict()
        source_data = data
        observed_data = self._truncate_observation(source_data, augment=augment)
        activated_size = self.create_target(source_data)
        edges, undirected_edges = self.create_edges(observed_data)
        user_features = self.create_features(observed_data)
        time_values = self.create_time_values(observed_data)
        conditioning_features = self.create_conditioning_features(observed_data, source_data)
        cascade_features = self.create_cascade_features(observed_data)
        community_features, community_ids = self.create_community_features(observed_data)
        location_embedding = self.location_embedding_cache
        position_ids = torch.arange(self.number_of_nodes, dtype=torch.long)
        to_pass_forward["edges"] = edges
        to_pass_forward["undirected_edges"] = undirected_edges
        to_pass_forward["user_features"] = user_features
        to_pass_forward["time_values"] = time_values
        to_pass_forward["conditioning_features"] = conditioning_features
        to_pass_forward["cascade_features"] = cascade_features
        to_pass_forward["community_features"] = community_features
        to_pass_forward["community_ids"] = community_ids
        to_pass_forward["true_nodes_num"] = self.true_nodes_num
        to_pass_forward['location_embedding'] = location_embedding
        to_pass_forward["position_ids"] = position_ids

        return to_pass_forward, activated_size

    def create_forward_data(self, data_batches, augment=False):
        data_x, data_y = [], []
        for data_batch in data_batches:
            data_x_tmp, data_y_tmp = [], []
            for each_data in data_batch:
                input_data, target = self.create_input_data(each_data, augment=augment)
                data_x_tmp.append(input_data)
                data_y_tmp.append(target)
            data_x.append(data_x_tmp)
            data_y.append(data_y_tmp)
        return data_x, data_y

    def fit(self):
        print('\nLoading data.\n')
        self.model.train()

        valid_data_x, valid_data_y = self.create_forward_data(self.valid_batches)
        test_data_x, test_data_y = self.create_forward_data(self.test_batches)
        static_train_data = None

        if not self.args.enable_observation_augmentation:
            static_train_data = self.create_forward_data(self.train_batches, augment=False)
        optimizer = torch.optim.Adam(self.model.parameters(),
                                     lr=self.args.learning_rate,
                                     weight_decay=self.args.weight_decay)

        scaler = torch.amp.GradScaler(device="cuda", enabled=self.device.type == "cuda")

        patience = int(self.args.early_stopping_patience)

        if self.args.lr_scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.args.epochs, eta_min=self.args.lr_min)
        elif self.args.lr_scheduler == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=max(patience // 2, 1), min_lr=self.args.lr_min)
        else:
            scheduler = None

        time_start = time.time()
        min_delta = float(self.args.early_stopping_min_delta)
        best_valid_loss = float("inf")
        best_test_loss = None
        best_epoch = None
        best_state_dict = None
        checks_without_improvement = 0
        last_state_dict = None

        print('\nTraining started.\n')

        for epoch in range(self.args.epochs):
            losses = 0.
            average_loss = 0.

            if self.args.enable_observation_augmentation:
                train_data_x, train_data_y = self.create_forward_data(self.train_batches, augment=True)
            else:
                train_data_x, train_data_y = static_train_data

            for step, (train_x_batch, train_y_batch) in enumerate(zip(train_data_x, train_data_y)):
                optimizer.zero_grad()
                target_tensor = torch.cat([torch.log2(train_y.float() + 1) for train_y in train_y_batch], dim=0).to(
                    self.device, non_blocking=True)

                with torch.amp.autocast(device_type="cuda", enabled=self.device.type == "cuda"):
                    prediction = self.model.forward_batch(train_x_batch)
                    gat_pred = prediction[3].float().view(-1)
                    gcn_pred = prediction[4].float().view(-1)
                    omega = torch.softmax(self.model.fusion.omega_logits, dim=0)
                    omega_gat, omega_gcn = omega[0], omega[1]
                    gat_loss = torch.nn.functional.mse_loss(target_tensor, gat_pred)
                    gcn_loss = torch.nn.functional.mse_loss(target_tensor, gcn_pred)
                    loss = omega_gat * gat_loss + omega_gcn * gcn_loss

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
                losses = losses + loss.item()
                average_loss = losses / (step + 1)

            # LR scheduler step
            if scheduler is not None and self.args.lr_scheduler == "cosine":
                scheduler.step()

            current_lr = optimizer.param_groups[0]['lr']
            print('TRACE train MSLE loss in ', epoch + 1, ' epoch = ', average_loss, ' | lr =', f'{current_lr:.6f}')
            time_now = time.time()
            print('the rest of running time about:',
                  (((time_now - time_start) / (epoch + 1)) * (self.args.epochs - epoch)) / 60, ' minutes')
            print('\n')

            if (epoch + 1) % self.args.check_point == 0:
                print('epoch ', epoch + 1, ' evaluating.')
                valid_loss = self.evaluation(valid_data_x, valid_data_y)
                test_loss = self.test(test_data_x, test_data_y)
                improvement = best_valid_loss - valid_loss
                if improvement > min_delta:
                    best_valid_loss = valid_loss
                    best_test_loss = test_loss
                    best_epoch = epoch + 1
                    best_state_dict = copy.deepcopy(self.model.state_dict())
                    checks_without_improvement = 0
                    print('new best checkpoint at epoch', best_epoch,
                          '| valid_msle =', best_valid_loss,
                          '| test_msle =', best_test_loss)
                else:
                    checks_without_improvement += 1
                    print('no validation improvement at epoch', epoch + 1,
                          '| best_epoch =', best_epoch,
                          '| best_valid_msle =', best_valid_loss,
                          '| checks_without_improvement =', checks_without_improvement)

                if scheduler is not None and self.args.lr_scheduler == "plateau":
                    scheduler.step(valid_loss)

                if patience >= 0 and checks_without_improvement >= patience:
                    print('early stopping triggered at epoch', epoch + 1,
                          '| patience =', patience,
                          '| best_epoch =', best_epoch)
                    self.model.train()
                    break
                self.model.train()

        should_run_final_eval = best_epoch is None
        if should_run_final_eval:
            print('running final evaluation because no checkpoint evaluation was executed during training.')
            valid_loss = self.evaluation(valid_data_x, valid_data_y)
            test_loss = self.test(test_data_x, test_data_y)
            best_valid_loss = valid_loss
            best_test_loss = test_loss
            best_epoch = self.args.epochs
            best_state_dict = copy.deepcopy(self.model.state_dict())

        last_state_dict = copy.deepcopy(self.model.state_dict())

        if self.args.save_last_checkpoint_path and last_state_dict is not None:
            self.model.load_state_dict(last_state_dict)
            self.save_checkpoint(self.args.save_last_checkpoint_path, default_filename="last.pt")

        if best_state_dict is not None:
            self.model.load_state_dict(best_state_dict)
            print('restored best model from epoch', best_epoch,
                  '| valid_msle =', best_valid_loss,
                  '| test_msle =', best_test_loss)

        if self.args.save_checkpoint_path:
            self.save_checkpoint(self.args.save_checkpoint_path, default_filename="best.pt")

    def evaluation(self, valid_x_batches, valid_y_batches):
        self.model.eval()
        total_se = 0.0
        total_n = 0

        with torch.no_grad():
            for step, (valid_x_batch, valid_y_batch) in enumerate(zip(valid_x_batches, valid_y_batches)):
                target_tensor = torch.cat([torch.log2(valid_y.float() + 1) for valid_y in valid_y_batch], dim=0).to(
                    self.device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", enabled=self.device.type == "cuda"):
                    prediction = self.model.forward_batch(valid_x_batch)
                    prediction_tensor = prediction[0].float().view(-1)
                total_se += ((target_tensor - prediction_tensor) ** 2).sum().item()
                total_n += target_tensor.numel()

        average_loss = total_se / max(total_n, 1)
        print('#####TRACE valid MSLE loss in this epoch = ', average_loss)
        print('\n')
        return average_loss

    def test(self, test_x_batches, test_y_batches):
        print("\n\nScoring.\n")

        self.model.eval()
        total_se = 0.0
        total_n = 0
        all_test_list = []
        all_true_list = []

        with torch.no_grad():
            for step, (test_x_batch, test_y_batch) in enumerate(zip(test_x_batches, test_y_batches)):
                target_tensor = torch.cat([torch.log2(test_y.float() + 1) for test_y in test_y_batch], dim=0).to(
                    self.device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", enabled=self.device.type == "cuda"):
                    prediction = self.model.forward_batch(test_x_batch)
                    prediction_tensor = prediction[0].float().view(-1)

                total_se += ((target_tensor - prediction_tensor) ** 2).sum().item()
                total_n += target_tensor.numel()
                all_test_list.append(prediction_tensor.detach().cpu())
                all_true_list.append(target_tensor.detach().cpu())

        all_test_tensor = torch.cat(all_test_list, dim=0)
        all_true_tensor = torch.cat(all_true_list, dim=0)
        all_test_np = all_test_tensor.detach().numpy()
        all_true_np = all_true_tensor.detach().numpy()

        pred_std = float(np.std(all_test_np))
        true_std = float(np.std(all_true_np))

        if all_test_np.shape[0] >= 3 and pred_std > 0.0 and true_std > 0.0:
            print('correlation (pred, true): ', sci.pearsonr(all_test_np, all_true_np))
        else:
            print('correlation (pred, true): nan (insufficient variance or samples)',
                  '| n =', all_test_np.shape[0],
                  '| pred_std =', pred_std,
                  '| true_std =', true_std)

        average_loss = total_se / max(total_n, 1)
        print('#####TRACE test MSLE loss = ', average_loss)
        print('\n')
        return average_loss

    def _resolve_checkpoint_path(self, path, default_filename):
        normalized = os.path.expanduser(path.strip())
        if not normalized:
            raise ValueError("Checkpoint path is empty after stripping whitespace.")

        if normalized.endswith(os.sep) or os.path.isdir(normalized):
            os.makedirs(normalized, exist_ok=True)
            return os.path.join(normalized, default_filename)

        directory = os.path.dirname(normalized)
        if directory:
            os.makedirs(directory, exist_ok=True)
        return normalized

    def save_checkpoint(self, path, default_filename="model.pt"):
        resolved_path = self._resolve_checkpoint_path(path, default_filename)
        payload = {
            "model_state_dict": self.model.state_dict(),
            "args": vars(self.args),
        }

        torch.save(payload, resolved_path)
        print("checkpoint saved:", resolved_path)

    @staticmethod
    def _remap_state_dict_keys(state_dict, current_state):
        """Map legacy checkpoint key names to current model key names."""
        KEY_ALIASES = {
            # old shared-head naming → current dual-head naming
            "dens_layers.dens_net.": ["prediction_head.gat_head.", "prediction_head.gcn_head."],
            # intermediate dual-head naming
            "dens_layers.gat_dens_net.": ["prediction_head.gat_head."],
            "dens_layers.gcn_dens_net.": ["prediction_head.gcn_head."],
            # previous refactoring naming
            "dens_layers.gat_head.": ["prediction_head.gat_head."],
            "dens_layers.gcn_head.": ["prediction_head.gcn_head."],
            # old fuse_layers → fusion
            "fuse_layers.": ["fusion."],
            # old GAT_layers/GCN_layers → gat/gcn (including sublayer renames)
            "GAT_layers.GAT_1.": ["gat.gat_1."],
            "GAT_layers.GAT_2.": ["gat.gat_2."],
            "GCN_layers.convolution_1.": ["gcn.conv_1."],
            "GCN_layers.convolution_2.": ["gcn.conv_2."],
            # old MultiHead_att_layers → seq_encoder (including sublayer renames)
            "MultiHead_att_layers.linear_q.": ["seq_encoder.proj_q."],
            "MultiHead_att_layers.linear_k.": ["seq_encoder.proj_k."],
            "MultiHead_att_layers.linear_v.": ["seq_encoder.proj_v."],
            # old node_seq_encoder → seq_encoder
            "node_seq_encoder.": ["seq_encoder."],
        }
        remapped = {}
        for key, value in state_dict.items():
            matched = False
            for old_prefix, new_prefixes in KEY_ALIASES.items():
                if key.startswith(old_prefix):
                    suffix = key[len(old_prefix):]
                    for new_prefix in new_prefixes:
                        new_key = new_prefix + suffix
                        if new_key in current_state and new_key not in remapped:
                            remapped[new_key] = value
                    matched = True
                    break
            if not matched:
                remapped[key] = value
        return remapped

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        current_state = self.model.state_dict()
        state_dict = self._remap_state_dict_keys(state_dict, current_state)

        compatible = {}
        skipped = []

        for key, value in state_dict.items():
            if key in current_state and current_state[key].shape == value.shape:
                compatible[key] = value
            else:
                skipped.append(key)

        missing, unexpected = self.model.load_state_dict(compatible, strict=False)
        print("checkpoint loaded:", path)

        if skipped:
            print("checkpoint skipped incompatible keys:", len(skipped))
        if missing:
            print("checkpoint missing keys after load:", len(missing))
        if unexpected:
            print("checkpoint unexpected keys:", len(unexpected))

    def _get_split(self, split):
        if split == "train":
            return self.train_batches, self.train_graph_data
        if split == "valid":
            return self.valid_batches, self.valid_graph_data

        return self.test_batches, self.test_graph_data

    def predict(self):
        self.model.eval()

        split_batches, split_raw = self._get_split(self.args.predict_split)
        split_x, split_y = self.create_forward_data(split_batches, augment=False)

        print(f"Predict mode on split: {self.args.predict_split}")
        self.test(split_x, split_y)

        n = max(int(self.args.predict_examples), 0)
        examples = []

        with torch.no_grad():
            for sample in split_raw[:n]:
                input_data, target = self.create_input_data(sample, augment=False)
                pred_log = float(self.model.forward_batch([input_data])[0].item())
                true_size = float(target.item())
                pred_size = max((2 ** pred_log) - 1.0, 0.0)

                examples.append({
                    "observed_nodes": int(sample.get("observed_nodes", len(sample["nodes"]))),
                    "window_seconds": float(sample.get("window_seconds", self.args.window_seconds_ref)),
                    "predicted_size": pred_size,
                    "true_size": true_size,
                    "predicted_log2_size_plus_1": pred_log,
                    "true_log2_size_plus_1": float(np.log2(true_size + 1.0)),
                })

        if examples:
            print("Prediction examples:")
            for i, ex in enumerate(examples, 1):
                print(
                    f"#{i} observed_nodes={ex['observed_nodes']} window_seconds={ex['window_seconds']:.0f} "
                    f"pred_size={ex['predicted_size']:.2f} true_size={ex['true_size']:.2f}"
                )

        if self.args.predict_output_path:
            directory = os.path.dirname(self.args.predict_output_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(self.args.predict_output_path, "w", encoding="utf-8") as fout:
                json.dump(examples, fout, ensure_ascii=False, indent=2)
            print("prediction examples saved:", self.args.predict_output_path)
