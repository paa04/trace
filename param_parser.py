#encoding:utf-8

import argparse

def parameter_parser():

    parser = argparse.ArgumentParser(description="Run TRACE.")

    parser.add_argument('--graph-file-path',
                        nargs='?',
                        default='./weibo/weibo_24hours_obs120.json',
                        help='Folder with graph pair jsons.')
    parser.add_argument('--mode',
                        type=str,
                        default='train',
                        choices=['train', 'predict'],
                        help='Run mode: train model or predict from a saved checkpoint.')
    parser.add_argument('--save-checkpoint-path',
                        type=str,
                        default='',
                        help='Where to save the best validation checkpoint after training.')
    parser.add_argument('--save-last-checkpoint-path',
                        type=str,
                        default='',
                        help='Optional path to save the final epoch checkpoint.')
    parser.add_argument('--load-checkpoint-path',
                        type=str,
                        default='',
                        help='Load model weights from checkpoint before train/predict.')
    parser.add_argument('--predict-split',
                        type=str,
                        default='test',
                        choices=['train', 'valid', 'test'],
                        help='Dataset split used in predict mode.')
    parser.add_argument('--predict-examples',
                        type=int,
                        default=10,
                        help='Number of example cascades to print in predict mode.')
    parser.add_argument('--predict-output-path',
                        type=str,
                        default='',
                        help='Optional JSON file to save prediction examples.')
    parser.add_argument('--result-log',
                        type=str,
                        default='./log/weibo_24hours_obs120.log',
                        help='')
    parser.add_argument('--number-of-features',
                        type=int,
                        default=2,
                        help='')
    parser.add_argument('--number-of-nodes',
                        type=int,
                        default=100,
                        help='')
    parser.add_argument('--epochs',
                        type=int,
                        default=50,
                        help="Number of training epochs. Default is 100.")
    parser.add_argument('--check-point',
                        type=int,
                        default=5,
                        help="")
    parser.add_argument('--early-stopping-patience',
                        type=int,
                        default=3,
                        help='Stop training after this many validation checks without improvement. Use negative to disable.')
    parser.add_argument('--early-stopping-min-delta',
                        type=float,
                        default=0.0,
                        help='Minimum validation MSLE improvement required to reset early stopping.')
    parser.add_argument('--train-ratio',
                        type=float,
                        default=0.7,
                        help='')
    parser.add_argument('--valid-ratio',
                        type=float,
                        default=0.1,
                        help='')
    parser.add_argument('--test-ratio',
                        type=float,
                        default=0.2,
                        help='')
    parser.add_argument('--batch-size',
                        type=int,
                        default=100,
                        help='')
    parser.add_argument('--learning-rate',
                        type=float,
                        default=0.005,
                        help='')
    parser.add_argument('--user-embedding-dim',
                        type=int,
                        default=8,
                        help='the number of features')
    parser.add_argument('--use-degree-features',
                        action='store_true',
                        default=True,
                        help='Add per-node out-degree (computed from observed edges) as a node feature.')
    parser.add_argument('--no-degree-features',
                        dest='use_degree_features',
                        action='store_false',
                        help='Disable out-degree node feature.')
    parser.add_argument('--location-embedding-dim',
                        type=int,
                        default=16,
                        help='')
    parser.add_argument('--location-encoder',
                        type=str,
                        default='learnable',
                        choices=['fixed', 'learnable', 'relative'],
                        help='Node positional encoding type: fixed sinusoidal, learnable embedding, or relative MLP.')
    parser.add_argument('--time-embedding-dim',
                        type=int,
                        default=8,
                        help='Temporal embedding dimension derived from node timestamps.')
    parser.add_argument('--time-encoder',
                        type=str,
                        default='fixed',
                        choices=['fixed', 'learnable'],
                        help='Time embedding type: fixed sinusoidal or learnable MLP encoder.')
    parser.add_argument('--time-encoder-hidden-dim',
                        type=int,
                        default=32,
                        help='Hidden size of learnable time encoder MLP.')
    parser.add_argument('--time-scale',
                        type=float,
                        default=3600.0,
                        help='Timestamp normalization factor (seconds).')
    parser.add_argument('--time-omega',
                        type=float,
                        default=0.001,
                        help='Frequency base used in sinusoidal temporal embedding.')
    parser.add_argument('--conditioning-feature-dim',
                        type=int,
                        default=3,
                        help='Per-node conditioning features describing observation regime.')
    parser.add_argument('--enable-observation-augmentation',
                        action='store_true',
                        help='Randomly truncate observed nodes during training for robust multi-observation learning.')
    parser.add_argument('--obs-min-ratio',
                        type=float,
                        default=0.2,
                        help='Minimum observed ratio used for random truncation in training.')
    parser.add_argument('--obs-max-ratio',
                        type=float,
                        default=1.0,
                        help='Maximum observed ratio used for random truncation in training.')
    parser.add_argument('--window-seconds-ref',
                        type=float,
                        default=3600.0,
                        help='Reference window size used to normalize window_seconds conditioning feature.')
    parser.add_argument('--cascade-feature-dim',
                        type=int,
                        default=7,
                        help='Per-node cascade-level structural/temporal features (density, degree stats, etc.).')
    parser.add_argument('--community-feature-dim',
                        type=int,
                        default=0,
                        help='Number of per-node community features computed by graph clustering.')
    parser.add_argument('--community-id-embedding-dim',
                        type=int,
                        default=0,
                        help='Embedding size for global community IDs.')
    parser.add_argument('--pooling',
                        type=str,
                        default='attn',
                        choices=['mean', 'attn'],
                        help='Graph-level node pooling method.')
    parser.add_argument('--pooling-hidden-dim',
                        type=int,
                        default=32,
                        help='Hidden size of attention pooling MLP.')
    parser.add_argument('--gcn-out-channel',
                        type=int,
                        default=32,
                        help="gcn out nodes feature size")
    parser.add_argument('--gat-n-heads',
                        type=int,
                        default=2,
                        help="")
    parser.add_argument('--gcn-filters-1',
                        type=int,
                        default=32,
                        help="")
    parser.add_argument('--gcn-filters-2',
                        type=int,
                        default=32,
                        help="")
    parser.add_argument('--gcn-dropout',
                        type=float,
                        default=0.1,
                        help="")
    parser.add_argument('--att-num-heads',
                        type=int,
                        default=2,
                        help="")
    parser.add_argument('--att-dim-k',
                        type=int,
                        default=16,
                        help="")
    parser.add_argument('--att-dim-v',
                        type=int,
                        default=32,
                        help="")
    parser.add_argument('--attn-dropout',
                        type=float,
                        default=0.2,
                        help="")
    parser.add_argument('--node-seq-encoder',
                        type=str,
                        default='mha',
                        choices=['none', 'mha', 'transformer'],
                        help='Node sequence encoder after GCN branch.')
    parser.add_argument('--transformer-layers',
                        type=int,
                        default=1,
                        help='Number of Transformer encoder layers for node sequence encoding.')
    parser.add_argument('--transformer-ffn-dim',
                        type=int,
                        default=128,
                        help='Feed-forward hidden size in Transformer encoder layers.')
    parser.add_argument('--lr-scheduler',
                        type=str,
                        default='cosine',
                        choices=['none', 'cosine', 'plateau'],
                        help='Learning rate scheduler: none, cosine annealing, or reduce on plateau.')
    parser.add_argument('--lr-min',
                        type=float,
                        default=1e-5,
                        help='Minimum learning rate for scheduler.')
    parser.add_argument('--weight-decay',
                        type=float,
                        default=0.001,
                        help="Adam weight decay. Default is 0.001.")
    parser.add_argument('--seed',
                        type=int,
                        default=42,
                        help='Random seed used for deterministic data shuffling.')
    parser.add_argument('--force-cpu',
                        action='store_true',
                        help='Force CPU training even when CUDA is available.')
    parser.add_argument('--require-cuda',
                        action='store_true',
                        help='Fail fast if CUDA is unavailable.')
    parser.add_argument('--dens-hiddensize',
                        type=int,
                        default=32,
                        help="")
    parser.add_argument('--dens-dropout',
                        type=float,
                        default=0.1,
                        help="")
    parser.add_argument('--dens-outsize',
                        type=int,
                        default=1,
                        help="")

    return parser.parse_args()
