from email.policy import default

SUPPORTED_DATASETS = ["random", "common_crawl", "github", "fix_length", "rl_trace1", "rl_trace2"]


def training_args(parser):
    group = parser.add_argument_group(title="InfiniPipe Training Arguments")
    group.add_argument("--global_train_batch_size", type=int, default=32, help="Global training batch size")
    group.add_argument("--epochs", type=int,default=10, help="Number of epochs")
    group.add_argument("--adam_weight_decay", type=float, default=0.01, help="Weight_decay of adam")
    group.add_argument("--lr", type=float, default=1e-5, help="learning rate")
    group.add_argument("--clip_grad", type=float, default=1.0, help="Gradient clipping norm")
    group.add_argument("--pp_deg", type=int, default=1, help="Pipeline parallel degree.",)
    group.add_argument(
        "--model_name",
        type=str,
        default="llama3.1-8b",
        choices=["llama3.1-8b", "llama3.1-70b", "llama3.2-1b", "qwen3-4b", "qwen3-8b"],
    )
    group.add_argument("--dp_type", type=str, default="ddp", help="Default data parallel type", choices=["ddp","zero2","zero3"])
    group.add_argument("--train_iters", type=int, default=10, help="iterations to train")
    group.add_argument(
        "--dataset",
        type=str,
        default="fix_length",
        choices=SUPPORTED_DATASETS,
    )
    group.add_argument("--seq_length", type=int, default=512, help = "Maximum sequence length to train")
    group.add_argument("--mixed_precision", type=str, default="bf16", help = "Mixed precision training data type")
    group.add_argument("--backward_prefetch", action = "store_true", help = "whether to prefetch weights in backward, fsdp")
    # group.add_argument("--reduce_grad_no_sync", action = "store_true", help = "no_sync gradient accumulation, hold a hold copy of gradient")
    group.add_argument("--forward_prefetch", action = "store_true", help = "whether to prefetch weights in forward, fsdp")
    group.add_argument("--verbose", action = "store_true", help = "whether to show fine-grained logs")
    group.add_argument("--autotune_chunksize", action = "store_true", help = "whether to autotune the chunksize of splitter")
    group.add_argument("--profile_mode", type=str, help = "profile computation or communication or None", choices = ['None', 'comp', 'comm', "pipe"],
                        default='None')
    group.add_argument("--split_type", type=str, default="NO_SPLIT", help="method to split sequences", choices=["NO_SPLIT", "EVEN_SPLIT", "DYNAMIC_SPLIT"])
    group.add_argument("--pack_type", type=str, default="infini", help="how to pack short sequences", choices=["infini", "time_greedy_bfd"])
    group.add_argument("--schedule_type", type=str, default="InfiniPipe_adap_ckpt", help="method to schedule chunks", choices=["InfiniPipe_adap_ckpt"])
    group.add_argument("--memory_capacity_gb", type=int, default=40)
    group.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to an InfiniPipe safetensors checkpoint file or directory to load before training",
    )
    group.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Base directory for saving model parameter checkpoints in safetensors format",
    )
    group.add_argument(
        "--save_interval",
        type=int,
        default=None,
        help="Save model parameters every N training steps; if unset, only save once after training",
    )
    group.add_argument("--local-rank", type=int)
    group.add_argument(
        "--autotune_ckpt_layer", action="store_true", # whether to tune checkpoint_layer
    )
    return parser
