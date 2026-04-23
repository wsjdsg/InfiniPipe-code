import argparse
from pathlib import Path

import accelerate
import torch

from model import LlamaModel
from utils import (
    config_from_meta,
    initialize_distributed,
    save_model_checkpoint,
    set_seed,
    wrap_data_parallel,
)


def random_init_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(title="InfiniPipe Random Init Arguments")
    group.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Output directory for the random-initialized InfiniPipe checkpoint.",
    )
    return parser


def main():
    args = initialize_distributed(extra_args_provider=[random_init_args])
    set_seed()

    local_rank = torch.distributed.get_rank()
    torch.cuda.set_device(local_rank % torch.cuda.device_count())
    output_path = str(Path(args.output_path).resolve())
    config = config_from_meta(args)

    with accelerate.init_on_device("meta"):
        model = LlamaModel(config)
    model = wrap_data_parallel(model)

    save_model_checkpoint(model, args, output_path, step=0, loss_value=-1.0)
    torch.distributed.barrier()
    if args.rank == 0:
        print(f"Saved random-init InfiniPipe checkpoint to {output_path}")
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
