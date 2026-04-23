import argparse
from pathlib import Path

import accelerate
import torch
from safetensors.torch import load_file, save_file

from model import LlamaModel
from utils import (
    convert_stage_full_to_hf,
    config_from_meta,
    get_full_state_dict,
    initialize_distributed,
    load_hf_tensors,
    load_model_checkpoint,
    load_stage_state_from_hf,
    parallel_state,
    resolve_infinipipe_checkpoint_dir,
    save_model_checkpoint,
    set_seed,
    wrap_data_parallel,
)


def converter_args(parser):
    group = parser.add_argument_group(title="InfiniPipe Checkpoint Conversion Arguments")
    group.add_argument(
        "--direction",
        type=str,
        required=True,
        choices=["hf_to_infinipipe", "infinipipe_to_hf"],
        help="Conversion direction",
    )
    group.add_argument("--input_path", type=str, required=True, help="Input checkpoint path")
    group.add_argument("--output_path", type=str, required=True, help="Output checkpoint path")
    return parser

def load_stage_state_into_model(model, stage_state):
    from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType

    state_dict_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, state_dict_cfg):
        model.load_state_dict(stage_state, strict=True)


def main():
    args = initialize_distributed(extra_args_provider=[converter_args])
    set_seed()

    local_rank = torch.distributed.get_rank()
    torch.cuda.set_device(local_rank % torch.cuda.device_count())
    input_path = Path(args.input_path).resolve()
    output_path = str(Path(args.output_path).resolve())
    config = config_from_meta(args)

    with accelerate.init_on_device("meta"):
        model = LlamaModel(config)
    model = wrap_data_parallel(model)

    if args.direction == "hf_to_infinipipe":
        stage_state = load_stage_state_from_hf(input_path, config)
        load_stage_state_into_model(model, stage_state)
        save_model_checkpoint(model, args, output_path, step=0, loss_value=-1.0)
        torch.distributed.barrier()
        if args.rank == 0:
            print(f"Converted HF checkpoint {input_path} to InfiniPipe checkpoint {output_path}")
        torch.distributed.destroy_process_group()
        return

    checkpoint_dir = resolve_infinipipe_checkpoint_dir(input_path)
    load_model_checkpoint(model, str(checkpoint_dir))
    stage_state = get_full_state_dict(model)
    hf_state = convert_stage_full_to_hf(stage_state, config)
    stage_partial_dir = Path(output_path)
    stage_partial_dir.mkdir(parents=True, exist_ok=True)
    partial_file = stage_partial_dir / f"stage_{parallel_state.pp_rank:02d}_partial.safetensors"
    if parallel_state.sp_rank == 0:
        save_file(hf_state, str(partial_file))

    torch.distributed.barrier()
    if args.rank == 0:
        merged_state = {}
        for pp_rank in range(parallel_state.pp_deg):
            stage_file = stage_partial_dir / f"stage_{pp_rank:02d}_partial.safetensors"
            merged_state.update(load_file(str(stage_file), device="cpu"))
        save_file(merged_state, str(stage_partial_dir / "model.safetensors"))
        print(f"Converted InfiniPipe checkpoint {checkpoint_dir} to HuggingFace checkpoint {stage_partial_dir / 'model.safetensors'}")
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
