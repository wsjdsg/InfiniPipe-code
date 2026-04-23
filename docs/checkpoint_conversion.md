# Checkpoint Conversion

InfiniPipe training only loads the InfiniPipe checkpoint format.

Supported formats:
- HuggingFace safetensors checkpoint
- InfiniPipe sharded safetensors checkpoint

## InfiniPipe Format

Training checkpoints are saved under:

```text
{save_dir}/{time}_{model}_{maxlen}_{gbsz}/iter_{step}_loss_{loss}/
```

Each checkpoint directory contains:

```text
pp_{pp_rank}_fsdp_{sp_rank}.safetensors
checkpoint_meta.json
```

## Convert HuggingFace -> InfiniPipe

Use:

```bash
torchrun --nproc_per_node=<world_size> infiniPipe/convert_hf_checkpoint.py \
  --direction hf_to_infinipipe \
  --model_name llama3.2-1b \
  --pp_deg 2 \
  --dp_type zero3 \
  --mixed_precision bf16 \
  --input_path /path/to/hf_checkpoint_or_dir \
  --output_path /path/to/infinipipe_checkpoint
```

Notes:
- `input_path` can be a HuggingFace directory containing `model.safetensors`
- It also supports HuggingFace sharded checkpoints with `model.safetensors.index.json`
- The output is saved in InfiniPipe checkpoint format and can be loaded by `--checkpoint_path`

## Convert InfiniPipe -> HuggingFace

Use:

```bash
torchrun --nproc_per_node=<world_size> infiniPipe/convert_hf_checkpoint.py \
  --direction infinipipe_to_hf \
  --model_name llama3.2-1b \
  --pp_deg 2 \
  --dp_type zero3 \
  --mixed_precision bf16 \
  --input_path /path/to/infinipipe_checkpoint_or_run_dir \
  --output_path /path/to/hf_output_dir
```

Notes:
- `input_path` can be either:
  - a concrete InfiniPipe checkpoint directory containing `checkpoint_meta.json`
  - a run directory containing multiple `iter_*` checkpoint directories
- If a run directory is given, the latest `iter_*` checkpoint is selected
- The output HuggingFace checkpoint is written to:

```text
/path/to/hf_output_dir/model.safetensors
```

## Implementation

Core conversion functions are in:
- [checkpoint_conversion.py](/workspace/wangsj25/InfiniPipe/infiniPipe/utils/checkpoint_conversion.py)

CLI entrypoint:
- [convert_hf_checkpoint.py](/workspace/wangsj25/InfiniPipe/infiniPipe/convert_hf_checkpoint.py)
