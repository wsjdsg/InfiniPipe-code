export NUM_NODES=1
export NUM_GPUS_PER_NODE=1
# export CUDA_DEVICE_MAX_CONNECTIONS=1

LAUNCHER="python3 -m torch.distributed.launch"
LAUNCHER="${LAUNCHER} --nnodes ${NUM_NODES}"
LAUNCHER="${LAUNCHER} --nproc_per_node ${NUM_GPUS_PER_NODE}"

TRAINER="infiniPipe/do_profile.py"


# --reduce_grad_no_sync

PARALLEL_ARGS="
    --pp_deg 1 \
    --dp_type ddp \
    --mixed_precision bf16 \
    --backward_prefetch \
    --forward_prefetch \
    --dataset fix_length \
    "

# model_name [llama3.1-8b, llama3.1-70b, llama3.2-1b]
${LAUNCHER} ${TRAINER} ${PARALLEL_ARGS} --model_name qwen3-4b --seq_length 64000 --profile_mode comp
