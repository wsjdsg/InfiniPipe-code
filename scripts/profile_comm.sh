export NODES=1
export NUM_GPUS_PER_NODE=8
export MASTER_ADDR=localhost
export NODE_RANK=0

LAUNCHER="python3 -m torch.distributed.launch"
LAUNCHER="${LAUNCHER} --nnodes ${NODES}"
LAUNCHER="${LAUNCHER} --nproc_per_node ${NUM_GPUS_PER_NODE} --master_addr ${MASTER_ADDR}  --node_rank ${NODE_RANK} --master_port 1111"

TRAINER="infiniPipe/do_profile.py"

PARALLEL_ARGS="
    --pp_deg 1 \
    --dp_type ddp \
    --mixed_precision bf16 \
    --backward_prefetch \
    --forward_prefetch \
    --dataset fix_length \
    "

${LAUNCHER} ${TRAINER} ${PARALLEL_ARGS}  --profile_mode comm