export NODES=${NODES:-1}
export NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE:-8}
export MASTER_ADDR=${MASTER_ADDR:-localhost}
export MASTER_PORT=${MASTER_PORT:-6879}
export NODE_RANK=${NODE_RANK:-0}
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
FA3_SHIM_DIR=${FA3_SHIM_DIR:-/workspace/wangsj25/fa3_shim}
if [ -d "${FA3_SHIM_DIR}" ]; then
    export PYTHONPATH="${FA3_SHIM_DIR}:${PYTHONPATH}"
fi
LAUNCHER="python3 -m torch.distributed.launch"
LAUNCHER="${LAUNCHER} --nnodes $NODES"
LAUNCHER="${LAUNCHER} --nproc_per_node ${NUM_GPUS_PER_NODE} --master_addr ${MASTER_ADDR} --master_port ${MASTER_PORT} --node_rank ${NODE_RANK}"

TRAINER="infiniPipe/train_dist.py"
CONVERTER="infiniPipe/convert_hf_checkpoint.py"
RANDOM_INIT_CHECKPOINT_BUILDER="infiniPipe/save_random_init_checkpoint.py"

MODEL_NAME=${MODEL_NAME:-qwen3-4b}
PP_DEG=${PP_DEG:-2}
GLOBAL_WORLD_SIZE=$((NODES * NUM_GPUS_PER_NODE))
if [ $((GLOBAL_WORLD_SIZE % PP_DEG)) -ne 0 ]; then
    echo "world size ${GLOBAL_WORLD_SIZE} must be divisible by PP_DEG=${PP_DEG}" >&2
    exit 1
fi
SP_DEG=$((GLOBAL_WORLD_SIZE / PP_DEG))

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/.." && pwd)
DEFAULT_DEMO_CHECKPOINT_DIR="${REPO_ROOT}/demo_checkpoints/${MODEL_NAME}-random-init-sp${SP_DEG}pp${PP_DEG}"
HF_CHECKPOINT_PATH=${HF_CHECKPOINT_PATH:-/workspace/models/Qwen3-4B-2507}
CONVERTED_CHECKPOINT_PATH=${CONVERTED_CHECKPOINT_PATH:-${DEFAULT_DEMO_CHECKPOINT_DIR}}
DATASET=${DATASET:-github}

if [ ! -f "${CONVERTED_CHECKPOINT_PATH}/checkpoint_meta.json" ]; then
    if [ -d "${HF_CHECKPOINT_PATH}" ]; then
        echo "Converting HF checkpoint ${HF_CHECKPOINT_PATH} -> ${CONVERTED_CHECKPOINT_PATH}"
        ${LAUNCHER} ${CONVERTER} \
            --direction hf_to_infinipipe \
            --input_path "${HF_CHECKPOINT_PATH}" \
            --output_path "${CONVERTED_CHECKPOINT_PATH}" \
            --model_name "${MODEL_NAME}" \
            --pp_deg "${PP_DEG}" \
            --mixed_precision "${MIXED_PRECISION:-bf16}" \
            --dp_type "${DP_TYPE:-zero3}"
    else
        echo "HF checkpoint path ${HF_CHECKPOINT_PATH} not found. Bootstrapping demo checkpoint at ${CONVERTED_CHECKPOINT_PATH} with random initialization."
        ${LAUNCHER} ${RANDOM_INIT_CHECKPOINT_BUILDER} \
            --output_path "${CONVERTED_CHECKPOINT_PATH}" \
            --model_name "${MODEL_NAME}" \
            --pp_deg "${PP_DEG}" \
            --mixed_precision "${MIXED_PRECISION:-bf16}" \
            --dp_type "${DP_TYPE:-zero3}"
    fi
fi

MODEL_ARGS="
    --model_name ${MODEL_NAME}"

TRAIN_ARGS="
    --global_train_batch_size  ${GLOBAL_TRAIN_BATCH_SIZE:-128}\
    --epochs ${EPOCHS:-1} \
    --lr ${LR:-1e-4} \
    --adam_weight_decay ${ADAM_WEIGHT_DECAY:-0.001}\
    --clip_grad ${CLIP_GRAD:-1.0} \
    --train_iters ${TRAIN_ITERS:-10}\
    "
# --reduce_grad_no_sync

PARALLEL_ARGS="
    --pp_deg ${PP_DEG} \
    --dp_type ${DP_TYPE:-zero3} \
    --mixed_precision ${MIXED_PRECISION:-bf16} \
    --backward_prefetch \
    --forward_prefetch \
    --seq_length ${SEQ_LENGTH:-64000} \
    --dataset ${DATASET} \
    --split_type ${SPLIT_TYPE:-DYNAMIC_SPLIT}\
    --schedule_type InfiniPipe_adap_ckpt \
    --autotune_ckpt_layer \
    --save_interval 80 \
    --autotune_chunksize \
    --memory_capacity_gb ${MEMORY_CAPACITY_GB:-60} \
    --checkpoint_path ${CONVERTED_CHECKPOINT_PATH} \
    "

${LAUNCHER} ${TRAINER} ${MODEL_ARGS} ${TRAIN_ARGS} ${PARALLEL_ARGS} ${EXTRA_ARGS} --profile_mode pipe --verbose
