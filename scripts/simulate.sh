model_name="qwen3-4b"
pp_deg=2
sp_deg=4
dataset="github"
seq_length=64000
global_batch_size=128
memory_limt_gb_per_gpu=60
# schedule_type [InfiniPipe_fix_ckpt, InfiniPipe_adap_ckpt]
schedule_type="InfiniPipe_adap_ckpt"
# split_type [EVEN_SPLIT, DYNAMIC_SPLIT]
split_type="DYNAMIC_SPLIT"
train_iter=10

SIMULATE_ARGS="
    --model_name ${model_name} \
    --pp_deg ${pp_deg} \
    --sp_deg ${sp_deg} \
    --dataset ${dataset} \
    --seq_length ${seq_length} \
    --global_batch_size ${global_batch_size} \
    --memory_capacity_gb ${memory_limt_gb_per_gpu} \
    --schedule_type ${schedule_type} \
    --split_type ${split_type} \
    --train_iter ${train_iter} \
    --autotune_chunksize \
    --autotune_ckpt_layer \
"
# --show_splits --export_log --draw_graph
python infiniPipe/simulate.py ${SIMULATE_ARGS} --show_splits --export_log --draw_graph
