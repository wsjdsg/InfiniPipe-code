import torch
from torch import nn
import torch.distributed
from torch.optim import AdamW
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm
from datetime import datetime
from utils import *
import accelerate
from model import LlamaModel
import utils
from utils import ScheduleMetaData, Operate
from solver import Solver
import time

def train(args):
    local_rank = torch.distributed.get_rank()
    torch.cuda.set_device(local_rank % torch.cuda.device_count())
    device = torch.device("cuda", local_rank)
    config = config_from_meta(args)
    checkpoint_run_id = None
    run_id_list = [datetime.utcnow().strftime("%Y%m%d_%H%M%S") if args.rank == 0 else None]
    torch.distributed.broadcast_object_list(run_id_list, src=0)
    checkpoint_run_id = run_id_list[0]
    checkpoint_run_dir = get_checkpoint_run_dir(args, checkpoint_run_id)
    loss_monitor = LossMonitor(checkpoint_run_dir) if args.rank == torch.distributed.get_world_size() - 1 else None

    with accelerate.init_on_device("meta"):
        model = LlamaModel(config)
    model = wrap_data_parallel(model)
    if args.checkpoint_path is not None:
        load_model_checkpoint(model, args.checkpoint_path)
    else:
        sync_embedding(model)

    param_size_B = sum(p.numel() for p in model.parameters()) / 1024**3
    if local_rank == 0 and args.verbose:
        print("Model Parameters:", param_size_B, "B")
    memory_limit_gb = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024**3)
    if local_rank == 0 and args.verbose:
        print("Device Max Memory Profiled:", memory_limit_gb, "GB")
        print("Creating Dataset...")
    if args.memory_capacity_gb > memory_limit_gb - 8:
        args.memory_capacity_gb = memory_limit_gb - 8
        if parallel_state.pp_rank == 0 and parallel_state.sp_rank == 0:
            print(f'Cost Model Memory Capacity Switched to %.3f GB'%args.memory_capacity_gb)

    dataloader.infini_solver = Solver(args, show_splits=True, show_schedules=True) if args.rank == 0 else None
    trainloader = distributed_dataloader(
        dataset=DataLoaderForLlama(args, device),
        global_bsz=args.global_train_batch_size,
        shuffle=False,
    )

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.adam_weight_decay)
    if parallel_state.sp_rank == 0 and args.verbose:
        print(model)
    if local_rank == 0:
        print("Start training...")
    tot_time = 0
    for ep in range(args.epochs):
        if args.profile_mode == "pipe":
            # only support profile on one machine
            utils.pipe_log_file, log_dir = get_log_file(args)
        dataloader.reset_runtime_state()
        for iter, schedule_metas in enumerate(trainloader):
            if iter == 0:
                continue
            train_step = iter - 1
            loss_sum = None
            global_batch_tokens = None
            torch.cuda.reset_peak_memory_stats()
            tot_peak_mem = torch.cuda.memory_allocated() // (1024) ** 3
            tot_after_fwd_mem = torch.cuda.memory_allocated() // (1024) ** 3
            if torch.distributed.get_rank() == 0 and args.verbose:
                print('\n' + "-" * 30 + f"Iteration {iter - 1}" + "-" * 30)
                print(list(utils.data_info)[iter-1])
                print()
            if args.profile_mode == "pipe":
                torch.distributed.barrier()
                utils.anchor_event.record()
            st_event = torch.cuda.Event(enable_timing=True)
            ed_event = torch.cuda.Event(enable_timing=True)
            st_event.record()
            # if args.reduce_grad_no_sync:
            #     enter_no_sync_context(model)
            while len(schedule_metas) > 0:
                schedule_meta = schedule_metas.pop(0)
                assert isinstance(schedule_meta, ScheduleMetaData)
                chunk_meta = schedule_meta.chunk_meta
                if schedule_meta.op == Operate.FWD:
                    if args.verbose and parallel_state.sp_rank == 0:
                        print(f"[rank {local_rank}] {chunk_meta}")
                        mem_before_fwd = torch.cuda.memory_allocated() / (1024)**3
                        print(f"[rank {local_rank}] Before forward, Mem:", mem_before_fwd, "GB\t")
                    loss = execute_fwd(model, schedule_meta)
                    if global_batch_tokens is None:
                        global_batch_tokens = schedule_meta.global_batch_tokens
                    if parallel_state.pp_next_rank is None:
                        if loss_sum is None:
                            loss_sum = torch.zeros((), dtype=torch.float32, device="cuda")
                        loss_sum += loss.detach().float()
                    mem_after_fwd = torch.cuda.memory_allocated() / (1024)**3
                    max_mem_after_fwd = torch.cuda.max_memory_allocated() / (1024)**3
                    tot_peak_mem = max(tot_peak_mem, max_mem_after_fwd)
                    tot_after_fwd_mem = max(tot_after_fwd_mem, mem_after_fwd)
                    if args.verbose and parallel_state.sp_rank == 0:
                        print(f"[rank {local_rank}] After forward, Mem:", mem_after_fwd, "GB,\t", "Max Mem:", max_mem_after_fwd, "GB,\t", "peak mem:", tot_peak_mem, "GB\t")   
                        print(f"[rank {local_rank}] Activation Mem:", (mem_after_fwd - mem_before_fwd), "GB")
                elif schedule_meta.op == Operate.BWD:
                    execute_bwd(model, schedule_meta)
                    max_mem_after_bwd = torch.cuda.max_memory_allocated() / (1024)**3
                    tot_peak_mem = max(tot_peak_mem, max_mem_after_bwd)
                    mem_after_bwd = torch.cuda.memory_allocated() / (1024)**3
                    if args.verbose and parallel_state.sp_rank == 0:
                        print(f"[rank {local_rank}] After backward, Mem:", mem_after_bwd, "GB,\t", "Max Mem:",max_mem_after_bwd, "GB,\t","peak mem:", tot_peak_mem, "GB\t") 
                elif schedule_meta.op == Operate.SEND_FWD or schedule_meta.op == Operate.SEND_BWD:
                    execute_send(schedule_meta)
                elif schedule_meta.op == Operate.RECV_FWD or schedule_meta.op == Operate.RECV_BWD:
                    execute_recv(schedule_meta)
                elif schedule_meta.op == Operate.SEND_BWD_RECV_FWD or schedule_meta.op == Operate.SEND_FWD_RECV_BWD \
                        or schedule_meta.op == Operate.SEND_FWD_RECV_FWD or schedule_meta.op == Operate.SEND_BWD_RECV_BWD:
                    execute_send_recv(schedule_meta)
                torch.cuda.reset_peak_memory_stats()

            # if args.reduce_grad_no_sync:
            #     exit_no_sync_context(model)
            #     fsdp_reduce_gradients(model)
            finalize_wte_grads_func(model) #sync gradients for vocab_embed and lm_head
            if global_batch_tokens is None:
                raise RuntimeError("global_batch_tokens must be set before finalizing token gradients.")
            total_num_tokens = finalize_token_grads(model, global_batch_tokens)
            logged_loss = None
            if loss_sum is not None:
                if torch.distributed.get_world_size(parallel_state.seq_data_group) > 1:
                    torch.distributed.all_reduce(loss_sum, op=torch.distributed.ReduceOp.SUM, group=parallel_state.seq_data_group)
                logged_loss = loss_sum / total_num_tokens
            if args.clip_grad is not None and args.clip_grad > 0:
                clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()
            optimizer.zero_grad()
            ed_event.record()
            torch.cuda.synchronize()
            # torch.cuda.empty_cache()
            delta_time = st_event.elapsed_time(ed_event)
            mem_after_opt = torch.cuda.memory_allocated()
            if parallel_state.sp_rank==0 and args.verbose:
                print(f"[rank {local_rank}] After optimizer step, Mem", mem_after_opt / (1024)**3, "GB")
            if parallel_state.sp_rank == 0 and parallel_state.pp_next_rank == None:
                print_loss(args, logged_loss, ep, iter - 1, delta_time / 1000)
            if args.rank == torch.distributed.get_world_size() - 1 and logged_loss is not None:
                global_step = ep * args.train_iters + (iter - 1)
                loss_monitor.record(ep, iter - 1, global_step, float(logged_loss.item()), delta_time / 1000)
                loss_monitor.flush()
            if parallel_state.sp_rank == 0 and args.verbose:
                print(f'[rank {local_rank}] Pipeline Stage %d : Peak after_fwd: %.3f, Peak total %.3f GB'% (parallel_state.pp_rank, tot_after_fwd_mem, tot_peak_mem))
            if args.profile_mode == "pipe":
                process_pipe_log(log_dir, iter)
                if parallel_state.sp_rank == 0:
                    utils.pipe_log_file = open(os.path.join(log_dir, f"iter_{iter}_pp_{parallel_state.pp_rank}.log"), "w")   
            if iter > 1:         
                tot_time += delta_time / 1000
            loss_value = -1.0
            if logged_loss is not None:
                loss_value = float(logged_loss.item())

            should_save_interval = (
                args.save_interval is not None
                and args.save_interval > 0
                and train_step > 0
                and train_step % args.save_interval == 0
            )
            should_stop = iter >= args.train_iters
            should_save_final = should_stop and ep == args.epochs - 1
            if should_save_interval or should_save_final:
                loss_tensor = torch.tensor(loss_value, device="cuda", dtype=torch.float32)
                torch.distributed.all_reduce(loss_tensor, op=torch.distributed.ReduceOp.MAX)
                save_loss_value = loss_tensor.item()
                checkpoint_dir = get_checkpoint_step_dir(
                    args,
                    checkpoint_run_id,
                    ep,
                    train_step,
                    save_loss_value,
                )
                save_model_checkpoint(
                    model,
                    args,
                    checkpoint_dir,
                    train_step,
                    save_loss_value,
                )
                if args.rank == 0:
                    print(f"Saved checkpoint to {checkpoint_dir}")
            if iter >= args.train_iters and ep == args.epochs - 1:
                dataloader.reset_runtime_state()
                if local_rank == torch.distributed.get_world_size() - 1:
                    loss_monitor.flush()
                if torch.distributed.get_rank() == 0:
                    completed_iters = max(iter - 1, 0)
                    avg_time = tot_time / completed_iters if completed_iters > 0 else 0.0
                    print(
                        f"Total Execution Time of {completed_iters} iterations: {tot_time} s, Average {avg_time} s"
                    )
                torch.distributed.destroy_process_group()
                exit(0)
            if iter >= args.train_iters:
                break
        dataloader.reset_runtime_state()

if __name__ == '__main__':
    args = initialize_distributed()
    set_seed()
    train(args)
