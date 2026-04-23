import torch
import numpy as np
import torch.distributed
from .metadata import ScheduleMetaData, Operate
from .mpu import parallel_state, register_backward_hook, pipe_log_file, anchor_event
from .config import mixed_precision_dtype
import time
import os
import json
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from collections import defaultdict
from .metadata import SplitType, ScheduleType

def print_loss(args, loss, ep, iter, time):
    if loss is None:
        return
    if isinstance(loss, (list, tuple)): # Average loss of each microbatch
        if len(loss) == 0:
            return
        if isinstance(loss[0], torch.Tensor):
            loss = np.mean([l.item() for l in loss])
        else:
            loss = np.mean(loss)
    else:
        loss = loss.item() if isinstance(loss, torch.Tensor) else loss
    print('[Epoch %d] (Iteration %d): Loss = %.3f, Time = %.3f s'% (ep,iter,loss, time))


class LossMonitor:
    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        self.history = []

    def record(self, epoch: int, step_in_epoch: int, global_step: int, loss: float, elapsed_time: float):
        self.history.append(
            {
                "epoch": int(epoch),
                "step_in_epoch": int(step_in_epoch),
                "global_step": int(global_step),
                "loss": float(loss),
                "time_seconds": float(elapsed_time),
            }
        )

    def flush(self):
        if len(self.history) == 0:
            return
        os.makedirs(self.run_dir, exist_ok=True)
        json_path = os.path.join(self.run_dir, "loss_history.json")
        csv_path = os.path.join(self.run_dir, "loss_history.csv")
        png_path = os.path.join(self.run_dir, "loss_curve.png")
        with open(json_path, "w") as f:
            json.dump(self.history, f, indent=2)
        with open(csv_path, "w") as f:
            f.write("epoch,step_in_epoch,global_step,loss,time_seconds\n")
            for item in self.history:
                f.write(
                    f"{item['epoch']},{item['step_in_epoch']},{item['global_step']},"
                    f"{item['loss']},{item['time_seconds']}\n"
                )

        plt.figure(figsize=(8, 4.5))
        plt.plot(
            [item["global_step"] for item in self.history],
            [item["loss"] for item in self.history],
            marker="o",
            linewidth=2,
        )
        plt.xlabel("Global Step")
        plt.ylabel("Loss")
        plt.title("Training Loss")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(png_path, dpi=180)
        plt.close()


def execute_fwd(model, schedule_meta: ScheduleMetaData):
    import utils
    from utils import pipe_log_file
    if pipe_log_file:
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        st_event.record()
        torch.cuda.synchronize()
        fwd_st = anchor_event.elapsed_time(st_event)
        pipe_log_file.write(f"{schedule_meta.op} start at {fwd_st/1000} s\n")
    if schedule_meta.op == Operate.FWD and schedule_meta.bwd_schedule_meta == None:
        raise RuntimeError("FWD Schedule must have a backward schedule attribute")
    utils.cur_chunk_meta = schedule_meta.chunk_meta
    assert schedule_meta.input != None
    if parallel_state.pp_prev_rank != None:
        schedule_meta.input.requires_grad_()
        schedule_meta.input.retain_grad()
    out = model(schedule_meta)
    if schedule_meta.bwd_schedule_meta != None:
        schedule_meta.bwd_schedule_meta.output = out
        if parallel_state.pp_prev_rank != None:
            schedule_meta.bwd_schedule_meta.input = schedule_meta.input
    if schedule_meta.send_schedule_meta != None:
        schedule_meta.send_schedule_meta.input = out
    if pipe_log_file:
        ed_event.record()
        torch.cuda.synchronize()
        delta = st_event.elapsed_time(ed_event) / 1000
        fwd_ed = anchor_event.elapsed_time(ed_event)
        pipe_log_file.write(f"{schedule_meta.op} end at {fwd_ed/1000} s, duration {(fwd_ed - fwd_st)/1000} s\n")
    # print(schedule_meta.op, delta, "s")
    return out


def _scale_last_stage_loss_for_seq_data_parallel(
    output: torch.Tensor, schedule_meta: ScheduleMetaData
) -> torch.Tensor:
    from .mpu import args

    if parallel_state.pp_next_rank is not None:
        return output
    seq_data_parallel_size = torch.distributed.get_world_size(parallel_state.seq_data_group)
    if seq_data_parallel_size <= 1:
        scale = 1.0
    else:
        scale = float(seq_data_parallel_size)
    if args.mixed_precision == "fp16":
        global_batch_tokens = int(schedule_meta.global_batch_tokens)
        if global_batch_tokens <= 0:
            raise RuntimeError("schedule_meta.global_batch_tokens must be positive for fp16 token loss scaling.")
        scale /= float(global_batch_tokens)
    return output * scale

def execute_bwd(model, schedule_meta: ScheduleMetaData):
    import utils
    from utils import pipe_log_file
    if pipe_log_file:
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        st_event.record()
        torch.cuda.synchronize()
        bwd_st = anchor_event.elapsed_time(st_event)
        pipe_log_file.write(f"{schedule_meta.op} start at {bwd_st/1000} s\n")
    utils.cur_chunk_meta = schedule_meta.chunk_meta
    assert schedule_meta.output != None
    if parallel_state.pp_next_rank != None:
        assert schedule_meta.output_grad != None
    register_backward_hook(model)
    backward_output = _scale_last_stage_loss_for_seq_data_parallel(schedule_meta.output, schedule_meta)
    torch.autograd.backward(backward_output, schedule_meta.output_grad)
    if schedule_meta.send_schedule_meta != None:
        schedule_meta.send_schedule_meta.input = schedule_meta.input.grad
    if pipe_log_file:
        ed_event.record()
        torch.cuda.synchronize()
        delta = st_event.elapsed_time(ed_event) / 1000
        bwd_ed = anchor_event.elapsed_time(ed_event)
        pipe_log_file.write(f"{schedule_meta.op} end at {bwd_ed/1000} s, duration {(bwd_ed - bwd_st)/1000} s\n")
    # print(schedule_meta.op, delta, "s")

def execute_send(schedule_meta: ScheduleMetaData):
    assert schedule_meta.input != None
    from utils import pipe_log_file
    if pipe_log_file:
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        st_event.record()
        torch.cuda.synchronize()
        send_st = anchor_event.elapsed_time(st_event)
        pipe_log_file.write(f"{schedule_meta.op} start at {send_st/1000} s\n")
    ops = []
    if schedule_meta.op == Operate.SEND_FWD:
        ops.append(torch.distributed.P2POp(
            torch.distributed.isend,
            schedule_meta.input, parallel_state.pp_next_rank
            ))
        # req = torch.distributed.isend(schedule_meta.input, parallel_state.pp_next_rank)
    elif schedule_meta.op == Operate.SEND_BWD:
        ops.append(torch.distributed.P2POp(
            torch.distributed.isend,
            schedule_meta.input, parallel_state.pp_prev_rank
        ))
        # req = torch.distributed.isend(schedule_meta.input, parallel_state.pp_prev_rank)
    reqs = torch.distributed.batch_isend_irecv(ops)
    for req in reqs:
        req.wait()
    if pipe_log_file:
        ed_event.record()
        torch.cuda.synchronize()
        send_ed = anchor_event.elapsed_time(ed_event)
        pipe_log_file.write(f"{schedule_meta.op} end at {send_ed/1000} s\n")
    # print(f"[rank {torch.distributed.get_rank()}] profiled send bandwith",schedule_meta.input.numel() * schedule_meta.input.element_size() / (1024)**2 / st_event.elapsed_time(ed_event), "GB/s")


def execute_recv(schedule_meta: ScheduleMetaData):
    from .mpu import args
    dtype = mixed_precision_dtype(args.mixed_precision)
    tensor_shape = (
        schedule_meta.recv_chunk_meta.token_count // parallel_state.sp_deg,
        args.hidden_size,
    )
    recv_tensor = torch.empty(tensor_shape, dtype=dtype, device="cuda")
    ops = []
    from utils import pipe_log_file
    if pipe_log_file:
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        st_event.record()
        torch.cuda.synchronize()
        recv_st = anchor_event.elapsed_time(st_event)
        pipe_log_file.write(f"{schedule_meta.op} start at {recv_st/1000} s\n")
    if schedule_meta.op == Operate.RECV_FWD:
        # req = torch.distributed.irecv(recv_tensor, parallel_state.pp_prev_rank)
        ops.append(torch.distributed.P2POp(
            torch.distributed.irecv,
            recv_tensor, parallel_state.pp_prev_rank
        ))
        for fwd_schedule_meta in schedule_meta.fwd_schedule_metas:
            fwd_schedule_meta.input = recv_tensor
    if schedule_meta.op == Operate.RECV_BWD:
        # req = torch.distributed.irecv(recv_tensor, parallel_state.pp_next_rank)
        ops.append(torch.distributed.P2POp(
            torch.distributed.irecv, 
            recv_tensor, parallel_state.pp_next_rank
        ))
        schedule_meta.bwd_schedule_meta.output_grad = recv_tensor
    # req.wait()
    reqs = torch.distributed.batch_isend_irecv(ops)
    for req in reqs:
        req.wait()
    if pipe_log_file:
        ed_event.record()
        torch.cuda.synchronize()
        recv_ed = anchor_event.elapsed_time(ed_event)
        pipe_log_file.write(f"{schedule_meta.op} end at {recv_ed/1000} s\n")

def execute_send_recv(schedule_meta: ScheduleMetaData):
    from .mpu import args
    dtype = mixed_precision_dtype(args.mixed_precision)
    tensor_shape = (
        schedule_meta.recv_chunk_meta.token_count // parallel_state.sp_deg,
        args.hidden_size,
    )
    recv_tensor = torch.empty(tensor_shape, dtype=dtype, device="cuda")
    assert schedule_meta.input != None
    ops = []
    from utils import pipe_log_file
    if pipe_log_file:
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        st_event.record()
        torch.cuda.synchronize()
        send_recv_st = anchor_event.elapsed_time(st_event)
        pipe_log_file.write(f"{schedule_meta.op} start at {send_recv_st/1000} s\n")
    if schedule_meta.op == Operate.SEND_FWD_RECV_BWD:
        send_op = torch.distributed.P2POp(
            torch.distributed.isend,
            schedule_meta.input,
            parallel_state.pp_next_rank
        )
        recv_op = torch.distributed.P2POp(
            torch.distributed.irecv,
            recv_tensor,
            parallel_state.pp_next_rank
        )
    elif schedule_meta.op == Operate.SEND_BWD_RECV_FWD:
        send_op = torch.distributed.P2POp(
            torch.distributed.isend,
            schedule_meta.input,
            parallel_state.pp_prev_rank
        )
        recv_op = torch.distributed.P2POp(
            torch.distributed.irecv,
            recv_tensor,
            parallel_state.pp_prev_rank
        ) 
    elif schedule_meta.op == Operate.SEND_FWD_RECV_FWD:
        send_op = torch.distributed.P2POp(
            torch.distributed.isend,
            schedule_meta.input,
            parallel_state.pp_next_rank
        )
        recv_op = torch.distributed.P2POp(
            torch.distributed.irecv,
            recv_tensor,
            parallel_state.pp_prev_rank
        ) 
    elif schedule_meta.op == Operate.SEND_BWD_RECV_BWD:
        send_op = torch.distributed.P2POp(
            torch.distributed.isend,
            schedule_meta.input,
            parallel_state.pp_prev_rank
        )
        recv_op = torch.distributed.P2POp(
            torch.distributed.irecv,
            recv_tensor,
            parallel_state.pp_next_rank
        ) 

    ops = [send_op, recv_op]
    reqs = torch.distributed.batch_isend_irecv(ops)
    for req in reqs:
        req.wait()
    if pipe_log_file:
        ed_event.record()
        torch.cuda.synchronize()
        send_recv_ed = anchor_event.elapsed_time(ed_event)
        pipe_log_file.write(f"{schedule_meta.op} end at {send_recv_ed/1000} s\n")
    if schedule_meta.op == Operate.SEND_FWD_RECV_BWD or schedule_meta.op == Operate.SEND_BWD_RECV_BWD:
        schedule_meta.bwd_schedule_meta.output_grad = recv_tensor
    elif schedule_meta.op == Operate.SEND_BWD_RECV_FWD or schedule_meta.op == Operate.SEND_FWD_RECV_FWD:
        for fwd_schedule_meta in schedule_meta.fwd_schedule_metas:
            fwd_schedule_meta.input = recv_tensor

    # print(f"[rank {torch.distributed.get_rank()}] profiled send/recv bandwith",recv_tensor.numel() * recv_tensor.element_size() / (1024)**2 / st_event.elapsed_time(ed_event), "GB/s")


def get_log_file(args):
    if parallel_state.pp_rank == 0 and parallel_state.sp_rank == 0:
        cur_time = time.localtime()
        dir_name = "%d_%d_%d_%d_%d_%s_%s_pp%d_sp%d_%s_bsz%d_maxlen%d_[%s_%s]"%(cur_time.tm_year, cur_time.tm_mon, cur_time.tm_mday, 
                                                    cur_time.tm_hour, cur_time.tm_min, args.model_name, 
                                                    f"{args.profile_mode}", parallel_state.pp_deg,parallel_state.sp_deg, args.dataset, 
                                                    args.global_train_batch_size, args.seq_length, 
                                                    str(args.split_type), str(args.schedule_type)
                                                    )
        if not os.path.exists("./infiniPipe/profiler/logs"):
            os.makedirs("./infiniPipe/profiler/logs")
        if not os.path.exists("./infiniPipe/profiler/logs/" + dir_name):
            os.makedirs("./infiniPipe/profiler/logs/" + dir_name)
        dir_name = "./infiniPipe/profiler/logs/" + dir_name
        obj_list = [dir_name]
        torch.distributed.broadcast_object_list(obj_list, src = 0, group=parallel_state.pp_group)
        log_file = open(os.path.join(dir_name, f"iter_0_pp_{parallel_state.pp_rank}.log"), "w")
        return log_file, dir_name
    elif parallel_state.sp_rank == 0:
        obj_list = [None]
        torch.distributed.broadcast_object_list(obj_list, src = 0, group=parallel_state.pp_group)
        log_file = open(os.path.join(obj_list[0], f"iter_0_pp_{parallel_state.pp_rank}.log"), "w")
        return log_file, obj_list[0]
    else:
        return None, None



def parse_log_file(file_path):
    operations = []
    with open(file_path, 'r') as file:
        for line in file:
            if "Operate." in line:
                parts = line.split()
                operation_name = parts[0].split('.')[1]
                time_type = parts[1]
                time = float(parts[3])
                if ("SEND" in operation_name or "RECV" in operation_name):
                    operation_name = "P2P"
                operations.append((operation_name, time_type, time))
    return operations

def get_operation_color(op_name, pastel_colors):
    if "SEND" in op_name or "RECV" in op_name:
        return "white"
    elif op_name == "FWD":
        return "blue"
    elif op_name == "BWD":
        return "red"
    else:
        return "white"

def plot_pipeline(directory, iter):
    fig, ax = plt.subplots(figsize=(12, 8))
    rank_files = sorted([f for f in os.listdir(directory) if f"iter_{iter}" in f], key=lambda x: x.split('pp_')[-1])
    
    pastel_colors = list(mcolors.TABLEAU_COLORS.values())
    pastel_index = 0
    
    operation_colors = {}
    legend_handles = []
    
    for rank, file_name in enumerate(rank_files):
        file_path = os.path.join(directory, file_name)
        operations = parse_log_file(file_path)
        
        for op_name, time_type, time in operations:
            if time_type == "start":
                start_time = time
            elif time_type == "end":
                end_time = time
                color = get_operation_color(op_name, pastel_colors)
                ax.barh(rank, end_time - start_time, left=start_time, color=color, label=op_name)
                if op_name not in operation_colors:
                    operation_colors[op_name] = color
                    legend_handles.append(mpatches.Patch(color=color, label=op_name))
                    pastel_index = (pastel_index + 1) % len(pastel_colors)
    
    ax.legend(handles=legend_handles, title="Operations", bbox_to_anchor=(1.05, 1), loc='upper left')
    
    ax.set_title('Pipeline Execution Timeline')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Rank')
    ax.set_yticks(range(len(rank_files)))
    ax.set_yticklabels([f'Rank {i}' for i in range(len(rank_files))])
    
    plt.tight_layout()
    output_file = os.path.join(directory, f"iter_{iter}_timeline.png")
    plt.savefig(output_file, bbox_inches='tight', dpi=300)


def process_pipe_log(log_dir, iter):
    from utils import pipe_log_file
    if pipe_log_file:
        pipe_log_file.close()
    torch.distributed.barrier()
    if parallel_state.pp_rank == 0 and parallel_state.sp_rank == 0:
        plot_pipeline(log_dir, iter - 1)
