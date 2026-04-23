"""
given a list of seqlen(int), output a list of ScheduleMetaData
"""
from .costmodel import CostModel
from .scheduler import Scheduler
from .splitter import Splitter
from typing import List
from utils import ScheduleMetaData, Operate, SeqChunkMetaData, SplitType, ScheduleType, parallel_state

class Solver:
    def __init__(self, args, show_splits = False, show_schedules = False):
        self.args = args
        self.costmodel = CostModel(model_name = args.model_name, max_seqlen= args.seq_length, 
                                   sp_deg=args.sp_deg, pp_deg=args.pp_deg, memory_capacity_gb=args.memory_capacity_gb,
                                    dp_type=args.dp_type, mixed_precision=args.mixed_precision,
                                    local_rank= 0 if not hasattr(args, "local_rank") else args.local_rank)
        self.splitter = Splitter(self.costmodel, args)
        self.scheduler = Scheduler(self.costmodel, args)
        self.show_splits = show_splits
        self.show_schedules = show_schedules

    def _normalize_batch(self, batch):
        if len(batch) == 0:
            return [], []
        first = batch[0]
        if isinstance(first, dict):
            return [int(sample["seqlen"]) for sample in batch], [int(sample["seq_id"]) for sample in batch]
        if isinstance(first, (tuple, list)) and len(first) >= 2:
            return [int(sample[1]) for sample in batch], [int(sample[0]) for sample in batch]
        return [int(seqlen) for seqlen in batch], list(range(len(batch)))

    def _apply_sequence_ids(self, chunk_metas: List[SeqChunkMetaData], sequence_ids: List[int]):
        for chunk_meta in chunk_metas:
            if chunk_meta.sequence_ids_cpu is None:
                raise RuntimeError("chunk_meta.sequence_ids_cpu must be set before remapping sequence ids.")
            chunk_meta.sequence_ids_cpu = [int(sequence_ids[local_id]) for local_id in chunk_meta.sequence_ids_cpu]
        return chunk_metas

    def _solve_impl(self, batch):
        seqlens, sequence_ids = self._normalize_batch(batch)
        final_ckpt_layer = -1
        final_chunk_num = -1
        info_str = "-" * 30 + "Tuning Info" + "-" * 30 + '\n'
        if self.costmodel.pp_deg == 1:
            max_ckpt_layer = self.costmodel.n_layer - 1 if self.args.autotune_ckpt_layer else 0
            min_time = 1e10
            for ckpt_layer in range(0, max_ckpt_layer + 1, 4):
                if parallel_state.pp_rank == 0 and parallel_state.sp_rank == 0:
                    info_str += f"Tuning num_chunk {1}, ckpt_layer {ckpt_layer}, "
                chunk_metas_ = self._apply_sequence_ids(
                    self.splitter.split(seqlens, num_chunks=1, ckpt_layer=ckpt_layer),
                    sequence_ids,
                )
                tot_token = sum(seqlens)
                ours_total = sum(chunk_meta.token_count for chunk_meta in chunk_metas_)
                assert tot_token == ours_total
                global_schedule_metas_ = self.scheduler.global_schedule(chunk_metas_, ckpt_layer)
                if len(global_schedule_metas_) == 0:
                    if parallel_state.pp_rank == 0 and parallel_state.sp_rank == 0:
                        info_str += "Infeasible\n"
                    continue
                events = self.costmodel.construct_events_no_p2p(global_schedule_metas_)
                exec_time = max(_[-1][-1] for _ in events)
                if parallel_state.pp_rank == 0 and parallel_state.sp_rank == 0:
                    info_str += f"Execution Time {exec_time}\n"
                if exec_time < min_time:
                    min_time = exec_time
                    final_chunk_num = 1
                    final_ckpt_layer = ckpt_layer
        else:
            assert self.args.split_type == SplitType.DYNAMIC_SPLIT
            pp_deg = self.costmodel.pp_deg
            min_time = 1e10
            prev_num_chunk_best_time = None
            for num_chunk in range(1, pp_deg + 4):
                max_ckpt_layer = 0 if not self.args.autotune_ckpt_layer else self.costmodel.n_layer - 1
                cur_num_chunk_best_time = None
                for ckpt_layer in range(0, max_ckpt_layer + 1, 4):
                    if parallel_state.pp_rank == 0 and parallel_state.sp_rank == 0:
                        info_str += f"Tuning num_chunk {num_chunk}, ckpt_layer {ckpt_layer}, "
                    chunk_metas_ = self._apply_sequence_ids(
                        self.splitter.split(seqlens, num_chunk, ckpt_layer),
                        sequence_ids,
                    )
                    tot_token = sum(seqlens)
                    ours_total = sum(chunk_meta.token_count for chunk_meta in chunk_metas_)
                    assert tot_token == ours_total
                    global_schedule_metas_ = self.scheduler.global_schedule(chunk_metas_, ckpt_layer)
                    if len(global_schedule_metas_) == 0:
                        if parallel_state.pp_rank == 0 and parallel_state.sp_rank == 0:
                            info_str += "Infeasible\n"
                        continue
                    events = self.costmodel.construct_events_no_p2p(global_schedule_metas_)
                    exec_time = max(_[-1][-1] for _ in events)
                    if cur_num_chunk_best_time is None or exec_time < cur_num_chunk_best_time:
                        cur_num_chunk_best_time = exec_time
                    if exec_time < min_time:
                        min_time = exec_time
                        final_ckpt_layer = ckpt_layer
                        final_chunk_num = num_chunk
                    if parallel_state.pp_rank == 0 and parallel_state.sp_rank == 0:
                        info_str += f"Execution Time {exec_time}\n"
                if cur_num_chunk_best_time is None:
                    continue
                if (
                    prev_num_chunk_best_time is not None
                    and cur_num_chunk_best_time >= prev_num_chunk_best_time
                ):
                    if parallel_state.pp_rank == 0 and parallel_state.sp_rank == 0:
                        info_str += (
                            f"Early stop num_chunk search at {num_chunk}: "
                            f"best time {cur_num_chunk_best_time} >= previous best {prev_num_chunk_best_time}\n"
                        )
                    break
                prev_num_chunk_best_time = cur_num_chunk_best_time

        if final_chunk_num == -1 or final_ckpt_layer == -1:
            raise RuntimeError("There is no sufficient memory to run!")

        from copy import deepcopy

        chunk_metas = self._apply_sequence_ids(
            self.splitter.split(seqlens, final_chunk_num, final_ckpt_layer),
            sequence_ids,
        )
        final_global_schedule_metas = self.scheduler.global_schedule(deepcopy(chunk_metas), final_ckpt_layer)
        _, peak_mems = self.costmodel.simulate_globally(final_global_schedule_metas)
        executable_global_schedule_metas = []
        if self.costmodel.pp_deg > 1:
            for pp_rank in range(self.costmodel.pp_deg):
                executable_global_schedule_metas.append(
                    self.scheduler.insert_send_recv_call_back(pp_rank, final_global_schedule_metas)
                )
        else:
            executable_global_schedule_metas = final_global_schedule_metas

        split_str = ""
        if self.show_splits and parallel_state.pp_rank == 0 and parallel_state.sp_rank == 0:
            split_str = "-" * 30 + 'Chunk Info' + '-' * 30 + '\n'
            rank0_schedule_metas = executable_global_schedule_metas[0]
            for schedule_meta in rank0_schedule_metas:
                if schedule_meta.op == Operate.FWD:
                    chunk_meta = schedule_meta.chunk_meta
                    _fwd_time = self.costmodel.cost(chunk_meta, op=Operate.FWD, ckpt_layer=schedule_meta.ckpt_layer)
                    _bwd_time = self.costmodel.cost(chunk_meta, op=Operate.BWD, ckpt_layer=schedule_meta.ckpt_layer)
                    _tot_time = _fwd_time + _bwd_time
                    mem_act = self.costmodel.cost_act(
                        chunk_meta,
                        schedule_meta.ckpt_layer,
                        include_kv_grad=False,
                        include_logits=self.costmodel.pp_deg == 1,
                    )
                    split_str += (
                        f"seq_id {chunk_meta.sequence_id}, \t"
                        f"offset {chunk_meta.offset}, \t"
                        f"token_num {chunk_meta.token_count}, \t"
                        f"ckpt_layer {schedule_meta.ckpt_layer}, \t"
                        f"fwd {_fwd_time:.4f}s, \t"
                        f"bwd {_bwd_time:.4f}s, \t"
                        f"tot_comp {_tot_time:.4f}s, \t"
                        f"act {mem_act:.4f} GB\n"
                    )
            split_str += "-" * 25 + "Simulated Exec Time & Peak Memory" + '-' * 25 + '\n'

        p2p_time = sum(
            self.costmodel.cost_comm_p2p(schedule_meta.chunk_meta if schedule_meta.chunk_meta else schedule_meta.recv_chunk_meta)
            if schedule_meta.op not in [Operate.FWD, Operate.BWD] else 0
            for local_schedule_metas in executable_global_schedule_metas
            for schedule_meta in local_schedule_metas
        )
        tot_time = min_time + p2p_time
        if parallel_state.pp_rank == 0 and parallel_state.sp_rank == 0:
            split_str += f"Estimated Total Execution of All Chunks: {tot_time} s\n"
            split_str += f"Estimated Peak Memory Allocated: {peak_mems} GB"
            import utils
            utils.data_info.append(info_str + split_str)
        return executable_global_schedule_metas

    def solve(self, batch):
        final_global_schedule_metas = self.solve_globally(batch)
        return final_global_schedule_metas[parallel_state.pp_rank]

    def solve_globally(self, batch):
        return self._solve_impl(batch)
    
    def simulate(self, batch: List[int], show_splits = False, show_schedules=False, autotune_chunksize=False, autotune_ckpt_layer=False):
        global_events = []
        tot_p2p_time = 0
        for _ in range(self.costmodel.pp_deg):
            global_events.append([])
        global_peak_mems = [0]* self.costmodel.pp_deg
        seqlens = batch
        st_time = 0
        final_ckpt_layer = -1
        final_chunk = -1
        print("-"*32 + 'Tuning Info' + '-'*32)
        if not autotune_chunksize or self.costmodel.pp_deg == 1:
            final_chunk = self.costmodel.pp_deg + 1
            if not autotune_ckpt_layer:
                print(f"Tuning num_chunk {1}, ckpt_layer {0},", end=" ")
                chunk_metas = self.splitter.split(seqlens, 1, 0)
                p2p_time = sum(self.costmodel.cost_comm_p2p(chunk_meta) for chunk_meta in chunk_metas) if self.costmodel.pp_deg > 1 else 0
                tot_token = sum(seqlens)
                ours_total = sum(chunk_meta.token_count for chunk_meta in chunk_metas)
                assert tot_token == ours_total
                global_schedule_metas = self.scheduler.global_schedule(chunk_metas, 0)
                events = self.costmodel.construct_events_no_p2p(global_schedule_metas)
                exec_time = max(_[-1][-1] for _ in events)
                if len(global_schedule_metas) != 0:
                    final_ckpt_layer = 0
                print(f"Execution Time {exec_time}")
            else:
                best_ckpt_layer = -1
                min_time = 1e10
                for ckpt_layer in range(self.costmodel.n_layer):
                    print(f"Tuning num_chunk {1}, ckpt_layer {ckpt_layer},", end=" ")
                    chunk_metas_ = self.splitter.split(seqlens, 1, ckpt_layer)
                    p2p_time_ = sum(self.costmodel.cost_comm_p2p(chunk_meta) for chunk_meta in chunk_metas_) if self.costmodel.pp_deg > 1 else 0
                    tot_token = sum(seqlens)
                    ours_total = sum(chunk_meta.token_count for chunk_meta in chunk_metas_)
                    assert tot_token == ours_total
                    global_schedule_metas_ = self.scheduler.global_schedule(chunk_metas_, ckpt_layer)
                    if len(global_schedule_metas_) == 0:
                        print("Infeasible")
                        continue
                    events = self.costmodel.construct_events_no_p2p(global_schedule_metas_)
                    exec_time = max(_[-1][-1] for _ in events)
                    print(f"Execution Time {exec_time}")
                    if exec_time < min_time:
                        global_schedule_metas = global_schedule_metas_
                        chunk_metas = chunk_metas_
                        min_time = exec_time
                        p2p_time = p2p_time_
                        best_ckpt_layer = ckpt_layer
                final_ckpt_layer = best_ckpt_layer     
        else:
            assert self.args.split_type == SplitType.DYNAMIC_SPLIT
            pp_deg = self.costmodel.pp_deg
            min_time = 1e10
            best_chunk = -1
            best_ckpt_layer = -1
            prev_num_chunk_best_time = None
            for num_chunk in range(1, pp_deg + 3):
                max_ckpt_layer = 0 if not autotune_ckpt_layer else self.costmodel.n_layer - 1
                cur_num_chunk_best_time = None
                for ckpt_layer in range(0, max_ckpt_layer + 1): 
                    print(f"Tuning num_chunk {num_chunk}, ckpt_layer {ckpt_layer},", end=" ")
                    chunk_metas_ = self.splitter.split(seqlens, num_chunk, ckpt_layer)
                    tot_token = sum(seqlens)
                    ours_total = sum(chunk_meta.token_count for chunk_meta in chunk_metas_)
                    assert tot_token == ours_total
                    p2p_time_ = sum(self.costmodel.cost_comm_p2p(chunk_meta) for chunk_meta in chunk_metas_) if self.costmodel.pp_deg > 1 else 0
                    global_schedule_metas_ = self.scheduler.global_schedule(chunk_metas_, ckpt_layer)
                    if len(global_schedule_metas_) == 0:
                        print("Infeasible")
                        continue
                    events = self.costmodel.construct_events_no_p2p(global_schedule_metas_)
                    exec_time = max(_[-1][-1] for _ in events)
                    if cur_num_chunk_best_time is None or exec_time < cur_num_chunk_best_time:
                        cur_num_chunk_best_time = exec_time
                    print(f"Execution Time {exec_time}")
                    if exec_time < min_time:
                        global_schedule_metas = global_schedule_metas_
                        chunk_metas = chunk_metas_
                        best_chunk = num_chunk
                        best_ckpt_layer = ckpt_layer
                        min_time = exec_time
                        p2p_time = p2p_time_
                if cur_num_chunk_best_time is None:
                    continue
                if (
                    prev_num_chunk_best_time is not None
                    and cur_num_chunk_best_time >= prev_num_chunk_best_time
                ):
                    print(
                        f"Early stop num_chunk search at {num_chunk}: "
                        f"best time {cur_num_chunk_best_time} >= previous best {prev_num_chunk_best_time}"
                    )
                    break
                prev_num_chunk_best_time = cur_num_chunk_best_time

            final_ckpt_layer = best_ckpt_layer
            final_chunk = best_chunk
        if final_ckpt_layer == -1 or final_chunk == -1:
            raise RuntimeError("Out of Memory")

        if show_splits:
            print(f"-" * 30 + 'Chunk Info' + '-'*30)
            for schedule_meta in global_schedule_metas[0]:
                if schedule_meta.op == Operate.FWD:
                    chunk_meta = schedule_meta.chunk_meta
                    fwd_time = self.costmodel.cost(chunk_meta, op=Operate.FWD, ckpt_layer=schedule_meta.ckpt_layer)
                    bwd_time = self.costmodel.cost(chunk_meta, op=Operate.BWD, ckpt_layer=schedule_meta.ckpt_layer)
                    tot_time = fwd_time + bwd_time
                    mem_act = self.costmodel.cost_act(chunk_meta, final_ckpt_layer, include_logits=False)
                    print(f"seq_id {chunk_meta.sequence_id}\t, offset {chunk_meta.offset}\t, token_num {chunk_meta.token_count},\t ckpt_layer {schedule_meta.ckpt_layer}\t, fwd {fwd_time:.4f}s\t, bwd {bwd_time:.4f}s\t, tot_comp {tot_time:.4f}s\t, act {mem_act:.4f} GB")
            chunk_times = []
            chunk_tokens = []
            for schedule_meta in global_schedule_metas[0]:
                if schedule_meta.op == Operate.FWD:
                    chunk_meta = schedule_meta.chunk_meta
                    if chunk_meta.is_last_chunk and chunk_meta.offset == 0:
                        bwd_time = self.costmodel.cost(chunk_meta, op=Operate.BWD, ckpt_layer=final_ckpt_layer)
                        chunk_times.append(bwd_time)
                        chunk_tokens.append(chunk_meta.token_count)
            print("-"*25 + 'Simulated Exec Time & Peak Memory' + '-' * 25)

        if show_schedules:
            rk = 0
            for i, local_schedule_metas in enumerate(global_schedule_metas):
                print(f"[Pipeline Rank {rk}] schedule list:")
                cur_mem, peak_mem = self.costmodel.model_states, self.costmodel.model_states
                include_logits = i == len(global_schedule_metas) - 1
                for schedule_meta in local_schedule_metas:
                    time_cost, mem_act, peak_mem_ = self.costmodel.cost_schedule_meta(schedule_meta, schedule_meta.ckpt_layer, include_logits=include_logits)
                    peak_mem = max(peak_mem, cur_mem + peak_mem_)
                    cur_mem += mem_act
                    print(f"{schedule_meta.op}\t, seq_id {schedule_meta.chunk_meta.sequence_id}\t, offset {schedule_meta.chunk_meta.offset}\t, " +
                        f"token_num {schedule_meta.chunk_meta.token_count}\t, cur_mem {cur_mem:.4f} GB\t, peak_mem {peak_mem:.4f} GB\t, time {time_cost:.4f} s"
                        )
                print("-"*20)
                rk += 1
        events, peak_mems = self.costmodel.simulate_globally(global_schedule_metas) #List [(ScheduleMetaData, start_time, end_time)]'
        tot_time = []
        for local_events in events:
            tot_time.append(local_events[-1][-1])        
        global_peak_mems = [max(a,b) for a,b in zip(global_peak_mems, peak_mems)]
        i = 0
        for local_events in events:
            tmp = [(event[0], event[1] + st_time, event[2] + st_time) for event in local_events]
            global_events[i].extend(tmp)
            i += 1
        st_time += max(tot_time)
        tot_p2p_time += p2p_time
        print(f"Estimated Execution Time: {st_time} s, Peak Memory: {peak_mems} GB, P2P Time: {tot_p2p_time} s")
        return global_events
