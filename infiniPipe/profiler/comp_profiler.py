import json
import math
import os
import traceback

import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy import corrcoef as r2_score

import utils
from utils import Operate, ScheduleMetaData, SeqChunkMetaData, register_backward_hook


class CompProfiler:
    """
        profiles compute time w.r.t (ctx,s1,s2,s3,..), F & B
    """

    def __init__(self, args, model, meta_chunk_size, output_file):
        self.model = model
        self.args = args
        memory_limit_gb = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024 ** 3)
        print("Device Max Memory Profiled:", memory_limit_gb, "GB")
        self.file = open(output_file, "w", encoding="utf-8")
        self.result_dict = {"R^2": {}}
        self.max_seqlen_q = args.seq_length
        self.meta_chunk_size = meta_chunk_size
        self.output_dir = os.path.dirname(output_file)
        self._profile_seq_id = 0
        self.use_synthetic_labels = args.dataset in {"random", "fix_length"}

    def __del__(self):
        if hasattr(self, "file") and not self.file.closed:
            json.dump(self.result_dict, self.file, indent=4, sort_keys=True)
            self.file.close()

    def _next_profile_seq_id(self) -> int:
        seq_id = self._profile_seq_id
        self._profile_seq_id += 1
        return seq_id

    def _prepare_schedule_meta(self, schedule_meta: ScheduleMetaData):
        chunk_meta = schedule_meta.chunk_meta
        if chunk_meta.token_count > 0:
            if self.use_synthetic_labels:
                zeros = np.zeros((chunk_meta.token_count,), dtype=np.int64)
                schedule_meta.set_training_data(zeros, zeros)
            elif schedule_meta.labels_cpu is None or len(schedule_meta.labels_cpu) != chunk_meta.token_count:
                raise RuntimeError(
                    "Profiler requires real input_ids/labels with the current token_count before chunk instantiation."
                )
        schedule_meta.prepare_for_train()

    def _set_profile_cu_seqlens(self, chunk_meta: SeqChunkMetaData, cu_seqlens, sequence_ids=None):
        cu_seqlens_cpu = np.asarray(cu_seqlens, dtype=np.int32)
        seq_count = max(len(cu_seqlens_cpu) - 1, 0)
        if sequence_ids is None:
            base_seq_id = chunk_meta.sequence_ids_cpu[0] if chunk_meta.sequence_ids_cpu else self._next_profile_seq_id()
            sequence_ids = [int(base_seq_id + i) for i in range(seq_count)]
        chunk_meta.sequence_ids_cpu = list(sequence_ids)
        chunk_meta.set_cu_seqlens(cu_seqlens_cpu)

    @staticmethod
    def _is_oom(exc: BaseException) -> bool:
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
        if isinstance(exc, RuntimeError):
            message = str(exc).lower()
            return "out of memory" in message or "cuda error: out of memory" in message
        return False

    def _handle_oom(self, stage: str, **context) -> None:
        context_str = ", ".join(f"{key}={value}" for key, value in context.items())
        suffix = f" ({context_str})" if context_str else ""
        print(f"{stage} hit CUDA OOM{suffix}. Keeping collected samples and stopping this profiling loop.")
        self.model.zero_grad(set_to_none=True)
        utils.cur_chunk_meta = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def cost_fwd(self, ctx_len, cu_seqlens):
        seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
        seqlens[0] += ctx_len
        seqlens_ = seqlens / 1000
        fwd_alpha_1 = self.result_dict["fwd_alpha_1"]
        fwd_alpha_2 = self.result_dict["fwd_alpha_2"]
        fwd_beta = self.result_dict["fwd_beta"]
        ctx_len /= 1000
        cost = torch.sum(fwd_alpha_1 * seqlens_ ** 2 + fwd_alpha_2 * seqlens_).item()
        return cost - fwd_alpha_1 * ctx_len ** 2 - fwd_alpha_2 * ctx_len + fwd_beta

    def cost_bwd(self, ctx_len, cu_seqlens):
        seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
        seqlens[0] += ctx_len
        seqlens_ = seqlens / 1000
        bwd_alpha_1 = self.result_dict["bwd_alpha_1"]
        bwd_alpha_2 = self.result_dict["bwd_alpha_2"]
        bwd_beta = self.result_dict["bwd_beta"]
        ctx_len /= 1000
        cost = torch.sum(bwd_alpha_1 * seqlens_ ** 2 + bwd_alpha_2 * seqlens_).item()
        return cost - bwd_alpha_1 * ctx_len ** 2 - bwd_alpha_2 * ctx_len + bwd_beta

    def cost_act(self, cu_seqlens):
        return int(cu_seqlens[-1]) * self.result_dict["act_per_token"]

    def profile(self):
        self.warmup()
        self.profile_single_sequence()
        self.fit_comp_curv()
        self.profile_multiple_sequences()
        self.profile_single_sequence_with_ctx()
        self.profile_multiple_sequences_with_ctx()
        self.verify()
        return self.result_dict

    def warmup(self):
        print("Profiler Warm Up Begin...")
        input_ids = torch.zeros((100,), dtype=torch.int64, device="cuda")
        cu_seqlens = torch.tensor([0, 100], dtype=torch.int32)
        chunk_meta = SeqChunkMetaData(
            offset=0, cu_seqlens_q_cpu=cu_seqlens, sequence_ids_cpu=[0], use_cache=False, is_last_chunk=True, chunk_rank=0
        )
        schedule_meta = ScheduleMetaData(op=Operate.FWD, chunk_meta=chunk_meta)
        try:
            for i in range(10):
                input_ids = torch.zeros(
                    (min(self.meta_chunk_size * 2 ** i, self.max_seqlen_q),), dtype=torch.int64, device="cuda"
                )
                self._set_profile_cu_seqlens(
                    chunk_meta,
                    torch.tensor([0, min(self.meta_chunk_size * 2 ** i, self.max_seqlen_q)], dtype=torch.int32),
                )
                self._prepare_schedule_meta(schedule_meta)
                utils.cur_chunk_meta = chunk_meta
                schedule_meta.input = input_ids
                loss = self.model(schedule_meta)
                loss.backward()
            chunk_meta.use_cache = True
            for i in range(10):
                input_ids = torch.zeros(
                    (min(self.meta_chunk_size * 2 ** i, self.max_seqlen_q),), dtype=torch.int64, device="cuda"
                )
                self._set_profile_cu_seqlens(
                    chunk_meta,
                    torch.tensor([0, min(self.meta_chunk_size * 2 ** i, self.max_seqlen_q)], dtype=torch.int32),
                )
                self._prepare_schedule_meta(schedule_meta)
                utils.cur_chunk_meta = chunk_meta
                schedule_meta.input = input_ids
                loss = self.model(schedule_meta)
                loss.backward()
        except Exception as exc:
            if self._is_oom(exc):
                self._handle_oom("Profiler warmup", max_seqlen_q=self.max_seqlen_q)
                print("Profiler Warm Up End!")
                return
            print("Profiler warmup failed with traceback:")
            traceback.print_exc()
            raise
        print("Profiler Warm Up End!")

    def align_meta_chunk(self, x):
        return math.ceil(x / self.meta_chunk_size) * self.meta_chunk_size

    def profile_single_sequence(self):
        print("Profiling Single Sequences...")
        self.result_dict["single_seq_fwd"] = {"computation time": {}, "activation memory": {}}
        self.result_dict["single_seq_bwd"] = {"computation time": {}, "maximum memory": {}}
        seqlen = self.meta_chunk_size
        chunk_meta = SeqChunkMetaData(offset=0, sequence_ids_cpu=[0], use_cache=False, is_last_chunk=True, chunk_rank=0)
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        sample_times = 4
        schedule_meta = ScheduleMetaData(op=Operate.FWD, chunk_meta=chunk_meta)
        torch.cuda.reset_peak_memory_stats()
        while seqlen <= self.max_seqlen_q:
            fwd_time, bwd_time = 0, 0
            try:
                for _ in range(sample_times):
                    input_ids = torch.zeros(seqlen, dtype=torch.int64, device="cuda")
                    self._set_profile_cu_seqlens(chunk_meta, torch.tensor([0, seqlen], dtype=torch.int32))
                    self._prepare_schedule_meta(schedule_meta)
                    utils.cur_chunk_meta = chunk_meta
                    print(chunk_meta)
                    st_event.record()
                    before_fwd_mem = torch.cuda.memory_allocated()
                    schedule_meta.input = input_ids
                    loss = self.model(schedule_meta)
                    after_fwd_mem = torch.cuda.memory_allocated()
                    act_mem = (after_fwd_mem - before_fwd_mem) / (1024) ** 3
                    ed_event.record()
                    torch.cuda.synchronize()
                    fwd_time += st_event.elapsed_time(ed_event) / 1000

                    st_event.record()
                    loss.backward()
                    max_mem = torch.cuda.max_memory_allocated() / (1024) ** 3
                    torch.cuda.reset_peak_memory_stats()
                    ed_event.record()
                    torch.cuda.synchronize()
                    bwd_time += st_event.elapsed_time(ed_event) / 1000
                if torch.cuda.max_memory_allocated() >= 0.8 * torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory:
                    break
                fwd_time, bwd_time = fwd_time / sample_times, bwd_time / sample_times
                self.result_dict["single_seq_fwd"]["computation time"][seqlen] = fwd_time
                self.result_dict["single_seq_bwd"]["computation time"][seqlen] = bwd_time
                self.result_dict["single_seq_fwd"]["activation memory"][seqlen] = act_mem
                self.result_dict["single_seq_bwd"]["maximum memory"][seqlen] = max_mem
                if seqlen == self.max_seqlen_q:
                    break
                seqlen = min(seqlen + self.align_meta_chunk(seqlen // 2), self.max_seqlen_q)
            except Exception as exc:
                if self._is_oom(exc):
                    self._handle_oom("Single-sequence profiling", seqlen=seqlen)
                    break
                print(f"Single-sequence profiling failed at seqlen={seqlen} with traceback:")
                traceback.print_exc()
                raise

    def profile_multiple_sequences(self):
        print("Profiling Multiple Sequences...")
        self.result_dict["multi_seqs_fwd"] = {"computation time": {}, "activation memory": {}}
        self.result_dict["multi_seqs_bwd"] = {"computation time": {}, "maximum memory": {}}
        seqlen = self.meta_chunk_size
        chunk_meta = SeqChunkMetaData(offset=0, sequence_ids_cpu=[0], use_cache=False, is_last_chunk=True, chunk_rank=0)
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        schedule_meta = ScheduleMetaData(op=Operate.FWD, chunk_meta=chunk_meta)
        while seqlen <= self.max_seqlen_q:
            bsz = 1
            should_stop = False
            while bsz <= self.max_seqlen_q // seqlen:
                try:
                    input_ids = torch.zeros(seqlen * bsz, dtype=torch.int64, device="cuda")
                    cu_seqlens = torch.arange(bsz + 1, dtype=torch.int32) * seqlen
                    self._set_profile_cu_seqlens(chunk_meta, cu_seqlens)
                    self._prepare_schedule_meta(schedule_meta)
                    estimate_fwd = self.cost_fwd(0, cu_seqlens)
                    estimate_bwd = self.cost_bwd(0, cu_seqlens)
                    estimate_act = self.cost_act(cu_seqlens)
                    print(chunk_meta)
                    st_event.record()
                    before_fwd_mem = torch.cuda.memory_allocated()
                    utils.cur_chunk_meta = chunk_meta
                    schedule_meta.input = input_ids
                    loss = self.model(schedule_meta)
                    after_fwd_mem = torch.cuda.memory_allocated()
                    act_mem = (after_fwd_mem - before_fwd_mem) / (1024) ** 3
                    ed_event.record()
                    torch.cuda.synchronize()
                    fwd_time = st_event.elapsed_time(ed_event) / 1000

                    st_event.record()
                    loss.backward()
                    max_mem = torch.cuda.max_memory_allocated() / (1024) ** 3
                    torch.cuda.reset_peak_memory_stats()
                    ed_event.record()
                    torch.cuda.synchronize()
                    bwd_time = st_event.elapsed_time(ed_event) / 1000
                    key = str((bsz, seqlen))
                    self.result_dict["multi_seqs_fwd"]["computation time"][key] = {"profiled": fwd_time, "estimated": estimate_fwd}
                    self.result_dict["multi_seqs_bwd"]["computation time"][key] = {"profiled": bwd_time, "estimated": estimate_bwd}
                    self.result_dict["multi_seqs_fwd"]["activation memory"][key] = {"profiled": act_mem, "estimated": estimate_act}
                    self.result_dict["multi_seqs_bwd"]["maximum memory"][key] = {"profiled": max_mem}
                    bsz *= 2
                except Exception as exc:
                    if self._is_oom(exc):
                        self._handle_oom("Multi-sequence profiling", seqlen=seqlen, bsz=bsz)
                        should_stop = True
                        break
                    print(f"Multi-sequence profiling failed at seqlen={seqlen}, bsz={bsz} with traceback:")
                    traceback.print_exc()
                    raise
            if should_stop or seqlen == self.max_seqlen_q:
                break
            seqlen = min(seqlen + self.align_meta_chunk(seqlen // 2), self.max_seqlen_q)

    def profile_single_sequence_with_ctx(self):
        print("Profiling Single Sequence With Context...")
        self.result_dict["single_seq_ctx_fwd"] = {"computation time": {}, "activation memory": {}}
        self.result_dict["single_seq_ctx_bwd"] = {"computation time": {}, "maximum memory": {}}
        chunk_size = max(self.max_seqlen_q // 16, self.meta_chunk_size)
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        while chunk_size < self.max_seqlen_q:
            try:
                input_ids = torch.zeros(chunk_size, dtype=torch.int64, device="cuda")
                cu_seqlens = torch.tensor([0, chunk_size], dtype=torch.int32)
                offset = 0
                losses = []
                chunk_metas = []
                seq_id = self._next_profile_seq_id()
                num_chunks = self.max_seqlen_q // chunk_size
                for i in range(num_chunks):
                    chunk_meta = SeqChunkMetaData(
                        offset=offset,
                        sequence_ids_cpu=[seq_id],
                        cu_seqlens_q_cpu=cu_seqlens,
                        use_cache=True,
                        is_last_chunk=(i == (num_chunks - 1)),
                        chunk_rank=i,
                    )
                    schedule_meta = ScheduleMetaData(op=Operate.FWD, chunk_meta=chunk_meta)
                    self._prepare_schedule_meta(schedule_meta)
                    estimate_fwd = self.cost_fwd(offset, cu_seqlens)
                    estimate_act = self.cost_act(cu_seqlens)
                    st_event.record()
                    before_fwd_mem = torch.cuda.memory_allocated()
                    chunk_metas.append(chunk_meta)
                    utils.cur_chunk_meta = chunk_meta
                    print(chunk_meta)
                    schedule_meta.input = input_ids
                    losses.append(self.model(schedule_meta))
                    after_fwd_mem = torch.cuda.memory_allocated()
                    act_mem = (after_fwd_mem - before_fwd_mem) / (1024) ** 3
                    ed_event.record()
                    torch.cuda.synchronize()
                    fwd_time = st_event.elapsed_time(ed_event) / 1000
                    key = str((offset, chunk_size))
                    self.result_dict["single_seq_ctx_fwd"]["computation time"][key] = {"profiled": fwd_time, "estimated": estimate_fwd}
                    self.result_dict["single_seq_ctx_fwd"]["activation memory"][key] = {"profiled": act_mem, "estimated": estimate_act}
                    offset += chunk_size

                offset = self.max_seqlen_q - chunk_size
                while losses:
                    estimate_bwd = self.cost_bwd(offset, cu_seqlens)
                    st_event.record()
                    utils.cur_chunk_meta = chunk_metas.pop()
                    print(utils.cur_chunk_meta)
                    register_backward_hook(self.model)
                    losses.pop().backward()
                    max_mem = torch.cuda.max_memory_allocated() / (1024) ** 3
                    torch.cuda.reset_peak_memory_stats()
                    ed_event.record()
                    torch.cuda.synchronize()
                    bwd_time = st_event.elapsed_time(ed_event) / 1000
                    key = str((offset, chunk_size))
                    self.result_dict["single_seq_ctx_bwd"]["computation time"][key] = {"profiled": bwd_time, "estimated": estimate_bwd}
                    self.result_dict["single_seq_ctx_bwd"]["maximum memory"][key] = {"profiled": max_mem}
                    offset -= chunk_size
            except Exception as exc:
                if self._is_oom(exc):
                    self._handle_oom("Single-sequence-with-context profiling", chunk_size=chunk_size)
                    break
                print(f"Single-sequence-with-context profiling failed at chunk_size={chunk_size} with traceback:")
                traceback.print_exc()
                raise
            chunk_size *= 2

    def profile_multiple_sequences_with_ctx(self):
        print("Profiling Multiple Sequences With Context...")
        self.result_dict["multi_seqs_ctx_fwd"] = {"computation time": {}, "activation memory": {}}
        self.result_dict["multi_seqs_ctx_bwd"] = {"computation time": {}, "maximum memory": {}}
        chunk_size = self.max_seqlen_q // 8
        num_seqs_last_chunks = [2, 4, 8, 16]
        ctx_chunk_numbers = [1, 2, 3, 4]
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        for n_ctx_chunk in ctx_chunk_numbers:
            try:
                ctx_input_ids = torch.zeros(n_ctx_chunk * chunk_size, dtype=torch.int64, device="cuda")
                ctx_cu_seqlens = torch.tensor([0, n_ctx_chunk * chunk_size], dtype=torch.int32)
                seq_id = self._next_profile_seq_id()
                ctx_chunk_meta = SeqChunkMetaData(
                    offset=0, sequence_ids_cpu=[seq_id], cu_seqlens_q_cpu=ctx_cu_seqlens, use_cache=True, is_last_chunk=False, chunk_rank=0
                )
                ctx_schedule_meta = ScheduleMetaData(op=Operate.FWD, chunk_meta=ctx_chunk_meta)
                self._prepare_schedule_meta(ctx_schedule_meta)
                utils.cur_chunk_meta = ctx_chunk_meta
                print(ctx_chunk_meta)
                ctx_schedule_meta.input = ctx_input_ids
                loss_ctx = self.model(ctx_schedule_meta)
                input_ids = torch.zeros(chunk_size, dtype=torch.int64, device="cuda")
                offset = n_ctx_chunk * chunk_size
                for n_seq_last_chunk in num_seqs_last_chunks:
                    cu_seqlens = torch.arange(n_seq_last_chunk + 1, dtype=torch.int32) * chunk_size // n_seq_last_chunk
                    last_chunk_sequence_ids = [seq_id + i for i in range(n_seq_last_chunk)]
                    chunk_meta = SeqChunkMetaData(
                        offset=offset, sequence_ids_cpu=last_chunk_sequence_ids, cu_seqlens_q_cpu=cu_seqlens, use_cache=True, is_last_chunk=True, chunk_rank=1
                    )
                    schedule_meta = ScheduleMetaData(op=Operate.FWD, chunk_meta=chunk_meta)
                    self._prepare_schedule_meta(schedule_meta)
                    estimated_fwd = self.cost_fwd(offset, cu_seqlens)
                    estimated_act = self.cost_act(cu_seqlens)
                    estimated_bwd = self.cost_bwd(offset, cu_seqlens)
                    st_event.record()
                    before_fwd_mem = torch.cuda.memory_allocated()
                    print(chunk_meta)
                    utils.cur_chunk_meta = chunk_meta
                    schedule_meta.input = input_ids
                    loss = self.model(schedule_meta)
                    after_fwd_mem = torch.cuda.memory_allocated()
                    act_mem = (after_fwd_mem - before_fwd_mem) / (1024) ** 3
                    ed_event.record()
                    torch.cuda.synchronize()
                    fwd_time = st_event.elapsed_time(ed_event) / 1000
                    st_event.record()
                    loss.backward()
                    max_mem = torch.cuda.max_memory_allocated() / (1024) ** 3
                    torch.cuda.reset_peak_memory_stats()
                    ed_event.record()
                    torch.cuda.synchronize()
                    bwd_time = st_event.elapsed_time(ed_event) / 1000
                    key = str((offset, n_seq_last_chunk, chunk_size // n_seq_last_chunk))
                    self.result_dict["multi_seqs_ctx_fwd"]["computation time"][key] = {"profiled": fwd_time, "estimated": estimated_fwd}
                    self.result_dict["multi_seqs_ctx_bwd"]["computation time"][key] = {"profiled": bwd_time, "estimated": estimated_bwd}
                    self.result_dict["multi_seqs_ctx_fwd"]["activation memory"][key] = {"profiled": act_mem, "estimated": estimated_act}
                    self.result_dict["multi_seqs_ctx_bwd"]["maximum memory"][key] = {"profiled": max_mem}
                register_backward_hook(self.model)
                utils.cur_chunk_meta = ctx_chunk_meta
                loss_ctx.backward()
            except Exception as exc:
                if self._is_oom(exc):
                    self._handle_oom("Multi-sequence-with-context profiling", n_ctx_chunk=n_ctx_chunk, chunk_size=chunk_size)
                    break
                print(
                    f"Multi-sequence-with-context profiling failed at n_ctx_chunk={n_ctx_chunk}, chunk_size={chunk_size} with traceback:"
                )
                traceback.print_exc()
                raise

    def fit_comp_curv(self):
        fwd_comp = self.result_dict["single_seq_fwd"]["computation time"]
        bwd_comp = self.result_dict["single_seq_bwd"]["computation time"]
        seqlens = [seqlen for seqlen in fwd_comp.keys()]
        if not seqlens:
            raise RuntimeError("No single-sequence profiling samples were collected before curve fitting")
        fwd_times = np.array([fwd_comp[seqlen] for seqlen in seqlens])
        bwd_times = np.array([bwd_comp[seqlen] for seqlen in seqlens])
        act_fwd = np.array([self.result_dict["single_seq_fwd"]["activation memory"][seqlen] for seqlen in seqlens])
        seqlens = np.array(seqlens) / 1000
        fwd_alpha_1, fwd_alpha_2, fwd_beta, r2_fwd = self.fit_quadratic_curv(seqlens, fwd_times, "fwd_comp")
        bwd_alpha_1, bwd_alpha_2, bwd_beta, r2_bwd = self.fit_quadratic_curv(seqlens, bwd_times, "bwd_comp")
        self.result_dict["fwd_alpha_1"] = fwd_alpha_1
        self.result_dict["fwd_alpha_2"] = fwd_alpha_2
        self.result_dict["fwd_beta"] = fwd_beta
        self.result_dict["bwd_alpha_1"] = bwd_alpha_1
        self.result_dict["bwd_alpha_2"] = bwd_alpha_2
        self.result_dict["bwd_beta"] = bwd_beta
        seqlens *= 1000
        act_per_token, _, r2_act = self.fit_linear(seqlens, act_fwd, "act_mem")
        self.result_dict["act_per_token"] = act_per_token
        self.result_dict["R^2"]["single_fwd"] = r2_fwd
        self.result_dict["R^2"]["single_bwd"] = r2_bwd
        self.result_dict["R^2"]["activation"] = r2_act

    def draw_picture(self, x, y, x_fit, y_fit, r_squared, name, params):
        plt.scatter(x, y, color="blue", label="Profiled")
        plt.plot(x_fit, y_fit, color="red", label="Fit")
        if len(params) == 3:
            plt.xlabel("seqlen(k)")
            plt.ylabel("time(s)")
        else:
            plt.xlabel("seqlen")
            plt.ylabel("memory(GB)")
        plt.legend()
        fit_str = "a*x^2 + b*x + c" if len(params) == 3 else "a*x + b"
        plt.title(f"{fit_str} {params} (R^2 = {r_squared:.4f})")
        plt.savefig(os.path.join(self.output_dir, f"{name}.png"), dpi=300, bbox_inches="tight")
        plt.close()

    def fit_quadratic_curv(self, x, y, name):
        a, b, c = np.polyfit(x, y, 2)
        y_fit = a * x ** 2 + b * x + c
        r_squared = (r2_score(y, y_fit)[0, 1].item()) ** 2
        x_fit = np.linspace(min(x), max(x), 100)
        y_fit = a * x_fit ** 2 + b * x_fit + c
        self.draw_picture(x, y, x_fit, y_fit, r_squared, name, (a.item(), b.item(), c.item()))
        return a.item(), b.item(), c.item(), r_squared

    def fit_linear(self, x, y, name):
        a, b = np.polyfit(x, y, 1)
        y_fit = a * x + b
        r_squared = (r2_score(y, y_fit)[0, 1].item()) ** 2
        x_fit = np.linspace(min(x), max(x), 100)
        y_fit = a * x_fit + b
        self.draw_picture(x, y, x_fit, y_fit, r_squared, name, (a.item(), b.item()))
        return a.item(), b.item(), r_squared

    def eval_estimated(self, data, name):
        estimated = np.array([data[key]["estimated"] for key in data.keys()])
        profiled = np.array([data[key]["profiled"] for key in data.keys()])
        self.result_dict["R^2"][name] = (r2_score(estimated, profiled)[0, 1].item()) ** 2

    def verify(self):
        self.eval_estimated(self.result_dict["multi_seqs_fwd"]["computation time"], "multi_seqs_fwd")
        self.eval_estimated(self.result_dict["multi_seqs_bwd"]["computation time"], "multi_seqs_bwd")
        self.eval_estimated(self.result_dict["single_seq_ctx_fwd"]["computation time"], "single_seq_ctx_fwd")
        self.eval_estimated(self.result_dict["single_seq_ctx_bwd"]["computation time"], "single_seq_ctx_bwd")
        self.eval_estimated(self.result_dict["multi_seqs_ctx_fwd"]["computation time"], "multi_seqs_ctx_fwd")
        self.eval_estimated(self.result_dict["multi_seqs_ctx_bwd"]["computation time"], "multi_seqs_ctx_bwd")
