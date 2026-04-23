import json
import os
import shutil
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed
from numpy import corrcoef as r2_score

from utils.mpu import construct_parallelism_groups, parallel_state


def data_volume(x: torch.Tensor):
    return x.element_size() * x.numel()


class CommProfiler:
    """
        profile p2p & all2all runtime bandwith
    """

    def __init__(self, args):
        if torch.distributed.get_rank() == 0:
            print("World Size: ", torch.distributed.get_world_size())
        cur_time = time.localtime()
        dir_name = "%d_%d_%d_%d_%d_%s" % (
            cur_time.tm_year,
            cur_time.tm_mon,
            cur_time.tm_mday,
            cur_time.tm_hour,
            cur_time.tm_min,
            "worldsize-" + str(torch.distributed.get_world_size()),
        )
        if torch.distributed.get_rank() == 0:
            if not os.path.exists("./infiniPipe/profiler/logs"):
                os.makedirs("./infiniPipe/profiler/logs")
            if not os.path.exists("./infiniPipe/profiler/logs/" + dir_name):
                os.makedirs("./infiniPipe/profiler/logs/" + dir_name)
            output_tensor_file = os.path.join("./infiniPipe/profiler/logs", dir_name, "bandwith.json")
            self.file = open(output_tensor_file, "w", encoding="utf-8")
            self.result_dict = {"R^2": {}}
            self.output_tensor_dir = "./infiniPipe/profiler/logs/" + dir_name
            self.file_name = output_tensor_file
        self.args = args

    def profile_all2all(self):
        sp_pg = parallel_state.sp_group
        x, y = [], []
        warmup_time = 4
        dim = 4096
        input_tensor = torch.zeros((2, 2048, dim), dtype=torch.bfloat16, device="cuda")
        output_tensor = torch.empty_like(input_tensor)
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        try:
            for _ in range(warmup_time):
                torch.distributed.all_to_all_single(output_tensor, input_tensor, group=sp_pg, async_op=False)
        except Exception:
            pass
        try:
            for bsz in [2, 4, 6, 8, 10, 12, 16, 20]:
                for seqlen in [1024, 2048, 4096, 6144, 8192, 10240]:
                    test_time = 4
                    input_tensor = torch.zeros((bsz, seqlen, dim), dtype=torch.bfloat16, device="cuda")
                    output_tensor = torch.empty_like(input_tensor)
                    if torch.distributed.get_rank() == 0:
                        print("all2all,", input_tensor.shape)
                    st_event.record()
                    for _ in range(test_time):
                        torch.distributed.all_to_all_single(output_tensor, input_tensor, group=sp_pg, async_op=False)
                    ed_event.record()
                    torch.cuda.synchronize()
                    delta = st_event.elapsed_time(ed_event) / test_time
                    x.append(data_volume(input_tensor) / (1024) ** 2)
                    y.append(delta)
        except Exception:
            pass
        if torch.distributed.get_rank() == 0 and x:
            self.fit_linear(np.array(x), np.array(y), "all2all")

    def profile_all_gather(self):
        sp_pg = parallel_state.sp_group
        x, y = [], []
        warmup_time = 4
        dim = 4096
        world_size = torch.distributed.get_world_size(sp_pg)
        data_size = 2 * 2048 * dim
        input_tensor = torch.zeros((data_size // world_size), dtype=torch.bfloat16, device="cuda")
        output_tensor = torch.zeros((data_size), dtype=torch.bfloat16, device="cuda")
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        try:
            for _ in range(warmup_time):
                torch.distributed.all_gather_into_tensor(output_tensor, input_tensor, group=sp_pg, async_op=False)
        except Exception:
            pass
        try:
            for bsz in [2, 4, 6, 8, 10, 12, 16]:
                for seqlen in [1024, 2048, 4096, 6144, 8192, 10240]:
                    test_time = 4
                    data_size = bsz * seqlen * dim
                    input_tensor = torch.zeros((data_size // world_size), dtype=torch.bfloat16, device="cuda")
                    output_tensor = torch.zeros((data_size), dtype=torch.bfloat16, device="cuda")
                    if torch.distributed.get_rank() == 0:
                        print("all_gather,", input_tensor.shape)
                    st_event.record()
                    for _ in range(test_time):
                        torch.distributed.all_gather_into_tensor(output_tensor, input_tensor, group=sp_pg, async_op=False)
                    ed_event.record()
                    torch.cuda.synchronize()
                    delta = st_event.elapsed_time(ed_event) / test_time
                    x.append(data_volume(output_tensor) / (1024) ** 2)
                    y.append(delta)
        except Exception:
            pass
        if torch.distributed.get_rank() == 0 and x:
            self.fit_linear(np.array(x), np.array(y), "all_gather")

    def profile_reduce_scatter(self):
        sp_pg = parallel_state.sp_group
        x, y = [], []
        warmup_time = 4
        dim = 4096
        world_size = torch.distributed.get_world_size(sp_pg)
        data_size = 2 * 2048 * dim
        input_tensor = torch.zeros((data_size), dtype=torch.bfloat16, device="cuda")
        output_tensor = torch.zeros((data_size // world_size), dtype=torch.bfloat16, device="cuda")
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        try:
            for _ in range(warmup_time):
                torch.distributed.reduce_scatter_tensor(output_tensor, input_tensor, group=sp_pg, async_op=False)
        except Exception:
            pass
        try:
            for bsz in [2, 4, 6, 8, 10, 12, 16, 20]:
                for seqlen in [1024, 2048, 4096, 6144, 8192, 10240]:
                    test_time = 4
                    data_size = bsz * seqlen * dim
                    input_tensor = torch.zeros((data_size), dtype=torch.bfloat16, device="cuda")
                    output_tensor = torch.zeros((data_size // world_size), dtype=torch.bfloat16, device="cuda")
                    if torch.distributed.get_rank() == 0:
                        print("reduce_scatter,", input_tensor.shape)
                    st_event.record()
                    for _ in range(test_time):
                        torch.distributed.reduce_scatter_tensor(output_tensor, input_tensor, group=sp_pg, async_op=False)
                    ed_event.record()
                    torch.cuda.synchronize()
                    delta = st_event.elapsed_time(ed_event) / test_time
                    x.append(data_volume(input_tensor) / (1024) ** 2)
                    y.append(delta)
        except Exception:
            pass
        if torch.distributed.get_rank() == 0 and x:
            self.fit_linear(np.array(x), np.array(y), "reduce_scatter")

    def profile_p2p(self):
        x, y = [], []
        warmup_time = 4
        dim = 4096
        input_tensor = torch.zeros((2, 2048, dim), dtype=torch.bfloat16, device="cuda")
        output_tensor = torch.empty_like(input_tensor)
        st_event = torch.cuda.Event(enable_timing=True)
        ed_event = torch.cuda.Event(enable_timing=True)
        try:
            for _ in range(warmup_time):
                if parallel_state.pp_next_rank is not None and (parallel_state.pp_rank % 2) == 0:
                    torch.distributed.send(input_tensor, parallel_state.pp_next_rank)
                if parallel_state.pp_prev_rank is not None and (parallel_state.pp_rank % 2) == 1:
                    torch.distributed.recv(output_tensor, parallel_state.pp_prev_rank)
        except Exception:
            pass
        torch.cuda.synchronize()
        torch.distributed.barrier()
        try:
            if parallel_state.sp_rank == 0:
                for bsz in [2, 4, 6, 8, 10, 12, 16]:
                    for seqlen in [1024, 2048, 4096, 6144, 8192, 10240]:
                        test_time = 4
                        input_tensor = torch.zeros((bsz, seqlen, dim), dtype=torch.bfloat16, device="cuda")
                        output_tensor = torch.empty_like(input_tensor)
                        if torch.distributed.get_rank() == 0:
                            print("p2p,", input_tensor.shape)
                        st_event.record()
                        for _ in range(test_time):
                            if parallel_state.pp_next_rank is not None and (parallel_state.pp_rank % 2) == 0:
                                torch.distributed.send(input_tensor, parallel_state.pp_next_rank)
                            if parallel_state.pp_prev_rank is not None and (parallel_state.pp_rank % 2) == 1:
                                torch.distributed.recv(output_tensor, parallel_state.pp_prev_rank)
                        ed_event.record()
                        torch.cuda.synchronize()
                        delta = st_event.elapsed_time(ed_event) / test_time
                        x.append(data_volume(input_tensor) / (1024) ** 2)
                        y.append(delta)
        except Exception:
            pass
        if torch.distributed.get_rank() == 0 and x:
            self.fit_linear(np.array(x), np.array(y), "p2p")

    def draw_picture(self, x, y, x_fit, y_fit, r_squared, name, params):
        plt.scatter(x, y, color="blue", label="Profiled")
        plt.plot(x_fit, y_fit, color="red", label="Fit")
        plt.xlabel("Data(MB)")
        plt.ylabel("Time(ms)")
        plt.legend()
        plt.title(f"a*x + b {params} (R^2 = {r_squared:.4f})")
        plt.savefig(
            os.path.join(self.output_tensor_dir, f"sp{parallel_state.sp_deg}pp{parallel_state.pp_deg}_{name}.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def fit_linear(self, x, y, name):
        a, b = np.polyfit(x, y, 1)
        key = f"sp{parallel_state.sp_deg}pp{parallel_state.pp_deg}"
        self.result_dict[key][name] = {}
        self.result_dict[key][name]["alpha"] = a.item()
        self.result_dict[key][name]["beta"] = b.item()
        self.result_dict[key][name]["profiled_bandwith(GB/s)"] = 1 / a.item()
        y_fit = a * x + b
        r_squared = (r2_score(y, y_fit)[0, 1].item()) ** 2
        self.result_dict["R^2"][f"{key}_{name}"] = r_squared
        x_fit = np.linspace(min(x), max(x), 100)
        y_fit = a * x_fit + b
        self.draw_picture(x, y, x_fit, y_fit, r_squared, name, (a.item(), b.item()))
        return a.item(), b.item(), r_squared

    def profile(self):
        world_size = torch.distributed.get_world_size()
        candidate_degrees = []
        degree = 1
        while degree <= world_size:
            if world_size % degree == 0:
                candidate_degrees.append(degree)
            degree *= 2

        parallel_candidates = []
        for sp_deg in candidate_degrees:
            for pp_deg in candidate_degrees:
                if sp_deg * pp_deg > world_size:
                    continue
                if world_size % (sp_deg * pp_deg) != 0:
                    continue
                parallel_candidates.append((sp_deg, pp_deg))

        parallel_candidates.sort(key=lambda item: (item[0], item[1]))

        for sp_deg, pp_deg in parallel_candidates:
            self.args.sp_deg = sp_deg
            self.args.pp_deg = pp_deg
            construct_parallelism_groups(self.args)
            if torch.distributed.get_rank() == 0:
                self.result_dict[f"sp{parallel_state.sp_deg}pp{parallel_state.pp_deg}"] = {}
            if parallel_state.sp_deg > 1:
                self.profile_all2all()
                self.profile_all_gather()
                self.profile_reduce_scatter()
            if parallel_state.pp_deg > 1:
                self.profile_p2p()
        if torch.distributed.get_rank() == 0:
            json.dump(self.result_dict, self.file, indent=4, sort_keys=True)
            self.file.close()
            if not os.path.exists("./infiniPipe/solver/profiled_meta/"):
                os.mkdir("./infiniPipe/solver/profiled_meta/")
            shutil.copy(self.file_name, "./infiniPipe/solver/profiled_meta/bandwith.json")
