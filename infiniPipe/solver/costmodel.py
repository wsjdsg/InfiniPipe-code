"""
initialize given model_name(llama3.1-8b, llama3.1-70b, llama3.2-1b), pp_deg as well as sp_deg, zero_type
an analytical model that estimates fwd/bwd time as well as activation memory, given chunk_meta
given a List of ScheduleMetaData, estimate the total executing time, peak memory
given a List of ScheduleMetaData, draw simulated executing graph
"""
from utils import ScheduleMetaData, SeqChunkMetaData, Operate
import os
from typing import List
import json
import numpy as np

class CostModel:
    def __init__(self, model_name: str ="llama3.1-8b", max_seqlen: int = 2048, sp_deg:int =1, pp_deg:int =1, 
                    dp_type:str = "ddp", mixed_precision:str = "bf16", memory_capacity_gb: float=40, local_rank = 0):
        self.sp_deg = sp_deg
        self.pp_deg = pp_deg
        self.dp_type = dp_type
        self.model_name = model_name
        self.cluster_size = sp_deg * pp_deg
        self.max_seqlen_q = max_seqlen
        self.mixed_precision = mixed_precision
        self.memory_capacity_gb = memory_capacity_gb

        current_file_path = os.path.abspath(__file__)
        current_directory = os.path.dirname(current_file_path)
        prof_json_file = os.path.join(current_directory, "profiled_meta", f"{model_name}.json")
        bandwith_json_file = os.path.join(current_directory, "profiled_meta", "bandwith.json")
        if not os.path.exists(prof_json_file):
            raise FileNotFoundError(
                f"Missing compute profile for model_name={model_name} at {prof_json_file}. "
                f"Please run `python infiniPipe/do_profile.py --model_name {model_name} --profile_mode comp ...` first."
            )
        with open(prof_json_file, "r") as f:
            prof_dict = json.load(f)
            for key in prof_dict.keys():
                setattr(self, key, prof_dict[key]) # s / token(k)
        if self.cluster_size > 1:
            with open(bandwith_json_file, "r") as f:
                prof_dict = json.load(f)
                parallel = f"sp{sp_deg}pp{pp_deg}"
                assert parallel in prof_dict, (
                    f"Missing communication profile for {parallel}. "
                    "Please run `bash scripts/profile_comm.sh` according to the real cluster setup first."
                )
                bandwith_dict = prof_dict[parallel]
                for key in bandwith_dict.keys():
                    concrete_dict = bandwith_dict[key]
                    for key_ in concrete_dict.keys():
                        setattr(self, f"{key}_{key_}", concrete_dict[key_]) # s / GB
        model_config_name = {
            "llama3.1-8b": "llama-3.1-8b.json",
            "llama3.1-70b": "llama-3.1-70b.json",
            "llama3.2-1b": "llama-3.2-1b.json",
            "qwen3-4b": "qwen3-4b.json",
            "qwen3-8b": "qwen3-8b.json",
        }[model_name]
        model_config_file = os.path.join(current_directory, "..", "model", "meta_configs", model_config_name)
        with open(model_config_file, "r") as f:
            config_dict = json.load(f)
            head_dim = config_dict.get("head_dim", config_dict["hidden_size"] // config_dict["n_head"])
            self.hidden_size = config_dict['hidden_size']
            self.kv_hidden_size = head_dim * config_dict['num_query_groups']
            self.n_layer = config_dict['n_layer'] // self.pp_deg
            assert self.n_layer > 0, 'model n_layer is 0'
            param_size = self.calculate_param_B(config_dict)
            if self.sp_deg > 1:
                if mixed_precision == "fp32":
                    self.model_states = param_size * 16 / self.sp_deg if self.dp_type == "zero3" else \
                                                param_size * 12 / self.sp_deg + param_size * 4
                else:
                    self.model_states = param_size * 16 / self.sp_deg + (param_size * 2 if self.dp_type == "zero2" else 0)
            else:
                self.model_states = param_size * 16
        self.act_per_token_lmhead = int(config_dict['vocab_size']) / (1024**3) * 2 # for prob & logits
        self.act_per_token_before_lm_head = self.act_per_token - self.act_per_token_lmhead
        if self.model_name in ["llama3.1-8b", "llama3.1-70b"] and self.sp_deg > 1:
            self.act_per_token_before_lm_head *= 1.07  # Ulysses incurs some communicaiton memory overhead

        self.token_capacity = int((self.memory_capacity_gb - self.model_states) \
                        // (self.act_per_token_before_lm_head / self.cluster_size + self.act_per_token_before_lm_head // self.sp_deg))
        self.token_capacity = self.token_capacity // 256 * 256
        if local_rank == 0:
            print(f"estimated model parameters {param_size}, model states {self.model_states} GB, token capacity {self.token_capacity}")

    def cost_single_sequence_fwd_no_beta(self, seqlen):
        seqlen_k = seqlen / 1000
        return self.fwd_alpha_1 * seqlen_k**2 + self.fwd_alpha_2 * seqlen_k

    def cost_single_sequence_bwd_no_beta(self, seqlen):
        seqlen_k = seqlen / 1000
        return self.bwd_alpha_1 * seqlen_k**2 + self.bwd_alpha_2 * seqlen_k

    def cost_multiple_sequence_fwd_no_beta(self, cu_seqlens: np.ndarray):
        seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
        times = self.cost_single_sequence_fwd_no_beta(seqlens)
        return np.sum(times).item()

    def cost_multiple_sequence_bwd_no_beta(self, cu_seqlens: np.ndarray):
        seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
        times = self.cost_single_sequence_bwd_no_beta(seqlens)
        return np.sum(times).item()

    def cost_comp(self, chunk_meta: SeqChunkMetaData, ckpt_layer, with_beta=True):
        ctx = chunk_meta.offset
        fwd_ctx_time = self.cost_single_sequence_fwd_no_beta(ctx)
        bwd_ctx_time = self.cost_single_sequence_bwd_no_beta(ctx)
        cu_seqlens = chunk_meta.cu_seqlens_q_cpu.copy()
        cu_seqlens[1:] += ctx
        fwd_tot_time = self.cost_multiple_sequence_fwd_no_beta(cu_seqlens)
        bwd_tot_time = self.cost_multiple_sequence_bwd_no_beta(cu_seqlens)
        fwd_time = fwd_tot_time - fwd_ctx_time
        bwd_time = bwd_tot_time - bwd_ctx_time
        bwd_time += fwd_time * ckpt_layer / self.n_layer
        fwd_time, bwd_time = fwd_time / self.cluster_size, bwd_time / self.cluster_size
        if with_beta:
            fwd_time += self.fwd_beta / self.pp_deg
            bwd_time += self.bwd_beta / self.pp_deg + self.fwd_beta * ckpt_layer / self.n_layer / self.pp_deg
        tot_comp_tot = fwd_time + bwd_time
        return fwd_time, bwd_time, tot_comp_tot

    def cost_comm_all2all(self, chunk_meta: SeqChunkMetaData, extra_layer, with_beta=True):
        if self.sp_deg > 1:
            element_size = 4 if self.mixed_precision == "fp32" else 2
            token_num = chunk_meta.token_count // self.sp_deg
            volume = token_num * (self.hidden_size * 2 + 2 * self.kv_hidden_size) * element_size / (1024)**3
            comm_time = volume * self.all2all_alpha * (self.n_layer + extra_layer)
            if with_beta:
                comm_time += self.all2all_beta / 1000 * (self.n_layer + extra_layer) * 4
            return comm_time
        else:
            return 0
    
    # add estimation for kv cache?
    def cost_act(self, chunk_meta: SeqChunkMetaData, ckpt_layer, include_kv_grad=False, include_logits=True):
        token_num = chunk_meta.token_count
        include_kv = chunk_meta.use_cache and not chunk_meta.is_last_chunk
        element_size = 4 if self.mixed_precision == "fp32" else 2
        # non_ckpt layer
        pure_act = token_num * self.act_per_token_before_lm_head / (self.cluster_size) * (self.n_layer - ckpt_layer) / self.n_layer
        if include_logits:
            pure_act += token_num * self.act_per_token_lmhead / self.sp_deg
        # ckpt_layer
        ckpt_act = ckpt_layer * token_num * self.hidden_size * element_size / (1024)**3 / self.sp_deg
        if not chunk_meta.is_last_chunk and include_kv:
            ckpt_act += ckpt_layer * token_num * 2 * self.kv_hidden_size * element_size / (1024)**3 / self.sp_deg
        kv_grad = 0
        if include_kv and include_kv_grad and not chunk_meta.is_last_chunk:
            kv_grad += self.n_layer * token_num * 2 * self.kv_hidden_size * element_size / (1024)**3 / self.sp_deg
        return pure_act + ckpt_act + kv_grad

    def cost_mem(self, schedule_meta: ScheduleMetaData, ckpt_layer, include_kv_grad=False, include_logits=True):
        op = schedule_meta.op
        if op == Operate.FWD:
            return self.cost_act(schedule_meta.chunk_meta, ckpt_layer, include_kv_grad, include_logits=include_logits)
        elif op == Operate.BWD:
            return -self.cost_act(schedule_meta.chunk_meta, ckpt_layer, include_kv_grad, include_logits=include_logits)
        else:
            return 0

    def cost_peak_mem(self, schedule_meta: ScheduleMetaData, ckpt_layer, include_kv_grad=False, include_logits=True):
        op = schedule_meta.op
        if op == Operate.FWD:
            return self.cost_act(schedule_meta.chunk_meta, ckpt_layer, include_kv_grad, include_logits=include_logits)
        elif op == Operate.BWD:
            return 0 # difficult to estimate, lightly larger than 0
        else:
            return 0

    def cost_comm_p2p(self, chunk_meta: SeqChunkMetaData):
        element_size = 4 if self.mixed_precision == "fp32" else 2
        token_num = chunk_meta.token_count // self.sp_deg
        volume = token_num * self.hidden_size * element_size / (1024)**3
        return (volume * self.p2p_alpha + self.p2p_beta / 1000)

    def cost_schedule_meta(self, schedule_meta: ScheduleMetaData, include_logits):
        assert schedule_meta.op != Operate.NONE
        ckpt_layer = schedule_meta.ckpt_layer
        if schedule_meta.op == Operate.FWD:
            fwd_time, _, _ = self.cost_comp(schedule_meta.chunk_meta, ckpt_layer)
            comm_time = self.cost_comm_all2all(schedule_meta.chunk_meta, extra_layer=0)
            return fwd_time + comm_time, self.cost_mem(schedule_meta, ckpt_layer, include_kv_grad=True, include_logits=include_logits), \
                            self.cost_peak_mem(schedule_meta, ckpt_layer, include_kv_grad=True, include_logits=include_logits)
        elif schedule_meta.op == Operate.BWD:
            _, bwd_time, _ = self.cost_comp(schedule_meta.chunk_meta, ckpt_layer)
            comm_time = self.cost_comm_all2all(schedule_meta.chunk_meta, extra_layer=ckpt_layer)
            return bwd_time + comm_time, self.cost_mem(schedule_meta, ckpt_layer, include_kv_grad=True, include_logits=include_logits), \
                            self.cost_peak_mem(schedule_meta, ckpt_layer, include_kv_grad=True, include_logits=include_logits)
        else:
            if schedule_meta.chunk_meta != None:
                p2p_time = self.cost_comm_p2p(schedule_meta.chunk_meta)
            else:
                p2p_time = self.cost_comm_p2p(schedule_meta.recv_chunk_meta)
            return p2p_time, self.cost_mem(schedule_meta, ckpt_layer, include_logits=include_logits), self.cost_peak_mem(schedule_meta, ckpt_layer, include_logits=include_logits)

    def calculate_param_B(self, config_dict):
        n_layer = config_dict['n_layer'] // self.pp_deg
        vocab_embed_size = config_dict['vocab_size'] * config_dict['hidden_size']
        head_dim = config_dict.get("head_dim", config_dict["hidden_size"] // config_dict["n_head"])
        kv_hidden_size = config_dict["num_query_groups"] * head_dim
        param_mlp = 3 * config_dict["hidden_size"] * config_dict["ffn_hidden_size"]
        param_attn = config_dict["hidden_size"] * (
            2 * config_dict["hidden_size"] + 2 * kv_hidden_size
        )
        param_norm = 2 * config_dict["hidden_size"]
        final_norm = config_dict["hidden_size"]
        if self.pp_deg > 1:
            param_total = (vocab_embed_size + n_layer * (param_mlp + param_attn + param_norm)) / (1024) ** 3
        else:
            param_total = (
                vocab_embed_size
                + vocab_embed_size
                + final_norm
                + n_layer * (param_mlp + param_attn + param_norm)
            ) / (1024) ** 3
        return param_total

    def cost(self, chunk_meta: SeqChunkMetaData, op: Operate, ckpt_layer):
        if op == Operate.FWD:
            fwd_time, _, _ = self.cost_comp(chunk_meta, ckpt_layer)
            comm_time = self.cost_comm_all2all(chunk_meta, extra_layer=0)
            return fwd_time + comm_time
        elif op == Operate.BWD:
            _, bwd_time, _ = self.cost_comp(chunk_meta, ckpt_layer)
            comm_time = self.cost_comm_all2all(chunk_meta, extra_layer=ckpt_layer)
            return bwd_time + comm_time
        else:
            return self.cost_comm_p2p(chunk_meta)

    def get_id(self, schedule_meta:ScheduleMetaData, pp_rank):
        return (schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank, pp_rank, str(schedule_meta.op))


    def can_operate(self, ed_dict, schedule_meta: ScheduleMetaData, pp_rank, pp_deg, cur_times, ckpt_layer):
        time_cost = self.cost(schedule_meta.chunk_meta, schedule_meta.op, ckpt_layer)
        pp_next_rank = pp_rank + 1 if pp_rank + 1 < pp_deg else None
        pp_prev_rank = pp_rank - 1 if pp_rank > 0 else None
        need_sync = False
        if schedule_meta.op == Operate.FWD:
            if pp_prev_rank != None:
                prev_t = 1e5
                fwd_prev_key = (schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank, 
                        pp_prev_rank, str(Operate.FWD))
                if fwd_prev_key in ed_dict.keys():
                    prev_t = min(prev_t, ed_dict[fwd_prev_key])
                if prev_t == 1e5:
                    return None, None, False
                cur_times[pp_rank] = max(prev_t, cur_times[pp_rank]) + time_cost
            else:
                cur_times[pp_rank] += time_cost
            if self.get_id(schedule_meta, pp_rank) not in ed_dict.keys():
                need_sync = True
            ed_dict[self.get_id(schedule_meta, pp_rank)] = cur_times[pp_rank]
            return cur_times[pp_rank] - time_cost, cur_times[pp_rank], need_sync
        
        if schedule_meta.op == Operate.BWD:
            # this rank's FWD and next_rank's BWD
            fwd_cur_key = (schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank, 
                        pp_rank, str(Operate.FWD))
            assert fwd_cur_key in ed_dict.keys(), "BWD must be after FWD"
            if pp_next_rank:
                next_t = 1e5
                bwd_next_key = (schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank, 
                        pp_next_rank, str(Operate.BWD))
                if bwd_next_key in ed_dict.keys():
                    next_t = min(next_t, ed_dict[bwd_next_key])     
                if next_t == 1e5:
                    return None, None, False
                cur_times[pp_rank] = max(next_t, cur_times[pp_rank]) + time_cost
            else:
                cur_times[pp_rank] += time_cost
            ed_dict[self.get_id(schedule_meta, pp_rank)] = cur_times[pp_rank]
            return cur_times[pp_rank] - time_cost, cur_times[pp_rank], True

    def fwd_alpha2_with_comm(self):
        if self.sp_deg > 1:
            comm_coe = (self.hidden_size * 2 + 2 * self.kv_hidden_size) * 2 * self.all2all_alpha * self.n_layer / (1024)**2
            return self.fwd_alpha_2 / self.pp_deg + comm_coe
        else:
            return self.fwd_alpha_2 / self.pp_deg

    def bwd_alpha_2_with_comm(self, ckpt_layer):
        if self.sp_deg > 1:
            comm_coe = (self.hidden_size * 2 + 2 * self.kv_hidden_size) * 2 * self.all2all_alpha * self.n_layer / (1024)**2
            comm_coe *= (1 + ckpt_layer / self.n_layer)
            return self.bwd_alpha_2 / self.pp_deg + comm_coe + self.fwd_alpha_2 * ckpt_layer / self.n_layer / self.pp_deg
        else:
            return self.bwd_alpha_2 / self.pp_deg + self.fwd_alpha_2 * ckpt_layer / self.n_layer / self.pp_deg

    def bwd_alpha_1_with_ckpt(self, ckpt_layer):
        return self.bwd_alpha_1 / self.pp_deg + self.fwd_alpha_1 * ckpt_layer / self.n_layer / self.pp_deg

    def token_capacity_with_ckpt(self, ckpt_layer, include_kv=True):
        '''
            include_kv: consider temporal kv_cache and kv_grad
        '''
        mem_avai = self.memory_capacity_gb - self.model_states
        act_per_token = self.act_per_token_before_lm_head / (self.cluster_size) * (self.n_layer - ckpt_layer) / self.n_layer
        act_per_token += self.act_per_token_lmhead / self.sp_deg
        element_size = 4 if self.mixed_precision == "fp32" else 2
        if not include_kv:
            act_per_token += ckpt_layer * self.hidden_size * element_size / (1024)**3 / self.sp_deg
        else:
            # for ckpt layer: input + kv + kv_grad; for non ckpt layer, kv
            act_per_token += (ckpt_layer * (self.hidden_size + 2 * 2 * self.kv_hidden_size) * element_size / (1024)**3 + \
                                2 * (self.n_layer - ckpt_layer) * self.kv_hidden_size * element_size / (1024)**3) / self.sp_deg
        token_capacity = int(mem_avai / act_per_token)
        token_capacity = token_capacity // 256 * 256
        return token_capacity

    def construct_events_no_p2p(self, schedule_metas):
        # same as construct_pred, doesn't consider p2p communication
        # first stage, FWD & BWD of next stage -> BWD
        # middle stage, FWD/CKPT_FWD of prev stage FWD/CKPT_FWD,   FWD & BWD of next stage -> BWD
        # last stage, FWD/CKPT_FWD of prev stage -> FWD/CKPT_FWD,   FWD -> BWD
        ed_dict = {}
        ptrs = [0] * len(schedule_metas)
        cur_times = [0] * len(schedule_metas)
        pp_deg = len(schedule_metas)
        global_events = []
        for _ in range(pp_deg):
            global_events.append([])
        sync_prev = False
        while True:
            for i in range(pp_deg):
                if ptrs[i] < len(schedule_metas[i]):
                    cand_sche = schedule_metas[i][ptrs[i]]
                    # print(i,cand_sche.op,cand_sche.chunk_meta)
                    st, ed, need_sync = self.can_operate(ed_dict, cand_sche, i, pp_deg, cur_times, cand_sche.ckpt_layer)
                    if st == None: # TODO
                        continue
                    if sync_prev and i > 0:
                        cur_times[i-1] = max(cur_times[i-1], st)
                    sync_prev = False
                    if need_sync:
                        if cand_sche.op == Operate.FWD:
                            # sync with pp next stage
                            sync_prev = True # set prev_satge's cur_time
                        else:
                            # BWD need to wait prev_satge finish its current operation
                            if i > 0:
                                cur_times[i] = max(cur_times[i], cur_times[i-1])

                    if st == None:
                        continue
                    else:
                        global_events[i].append((cand_sche, st, ed))
                        ptrs[i] += 1

            flag = True
            for i in range(len(ptrs)):
                if ptrs[i] < len(schedule_metas[i]):
                    flag = False
                    break
            if flag:
                break
        return global_events

    def simulate_globally(self, schedule_metas: List[List[ScheduleMetaData]]):
        '''
        return List[List[(schedule_meta, st, ed)]]
        '''
        peak_mems = []
        for i, local_schedule_metas in enumerate(schedule_metas):
            peak_mem = self.model_states
            cur_mem = self.model_states
            include_logits = (i== len(schedule_metas) - 1)
            for schedule_meta in local_schedule_metas:
                mem_, peak_mem_ = self.cost_mem(schedule_meta, schedule_meta.ckpt_layer, include_kv_grad=True, include_logits= include_logits), \
                                self.cost_peak_mem(schedule_meta, schedule_meta.ckpt_layer, include_kv_grad=True, include_logits=include_logits)
                peak_mem = max(peak_mem, cur_mem + peak_mem_)
                cur_mem = cur_mem + mem_
            peak_mems.append(peak_mem)
        events = self.construct_events_no_p2p(schedule_metas)
        return events, peak_mems
    
    def get_ckpt_chunks(self, seq : List[SeqChunkMetaData], ckpt_layer):
        element_size = 4 if self.mixed_precision == "fp32" else 2
        # for kv and kv_grad
        ckpt_mem = sum(_.token_count for _ in seq) * ckpt_layer * self.hidden_size * element_size / (1024)**3 / self.sp_deg
        ckpt_mem += sum(_.token_count for _ in seq[:-1]) * ckpt_layer * self.kv_hidden_size * 4 * element_size / (1024)**3 / self.sp_deg
        i = len(seq) - 1
        cur_mem = ckpt_mem
        mem_avai = self.memory_capacity_gb - self.model_states
        while i >= 0:
            token_num = seq[i].token_count
            pure_mem = token_num * self.act_per_token_before_lm_head / (self.cluster_size) * (self.n_layer - ckpt_layer) / self.n_layer
            pure_mem += token_num * self.act_per_token_lmhead / self.sp_deg
            if cur_mem + pure_mem <= mem_avai:
                cur_mem += pure_mem
                i -= 1
            else:
                break
        return i + 1
