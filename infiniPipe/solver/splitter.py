"""
given a list of seqlen(int), output a list of SeqChunkMetaData
"""
from typing import List
from .costmodel import CostModel
from utils import SplitType, SeqChunkMetaData, Operate
# import np
import math
import numpy as np
from sortedcontainers import SortedList

class Splitter:
    def __init__(self, cost_model: CostModel, args):
        self.cost_model = cost_model
        self.args = args

    def split(self, seqlens: List[int], num_chunks: int, ckpt_layer: int):
        if self.args.split_type == SplitType.NO_SPLIT:
            chunk_metas = self.no_split(seqlens, ckpt_layer)
        elif self.args.split_type == SplitType.EVEN_SPLIT:
            chunk_metas = self.even_split(seqlens, ckpt_layer)
        elif self.args.split_type == SplitType.DYNAMIC_SPLIT:
            # assert self.cost_model.pp_deg > 1
            chunk_metas = self.dynamic_split(seqlens, num_chunks, ckpt_layer)
        assert sum(chunk_meta.token_count for chunk_meta in chunk_metas) == sum(seqlens), "Wrong Splitting!"
        return chunk_metas

    def _append_chunk(self, dst_chunk: SeqChunkMetaData, src_chunk: SeqChunkMetaData, new_cu_seqlens):
        dst_chunk.sequence_ids_cpu = list(dst_chunk.sequence_ids_cpu) + list(src_chunk.sequence_ids_cpu)
        dst_chunk.set_cu_seqlens(new_cu_seqlens)
        
    def no_split(self, seqlens: List[int], ckpt_layer):
        chunk_metas = []
        seq_id = 0
        for seqlen in seqlens:
            chunk_metas.append(SeqChunkMetaData(offset=0, cu_seqlens_q_cpu=np.array([0, seqlen], dtype = np.int32), 
                                                    sequence_ids_cpu=[seq_id], use_cache=False, is_last_chunk=True, chunk_rank=0))
            seq_id +=1 
        token_capacity = self.cost_model.token_capacity_with_ckpt(ckpt_layer)
        chunk_size = int((token_capacity // self.cost_model.pp_deg) // 512 * 512)
        packed_chunks = self.pack_chunks_mem_greedy([], chunk_metas, chunk_size)
        return packed_chunks

    def even_split(self, seqlens: List[int], ckpt_layer):
        chunk_metas = []
        token_capacity = self.cost_model.token_capacity_with_ckpt(ckpt_layer)
        chunk_size = int((token_capacity // self.cost_model.pp_deg) // 512 * 512)
        seq_id = 0
        good_chunks, short_chunks, tail_chunks = [], [], []
        for seqlen in seqlens:
            offset = 0
            chunk_rank = 0
            while offset < seqlen:
                # chunk_metas.append(SeqChunkMetaData(offset=offset, cu_seqlens_q_cpu=np.array([0, min(chunk_size, seqlen - offset)], dtype=np.int32),
                #                                         first_chunk_seq_id=seq_id, use_cache=True, is_last_chunk=(offset + chunk_size) >= seqlen,
                #                                             chunk_rank=chunk_rank))
                if offset + chunk_size < seqlen:
                    good_chunks.append(SeqChunkMetaData(offset=offset, cu_seqlens_q_cpu=np.array([0, chunk_size], dtype=np.int32),
                                                        sequence_ids_cpu=[seq_id], use_cache=True, is_last_chunk=False, chunk_rank=chunk_rank))
                elif offset > 0:
                    tail_chunks.append(SeqChunkMetaData(offset=offset, cu_seqlens_q_cpu=np.array([0, seqlen - offset], dtype=np.int32),
                                                        sequence_ids_cpu=[seq_id], use_cache=True, is_last_chunk=True, chunk_rank=chunk_rank))
                else:
                    short_chunks.append(SeqChunkMetaData(offset=offset, cu_seqlens_q_cpu=np.array([0, seqlen - offset], dtype=np.int32),
                                                        sequence_ids_cpu=[seq_id], use_cache=True, is_last_chunk=True, chunk_rank=chunk_rank))
                offset += chunk_size
                chunk_rank += 1
            seq_id += 1
        # ceil_time = self.time_cost_no_beta(SeqChunkMetaData(offset=0, cu_seqlens_q_cpu=np.array([0, chunk_size], dtype=np.int32)), ckpt_layer)
        packed_chunks = self.pack_chunks_mem_greedy(tail_chunks, short_chunks, chunk_size)
        chunk_metas.extend(good_chunks)
        chunk_metas.extend(packed_chunks)
        chunk_metas.sort(key = lambda x : (x.sequence_id, x.chunk_rank))
        return chunk_metas
    
    def min_block(self, alpha_1, alpha_2, beta, eps = 0.1):
        max_seqlen_k = 256
        min_seqlen_k = 0
        x = (max_seqlen_k + min_seqlen_k) // 2
        prev_x = x
        while x < max_seqlen_k or x > min_seqlen_k:
            if beta > eps * (alpha_1 * x**2 + alpha_2 * x + beta):
                min_seqlen_k = x
                x = math.ceil((max_seqlen_k + x) / 2)
                if abs(x-prev_x) == 0:
                    break
                prev_x = x
            elif beta < eps * (alpha_1 * x**2 + alpha_2 * x + beta):
                max_seqlen_k = x
                x = math.ceil((x + min_seqlen_k) / 2)
                if abs(x-prev_x) == 0:
                    break
                prev_x = x
            else:
                break
        return x

    def get_min_chunk_size(self, eps=0.2):
        bwd_alpha_1 = self.cost_model.bwd_alpha_1
        bwd_alpha_2 = self.cost_model.bwd_alpha_2
        bwd_beta = self.cost_model.bwd_beta
        mini_chunk = self.min_block(bwd_alpha_1, bwd_alpha_2, bwd_beta, eps)
        return mini_chunk * self.cost_model.sp_deg

    def bwd_even_shard(self, seqlen, num_chunks, alpha_1, alpha_2):
        # a*x**2 + b*x
        seqlen = seqlen / 1024
        tot_comp = alpha_1 * seqlen**2 + alpha_2 * seqlen
        comp_unit = tot_comp / num_chunks
        indices = [0]
        eps = 128 / 1024
        for i in range(num_chunks):
            right_len = seqlen
            left_len = indices[i]
            x = (right_len + left_len) / 2
            prev_x = x
            while x > left_len or x < right_len:
                if (alpha_1 * x**2 + alpha_2 * x) - (alpha_1 * indices[i]**2 + alpha_2 * indices[i]) < comp_unit:
                    left_len = x
                    x = (x + right_len)/2
                else:
                    right_len = x
                    x = (x + left_len)/2
                if abs(x - prev_x) < eps:
                    break
                prev_x = x
            indices.append(x)
        indices[-1] = seqlen
        indices = [int(_ * 1024) //256 * 256 for _ in indices]
        res_list = []
        while len(indices) > 0:
            if len(res_list) > 0 and indices[0] == res_list[-1]:
                indices.pop(0)
            else:
                res_list.append(indices.pop(0))
        return res_list

    def get_preshard_mesh(self, seqlens:List[int], num_chunks, ckpt_layer):
        max_seqlen = max(seqlens)
        token_capacity = self.cost_model.token_capacity_with_ckpt(ckpt_layer)
        assert token_capacity > 0, "No Spcae Left For Activation"
        chunk_size = (token_capacity // num_chunks) // 256 * 256 #we hope most of short sequences' length is less than this chunk_size
        num_small_chunks = sum(1 if _ <= chunk_size else 0 for _ in seqlens)
        if num_small_chunks == 0:
            tot_chunk_num = math.ceil(sum(_ for _ in seqlens) / chunk_size)
            avg_comp = sum(self.time_cost_no_beta(SeqChunkMetaData(offset=0, cu_seqlens_q_cpu=np.array([0, _], dtype=np.int32), sequence_ids_cpu=[0]), ckpt_layer) for _ in seqlens) / tot_chunk_num   
        else:
            tot_chunk_num = math.ceil(sum(_ if _ <= chunk_size else 0 for _ in seqlens) / chunk_size)
            avg_comp = sum(self.time_cost_no_beta(SeqChunkMetaData(offset=0, cu_seqlens_q_cpu=np.array([0, _], dtype=np.int32), sequence_ids_cpu=[0]), ckpt_layer) if _ <= chunk_size else 0 for _ in seqlens) / tot_chunk_num
        shard_chunk = math.ceil(self.time_cost_no_beta(SeqChunkMetaData(offset=0, cu_seqlens_q_cpu=np.array([0, max_seqlen], dtype=np.int32), sequence_ids_cpu=[0]), ckpt_layer) / avg_comp)
        pre_shard_len = math.ceil(max_seqlen / chunk_size) * chunk_size
        bwd_alpha_1 = self.cost_model.bwd_alpha_1_with_ckpt(ckpt_layer=ckpt_layer)
        bwd_alpha_2 = self.cost_model.bwd_alpha_2_with_comm(ckpt_layer=ckpt_layer)
        shard_mesh = self.bwd_even_shard(pre_shard_len, shard_chunk, bwd_alpha_1, bwd_alpha_2)
        return shard_mesh

    def preshard_seqs(self, seqlens: List[int], shard_mesh: List[int]):
        good_chunks = []
        tail_chunks = []
        short_chunks = []
        seq_id = 0
        for seqlen in seqlens:
            num_chunk = 0
            for shard_len in shard_mesh[1:]:
                if shard_len >= seqlen:
                    if num_chunk == 0:
                        short_chunks.append(SeqChunkMetaData(offset=0, cu_seqlens_q_cpu=np.array([0, seqlen], dtype = np.int32), 
                                                                sequence_ids_cpu=[seq_id], use_cache=False, is_last_chunk=True, chunk_rank=0))
                    else:
                        tail_chunks.append(SeqChunkMetaData(offset=shard_mesh[num_chunk], cu_seqlens_q_cpu=np.array([0, seqlen - shard_mesh[num_chunk]], dtype = np.int32), 
                                                                sequence_ids_cpu=[seq_id], use_cache=True, is_last_chunk=True, chunk_rank=num_chunk))               
                    break
                else:
                    good_chunks.append(SeqChunkMetaData(offset=shard_mesh[num_chunk], cu_seqlens_q_cpu=np.array([0, shard_len - shard_mesh[num_chunk]], dtype = np.int32), 
                                                                sequence_ids_cpu=[seq_id], use_cache=True, is_last_chunk=False, chunk_rank=num_chunk))
                num_chunk += 1
            seq_id += 1
        return good_chunks, tail_chunks, short_chunks


    def pack_chunks_memory_balanced(self, tail_chunks, short_chunks: List[SeqChunkMetaData], ceil_time, ckpt_layer):
        short_seqs = [(self.time_cost_no_beta(chunk_meta, ckpt_layer), chunk_meta) for chunk_meta in short_chunks]
        short_seqs.sort(reverse=True, key=lambda x:x[0])
        tot_time = 0
        for tail_chunk in tail_chunks:
            tot_time += self.time_cost_no_beta(tail_chunk, ckpt_layer)
        for short_chunk in short_chunks:
            tot_time += self.time_cost_no_beta(short_chunk, ckpt_layer)
        chunk_num = max(min(math.ceil(tot_time / ceil_time), len(tail_chunks) + len(short_chunks)), len(tail_chunks))
        token_numbers = [0] * chunk_num
        tot_times = [0] * chunk_num
        time_div_tokens = [None] *chunk_num
        chunk_metas = [None] * chunk_num

        token_capacity = self.cost_model.token_capacity_with_ckpt(ckpt_layer=ckpt_layer)
        for i in range(chunk_num):
            if i < len(tail_chunks):
                token_numbers[i] += tail_chunks[i].token_count
                tot_times[i] += self.time_cost_no_beta(tail_chunks[i], ckpt_layer)
                time_div_tokens[i] = (tot_times[i]/ token_numbers[i], i)
                chunk_metas[i] = tail_chunks[i]
            else:
                time_cost, short_seq_meta = short_seqs.pop(0)
                token_numbers[i] += short_seq_meta.token_count
                tot_times[i] += time_cost
                time_div_tokens[i] = (tot_times[i]/token_numbers[i], i)
                chunk_metas[i] = short_seq_meta
        
        tot_token = sum(tail_chunk.token_count for tail_chunk in tail_chunks) + sum(
            short_chunk.token_count for short_chunk in short_chunks
        )
        mem_var = 0
        token_var = math.ceil(mem_var * self.cost_model.cluster_size / self.cost_model.act_per_token)
        token_ceil = (math.ceil(tot_token / chunk_num) + token_var) // 256 * 256
        time_div_tokens = SortedList(time_div_tokens)
        while len(short_seqs) > 0:
            cost, short_seq = short_seqs.pop(0)
            while True:
                feasible_ceil_time = False
                for i in range(chunk_num):
                    _, bucket_idx = time_div_tokens[i]
                    flag = False
                    if tot_times[bucket_idx] + cost <= ceil_time:
                        feasible_ceil_time = True
                    if tot_times[bucket_idx] + cost <= ceil_time and token_numbers[bucket_idx] + short_seq.token_count <= token_ceil:
                        chunk_meta = chunk_metas[bucket_idx]
                        new_cu_seqlens = np.zeros(len(chunk_meta.cu_seqlens_q_cpu) + 1, dtype=np.int32)
                        new_cu_seqlens[:len(chunk_meta.cu_seqlens_q_cpu)] = chunk_meta.cu_seqlens_q_cpu
                        new_cu_seqlens[-1] = chunk_meta.cu_seqlens_q_cpu[-1] + short_seq.cu_seqlens_q_cpu[-1]
                        self._append_chunk(chunk_meta, short_seq, new_cu_seqlens)
                        tot_times[bucket_idx] += cost
                        token_numbers[bucket_idx] = int(new_cu_seqlens[-1])
                        # time_div_tokens[i] = (tot_times[bucket_idx]/ token_numbers[bucket_idx], bucket_idx)
                        time_div_tokens.pop(i)
                        time_div_tokens.add((tot_times[bucket_idx]/ token_numbers[bucket_idx], bucket_idx))
                        flag = True
                        break
                if flag:
                    break
                if not feasible_ceil_time:
                    ceil_time = min(tot_times) + cost
                    continue
                if token_ceil < token_capacity // self.cost_model.pp_deg:
                    # find the one has minimum tokens that can accomodate this sequence within time ceil
                    min_token = 1e10
                    min_idx = -1
                    for i in range(chunk_num):
                        if tot_times[i] + cost <= ceil_time:
                            if token_numbers[i] <= min_token and token_numbers[i] + short_seq.token_count <= token_capacity // self.cost_model.pp_deg:
                                min_idx = i
                                min_token = token_numbers[i]
                    if min_idx != -1:
                        token_ceil = min_token + short_seq.token_count
                        continue
                #create a now bucket
                token_numbers.append(short_seq.token_count)
                tot_times.append(cost)
                chunk_metas.append(short_seq)
                time_div_tokens.add((tot_times[chunk_num]/ token_numbers[chunk_num], chunk_num))
                chunk_num += 1
                break
        return chunk_metas



    #time balanced but memory is not balanced
    def pack_chunks_time_gready(self, tail_chunks, short_chunks: List[SeqChunkMetaData], ceil_time, ckpt_layer):
        short_seqs = [(self.time_cost_no_beta(chunk_meta, ckpt_layer), chunk_meta) for chunk_meta in short_chunks]
        short_seqs.sort(reverse=True, key=lambda x:x[0])
        tail_seqs = [(self.time_cost_no_beta(chunk_meta, ckpt_layer), chunk_meta) for chunk_meta in tail_chunks]
        tail_seqs.sort(reverse=True, key=lambda x : x[0])
        remaining_seqs = []
        for short_cost, short_seq in short_seqs:
            flag = False
            for i in range(len(tail_seqs)):
                tail_cost, tail_seq = tail_seqs[i]
                if tail_cost + short_cost <= ceil_time:
                    new_cost = tail_cost + short_cost
                    new_cu_seqlens = np.zeros(len(tail_seq.cu_seqlens_q_cpu) + 1, dtype=np.int32)
                    new_cu_seqlens[:len(tail_seq.cu_seqlens_q_cpu)] = tail_seq.cu_seqlens_q_cpu
                    new_cu_seqlens[-1] = tail_seq.cu_seqlens_q_cpu[-1] + short_seq.cu_seqlens_q_cpu[-1]
                    self._append_chunk(tail_seq, short_seq, new_cu_seqlens)
                    tail_seqs[i] = (new_cost, tail_seq)
                    flag = True
                    break
            if not flag:
                remaining_seqs.append((short_cost, short_seq))
        combined_seqs = []
        for short_cost, short_seq in remaining_seqs:
            flag = False
            for i in range(len(combined_seqs)):
                combined_cost, combined_seq = combined_seqs[i]
                if combined_cost + short_cost <= ceil_time:
                    new_cost = combined_cost + short_cost
                    new_cu_seqlens = np.zeros(len(combined_seq.cu_seqlens_q_cpu) + 1, dtype=np.int32)
                    new_cu_seqlens[:len(combined_seq.cu_seqlens_q_cpu)] = combined_seq.cu_seqlens_q_cpu
                    new_cu_seqlens[-1] = new_cu_seqlens[-2] + short_seq.cu_seqlens_q_cpu[-1]
                    self._append_chunk(combined_seq, short_seq, new_cu_seqlens)
                    combined_seqs[i] = (new_cost, combined_seq)
                    flag = True
                    break
            if not flag:
                combined_seqs.append((short_cost, short_seq))
        tail_seqs.extend(combined_seqs)
        res = [tail_seq[1] for tail_seq in tail_seqs]
        return res

    def pack_chunks_mem_greedy(self, tail_chunks:List[SeqChunkMetaData], short_chunks:List[SeqChunkMetaData], chunk_size):
        short_seqs = [(chunk_meta.token_count, chunk_meta) for chunk_meta in short_chunks]
        short_seqs.sort(reverse=True, key=lambda x:x[0])
        tail_seqs = [(chunk_meta.token_count, chunk_meta) for chunk_meta in tail_chunks]
        tail_seqs.sort(reverse=True, key=lambda x : x[0])
        remaining_seqs = []
        for short_cost, short_seq in short_seqs:
            flag = False
            for i in range(len(tail_seqs)):
                tail_cost, tail_seq = tail_seqs[i]
                if tail_cost + short_cost <= chunk_size:
                    new_cost = tail_cost + short_cost
                    new_cu_seqlens = np.zeros(len(tail_seq.cu_seqlens_q_cpu) + 1, dtype=np.int32)
                    new_cu_seqlens[:len(tail_seq.cu_seqlens_q_cpu)] = tail_seq.cu_seqlens_q_cpu
                    new_cu_seqlens[-1] = tail_seq.cu_seqlens_q_cpu[-1] + short_seq.cu_seqlens_q_cpu[-1]
                    self._append_chunk(tail_seq, short_seq, new_cu_seqlens)
                    tail_seqs[i] = (new_cost, tail_seq)
                    flag = True
                    break
            if not flag:
                remaining_seqs.append((short_cost, short_seq))
        combined_seqs = []
        for short_cost, short_seq in remaining_seqs:
            flag = False
            for i in range(len(combined_seqs)):
                combined_cost, combined_seq = combined_seqs[i]
                if combined_cost + short_cost <= chunk_size:
                    new_cost = combined_cost + short_cost
                    new_cu_seqlens = np.zeros(len(combined_seq.cu_seqlens_q_cpu) + 1, dtype=np.int32)
                    new_cu_seqlens[:len(combined_seq.cu_seqlens_q_cpu)] = combined_seq.cu_seqlens_q_cpu
                    new_cu_seqlens[-1] = new_cu_seqlens[-2] + short_seq.cu_seqlens_q_cpu[-1]
                    self._append_chunk(combined_seq, short_seq, new_cu_seqlens)
                    combined_seqs[i] = (new_cost, combined_seq)
                    flag = True
                    break
            if not flag:
                combined_seqs.append((short_cost, short_seq))
        tail_seqs.extend(combined_seqs)
        res = [tail_seq[1] for tail_seq in tail_seqs]
        return res



    def time_cost_no_beta(self, chunk_meta: SeqChunkMetaData, ckpt_layer):
        #only consider bwd's time cost
        _, bwd_comp_no_beta, _ = self.cost_model.cost_comp(chunk_meta, ckpt_layer, with_beta=False)
        if self.cost_model.sp_deg > 1:
            cost_comm_no_beta = self.cost_model.cost_comm_all2all(chunk_meta, extra_layer=ckpt_layer, with_beta=False)
            return bwd_comp_no_beta + cost_comm_no_beta
        else:
            return bwd_comp_no_beta

    def dynamic_split(self, seqlens: List[int], num_chunks:int, ckpt_layer: int):
        # 1.determine preshard mesh, computation balanced, memory efficient
        # 2.combine tail chunk with short chunk
        # 3.combine remaining short chunk
        if num_chunks > 1:
            shard_mesh = self.get_preshard_mesh(seqlens, num_chunks, ckpt_layer)
            # if not hasattr(self.args, "local_rank") or (self.args.local_rank == 0):
            #     print(f"ChunkNum {num_chunks}'s shard mesh: ",shard_mesh)
            good_chunks, tail_chunks, short_chunks = self.preshard_seqs(seqlens, shard_mesh)
            ceil_time = self.time_cost_no_beta(SeqChunkMetaData(offset=0, cu_seqlens_q_cpu=np.array([0, shard_mesh[1]], dtype=np.int32), sequence_ids_cpu=[0]), ckpt_layer)
        else:
            good_chunks, tail_chunks = [], []
            short_chunks = [SeqChunkMetaData(offset=0, cu_seqlens_q_cpu=np.array([0, seqlen], dtype = np.int32), sequence_ids_cpu=[seq_id],\
                     use_cache=False, is_last_chunk=True, chunk_rank=0) for seq_id, seqlen in enumerate(seqlens)]
            _num_chunks = math.ceil(sum(seqlens) / self.cost_model.token_capacity_with_ckpt(ckpt_layer))
            ceil_time = sum(self.time_cost_no_beta(_short_chunk, ckpt_layer)for _short_chunk in short_chunks) / _num_chunks

        if self.args.pack_type == "infini":
            combined_chunks = self.pack_chunks_memory_balanced(tail_chunks, short_chunks, ceil_time, ckpt_layer)
        else:
            combined_chunks = self.pack_chunks_time_gready(tail_chunks, short_chunks, ceil_time, ckpt_layer)
        res = []    
        for good_chunk in good_chunks:
            res.append((good_chunk.sequence_id, good_chunk.chunk_rank, good_chunk))
        for combined_chunk in combined_chunks:
            combined_chunk = combined_chunk
            res.append((combined_chunk.sequence_id, combined_chunk.chunk_rank, combined_chunk)) 
        res.sort()
        res_ = []
        for chunk in res:
            res_.append(chunk[-1])
        return res_
