"""
given a list of SeqChunkMetaData, return a list of ScheduleMetaData
"""
from utils import SeqChunkMetaData, ScheduleMetaData
from .costmodel import CostModel
from utils import parallel_state, Operate, ScheduleType
from typing import List
from utils import process_schedule_meta

class Scheduler:
    def __init__(self, cost_model: CostModel, args):
        self.cost_model = cost_model
        self.args = args

    def token_verify(self, sche_list: List[ScheduleMetaData], chunk_metas: List[SeqChunkMetaData]):
        tot_token = 0
        for chunk_meta in chunk_metas:
            tot_token += chunk_meta.token_count
        ours_token = 0
        pre_meta=set()
        for sche_meta in sche_list:
            if sche_meta in pre_meta:
                continue
            if sche_meta.op == Operate.BWD:
                ours_token += sche_meta.chunk_meta.token_count
            pre_meta.add(sche_meta)
        assert tot_token == ours_token, "Wrong Schedule"
    
    def simple_verify(self, sche_list: List[ScheduleMetaData], chunk_metas: List[SeqChunkMetaData]):
        # verify correctness of schedule
        self.token_verify(sche_list,chunk_metas)
        seq_id_chunk={}
        for chunk in chunk_metas:
            seq_id_chunk[chunk.sequence_id,chunk.chunk_rank]=chunk
        pre_meta=set()
        for sche_meta in sche_list:
            if sche_meta.op == Operate.BWD:
                assert ((Operate.FWD, sche_meta.chunk_meta) in pre_meta), "Wrong Schedule"
                assert (sche_meta.chunk_meta.is_last_chunk or ((Operate.BWD, seq_id_chunk[sche_meta.chunk_meta.sequence_id,sche_meta.chunk_meta.chunk_rank+1]) in pre_meta)), "Wrong Schedule"
                # assert (ScheduleMetaData(op=Operate.FWD, chunk_meta=sche_meta.chunk_meta) in pre_meta), "Wrong Schedule"
                # assert (sche_meta.chunk_meta.is_last_chunk or (ScheduleMetaData(op=Operate.BWD, chunk_meta=seq_id_chunk[sche_meta.chunk_meta.sequence_id,sche_meta.chunk_meta.chunk_rank+1]) in pre_meta)), "Wrong Schedule"
            else:
                assert (sche_meta.chunk_meta.chunk_rank==0 or ((Operate.FWD, seq_id_chunk[sche_meta.chunk_meta.sequence_id,sche_meta.chunk_meta.chunk_rank-1]) in pre_meta)), "Wrong Schedule"
            pre_meta.add((sche_meta.op,sche_meta.chunk_meta))
            # pre_meta.add(sche_meta)


    def process_consec_chunks(self, consec_chunks: List[SeqChunkMetaData], fwd_queue: List, bwd_queue: List, max_chunk_num) -> List[ScheduleMetaData]:
        tot_token = 0
        fwd_chunks = []
        fwd_ckpt_chunks = []
        while len(consec_chunks) > 0:
            chunk_meta = consec_chunks.pop()
            # if tot_token + chunk_meta.cu_seqlens[-1].item() <= token_capacity:
            if len(fwd_chunks) < max_chunk_num:
                fwd_chunks.append(chunk_meta)
                tot_token += chunk_meta.token_count
            else:
                fwd_ckpt_chunks.append(chunk_meta)
                tot_token += chunk_meta.token_count
            bwd_queue.append(ScheduleMetaData(op=Operate.BWD, chunk_meta=chunk_meta))

        num_ckpt_chunks = len(fwd_ckpt_chunks)
        for i in range(1, num_ckpt_chunks + 1):
            fwd_queue.append(ScheduleMetaData(op=Operate.FWD, chunk_meta = fwd_ckpt_chunks[num_ckpt_chunks - i]))
        while len(fwd_chunks) > 0:
            fwd_chunk = fwd_chunks.pop()
            fwd_queue.append(ScheduleMetaData(op=Operate.FWD, chunk_meta = fwd_chunk))
        while len(fwd_ckpt_chunks) > 0:
            fwd_chunk = fwd_ckpt_chunks.pop(0)
            fwd_queue.append(ScheduleMetaData(op=Operate.FWD, chunk_meta = fwd_chunk))


    def insert_send_recv(self, pp_rank, schedule_list: List[List[ScheduleMetaData]]) -> List[ScheduleMetaData]:
        '''
            insert send & recv schedule commands to support really execution
        '''
        assert self.cost_model.pp_deg > 1, "send/recv exists only when pp is enabled"
        cur_schedule = schedule_list[pp_rank]
        recv_list = [None] * (len(cur_schedule) + 1)
        send_list = [None] * (len(cur_schedule) + 1)
        send_chunk_metas = [None] * (len(cur_schedule) + 1)
        recv_chunk_metas = [None] * (len(cur_schedule) + 1)
        visited = {}
        for i in range(len(cur_schedule)):
            cur_chunk = (cur_schedule[i].chunk_meta.sequence_id, cur_schedule[i].chunk_meta.offset, 1 if cur_schedule[i].op == Operate.BWD else 0)
            if cur_chunk not in visited.keys():
                if cur_schedule[i].op == Operate.BWD:
                    if pp_rank < self.cost_model.pp_deg - 1:
                        recv_list[i] = Operate.RECV_BWD
                        recv_chunk_metas[i] = cur_schedule[i].chunk_meta
                    if pp_rank > 0:
                        send_list[i + 1] = Operate.SEND_BWD
                        send_chunk_metas[i + 1] = cur_schedule[i].chunk_meta
                else:
                    if pp_rank > 0:
                        recv_list[i] = Operate.RECV_FWD
                        recv_chunk_metas[i] = cur_schedule[i].chunk_meta
                    if pp_rank < self.cost_model.pp_deg - 1:
                        send_list[i + 1] = Operate.SEND_FWD
                        send_chunk_metas[i + 1] = cur_schedule[i].chunk_meta
            visited[cur_chunk] = True
        comm_list = [Operate.NONE] * (len(cur_schedule) + 1)

        for i in range(len(recv_list)):
            if recv_list[i] == Operate.RECV_FWD and send_list[i] == Operate.SEND_FWD:
                comm_list[i] = ScheduleMetaData(op=Operate.SEND_FWD_RECV_FWD)
            elif recv_list[i] == Operate.RECV_FWD and send_list[i] == Operate.SEND_BWD:
                comm_list[i] = ScheduleMetaData(op=Operate.SEND_BWD_RECV_FWD)
            elif recv_list[i] == Operate.RECV_FWD and send_list[i] == None:
                comm_list[i] = ScheduleMetaData(op=Operate.RECV_FWD)
            elif recv_list[i] == Operate.RECV_BWD and send_list[i] == Operate.SEND_FWD:
                comm_list[i] = ScheduleMetaData(op=Operate.SEND_FWD_RECV_BWD)
            elif recv_list[i] == Operate.RECV_BWD and send_list[i] == Operate.SEND_BWD:
                comm_list[i] = ScheduleMetaData(op=Operate.SEND_BWD_RECV_BWD)
            elif recv_list[i] == Operate.RECV_BWD and send_list[i] == None:
                comm_list[i] = ScheduleMetaData(op=Operate.RECV_BWD)
            elif recv_list[i] == None and send_list[i] == Operate.SEND_FWD:
                comm_list[i] = ScheduleMetaData(op=Operate.SEND_FWD)
            elif recv_list[i] == None and send_list[i] == Operate.SEND_BWD:
                comm_list[i] = ScheduleMetaData(op=Operate.SEND_BWD)
            elif recv_list[i] == None and send_list[i] == None:
                comm_list[i] = ScheduleMetaData(op=Operate.NONE)

        for i in range(len(recv_list)):
            comm_list[i].chunk_meta = send_chunk_metas[i]
            comm_list[i].recv_chunk_meta = recv_chunk_metas[i]

        schedules = []
        for i in range(len(cur_schedule)):
            if comm_list[i].op != Operate.NONE:
                schedules.append(comm_list[i])
            schedules.append(cur_schedule[i])
        if comm_list[-1].op != Operate.NONE:
            schedules.append(comm_list[-1])
        return schedules
    
    def insert_send_recv_call_back(self, pp_rank, schedule_list: List[List[ScheduleMetaData]]):
        # try to fix a NCCL bug
        if pp_rank == self.cost_model.pp_deg - 1:
            return self.insert_send_recv(pp_rank, schedule_list)
        else:
            sched_cur = self.insert_send_recv(pp_rank, schedule_list)
            sched_next = self.insert_send_recv(pp_rank + 1, schedule_list)
            cur_list = []
            while len(sched_cur) > 0 and len(sched_next) > 0:
                cur_meta = sched_cur.pop(0)
                end = False
                if cur_meta.op in [Operate.FWD, Operate.BWD]:
                    cur_list.append(cur_meta)
                    continue
                if cur_meta.op != Operate.SEND_FWD_RECV_BWD:
                    cur_list.append(cur_meta)
                    if cur_meta.op in [Operate.SEND_BWD, Operate.RECV_FWD, Operate.SEND_BWD_RECV_FWD]:
                        continue
                    else:
                        if cur_meta.op in [Operate.SEND_FWD, Operate.SEND_FWD_RECV_FWD]:
                            next_meta = sched_next.pop(0)
                            while next_meta.op not in [Operate.RECV_FWD, Operate.SEND_FWD_RECV_FWD, Operate.SEND_BWD_RECV_FWD]:
                                next_meta = sched_next.pop(0)
                            if next_meta.op == Operate.SEND_BWD_RECV_FWD:
                                cur_meta = sched_cur.pop(0)
                                cur_list.append(cur_meta)
                                while cur_meta.op not in [Operate.RECV_BWD, Operate.SEND_BWD_RECV_BWD, Operate.SEND_FWD_RECV_BWD]:
                                    cur_meta = sched_cur.pop(0)
                                    cur_list.append(cur_meta)
                        elif cur_meta.op in [Operate.RECV_BWD, Operate.SEND_BWD_RECV_BWD]:
                            next_meta = sched_next.pop(0)
                            while next_meta.op not in [Operate.SEND_BWD, Operate.SEND_BWD_RECV_BWD, Operate.SEND_BWD_RECV_FWD]:
                                next_meta = sched_next.pop(0)
                            if next_meta.op == Operate.SEND_BWD_RECV_FWD:
                                cur_meta = sched_cur.pop(0)
                                cur_list.append(cur_meta)
                                while cur_meta.op not in [Operate.SEND_FWD, Operate.SEND_FWD_RECV_FWD, Operate.SEND_FWD_RECV_BWD]:
                                    cur_meta = sched_cur.pop(0)
                                    cur_list.append(cur_meta)
            
                else:
                    next_meta = sched_next.pop(0)
                    while next_meta.op not in [Operate.RECV_FWD, Operate.SEND_FWD_RECV_FWD, Operate.SEND_BWD_RECV_FWD, Operate.SEND_BWD, Operate.SEND_BWD_RECV_BWD]:
                        next_meta = sched_next.pop(0)
                    if next_meta.op == Operate.SEND_BWD_RECV_FWD:
                        cur_list.append(cur_meta)
                        continue
                    elif next_meta.op in [Operate.RECV_FWD, Operate.SEND_FWD_RECV_FWD]:
                        cur_list.append(ScheduleMetaData(op=Operate.SEND_FWD, chunk_meta=cur_meta.chunk_meta))
                        cur_list.append(ScheduleMetaData(op=Operate.RECV_BWD, recv_chunk_meta=cur_meta.recv_chunk_meta))
                        while next_meta.op not in [Operate.SEND_BWD, Operate.SEND_BWD_RECV_BWD, Operate.SEND_BWD_RECV_FWD]:
                            next_meta = sched_next.pop(0)
                    else:
                        cur_list.append(ScheduleMetaData(op=Operate.RECV_BWD, recv_chunk_meta=cur_meta.recv_chunk_meta))   
                        cur_list.append(ScheduleMetaData(op=Operate.SEND_FWD, chunk_meta=cur_meta.chunk_meta))
                        while next_meta.op not in [Operate.RECV_FWD, Operate.SEND_FWD_RECV_FWD, Operate.SEND_BWD_RECV_FWD]:
                            next_meta = sched_next.pop(0)
            cur_list.extend(sched_cur)
            return cur_list



    def schedule(self, chunk_metas: List[SeqChunkMetaData], ckpt_layer, process_sche_meta=True):
        if self.args.schedule_type != ScheduleType.InfiniPipe_adap_ckpt:
            raise NotImplementedError(f"{self.args.schedule_type} Scheduling Algorithm not implemented yet")
        schedule_metas = self.schedule_InfiniPipe_adap_ckpt(chunk_metas)
        if process_sche_meta:
            process_schedule_meta(schedule_metas)
        return schedule_metas

    def global_schedule(self, chunk_metas: List[SeqChunkMetaData], ckpt_layer):
        """
            return List[List[ScheduleMetaData]] rather than List[ScheduleMetaData] as simulator schedules globally
        """
        from copy import deepcopy
        chunk_metas = deepcopy(chunk_metas)
        if self.args.schedule_type != ScheduleType.InfiniPipe_adap_ckpt:
            raise NotImplementedError(f"{self.args.schedule_type} Scheduling Algorithm not implemented yet")
        global_schedule_metas = self.schedule_InfiniPipe_adap_ckpt_globally(chunk_metas)
        for local_schedule_metas in global_schedule_metas:
            process_schedule_meta(local_schedule_metas)
        return global_schedule_metas

    def schedule_single_stage(self, chunk_metas: List[SeqChunkMetaData]):
        schedule_metas = []
        meta_stack = []
        seqs = []
        from copy import deepcopy
        chunk_metas_ = deepcopy(chunk_metas)
        while len(chunk_metas_) > 0:
            chunk_meta = chunk_metas_.pop(0)
            seq = [chunk_meta]
            while len(chunk_metas_) > 0 and chunk_metas_[0].sequence_id == chunk_meta.sequence_id:
                seq.append(chunk_metas_.pop(0))
            seqs.append(seq)
        for seq in seqs:
            for _ in seq:
                schedule_metas.append(ScheduleMetaData(op=Operate.FWD, chunk_meta=_))
                meta_stack.append(ScheduleMetaData(op=Operate.BWD, chunk_meta=_))
            while len(meta_stack) > 0:
                schedule_metas.append(meta_stack.pop())
        return schedule_metas

    def schedule_InfiniPipe_fix_ckpt_globally(self, chunk_metas: List [SeqChunkMetaData], ckpt_layer):
        '''      
            Algorithm: aim to use minimum number of pipelines to schedule the chunks
            Input: chunk_metas, d_pp
            Output: schedule_metas 
            1: SEQs ← formulate_seq(chunk_metas)
            2: SEQs.reverse()
            3: while len(SEQs) > 0 do
            4:     seq ← SEQs.pop(0)
            5:     pipe ← [seq]
            6:     for k in range(d_pp - 1) do
            7:         new_pipe ← search_pipe(pipe, k, SEQs)
            8:         if len(new_pipe) > len(pipe) then
            9:             pipe ← new_pipe
            10:        end
            11:    end
            12:    schedules ← formulate_schedule(pipe)
            13:    schedule_metas.extend(schedules)
            14: end
            15: return schedule_metas
        '''
        def search_pipe_(first_seq: List[SeqChunkMetaData], k, unsafe_seqs:List[List[SeqChunkMetaData]], pp_deg, ckpt_layer):
            first_seq_ckpt_chunk = self.cost_model.get_ckpt_chunks(first_seq, ckpt_layer)
            bwd_stacks = []
            bwd_queue_ = []
            bwd_queue = []
            pipes = [first_seq]
            mem_avai = self.cost_model.memory_capacity_gb - self.cost_model.model_states
            last_stage_mem = first_stage_mem = 0
            for _ in first_seq[first_seq_ckpt_chunk:]:
                cost_act = self.cost_model.cost_act(_, ckpt_layer, include_kv_grad=True)
                last_stage_mem += cost_act
                first_stage_mem += cost_act
                bwd_stacks.append(cost_act)
            for _ in first_seq[:first_seq_ckpt_chunk]:
                last_stage_mem += self.cost_model.cost_kv(_, include_grad=True)
                first_stage_mem += self.cost_model.cost_kv(_, include_grad=True)

            while len(bwd_stacks) > 0:
                bwd_queue_.append(bwd_stacks.pop())
            # prefill done
            accu = 0 
            for seq_ in unsafe_seqs:
                if len(seq_) <= len(bwd_queue_):
                    _first_mem = first_stage_mem
                    _last_mem = last_stage_mem
                    tmp_accu = accu
                    ckpt_seq_ = self.cost_model.get_ckpt_chunks(seq_, ckpt_layer)
                    flag = True
                    ckpt_num = 0
                    contain_kv_grad = len(seq_) > (k - tmp_accu)
                    # contain_kv_grad and not last chunk, then kv_grad cost need to be added, for both ckpt or not
                    # contain_kv_grad and last chunk, original
                    for i in range(len(seq_)):
                        _last_mem -= bwd_queue_[i]
                        if i >= ckpt_seq_:
                            _last_mem += self.cost_model.cost_act(seq_[i], ckpt_layer, include_kv_grad=contain_kv_grad)
                        else:
                            # ckpt, add kv cost\
                            _last_mem += self.cost_model.cost_kv(seq_[i], include_grad=contain_kv_grad)

                        if tmp_accu >= pp_deg - 1:
                            if i >= len(bwd_queue):
                                bwd_free = bwd_queue_[(i - len(bwd_queue))]
                            else:
                                bwd_free = bwd_queue[i]
                            _first_mem -= bwd_free

                        if not (tmp_accu < k or i < ckpt_seq_):
                            _first_mem += self.cost_model.cost_act(seq_[i], ckpt_layer, include_kv_grad=contain_kv_grad)          
                        else:
                            ckpt_num += 1
                            # ckpt, add kv cost
                            _first_mem += self.cost_model.cost_kv(seq_[i], include_grad=contain_kv_grad)

                        if _last_mem > mem_avai or _first_mem > mem_avai:
                            flag = False
                            break
                        tmp_accu += 1 

                    if flag:
                        first_stage_mem = _first_mem
                        last_stage_mem = _last_mem
                        pipes.append(seq_)
                        for i in range(len(seq_)):
                            bwd_queue.append(bwd_queue_.pop(0))
                            if accu >= pp_deg - 1:
                                bwd_queue.pop(0)
                            accu += 1
                        for i in range(ckpt_num, len(seq_)):
                            bwd_stacks.append(self.cost_model.cost_act(seq_[i], ckpt_layer, include_kv_grad=True))
                        while len(bwd_stacks) >0:
                            bwd_queue_.append(bwd_stacks.pop())
            return pipes
        
        def formulate_schedule(pipes: List, pp_deg)-> List[List[ScheduleMetaData]]:
            schedule_metas_global = []
            for _ in range(pp_deg):
                schedule_metas_global.append([])

            def create_single_pipe_unit_(seqs: List[List[SeqChunkMetaData]], k, pp_rank, pp_deg, ckpt_layer):
                first_ckpt_num = self.cost_model.get_ckpt_chunks(seqs[0], ckpt_layer)
                sche_metas = []
                bwd_stack = []
                bwd_queue_ = []
                residual_bwd_stacks = []
                for i in range(len(seqs[0])):
                    if i < first_ckpt_num:
                        sche_metas.append(ScheduleMetaData(op=Operate.FWD, chunk_meta=seqs[0][i]))
                        residual_bwd_stacks.append(ScheduleMetaData(op=Operate.BWD, chunk_meta=seqs[0][i]))
                        residual_bwd_stacks.append(ScheduleMetaData(op=Operate.FWD, chunk_meta=seqs[0][i]))
                    else:
                        bwd_stack.append(ScheduleMetaData(op=Operate.BWD, chunk_meta=seqs[0][i]))
                        sche_metas.append(ScheduleMetaData(op=Operate.FWD, chunk_meta=seqs[0][i]))  
                while len(bwd_stack) > 0:
                    bwd_queue_.append(bwd_stack.pop())

                accu = 0
                prefix_len = pp_deg - pp_rank - 1
                bwd_queue = []
                k_budget = min(prefix_len, k)
                for i in range(1, len(seqs)):
                    seq_ = seqs[i]
                    ckpt_num = self.cost_model.get_ckpt_chunks(seq_, ckpt_layer)
                    j = 0
                    act_ckpt = 0
                    for _ in seq_:
                        bwd_queue.append(bwd_queue_.pop(0))
                        if accu >= prefix_len:
                            sche_metas.append(bwd_queue.pop(0))
                        if j <ckpt_num or accu < min(pp_deg - 1, k):
                            act_ckpt += 1
                            residual_bwd_stacks.append(ScheduleMetaData(op=Operate.BWD, chunk_meta=_))
                            if j < ckpt_num or accu < k_budget:
                                residual_bwd_stacks.append(ScheduleMetaData(op=Operate.FWD, chunk_meta=_))
                        if j < ckpt_num or accu < k_budget:
                            sche_metas.append(ScheduleMetaData(op=Operate.FWD, chunk_meta=_))
                        else:
                            sche_metas.append(ScheduleMetaData(op=Operate.FWD, chunk_meta=_))
                        accu += 1
                        j += 1
                    for _ in seq_[act_ckpt:]:
                        bwd_stack.append(ScheduleMetaData(op=Operate.BWD, chunk_meta=_))
                    while len(bwd_stack) > 0:
                        bwd_queue_.append(bwd_stack.pop())
                while len(bwd_queue) > 0:
                    sche_metas.append(bwd_queue.pop(0))
                while len(bwd_queue_) > 0:
                    sche_metas.append(bwd_queue_.pop(0))
                while len(residual_bwd_stacks) > 0:
                    sche_metas.append(residual_bwd_stacks.pop())
                return sche_metas

            for seqs, k in pipes:
                pipe_schedules = [create_single_pipe_unit_(seqs, k, pp_rank, pp_deg, ckpt_layer) for pp_rank in range(pp_deg)]
                for i in range(pp_deg):
                    schedule_metas_global[i].extend(pipe_schedules[i])
            return schedule_metas_global    
        
        unsafe_seqs = []
        from copy import deepcopy
        tmp = deepcopy(chunk_metas)
        while len(chunk_metas) > 0:
            seq = []
            seq_id = chunk_metas[0].sequence_id
            while len(chunk_metas) > 0 and  chunk_metas[0].sequence_id == seq_id:
                seq.append(chunk_metas.pop(0))
            unsafe_seqs.append(seq)
        chunk_metas = tmp
        unsafe_seqs.sort(key = lambda x : len(x), reverse = True)
        pipes = []
        while len(unsafe_seqs) > 0:
            unsafe_seq = unsafe_seqs.pop(0)
            pipe_res = [unsafe_seq]
            final_k = 0
            for k in range(self.cost_model.pp_deg):
                pipe = search_pipe_(unsafe_seq, k, unsafe_seqs, self.cost_model.pp_deg, ckpt_layer)
                if len(pipe) > len(pipe_res):
                    pipe_res = pipe
                    final_k = k
            tmp = []
            while len(unsafe_seqs) > 0:
                unsafe_seq = unsafe_seqs.pop(0)
                if not unsafe_seq[0].sequence_id in [pipe_seq[0].sequence_id for pipe_seq in pipe_res]:
                    tmp.append(unsafe_seq)
            unsafe_seqs = tmp
            pipes.append((pipe_res, final_k))
        
        global_schedules = formulate_schedule(pipes, self.cost_model.pp_deg)
        for schedules in global_schedules:
            self.simple_verify(schedules, chunk_metas)
            # pipe_unit = formulate_schedule(pipe_res, final_k)
        return global_schedules

    def schedule_InfiniPipe_fix_ckpt(self, chunk_metas: List[SeqChunkMetaData], ckpt_layer):
        global_schedules = self.schedule_InfiniPipe_fix_ckpt_globally(chunk_metas, ckpt_layer)
        if parallel_state.pp_deg > 1:
            return self.insert_send_recv_call_back(parallel_state.pp_rank, global_schedules)
        else:
            return global_schedules[parallel_state.pp_rank]

    def schedule_InfiniPipe_adap_ckpt_globally(self, chunk_metas: List[SeqChunkMetaData]):
        # aim to support adaptive ckpt_layer across micro-batches
        # use ckpt_layer to control the memory footprint
        """
        the core of adap_ckpt is to search for a ckpt setup for each chunk, formulated as CKPT[PP_DEG][NUM_CHUNK]
        a rule can be inferred that CKPT[i][j] = CKPT[i+k][j+k], i+k<PP_DEG and j+k < NUM_CHUNK, so the state can be meterialized as C[PP_DEG + NUM_CHUNK - 1]
        CKPT[i][j_bwd] = C[PP_DEG - 1 - i + j_bwd] = C[PP_DEG - 1 - (i+k) + (j_bwd+k)] = CKPT[i+k][j_bwd+k]
        CKPT
        the memory consumption of the i_th chunk with ckpt_layer init_act - ckpt_act, where
            init_act = tokens[i] * M_act / cluster_size = I[i]
            ckpt_act = tokens[i] * M_act / cluster_size * ckpt_layer / n_layer - tokens[i] * ckpt_layer * dim * sizeof(ele) / sp_deg / (1024)**3 * W[i]
                     = ckpt_layer * tokens[i] * (M_act / cluster_size / n_layer - dim * sizeof(ele) * W[i] / sp_deg / (1024)**3)
                     = ckpt_layer * S[i]
            W[i] = 5 if not chunk.is_last_chunk and chunk.use_cache else 1
        let mem[i][j] represents the activation memory of i_th stage after the j_th micro-batch finishes its forward
        get the forward and backward execution queue F[NUM_CHUNK], B[NUM_CHUNK] whose each item represents prefix summation of chunks' token number
        each stage has a context window of chunks ctx[i], sized PP_DEG - pp_rank - 1 + prefill_chunk
        then, mem[i][j] .....
        let P[i][j] represents the lowest peak memory during the after the first i chunks' forward, inserting at most j ckpt_layers
        use binary search and memorized search, x1+x2+x3+...+xn = K = O(n^k) = O(NUM_CHUNK^k), polynomial time solution
        try to cut some branches (further)
        space complexity O(n_layer^NUM_CHUNK) if use array, O(NUM_CHUNK^k) if use dict

        for execution order, if long sequences executed first, context window is large, better when long sequences more
                             if short sequences executed first, long sequences cause drilling, better when long sequeces less
        In fact, each pipline unit has a chunk context, sequences has similar length are organized in a pipeline unit
        Algorithm below:
            1. group sequences that have same number of chunks together
            2. let dp[i][j] represents schedule sequences who have chunks more than i and less than j together, and the minimum execution time
            3. we target dp[0][max_chunk], dp[i][j] = min(time(i,k) + dp[k][j]), i<=k<=j

        All in all, algorithm summrized as below:
            Algorithm: group pipeline units
            Input: chunk_metas, d_pp
            Output: best group strategy
            1: SEQs ← group_seqs(chunk_metas)
            2: SEQs.reverse()
            3: max_chunk ← get_max_chunk(SEQs)
            4: for i in [1, max_chunk]:
                    dp[i][i] ← 0
            5: for l in [1, max_chunk]:
                    for i in [1, max_chunk - l]:
                        dp[i][i+l] = min(time(i+k+1, i+l) + dp[i][i+k]), 0<=k<l
                        trace[i][i+l] = argmin_k {(time(i, i+k) + dp[i+k][i+l])}, 0<=k<l
            6: grouped_seqs ← formulate_pipes(trace)
        
            Algorithm: apply ckpt in single pipeline unit and get minimum execution time
            Input: chunk_metas
            Output: minimum time and ckpt setup
            1. chunk_metas.sort(reverse=True)
            2. F, B ← formulate_execution_queue(chunk_metas)
            4: inf_init(P)   # minimum peak memory after i_th chunk's backward using at most j ckpt_layer
            3. min_ckpt ← binary_seach(C, num_chunk, max_ckpt_layer)
            3. return cost_filling + cost_drilling + cost_ckpt
        """

        def apply_ckpt_and_schedule(_grouped_seqs: List[List[List[SeqChunkMetaData]]], avg_fwd_layer, avg_bwd_layer):
            grouped_seqs = []
            if len(_grouped_seqs) == 0:
                return 0, [0] * (self.cost_model.pp_deg - 1)
            for seqs in _grouped_seqs:
                if len(seqs) != 0:
                    grouped_seqs.append(seqs)
            if len(grouped_seqs) == 0:
                return 0, [0] * (self.cost_model.pp_deg - 1)
            
            F, B = [], []
            init_act_F, ckpt_coe_F = [], []
            grouped_seqs.sort(key = lambda x: len(x[0]), reverse=True)
            seq_chunks = sum(sum(grouped_seqs, []), [])
            pipeline_context = 0
            bwd2fwd = {}
            fwd2bwd = {}
            bwd_idx = 0
            _num_fwd_chunk = 0
            while len(seq_chunks) > 0:
                seq_id = seq_chunks[0].sequence_id
                tmp_stack = []
                while len(seq_chunks) > 0 and seq_chunks[0].sequence_id == seq_id:
                    seq_chunk = seq_chunks.pop(0)
                    tmp_stack.append(seq_chunk)
                    F.append(seq_chunk)
                    _num_fwd_chunk += 1
                pipeline_context = max(pipeline_context, len(tmp_stack))
                tmp = 1
                while len(tmp_stack) > 0:
                    B.append(tmp_stack.pop())
                    bwd2fwd[bwd_idx] = _num_fwd_chunk - tmp
                    fwd2bwd[_num_fwd_chunk - tmp] = bwd_idx
                    
                    bwd_idx += 1
                    tmp += 1
            for _ in range(self.cost_model.pp_deg - 1):
                bwd2fwd[bwd_idx] = bwd_idx
                bwd_idx += 1

            num_chunks = len(F)
            for _ in range(num_chunks):
                init_act_F.append(0), ckpt_coe_F.append(0)
            C = []
            for _ in range(num_chunks + self.cost_model.pp_deg - 1):
                C.append(0)
            cluster_size = self.cost_model.cluster_size
            M_act = self.cost_model.act_per_token_before_lm_head
            element_size = 4 if self.cost_model.mixed_precision == "fp32" else 2
            sp_deg = self.cost_model.sp_deg
            pp_deg = self.cost_model.pp_deg

            for _ in range(num_chunks): # TODO(check correctness)
                seq_chunk = F[_]
                token = seq_chunk.token_count
                init_act_F[_] = token * (M_act / cluster_size) \
                    + (0 if seq_chunk.is_last_chunk else 2*element_size*self.cost_model.n_layer*self.cost_model.kv_hidden_size/self.cost_model.sp_deg*token / (1024)**3) # kv grad
                _dim = self.cost_model.hidden_size if seq_chunk.is_last_chunk else (self.cost_model.hidden_size + 2 * self.cost_model.kv_hidden_size)
                ckpt_coe_F[_] = token * (M_act/(self.cost_model.n_layer*self.cost_model.pp_deg)/self.cost_model.sp_deg - \
                                         _dim * element_size / sp_deg /(1024)**3)

            mem_avai = self.cost_model.memory_capacity_gb - self.cost_model.model_states

            def solve_milp(hide_output = True):
                from pyscipopt import Model
                model = Model("Find Minimum Checkpoint Layer")
                n_var = pp_deg - 1 + num_chunks
                max_ckpt_layer = self.cost_model.n_layer - 1
                vars = []
                for _ in range(n_var):
                    vars.append(model.addVar(f"x{_}", lb=0, ub=max_ckpt_layer, vtype="INTEGER"))
                model.setObjective(sum(vars), "minimize")
                for pp_rank in range(pp_deg):
                    pp_ctx = min(pipeline_context + pp_deg - pp_rank - 1, num_chunks)
                    fwd_indices = set(range(pp_ctx))
                    bwd_idx = 0
                    fwd_chunks = pp_ctx
                    while fwd_chunks <= num_chunks:
                        '''
                        CKPT[pp_rank][j_bwd] = CKPT[pp_deg - 1][pp_deg -1 - pp_rank + j_bwd] = ctx[bwd2fwd[pp_deg - 1 - pp_rank + j_bwd]]
                        CKPT[pp_rank][j_fwd] = CKPT[pp_rank][fwd2bwd[j_fwd]] = ctx[bwd2fwd[pp_deg - 1 - pp_rank + fwd2bwd[j_fwd]]]
                        '''
                        _vars = [vars[bwd2fwd[pp_deg - 1 - pp_rank + fwd2bwd[fwd_idx]]] for fwd_idx in sorted(fwd_indices)]
                        _coes = [-ckpt_coe_F[fwd_idx] for fwd_idx in sorted(fwd_indices)]
                        _C = sum(init_act_F[fwd_idx] for fwd_idx in fwd_indices)
                        if pp_rank == pp_deg - 1:
                            _C += sum(F[fwd_idx].token_count * self.cost_model.act_per_token_lmhead / self.cost_model.sp_deg for fwd_idx in fwd_indices)
                        model.addCons(sum(_var * _coe for _var, _coe in zip(_vars, _coes)) + _C <= mem_avai)
                        fwd_indices.remove(bwd2fwd[bwd_idx])
                        bwd_idx += 1
                        fwd_indices.add(fwd_chunks)
                        fwd_chunks += 1
                model.hideOutput()
                model.setParam("limits/time", 0.1)
                model.setRealParam("limits/gap", 0.02)
                model.optimize()
                status = model.getStatus()
                if status == "infeasible":
                    return 1e5, 1000, None
                elif status == "optimal":
                    return 0, model.getObjVal(), [int(model.getVal(_var)) for _var in vars]
                else:
                    # print("ILP Optimal Solution Not Reached!",)
                    return 0, model.getObjVal(), [int(model.getVal(_var)) for _var in vars]


            # peak_mem, minimum_ckpt_layer, ckpt_setups = solve_binary_search_dfs()
            peak_mem, minimum_ckpt_layer, ckpt_setups = solve_milp()
            if peak_mem > mem_avai:
                return 1e5, None
            return avg_fwd_layer * minimum_ckpt_layer + (avg_fwd_layer + avg_bwd_layer) * self.cost_model.n_layer * (pp_deg - 1), ckpt_setups
        

        def group_pipeline(chunk_metas: List[SeqChunkMetaData]):
            from copy import deepcopy
            # formulate SEQs
            chunks = deepcopy(chunk_metas)
            seqs = []
            while len(chunks) > 0:
                _seq_id = chunks[0].sequence_id
                _seq = []
                while len(chunks) > 0 and chunks[0].sequence_id == _seq_id:
                    _seq.append(chunks.pop(0))
                seqs.append(_seq)
            SEQs = [] #list[list[list[chunk]]]
            max_chunk = max(len(_seq) for _seq in seqs)
            for _ in range(max_chunk + 1):
                SEQs.append([])
            for seq in seqs:
                SEQs[len(seq)].append(seq)


            avg_fwd_layer = sum(self.cost_model.cost(_chunkmeta, op=Operate.FWD, ckpt_layer=0) for _chunkmeta in chunk_metas) / self.cost_model.n_layer / len(chunk_metas)
            avg_bwd_layer = sum(self.cost_model.cost(_chunkmeta, op=Operate.BWD, ckpt_layer=0) for _chunkmeta in chunk_metas) / self.cost_model.n_layer / len(chunk_metas)

            dp = [] # dp[i][j] [max_chunk + 1, max_chunk + 1]
            trace = []
            ckpt_setups = []
            for i in range(max_chunk + 1):
                dp.append(0)
                trace.append(0)
                ckpt_setups.append(None)
            
            for i in range(1, max_chunk + 1):
                min_time = 1e5
                for k in range(i):
                    # [1, i] [1,k]+[k+1,i]
                    _pipe_time, _ckpt_setup = apply_ckpt_and_schedule(SEQs[k+1 : i + 1], avg_fwd_layer, avg_bwd_layer)
                    if _ckpt_setup == None:
                        return None # Out of memory
                    if _pipe_time + dp[k] < min_time:
                        dp[i] = min_time = _pipe_time + dp[k]
                        trace[i] = k
                        ckpt_setups[i] = _ckpt_setup
                        assert _ckpt_setup != None
                        assert sum(len(sum(_, [])) for _ in SEQs[k+1 : i + 1]) + self.cost_model.pp_deg - 1 == len(_ckpt_setup)

            right_chunk = max_chunk
            pipes = []
            assert ckpt_setups[max_chunk] != None, "Can not find a solution"
            while right_chunk > 0:
                t = trace[right_chunk]
                pipes.append((SEQs[t + 1: right_chunk + 1], ckpt_setups[right_chunk]))
                right_chunk = t
            return pipes


        def formulate_pipe_schedule(_grouped_seqs: List[List[List[SeqChunkMetaData]]], ckpt_ctx: List[int]):
            assert len(_grouped_seqs) > 0, "Try to formulate empty pipeline's schedule"
            grouped_seqs = []
            for _seqs in _grouped_seqs:
                if len(_seqs) > 0:
                    grouped_seqs.append(_seqs)
            grouped_seqs.sort(key = lambda x : len(x[0]), reverse=True)
            seq_chunks = sum(sum(grouped_seqs, []), [])
            F, B = [], []
            pipeline_context = 0
            fwd2bwd, bwd2fwd = {}, {}
            bwd_idx = 0
            _num_fwd_chunk = 0
            while len(seq_chunks) > 0:
                seq_id = seq_chunks[0].sequence_id
                tmp_stack = []
                while len(seq_chunks) > 0 and seq_chunks[0].sequence_id == seq_id:
                    seq_chunk = seq_chunks.pop(0)
                    tmp_stack.append(seq_chunk)
                    F.append(seq_chunk)
                    _num_fwd_chunk += 1
                pipeline_context = max(pipeline_context, len(tmp_stack))
                tmp = 1
                while len(tmp_stack) > 0:
                    B.append(tmp_stack.pop())
                    bwd2fwd[bwd_idx] = _num_fwd_chunk - tmp
                    fwd2bwd[_num_fwd_chunk - tmp] = bwd_idx
                    bwd_idx += 1
                    tmp += 1
            for _ in range(self.cost_model.pp_deg - 1):
                bwd2fwd[bwd_idx] = bwd_idx
                bwd_idx += 1
            pp_deg = self.cost_model.pp_deg
            global_schedules = []
            # for pp_rank in range(pp_deg):
            #     for bwd_idx in range(len(F)):
            #         bwd_idx_ctx = bwd2fwd[pp_deg - 1 - pp_rank + bwd_idx]
            #         print(ckpt_ctx[bwd_idx_ctx], end=",")
            #     print()
            for pp_rank in range(self.cost_model.pp_deg):
                local_schedules = []
                prefix = min(pipeline_context + self.cost_model.pp_deg - 1 - pp_rank, len(F))
                fwd_idx, bwd_idx = 0, 0
                while fwd_idx < prefix:
                    fwd_idx_ctx = bwd2fwd[pp_deg - 1 - pp_rank + fwd2bwd[fwd_idx]]
                    local_schedules.append(ScheduleMetaData(op=Operate.FWD, chunk_meta=F[fwd_idx], ckpt_layer=ckpt_ctx[fwd_idx_ctx]))
                    fwd_idx += 1
                while fwd_idx < len(F):
                    fwd_idx_ctx = bwd2fwd[pp_deg - 1 - pp_rank + fwd2bwd[fwd_idx]]
                    local_schedules.append(ScheduleMetaData(op=Operate.BWD, chunk_meta=B[bwd_idx]))
                    local_schedules.append(ScheduleMetaData(op=Operate.FWD, chunk_meta=F[fwd_idx], ckpt_layer=ckpt_ctx[fwd_idx_ctx]))
                    fwd_idx += 1
                    bwd_idx += 1
                while bwd_idx < len(B):
                    bwd_idx_ctx = bwd2fwd[pp_deg - 1 - pp_rank + bwd_idx]
                    local_schedules.append(ScheduleMetaData(op=Operate.BWD, chunk_meta=B[bwd_idx], ckpt_layer=ckpt_ctx[bwd_idx_ctx]))
                    bwd_idx += 1
                global_schedules.append(local_schedules)
            return global_schedules

        global_schedules = []
        for _ in range(self.cost_model.pp_deg):
            global_schedules.append([])
        pipes = group_pipeline(chunk_metas)
        if pipes == None:
            return []
        for pipe in pipes:
            _global_schedules = formulate_pipe_schedule(pipe[0], pipe[1])
            for local_schedules, _local_schedules in zip(global_schedules, _global_schedules):
                local_schedules.extend(_local_schedules)

        for schedules in global_schedules:
            self.simple_verify(schedules, chunk_metas)
        return global_schedules


    def schedule_InfiniPipe_adap_ckpt(self, chunk_metas: List[SeqChunkMetaData]):
        global_schedules = self.schedule_InfiniPipe_adap_ckpt_globally(chunk_metas)
        if parallel_state.pp_deg > 1:
            return self.insert_send_recv_call_back(parallel_state.pp_rank, global_schedules)
        else:
            return global_schedules[parallel_state.pp_rank]
