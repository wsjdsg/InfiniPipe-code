from __future__ import annotations
from dataclasses import dataclass
import torch
from enum import Enum
from typing import List, Optional
import numpy as np

class Operate(Enum):
    NONE = 0
    SEND_FWD = 1
    RECV_FWD = 2
    SEND_BWD = 3
    RECV_BWD = 4
    SEND_FWD_RECV_BWD = 5
    SEND_BWD_RECV_FWD = 6
    SEND_FWD_RECV_FWD = 7 # F then B
    SEND_BWD_RECV_BWD = 8 # F then B
    FWD = 9
    BWD = 10

class SplitType(Enum):
    NO_SPLIT = 0
    EVEN_SPLIT = 1
    DYNAMIC_SPLIT = 2

class ScheduleType(Enum):
    InfiniPipe_adap_ckpt = 0


@dataclass
class SeqChunkMetaData:
    offset: int = 0 # first chunk's offset
    cu_seqlens_q_cpu: Optional[np.ndarray] = None # cpu copy for scheduling / serialization
    effective_token_counts_cpu: Optional[np.ndarray] = None
    sequence_ids_cpu: Optional[List[int]] = None
    effective_token_count: int = 0
    cu_seqlens_q: Optional[torch.Tensor] = None
    cu_seqlens_k: Optional[torch.Tensor] = None
    use_cache: bool = False
    is_last_chunk: bool = True
    chunk_rank: int = 0
    token_count: int = 0
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0

    def __post_init__(self):
        source = self.cu_seqlens_q_cpu
        self.cu_seqlens_q_cpu = None
        effective_counts_source = self.effective_token_counts_cpu
        self.effective_token_counts_cpu = None
        self.cu_seqlens_q = None
        self.cu_seqlens_k = None
        if source is None:
            return
        self.set_cu_seqlens(source, effective_token_counts=effective_counts_source)

    @staticmethod
    def _to_numpy_int32(cu_seqlens) -> np.ndarray:
        if isinstance(cu_seqlens, np.ndarray):
            return np.asarray(cu_seqlens, dtype=np.int32).copy()
        if isinstance(cu_seqlens, list):
            return np.asarray(cu_seqlens, dtype=np.int32)
        if isinstance(cu_seqlens, torch.Tensor):
            return cu_seqlens.detach().cpu().to(torch.int32).numpy().copy()
        raise TypeError(f"Unsupported cu_seqlens type: {type(cu_seqlens)}")

    @staticmethod
    def _to_numpy_int32_or_none(counts) -> Optional[np.ndarray]:
        if counts is None:
            return None
        if isinstance(counts, np.ndarray):
            return np.asarray(counts, dtype=np.int32).copy()
        if isinstance(counts, list):
            return np.asarray(counts, dtype=np.int32)
        if isinstance(counts, torch.Tensor):
            return counts.detach().cpu().to(torch.int32).numpy().copy()
        raise TypeError(f"Unsupported effective_token_counts type: {type(counts)}")

    def set_cu_seqlens(
        self,
        cu_seqlens,
        effective_token_counts=None,
    ):
        cu_seqlens_q_cpu = self._to_numpy_int32(cu_seqlens)
        object.__setattr__(self, "cu_seqlens_q_cpu", cu_seqlens_q_cpu)

        if self.token_count == 0:
            self.token_count = int(cu_seqlens_q_cpu[-1])
        else:
            self.token_count = int(cu_seqlens_q_cpu[-1])

        if len(cu_seqlens_q_cpu) > 1:
            diffs = cu_seqlens_q_cpu[1:] - cu_seqlens_q_cpu[:-1]
            self.max_seqlen_q = int(diffs.max())
            first_q_seqlen = int(diffs[0])
            self.max_seqlen_k = max(self.offset + first_q_seqlen, self.max_seqlen_q)
        else:
            self.max_seqlen_q = 0
            self.max_seqlen_k = self.offset

        effective_token_counts_cpu = self._to_numpy_int32_or_none(effective_token_counts)
        if effective_token_counts_cpu is None:
            effective_token_counts_cpu = (
                cu_seqlens_q_cpu[1:] - cu_seqlens_q_cpu[:-1]
            ).astype(np.int32, copy=True)
        expected_seq_count = max(len(cu_seqlens_q_cpu) - 1, 0)
        if effective_token_counts_cpu.shape != (expected_seq_count,):
            raise RuntimeError(
                "SeqChunkMetaData effective_token_counts shape "
                f"{effective_token_counts_cpu.shape} does not match sequence count {expected_seq_count}"
            )
        seq_lengths = (cu_seqlens_q_cpu[1:] - cu_seqlens_q_cpu[:-1]).astype(np.int32, copy=False)
        if np.any(effective_token_counts_cpu < 0) or np.any(effective_token_counts_cpu > seq_lengths):
            raise RuntimeError("effective_token_counts must be within [0, seq_length] for each seq.")
        object.__setattr__(self, "effective_token_counts_cpu", effective_token_counts_cpu)
        object.__setattr__(self, "effective_token_count", int(effective_token_counts_cpu.sum()))
        object.__setattr__(self, "cu_seqlens_q", None)
        object.__setattr__(self, "cu_seqlens_k", None)

        expected_seq_count = max(len(cu_seqlens_q_cpu) - 1, 0)
        if self.sequence_ids_cpu is None:
            raise RuntimeError("SeqChunkMetaData requires sequence_ids_cpu to be set.")
        if len(self.sequence_ids_cpu) != expected_seq_count:
            raise RuntimeError(
                "SeqChunkMetaData sequence_ids length "
                f"{len(self.sequence_ids_cpu)} does not match sequence count {expected_seq_count}"
            )

    @property
    def sequence_id(self) -> int:
        if self.sequence_ids_cpu is None or len(self.sequence_ids_cpu) == 0:
            raise RuntimeError("SeqChunkMetaData.sequence_ids_cpu must contain at least one sequence id.")
        return int(self.sequence_ids_cpu[0])

    def extend_sequence_ids(self, sequence_ids: List[int]):
        current = [] if self.sequence_ids_cpu is None else list(self.sequence_ids_cpu)
        current.extend(int(seq_id) for seq_id in sequence_ids)
        object.__setattr__(self, "sequence_ids_cpu", current)

    def validate_training_data(self, input_ids, labels):
        input_ids_cpu = self._to_numpy_int32(input_ids).astype(np.int64, copy=False)
        labels_cpu = self._to_numpy_int32(labels).astype(np.int64, copy=False)
        if input_ids_cpu.shape != labels_cpu.shape:
            raise RuntimeError(
                f"input_ids and labels must have the same shape, got {input_ids_cpu.shape} and {labels_cpu.shape}"
            )
        if input_ids_cpu.shape != (self.token_count,):
            raise RuntimeError(
                f"Training data shape {input_ids_cpu.shape} does not match token_count {self.token_count}"
            )
        return input_ids_cpu.copy(), labels_cpu.copy()

    def build_position_ids(self, sp_rank: int = 0, sp_deg: int = 1):
        if self.cu_seqlens_q_cpu is None:
            raise RuntimeError("build_position_ids requires cu_seqlens_q_cpu to be set.")
        cu_seqlens_q_cpu = self._to_numpy_int32(self.cu_seqlens_q_cpu)
        position_ids = []
        for idx in range(len(cu_seqlens_q_cpu) - 1):
            seqlen = int(cu_seqlens_q_cpu[idx + 1] - cu_seqlens_q_cpu[idx])
            pos = torch.arange(seqlen, device="cuda", dtype=torch.int32)
            if idx == 0 and self.offset > 0:
                pos = pos + self.offset
            position_ids.append(pos)
        position_ids = torch.cat(position_ids, dim=0).contiguous() if position_ids else None
        if position_ids is not None and sp_deg > 1:
            assert position_ids.numel() % sp_deg == 0, (
                f"Chunk token count {position_ids.numel()} must be divisible by sequence parallel degree {sp_deg}"
            )
            local_token_count = position_ids.numel() // sp_deg
            start = local_token_count * sp_rank
            end = local_token_count * (sp_rank + 1)
            position_ids = position_ids[start:end].contiguous()
        return position_ids

    def build_loss_mask(self, sp_rank: int = 0, sp_deg: int = 1):
        if self.cu_seqlens_q_cpu is None:
            raise RuntimeError("build_loss_mask requires cu_seqlens_q_cpu to be set.")
        cu_seqlens_q_cpu = self._to_numpy_int32(self.cu_seqlens_q_cpu)
        seq_lengths = (cu_seqlens_q_cpu[1:] - cu_seqlens_q_cpu[:-1]).astype(np.int32, copy=False)
        effective_token_counts_cpu = self._to_numpy_int32_or_none(self.effective_token_counts_cpu)
        if effective_token_counts_cpu is None:
            effective_token_counts_cpu = seq_lengths.copy()
        loss_mask_cpu = np.concatenate(
            [
                np.concatenate(
                    (
                        np.ones((int(effective_count),), dtype=np.float32),
                        np.zeros((int(seq_len - effective_count),), dtype=np.float32),
                    )
                )
                for seq_len, effective_count in zip(seq_lengths, effective_token_counts_cpu)
            ]
        ) if len(seq_lengths) > 0 else np.zeros((0,), dtype=np.float32)
        if sp_deg > 1:
            assert loss_mask_cpu.shape[0] % sp_deg == 0, (
                f"Chunk token count {loss_mask_cpu.shape[0]} must be divisible by sequence parallel degree {sp_deg}"
            )
            local_token_count = loss_mask_cpu.shape[0] // sp_deg
            start = local_token_count * sp_rank
            end = local_token_count * (sp_rank + 1)
            loss_mask_cpu = loss_mask_cpu[start:end]
        return torch.as_tensor(
            loss_mask_cpu, dtype=torch.float32, device="cuda"
        ).contiguous()

    def prepare_for_train(self, sp_rank: int = 0, sp_deg: int = 1):
        if self.cu_seqlens_q_cpu is None:
            raise RuntimeError("prepare_for_train requires cu_seqlens_q_cpu to be set.")

        cu_seqlens_q_cpu = self._to_numpy_int32(self.cu_seqlens_q_cpu)
        object.__setattr__(self, "cu_seqlens_q_cpu", cu_seqlens_q_cpu)
        seq_lengths = (cu_seqlens_q_cpu[1:] - cu_seqlens_q_cpu[:-1]).astype(np.int32, copy=False)
        effective_token_counts_cpu = self._to_numpy_int32_or_none(self.effective_token_counts_cpu)
        if effective_token_counts_cpu is None:
            effective_token_counts_cpu = seq_lengths.copy()
        object.__setattr__(self, "effective_token_counts_cpu", effective_token_counts_cpu)
        object.__setattr__(self, "effective_token_count", int(effective_token_counts_cpu.sum()))

        cu_seqlens_q = torch.as_tensor(cu_seqlens_q_cpu, dtype=torch.int32, device="cuda").contiguous()
        cu_seqlens_k = cu_seqlens_q.clone()
        if len(cu_seqlens_q_cpu) > 1 and self.offset > 0:
            cu_seqlens_k[1:] += self.offset

        object.__setattr__(self, "cu_seqlens_q", cu_seqlens_q)
        object.__setattr__(self, "cu_seqlens_k", cu_seqlens_k)

    def __eq__(self, other):
        if not isinstance(other, SeqChunkMetaData):
            return NotImplemented
        return (self.sequence_id, self.chunk_rank) == (other.sequence_id, other.chunk_rank)

    def __hash__(self):
        return hash((self.sequence_id, self.chunk_rank))

    def __str__(self):
        cu_seqlens = self.cu_seqlens_q_cpu
        if cu_seqlens is None and self.cu_seqlens_q is not None:
            cu_seqlens = self.cu_seqlens_q.detach().cpu().tolist()
        elif isinstance(cu_seqlens, np.ndarray):
            cu_seqlens = cu_seqlens.tolist()
        return (
            "SeqChunkMetaData("
            f"offset={self.offset}, "
            f"cu_seqlens_q={cu_seqlens}, "
            f"sequence_ids={self.sequence_ids_cpu}, "
            f"token_count={self.token_count}, "
            f"effective_token_count={self.effective_token_count}, "
            f"is_last_chunk={self.is_last_chunk}"
            ")"
        )


# note: when wrapped with dataclass, it will causes a deep copy when passed as parameters
class ScheduleMetaData:
    '''
    for op==FWD, bwd_schedule_meta need to be set, and after fwd, bwd_schedule_meta.output be set
                if it's not the last pp stage, bwd_schedule_meta.input should also be set
    for op==BWD, output mustn't be None and output_grad mustn't be None if it's not the last pp stage
                if it's not the first pp stage, SEND_BWD's output_grad need to be set
    for op==SEND_FWD, input shouldn't be None
    for op==RECV_FWD, fwd_schedule_metas' input should be set
    for op==SEND_BWD, output_grad shouldn't be None
    for op==RECV_BWD, bwd_schedule_meta's output_grad should be set
    for op==SEND_FWD_RECV_BWD, input shouldn't be None and bwd_schedule_meta's output_grad should be set
    for op==SEND_BWD_RECV_FWD, output_grad shouldn't be None and fwd_schedule_metas's input should be set
    '''

    def __init__(self, op: Operate = Operate.NONE, chunk_meta: SeqChunkMetaData = None,
                 output: torch.Tensor = None, bwd_schedule_meta: ScheduleMetaData = None, 
                        input: torch.Tensor = None, output_grad: torch.Tensor = None,
                        fwd_schedule_metas: List[ScheduleMetaData] = None,
                        send_schedule_meta: ScheduleMetaData = None,
                        recv_chunk_meta: SeqChunkMetaData = None,
                        input_ids_cpu: Optional[np.ndarray] = None,
                        labels_cpu: Optional[np.ndarray] = None,
                        input_ids: torch.Tensor = None,
                        labels: torch.Tensor = None,
                        position_ids: torch.Tensor = None,
                        loss_mask: torch.Tensor = None,
                        global_batch_tokens: int = 0,
                        ckpt_layer = 0,
                        ) -> None:
        self.op = op
        self.chunk_meta = chunk_meta # chunk_meta of input or information about chunk to be sent
        self.recv_chunk_meta = recv_chunk_meta # information about chunk to be received
        self.output = output
        self.bwd_schedule_meta = bwd_schedule_meta # for FWD and RECV_BWD, set the output & input | output_grad
        self.input = input
        self.output_grad = output_grad
        self.fwd_schedule_metas = fwd_schedule_metas # for RECV_FWD, set the input
        self.send_schedule_meta = send_schedule_meta # for FWD & BWD, set the input | output_grad
        self.input_ids_cpu = input_ids_cpu
        self.labels_cpu = labels_cpu
        self.input_ids = input_ids
        self.labels = labels
        self.position_ids = position_ids
        self.loss_mask = loss_mask
        self.global_batch_tokens = global_batch_tokens
        self.ckpt_layer = ckpt_layer

    def set_training_data(self, input_ids, labels):
        if self.chunk_meta is None:
            raise RuntimeError("ScheduleMetaData.set_training_data requires chunk_meta to be set.")
        input_ids_cpu, labels_cpu = self.chunk_meta.validate_training_data(input_ids, labels)
        self.input_ids_cpu = input_ids_cpu
        self.labels_cpu = labels_cpu
        self.input_ids = None
        self.labels = None

    def prepare_for_train(self, sp_rank: int = 0, sp_deg: int = 1):
        if self.chunk_meta is None:
            raise RuntimeError("ScheduleMetaData.prepare_for_train requires chunk_meta to be set.")
        self.chunk_meta.prepare_for_train(sp_rank=sp_rank, sp_deg=sp_deg)
        self.position_ids = self.chunk_meta.build_position_ids(sp_rank=sp_rank, sp_deg=sp_deg)
        self.loss_mask = self.chunk_meta.build_loss_mask(sp_rank=sp_rank, sp_deg=sp_deg)

        self.input_ids = None
        self.labels = None
        if self.input_ids_cpu is not None:
            input_ids_cpu = np.asarray(self.input_ids_cpu, dtype=np.int64)
            labels_cpu = np.asarray(self.labels_cpu, dtype=np.int64)
            if sp_deg > 1:
                assert input_ids_cpu.shape[0] % sp_deg == 0, (
                    f"Chunk token count {input_ids_cpu.shape[0]} must be divisible by sequence parallel degree {sp_deg}"
                )
                local_token_count = input_ids_cpu.shape[0] // sp_deg
                start = local_token_count * sp_rank
                end = local_token_count * (sp_rank + 1)
                input_ids_cpu = input_ids_cpu[start:end]
                labels_cpu = labels_cpu[start:end]
            self.input_ids = torch.as_tensor(
                input_ids_cpu, dtype=torch.int64, device="cuda"
            ).contiguous()
            self.labels = torch.as_tensor(
                labels_cpu, dtype=torch.int64, device="cuda"
            ).contiguous()

def process_schedule_meta(schedule_metas: List[ScheduleMetaData]):
    """
    This function is responsible for complete the consistency of ScheduleMetaData, such as FWD meta's bwd_schedule_meta attribute,
    RECV_FWD meta's fwd_schedule_metas, etc. 
    """
    fwd_dict, bwd_dict, send_fwd_dict, send_bwd_dict = {}, {}, {}, {}
    for schedule_meta in schedule_metas:
        if schedule_meta.op == Operate.FWD:
            fwd_dict[(schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank)] = schedule_meta
        elif schedule_meta.op == Operate.BWD:
            bwd_dict[(schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank)] = schedule_meta
        elif schedule_meta.op == Operate.SEND_FWD or schedule_meta.op == Operate.SEND_FWD_RECV_BWD or schedule_meta.op == Operate.SEND_FWD_RECV_FWD:
            send_fwd_dict[(schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank)] = schedule_meta
        elif schedule_meta.op == Operate.SEND_BWD or schedule_meta.op == Operate.SEND_BWD_RECV_FWD or schedule_meta.op == Operate.SEND_BWD_RECV_BWD:
            send_bwd_dict[(schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank)] = schedule_meta
    for schedule_meta in schedule_metas:
        # for RECV, find the 
        if schedule_meta.op == Operate.FWD:
            # set bwd_meta & send_meta
            assert (schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank) in bwd_dict.keys()
            schedule_meta.bwd_schedule_meta = bwd_dict[(schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank)]
            schedule_meta.bwd_schedule_meta.ckpt_layer = schedule_meta.ckpt_layer
            if (schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank) in send_fwd_dict.keys():
                schedule_meta.send_schedule_meta = send_fwd_dict[(schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank)]
        if schedule_meta.op == Operate.BWD:
            # set send_schedule_meta data
            if (schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank) in send_bwd_dict.keys():
                schedule_meta.send_schedule_meta = send_bwd_dict[(schedule_meta.chunk_meta.sequence_id, schedule_meta.chunk_meta.chunk_rank)]
        if schedule_meta.op == Operate.RECV_FWD or schedule_meta.op == Operate.SEND_BWD_RECV_FWD or schedule_meta.op == Operate.SEND_FWD_RECV_FWD:
            # set fwd meta
            schedule_meta.fwd_schedule_metas = []
            schedule_meta.fwd_schedule_metas.append(fwd_dict[(schedule_meta.recv_chunk_meta.sequence_id, schedule_meta.recv_chunk_meta.chunk_rank)])
        if schedule_meta.op == Operate.RECV_BWD or schedule_meta.op == Operate.SEND_FWD_RECV_BWD or schedule_meta.op == Operate.SEND_BWD_RECV_BWD:
            # set bwd_meta
            schedule_meta.bwd_schedule_meta = bwd_dict[(schedule_meta.recv_chunk_meta.sequence_id, schedule_meta.recv_chunk_meta.chunk_rank)]
