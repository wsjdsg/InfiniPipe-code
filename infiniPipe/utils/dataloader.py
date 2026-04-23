import torch
import numpy as np
import random 
import torch.distributed as dist
import os
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import Dataset
import numpy as np
from tqdm import tqdm
import multiprocessing as mp
from typing import List
from .mpu import parallel_state
from .metadata import SeqChunkMetaData, ScheduleMetaData, Operate, process_schedule_meta
from copy import deepcopy
import pickle

# convenient for runtime
seqlen_align_size = 256
default_github_dataset_size = 200000
text_length_datasets = {"github", "common_crawl", "rl_trace1", "rl_trace2"}
tokenized_dataset_paths = {
    "github": "/tmp/github_train000_llama3_2-1b_n200000_max2048.pkl",
    "common_crawl": "/workspace/datasets/commcrawl/common_crawl_llama3_1-8b_all_max64000.pkl",
}
infini_solver = None


def _project_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _length_distribution_path(dataset_name: str) -> str:
    return os.path.join(_project_root(), "datasets", f"{dataset_name}.txt")


def _load_text_length_distribution(dataset_name: str, seq_length: int):
    text_length = []
    dataset_path = _length_distribution_path(dataset_name)
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Loading {dataset_name} length distribution"):
            sentence_len = int(line.strip())
            pad_len = ((sentence_len - 1) // seqlen_align_size + 1) * seqlen_align_size
            if pad_len > seq_length:
                pad_len = seq_length
            text_length.append(pad_len)
    return np.array(text_length, dtype=np.int32)


class DataLoaderForLlama(Dataset):
    def __init__(self, args, device):
        self.vocab_size = args.vocab_size
        self.sentence_length = args.seq_length
        self.device = device
        self.dataset_size = 4000
        self.tokenized_samples = None

        if args.dataset == "fix_length":
            self.data_length = np.full((self.dataset_size,), self.sentence_length)
        elif args.dataset == "random":
            self.data_length = np.random.randint(1, (self.sentence_length + seqlen_align_size - 1) // seqlen_align_size + 1, (self.dataset_size,)) * seqlen_align_size
        elif args.dataset in tokenized_dataset_paths:
            tokenized_samples = maybe_load_tokenized_training_samples(args)
            if tokenized_samples is not None:
                self.tokenized_samples = tokenized_samples
                self.dataset_size = len(self.tokenized_samples)
                self.data_length = np.array(
                    [min(int(sample["seqlen"]), args.seq_length) for sample in self.tokenized_samples],
                    dtype=np.int32,
                )
            else:
                self.data_length = _load_text_length_distribution(args.dataset, args.seq_length)
                self.dataset_size = len(self.data_length)
        else:
            self.data_length = _load_text_length_distribution(args.dataset, args.seq_length)
            self.dataset_size = len(self.data_length)

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        if idx >= self.dataset_size:
            raise IndexError
        if self.tokenized_samples is not None:
            sample = self.tokenized_samples[idx]
            seqlen = min(int(sample["seqlen"]), self.sentence_length)
            input_ids = np.asarray(sample["input_ids"], dtype=np.int64)[:seqlen].copy()
            labels = np.asarray(sample["labels"], dtype=np.int64)[:seqlen].copy()
            effective_token_count = min(
                int(sample.get("effective_token_count", max(int(sample["seqlen"]) - 1, 0))),
                seqlen,
            )
        else:
            seqlen = self.data_length[idx].item()
            input_ids, labels = build_sequence_training_data(idx, seqlen, self.vocab_size)
            effective_token_count = max(seqlen - 1, 0)
        return {
            "seq_id": int(idx),
            "seqlen": int(seqlen),
            "input_ids": input_ids,
            "labels": labels,
            "effective_token_count": int(effective_token_count),
        }


def set_seed():
    seed = 123
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def _github_target_sample_count(args) -> int:
    # collate_fn uses one batch to asynchronously pre-solve the next schedule,
    # so GitHub-backed training needs one extra batch worth of samples to
    # realize exactly args.train_iters optimizer steps.
    runtime_min_samples = args.global_train_batch_size * (args.train_iters + 1)
    return max(runtime_min_samples, default_github_dataset_size)


def _tokenized_target_sample_count(args) -> int:
    runtime_min_samples = args.global_train_batch_size * (args.train_iters + 1)
    if args.dataset == "github":
        return max(runtime_min_samples, default_github_dataset_size)
    return runtime_min_samples


def _tokenized_samples_path(args) -> str:
    env_name = f"INFINIPIPE_{args.dataset.upper()}_SAMPLES"
    return os.environ.get(env_name, tokenized_dataset_paths[args.dataset])


def load_tokenized_training_samples(args):
    target_samples = _tokenized_target_sample_count(args)
    samples_path = _tokenized_samples_path(args)
    with open(samples_path, "rb") as f:
        samples = pickle.load(f)
    if len(samples) < target_samples:
        if len(samples) == 0:
            raise RuntimeError(f"{args.dataset} samples at {samples_path} are empty.")
        raise RuntimeError(
            f"{args.dataset} samples at {samples_path} only contain {len(samples)} items, "
            f"but current run needs {target_samples}."
        )
    return samples[:target_samples]


def maybe_load_tokenized_training_samples(args):
    samples_path = _tokenized_samples_path(args)
    fallback_path = _length_distribution_path(args.dataset)
    if not os.path.exists(samples_path):
        if dist.get_rank() == 0:
            print(
                f"Tokenized samples for dataset={args.dataset} were not found at {samples_path}. "
                f"Falling back to local length distribution {fallback_path} with synthetic token ids."
            )
        return None
    try:
        return load_tokenized_training_samples(args)
    except RuntimeError as exc:
        if dist.get_rank() == 0:
            print(
                f"Unable to use tokenized samples at {samples_path}: {exc} "
                f"Falling back to local length distribution {fallback_path} with synthetic token ids."
            )
        return None

def _sanitize_chunk_meta(chunk_meta):
    if chunk_meta is None:
        return
    if isinstance(chunk_meta.cu_seqlens_q_cpu, np.ndarray):
        chunk_meta.cu_seqlens_q_cpu = chunk_meta.cu_seqlens_q_cpu.tolist()
    chunk_meta.cu_seqlens_q = None
    chunk_meta.cu_seqlens_k = None


def _sanitize_schedule_metas(schedule_metas):
    for schedule_meta in schedule_metas:
        _sanitize_chunk_meta(schedule_meta.chunk_meta)
        _sanitize_chunk_meta(schedule_meta.recv_chunk_meta)
        schedule_meta.output = None
        schedule_meta.bwd_schedule_meta = None
        schedule_meta.input = None
        schedule_meta.output_grad = None
        schedule_meta.fwd_schedule_metas = None
        schedule_meta.send_schedule_meta = None
        schedule_meta.input_ids = None
        schedule_meta.labels = None
        schedule_meta.position_ids = None
        schedule_meta.loss_mask = None


def solve_target(batch_meta, shared_schedule_metas):
    global_schedule_metas = infini_solver.solve_globally(batch_meta)
    for local_schedule_metas in global_schedule_metas:
        _sanitize_schedule_metas(local_schedule_metas)
    shared_schedule_metas.put(pickle.dumps(global_schedule_metas))

is_first_iter = True
solve_process=None
solved_schedule_metas=None
pending_batch_samples = None
pending_batch_meta = None
mp_manager = mp.Manager()
data_info = mp_manager.list()
# input a List of seqlen, given a list of schedule_meta
accu_iter = 0


def reset_runtime_state():
    global is_first_iter, solve_process, solved_schedule_metas
    global pending_batch_samples, pending_batch_meta, accu_iter
    if solve_process is not None:
        solve_process.join(timeout=0.1)
        if solve_process.is_alive():
            solve_process.terminate()
            solve_process.join()
    is_first_iter = True
    solve_process = None
    solved_schedule_metas = None
    pending_batch_samples = None
    pending_batch_meta = None
    accu_iter = 0


def materialize_schedule_meta(schedule_meta: ScheduleMetaData):
    if schedule_meta is None or schedule_meta.chunk_meta is None:
        return
    schedule_meta.prepare_for_train(
        sp_rank=parallel_state.sp_rank,
        sp_deg=parallel_state.sp_deg,
    )


def build_sequence_training_data(seq_id: int, seqlen: int, vocab_size: int):
    usable_vocab = max(vocab_size - 1024, 1)
    base = 17 + int(seq_id) * 9973
    input_ids = ((np.arange(seqlen, dtype=np.int64) + base) % usable_vocab) + 1024
    labels = np.empty_like(input_ids)
    if seqlen > 1:
        labels[:-1] = input_ids[1:]
    if seqlen > 0:
        labels[-1] = input_ids[-1]
    return input_ids, labels


def compute_global_batch_tokens(batch_samples) -> int:
    total = 0
    for sample in batch_samples.values():
        total += int(sample.get("effective_token_count", max(int(sample["seqlen"]) - 1, 0)))
    return total


def attach_schedule_training_data(schedule_meta: ScheduleMetaData, batch_samples):
    chunk_meta = schedule_meta.chunk_meta
    if chunk_meta is None or chunk_meta.cu_seqlens_q_cpu is None:
        return
    seq_lengths = np.diff(np.asarray(chunk_meta.cu_seqlens_q_cpu, dtype=np.int32))
    sequence_ids = chunk_meta.sequence_ids_cpu
    if sequence_ids is None:
        raise RuntimeError("chunk_meta.sequence_ids_cpu must be set before attaching training data.")

    input_parts = []
    label_parts = []
    effective_counts = []
    for seq_idx, (seq_id, chunk_len) in enumerate(zip(sequence_ids, seq_lengths)):
        sample = batch_samples[int(seq_id)]
        full_tokens = np.asarray(sample["input_ids"], dtype=np.int64)
        full_labels = np.asarray(sample["labels"], dtype=np.int64)
        effective_token_count = int(sample.get("effective_token_count", max(full_tokens.shape[0] - 1, 0)))
        # Only the first packed sequence may be a continuation chunk whose local
        # positions start at chunk_meta.offset. Later packed sequences always
        # start from the beginning of their own sequence.
        start = int(chunk_meta.offset) if seq_idx == 0 else 0
        end = start + int(chunk_len)
        chunk_tokens = full_tokens[start:end]
        chunk_labels = full_labels[start:end]
        if chunk_tokens.shape[0] != int(chunk_len):
            raise RuntimeError(
                f"Chunk slice [{start}:{end}] is invalid for sequence {seq_id} with length {full_tokens.shape[0]}"
            )
        if chunk_labels.shape[0] != int(chunk_len):
            raise RuntimeError(
                f"Label slice [{start}:{end}] is invalid for sequence {seq_id} with length {full_labels.shape[0]}"
            )
        valid_count = max(min(int(chunk_len), effective_token_count - start), 0)
        input_parts.append(chunk_tokens)
        label_parts.append(chunk_labels)
        effective_counts.append(valid_count)

    chunk_meta.set_cu_seqlens(
        np.asarray(chunk_meta.cu_seqlens_q_cpu, dtype=np.int32),
        effective_token_counts=np.asarray(effective_counts, dtype=np.int32),
    )
    schedule_meta.set_training_data(
        np.concatenate(input_parts, axis=0) if input_parts else np.zeros((0,), dtype=np.int64),
        np.concatenate(label_parts, axis=0) if label_parts else np.zeros((0,), dtype=np.int64),
    )


def collate_fn(batch):
    from .mpu import args
    global infini_solver,solve_process,solved_schedule_metas,is_first_iter,accu_iter,pending_batch_samples,pending_batch_meta
    if dist.get_rank() == 0:
        assert infini_solver is not None
    batch_meta = [{"seq_id": int(sample["seq_id"]), "seqlen": int(sample["seqlen"])} for sample in batch]
    batch_samples = {int(sample["seq_id"]): sample for sample in batch}
    if not is_first_iter:
        serialized_global_schedule_metas = None
        if dist.get_rank() == 0:
            serialized_global_schedule_metas = solved_schedule_metas.get()
            solve_process.join()
        schedule_payload = [serialized_global_schedule_metas]
        dist.broadcast_object_list(schedule_payload, src=0)
        global_schedule_metas = pickle.loads(schedule_payload[0])
        schedule_metas = global_schedule_metas[parallel_state.pp_rank]
        process_schedule_meta(schedule_metas)
        if pending_batch_samples is None:
            raise RuntimeError("pending_batch_samples must be available when materializing solved schedule metas.")
        solved_batch_samples = pending_batch_samples
        accu_iter += 1
        if accu_iter <= args.train_iters:
            if dist.get_rank() == 0:
                solved_schedule_metas = mp.Queue()
                solve_process = mp.Process(target=solve_target, args=(batch_meta, solved_schedule_metas))
                solve_process.start()
            pending_batch_samples = batch_samples
            pending_batch_meta = batch_meta
    else:
        pending_batch_samples = batch_samples
        pending_batch_meta = batch_meta
        if dist.get_rank() == 0:
            solved_schedule_metas = mp.Queue()
            solve_process = mp.Process(target=solve_target, args=(batch_meta, solved_schedule_metas))
            solve_process.start()
        is_first_iter = False
        return None

    global_batch_tokens = compute_global_batch_tokens(solved_batch_samples)
    for schedule_meta in schedule_metas:
        schedule_meta.global_batch_tokens = global_batch_tokens
        if schedule_meta.op == Operate.FWD and schedule_meta.chunk_meta:
            attach_schedule_training_data(schedule_meta, solved_batch_samples)
            materialize_schedule_meta(schedule_meta)
    if parallel_state.pp_prev_rank == None:
        for schedule_meta in schedule_metas:
            if schedule_meta.op == Operate.FWD:
                schedule_meta.input = schedule_meta.input_ids
    return schedule_metas


def distributed_dataloader(dataset, global_bsz, shuffle = True):
    trainloader = DataLoader(dataset=dataset,
                            batch_size=global_bsz,
                            sampler=DistributedSampler(dataset,shuffle=shuffle,num_replicas=1,rank=0), 
                            collate_fn=collate_fn)
    return trainloader
