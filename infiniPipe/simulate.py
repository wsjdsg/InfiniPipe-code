from torch.optim import Adam
from tqdm import tqdm
from utils import *
from model import LlamaModel
import utils
from utils import ScheduleMetaData, Operate
from solver import Solver, CostModel, Splitter, Scheduler
import numpy as np

seqlen_align_size = 256
SUPPORTED_DATASETS = ['github', 'common_crawl', 'fix_length', 'random', 'rl_trace1', 'rl_trace2']
def read_dataset(dataset = 'fix_length', seq_limit = 2048, dataset_size = 40000):
    if dataset == "fix_length":
        data_length = np.full((dataset_size,), seq_limit)
    elif dataset == "random":
        data_length = np.random.randint(1, (seq_limit + seqlen_align_size - 1) // seqlen_align_size + 1, (dataset_size,)) * seqlen_align_size
    else:
        text_length = []
        tmp = 0
        with open(f"./datasets/{dataset}.txt", "r") as f:
            for i, line in enumerate(tqdm(f, total=dataset_size, desc="Loading text lengths")):
                if i >= dataset_size + tmp:
                    break
                sentence_len = int(line.strip())
                pad_len = ((sentence_len - 1) // (seqlen_align_size) + 1) * seqlen_align_size #align
                if pad_len > seq_limit:
                    tmp += 1
                    continue
                text_length.append(pad_len)
        data_length = np.array(text_length)
    return data_length

def get_global_batch(data: List[int], iter: int = 0, global_batch_size: int = 64):
    return data[iter * global_batch_size: (iter + 1) * global_batch_size]



def solver_args(parser):
    group = parser.add_argument_group(title="Solver Arguments")

    group.add_argument(
        "--model_name", type=str, default="llama3.1-8b", choices=["llama3.1-8b", "llama3.1-70b", "llama3.2-1b", "qwen3-4b", "qwen3-8b"],
    )
    group.add_argument(
        "--sp_deg", type=int, default=1,
    )
    group.add_argument(
        "--pp_deg", type=int, default=1
    )
    group.add_argument(
        "--dataset", type=str, default='github', choices=SUPPORTED_DATASETS,
    )
    group.add_argument(
        "--seq_length", type=int, default=4096, #maximum seqlen to train
    )
    group.add_argument(
        "--dp_type", type=str, default="zero3",
    )
    group.add_argument(
        "--global_batch_size", type=int, default=32,
    )
    group.add_argument(
        "--mixed_precision", type=str, default="bf16"
    )
    group.add_argument(
        "--memory_capacity_gb", type=int, default=40
    )
    group.add_argument(
        "--schedule_type", type=str, default="InfiniPipe_adap_ckpt", choices=["InfiniPipe_adap_ckpt"],
    )
    group.add_argument(
        "--split_type", type=str, default='NO_SPLIT', choices=['NO_SPLIT', 'EVEN_SPLIT', 'DYNAMIC_SPLIT'],
    )
    group.add_argument(
        "--train_iter", type=int, default=10,
    )
    group.add_argument(
        "--draw_graph", action="store_true", # whether to draw simulated pipeline execution graph
    )
    group.add_argument(
        "--export_log", action="store_true", # whether to export execution log
    )
    group.add_argument(
        "--show_splits", action="store_true", # whether to export execution log
    )
    group.add_argument(
        "--show_schedules", action="store_true", # whether to export execution log
    )
    group.add_argument(
        "--autotune_chunksize", action="store_true", # whether to tune splitter chunk_size
    )
    group.add_argument("--pack_type", type=str, default="infini", help="how to pack short sequences", choices=["infini", "time_greedy_bfd"])
    group.add_argument(
        "--autotune_ckpt_layer", action="store_true", # whether to tune checkpoint_layer
    )
    return parser


def build_solver(args):
    return Solver(args)

def create_log_dir(args):
    cur_time = time.localtime()
    dir_name = "%d_%d_%d_%d_%d_%d_%s_%s_%s_bsz%d_maxlen%d_sp%dpp%d_[%s with %s]"%(cur_time.tm_year, cur_time.tm_mon, cur_time.tm_mday, 
                                                cur_time.tm_hour, cur_time.tm_min, cur_time.tm_sec, "llama-" + args.model_name, "simulated", 
                                                args.dataset, args.global_batch_size, args.seq_length, args.sp_deg, args.pp_deg, 
                                                str(args.split_type), str(args.schedule_type),
                                                )
    if not os.path.exists("./infiniPipe/solver/logs"):
        os.makedirs("./infiniPipe/solver/logs")
    if not os.path.exists("./infiniPipe/solver/logs/" + dir_name):
        os.makedirs("./infiniPipe/solver/logs/" + dir_name)
    dir_name = "./infiniPipe/solver/logs/" + dir_name
    return dir_name

def draw_graph(events, dir_name, iter_):
    png_file = os.path.join(dir_name, f"iter_{iter_}_timeline.png")

    fig, ax = plt.subplots(figsize=(12, 8))
    
    pastel_colors = list(mcolors.TABLEAU_COLORS.values())
    pastel_index = 0
    
    operation_colors = {}
    legend_handles = []
    pp_deg = len(events)
    for rank, local_events in enumerate(events):   
        for schedule_meta, start_time, end_time in local_events:
                op_name = str(schedule_meta.op).split('.')[1]
                color = get_operation_color(op_name, pastel_colors)
                ax.barh(rank, end_time - start_time, left=start_time, color=color, label=op_name)
                
                if op_name not in operation_colors:
                    operation_colors[op_name] = color
                    # 使用 FancyBboxPatch 创建带有弯曲边角的矩形
                    legend_handles.append(mpatches.FancyBboxPatch((0, 0), 1, 1, color=color, label=op_name, boxstyle='round'))
                    pastel_index = (pastel_index + 1) % len(pastel_colors)
    
    ax.legend(handles=legend_handles, title="Operations", bbox_to_anchor=(1.05, 1), loc='upper left')
    
    ax.set_title('Pipeline Execution Timeline')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Rank')
    ax.set_yticks(range(pp_deg))
    ax.set_yticklabels([f'Rank {i}' for i in range(pp_deg)])
    
    plt.tight_layout()
    plt.savefig(png_file, bbox_inches='tight', dpi=300)


def train(args):
    solver = build_solver(args)
    dataset = read_dataset(dataset=args.dataset, seq_limit=args.seq_length)
    if args.export_log or args.draw_graph:
        dir_name = create_log_dir(args)
    tot_sol_time = 0
    tot_train_time = 0
    for iter in range(args.train_iter):
        print("-"*30 + f"Iteration {iter} INFO" + '-'*30)
        seqlens = get_global_batch(dataset, iter, args.global_batch_size)
        import time
        _st = time.time()
        events = solver.simulate(seqlens, show_splits=args.show_splits, show_schedules=args.show_schedules, 
                                                autotune_chunksize=args.autotune_chunksize, autotune_ckpt_layer = args.autotune_ckpt_layer)
        _ed = time.time()
        solve_time = _ed - _st
        tot_sol_time =  tot_sol_time + solve_time
        print('Solving Overhead %.3f s' % (solve_time))
        pp_rank = 0
        for local_events in events:
            schedule_meta, st, ed = local_events[-1]
            print(f"Simulated PP Stage {pp_rank} end at {ed}s")
            if args.export_log:
                log_file = open(os.path.join(dir_name, f"iter_{iter}_pp_{pp_rank}.log"), "w")
                for event in local_events:
                    schedule_meta, st, ed = event
                    log_file.write(f"{schedule_meta.op} start at {st} s, end at {ed} s\n")
                log_file.close()
            if pp_rank == 0:
                tot_train_time += ed
            pp_rank += 1
        if args.draw_graph:
            draw_graph(events, dir_name, iter)
        print()
    print(f"Average Training Time of {args.train_iter} Iterations: {tot_train_time / args.train_iter} s")
    print(f"Average Solving Time of {args.train_iter} Iterations: {tot_sol_time / args.train_iter} s")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser = solver_args(parser)
    args = parser.parse_args()
    args.split_type = getattr(SplitType, args.split_type)
    args.schedule_type = getattr(ScheduleType, args.schedule_type)
    train(args)
