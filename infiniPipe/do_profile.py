import torch
import torch.distributed
from utils import *
import accelerate
from profiler import CompProfiler, CommProfiler
from model import LlamaModel
import time
from functools import partial
import json
import shutil

def create_model(args, profile_layer:int = 2):
    local_rank = torch.distributed.get_rank()
    torch.cuda.set_device(local_rank % torch.cuda.device_count())
    device = torch.device("cuda", local_rank)
    config = config_from_meta(args)
    config.n_layer = profile_layer
    with accelerate.init_on_device("meta"):
        model = LlamaModel(config)
    model = wrap_data_parallel(model)
    sync_embedding(model)
    param_size_B = sum(p.numel() for p in model.parameters()) / 1024**3
    if local_rank == 0:
        print("Model Parameters:", param_size_B, "B")
    return model

def _profile(args, profile_layer, output_dir):
    model = create_model(args, profile_layer=profile_layer)
    profiler = CompProfiler(args, model, 256, os.path.join(output_dir, f"result_{profile_layer}.json"))
    return profiler.profile()

def linear_res(layer_1, layer_2, tot_layer, x, y):
    return (y - x) / (layer_2 - layer_1) * (tot_layer - layer_1) + x

def process_delta(result_1, result_2, trans_fn, output_dir):
    result = {}
    keys = ["act_per_token", "bwd_alpha_1", "bwd_alpha_2", "bwd_beta", "fwd_alpha_1", "fwd_alpha_2", "fwd_beta"]
    for key in keys:
        result[key] = trans_fn(result_1[key], result_2[key])
    f = open(os.path.join(output_dir, "result_total.json"), "w")
    json.dump(result, f, indent=4, sort_keys=True)
    f.close()


if __name__ == "__main__":
    args = initialize_distributed()
    set_seed()
    cur_time = time.localtime()
    if args.profile_mode == "comp":
        dir_name = "%d_%d_%d_%d_%d_%s_%s"%(cur_time.tm_year, cur_time.tm_mon, cur_time.tm_mday, 
                                            cur_time.tm_hour, cur_time.tm_min, "llama-" + args.model_name, f"{args.profile_mode}")
        if not os.path.exists("./infiniPipe/profiler/logs"):
            os.makedirs("./infiniPipe/profiler/logs")
        if not os.path.exists("./infiniPipe/profiler/logs/" + dir_name):
            os.makedirs("./infiniPipe/profiler/logs/" + dir_name)
        dir_name = "./infiniPipe/profiler/logs/" + dir_name

        layer_1, layer_2 = {
            "llama3.1-8b": (1, 3),
            "llama3.1-70b": (1, 3),
            "llama3.2-1b": (1, 8),
            "qwen3-4b": (1, 3),
            "qwen3-8b": (1, 3),
        }[args.model_name]
        os.makedirs(dir_name+f"/layer_{layer_1}")
        os.makedirs(dir_name+f"/layer_{layer_2}")
        res1 = _profile(args, profile_layer=layer_1, output_dir=dir_name+f"/layer_{layer_1}")
        torch.cuda.empty_cache()
        res2 = _profile(args, profile_layer=layer_2, output_dir=dir_name+f"/layer_{layer_2}")
        config = config_from_meta(args)
        tot_layer = config.n_layer
        trans_fn = partial(linear_res, layer_1, layer_2, tot_layer)
        process_delta(res1, res2, trans_fn, dir_name)
        if not os.path.exists("./infiniPipe/solver/profiled_meta/"):
            os.mkdir("./infiniPipe/solver/profiled_meta/")
        shutil.copy(os.path.join(dir_name, "result_total.json"), f"./infiniPipe/solver/profiled_meta/{args.model_name}.json")

    elif args.profile_mode == "comm":
        profiler = CommProfiler(args)
        profiler.profile()
