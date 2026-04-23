# InfiniPipe: Improving Long Context LLM Training Efficiency with Elastic Pipeline Parallelism

<div align="center">
    <img src="figs/main_exp.jpg" alt="overview" width="1000"/>
</div>
Average end-to-end time of a training iteration under different settings of model sizes, context lengths, and datasets with speedup ratio of InfiniPipe compared to baselines presented.

## Abstract

Long context training is crucial for LLM's context extension. 
Existing schemes, such as sequence parallelism, incur substantial communication overhead. 
Pipeline parallelism (PP) reduces this cost, but its effectiveness hinges on partitioning granularity. 
Batch-level PP dividing input samples exhibits high memory consumption in long-context scenario, whereas token-level PP splitting sequences into slices alleviates memory overhead but may incur hardware under-utilization.
This trade-off motivates adaptively selecting PP granularity to match resource and workload characteristics.
Moreover, sequence length distribution of the real-world dataset exhibits skewness, posing a challenge on PP's workload balance and efficient scheduling.
Current static PP scheduling methods overlook the variance of sequence length, leading to suboptimal performance.
In this paper, we propose `Elastic Pipeline Parallelism` (EPP) that orchestrates token-level PP and batch-level PP to adapt to resource and workload heterogeneity.
We build InfiniPipe, a distributed training system that unleashes the potential of EPP via 
(1) a resource-aware and workload-balanced sequence processor that splits long sequences and packs short ones; 
and (2) a co-optimization methodology that jointly optimizes pipeline schedule and gradient checkpointing via a mechanism named `stage-aware chunk-level adaptive checkpointing`.
Comprehensive experiments demonstrate that InfiniPipe achieves a **1.69×** speedup over state-of-the-art systems.

## Code Structure
`./infiniPipe` directory contains our implementations for §$\mathrm{III}$ of the submission:
* `model/`: Runtime Implementation
* `solver/`: Solver Algorithm
    * `costmodel.py`: Cost Model
    * `splitter.py`: Sequence Processor
    * `scheduler.py`: Chunk Scheduler
    * `solver.py`: Overall Logic
* `profiler/`: Confine Cost Model
    * `comm_profiler.py`: Automatically Profiling Communication
    * `comp_profiler.py`: Automatically Profiling Computation


## Build & Install 
```bash
conda create -n infiniPipe python=3.10
bash install.sh
```

After installation, the demo scripts can run without external datasets. If tokenized training samples or Hugging Face checkpoints are absent, `scripts/train_dist.sh` automatically falls back to the repository's length distributions in `datasets/*.txt` and bootstraps a random-initialized InfiniPipe checkpoint for demo purposes.

## Demos
* Profiler

    Here we provide some demo scripts showing how to build our cost model, the regression fitting results will be presented at `./infiniPipe/profiler/logs/`, and cost model's parameters will be written in `infiniPipe/solver/profiled_meta`
    ```bash
        bash scripts/profile.sh         # default: computation profile
        bash scripts/profile.sh comm    # profile communication
        bash scripts/profile.sh both    # run both
        bash scripts/profile_comm.sh # profile communication
        bash scripts/profile_comp.sh # profile computation
    ```

* Simulator
    
    [`CPU`] Our simulator able to estimate the pipeline's overall execution timeline.     Simulated pipeline timelines will be saved at `./infiniPipe/solver/logs`
    ```bash
        bash scripts/simulate.sh
    ```

* [`8xGPU`]     A demo that actually carries out training,  **with actual pipeline execution timeline profiled and plotted in `./infiniPipe/profiler/logs`**. The solving process is overlapped with training, introducing no overhead. 
    ```bash
        bash scripts/train_dist.sh
    ```
    By default this demo uses the `github` sequence-length distribution from `datasets/github.txt`. If no external checkpoint is available, the script creates a random-initialized demo checkpoint under `./demo_checkpoints/`.


## Acknowledgement
Thanks to [Hetu-Galvatron](https://github.com/AFDWang/Hetu-Galvatron.git) for implementation of enhanced PyTorch FSDP, [Seq1F1B](https://github.com/thunlp/Seq1F1B.git) for implementation of token-level pipeline parallelism and [Megatron-LM](https://github.com/NVIDIA/Megatron-LM.git) for fused LayerNorm kernel implemented in Triton.

# Citation
```
@article{wang2025data,
  title={Data-Centric Elastic Pipeline Parallelism for Efficient Long-Context LLM Training},
  author={Wang, Shiju and Wang, Yujie and Sun, Ao and Fu, Fangcheng and Zhu, Zijian and Cui, Bin and Han, Xu and Ma, Kaisheng},
  journal={arXiv preprint arXiv:2509.21275},
  year={2025}
}
```