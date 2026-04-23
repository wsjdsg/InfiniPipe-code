#!/bin/bash
conda config --remove-key channels
conda config --set channel_priority flexible
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch/
conda config --add channels defaults

export HF_ENDPOINT=https://hf-mirror.com
export CUDA_HOME=$CONDA_PREFIX
export CUDA_PATH=$CONDA_PREFIX
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include/:$CPATH

conda install cuda-toolkit=12.8 --yes
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
pip install build
# export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include/:$CPATH
# git clone https://github.com/Dao-AILab/flash-attention.git && cd flash-attention && git checkout 04adaf0 && pip install . -v --no-build-isolation && cd ..
# rm -r flash-attention
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
pip install https://github.com/windreamer/flash-attention3-wheels/releases/download/2026.02.17-06dc5e7/flash_attn_3-3.0.0+20260216.cu128torch290cxx11abitrue.b62d93-cp39-abi3-linux_x86_64.whl
pip install -r requirements.txt

echo 'export CUDA_HOME=$CONDA_PREFIX' >> $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
echo 'export CUDA_HOME=$CONDA_PREFIX' >> $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
echo 'export FLASH_ATTN_CUDA_ARCHS=90' >> $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
echo 'export TORCH_CUDA_ARCH_LIST=9.0;9.0a' >> $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
echo 'export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH' >> $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
echo 'unset CUDA_HOME' >> $CONDA_PREFIX/etc/conda/deactivate.d/env_vars.sh
echo 'unset CPATH' >> $CONDA_PREFIX/etc/conda/deactivate.d/env_vars.sh
echo 'unset TORCH_CUDA_ARCH_LIST' >> $CONDA_PREFIX/etc/conda/deactivate.d/env_vars.sh

pip install -e . --no-build-isolation -v
