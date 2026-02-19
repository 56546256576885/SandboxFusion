#!/bin/bash
# 设置 LD_LIBRARY_PATH 让 PyTorch 能找到 CUDA 库
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
