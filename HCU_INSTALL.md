<!--
Copyright (c) 2026 Hygon Information Technology Co., Ltd.
SPDX-License-Identifier: BSD-3-Clause
-->

# HCU Build and Installation

本文件说明 HCU/ROCm 环境下 Faiss 的编译、安装和测试流程。通用的
CMake 配置项、CUDA/ROCm 背景和其他平台说明请先参考
[INSTALL.md](INSTALL.md)。注意："/path/to" 请换为真实安装位置

## 1. Requirements

- HCU DTK
- Intel MKL

根据操作系统安装 MKL，例如：

```bash
apt-get update
apt-get install intel-mkl
```

## 2. Hipify

在源码根目录执行：

```bash
cd /path/to/faiss-das
./faiss/gpu/hipify.sh
```

## 3. Configure and Build

创建并进入构建目录：

```bash
cd /path/to/faiss-das
mkdir -p build
cd build
```

Ubuntu 示例：

```bash
export LIBRARY_PATH=/opt/dtk/dcc/lib/clang/17.0.0/lib/linux:$LIBRARY_PATH

CXX=hipcc CC=hipcc cmake \
  -DFAISS_ENABLE_GPU=ON \
  -DFAISS_ENABLE_ROCM=ON \
  -DBUILD_SHARED_LIBS=ON \
  -DFAISS_OPT_LEVEL=generic \
  -DBUILD_TESTING=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DMKL_LIBRARIES=/usr/lib/x86_64-linux-gnu/libmkl_rt.so \
  ..
```

Rocky 示例：

```bash
CXX=hipcc CC=hipcc cmake \
  -DFAISS_ENABLE_GPU=ON \
  -DFAISS_ENABLE_ROCM=ON \
  -DBUILD_SHARED_LIBS=ON \
  -DFAISS_OPT_LEVEL=generic \
  -DBUILD_TESTING=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DMKL_LIBRARIES=/opt/intel/compilers_and_libraries_2020.4.304/linux/mkl/lib/intel64_lin/libmkl_rt.so \
  ..
```

编译：

```bash
make -j32
```

## 4. Build and Install the Python Wheel

完成上面的 C++ 和 Python 扩展编译后生成 wheel：

```bash
cd /path/to/faiss-das/build/faiss/python
python setup.py bdist_wheel
```

安装本地构建产物：

```bash
python -m pip install dist/faiss-*.whl
```

## 5. Test

运行 C++ 测试程序：

```bash
cd /path/to/faiss-das/build
./tests/faiss_test
```

运行 CTest：

```bash
cd /path/to/faiss-das/build
ctest
```
