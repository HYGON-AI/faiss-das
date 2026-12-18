#!/usr/bin/env bash

set -euo pipefail

set +u
source /opt/dtk/env.sh
set -u

: "${AMDGPU_TARGETS:?ERROR: DTK env.sh did not set AMDGPU_TARGETS}"
echo "Building for GPU targets: ${AMDGPU_TARGETS}"

bash faiss/gpu/hipify.sh

clang_runtime_dir="$(find /opt/dtk/dcc/lib/clang -type d -path '*/lib/linux' -print -quit 2>/dev/null || true)"
[[ -n "${clang_runtime_dir}" ]] || {
  echo "Clang runtime directory was not found" >&2
  exit 1
}
export LIBRARY_PATH="${clang_runtime_dir}:${LIBRARY_PATH:-}"

amd_comgr_config="$(find /opt/dtk/ -type f \
  \( -name 'amd_comgr-config.cmake' -o -name 'amd_comgrConfig.cmake' \) \
  -print -quit)"
[[ -n "${amd_comgr_config}" ]] || {
  echo "Required HCU build dependency CMake configuration was not found under /opt/dtk" >&2
  exit 1
}
amd_comgr_dir="$(dirname "${amd_comgr_config}")"
export CMAKE_PREFIX_PATH="/opt/dtk:${amd_comgr_dir}:${CMAKE_PREFIX_PATH:-}"

mkl_library=""
for candidate in \
  /usr/lib/x86_64-linux-gnu/libmkl_rt.so \
  /opt/intel/oneapi/mkl/2024.2/lib/libmkl_rt.so \
  /opt/intel/oneapi/mkl/2024.2/lib/intel64/libmkl_rt.so \
  /opt/intel/compilers_and_libraries_2020.4.304/linux/mkl/lib/intel64_lin/libmkl_rt.so
do
  if [[ -f "${candidate}" ]]; then
    mkl_library="${candidate}"
    break
  fi
done
if [[ -z "${mkl_library}" ]]; then
  mkl_library="$(find /opt/intel \
    \( -name 'libmkl_rt.so' -o -name 'libmkl_rt.so.*' \) \
    ! -path '*/lib32/*' -print -quit 2>/dev/null || true)"
fi
[[ -n "${mkl_library}" ]] || {
  echo "libmkl_rt.so was not found" >&2
  exit 1
}

CC=hipcc CXX=hipcc cmake -S . -B build \
  -DFAISS_ENABLE_GPU=ON \
  -DFAISS_ENABLE_ROCM=ON \
  -DFAISS_OPT_LEVEL=avx \
  -DBUILD_SHARED_LIBS=ON \
  -DBUILD_TESTING=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${GITHUB_WORKSPACE}/build/install" \
  -Damd_comgr_DIR="${amd_comgr_dir}" \
  -DMKL_LIBRARIES="${mkl_library}" \
  -DCMAKE_HIP_ARCHITECTURES="${AMDGPU_TARGETS}"

cmake --build build --parallel "${MAX_JOBS}"
cmake --install build
cd build/faiss/python
python3 setup.py bdist_wheel
