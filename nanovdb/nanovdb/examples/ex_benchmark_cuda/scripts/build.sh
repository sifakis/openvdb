#!/bin/bash
# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
# build.sh: builds the benchmark's programs into ../bin/, straight with nvcc and the host compiler against the NanoVDB
# headers of this repository and an OpenVDB installation.
#   bin/mesh_to_sdf      the paragraph "Mesh to SDF" of the comparison with OpenVDB (src/mesh_to_sdf.cpp)
#   bin/band_operators   the paragraphs "Connected components", "Partitioning" and "Sign propagation" (src/band_operators.cpp)
#   bin/level_set_operators   the paragraphs "CSG", "Mean curvature step" and "Level-set tracking" (src/level_set_operators.cpp)
#   bin/narrow_gaps      the part "Ball certification: narrow gaps" (src/narrow_gaps.cpp)
# The NanoVDB side of all of them is src/gpu.cu. build/build_info.txt records the compilers and flags; scripts/run.py
# copies it into the log.
# Environment:
#   NVCC              the CUDA compiler (default: nvcc)
#   CXX               the host compiler (default: g++)
#   CUDA_ARCH_FLAGS   default "--generate-code=arch=compute_90,code=[compute_90]": PTX that the driver compiles for the
#                     GPU it runs on; for the benchmark's numbers build natively, e.g. "-arch=sm_120"
#   CCCL              a checkout of https://github.com/NVIDIA/cccl (NanoVDB's CMake build fetches one into
#                     <build>/_deps/cccl-src). Needed when the CUDA toolkit's own Thrust has no <cuda/std/...> headers.
#   OPENVDB_ROOT      an OpenVDB installation with include/ and lib/ (default: $HOME/local), built in Release mode from
#                     the same commit as these headers, with OpenVDB's default options
# No memory allocator is linked: the programs use OpenVDB as a program that links the library gets it by default.
#   EXTRA_FLAGS       further nvcc flags. If nvcc stops in the host compiler's AMX headers:
#                     "-Xcompiler=-D_AMXTILEINTRIN_H_INCLUDED -Xcompiler=-D_AMXINT8INTRIN_H_INCLUDED -Xcompiler=-D_AMXBF16INTRIN_H_INCLUDED"
set -eu
cd "$(dirname "$0")/.."
NVCC=${NVCC:-nvcc}
CXX=${CXX:-g++}
ARCH=${CUDA_ARCH_FLAGS:---generate-code=arch=compute_90,code=[compute_90]}
OPENVDB_ROOT=${OPENVDB_ROOT:-$HOME/local}
INCLUDES="-I../../.."
if [ -n "${CCCL:-}" ]; then INCLUDES="$INCLUDES -I$CCCL/thrust -I$CCCL/libcudacxx/include -I$CCCL/cub"; fi
mkdir -p bin build
{
  echo "nvcc=\"$($NVCC --version | grep -i release | sed 's/^ *//')\""
  echo "host_compiler=\"$($CXX --version | head -n 1)\""
  echo "nvcc_flags=\"-std=c++17 --extended-lambda -O3 -DNDEBUG $ARCH ${EXTRA_FLAGS:-}\""
  echo "host_flags=\"-std=c++17 -O3 -DNDEBUG\""
  echo "openvdb_root=\"$OPENVDB_ROOT\""
  echo "memory_allocator=\"none linked: the C library's malloc on both sides\""
} > build/build_info.txt
echo "compiling src/gpu.cu"
$NVCC -std=c++17 --extended-lambda -O3 -DNDEBUG -DNANOVDB_USE_CUDA -DCCCL_DISABLE_CUB_UMBRELLA_HEADER_WARNING ${EXTRA_FLAGS:-} \
      "$ARCH" $INCLUDES -c src/gpu.cu -o build/gpu.o
for PROGRAM in mesh_to_sdf band_operators level_set_operators narrow_gaps; do
  echo "building bin/$PROGRAM"
  $CXX -std=c++17 -O3 -DNDEBUG -I../../.. -I"$OPENVDB_ROOT/include" -c src/$PROGRAM.cpp -o build/$PROGRAM.o
  $NVCC -o bin/$PROGRAM build/$PROGRAM.o build/gpu.o -L"$OPENVDB_ROOT/lib" -Xlinker -rpath,"$OPENVDB_ROOT/lib" -lopenvdb -ltbb
done
