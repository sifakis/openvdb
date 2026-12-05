#!/bin/bash
# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
# build_examples.sh: builds the programs of the examples that scripts/run.py runs for the examples' table
# (BENCHMARK_DESIGN.md, section 4), each into the bin/ of its own folder, straight with nvcc and the host compiler:
#   ../ex_csg_nanovdb_cuda/hydra          its build.sh: bin/hydra, bin/band_to_mesh
#   ../ex_mean_curvature_flow_cuda        its build.sh: bin/mesh_to_sdf_file, bin/mean_curvature_flow
#   ../ex_fluid_city_flood_cuda           its build.sh: bin/gen_sdf, bin/eulerian
# The environment is that of scripts/build.sh (NVCC, CXX, CUDA_ARCH_FLAGS, CCCL, OPENVDB_ROOT, EXTRA_FLAGS) and is
# handed on to the examples' own scripts. build/build_info_examples.txt records the compilers and flags.
set -u
cd "$(dirname "$0")/.."
export NVCC=${NVCC:-nvcc} CXX=${CXX:-g++}
export CUDA_ARCH_FLAGS=${CUDA_ARCH_FLAGS:---generate-code=arch=compute_90,code=[compute_90]}
export OPENVDB_ROOT=${OPENVDB_ROOT:-$HOME/local}
mkdir -p build
{
  echo "examples_nvcc=\"$($NVCC --version | grep -i release | sed 's/^ *//')\""
  echo "examples_nvcc_flags=\"-std=c++17 --extended-lambda -O3 -DNDEBUG $CUDA_ARCH_FLAGS ${EXTRA_FLAGS:-}\""
} > build/build_info_examples.txt
STATUS=0
for FOLDER in ex_csg_nanovdb_cuda/hydra ex_mean_curvature_flow_cuda ex_fluid_city_flood_cuda; do
  echo "== ../$FOLDER/build.sh"
  bash ../$FOLDER/build.sh || STATUS=1
done
exit $STATUS
