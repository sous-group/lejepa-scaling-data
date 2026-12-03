#!/usr/bin/env bash
# Source inside a Slurm GPU allocation; uses existing libraries read-only.
GPU_NATIVE_ROOT="${GPU_NATIVE_ROOT:-/path/to/your/le-vjepa-scaling/native}"
GPU_VA_ROOT="$GPU_NATIVE_ROOT/vaapi-amdgpu-7.2/root/opt/amdgpu/lib/x86_64-linux-gnu"
export GPU_NATIVE_ROOT
export ROCM_PATH="${ROCM_PATH:-/opt/rocm-7.2.0}"
export LD_LIBRARY_PATH="$GPU_VA_ROOT:$GPU_VA_ROOT/llvm-20.1/lib:$GPU_NATIVE_ROOT/rocdecode/lib:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBVA_DRIVERS_PATH="$GPU_VA_ROOT/dri"
export LIBVA_DRIVER_NAME=radeonsi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANCE_CPU_THREADS=2 LANCE_IO_THREADS=4 TOKIO_WORKER_THREADS=4 RAYON_NUM_THREADS=2
