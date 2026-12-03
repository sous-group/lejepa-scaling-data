#!/usr/bin/env bash
set -euo pipefail
gpu_test_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$gpu_test_root/runtime.sh"
gpu_utils="$GPU_NATIVE_ROOT/rocdecode-source/utils"
mkdir -p "$gpu_test_root/build"
"$ROCM_PATH/bin/hipcc" -O3 -DNDEBUG -std=c++17 -fPIC -shared -pthread \
  -I"$GPU_NATIVE_ROOT/rocdecode-source/api" -I"$gpu_utils" \
  -I"$gpu_utils/rocvideodecode" \
  -include "$GPU_NATIVE_ROOT/bridge/source/silence_rocdecode_cout.h" \
  "$gpu_test_root/rocdecode_bridge.cpp" "$gpu_utils/rocvideodecode/roc_video_dec.cpp" \
  -L"$GPU_NATIVE_ROOT/rocdecode/lib" -l:librocdecode.so.1.5.0 \
  -L"$ROCM_PATH/lib" -lamdhip64 \
  -Wl,-rpath,"$GPU_NATIVE_ROOT/rocdecode/lib" -Wl,-rpath,"$ROCM_PATH/lib" \
  -o "$gpu_test_root/build/libgpu_decode.so"
