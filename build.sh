#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
: "${ONNXRUNTIME_ROOT:?Set ONNXRUNTIME_ROOT to the ONNX Runtime 1.20.1 SDK}"
c++ -std=c++17 -O2 -fPIC -shared -I/usr/include/eigen3 -I"$ONNXRUNTIME_ROOT/include" onboard/engine.cpp -Llib -Wl,-rpath,'$ORIGIN' -Wl,-z,defs -l:libonnxruntime.so.1 -o lib/actor.so
