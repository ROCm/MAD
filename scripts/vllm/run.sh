#!/bin/bash
###############################################################################
#
# MIT License
#
# Copyright (c) Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
#################################################################################
set -ex

# Preliminary setup
if [[ -z "${HF_HUB_CACHE:-}" ]]; then
    export HF_HUB_CACHE="/myworkspace"
fi
MAD_MODEL_NAME=$(echo $MAD_MODEL_NAME | tr "/" "_")

PROFILE=false
WARMUP=true
PERF_ARGS=""
DCP_ARGS=""
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model_repo) MODEL="$2"; shift ;;
        --config) CONFIG_ARG="$2"; shift ;;
        --benchmark) BENCHMARK_ARG="$2"; shift ;;
        --output_csv) OUTPUT_CSV="$2"; shift ;;
        --perf) PERF_ARGS="$PERF_ARGS --perf $2"; shift ;;
        --perf-output) PERF_ARGS="$PERF_ARGS --perf-output $2"; shift ;;
        --no-perf-merge) PERF_ARGS="$PERF_ARGS --no-perf-merge"; shift ;;
        --dcp) DCP_ARGS="--dcp $2"; shift ;;
        --profile) PROFILE=true ;;
        --warmup) WARMUP=true ;;
        --no-warmup) WARMUP=false ;;
        *)
            echo "Unknown parameter passed: $1" >&2
            exit 1
            ;;
    esac
    shift
done

MODEL_NAME=$(basename $MODEL)

# By default run all benchmarks in configs/default.yaml; accept either CLI or env variable overrides
if [[ -z "$BENCHMARK" ]]; then
    # Infer benchmark from tag name if not explicitly set
    if [[ "$MAD_MODEL_NAME" == *"-accuracy"* ]]; then
        BENCHMARK=${BENCHMARK_ARG:-"accuracy"}
    elif [[ "$MAD_MODEL_NAME" == *"agentic"* || "$MAD_MODEL_NAME" == *"agentx"* ]]; then
        BENCHMARK=${BENCHMARK_ARG:-"agentic"}
    elif [[ "$MAD_MODEL_NAME" == *"-perf"* ]]; then
        BENCHMARK=${BENCHMARK_ARG:-"serving"}
    else
        BENCHMARK=${BENCHMARK_ARG:-"all"}
    fi
fi
# CONFIG is always provided via --config flag from madengine or models.json
# If somehow not provided, use default.yaml as fallback
if [[ -z "$CONFIG" ]]; then
    CONFIG=${CONFIG_ARG:-"configs/default.yaml"}
fi

OUTPUT_CSV="perf_${MODEL_NAME}.csv"
if [[ ! -z "$MAD_OUTPUT_CSV" ]]; then
    OUTPUT_CSV="$MAD_OUTPUT_CSV"
fi

# install lm-eval for accuracy testing (ifeval/math extras; >=0.4.13: think_end_token on chat completions)
pip install -qqq "lm-eval[api,ifeval,math]>=0.4.13" hf-transfer

# install profiling dependencies only when needed
if $PROFILE; then
    apt install libsqlite3-dev g++

    git clone https://github.com/sunway513/rocm-trace-lite.git
    cd rocm-trace-lite
    git checkout 0f8f6b6
    sed -i 's/    _generate_perfetto(output, json_file)/    pass  # perfetto JSON export disabled: 300+ GB penalty, unused (kernels read from the .db)/' rocm_trace_lite/cmd_trace.py
    make -j
    make install
    pip install -e .
    cd ..

    # Apply upstream HSA fix for vLLM >=0.30.0 (vllm-project/vllm#64752).
    # The 'HSA_TOOLS_LIB' in src check below auto-skips once vLLM ships the fix.
    python3 -c "
from packaging.version import Version
import vllm, sys
ver = Version(vllm.__version__.split('+')[0].split('.dev')[0])
if ver < Version('0.30.0'):
    print(f'vLLM {vllm.__version__}: too old for HSA patch (needs >=0.30.0); skipping')
    sys.exit(0)
import vllm.env_override as m, inspect, os
fn = getattr(m, '_maybe_promote_torch_symbols_for_rocm', None)
if fn is None:
    print(f'vLLM {vllm.__version__}: no RTLD_GLOBAL promotion function found; skipping HSA patch')
    sys.exit(0)
src = inspect.getsource(fn)
if 'HSA_TOOLS_LIB' in src:
    print('HSA_TOOLS_LIB guard already present')
    sys.exit(0)
p = os.path.abspath(inspect.getfile(m))
t = open(p).read()
old = 'if _get_torch_version_attr(\"hip\") is None:'
new = old.rstrip(':') + ' or os.environ.get(\"HSA_TOOLS_LIB\"):'
if old in t:
    open(p,'w').write(t.replace(old, new, 1))
    print(f'Patched: {p}')
else:
    print(f'WARNING: pattern not found in {p} — RTL trace will likely record zero kernels')
    sys.exit(1)
"

fi

# Run benchmark; use -u to make python prints unbuffered
python3 -u run_vllm.py --config $CONFIG --model $MODEL --benchmark $BENCHMARK $($PROFILE && echo --profile) $($WARMUP && echo --warmup) $DCP_ARGS $PERF_ARGS

# move the output csv to parent directory
if [ -f "perf_${MODEL_NAME}.csv" ]; then                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      
    mv "perf_${MODEL_NAME}.csv" ../$OUTPUT_CSV                  
else
    echo "No perf_${MODEL_NAME}.csv to move (expected in --profile mode); skipping."
fi

# Move PyTorch profiler traces out of run directory (mirrors CSV move)
if [ -d "traces" ]; then
    TRACE_OUT_DIR="${MAD_OUTPUT_TRACE_DIR:-"../traces"}"
    mkdir -p "$TRACE_OUT_DIR"
    mv traces/* "$TRACE_OUT_DIR/" 2>/dev/null || true
    rmdir traces 2>/dev/null || true
    echo "PyTorch profiler traces moved to $TRACE_OUT_DIR"
else
    echo "No traces/ directory found (pytorch profile mode not active); skipping."
fi
