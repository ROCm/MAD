#!/bin/bash
# set -x
set -o pipefail
BENCH_RC=0

MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-2373}"
NODE_RANK="${NODE_RANK:-0}"
NNODES="${NNODES:-1}"
IPADDRS="${IPADDRS:-localhost}"
IBDEVICES="${IBDEVICES:-}"
SKIP_DEEPEP="${SKIP_DEEPEP:-1}"

host_ip=$(hostname -I | awk '{print $1}')
host_name=$(hostname)

# The GPU's fp8 type for the MoRI low-latency run: gfx942 (MI300) has fnuz kernels,
# gfx95x (MI350/MI355) the OCP e4m3 ones, and MoRI aborts on a type it has no kernel for.
export PERF_GPU_ARCH="${PERF_GPU_ARCH:-$(python3 -c "import torch; print(torch.cuda.get_device_properties(0).gcnArchName.split(':')[0])" 2>/dev/null)}"
case "$PERF_GPU_ARCH" in
    gfx95*) MORI_FP8_DTYPE=fp8_e4m3 ;;
    *)      MORI_FP8_DTYPE=fp8_e4m3_fnuz ;;
esac
echo "GPU arch: ${PERF_GPU_ARCH:-unknown}; MoRI fp8 dtype: ${MORI_FP8_DTYPE}"

# The control-plane interface: GLOO_SOCKET_IFNAME if set, else the IPv4 default route's
# device -- the word after "dev"; the last word is the metric when the route has one.
_gloo_ifname() {
    [ -n "${GLOO_SOCKET_IFNAME:-}" ] && { echo "$GLOO_SOCKET_IFNAME"; return; }
    ip route | awk '/^default/ {for (i = 1; i < NF; i++) if ($i == "dev") { print $(i + 1); exit }}'
}

#echo "Waiting at the container creation barrier on $host_name"
#python $MAD_REPO_PATH/utils/socket_barrier.py --local-ip ${host_ip} --local-port 2200 --enable-port --node-ips ${IPADDRS} --node-ports 2200

echo "$IPADDRS"
# MoRI matches each GPU to its own NIC; MORI_RDMA_DEVICES restricts the candidates
echo "IBDEVICES: ${IBDEVICES:-<unset>}  MORI_RDMA_DEVICES: ${MORI_RDMA_DEVICES:-<all>}"

SERVER_IP=$(echo "$IPADDRS" | awk -F',' '{print $1}')
echo "Server IP is - ${SERVER_IP}"
echo "Node Rank is ${NODE_RANK}"

echo "-------EP benchamrking --------"

DEEPEP_PATH="/app/DeepEP"
MORI_PATH="${MORI_ROOT:-/app/mori}"
if [ "$NNODES" -eq 1 ]; then
    echo "Total number of nodes - ${NNODES}"

    if [ "$SKIP_DEEPEP" != "1" ]; then
        cd $DEEPEP_PATH
        python tests/test_intranode.py 2>&1 | tee /run_logs/intranode_results.log || BENCH_RC=1
        sleep 20;

        [ -n "$IBDEVICES" ] && export ROCSHMEM_USE_IB_HCA=$IBDEVICES
        export ROCSHMEM_HEAP_SIZE=4147483648
        python tests/test_low_latency.py 2>&1 | tee /run_logs/low_latency_1N_results.log || BENCH_RC=1
    else
        echo "----- Skipping DeepEP benchmarks (SKIP_DEEPEP=1) -----"
    fi

    echo "----- Performing Intranode MoRI -----"
    cd $MORI_PATH
    export PYTHONPATH=$PYTHONPATH:$MORI_PATH
    export GLOO_SOCKET_IFNAME=$(_gloo_ifname)
    python tests/python/ops/bench_dispatch_combine.py 2>&1 | tee /run_logs/mori_intranode_results.log || BENCH_RC=1

    echo "----- Performing low latency mori ----"
    python tests/python/ops/bench_dispatch_combine.py --dtype "${MORI_FP8_DTYPE}" 2>&1 | tee /run_logs/mori_1N_ll_results.log || BENCH_RC=1

else
    LOG_FILE=internode_${NODE_RANK}.txt
    export MASTER_ADDR=$MASTER_ADDR
    export RANK=$NODE_RANK
    export WORLD_SIZE=$NNODES
    export ROCSHMEM_MAX_NUM_CONTEXTS=64
 
    echo "Total number of nodes - ${NNODES}"
    echo "Master Address - $MASTER_ADDR"
    echo "Node Rank - $NODE_RANK"
    echo "NNODES - $NNODES"

    if [ "$SKIP_DEEPEP" != "1" ]; then
        echo "----- Running internode tests -----"
        cd $DEEPEP_PATH

        python tests/test_internode.py 2>&1 | tee /run_logs/$LOG_FILE || BENCH_RC=1
        sleep 20;

        echo "----- Running low latency tests -----"
        export ROCSHMEM_HEAP_SIZE=$((3*1024*1024*1024))
        export ROCSHMEM_MAX_NUM_CONTEXTS=144
        #export ROCSHMEM_BACKEND=gda
        #export ROCSHMEM_DISABLE_MIXED_IPC=0
        #export ROCSHMEM_USE_IB_HCA=$IBDEVICES
        python tests/test_low_latency.py 2>&1 | tee /run_logs/low-latency-${NODE_RANK}.log || BENCH_RC=1
        sleep 20;
    else
        echo "----- Skipping DeepEP benchmarks (SKIP_DEEPEP=1) -----"
    fi

    echo "---- Running mori internode tests -------"
    cd $MORI_PATH
    export GLOO_SOCKET_IFNAME=$(_gloo_ifname)
    torchrun --nnodes=$NNODES \
        --node_rank=$NODE_RANK \
        --nproc_per_node=1 \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        examples/ops/dispatch_combine/test_dispatch_combine_internode.py --cmd bench 2>&1 | tee /run_logs/mori_${LOG_FILE} || BENCH_RC=1
    sleep 20;

    echo "----- Running mori low latency test -----"
    torchrun --nnodes=$NNODES \
        --node_rank=$NODE_RANK \
        --nproc_per_node=1 \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        examples/ops/dispatch_combine/test_dispatch_combine_internode.py --cmd bench --kernel-type v1_ll 2>&1 | tee /run_logs/mori_ll_${LOG_FILE} || BENCH_RC=1
fi

# Generate perf.csv for madengine from all benchmark logs
if [[ -f "$MAD_REPO_PATH/parse_ep_to_csv.py" ]]; then
    python3 $MAD_REPO_PATH/parse_ep_to_csv.py /run_logs -o /run_logs/perf.csv 2>&1
fi
chown -R "$(stat -c '%u:%g' /run_logs)" /run_logs 2>/dev/null || true

exit $BENCH_RC
