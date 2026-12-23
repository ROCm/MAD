# vllm_dissag — Architecture & State Diagrams

Visual reference for the unified two-axis launcher. Diagrams are [Mermaid](https://mermaid.js.org/)
(rendered by GitHub). Covers: component layout, axis→behavior resolution, the per-node runtime state
machine, and the driver↔connector hook sequence.

---

## 1. Component architecture

How the pieces fit, from sbatch down to the per-node `vllm serve` workers.

```mermaid
flowchart TB
    user([user / CI]) -->|"sbatch + env\n(CONNECTOR, WIDE_EP, EP_BACKEND,\nMODEL_NAME, xP, yD, RUN_MORI/RUN_DEEPEP)"| slurm

    subgraph host["Batch host"]
        slurm["run_xPyD_models.slurm\n• resolve script dir\n• config layers + topology spec\n• validate MODEL_NAME (VALID_MODELS)\n• axis resolution + back-compat shim\n• pick nodes, gather IPs\n• node.sh on every node (dispatcher)"]
    end

    slurm -->|"dispatch_run: node.sh\n→ docker run (one container per node)"| n0
    slurm --> n1
    slurm --> n2
    slurm --> n3

    subgraph cluster["Allocated nodes (xP prefill + yD decode)"]
        n0["NODE_RANK 0\nPrefill MASTER + Proxy"]
        n1["NODE_RANK 1..xP-1\nPrefill CHILD"]
        n2["NODE_RANK xP\nDecode MASTER"]
        n3["NODE_RANK xP+1..end\nDecode CHILD"]
    end

    subgraph driverbox["Inside each container: vllm_disagg.sh (the one launcher)"]
        driver["DRIVER\n• axis select + validate\n• topology math\n• models.yaml parse\n• role branch\n• barrier / benchmark / cleanup"]
        para["parallelism.sh\nTP vs wideEP arg helpers"]
        yaml[("models.yaml\nper-model flags + env")]
        conn{{"connectors/<CONNECTOR>.sh"}}
        rixl["rixl.sh\nNixlConnector\nTP + DeepEP"]
        moriio["moriio.sh\nMoRIIOConnector\nMoRIIO+TP + MoRI-EP"]
        driver --> para
        driver --> yaml
        driver --> conn
        conn -.->|CONNECTOR=rixl| rixl
        conn -.->|CONNECTOR=moriio| moriio
    end

    n0 --> driverbox
    driver -->|connector_launch_worker| vllm[["vllm serve\n(prefill / decode worker)"]]
    driver -->|rank 0 only| proxy[["proxy / router\n(co-located)"]]
    proxy --> bench["benchmark_xPyD.sh\n→ *_CONCURRENCY.log"]
```

---

## 2. Axis resolution — how inputs map to behavior

The driver collapses legacy flags + explicit axes into `CONNECTOR × WIDE_EP (× EP_BACKEND)`, then
validates. This is the decision flow at the top of `vllm_disagg.sh`.

```mermaid
flowchart TD
    start([env in]) --> q0{CONNECTOR set?}

    q0 -->|no| shim{legacy flag?}
    shim -->|RUN_MORI=1| m["CONNECTOR=moriio\nWIDE_EP=1\nEP_BACKEND=mori"]
    shim -->|RUN_DEEPEP=1| d["CONNECTOR=rixl\nWIDE_EP=1\nEP_BACKEND=deepep"]
    shim -->|neither| def["CONNECTOR=rixl\nWIDE_EP=0  (TP)"]
    q0 -->|yes| explicit["use explicit\nCONNECTOR / WIDE_EP / EP_BACKEND"]

    m --> vconn
    d --> vconn
    def --> vconn
    explicit --> vconn

    vconn{validate CONNECTOR\nin rixl|moriio}
    vconn -->|invalid| err1[["abort: invalid CONNECTOR"]]
    vconn -->|valid| vwide{validate WIDE_EP\nin 0|1}
    vwide -->|invalid| err2[["abort: invalid WIDE_EP"]]
    vwide -->|valid| qwide{WIDE_EP == 1?}

    qwide -->|no  (TP)| okTP["EP_BACKEND = n/a"]
    qwide -->|yes wideEP| qpair{connector ↔ EP_BACKEND}
    qpair -->|moriio + mori| okM["OK: all2all = mori_*"]
    qpair -->|rixl + deepep| okD["OK: all2all = deepep_*"]
    qpair -->|moriio + deepep| err3[["abort: cross-pair"]]
    qpair -->|rixl + mori| err4[["abort: cross-pair"]]

    okTP --> done([source connector + parallelism])
    okM --> done
    okD --> done
```

### The 2×2 capability matrix

```mermaid
flowchart LR
    subgraph TP["WIDE_EP=0  (TP, PARALLEL_MODE=tp)"]
        rt["rixl + TP\nNixlConnector\n--tensor-parallel-size"]
        mt["moriio + TP  (NEW)\nMoRIIOConnector\n--tensor-parallel-size"]
    end
    subgraph EP["WIDE_EP=1  (wideEP, PARALLEL_MODE=dp)"]
        rd["rixl + deepep\nNixlConnector\n-tp 1 --data-parallel-size\n--enable-expert-parallel\n--all2all-backend deepep_*"]
        md["moriio + mori\nMoRIIOConnector\n-tp 1 --data-parallel-size\n--enable-expert-parallel\n--all2all-backend mori_*"]
    end
```

---

## 3. Per-node runtime state machine

What one container does after the driver resolves axes. Branch is by `NODE_RANK`; rank 0 additionally
runs the proxy + benchmark.

```mermaid
stateDiagram-v2
    [*] --> ResolveAxes
    ResolveAxes --> ParseModel: CONNECTOR/WIDE_EP/EP_BACKEND valid
    ResolveAxes --> Abort: invalid / cross-pair
    ParseModel: Parse models.yaml\n(export env: block,\nresolve prefill/decode flags)
    ParseModel --> LoadProfiles
    LoadProfiles: source parallelism.sh +\nconnectors/<CONNECTOR>.sh →\nconnector_init

    LoadProfiles --> DryRunEmit: DRY_RUN=1
    DryRunEmit: emit assembled\nvllm serve argv
    DryRunEmit --> [*]

    LoadProfiles --> Barrier: normal run
    Barrier: container barrier\n(socket_barrier.py)\n+ connector_runtime_patch
    Barrier --> RoleBranch

    state RoleBranch <<choice>>
    RoleBranch --> PrefillMaster: NODE_RANK==0
    RoleBranch --> PrefillChild: 0<RANK<xP
    RoleBranch --> DecodeMaster: RANK==xP
    RoleBranch --> DecodeChild: RANK>xP

    PrefillMaster: launch worker (kv_producer)\n+ wait_workers_ready\n+ start_proxy + benchmark
    PrefillChild: launch worker (kv_producer, headless)
    DecodeMaster: launch worker (kv_consumer)
    DecodeChild: launch worker (kv_consumer, headless)

    PrefillMaster --> Cleanup: bench done →\nkill proxy + worker
    PrefillChild --> WaitProxy
    DecodeMaster --> WaitProxy
    DecodeChild --> WaitProxy
    WaitProxy: wait_for_proxy_and_cleanup\n(barrier → wait close → kill)
    WaitProxy --> Cleanup
    Cleanup --> [*]
    Abort --> [*]
```

> Note: PrefillChild / DecodeChild only exist when `xP>1` / `yD>1` (wideEP, multi-node DP). In TP 1P/1D
> there is just rank 0 (prefill master + proxy) and rank xP (decode master). With MoRI-IO the child
> nodes also run the KV connector (`proxy_ip` blank, so they do not register with the router), and
> every node's connector config lists the peer role's node IPs (`remote_hosts`, `remote_dp_size_local`).
> The connector copies them into each request, so DP ranks on child nodes take traffic with a stock
> vllm-router. Needs vLLM with PR #65098 (nightly from 2026-11-15); older images cannot serve
> child-node ranks, and a current router dispatches to them anyway, so the request hangs.
> The launcher takes this layout when `MORIIO_MULTINODE=1` (the DeepSeek-V4 recipes set it in their
> `env`; any recipe or run can).

---

## 4. Driver ↔ connector hook contract (sequence)

Every connector implements the same six hooks; the driver calls them in a fixed order. This is what
makes adding a backend a ~self-contained file.

```mermaid
sequenceDiagram
    participant D as vllm_disagg.sh (driver)
    participant Y as models.yaml
    participant P as parallelism.sh
    participant C as connectors/<CONNECTOR>.sh
    participant V as vllm serve / proxy

    D->>Y: parse env: + prefill/decode flags (by PARALLEL_MODE)
    D->>P: source (parallelism_is_wide_ep, role_args)
    D->>C: source + connector_init()  ⟶ ports, PROXY_TYPE, CONTAINER_BARRIER_PORT
    D->>C: connector_runtime_patch()  (moriio: temporary non-fatal offload patches; rixl: no-op, deepep seds in setup_env)
    Note over D: branch on NODE_RANK
    D->>C: connector_launch_worker(role, dp_size, dp_addr, kv_role, log_prefix[, start_rank])
    C->>C: connector_setup_env(EP_BACKEND)  ⟶ fabric env (MoRI/RDMA or UCX/NIXL)
    C->>C: build kv-transfer-config (MoRIIO vs Nixl shape)
    C->>V: vllm serve … (assembled argv)  ⟶ WORKER_PID
    alt NODE_RANK == 0
        D->>C: connector_wait_workers_ready()  (grep "Application startup complete")
        D->>C: connector_start_proxy()  ⟶ proxy_pid (+ curl probe for moriio)
        D->>V: benchmark_xPyD.sh → *_CONCURRENCY.log
    else child / decode-master
        D->>D: wait_for_proxy_and_cleanup(WORKER_PID)
    end
```

### Hook responsibilities

| Hook | rixl.sh | moriio.sh |
|------|---------|-----------|
| `connector_init` | ports 2584/router; PROXY_TYPE; barrier 5000/15000 | ports 20005/10001; per-role MoRI backend; barrier 2222 |
| `connector_setup_env` | UCX/NIXL (TP) or RocSHMEM/UCX/NIXL+#39276 sed (deepep) | MoRI/RDMA/RocSHMEM + caches |
| `connector_runtime_patch` | no-op (deepep patches inline in setup_env) | temporary, non-fatal patches: MoRIIO sideline (vLLM PR #57705) + LMCache device binding (LMCache PR #5501) + LMCache MLA broadcast device (LMCache PR #6109, supersedes #5515); see README for which images already ship them |
| `connector_launch_worker` | TP server **or** deepep DP+EP server | MoRIIO+TP server **or** MoRI-EP DP+EP server |
| `connector_wait_workers_ready` | TP: socket_barrier; deepep: log-signal | log-signal on prefill+decode masters |
| `connector_start_proxy` | vllm_router / toy_proxy over all P/D IPs | moriio_toy_proxy (or router) + curl probe |

---

## 5. Per-model config & env layering

Where each piece of configuration lives, and the precedence when they overlap.

```mermaid
flowchart TD
    subgraph yamlcat["models.yaml (per model)"]
        bf["base_flags"]
        mf["tp_flags / dp_flags\n(by WIDE_EP)"]
        rf["prefill.{tp,dp} / decode.{tp,dp}"]
        ef["experimental_flags"]
        envb["env: { VAR: val }"]
    end
    bf & mf & rf & ef --> compose["MODEL_CONFIG_PREFILL / _DECODE\n(passed to connector_launch_worker)"]

    subgraph envlayer["ENV precedence (low → high)"]
        c1["connector default\nexport VAR=\${VAR:-default}"] --> c2["models.yaml env:\n(exported before setup_env)"] --> c3["submit time -e VAR=…\n(wins)"]
    end
    envb -.-> c2

    note["Launcher owns: connector, transfer,\nparallelism DEGREE (--tensor/data-parallel-size,\n--all2all-backend, kv-transfer-config).\nyaml owns: model-tuning flags + env only."]
```

---

## File map

| File | Role |
|------|------|
| `run_xPyD_models.slurm` | sbatch entry: validation, axis shim, config layers, node pick, runs `node.sh` on each node, verdict |
| `node.sh` | one node: mounts, JIT cache, topology for its rank, the `docker run` and its `-e` list |
| `vllm_disagg.sh` | **the launcher** — axis resolve, yaml parse, role branch, barrier/benchmark/cleanup |
| `parallelism.sh` | TP-vs-wideEP shared helpers |
| `connectors/offloading.inc.sh` | tiered prefix caching overlay: `kv_offload_wrap()` composes the disagg connector + the CPU-tier backend (`OFFLOAD_BACKEND=OffloadingConnector`\|`native` / `SimpleCPUOffloadConnector` / `LMCacheConnectorV1`\|`lmcache`) via `MultiConnector` when `KV_OFFLOAD=cpu`\|`fs` (no-op when `none`); `kv_offload_setup_env()` exports tier env and creates the fs-tier dir when `KV_OFFLOAD=fs` |
| `connectors/rixl.sh` | NixlConnector profile (TP + DeepEP) |
| `connectors/moriio.sh` | MoRIIOConnector profile (MoRIIO+TP + MoRI-EP) |
| `connectors/{rixl,moriio}.env` | per-connector platform env (expandable_segments:False etc.), forwarded via `docker -e` |
| `models.yaml` | per-model flags + env catalog |
| `tests/gate_check.sh` | combo-gate unit tests (model × connector × WIDE_EP allow/reject) |
| `tests/argv_assert.sh` | per-cell `vllm serve` flag/env assertions from the driver's `DRY_RUN=1` output |
| `tests/run_all.sh` | runs all offline gates (gate_check + argv_assert) |
| `tests/{drive_cell,harvest,run_interactive}.sh` | interactive-allocation live-test drivers |
| `tests/TEST_PLAN.md` | before/after verification plan |
| `benchmark_xPyD.sh`, `benchmark_long_context.sh`, `benchmark_niah.{sh,py}`, `benchmark_parser.py`, `parse_to_csv.py` | benchmark + parsing (NIAH = long-context retrieval, vllm#47042) |
| `socket_barrier.py`, `socket_wait.py`, `salloc_launch.sh` | node coordination + salloc helper |

---

## 5. Kimi-K3-MXFP4 worker taxonomy (W1–W5)

K3 disagg uses **TP2×DP8 → EP16 per pool** (not DeepSeek's TP1×DP16). Five logical workers map onto
four Slurm tasks plus a co-located router on rank 0.

```mermaid
flowchart TB
    subgraph prefillPool [PrefillPool xP=2]
        W1[W1 prefill_master]
        W2[W2 prefill_worker headless]
    end
    subgraph decodePool [DecodePool yD=2]
        W3[W3 decode_master]
        W4[W4 decode_worker headless]
    end
    W5[W5 vllm-router on rank0]
    W5 --> W1
    W5 --> W3
    W1 -->|MoRIIO WRITE| W3
    W2 -->|kv_producer ranks 4-7| W4
```

| Worker | Recipe `ROLE=` | `NODE_RANK` | Headless | KV role | K3-specific |
|--------|----------------|-------------|----------|---------|-------------|
| **W1** | `prefill_master` | 0 (+ **W5** router) | no | `kv_producer` | `--tensor-parallel-size 2`, `--api-server-count 8` |
| **W2** | `prefill_worker` | 1 | yes, start-rank 4 | `kv_producer` | **must** carry `--kv-transfer-config` |
| **W3** | `decode_master` | `xP` (2) | no | `kv_consumer` | same TP2 + pod hosts |
| **W4** | `decode_worker` | `xP+1` (3) | yes, start-rank 4 | `kv_consumer` | **must** carry `--kv-transfer-config` |
| **W5** | (router) | 0 only | — | — | `--moriio-dp-size 8`, `--intra-node-data-parallel-size 4` |

**Example topology (K3 2P/2D):** `xP=2`, `yD=2`, **4 nodes**. The launcher is generic (`NUM_NODES=xP+yD`, any `xP+yD>=2`); no K3-specific topology lock is enforced in `run_xPyD_models.slurm`.

**Pod hosts:** `PREFILL_POD_HOSTS` / `DECODE_POD_HOSTS` from `IPADDRS` (first `xP` / next `yD` IPs) go
into each rank's kv JSON as `moriio_pod_hosts`.

**JIT cache:** K3 prefill (mori HT/LL + cudagraph NONE) and decode (LL + PIECEWISE) compile different
kernel variants; `node.sh` mounts separate `.../prefill` vs `.../decode` cache dirs under the image key
when `EP_TP_SIZE>1` (set for K3 in `models.yaml`; gated by `JIT_CACHE_SPLIT_ROLE`).

Reference standalone launcher: the Kimi-K3 disagg recipe in PR#241 (out of tree; not part of this framework-only branch).

### Docker image

Every Kimi-K3 card (MI300X and MI355X, disagg and colocated) builds the vLLM framework
Dockerfile `docker/vllm.ubuntu.amd.Dockerfile`, target `vllm-di`, `ROCM=7.2`, `IMAGE=kimi-k3` on
release 7.2's vLLM base (`BASE_DOCKER`), built for `MAD_SYSTEM_GPU_ARCHITECTURE`. Every Kimi-K3
recipe names `image: kimi-k3`; that image in `compat/rocm.yaml` extends `wide-ep` with vLLM fork
`862bfd8c` (`kimi-k3-wideep-disagg-fullsource-v3`), MoRI v1.2.2 (`fe12a11a`), AITER 68e42f5f from
source, FlyDSL 0.2.4; the DP-rank vllm-router is `wide-ep`'s. Operators building by hand
tag it themselves and pass `DOCKER_IMAGE_NAME` to slurm:

```bash
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t <tag> \
  --build-arg TARGET=vllm-di --build-arg ROCM=7.2 --build-arg IMAGE=kimi-k3 \
  --build-arg BASE_DOCKER=<release 7.2's vLLM base, from compat/rocm.yaml> \
  --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
```

See [docs/images.md](../../docs/images.md).
