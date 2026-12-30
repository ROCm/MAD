#!/usr/bin/env python3
"""What differs between a good training run and a bad one? (debug-numeric convergence mode, step1-converge.md)

    python3 scripts/run_diff.py --good <file> [...] --bad <file> [...] [--json run_diff.json] [--max 40]
    python3 scripts/run_diff.py --collect [--out manifest.json]        # inside the runtime: `nd run`

Each side is one or more files, merged:
  * a manifest from `--collect` (JSON with "versions", "env", "world", "torch" keys): installed Python packages,
    ROCm and its libraries (from /opt/rocm), the GPUs, torch's numeric flags (TF32, deterministic), environment
    variables of the numeric stack (HIP_*, NCCL_*, NVTE_*, ... -- PREFIXES). The strongest input: collect it in
    both images (`nd run` with each image) and the diff is complete;
  * a config file (.json, .yaml / .yml, .toml): flattened to dotted keys (kind "config");
  * a log or a script: `pkg==1.2.3` lines, `<pkg> version: x` lines, `VAR=value` of the PREFIXES, the `--flag value`
    arguments of command lines (python / torchrun / a launcher), argparse `Namespace(...)` and one-line `{...}` dict
    dumps -- a key seen with several values in one log is a metric, not a setting, and
    is dropped.

Output: one line per difference, the suspects first -- keys known to move convergence (SUSPECT: precision,
optimizer, batch / accumulation, LR schedule, parallel layout and overlap flags, collective protocol, the
numeric libraries' versions) -- then the rest by kind:
    RUN_DIFF_ITEM kind=<versions|env|world|torch|config> key=<k> good=<v|-> bad=<v|-> suspect=<yes|no>
and last
    RUN_DIFF differs=<n> suspects=<n> versions=<n> env=<n> world=<n> torch=<n> config=<n>
Every suspect is a candidate arm for the seeds wave (`diff_wave.sh` `ARMS` / `SETS`, step2-converge.md).

No torch needed except for --collect (which still runs without it: the torch fields are then absent).
"""
import argparse
import ast
import glob
import json
import os
import re
import sys

PREFIXES = ("HIP_", "ROCM", "HSA_", "NCCL_", "RCCL_", "TORCH", "PYTORCH_", "NVTE_", "AITER_", "VLLM_", "SGLANG_",
            "TRITON_", "HIPBLASLT_", "TENSILE_", "MIOPEN_", "ROCBLAS_", "OMP_", "CUBLAS_", "CUDA_", "NVIDIA_TF32",
            "FLASH_ATTENTION_", "CK_", "GPU_MAX_HW_QUEUES", "AMD_", "MEGATRON_", "PRIMUS_", "DS_", "ACCELERATE_",
            "XLA_", "TE_", "FSDP_", "HF_", "TRANSFORMERS_")
# per-run values, never a cause
NOISE_ENV = re.compile(r"^(TORCHELASTIC_\w+|\w*_RUN_ID|MASTER_(PORT|ADDR)|\w*_RANK|\w*WORLD_SIZE|HIP_VISIBLE_DEVICES|"
                       r"ROCR_VISIBLE_DEVICES|CUDA_VISIBLE_DEVICES|TORCHINDUCTOR_CACHE_DIR|TRITON_CACHE_DIR|"
                       r"HF_HOME|HF_HUB_\w+|HF_TOKEN|TORCH_HOME)$")
# keys (lower case, matched anywhere in the dotted key) that move convergence
SUSPECT = re.compile(
    r"(tf32|fp32_precision|float32_matmul|determinis|dtype|precision|bf16|fp16|fp8|mxfp|fp4|amax|recipe|autocast|"
    r"\blr\b|learning_rate|warmup|decay|schedul|min_lr|\beps\b|epsilon|beta|momentum|optimizer|adam|clip|max_norm|"
    r"grad_accum|accumulat|batch|micro|global_batch|seq_len|seq_length|loss_scal|reduction|label_smooth|dropout|"
    r"seed|init|tensor_parallel|pipeline_parallel|data_parallel|expert_parallel|context_parallel|\btp\b|\bpp\b|"
    r"\bdp\b|\bep\b|\bcp\b|overlap|defer|wgrad|bucket|shard|fsdp|zero|reshard|compile|inductor|nccl_proto|"
    r"nccl_algo|rccl|nvte_|hipblaslt|tensile|aiter|flash_attention|attn|sdpa|rmsnorm|layernorm|norm_eps|"
    r"rope|theta|vocab|tie_word|z_loss|aux_loss|router|capacity|moe)")
SUSPECT_PKGS = re.compile(r"^(torch|pytorch-triton-rocm|triton|transformer[-_]engine|aiter|amd-aiter|flash[-_]attn|"
                          r"apex|megatron[-_]core|deepspeed|accelerate|transformers|vllm|sglang|torchtitan|primus|"
                          r"rocm|hipblaslt|rccl|miopen|rocblas|composable[-_]kernel|hip|numpy)$", re.I)
KINDS = ("versions", "env", "world", "torch", "config")


# ---- collect (in the runtime) -------------------------------------------------------------------------------


def collect():
    m = {k: {} for k in KINDS}
    import platform
    m["versions"]["python"] = platform.python_version()
    try:
        from importlib import metadata
        for d in metadata.distributions():
            n = (d.metadata.get("Name") or "").strip()
            if n:
                m["versions"][n.lower()] = d.version
    except Exception as e:                                   # noqa: BLE001
        m["versions"]["_error"] = repr(e)
    for f in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-dev"):
        if os.path.exists(f):
            with open(f) as fh:
                m["versions"]["rocm"] = fh.read().strip()
            break
    for lib in ("hipblaslt", "rccl", "rocblas", "MIOpen", "amdhip64", "hipblas", "hsa-runtime64"):
        so = sorted(glob.glob("/opt/rocm/lib/lib%s.so.*.*" % lib))
        if so:
            m["versions"]["lib" + lib.lower()] = os.path.basename(so[-1]).split(".so.", 1)[1]
    for k, v in os.environ.items():
        if k.startswith(PREFIXES) and not NOISE_ENV.match(k):
            m["env"][k] = v
    try:
        import torch
        m["versions"]["torch"] = torch.__version__
        m["versions"]["torch.hip"] = str(getattr(torch.version, "hip", None))
        m["versions"]["torch.git"] = str(getattr(torch.version, "git_version", None))
        m["torch"]["matmul.allow_tf32"] = str(torch.backends.cuda.matmul.allow_tf32)
        m["torch"]["cudnn.allow_tf32"] = str(torch.backends.cudnn.allow_tf32)
        m["torch"]["float32_matmul_precision"] = torch.get_float32_matmul_precision()
        m["torch"]["deterministic_algorithms"] = str(torch.are_deterministic_algorithms_enabled())
        m["torch"]["cudnn.deterministic"] = str(torch.backends.cudnn.deterministic)
        for f in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled"):
            if hasattr(torch.backends.cuda, f):
                m["torch"][f] = str(getattr(torch.backends.cuda, f)())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            m["world"]["gpu"] = p.name
            m["world"]["arch"] = getattr(p, "gcnArchName", "?")
            m["world"]["gpus"] = str(torch.cuda.device_count())
            m["world"]["cus"] = str(p.multi_processor_count)
    except Exception as e:                                   # noqa: BLE001
        m["torch"]["_error"] = repr(e)[:200]
    return m


# ---- read a side --------------------------------------------------------------------------------------------


def flatten(obj, pre=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, "%s.%s" % (pre, k) if pre else str(k)))
    elif isinstance(obj, list) and not any(isinstance(x, (dict, list)) for x in obj):
        out[pre] = json.dumps(obj)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, "%s[%d]" % (pre, i)))
    else:
        out[pre] = "null" if obj is None else str(obj)
    return out


def read_log(text):
    m = {k: {} for k in KINDS}
    seen = {}

    def put(kind, k, v):
        seen.setdefault((kind, k), set()).add(str(v))
        m[kind][k] = str(v)

    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    for mt in re.finditer(r"(?m)^\s*([A-Za-z0-9][\w.+-]*)==([\w.+!-]+)\s*$", text):
        put("versions", mt.group(1).lower(), mt.group(2))
    for mt in re.finditer(r"(?i)\b(torch|pytorch|rocm|hip|triton|transformer.engine|aiter|hipblaslt|rccl|cuda|"
                          r"megatron|deepspeed|transformers|vllm|sglang|torchtitan|primus)[ _-]?version\s*[:=]?\s*"
                          r"v?(\d[\w.+-]*)", text):
        put("versions", mt.group(1).lower().replace(" ", "_"), mt.group(2))
    for mt in re.finditer(r"(?m)(?:^|\s|export\s+)([A-Z][A-Z0-9_]+)=(\S*)", text):
        if mt.group(1).startswith(PREFIXES) and not NOISE_ENV.match(mt.group(1)):
            put("env", mt.group(1), mt.group(2).strip("'\""))
    # command lines (python / torchrun / a launcher): every --flag value / --flag=value / bare --flag
    for line in text.splitlines():
        if not re.search(r"\b(python[\d.]*|torchrun|accelerate|deepspeed)\b|\.py\b", line) or line.lstrip().startswith("#"):
            continue
        for mt in re.finditer(r"(?<![\w-])(--[A-Za-z][\w.-]*)(?:[= ]+(?!--)([^\s'\"]+|'[^']*'|\"[^\"]*\"))?", line):
            put("config", mt.group(1), (mt.group(2) or "true").strip("'\""))
    for mt in re.finditer(r"Namespace\((.*)\)", text):
        for kv in re.finditer(r"(\w+)=('[^']*'|\"[^\"]*\"|\[[^\]]*\]|[^,]+)", mt.group(1)):
            put("config", kv.group(1), kv.group(2).strip().strip("'\""))
    for mt in re.finditer(r"(?m)(\{['\"][^{}\n]*\})", text):
        try:
            d = ast.literal_eval(mt.group(1))
        except (ValueError, SyntaxError):
            continue
        if isinstance(d, dict):
            for k, v in flatten(d).items():
                put("config", k, v)
    for (kind, k), vs in seen.items():      # several values in one log: a metric (loss, lr per step), not a setting
        if len(vs) > 1:
            m[kind].pop(k, None)
    return m


def read_side(paths):
    side = {k: {} for k in KINDS}
    for p in paths:
        with open(p, errors="replace") as f:
            text = f.read()
        ext = os.path.splitext(p)[1].lower()
        part = None
        if ext == ".json" or text.lstrip().startswith("{"):
            try:
                d = json.loads(text)
                part = ({k: {kk: str(vv) for kk, vv in d.get(k, {}).items()} for k in KINDS}
                        if isinstance(d, dict) and set(d) & {"versions", "env"} and set(d) <= set(KINDS) | {"_"}
                        else {"config": flatten(d)})
            except ValueError:
                part = None
        elif ext in (".yaml", ".yml"):
            import yaml
            part = {"config": flatten(yaml.safe_load(text) or {})}
        elif ext == ".toml":
            import tomllib
            part = {"config": flatten(tomllib.loads(text))}
        if part is None:
            part = read_log(text)
        for k in KINDS:
            side[k].update(part.get(k, {}))
    return side


# ---- diff ---------------------------------------------------------------------------------------------------


def is_suspect(kind, key):
    if kind == "versions":
        base = key.split("==")[0]
        return bool(SUSPECT_PKGS.match(base) or base.startswith(("lib", "torch.", "rocm")))
    if kind in ("world", "torch"):
        return True
    return bool(SUSPECT.search(key.lower()))


def diff(good, bad):
    items = []
    for kind in KINDS:
        g, b = good.get(kind, {}), bad.get(kind, {})
        for k in sorted(set(g) | set(b)):
            if g.get(k) != b.get(k) and not k.startswith("_"):
                items.append({"kind": kind, "key": k, "good": g.get(k), "bad": b.get(k),
                              "suspect": is_suspect(kind, k)})
    items.sort(key=lambda x: (not x["suspect"], KINDS.index(x["kind"]), x["key"]))
    return items


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--collect", action="store_true", help="write this environment's manifest (run it in the runtime)")
    p.add_argument("--out", help="--collect: write here (default stdout)")
    p.add_argument("--good", nargs="+", help="the good run's manifest / config / log files")
    p.add_argument("--bad", nargs="+", help="the bad run's files")
    p.add_argument("--json", help="write every difference here")
    p.add_argument("--max", type=int, default=40, help="lines printed (all go to --json)")
    args = p.parse_args(argv)
    if args.collect:
        s = json.dumps(collect(), indent=1, sort_keys=True)
        if args.out:
            with open(args.out, "w") as f:
                f.write(s + "\n")
            print("RUN_DIFF_COLLECT=%s" % args.out)
        else:
            print(s)
        return 0
    if not (args.good and args.bad):
        p.error("--good and --bad (or --collect)")
    items = diff(read_side(args.good), read_side(args.bad))
    for it in items[:args.max]:
        print("RUN_DIFF_ITEM kind=%s key=%s good=%s bad=%s suspect=%s" % (
            it["kind"], it["key"], _show(it["good"]), _show(it["bad"]), "yes" if it["suspect"] else "no"))
    if len(items) > args.max:
        print("... %d more (--json, --max)" % (len(items) - args.max))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(items, f, indent=1)
    cnt = {k: sum(1 for i in items if i["kind"] == k) for k in KINDS}
    print("RUN_DIFF differs=%d suspects=%d %s" % (len(items), sum(i["suspect"] for i in items),
                                                  " ".join("%s=%d" % (k, cnt[k]) for k in KINDS)))
    return 0


def _show(v):
    if v is None:
        return "-"
    v = str(v).replace(" ", "_")
    return v if len(v) <= 60 else v[:57] + "..."


if __name__ == "__main__":
    sys.exit(main())
