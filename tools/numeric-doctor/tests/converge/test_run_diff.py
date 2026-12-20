"""run_diff.py without a GPU: manifests, config files and logs of a good and a bad run.

    python3 tests/converge/test_run_diff.py        (login node)

Last line: RUN_DIFF_UNIT=PASS|FAIL <n checks> <n failed>.
"""
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import run_diff as rd  # noqa: E402

FAILS, N = [], [0]
TMP = tempfile.mkdtemp(prefix="run-diff-unit-")


def check(name, cond, detail=""):
    N[0] += 1
    print("%s  %s%s" % ("PASS" if cond else "FAIL", name, ("  -- " + str(detail)) if detail else ""))
    if not cond:
        FAILS.append(name)


def put(name, text):
    p = os.path.join(TMP, name)
    with open(p, "w") as f:
        f.write(text if isinstance(text, str) else json.dumps(text))
    return p


def run(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rd.main(list(argv))
    return buf.getvalue().splitlines()


def items(lines):
    return [dict(kv.split("=", 1) for kv in ln.split()[1:]) for ln in lines if ln.startswith("RUN_DIFF_ITEM")]


# ---- manifests ----------------------------------------------------------------------------------------------
mg = {"versions": {"torch": "2.11.0+rocm7.2", "numpy": "2.1.0", "tqdm": "4.66"}, "env": {"HIP_FORCE_DEV_KERNARG": "1"},
      "world": {"arch": "gfx950", "gpus": "8"}, "torch": {"matmul.allow_tf32": "False"}}
mb = {"versions": {"torch": "2.12.0+rocm7.2", "numpy": "2.1.0", "tqdm": "4.67"},
      "env": {"HIP_FORCE_DEV_KERNARG": "1", "NCCL_PROTO": "LL"},
      "world": {"arch": "gfx950", "gpus": "8"}, "torch": {"matmul.allow_tf32": "True"}}
out = run("--good", put("g.json", mg), "--bad", put("b.json", mb))
it = items(out)
keys = [i["key"] for i in it]
check("manifest: torch version, NCCL_PROTO, TF32 flag, tqdm differ", set(keys) == {"torch", "NCCL_PROTO",
      "matmul.allow_tf32", "tqdm"}, keys)
check("manifest: suspects first, tqdm last and not a suspect", keys[-1] == "tqdm" and it[-1]["suspect"] == "no"
      and all(i["suspect"] == "yes" for i in it[:-1]), it)
check("manifest: a key only in one side shows '-'", any(i["key"] == "NCCL_PROTO" and i["good"] == "-" for i in it))
check("summary line", out[-1].startswith("RUN_DIFF differs=4 suspects=3 versions=2 env=1 world=0 torch=1"), out[-1])

# ---- config files -------------------------------------------------------------------------------------------
yg = put("g.yaml", "optimizer:\n  name: AdamW\n  lr: 3.0e-4\n  eps: 1.0e-8\nlogging:\n  interval: 10\n"
                   "parallelism:\n  tensor_parallel_degree: 2\n")
yb = put("b.yaml", "optimizer:\n  name: AdamW\n  lr: 3.0e-4\n  eps: 1.0e-5\nlogging:\n  interval: 50\n"
                   "parallelism:\n  tensor_parallel_degree: 4\n")
it = items(run("--good", yg, "--bad", yb))
keys = [i["key"] for i in it]
check("yaml: flattened dotted keys", "optimizer.eps" in keys and "parallelism.tensor_parallel_degree" in keys, keys)
check("yaml: eps and TP are suspects, logging.interval is not, and comes last",
      keys[-1] == "logging.interval" and it[-1]["suspect"] == "no" and len(keys) == 3, it)
tg = put("g.toml", "[training]\nseed = 1\ngradient_accumulation_steps = 4\n")
tb = put("b.toml", "[training]\nseed = 1\ngradient_accumulation_steps = 8\n")
it = items(run("--good", tg, "--bad", tb))
check("toml: gradient accumulation differs, suspect", [(i["key"], i["suspect"]) for i in it] ==
      [("training.gradient_accumulation_steps", "yes")], it)

# ---- logs ---------------------------------------------------------------------------------------------------
lg = put("g.log", "torch==2.11.0\ntransformer_engine==2.13.0\nexport NVTE_FUSED_ATTN=1\n"
                  "Namespace(lr=0.001, micro_batch_size=4, seed=7, log_dir='/tmp/a')\n"
                  "{'loss': 2.31, 'grad_norm': 1.2, 'learning_rate': 1e-05, 'epoch': 0.01}\n"
                  "{'loss': 2.20, 'grad_norm': 1.1, 'learning_rate': 2e-05, 'epoch': 0.02}\n"
                  "MASTER_PORT=29500\n")
lb = put("b.log", "torch==2.11.0\ntransformer_engine==2.14.0\nexport NVTE_FUSED_ATTN=1\n"
                  "NVTE_FP8_DPA=1 python3 train.py\n"
                  "Namespace(lr=0.001, micro_batch_size=8, seed=7, log_dir='/tmp/b')\n"
                  "{'loss': 2.41, 'grad_norm': 1.9, 'learning_rate': 1e-05, 'epoch': 0.01}\n"
                  "{'loss': 2.35, 'grad_norm': 2.4, 'learning_rate': 2e-05, 'epoch': 0.02}\n"
                  "MASTER_PORT=29511\n")
it = items(run("--good", lg, "--bad", lb))
keys = [i["key"] for i in it]
check("log: TE version, the NVTE flag and micro batch are suspects",
      {"transformer_engine", "NVTE_FP8_DPA", "micro_batch_size"} <= {
          i["key"] for i in it if i["suspect"] == "yes"}, it)
check("log: per-step metrics (loss, lr, epoch) dropped", not ({"loss", "grad_norm", "learning_rate", "epoch"}
                                                            & set(keys)), keys)
check("log: MASTER_PORT ignored", "MASTER_PORT" not in keys, keys)
check("log: log_dir differs, not a suspect", any(i["key"] == "log_dir" and i["suspect"] == "no" for i in it), it)

cg = put("cmd_good.txt", "python3 train_te.py --precision bf16 --steps 400 --seed 0\n")
cb = put("cmd_bad.txt", "python3 train_te.py --precision=mxfp4 --steps 400 --seed 0 --compile\n")
it = items(run("--good", cg, "--bad", cb))
check("command lines: --precision differs (suspect), a flag only in one, the rest equal",
      {(i["key"], i["good"], i["bad"], i["suspect"]) for i in it} == {("--precision", "bf16", "mxfp4", "yes"),
                                                                       ("--compile", "-", "true", "yes")}, it)

# ---- merged sides, --json, collect --------------------------------------------------------------------------
js = os.path.join(TMP, "d.json")
out = run("--good", put("g2.json", mg), yg, "--bad", put("b2.json", mb), yb, "--json", js, "--max", "2")
check("several files per side merge; --max limits the lines", len(items(out)) == 2 and "7 differs" not in out[-1]
      and out[-1].startswith("RUN_DIFF differs=7"), out)
with open(js) as f:
    check("--json has every difference", len(json.load(f)) == 7)
mf = os.path.join(TMP, "m.json")
os.environ["NCCL_PROTO"] = "Simple"
run("--collect", "--out", mf)
with open(mf) as f:
    m = json.load(f)
check("collect without torch: python version, env of the numeric stack", m["versions"].get("python") and
      m["env"].get("NCCL_PROTO") == "Simple" and set(m) == set(rd.KINDS), {k: len(v) for k, v in m.items()})
it = items(run("--good", mf, "--bad", mf))
check("a manifest against itself: no difference", it == [], it)

print("RUN_DIFF_UNIT=%s %d %d" % ("FAIL" if FAILS else "PASS", N[0], len(FAILS)))
sys.exit(1 if FAILS else 0)
