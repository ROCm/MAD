"""Offline checks for scripts/common/k8s/submit.py (no cluster; madengine optional).

Run from the MAD repo root:  python3 -m unittest discover -s scripts/common/k8s/tests -v
"""

import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SUBMIT = ROOT / "scripts/common/k8s/submit.py"
CARD = "pyt_vllm_kimi-k3_mi300x_pp2xtp8"


def dry_run(*args, config=None):
    cmd = [sys.executable, str(SUBMIT), "--card", CARD, "--image", "img:t", "--dry-run", *args]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(config or {}, f)
    try:
        r = subprocess.run(cmd + ["--config", f.name], cwd=ROOT, capture_output=True, text=True)
    finally:
        os.unlink(f.name)
    if r.returncode != 0:
        raise AssertionError(r.stderr)
    out = json.loads(r.stdout)
    objs = {o["kind"]: o for o in out["objects"]}
    pod = objs["Job"]["spec"]["template"]["spec"]
    env = {e["name"]: e["value"] for e in pod["containers"][0]["env"]}
    return out, objs, pod, env


class TestSubmitDryRun(unittest.TestCase):
    def test_card_defaults(self):
        out, objs, pod, env = dry_run()
        spec = objs["Job"]["spec"]
        self.assertEqual((spec["completions"], spec["completionMode"], spec["backoffLimit"]), (2, "Indexed", 0))
        self.assertEqual(pod["containers"][0]["resources"]["limits"]["amd.com/gpu"], "8")
        self.assertEqual(env["MAD_K8S_SCRIPT"], "scripts/vllm_multinode/run_multinode.slurm")
        self.assertEqual(env["MODEL_NAME"], "Kimi-K3")
        self.assertEqual(env["DOCKER_IMAGE_NAME"], "img:t")
        self.assertEqual(env["LOG_PATH"], "/results/logs")
        self.assertEqual(pod["subdomain"], out["name"])
        self.assertEqual(objs["Service"]["spec"]["clusterIP"], "None")

    def test_config_and_env_override_the_card(self):
        _, objs, pod, env = dry_run("--env", "MODEL_NAME=Llama-3.1-8B-Instruct", config={
            "k8s": {"namespace": "lab", "gpu_count": 2, "cpu": "16", "memory": "64Gi",
                    "volumes": [{"name": "w", "pvc": "model-weights", "mount_path": "/models", "read_only": True}],
                    "host_network": True, "results_access_mode": "ReadWriteOnce",
                    "multi_node_results_storage_class": "local-path"},
            "env_vars": {"TP_SIZE": "2", "PP_SIZE": "4"}, "distributed": {"nnodes": 4}})
        self.assertEqual(objs["Job"]["spec"]["completions"], 4)
        self.assertEqual(pod["containers"][0]["resources"]["requests"],
                         {"amd.com/gpu": "2", "cpu": "16", "memory": "64Gi"})
        self.assertEqual((env["MODEL_NAME"], env["TP_SIZE"], env["PP_SIZE"]), ("Llama-3.1-8B-Instruct", "2", "4"))
        self.assertTrue(pod["hostNetwork"])
        self.assertIn("podAntiAffinity", pod["affinity"])
        self.assertEqual(objs["PersistentVolumeClaim"]["spec"]["accessModes"], ["ReadWriteOnce"])
        self.assertEqual(objs["Job"]["metadata"]["namespace"], "lab")

    def test_bundle_carries_launcher_siblings_and_shim(self):
        _, objs, _, _ = dry_run(config={"k8s": {"include_script_dirs": ["scripts/common", "scripts/vllm_dissag"]}})
        names = tarfile.open(fileobj=io.BytesIO(base64.b64decode(objs["ConfigMap"]["binaryData"]["scripts.tgz"]))).getnames()
        for want in ("scripts/vllm_multinode/run_multinode.slurm", "scripts/vllm_dissag/models.yaml",
                     "scripts/common/cluster.sh", ".mad-k8s/mad_k8s.py", ".mad-k8s/mad_k8s_node.sh"):
            self.assertIn(want, names)

    def test_default_bundle_carries_common_and_the_capability_catalog(self):
        _, objs, _, _ = dry_run()
        names = tarfile.open(fileobj=io.BytesIO(base64.b64decode(objs["ConfigMap"]["binaryData"]["scripts.tgz"]))).getnames()
        self.assertIn("scripts/common/cluster.sh", names)
        self.assertIn("compat/rocm.yaml", names)   # cluster_check_recipe reads it, as on SLURM
        self.assertIn("compat/rocm-10.0.yaml", names)   # and the releases it lists, each its own file

    def test_job_deadline_resolves_as_madengine(self):
        sys.path.insert(0, str(SUBMIT.parent))
        import submit
        self.assertEqual(submit.run_timeout({}), 7200)                      # madengine's default
        self.assertIsNone(submit.run_timeout({"timeout": -1}))              # the card asks for none
        self.assertEqual(submit.run_timeout({"timeout": 600}), 600)
        self.assertEqual(submit.run_timeout({"timeout": -1}, 900), 900)     # --timeout wins
        self.assertIsNone(submit.run_timeout({"timeout": 600}, 0))          # --timeout 0: none
        _, objs, _, _ = dry_run("--timeout", "1234")
        self.assertEqual(objs["Job"]["spec"]["activeDeadlineSeconds"], 1234)

    def test_a_card_without_a_gpu_count_takes_its_platforms(self):
        sys.path.insert(0, str(SUBMIT.parent))
        import submit
        self.assertEqual(submit.platform_gpus({}), 8)                               # default_platform
        self.assertEqual(submit.platform_gpus({"MAD_PLATFORM": "mi455x-helios-tray"}), 4)

    def test_a_run_held_in_one_scale_up_domain(self):
        spec = str(ROOT / "scripts/common/topology/specs/v2/helios_tp8_server.json")
        _, objs, pod, _ = dry_run("--env", f"MAD_TOPOLOGY={spec}", "--env", "MAD_K8S_DOMAIN_LABEL=example.com/rack",
                                  config={"k8s": {"gpu_count": 4}})
        term = pod["affinity"]["podAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"][0]
        self.assertEqual(term["topologyKey"], "example.com/rack")
        _, _, pod, _ = dry_run(config={"k8s": {"gpu_count": 4}})
        self.assertNotIn("podAffinity", pod.get("affinity") or {})

    def test_pod_hostnames_are_dns_labels(self):
        out, _, _, _ = dry_run()
        self.assertRegex(out["name"], r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
        self.assertLessEqual(len(out["name"]) + 2, 63)

    def test_pull_secret_defaults_as_madengine_and_can_be_cleared(self):
        _, _, pod, _ = dry_run()
        self.assertEqual(pod["imagePullSecrets"], [{"name": "dockerhub-rocm"}])
        _, _, pod, _ = dry_run(config={"k8s": {"secrets": {"image_pull_secret_names": ["mine"]}}})
        self.assertEqual(pod["imagePullSecrets"], [{"name": "mine"}])
        _, _, pod, _ = dry_run(config={"k8s": {"secrets": {"image_pull_secret_names": []}}})
        self.assertNotIn("imagePullSecrets", pod)


class TestSameAsMadengine(unittest.TestCase):
    """What madengine's Kubernetes path gives a card, standalone gives too
    (verify_k8s_path_equivalence.py compares the two in full)."""

    def test_sources_of_the_submit_environment(self):
        _, _, _, env = dry_run("--env", "BENCHMARK_ITR=3", config={"env_vars": {"TP_SIZE": "8"}})
        src = dict(p.split("=", 1) for p in env["MAD_ENV_SOURCES"].split(","))
        self.assertEqual(src["MODEL_NAME"], "card")
        self.assertEqual((src["TP_SIZE"], src["BENCHMARK_ITR"]), ("additional-context", "additional-context"))
        self.assertEqual((src["DOCKER_IMAGE_NAME"], src["LOG_PATH"]), ("madengine", "madengine"))

    def test_host_network_pods_keep_apart_across_runs(self):
        _, objs, pod, _ = dry_run(config={"k8s": {"host_network": True}})
        label = "madengine-slurm-multi-host-network"
        self.assertEqual(objs["Job"]["spec"]["template"]["metadata"]["labels"][label], "true")
        term = pod["affinity"]["podAntiAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"][0]
        self.assertEqual((term["labelSelector"]["matchLabels"], term["namespaceSelector"], term["topologyKey"]),
                         ({label: "true"}, {}, "kubernetes.io/hostname"))

    def _way4(self, hide_madengine):
        """The pod environment of the card with a layered config (MAD_CONFIG), with or without madengine."""
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ)
            if hide_madengine:
                Path(d, "madengine.py").write_text("raise ImportError('hidden by the test')\n")
                env["PYTHONPATH"] = os.pathsep.join([d] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
            cmd = [sys.executable, str(SUBMIT), "--card", "pyt_vllm_kimi-k3_mi300x_pp2xtp8_way4",
                   "--image", "img:t", "--dry-run", "--env", "BENCHMARK_ITR=3"]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        job = next(o for o in json.loads(r.stdout)["objects"] if o["kind"] == "Job")
        return {e["name"]: e["value"] for e in job["spec"]["template"]["spec"]["containers"][0]["env"]}

    def test_a_layered_config_card_resolves_without_madengine(self):
        env = self._way4(hide_madengine=True)
        src = dict(p.split("=", 1) for p in env["MAD_ENV_SOURCES"].split(","))
        self.assertIn("mad-config", src.values())                      # the workload file applied
        self.assertEqual(src["BENCHMARK_ITR"], "additional-context")

    def test_a_layered_config_card_resolves_as_madengine_does(self):
        try:
            import madengine.deployment.slurm_multi_env  # noqa: F401
        except ImportError:
            self.skipTest("madengine not importable (optional)")
        drop = ("MAD_K8S_JOB_ID", "MAD_K8S_NODE_PREFIX")              # per run
        mad, theirs = self._way4(True), self._way4(False)
        self.assertEqual({k: v for k, v in mad.items() if k not in drop},
                         {k: v for k, v in theirs.items() if k not in drop})


class TestVerdict(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(SUBMIT.parent))
        import submit
        self.verdict = submit.verdict

    def _check(self, text):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "perf.csv"
            if text is not None:
                p.write_text(text)
            return self.verdict(p)[0]

    def test_rules(self):
        self.assertTrue(self._check("model,status\nM,SUCCESS\nM,SUCCESS\n"))
        self.assertFalse(self._check("model,status\nM,SUCCESS\nM,FAILURE\n"))
        self.assertFalse(self._check("model,status\n"))
        self.assertFalse(self._check(None))


if __name__ == "__main__":
    unittest.main()


def _submit_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mad_k8s_submit", SUBMIT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeKube:
    ns = "ns"

    def __init__(self, job):
        self.job, self.calls = job, []

    def get(self, kind, name):
        self.calls.append(("get", kind, name))
        return self.job if kind == "job" else None

    def run(self, *args, **kw):
        self.calls.append(args)


class TestSameCardTwice(unittest.TestCase):
    """A second submit of the same card must not delete a run that is still going."""

    def test_a_running_job_is_not_replaced(self):
        S = _submit_module()
        kube = _FakeKube({"metadata": {"labels": {"app": "mad"}}, "status": {"active": 2}})
        with self.assertRaises(SystemExit) as e:
            S.refuse_if_running(kube, "mad-card")
        self.assertEqual(e.exception.code, 1)
        self.assertFalse([c for c in kube.calls if c and c[0] == "delete"])

    def test_a_finished_job_is_a_leftover(self):
        S = _submit_module()
        for cond in ("Complete", "Failed"):
            with self.subTest(cond=cond):
                kube = _FakeKube({"metadata": {"labels": {"app": "mad"}},
                                  "status": {"conditions": [{"type": cond, "status": "True"}]}})
                S.refuse_if_running(kube, "mad-card")      # returns: replace_ours may delete it

    def test_no_job_of_that_name(self):
        _submit_module().refuse_if_running(_FakeKube(None), "mad-card")

    def test_it_runs_before_anything_is_deleted(self):
        src = SUBMIT.read_text()
        self.assertLess(src.index("refuse_if_running(kube, built"), src.index("        replace_ours(kube, obj)"))


class TestCreateNotApply(unittest.TestCase):
    def test_objects_are_created_not_applied(self):
        # kubectl apply stores the whole object in an annotation capped at 256 KiB;
        # the ConfigMap carrying the scripts bundle is ~300 KB and is rejected.
        src = SUBMIT.read_text()
        self.assertNotIn('kube.run("apply"', src)
        self.assertIn('kube.run("create", "-f", "-"', src)
