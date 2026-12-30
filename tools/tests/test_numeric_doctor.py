"""GPU-free checks that tools/numeric-doctor is self-contained, public-clean and
visible to Claude Code, Cursor and Codex from the MAD root.

    python3 -m unittest discover -s tools/tests -p 'test_numeric_doctor.py'

Set NUMERIC_DOCTOR_DENYLIST to a file with one extra term per line (site names,
user handles) to scan for terms that cannot be listed in a public repo.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ND = REPO / "tools" / "numeric-doctor"
PACKAGE_SKILLS = ("debug-numeric", "validate-examples")        # folders under tools/numeric-doctor/skills (upstream's)
SKILLS = ("mad-debug-numeric", "mad-validate-examples")        # the names MAD exposes: links, frontmatter, AGENTS.md
PACKAGE_DIR = dict(zip(SKILLS, PACKAGE_SKILLS))
MANUAL_EXAMPLE = ND / "examples" / "training" / "qwen3_moe_gradient_nan_nohint"

PUBLIC_PATTERNS = {
    "evidence tag": re.compile(r"\[E\d+\]"),
    "personal TODO": re.compile(r"TODO\((?!agent\))[A-Za-z]+\)"),
    "personal path": re.compile(r"/(?:home|apps|users)/(?!user/|<|\$)[a-z][\w.-]*/"),
    "internal GitHub org": re.compile(r"github\.com[/:][\w.-]+-Internal\b", re.I),
    "Slurm partition": re.compile(r"(?:--partition[= ]|sbatch -p |srun -p )[a-z0-9]"),
    "Slurm node": re.compile(r"\s-w\s+[a-z0-9]+-[a-z0-9-]+"),
    "Slurm job id": re.compile(r"\b(?:jobs?|sbatch|probe(?: jobs?)?|job id)[ =:]+\d{6,}\b|^\|\s*\d{6,}\s"
                               r"|[,;]\s*\d{6}\)|\(\d{6}(?:\s*,\s*\d{6})+\)"),
    "cluster node": re.compile(r"(?<![\w.-])(?!x86-)[a-z]\d{2}-\d{2}(?![\w-])"),
}


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False)


def shipped_files() -> list:
    """Files under tools/numeric-doctor that a commit would include."""
    out = git("ls-files", "-co", "--exclude-standard", "--", "tools/numeric-doctor").stdout
    return [REPO / line for line in out.splitlines() if line]


def frontmatter(skill_md: Path) -> str:
    text = skill_md.read_text()
    match = re.match(r"---\n(.*?)\n---\n", text, re.S)
    return match.group(1) if match else ""


class PackageLayoutTest(unittest.TestCase):
    def test_package_root_holds_the_tools_the_skills_call(self) -> None:
        for rel in ("scripts/nd", "scripts/replay_nan_op.py", "scripts/op_nan_capture.py",
                    "scripts/compare_results.py", "scripts/gpu_check.py",
                    "scripts/env/profiles/local-docker.env", ".gitignore", "README.md"):
            self.assertTrue((ND / rel).is_file(), rel)
        for skill in PACKAGE_SKILLS:
            self.assertTrue((ND / "skills" / skill / "SKILL.md").is_file(), skill)

    def test_manual_example_and_expected_cards_are_present(self) -> None:
        for name in ("run.sh", "Dockerfile", "README.md", "capture.spec"):
            self.assertTrue((MANUAL_EXAMPLE / name).is_file(), name)
        self.assertTrue(list((ND / "validation" / "expected").glob("*.json")))

    def test_internal_only_material_is_not_shipped(self) -> None:
        self.assertFalse((ND / ".git").exists(), "nested .git")
        for rel in ("mad-numeric-doctor", "validation/answers", "saved_results", "bug_digger",
                    "patches", "docs", ".claude", "open_bugs.md", "TODO"):
            self.assertFalse((ND / rel).exists(), rel)

    def test_no_cache_or_local_settings_is_shipped(self) -> None:
        files = shipped_files()
        self.assertTrue(files, "nothing under tools/numeric-doctor would be committed")
        for path in files:
            self.assertNotIn("__pycache__", path.parts, path)
            self.assertNotEqual(path.name, "settings.local.json", path)


class ProfileTest(unittest.TestCase):
    def test_every_profile_loads_through_nd(self) -> None:
        profiles = sorted((ND / "scripts" / "env" / "profiles").glob("*.env"))
        names = {p.stem for p in profiles}
        self.assertTrue({"local-docker", "slurm-docker", "slurm-apptainer"} <= names, names)
        for profile in profiles:
            with tempfile.TemporaryDirectory() as art:
                made = subprocess.run(["bash", str(ND / "scripts" / "nd"), "profile", profile.stem,
                                       "--art", art], capture_output=True, text=True, check=False)
                self.assertEqual(made.returncode, 0, made.stderr)
                info = subprocess.run(["bash", str(ND / "scripts" / "nd"), "info"], capture_output=True,
                                      text=True, check=False, env={**os.environ, "ND_ENV": f"{art}/env.sh"})
                self.assertEqual(info.returncode, 0, info.stderr)
                sched = re.search(r"(?m)^SCHED=(\w+)", (ND / "scripts" / "env" / "profiles" /
                                                        profile.name).read_text()).group(1)
                self.assertIn(f"SCHED={sched} ", info.stdout, profile.name)

    def test_nd_art_and_nd_repo_stay_literal_in_any_quoting(self) -> None:
        lines = {"A1": "'AITER_JIT_DIR=$ND_ART/aiter_jit'", "A2": '"X=$ND_ART/x Y=${ND_REPO}/y"',
                 "A3": "$ND_ART/plain", "A4": '"H=$ND_ART_HOST/h"'}
        want = {"A1": "AITER_JIT_DIR=$ND_ART/aiter_jit", "A2": "X=$ND_ART/x Y=$ND_REPO/y",
                "A3": "$ND_ART/plain", "A4": "H=/art/h"}
        with tempfile.TemporaryDirectory() as d:
            env = Path(d) / "p.env"
            env.write_text("SCHED=local\nRUNTIME=native\nND_ART_HOST=/art\n"
                           + "".join(f"{k}={v}\n" for k, v in lines.items()))
            lib = ND / "scripts" / "env" / "lib.sh"
            out = subprocess.run(["bash", "-uc", f'source "{lib}"; ND_ENV="{env}" nd_load_profile >/dev/null; '
                                  'for k in A1 A2 A3 A4; do printf "%s=%s\\n" $k "${!k}"; done; '
                                  'echo "ND_ART=${ND_ART-unset}"'],
                                 capture_output=True, text=True, check=False)
        self.assertEqual(out.returncode, 0, out.stderr)
        got = dict(line.split("=", 1) for line in out.stdout.splitlines())
        self.assertEqual({k: got.get(k) for k in want}, want)
        self.assertEqual(got.get("ND_ART"), "unset")


class GpuSubsetTest(unittest.TestCase):
    """GPU_IDS: run on a subset of the host's GPUs (GPU 0 busy for another user). Logical ids
    0..n-1 then mean the listed devices in order, in nd run, nd submit and the jobs."""

    def setUp(self) -> None:
        self.art = tempfile.mkdtemp()
        subprocess.run(["bash", str(ND / "scripts" / "nd"), "profile", "local-docker",
                        "--art", self.art], capture_output=True, text=True, check=True)
        with open(f"{self.art}/env.sh", "a") as f:
            f.write("IMAGE=unused-by-these-tests\nGPU_IDS=1,2,3\n")
        self.env = {**os.environ, "ND_ENV": f"{self.art}/env.sh", "NGPUS": ""}

    def nd(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(ND / "scripts" / "nd"), *args], capture_output=True,
                              text=True, env=self.env, check=False)

    def test_info_names_the_devices_and_their_count(self) -> None:
        r = self.nd("info")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("GPU_IDS=1,2,3 (3 devices)", r.stdout)

    def test_a_logical_id_past_the_subset_is_refused(self) -> None:
        r = self.nd("run", "--gpus", "3", "--", "true")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("is not a device of this node (0..2)", r.stderr)

    def test_the_subset_becomes_the_visible_devices_for_every_run(self) -> None:
        lib = ND / "scripts" / "env" / "lib.sh"
        out = subprocess.run(["bash", "-c", f'source "{lib}"; GPU_IDS=1,2,3; '
                              'nd_build_env t 0 >/dev/null; printf "%s\\n" "${ND_RUN_ENV[@]}"'],
                             capture_output=True, text=True, env={**os.environ, "NGPUS": ""})
        self.assertIn("ROCR_VISIBLE_DEVICES=1,2,3", out.stdout, out.stderr)
        self.assertIn("HIP_VISIBLE_DEVICES=0", out.stdout, out.stderr)


class GpuMapTest(unittest.TestCase):
    """GPU_IDS counts in the runtime's (ROCR/HIP) order, which is not the PCI order rocm-smi and
    amd-smi number by (2026-12-08, MI350X host: ROCR 0 is the card amd-smi calls GPU 3). nd info
    prints the two side by side, and GPU_IDS also takes PCI addresses, so the card to leave out
    is named the way amd-smi shows it. A fake KFD topology stands in for /sys/class/kfd."""

    BUSES = (0x75, 0x05, 0xe5, 0x15)        # KFD node order = ROCR index 0..3

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        nodes = Path(tmp.name, "nodes")
        nodes.mkdir()
        (nodes / "0").mkdir()
        (nodes / "0" / "properties").write_text("simd_count 0\ngfx_target_version 0\ndomain 0\nlocation_id 0\n")
        for i, bus in enumerate(self.BUSES, start=1):
            (nodes / str(i)).mkdir()
            (nodes / str(i) / "properties").write_text(
                f"simd_count 304\ngfx_target_version 90500\ndomain 0\nlocation_id {bus << 8}\n")
        self.env = {**os.environ, "ND_KFD_NODES": str(nodes), "NGPUS": ""}
        self.lib = ND / "scripts" / "env" / "lib.sh"
        art = tempfile.mkdtemp()
        subprocess.run(["bash", str(ND / "scripts" / "nd"), "profile", "local-docker", "--art", art],
                       capture_output=True, text=True, check=True)
        self.profile = f"{art}/env.sh"

    def info(self, ids: str = "") -> subprocess.CompletedProcess:
        with open(self.profile, "a") as f:
            f.write("IMAGE=unused-by-these-tests\n")
        env = {**self.env, "ND_ENV": self.profile, **({"GPU_IDS": ids} if ids else {})}
        return subprocess.run(["bash", str(ND / "scripts" / "nd"), "info"], capture_output=True,
                              text=True, env=env, check=False)

    def run_env(self, ids: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", "-c", f'source "{self.lib}"; GPU_IDS={ids}; nd_build_env t 0 >/dev/null; '
                              'printf "%s\\n" "${ND_RUN_ENV[@]}"'], capture_output=True, text=True, env=self.env)

    def test_info_lists_each_rocr_index_with_its_pci_address(self) -> None:
        r = self.info()
        flat = re.sub(r"[ \t]+", " ", r.stdout)
        for idx, bus in enumerate(self.BUSES):
            self.assertIn(f"\n {idx} 0000:{bus:02x}:00.0", flat, r.stdout + r.stderr)
        self.assertIn("amd-smi", r.stdout, "the table must say its numbering is not amd-smi's")

    def test_info_marks_the_selected_cards(self) -> None:
        flat = re.sub(r"[ \t]+", " ", self.info("1,3").stdout)
        self.assertRegex(flat, r"\n 1 0000:05:00\.0 \*")
        self.assertRegex(flat, r"\n 0 0000:75:00\.0\n")

    def test_a_pci_address_selects_that_card(self) -> None:
        out = self.run_env("0000:05:00.0,0000:15:00.0")
        self.assertIn("ROCR_VISIBLE_DEVICES=1,3", out.stdout, out.stderr)

    def test_the_short_and_upper_case_spellings_work_and_mix_with_indexes(self) -> None:
        out = self.run_env("75:00.0,2,0000:15:00.0")
        self.assertIn("ROCR_VISIBLE_DEVICES=0,2,3", out.stdout, out.stderr)
        out = self.run_env("0000:E5:00.0")
        self.assertIn("ROCR_VISIBLE_DEVICES=2", out.stdout, out.stderr)

    def test_info_shows_what_a_pci_selection_resolved_to(self) -> None:
        r = self.info("0000:05:00.0,0000:15:00.0")
        self.assertIn("GPU_IDS=0000:05:00.0,0000:15:00.0 (2 devices) -> ROCR_VISIBLE_DEVICES=1,3", r.stdout, r.stderr)

    def test_an_address_that_is_not_a_gpu_of_this_node_is_refused(self) -> None:
        out = self.run_env("0000:ff:00.0")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("not a GPU of this node", out.stderr)

    def test_the_numbering_caveat_is_documented_where_a_user_and_the_agent_look(self) -> None:
        readme = (ND / "README.md").read_text()
        env_md = (ND / "skills" / "debug-numeric" / "reference" / "env.md").read_text()
        usage = subprocess.run(["bash", str(ND / "scripts" / "nd"), "help"], capture_output=True, text=True).stdout
        for name, text in (("README.md", readme), ("env.md", env_md), ("nd help", usage)):
            self.assertIn("GPU_IDS", text, name)
            self.assertIn("amd-smi", text, name)
        self.assertIn("PCI address", readme)

    def test_plain_indexes_pass_through_untouched(self) -> None:
        out = self.run_env("1,2,3")
        self.assertIn("ROCR_VISIBLE_DEVICES=1,2,3", out.stdout, out.stderr)


class NdWaitTest(unittest.TestCase):
    """nd submit --wait SEC and nd wait A B: the first wait rides the submit call, and several jobs share
    one wait call, so an agent does not re-read its whole context once per poll. Real jobs on the local
    scheduler and the native runtime (a stand-in venv): no GPU and no container."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        art, venv = Path(tmp.name, "art"), Path(tmp.name, "venv")
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "activate").write_text("")
        subprocess.run(["bash", str(ND / "scripts" / "nd"), "profile", "local-venv", "--art", str(art)],
                       capture_output=True, text=True, check=True)
        with open(art / "env.sh", "a") as f:
            f.write(f"VENV={venv}\n")
        self.env = {**os.environ, "ND_ENV": f"{art}/env.sh", "ND_WAIT_POLL": "1", "ND_CALL_BUDGET": "0",
                    "NGPUS": ""}

    def nd(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(ND / "scripts" / "nd"), *args], capture_output=True, text=True,
                              env=self.env, check=False, timeout=90)

    def submit(self, name: str, *extra: str) -> subprocess.CompletedProcess:
        return self.nd("submit", "--name", name, "--gpus", "0", *extra, "--",
                       str(ND / "scripts" / "jobs" / "exec.sh"), "--gpus", "0", "--", f"echo MARK_{name}")

    def test_submit_wait_returns_the_finished_job_in_one_call(self) -> None:
        r = self.submit("one", "--wait", "30")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertRegex(r.stdout, r"ND_JOB=local:\d+ LOG=")
        self.assertRegex(r.stdout, r"STATE=DONE")
        self.assertIn("MARK_one", r.stdout)

    def test_one_wait_covers_every_named_job(self) -> None:
        for name in ("a", "b"):
            self.assertEqual(self.submit(name).returncode, 0)
        r = self.nd("wait", "a", "b", "--max", "60")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("WAIT_ALL ended=2/2", r.stdout)
        for name in ("a", "b"):
            self.assertIn(f"== {name}", r.stdout)
            self.assertIn(f"MARK_{name}", r.stdout)

    def test_wait_without_a_name_says_it_takes_several(self) -> None:
        r = self.nd("wait")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("[NAME|ID ...]", r.stderr)

    def test_wait_rejects_an_unknown_option_instead_of_hanging(self) -> None:
        # `--timeout` is not an option (it is --max): read as a job name, the several-job wait polled
        # for a job that never exists and never returned. The call must fail at once, naming the option.
        r = subprocess.run(["bash", str(ND / "scripts" / "nd"), "wait", "a", "b", "--timeout", "540"],
                           capture_output=True, text=True, env=self.env, check=False, timeout=20)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--timeout", r.stderr)
        self.assertIn("--max", r.stderr)


class ReplayCheckLabelTest(unittest.TestCase):
    """The replay's "[wrong-value capsule: ... fails its X check again]" label names the check that scored the
    run. A twin / reference / bound capsule is scored by the value check (math_refs or the twin), so it reads
    "value"; a rerun capsule keeps "rerun" (replay_verdict.py parses that exact text)."""

    SRC = ND / "scripts" / "replay_nan_op.py"

    def helper(self):
        import ast
        tree = ast.parse(self.SRC.read_text())
        fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_verify_label"), None)
        self.assertIsNotNone(fn, "replay_nan_op.py has no _verify_label")
        ns: dict = {}
        exec(compile(ast.Module([fn], []), str(self.SRC), "exec"), ns)  # nosec B102 # a function of this repo's source
        return ns["_verify_label"]

    def test_kinds_map_to_the_check_that_scored(self) -> None:
        label = self.helper()
        self.assertEqual(label({"kind": "rerun"}), "rerun")
        for kind in ("twin", "reference", "bound", None):
            self.assertEqual(label({"kind": kind}), "value", kind)

    def test_the_three_label_sites_use_it(self) -> None:
        text = self.SRC.read_text()
        self.assertNotIn('% cap["verify"].get("kind")', text)
        self.assertNotIn('% verify.get("kind"))', text)
        self.assertGreaterEqual(text.count("_verify_label("), 4)  # the def and the three sites


class SkillTextTest(unittest.TestCase):
    """What the skill text may and may not say."""

    def test_no_skill_or_script_text_states_an_example_answer(self) -> None:
        # validate-examples' Blindness rule: an example card's answer stated outright is a leak. The kernel
        # file or solution a card names, and the exact change its fix lists, must not appear in the text an
        # agent reads (dated anecdotes may describe a run, not name the card's kernel).
        import json
        needles = {}
        for card in sorted((ND / "validation" / "expected").glob("*.json")):
            c = json.loads(card.read_text())
            kernel = (c.get("root_cause", {}).get("location") or {}).get("kernel") or ""
            for tok in re.findall(r"[\w.]+\.co\b|solution \d+", kernel):
                needles[tok] = card.name
            for ch in (c.get("fix") or {}).get("changes") or []:
                if re.search(r"=\d", str(ch)) or "@" in str(ch):
                    needles[str(ch)] = card.name
        self.assertTrue(needles, "no card needles found")
        hits = []
        for path in list((ND / "skills").rglob("*.md")) + list((ND / "scripts").rglob("*.py")) \
                + list((ND / "scripts").rglob("*.sh")):
            text = path.read_text(errors="ignore")
            for needle, card in needles.items():
                if needle in text:
                    hits.append(f"{path.relative_to(ND)} names {needle!r} ({card})")
        self.assertEqual(hits, [], "\n".join(hits))

    def test_the_gemm_case_does_not_send_a_tensile_co_to_llvm_objdump(self) -> None:
        # A Tensile .co is an offload bundle: llvm-objdump alone fails with "not a valid object file"
        # (2026-12-08 validation run); gpu_objects unbundles it and prints the per-kernel address range.
        text = (ND / "skills" / "debug-numeric" / "reference" / "step7-case-gemm.md").read_text()
        self.assertNotIn("`llvm-objdump` on the `.co`", text)
        self.assertIn("gpu_objects", text)


class WireCaptureHintTest(unittest.TestCase):
    """wire_capture.py apply/restore/status require --backup-dir. Every command line the docs and the
    locator print must carry it, or the agent runs a command that exits with a usage error."""

    def test_every_printed_or_documented_wire_capture_command_names_the_backup_dir(self) -> None:
        cmd = re.compile(r"wire_capture\.py\s+(apply|restore|status)\s+\S")
        bad = []
        for path in sorted(list((ND / "skills").rglob("*.md")) + list((ND / "scripts").rglob("*.py"))
                           + list((ND / "scripts").rglob("*.sh"))):
            lines = path.read_text(errors="ignore").splitlines()
            for i, line in enumerate(lines):
                if cmd.search(line) and "wire_capture.py" in line and "MARK" not in line:
                    window = " ".join(lines[i:i + 2])
                    if "--backup-dir" not in window:
                        bad.append(f"{path.relative_to(ND)}:{i + 1}: {line.strip()[:110]}")
        self.assertEqual(bad, [], "\n".join(bad))


class PublicContentTest(unittest.TestCase):
    def scan(self, patterns: dict) -> list:
        hits = []
        for path in shipped_files():
            if path.is_symlink() or not path.is_file():
                continue
            try:
                text = path.read_text()
            except UnicodeDecodeError:
                continue
            for label, pattern in patterns.items():
                for lineno, line in enumerate(text.splitlines(), 1):
                    if pattern.search(line):
                        hits.append(f"{path.relative_to(REPO)}:{lineno}: {label}: {line.strip()[:120]}")
        return hits

    def test_the_patterns_catch_what_slipped_through_before(self) -> None:
        # each sample once reached a shipped file (2026-12-18: a card's bare ids, a comment's node name)
        caught = {"Slurm job id": ["jobs 188242 / 188243", "(sbatch 188094)", "probe 187724",
                                   "the two-sided rule discards; 188116)", "(no hit in the window, 188184)",
                                   "(187688, 187710, 187724)", "job 190852 run"],
                  "cluster node": ["went on within seconds (2026-11-20, c15-18)."]}
        for label, samples in caught.items():
            for sample in samples:
                self.assertTrue(PUBLIC_PATTERNS[label].search(sample), f"{label} misses {sample!r}")
        for clean in ("replayed 0/186000.", "157/1000000 --clean 0/190000", "steps 1671, 39540, 183628 on",
                      "gfx950", "MI16x16x1", "e4m3-e5m2", "2026-12-18", "fp8-e4m3", "manual_seed(1234567)",
                      "ITERS (1000000), CAPSULE_MODE", "on x86-64 that truncation"):
            for label, pattern in PUBLIC_PATTERNS.items():
                self.assertFalse(pattern.search(clean), f"{label} flags {clean!r}")

    def test_no_internal_paths_tags_or_cluster_details(self) -> None:
        hits = self.scan(PUBLIC_PATTERNS)
        self.assertEqual(hits, [], "\n" + "\n".join(hits[:40]))

    def test_no_private_denylist_terms(self) -> None:
        denylist = os.environ.get("NUMERIC_DOCTOR_DENYLIST")
        if not denylist:
            self.skipTest("NUMERIC_DOCTOR_DENYLIST not set")
        terms = [t.strip() for t in Path(denylist).read_text().splitlines() if t.strip()]
        patterns = {t: re.compile(rf"(?<![a-z]){re.escape(t)}(?![a-z])", re.I) for t in terms}
        hits = self.scan(patterns)
        self.assertEqual(hits, [], "\n" + "\n".join(hits[:40]))


class GitTrackingTest(unittest.TestCase):
    def ignored(self, rel: str) -> bool:
        return git("check-ignore", "-q", rel).returncode == 0

    def test_capture_specs_and_env_profiles_are_tracked(self) -> None:
        for rel in ("examples/training/qwen3_moe_gradient_nan_nohint/capture.spec",
                    "scripts/env/profiles/local-docker.env", "scripts/env/lib.sh"):
            self.assertTrue((ND / rel).is_file(), f"{rel}: not shipped (ignored() is False for a missing path)")
            self.assertFalse(self.ignored(f"tools/numeric-doctor/{rel}"), rel)

    def test_no_package_file_is_ignored_by_a_rule_outside_the_package(self) -> None:
        out = git("ls-files", "-o", "-i", "--exclude-standard", "--", "tools/numeric-doctor").stdout
        files = [line for line in out.splitlines() if "__pycache__" not in line]
        if not files:
            return
        rules = subprocess.run(["git", "check-ignore", "-v", "--stdin"], cwd=REPO, input="\n".join(files),
                               capture_output=True, text=True).stdout
        ignored = [line for line in rules.splitlines() if not line.startswith("tools/numeric-doctor/")]
        self.assertEqual(ignored, [])

    def test_run_artifacts_are_ignored(self) -> None:
        self.assertTrue(self.ignored("tools/numeric-doctor/artifacts/2026-01-01-x/report.md"))


class PreflightTest(unittest.TestCase):
    def test_an_example_is_scanned_alone_not_the_whole_mad_repo(self) -> None:
        run = ND / "examples" / "training" / "qwen3_moe_gradient_nan_nohint" / "run.sh"
        self.assertTrue(run.is_file(), f"{run}: the preflight would scan a path that does not exist")
        out = subprocess.run([sys.executable, str(ND / "scripts" / "capture_preflight.py"), str(run)],
                             cwd=ND, capture_output=True, text=True, env={**os.environ, "ND_ENV": ""}).stdout
        self.assertIn(f"root={ND} ", out)
        self.assertIn("scope:    numeric-doctor checkout", out)
        self.assertNotIn("scripts/Primus", out)


class CheckRunScriptTest(unittest.TestCase):
    """scripts/check_run.sh: the four post-run checks without copy-paste placeholders."""

    script = ND / "scripts" / "check_run.sh"

    def run_check(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(self.script), *args], cwd=ND,
                              capture_output=True, text=True)

    def test_script_is_executable_and_parses(self) -> None:
        self.assertTrue(os.access(self.script, os.X_OK))
        self.assertEqual(subprocess.run(["bash", "-n", str(self.script)]).returncode, 0)

    def test_without_an_artifact_dir_it_prints_usage(self) -> None:
        r = self.run_check()
        self.assertEqual(r.returncode, 2)
        self.assertIn("usage", r.stderr.lower())

    def test_an_unknown_run_fails_and_says_where_it_looked(self) -> None:
        r = self.run_check("no-such-run-tag")
        self.assertEqual(r.returncode, 2)
        self.assertIn("no such artifact dir", r.stderr)

    def test_an_incomplete_run_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as d:          # no result.json, no report.md
            r = self.run_check(d)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("CHECK_RUN=FAIL", r.stdout)


class CompareVerdictTest(unittest.TestCase):
    """scripts/compare_results.py: a 5N native kernel verdict is not the same verdict as KERNEL_BUG.

    Upstream nan-doctor keeps them apart: NATIVE_KERNEL_BUG (kernel capsule) and KERNEL_BUG (op capsule)
    are different verdicts, and a difference is a card-stale or regression case to explain.
    """

    script = ND / "scripts" / "compare_results.py"

    def bug_verdict_row(self, verdict_a: str, verdict_b: str) -> dict:
        import json

        def card(verdict: str) -> dict:
            return {"schema": 1, "bug": {"verdict": verdict, "kernel": {"name": "k_softmax_sqrt"}}}

        with tempfile.TemporaryDirectory() as d:
            paths = []
            for name, verdict in (("a", verdict_a), ("b", verdict_b)):
                p = Path(d) / f"{name}.json"
                p.write_text(json.dumps(card(verdict)))
                paths.append(str(p))
            out = subprocess.run([sys.executable, str(self.script), *paths, "--json"],
                                 capture_output=True, text=True)
        rows = json.loads(out.stdout)["rows"]
        return next(r for r in rows if r["level"] == "bug" and r["field"] == "verdict")

    def test_native_kernel_bug_differs_from_kernel_bug(self) -> None:
        row = self.bug_verdict_row("KERNEL_BUG", "NATIVE_KERNEL_BUG")
        self.assertEqual(row["verdict"], "DIFFERENT")

    def test_verdict_family_is_opt_in_for_ab_scoring(self) -> None:
        cr = load_script("compare_results")
        self.assertEqual(cr.cmp_verdict("NATIVE_KERNEL_BUG", "KERNEL_BUG"), "DIFFERENT")
        self.assertEqual(cr.cmp_verdict("NATIVE_KERNEL_BUG", "KERNEL_BUG", family=True), "REFINED")
        self.assertEqual(cr.cmp_verdict("NATIVE_MATH", "FP32_OVERFLOW?", family=True), "REFINED")
        self.assertEqual(cr.cmp_verdict("NATIVE_MATH", "KERNEL_BUG", family=True), "DIFFERENT")
        self.assertEqual(cr.cmp_verdict(None, "KERNEL_BUG", family=True), "DIFFERENT")

    def test_identical_verdicts_are_the_same(self) -> None:
        row = self.bug_verdict_row("KERNEL_BUG", "KERNEL_BUG")
        self.assertEqual(row["verdict"], "SAME")


def load_script(name: str):
    """A package script as a module (scripts/ is not a package)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, ND / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CompareSpellingTest(unittest.TestCase):
    """compare_results.py judges what a run found, not how an agent spelled it."""

    cr = load_script("compare_results")

    def test_cpp_scope_separator_is_the_card_separator(self) -> None:
        verdict, _ = self.cr.cmp_set(["Solver.cpp:Solver.pickTiles"], ["Solver.cpp:Solver::pickTiles"])
        self.assertEqual(verdict, "SAME")

    def test_kernel_named_with_call_path_and_module_spelling_is_the_same_kernel(self) -> None:
        self.assertEqual(self.cr.cmp_kernel(
            "lib _C fused_reduce TwoShotReduce<cast=true>",
            "lib fusedreduce TwoShotReduce (narrowing cast) via lib.all_reduce.default"), "SAME")

    def test_another_kernel_is_still_different(self) -> None:
        self.assertEqual(self.cr.cmp_kernel("lib fusedreduce TwoShotReduce",
                                            "lib custom_ar cross_device_reduce_1stage"), "DIFFERENT")

    def test_one_kernel_symbol_in_prose_is_the_same_kernel(self) -> None:
        for a, b in (("torch triton_tem_fused_flex_attention_0", "triton_tem_fused_flex_attention_0"),
                     ("bag_kernels _bag_max_kernel",
                      "_bag_max_kernel (bag_kernels.py), compiled by Triton 3.9.0 for gfx950"),
                     ("pytorch coalesceValuesKernel", "at::native::apply::coalesceValuesKernel (ROCm branch)")):
            self.assertEqual(self.cr.cmp_kernel(a, b), "SAME", a)

    def test_a_shared_file_or_short_name_is_not_one_kernel(self) -> None:
        self.assertEqual(self.cr.cmp_kernel("_bag_max_kernel (Triton)", "_bag_sum_kernel in bag_kernels.py"),
                         "DIFFERENT")
        self.assertEqual(self.cr.cmp_kernel("aotriton flyc_attn_fwd", "AOTriton attn_fwd / bwd"), "DIFFERENT")

    def test_a_kernel_in_another_spelling_makes_op_and_shape_notes(self) -> None:
        run = {"bug": {"op": "aten.native_layer_norm", "geometry": "[100663296, 128] bf16",
                       "kernel": {"name": "pytorch vectorized_layer_norm_kernel"}}}
        card = {"kind": "expected", "bug": {"op": "aten::native_layer_norm (SpectralMLP.norm_in)",
                                            "geometry": "M=100663296 N=128 bf16",
                                            "kernel": {"name": "at::native::vectorized_layer_norm_kernel"}}}
        _, levels, _ = self.cr.compare(run, card)
        self.assertEqual(levels["bug"], "SAME")

    def test_one_gemm_problem_in_two_spellings_is_the_same_shape(self) -> None:
        self.assertEqual(self.cr.cmp_geometry("M896 N1280 K896 fp32 TN, compute c_xf32_r (TF32 emulation)",
                                              "M896_N1280_K896_TN_lda896_ldb896_ldd896"), "SAME")
        self.assertEqual(self.cr.cmp_geometry("M=896 N=1280 K=896 TN", "M896_N1280_K896_NT_lda896"), "DIFFERENT")
        self.assertEqual(self.cr.cmp_geometry("M896 N1280 K1024", "M896_N1280_K896_TN"), "DIFFERENT")

    def test_one_setting_labelled_library_env_or_config_change_is_one_fix(self) -> None:
        row = "tunableop:ScaledGemmTunableOp_Float8_e5m2_Float8_e4m3fn_BFloat16_TN=Default"
        card = {"kind": "expected", "fix": {"status": "WORKAROUND", "kind": "config_change", "changes": [row]}}
        run = {"fix": {"status": "WORKAROUND", "kind": "library_env", "changes": [row]}}
        self.assertEqual(self.cr.compare(run, card)[1]["fix"], "REFINED")
        run["fix"].update(kind="source_patch", changes=["route.py:_scaled_mm"])
        self.assertEqual(self.cr.compare(run, card)[1]["fix"], "DIFFERENT")

    def test_an_alternative_named_with_a_shorter_path_is_the_alternative(self) -> None:
        card = {"kind": "expected", "fix": {"status": "WORKAROUND", "kind": "compiler_override",
                                            "changes": ["inductor:sqrt=libdevice.sqrt"],
                                            "alternatives": ["triton/backends/amd/compiler.py:HIPBackend.make_llir"]}}
        run = {"fix": {"status": "FIX", "kind": "source_patch", "changes": ["compiler.py:HIPBackend.make_llir"]}}
        self.assertEqual(self.cr.compare(run, card)[1]["fix"], "REFINED")

    def test_a_commented_change_is_the_same_change(self) -> None:
        verdict, _ = self.cr.cmp_set(["train.py:Attention.forward"],
                                     ["train.py:Attention.forward (varlen path: pad each row)"])
        self.assertEqual(verdict, "SAME")

    def test_a_leading_underscore_on_a_function_name_is_spelling(self) -> None:
        verdict, _ = self.cr.cmp_set(["KernelWriter.py:KernelWriter._makeSubIterSchedule"],
                                     ["KernelWriter.py:KernelWriter.makeSubIterSchedule"])
        self.assertEqual(verdict, "SAME")

    def test_another_function_of_the_same_file_is_still_different(self) -> None:
        verdict, _ = self.cr.cmp_set(["KernelWriter.py:KernelWriter._makeSubIterSchedule"],
                                     ["KernelWriter.py:KernelWriter.makeSchedule"])
        self.assertEqual(verdict, "DIFFERENT")


class LedgerTest(unittest.TestCase):
    """scripts/ledger.py: the status line, the time table and the skill version on a single-host run."""

    script = ND / "scripts" / "ledger.py"

    def ledger(self, d: str, body: str) -> str:
        path = os.path.join(d, "ledger.md")
        Path(path).write_text(body)
        return path

    def run_ledger(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(self.script), *args], capture_output=True, text=True)

    def test_status_names_the_recommended_fix_not_the_first_id(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as d:
            path = self.ledger(d, "\n".join((
                "2026-11-28 01:00:00  step8[G1]  start",
                "2026-11-28 01:01:00  step8[G1]  FIX=T1 targeted-workaround validated (recommended)",
                "2026-11-28 01:02:00  step8[G1]  FIX=R1 real-fix checked-by-equivalence; FIX=B1 broad validated",
                "2026-11-28 01:03:00  step8[G1]  FIX=B2 broad-workaround FAILED (model still NaN)", "")))
            self.run_ledger(path, "status")
            fix = json.loads(Path(d, "status.json").read_text())["fix"]
        self.assertEqual(fix["recommended"], "T1")
        self.assertEqual(fix["kind"], "WORKAROUND")       # R1 was never validated
        self.assertEqual([f["id"] for f in fix["fixes"]], ["T1", "R1", "B1", "B2"])

    def test_unmeasured_queue_and_compute_are_not_zero(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = self.ledger(d, "2026-11-28 01:00:00  step4  start\n2026-11-28 01:05:00  step4  end  total=5m00s"
                                  "  queue=n/a  compute=n/a  waiting-user=0m00s  other=5m00s  jobs=1\n")
            table = self.run_ledger(path, "table").stdout
        self.assertIn("| step4 | 1 | 5m00s | n/a | n/a | 0m00s | 5m00s |", table)

    def test_a_run_summary_note_beside_group_visits_is_not_a_warning(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = self.ledger(d, "2026-11-28 01:00:00  step7[G1]  start\n")
            r = self.run_ledger(path, "note", "step7", "ROOT_CAUSE=VALID x")
        self.assertNotIn("WARNING", r.stderr)

    def test_step1_records_the_skill_commit_once(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ledger.md")
            self.run_ledger(path, "start", "step1")
            self.run_ledger(path, "start", "step1")
            self.assertEqual(Path(path).read_text().count("SKILL_COMMIT="), 1)

    def status_json(self, d: str, body: str) -> dict:
        import json

        self.run_ledger(self.ledger(d, body), "status")
        return json.loads(Path(d, "status.json").read_text())

    def test_a_note_that_starts_with_skipped_does_not_close_the_step(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            st = self.status_json(d, "2026-11-28 01:00:00  step4  start\n"
                                     "2026-11-28 01:01:00  step4  skipped the sweep: no spare node\n")
        self.assertEqual(st["steps"], [])

    def test_a_skip_line_still_closes_the_step_with_its_reason(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            st = self.status_json(d, "2026-11-28 01:00:00  step2  skipped  folded into step 4\n")
        self.assertEqual(st["steps"], [{"step": "step2", "skipped": "folded into step 4"}])

    def test_starting_a_later_step_of_a_group_ends_the_earlier_open_one(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = self.ledger(d, "2026-11-28 01:00:00  step5b[G1]  start\n")
            r = self.run_ledger(path, "start", "step6[G1]")
            text = Path(path).read_text()
        self.assertIn("step5b[G1] was still open -- ended by the start of step6[G1]", r.stderr)
        self.assertRegex(text, r"(?m)^\S+ \S+  step5b\[G1\]  end ")


class ResultCardTest(unittest.TestCase):
    rc = load_script("result_card")

    def test_an_unquoted_signal_keeps_its_words(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            Path(d, "ledger.md").write_text(
                "2026-11-28 01:00:00  step1  NAN_SIGNAL=Loss is not finite; PRIORS=none (given)\n")
            self.assertEqual(self.rc.facts(d)["nan_signal"], "Loss is not finite")

    def test_the_capture_jobs_own_signal_beats_the_ledger_line(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            Path(d, "ledger.md").write_text("2026-12-05 01:00:00  step4  NAN_SIGNAL=Gradient (shortened)\n")
            Path(d, "capture.submit").write_text(
                "NAN_SIGNAL=Gradient\\ norm\\ is\\ not\\ finite\\|Loss\\ is\\ not\\ finite\n")
            self.assertEqual(self.rc.facts(d)["nan_signal"], "Gradient norm is not finite|Loss is not finite")

    def test_without_a_capture_submit_the_ledger_line_still_gives_the_signal(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            Path(d, "ledger.md").write_text(
                "2026-12-05 01:00:00  step4  NAN_SIGNAL=Gradient norm is not finite|Loss is not finite (given)\n")
            self.assertEqual(self.rc.facts(d)["nan_signal"], "Gradient norm is not finite|Loss is not finite")


class EscalateTest(unittest.TestCase):
    """result_card.py escalate: did root-causing and fixing stop short? Exit 1 = re-run steps 7-8 at a
    higher effort; the checks need no knowledge of the answer."""

    def run_card(self, mutate=None, ledger: str = "VALIDATE_RESULT=PASS as shipped",
                 raw_ledger: str = None) -> subprocess.CompletedProcess:
        """`ledger` is the step-8 line's text; None writes no ledger.md at all."""
        import json

        card = json.loads((ND / "validation" / "expected" / "deepseek_mla_decode_wrong.json").read_text())
        if mutate:
            mutate(card)
        with tempfile.TemporaryDirectory() as d:
            Path(d, "result.json").write_text(json.dumps(card))
            if raw_ledger is not None:
                Path(d, "ledger.md").write_text(raw_ledger)
            elif ledger is not None:
                Path(d, "ledger.md").write_text(f"2026-12-07 01:00:00  step8[G1]  {ledger}\n")
            return subprocess.run([sys.executable, str(ND / "scripts" / "result_card.py"), "escalate", d],
                                  capture_output=True, text=True)

    def test_a_complete_validated_card_needs_no_escalation(self) -> None:
        r = self.run_card()
        self.assertEqual((r.returncode, r.stdout.count("ESCALATE=no")), (0, 1), r.stdout + r.stderr)

    def test_a_root_cause_without_a_mechanism_escalates(self) -> None:
        r = self.run_card(lambda c: c["root_cause"].update(mechanism=""))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("ESCALATE: root cause FOUND without a mechanism", r.stdout)
        self.assertIn("ESCALATE=yes", r.stdout)

    def test_no_fix_for_a_found_root_cause_escalates(self) -> None:
        r = self.run_card(lambda c: c["fix"].update(status="NO_FIX"))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("fix.status=NO_FIX with a root cause found", r.stdout)

    def test_a_shipped_fix_whose_validation_failed_escalates(self) -> None:
        r = self.run_card(ledger="VALIDATE_RESULT=FAIL as shipped")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("last VALIDATE_RESULT=FAIL (not PASS)", r.stdout)

    def test_a_shipped_fix_never_run_as_shipped_escalates(self) -> None:
        r = self.run_card(ledger="note nothing was validated")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("no VALIDATE_RESULT in the ledger", r.stdout)

    def test_the_toolbox_route_validated_by_its_own_scripts_is_a_check(self) -> None:
        """No step visits and no per-group tags in the ledger (toolbox.md): both counts are what it owes."""
        line = "2026-12-23 01:00:00  fix  patched kernel right on 3 seeds\n"
        r = self.run_card(raw_ledger=line)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("CHECK: no VALIDATE_RESULT line (the toolbox route)", r.stdout)
        for gap in ("reproducer", "model"):
            r = self.run_card(lambda c: c["fix"]["validated"].update({gap: "-"}), raw_ledger=line)
            self.assertEqual(r.returncode, 1, gap + r.stdout + r.stderr)
        r = self.run_card(raw_ledger="2026-12-23 01:00:00  step8  start\n" + line)      # the ladder
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    def test_a_missing_ledger_is_a_check_not_an_escalation(self) -> None:
        r = self.run_card(ledger=None)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("CHECK: no ledger.md", r.stdout)

    def test_turning_root_causing_off_is_a_check_not_an_escalation(self) -> None:
        r = self.run_card(lambda c: c["root_cause"].update(status="SKIPPED"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("CHECK: root-causing was turned off", r.stdout)


class SkillDiscoveryTest(unittest.TestCase):
    def test_claude_and_cursor_read_the_package_skills_from_the_repo_root(self) -> None:
        for skill in SKILLS:
            link = REPO / ".claude" / "skills" / skill
            self.assertTrue(link.is_symlink(), link)
            self.assertEqual(link.resolve(), (ND / "skills" / PACKAGE_DIR[skill]).resolve())

    def test_codex_links_point_back_to_claude_skills(self) -> None:
        for skill in SKILLS:
            link = REPO / ".agents" / "skills" / skill
            self.assertTrue(link.is_symlink(), link)
            self.assertEqual(os.readlink(link), f"../../.claude/skills/{skill}")

    def test_the_unprefixed_names_are_not_left_as_entry_points(self) -> None:
        for old in PACKAGE_SKILLS:
            for tree in (".claude", ".agents"):
                self.assertFalse(os.path.lexists(REPO / tree / "skills" / old), f"{tree}/skills/{old}")

    def test_skill_descriptions_answer_to_numeric_doctor(self) -> None:
        for skill in SKILLS:
            fm = frontmatter(ND / "skills" / PACKAGE_DIR[skill] / "SKILL.md")
            self.assertRegex(fm, rf"(?m)^name: {skill}$")
            self.assertIn("numeric doctor", fm.lower(), skill)

    def test_debug_skill_step0_finds_the_package_root_through_the_symlink(self) -> None:
        text = (ND / "skills" / "debug-numeric" / "SKILL.md").read_text()
        block = re.search(r"```bash\n(S=<SKILL_DIR>.*?\ndone\n)", text, re.S)
        self.assertIsNotNone(block, "step 0 root-resolution block")
        script = block.group(1).replace("<SKILL_DIR>", ".claude/skills/mad-debug-numeric") + 'echo "$R"\n'
        env = {k: v for k, v in os.environ.items() if k != "NUMERIC_DOCTOR_ROOT"}
        out = subprocess.run(["bash", "-c", script], cwd=REPO, env=env, capture_output=True,
                             text=True, check=True)
        self.assertEqual(out.stdout.strip(), str(ND.resolve()))

    def test_debug_skill_installed_alone_finds_the_tools_from_a_checkout(self) -> None:
        # A catalog install holds only the skill folder, so step 0 must find the tools
        # from the session's directory (the MAD root) or from NUMERIC_DOCTOR_ROOT, and
        # report NONE (to stop and ask) when it can find neither.
        import shutil

        text = (ND / "skills" / "debug-numeric" / "SKILL.md").read_text()
        block = re.search(r"```bash\n(S=<SKILL_DIR>.*?\ndone\n)", text, re.S).group(1)
        base_env = {k: v for k, v in os.environ.items() if k != "NUMERIC_DOCTOR_ROOT"}

        def resolve(cwd: Path, skill_dir: Path, **extra: str) -> str:
            script = block.replace("<SKILL_DIR>", str(skill_dir)) + 'echo "$R"\n'
            out = subprocess.run(["bash", "-c", script], cwd=cwd, env={**base_env, **extra},
                                 capture_output=True, text=True, check=True)
            return out.stdout.strip()

        with tempfile.TemporaryDirectory() as tmp:
            installed = Path(tmp) / "skills" / "mad-numeric-doctor"
            shutil.copytree(ND / "skills" / "debug-numeric", installed)
            elsewhere = Path(tmp) / "elsewhere"
            elsewhere.mkdir()
            self.assertEqual(resolve(REPO, installed), str(ND.resolve()), "session at the MAD root")
            in_git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--is-inside-work-tree"],
                                    capture_output=True, check=False).returncode == 0
            if in_git:  # the git top level is how step 0 finds the root from a subdirectory
                self.assertEqual(resolve(REPO / "tools", installed), str(ND.resolve()),
                                 "session inside the checkout")
            self.assertEqual(resolve(elsewhere, installed), "", "no checkout: NONE")
            self.assertEqual(resolve(elsewhere, installed, NUMERIC_DOCTOR_ROOT=str(ND)), str(ND.resolve()),
                             "override variable")

    def test_validate_skill_finds_the_package_root_through_the_symlink(self) -> None:
        out = subprocess.run(["bash", "-c", "cd -P .claude/skills/mad-validate-examples/../.. && pwd -P"],
                             cwd=REPO, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), str(ND.resolve()))


class SkillValidatorTest(unittest.TestCase):
    def load_validator(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("pyyaml not installed")
        sys.path.insert(0, str(REPO / "tools" / "validation"))
        self.addCleanup(sys.path.remove, str(REPO / "tools" / "validation"))
        import skill_validator
        return skill_validator

    def test_accepts_a_skill_symlinked_from_a_tool_directory(self) -> None:
        skill_validator = self.load_validator()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "tools" / "demo" / "skills" / "demo-skill"
            real.mkdir(parents=True)
            (real / "SKILL.md").write_text("---\nname: demo-skill\ndescription: Demo.\n---\nBody\n")
            (root / ".claude" / "skills").mkdir(parents=True)
            (root / ".agents" / "skills").mkdir(parents=True)
            os.symlink("../../tools/demo/skills/demo-skill", root / ".claude" / "skills" / "demo-skill")
            os.symlink("../../.claude/skills/demo-skill", root / ".agents" / "skills" / "demo-skill")
            validator = skill_validator.SkillValidator(repo_root=str(root))
            validator.validate()
            self.assertEqual(validator.errors, [])

    def test_repo_skills_pass_the_validator(self) -> None:
        skill_validator = self.load_validator()
        validator = skill_validator.SkillValidator()
        validator.validate()
        self.assertEqual(validator.errors, [])


class CatalogReadinessTest(unittest.TestCase):
    """What amd/skills asks of a federated skill folder (docs/skill-requirements.md):
    SKILL.md limits, skill-card.md and evals/evals.json beside it, and no unscoped Bash."""

    def test_skill_md_limits(self) -> None:
        for skill in SKILLS:
            path = ND / "skills" / PACKAGE_DIR[skill] / "SKILL.md"
            fm = frontmatter(path)
            desc = re.search(r"^description: (.*)$", fm, re.M)
            self.assertTrue(desc and desc.group(1).strip(), skill)
            self.assertLessEqual(len(desc.group(1)), 1024, skill)
            self.assertNotRegex(skill, r"anthropic|claude")
            self.assertLessEqual(len(path.read_text().splitlines()), 500, skill)

    def test_skill_card_has_three_filled_sections(self) -> None:
        for skill in SKILLS:
            card = (ND / "skills" / PACKAGE_DIR[skill] / "skill-card.md").read_text()
            for section in ("Description", "Owner", "License"):
                body = re.search(rf"^## {section}\n\n(.+?)(?=\n## |\Z)", card, re.S | re.M)
                self.assertTrue(body and body.group(1).strip(), f"{skill}: {section}")

    def test_evals_meet_the_minimums_and_ids_are_unique(self) -> None:
        import json

        seen = set()
        for skill in SKILLS:
            evals = json.loads((ND / "skills" / PACKAGE_DIR[skill] / "evals" / "evals.json").read_text())["evaluations"]
            yes = [e for e in evals if e["skill_should_trigger"] is True]
            no = [e for e in evals if e["skill_should_trigger"] is False]
            self.assertGreaterEqual(len(yes), 3, skill)
            self.assertGreaterEqual(len(no), 2, skill)
            self.assertTrue(any(e.get("expected_behavior") or e.get("unexpected_behavior") for e in yes), skill)
            for e in no:
                # amd/skills: a `false` evaluation carries only an id and a prompt
                self.assertLessEqual(set(e), {"id", "prompt", "skill_should_trigger"}, e["id"])
            for e in evals:
                self.assertNotIn(e["id"], seen, e["id"])
                seen.add(e["id"])

    def test_each_skill_ships_a_linux_only_machine_file(self) -> None:
        for skill in SKILLS:
            machine = (ND / "skills" / PACKAGE_DIR[skill] / "evals" / "machine.yml").read_text()
            self.assertEqual(machine.split(), ["os:", "[Linux]"], skill)

    def test_a_skill_folder_does_not_reach_its_sibling_by_a_relative_path(self) -> None:
        # the catalog renames each folder to its `as:` name, so `../debug-numeric` would point nowhere
        for skill in SKILLS:
            self.assertNotIn("../", frontmatter(ND / "skills" / PACKAGE_DIR[skill] / "SKILL.md"), skill)

    def test_validate_examples_finds_the_tools_or_says_none(self) -> None:
        """Step 0's root lookup: a skill installed on its own (no tools beside it) asks instead of guessing."""
        text = (ND / "skills" / PACKAGE_DIR["mad-validate-examples"] / "SKILL.md").read_text()
        block = re.search(r"```bash\n(S=<SKILL_DIR>.*?exit 2)\n", text, re.S)
        self.assertTrue(block, "step 0's root lookup")
        with tempfile.TemporaryDirectory() as d:
            skill = Path(d, "catalog", "skills", "mad-validate-examples")
            skill.mkdir(parents=True)
            script = block.group(1).replace("<SKILL_DIR>", str(skill))
            env = {k: v for k, v in os.environ.items() if k != "NUMERIC_DOCTOR_ROOT"}
            alone = subprocess.run(["bash", "-c", script], cwd=d, env=env, capture_output=True, text=True)
            self.assertEqual((alone.returncode, alone.stdout.strip()), (2, "REPO_ROOT=NONE"))
            env["NUMERIC_DOCTOR_ROOT"] = str(ND)
            given = subprocess.run(["bash", "-c", script], cwd=d, env=env, capture_output=True, text=True)
            self.assertEqual((given.returncode, given.stdout.strip()), (0, f"REPO_ROOT={ND.resolve()}"))
            env.pop("NUMERIC_DOCTOR_ROOT")
            in_package = subprocess.run(["bash", "-c", script], cwd=ND, env=env, capture_output=True, text=True)
            self.assertIn(f"REPO_ROOT={ND.resolve()}", in_package.stdout)

    def test_allowed_tools_write_and_edit_are_scoped_and_bash_is_not(self) -> None:
        # Bash stays unscoped: a live Claude Code session showed that a Bash pattern
        # allowlist blocks the skill's own shell gate (variables, $(...)), while the
        # unscoped tool runs it without a prompt. Write and Edit are limited to artifacts.
        for skill in SKILLS:
            tools = re.search(r"^allowed-tools: (.*)$", frontmatter(ND / "skills" / PACKAGE_DIR[skill] / "SKILL.md"), re.M)
            self.assertTrue(tools, skill)
            entries = tools.group(1).split()
            self.assertIn("Bash", entries, skill)
            for name in ("Write", "Edit"):
                scoped = [e for e in entries if e.startswith(f"{name}(")]
                self.assertTrue(scoped, f"{skill}: {name} is not scoped")
                self.assertNotIn(name, entries, f"{skill}: bare {name}")


class DocsTest(unittest.TestCase):
    def test_readme_paths_exist(self) -> None:
        text = (ND / "README.md").read_text()
        paths = set(re.findall(r"tools/numeric-doctor/[\w./-]*[\w/]", text))
        self.assertTrue(paths, "README names no tools/numeric-doctor paths")
        for rel in sorted(paths):
            if "/artifacts" in rel:
                continue
            self.assertTrue((REPO / rel).exists(), rel)

    def test_readme_gives_the_manual_prompts(self) -> None:
        text = (ND / "README.md").read_text().lower()
        self.assertIn("validate numeric doctor", text)
        self.assertIn("debug tools/numeric-doctor/examples/training/qwen3_moe_gradient_nan_nohint "
                      "with numeric doctor", text)
        self.assertIn("validate mad-numeric-doctor", text)
        self.assertIn("cd mad/tools/numeric-doctor", text)

    def test_slash_commands_use_the_mad_prefixed_names(self) -> None:
        for doc in (REPO / ".claude" / "README.md", ND / "README.md", ND / "skills" / "debug-numeric" / "SKILL.md"):
            text = doc.read_text()
            for old in PACKAGE_SKILLS:
                self.assertNotRegex(text, rf"(?<![\w/.-])[/$]{old}\b", f"{doc.relative_to(REPO)}: /{old}")
        self.assertIn("`/mad-debug-numeric <script>`", (REPO / ".claude" / "README.md").read_text())
        self.assertIn("`/mad-debug-numeric <script>`", (ND / "README.md").read_text())
        self.assertIn("`/mad-debug-numeric <script>`", (REPO / "AGENTS.md").read_text())

    def test_docs_say_why_the_folders_and_the_skill_names_differ(self) -> None:
        # a later upstream sync must keep the two `name:` lines and the folder names apart
        dev = (ND / "README.md").read_text().split("## Development", 1)[1]
        for needle in ("mad-debug-numeric", "mad-validate-examples", "`name:`", "PACKAGE_SKILLS"):
            self.assertIn(needle, dev, needle)
        for doc in (REPO / "AGENTS.md", REPO / ".claude" / "README.md"):
            self.assertIn("skills/debug-numeric", doc.read_text(), doc.name)

    def test_agents_md_lists_the_skills(self) -> None:
        text = (REPO / "AGENTS.md").read_text()
        for skill in SKILLS:
            self.assertTrue(f"`{skill}`" in text, f"AGENTS.md does not list `{skill}`")

    def test_codeowners_names_an_owner_for_the_tool(self) -> None:
        text = (REPO / ".github" / "CODEOWNERS").read_text()
        self.assertRegex(text, r"(?m)^/tools/numeric-doctor/\s+@\S+")


class AiterFixValidateTest(unittest.TestCase):
    """aiter_fix_validate.sh: a fix arm passes only with 0 hits in every one of its runs. ROUNDS=N runs each
    arm N fresh times and sums the hits, so an arm's full count is N x ITERS; fewer is TRUNCATED.
    The replay and the overlay build are stubs: no GPU, no aiter."""

    STUB_REPLAY = (
        "import os, sys\n"
        "a = sys.argv\n"
        "iters = int(a[a.index('--iters') + 1])\n"
        "g = int(os.environ['HIP_VISIBLE_DEVICES'])\n"
        "if g == 0:\n"
        "    hits, n = int(os.environ['STOCK_HITS']), iters\n"
        "else:\n"
        "    hits, n = int(os.environ.get('FIX_HITS', '0')), int(os.environ.get('FIX_N') or iters)\n"
        "    print('hipModuleLoad: %s/overlay_fixed/x.co' % os.environ['OUT'])\n"
        "print('non-finite on %d/%d launches' % (hits, n))\n")

    def run_validate(self, **env: str) -> str:
        with tempfile.TemporaryDirectory() as d:
            scripts = Path(d, "scripts")
            scripts.mkdir()
            (scripts / "aiter_fix_validate.sh").write_text((ND / "scripts" / "aiter_fix_validate.sh").read_text())
            (scripts / "aiter_overlay.sh").write_text("echo true\n")
            (scripts / "replay_nan_op.py").write_text(self.STUB_REPLAY)
            out = Path(d, "out")
            r = subprocess.run(["bash", str(scripts / "aiter_fix_validate.sh"), "cap.pt", "gfx950/mla/x.co",
                                "fixed=patched.co"], capture_output=True, text=True,
                               env={**os.environ, "PYTHONPATH": str(scripts), "OUT": str(out),
                                    "ITERS": "10", "STOCK_HITS": "5", **env})
            return r.stdout + r.stderr

    def test_a_fix_arm_with_no_hits_passes(self) -> None:
        text = self.run_validate()
        self.assertIn("FIX_VALIDATE=PASS", text)

    def test_two_rounds_sum_their_hits_and_their_runs(self) -> None:
        text = self.run_validate(ROUNDS="2")
        self.assertIn("VALIDATE stock: 10/20", text)
        self.assertIn("VALIDATE fixed: 0/20", text)
        self.assertNotIn("TRUNCATED", text)
        self.assertIn("FIX_VALIDATE=PASS", text)

    def test_an_arm_stopped_early_is_truncated_not_a_pass(self) -> None:
        text = self.run_validate(FIX_N="4")
        self.assertIn("fixed TRUNCATED: 4 of 10 runs", text)
        self.assertIn("FIX_VALIDATE=FAIL", text)

    def test_an_arm_that_finished_half_its_rounds_is_truncated(self) -> None:
        text = self.run_validate(ROUNDS="2", FIX_N="5")
        self.assertIn("fixed TRUNCATED: 10 of 20 runs", text)
        self.assertIn("FIX_VALIDATE=FAIL", text)

    def test_a_fix_arm_that_still_hits_fails(self) -> None:
        text = self.run_validate(FIX_HITS="1")
        self.assertIn("FIX_VALIDATE=FAIL", text)


class ExampleSetTest(unittest.TestCase):
    """The examples Numeric Doctor ships are the ones upstream ships, each with its expected card."""

    @staticmethod
    def examples() -> list:
        return sorted(p.parent.relative_to(ND / "examples").as_posix() for p in (ND / "examples").glob("*/*/run.sh"))

    def test_the_public_examples_are_the_upstream_pair_and_one_convergence_case(self) -> None:
        self.assertEqual(self.examples(), ["inference/deepseek_mla_decode_wrong",
                                           "training/qwen3_moe_gradient_nan_nohint",
                                           "training/rom_autoencoder_convergence"])

    def test_every_example_has_one_expected_card_and_a_row_in_its_index(self) -> None:
        names = {e.split("/")[1]: e.split("/")[0] for e in self.examples()}
        cards = {p.stem for p in (ND / "validation" / "expected").glob("*.json")}
        self.assertEqual(cards, set(names), "an expected card per example, and no card without one")
        for name, category in names.items():
            index = (ND / "examples" / category / "README.md").read_text()
            self.assertIn(f"[`{name}/`]({name}/)", index, f"{category}/README.md has no row for {name}")

    def test_docs_name_only_examples_that_exist(self) -> None:
        known = {e.split("/")[1] for e in self.examples()}
        texts = [p for p in shipped_files() if p.is_file() and not p.is_symlink()
                 and p.suffix in {".md", ".json", ".py", ".sh", ".spec", ".env", ".txt"}]
        texts += [REPO / "AGENTS.md", REPO / ".claude" / "README.md"]
        stale = {}
        for path in texts:
            for name in re.findall(r"examples/(?:training|inference)/([a-z][a-z0-9_]+)", path.read_text(errors="ignore")):
                if name not in known:
                    stale.setdefault(name, path.relative_to(REPO).as_posix())
        self.assertEqual(stale, {}, "paths to examples the package does not ship")


class SkillReferenceTest(unittest.TestCase):
    """debug-numeric reads one reference file per step and per case: the skill text may not name a file that
    is not shipped, and no shipped file may be one nothing names."""

    skill = ND / "skills" / "debug-numeric"
    ref = skill / "reference"
    MENTION = re.compile(r"\b((?:step\d[\w-]*|env[\w-]*|overview|contention-replay)\.md)\b")

    def skill_text(self) -> dict:
        return {p: p.read_text(errors="ignore") for p in [self.skill / "SKILL.md", *self.ref.glob("*.md")]}

    def test_every_reference_the_skill_text_names_exists(self) -> None:
        missing = sorted({n for text in self.skill_text().values() for n in self.MENTION.findall(text)
                          if not (self.ref / n).is_file()})
        self.assertEqual(missing, [], "named by the skill but not shipped")

    def test_no_reference_file_is_orphaned(self) -> None:
        text = self.skill_text()
        scripts = "".join(p.read_text(errors="ignore") for p in (ND / "scripts").rglob("*")
                          if p.is_file() and p.suffix in {".py", ".sh", ""})
        orphans = sorted(p.name for p in self.ref.glob("*.md")
                         if not any(p.name in t for q, t in text.items() if q != p) and p.name not in scripts)
        self.assertEqual(orphans, [], "shipped but never named")

    def test_the_case_files_that_split_steps_7_and_8_are_shipped(self) -> None:
        for name in ("step7-case-model.md", "step7-case-gemm.md", "step8-binary.md", "step8-compiled.md",
                     "step1-serve.md", "step6-native.md"):
            self.assertTrue((self.ref / name).is_file(), name)


UPSTREAM = os.environ.get("NAN_DOCTOR_UPSTREAM", "")


@unittest.skipUnless(UPSTREAM and (Path(UPSTREAM) / "scripts" / "nd").is_file(),
                     "set NAN_DOCTOR_UPSTREAM to <nan-doctor>/mad-numeric-doctor to compare with upstream")
class UpstreamParityTest(unittest.TestCase):
    """The package does what upstream does: the same tools, the same files, the same answers on the same inputs.
    MAD_ONLY / UPSTREAM_ONLY are the differences a person chose; a new difference fails here."""

    UP = Path(UPSTREAM)
    MAD_ONLY_SCRIPTS = {"check_run.sh"}                       # the post-run checks of a MAD checkout
    UP_ONLY_SCRIPTS: set = set()

    @staticmethod
    def tree(root: Path, sub: str) -> set:
        base = root / sub
        return {p.relative_to(base).as_posix() for p in base.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts}

    def test_the_scripts_are_the_same_set(self) -> None:
        mine, theirs = self.tree(ND, "scripts"), self.tree(self.UP, "scripts")
        profiles = {x for x in mine | theirs if x.startswith("env/profiles/")}       # sites differ by design
        self.assertEqual(sorted((mine - profiles) - self.MAD_ONLY_SCRIPTS),
                         sorted((theirs - profiles) - self.UP_ONLY_SCRIPTS))

    def test_the_skill_reference_files_are_the_same_set(self) -> None:
        for skill in PACKAGE_SKILLS:
            self.assertEqual(sorted(self.tree(ND, f"skills/{skill}/reference")),
                             sorted(self.tree(self.UP, f"skills/{skill}/reference")), skill)

    def test_the_package_tests_are_the_same_set(self) -> None:
        self.assertEqual(sorted(self.tree(ND, "tests")), sorted(self.tree(self.UP, "tests")))

    def run_both(self, script: str, *args: str) -> tuple:
        out = []
        for root in (ND, self.UP):
            r = subprocess.run([sys.executable, str(root / "scripts" / script), *args], capture_output=True, text=True)
            out.append((r.returncode, re.sub(r"\S*/tmp\w+", "<tmp>", r.stdout)))
        return tuple(out)

    def test_escalate_gives_the_same_answer_on_every_expected_card(self) -> None:
        import json

        for card in sorted((ND / "validation" / "expected").glob("*.json")):
            with tempfile.TemporaryDirectory() as d:
                Path(d, "result.json").write_text(card.read_text())
                Path(d, "ledger.md").write_text("2026-12-07 01:00:00  step8[G1]  VALIDATE_RESULT=PASS\n")
                mine, theirs = self.run_both("result_card.py", "escalate", d)
            self.assertEqual(mine, theirs, card.name)
            json.loads(card.read_text())

    def test_comparing_a_card_with_itself_is_the_same_everywhere(self) -> None:
        for card in sorted((ND / "validation" / "expected").glob("*.json")):
            with tempfile.TemporaryDirectory() as d:
                Path(d, "result.json").write_text(card.read_text())
                mine, theirs = self.run_both("compare_results.py", str(card), d)
            self.assertEqual(mine, theirs, card.name)
            self.assertIn("RESULT_COMPARE=SAME", mine[1])


class DefectFixTest(unittest.TestCase):
    """The 2026-12-08 validation findings that are defects. A review against upstream kept the idle-clock,
    wrong-value README, timing-output and signal-split fixes, narrowed the NOT_REPRODUCED advice, and put
    back two behaviours the skill states on purpose: the draft verdict, and image-node pinning on one host.
    The replay advice and the pinning line are source checks: printing them needs a GPU run."""

    def test_split_top_keeps_a_group_whole(self) -> None:
        pf = load_script("capture_preflight")
        for pattern, want in (
            ("(Loss|NaN)", ["Loss", "NaN"]),
            ("^(nan|inf)$", ["nan", "inf"]),
            ("Loss is not finite|grad_norm: +([1-9][0-9]{2,}|nan|inf)",
             ["Loss is not finite", "grad_norm: +([1-9][0-9]{2,}|nan|inf)"]),
        ):
            with self.subTest(pattern=pattern):
                self.assertEqual(pf.split_top(pattern), want)

    def test_a_grep_alternative_with_a_group_stays_one_candidate(self) -> None:
        pf = load_script("capture_preflight")
        with tempfile.TemporaryDirectory() as d:
            run = Path(d, "run.sh")
            run.write_text("python3 train.py | tee log.txt\n"
                           "grep -E 'Loss is not finite|grad_norm: +([1-9][0-9]{2,}|nan|inf)' log.txt\n")
            alts, _ = pf.signal_alternatives(str(run), None, ())
        texts = [a[0] for a in alts]
        self.assertIn("grad_norm: +([1-9][0-9]{2,}|nan|inf)", texts)
        self.assertNotIn("grad_norm: +([1-9][0-9]{2,}", texts)

    def test_a_given_signal_is_printed_whole(self) -> None:
        sig = "Loss is not finite|grad_norm: +([1-9][0-9]{2,}|nan|inf)"
        r = subprocess.run([sys.executable, str(ND / "scripts" / "capture_preflight.py"),
                            str(MANUAL_EXAMPLE / "run.sh"), "--signal", sig],
                           capture_output=True, text=True, timeout=120)
        self.assertIn(sig, r.stdout)

    def test_a_single_op_proposal_stays_the_draft_verdict(self) -> None:
        # step 9 says to correct bug.verdict and then confirm it, so the draft keeps the proposal
        rc = load_script("result_card")
        with tempfile.TemporaryDirectory() as d:
            Path(d, "ledger.md").write_text(
                "2026-12-08 01:00:00  capture_to_repro  CAPTURE_TO_REPRO_RESULT=REPRODUCED G1 proposed=KERNEL_BUG_UNVERIFIED\n")
            bug = rc.facts(d)["bug"]
        self.assertEqual(bug["verdict"], "KERNEL_BUG_UNVERIFIED")
        self.assertNotIn("proposed_verdict", bug)

    def test_the_wrong_value_readme_sentence_claims_no_missing_reference(self) -> None:
        mr = load_script("make_repro_readme")
        self.assertNotIn("no CPU reference", mr.UNV_WRONG)
        self.assertNotIn("first APPEARS", mr.UNV_WRONG)
        self.assertNotIn("NaN", mr.UNV_WRONG)

    def test_the_not_reproduced_advice_depends_on_what_the_capture_saw(self) -> None:
        # a contention-gated fault needs --contend-auto first; a capture that saw one process has no second
        # process to add, so --iters is the lever there
        src = (ND / "scripts" / "replay_nan_op.py").read_text()
        self.assertIn("Try --contend-auto FIRST", src)
        self.assertIn("_np is not None and _np <= 1", src)
        self.assertIn("saw no second process", src)

    def test_the_timing_output_of_each_arm_is_printed_whole(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cap = Path(d, "cap.pt")
            cap.write_bytes(b"")
            env = {**os.environ, "PERF_CMD": "for i in 1 2 3 4 5 6; do echo TIMING_$i; done"}
            r = subprocess.run(["bash", str(ND / "scripts" / "env_workaround_validate.sh"), str(cap),
                                "TENSILE_FIXED_WGMXCC=1"], cwd=ND, env=env, capture_output=True,
                               text=True, timeout=300)
        for i in range(1, 7):
            self.assertIn(f"TIMING_{i}", r.stdout)

    def test_a_long_scan_reports_progress(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for i in range(45):
                Path(d, f"f{i}.txt").write_text("x")
            r = subprocess.run([sys.executable, str(ND / "scripts" / "gpu_objects.py"), d],
                               capture_output=True, text=True, timeout=120)
        self.assertIn("SCAN", r.stderr)

    def test_a_different_stack_of_the_same_op_is_not_folded(self) -> None:
        mr = load_script("make_report")
        replayed = [("aiter.mla_decode_stage1_asm_fwd.default", "aaaaaaaa", "G1")]
        same = mr.unreplayed_reason("aiter.mla_decode_stage1_asm_fwd.default", "aaaaaaaa", replayed)
        other = mr.unreplayed_reason("aiter.mla_decode_stage1_asm_fwd.default", "bbbbbbbb", replayed)
        self.assertIn("folded into it", same)
        self.assertIn("different stack -- not folded", other)
        self.assertNotIn("folded into it", other)

    def test_a_local_image_tag_is_already_present(self) -> None:
        pf = load_script("capture_preflight")
        pf.oci_image_present = lambda runtime, name: name == "local/already:1"
        with tempfile.TemporaryDirectory() as d:
            Path(d, "Dockerfile").write_text("FROM scratch\nRUN echo build\n")
            Path(d, "run.sh").write_text("IMAGE=${IMAGE:-local/already:1}\ndocker build -t \"$IMAGE\" .\n")
            env = {**os.environ, "RUNTIME": "docker", "IMAGE": "local/already:1", "ND_ENV": ""}
            old = os.environ.copy()
            os.environ.update(RUNTIME="docker", IMAGE="local/already:1")
            os.environ.pop("ND_ENV", None)
            try:
                import io
                from contextlib import redirect_stdout
                buf = io.StringIO()
                with redirect_stdout(buf):
                    pf.image_check(str(Path(d, "run.sh")))
                text = buf.getvalue()
            finally:
                os.environ.clear()
                os.environ.update(old)
        self.assertIn("already has IMAGE=local/already:1", text)
        self.assertNotIn("BUILDS its image", text)
        del env

    def test_a_persistent_shell_is_not_this_call(self) -> None:
        lib = ND / "scripts" / "env" / "lib.sh"
        with tempfile.TemporaryDirectory() as d:
            child = Path(d, "age.sh")
            child.write_text(f'#!/bin/bash\nsource "{lib}"\nage=$(nd_call_age)\necho "AGE=${{age:-empty}}"\n')
            child.chmod(0o755)
            # parent younger than the budget: its age is this call
            young = subprocess.run(["bash", "-c", f"sleep 2; bash {child}"],
                                   env={**os.environ, "ND_CALL_BUDGET": "240"},
                                   capture_output=True, text=True, timeout=15)
            # parent already older than the budget: a session shell, not this call
            old = subprocess.run(["bash", "-c", f"sleep 2; bash {child}"],
                                 env={**os.environ, "ND_CALL_BUDGET": "1"},
                                 capture_output=True, text=True, timeout=15)
        match = re.search(r"AGE=(\d+)", young.stdout)
        self.assertIsNotNone(match, young.stdout + young.stderr)
        self.assertGreaterEqual(int(match.group(1)), 1)
        self.assertIn("AGE=empty", old.stdout)

    def test_image_node_pinning_is_not_limited_to_slurm(self) -> None:
        # sched_local.sh pins this host when it is idle and already holds the image
        src = (ND / "scripts" / "nd").read_text()
        self.assertNotIn('[ "$SCHED" = slurm ] && [ -z "$ND_NODELIST" ]', src)
        self.assertIn('[ -z "$ND_NODELIST" ] && [ "$nodes" = 1 ]', src)


class ClockSkewTest(unittest.TestCase):
    """nd wait flags a quiet job by the gap between the log's mtime and the clock. The clock must come from the
    same filesystem as the log: a host clock that runs ahead of the file server makes every quiet job look stalled."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        art, venv = self.tmp / "art", self.tmp / "venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "activate").write_text("")
        subprocess.run(["bash", str(ND / "scripts" / "nd"), "profile", "local-venv", "--art", str(art)],
                       capture_output=True, text=True, check=True)
        with open(art / "env.sh", "a") as f:
            f.write(f"VENV={venv}\n")
        self.env = {**os.environ, "ND_ENV": f"{art}/env.sh", "ND_WAIT_POLL": "1", "ND_CALL_BUDGET": "0",
                    "NGPUS": ""}

    def test_a_quiet_job_is_not_flagged_when_the_host_clock_runs_ahead(self) -> None:
        bindir = self.tmp / "bin"
        bindir.mkdir()
        shim = bindir / "date"
        shim.write_text('#!/bin/bash\nif [ "$1" = "+%s" ]; then echo $(( $(/bin/date +%s) + 700 )); '
                        'else exec /bin/date "$@"; fi\n')
        shim.chmod(0o755)
        nd = str(ND / "scripts" / "nd")
        exe = str(ND / "scripts" / "jobs" / "exec.sh")
        subprocess.run(["bash", nd, "submit", "--name", "quiet", "--gpus", "0", "--", exe, "--gpus", "0",
                        "--", "sleep 60"], env=self.env, capture_output=True, text=True, timeout=90)
        try:
            wait_env = {**self.env, "PATH": f"{bindir}:{os.environ['PATH']}", "ND_IDLE_WARN": "5"}
            r = subprocess.run(["bash", nd, "wait", "quiet", "--max", "2"], env=wait_env,
                               capture_output=True, text=True, timeout=90)
            self.assertNotIn("LOG_IDLE", r.stdout + r.stderr)
        finally:
            subprocess.run(["bash", nd, "stop", "quiet"], env=self.env, capture_output=True, text=True, timeout=90)


@unittest.skipUnless(shutil.which("gcc") or shutil.which("cc"), "needs a C compiler")
class ShimFileModeTest(unittest.TestCase):
    """hsa_patch_shim.c names the mode of the files it creates (CodeQL: a bare fopen makes them 0666 before the
    umask): with a umask of 0, the log and a dumped code object come out 0644, not world-writable."""

    def test_log_and_dump_are_not_world_writable(self) -> None:
        cc = shutil.which("gcc") or shutil.which("cc")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "dump").mkdir()
            (d / "stub.c").write_text("#include <stddef.h>\nint hsa_code_object_reader_create_from_memory"
                                      "(const void *p, size_t n, void *r){(void)p;(void)n;(void)r;return 0;}\n")
            (d / "main.c").write_text("#include <stddef.h>\nint hsa_code_object_reader_create_from_memory"
                                      "(const void *, size_t, void *);\nint main(void){char b[16]=\"x\";"
                                      "return hsa_code_object_reader_create_from_memory(b,sizeof b,0);}\n")
            src = str(ND / "scripts" / "hsa_shim" / "hsa_patch_shim.c")
            for cmd in ([cc, "-shared", "-fPIC", "-o", str(d / "libstub.so"), str(d / "stub.c")],
                        [cc, "-o", str(d / "main"), str(d / "main.c"), f"-L{d}", "-lstub", f"-Wl,-rpath,{d}"],
                        [cc, "-shared", "-fPIC", "-o", str(d / "shim.so"), src, "-ldl"]):
                subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
            env = {**os.environ, "LD_PRELOAD": str(d / "shim.so"), "NUMERIC_DOCTOR_HSA_DUMP": str(d / "dump"),
                   "NUMERIC_DOCTOR_HSA_LOG": str(d / "shim.log")}
            r = subprocess.run([str(d / "main")], env=env, capture_output=True, text=True, timeout=60,
                               preexec_fn=lambda: os.umask(0))
            self.assertEqual(r.returncode, 0, r.stderr)
            dumped = list((d / "dump").glob("co_*.co"))
            self.assertEqual(len(dumped), 1)
            for f in (d / "shim.log", dumped[0]):
                mode = f.stat().st_mode & 0o777
                self.assertEqual(mode, 0o644, "%s is %o" % (f.name, mode))


class KnownFixesTest(unittest.TestCase):
    LOG = [["aaaaaaaaaa", "2026-01-05", "feat(lib): new scheduler\n\nspeeds up reductions"],
           ["bbbbbbbbbb", "2026-01-04", "fix(lib): drain reads before the first multiply\n\nintermittent NaN in the mfma kernels"],
           ["cccccccccc", "2026-01-03", "Fix tile offset in coalesceKernel"],
           ["dddddddddd", "2026-01-02", "docs: financial info"]]

    def run_it(self, *args, **k):
        import contextlib
        import io
        m = load_script("known_fixes")
        m.commits = k.get("commits", lambda *a: (self.LOG, False))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = m.main(list(args))
        return rc, out.getvalue()

    def test_ranks_fixes_and_leaves_the_rest_out(self) -> None:
        rc, out = self.run_it("hipblaslt", "--since", "2026-01-01", "--words", "mfma,coalesce")
        self.assertEqual(rc, 0)
        self.assertEqual(re.findall(r"KNOWN_FIX (\w+)", out), ["b" * 10, "c" * 10])
        self.assertIn("KNOWN_FIXES=2 scanned=4", out)

    def test_no_network_is_one_line_not_a_crash(self) -> None:
        def down(*a):
            raise OSError("no route to host")
        rc, out = self.run_it("aiter", "--since", "v1", commits=down)
        self.assertEqual(rc, 2)
        self.assertTrue(out.startswith("KNOWN_FIXES=ERROR"))


class WaitScanTest(unittest.TestCase):
    def test_self_test(self) -> None:
        r = subprocess.run([sys.executable, str(ND / "scripts" / "waitcnt_scan.py"), "--self-test"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout)


class ReproCommandTest(unittest.TestCase):
    """nd_repro.py: which cases it takes, and what it reads from a run script, a Dockerfile and a spec."""

    RUN = "IMAGE=${IMAGE:-demo:v1}\nBASE=${BASE:-docker.io/org/img@sha256:" + "a" * 64 + "}\n"
    SPEC = "# demo\n# Validated on a cluster\n0|cap||python3 m.py\n1|ctl||python3 m.py\n"

    def setUp(self):
        self.m = load_script("nd_repro")

    def ladder(self, run="", src="", signal="Loss is not finite", procs=1, **k):
        ok, why = self.m.route(self.RUN + run, src, signal, procs, **k)
        self.assertEqual(ok, not why)
        return why

    def test_takes_one_process_per_gpu_with_a_nan_signal(self) -> None:
        self.assertEqual(self.ladder("python3 m.py\n", "loss.backward()"), "")
        self.assertEqual(self.ladder(spec=self.SPEC), "")
        self.assertEqual(self.ladder(src="from vllm import LLM", spec=self.SPEC), "")

    def test_leaves_every_other_case_to_the_ladder(self) -> None:
        for want, kw in (
                ("ranks", dict(run="torchrun --nproc_per_node 8 t.py")),
                ("ranks", dict(run="python3 s.py --tp 2")),
                ("wrong value", dict(signal="RESULT .*wrong=yes")),
                ("magnitude", dict(signal="Loss is not finite|grad_norm: +([1-9][0-9]{2,}|nan|inf)")),
                ("share a GPU", dict(procs=3)),
                ("share a GPU", dict(run="TRIALS=${TRIALS:-3}")),
                ("share a GPU", dict(src="mp.spawn(f, nprocs=4)")),
                ("several trials per GPU", dict(spec=self.SPEC + "1|ctl||python3 m.py\n")),
                ("several GPUs", dict(spec=self.SPEC.replace("0|cap", "all|cap"))),
                ("Validated", dict(spec=self.SPEC.replace("Validated", "Draft"))),
                ("torch.compile", dict(src="m = torch.compile(m)")),
                ("engine without", dict(src="from vllm import LLM")),
                ("framework", dict(framework="ASK")),
                ("raised nowhere", dict(preflight="SIGNAL 'x' NOT RAISED ANYWHERE"))):
            self.assertIn(want, self.ladder(**kw), kw)

    def test_the_repo_examples_go_to_the_ladder(self) -> None:
        run = (MANUAL_EXAMPLE / "run.sh").read_text()
        self.assertFalse(self.m.route(run, "", "Loss is not finite", 1)[0])
        d = ND / "examples" / "inference" / "deepseek_mla_decode_wrong"
        self.assertFalse(self.m.route((d / "run.sh").read_text(), "", "RESULT .*wrong=yes", 1)[0])

    def test_reads_image_and_environment(self) -> None:
        self.assertEqual(self.m.image_of(self.RUN, None), "docker.io/org/img@sha256:" + "a" * 64)
        self.assertEqual(self.m.run_env('docker run -e A=1 -e HOME=/tmp -e B="$x" img\nfor kv in USER="$(id)" C=W; do envs+=(-e "$kv"); done'),
                         {"A": "1", "C": "W"})
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "Dockerfile"
            f.write_text("ARG BASE=org/img:1\nFROM ${BASE}\nENV HOME=/tmp A=1 \\\n  B=2\nWORKDIR /opt/x\nCOPY m.py ./\n")
            self.assertEqual(self.m.dockerfile(d), (False, "org/img:1", {"A": "1", "B": "2"}))
            f.write_text("FROM org/img:1\nCOPY k.py /usr/lib/python3/k.py\n")
            self.assertTrue(self.m.dockerfile(d)[0])

    def test_spec_header_and_generated_spec(self) -> None:
        h = self.m.header("#   WAIT_ARMS='ctl g' CAPTURE_ENV='A=1 B=2' \\\n#   IMAGE=<ref> DOCKER_AS_USER=0 nd submit\n0|cap||x\n")
        self.assertEqual(h, {"WAIT_ARMS": "ctl g", "CAPTURE_ENV": "A=1 B=2", "DOCKER_AS_USER": "0"})
        s = self.m.spec_lines(self.m.make_spec("python3 $ND_REPO/x/m.py --seed {seed}", "F=$ND_ART/{gpu}.csv", "x/m.py", "x/run.sh"))
        self.assertEqual([ln[1] for ln in s], ["cap"] * 6 + ["ctl"] * 2)
        self.assertEqual(s[3], ["3", "cap", "F=$ND_ART/3.csv", "python3 $ND_ART/model/m.py --seed 3"])
        self.assertEqual(s[7][3], "python3 $ND_REPO/x/m.py --seed 7")
        with self.assertRaises(ValueError):
            self.m.make_spec("python3 m.py", "", "x/m.py", "x/run.sh")

    def test_step7_reading(self) -> None:
        r = self.m.reading
        self.assertEqual(r("REPRODUCED G1 concurrency=1 ", "FP32_OVERFLOW?", "aten.div", "?")[:2], ("deterministic", "model"))
        kind, origin, files = r("REPRODUCED G1 concurrency=4 ", "KERNEL_BUG", "aten.mm", "1234")
        self.assertEqual((kind, origin), ("non-deterministic", "system"))
        self.assertIn("step7-recipe-sweep.md", files)
        self.assertIn("step7-case-gemm.md", files)
        self.assertEqual(r("REPRODUCED G1 concurrency=1 ", "KERNEL_BUG_UNVERIFIED", "triton.k", "k")[2][0], "step5-replay-guardrail.md")
        for f in files:
            self.assertTrue((ND / "skills" / "debug-numeric" / "reference" / f).is_file(), f)

    def test_the_node_check_leaves_out_the_capture_node(self) -> None:
        self.assertEqual(self.m.capture_host("[2026-01-01 00:00:00] host=node-a tag=1 runtime=docker\nX host=node-b\n"), "node-a")

    def test_preflight_checks_each_alternative_of_a_given_signal(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "m.py").write_text('print(f"Loss is not finite at {s}")\nprint("Norm is not finite")\n')
            (Path(d) / "run.sh").write_text("python3 m.py\n")
            out = subprocess.run([sys.executable, str(ND / "scripts" / "capture_preflight.py"), d + "/run.sh", "--source", d + "/m.py",
                                  "--signal", "Loss is not finite|Norm is not finite"], capture_output=True, text=True).stdout
        self.assertNotIn("NOT RAISED ANYWHERE", out)


if __name__ == "__main__":
    unittest.main()
