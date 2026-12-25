"""GPU-free tests for .claude/skills/mad-common/debug-tools.py.

The slowdown fixtures are synthetic runs, one per cause, written by
tools/tests/fixtures/debug/gen.py. amd_smi_metric.json is a real capture from
one MI350X (first GPU only).

    python3 -m unittest discover -s tools/tests -p 'test_*.py'
"""

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / ".claude/skills/mad-common/debug-tools.py"
FIX = Path(__file__).resolve().parent / "fixtures/debug"


def tool(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True, check=check)


def jtool(*args: str) -> dict:
    return json.loads(tool(*args).stdout)


class DebugToolsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def curve_of(self, name: str) -> Path:
        out = self.tmp / f"{name}_curve.json"
        tool("curve", "--log", str(FIX / name / "train.log"), "--out", str(out))
        return out

    def score_of(self, name: str) -> dict:
        args = ["score", "--curve", str(self.curve_of(name))]
        for key, file in (("monitor", "monitor.csv"), ("probe", "probe.jsonl")):
            if (FIX / name / file).is_file():
                args += [f"--{key}", str(FIX / name / file)]
        return jtool(*args)

    # ------------------------------------------------------------ triage

    def probe_rows(self, steps: int, slow_from: int | None = None) -> list[dict]:
        """Rank 0 and rank 1 rows, 1024 tokens a step: 0.025 s a step, or 0.05 s from slow_from."""
        rows, t = [], 1000.0
        for step in range(1, steps + 1):
            t += 0.05 if slow_from and step >= slow_from else 0.025
            for rank in (1, 0):
                rows.append({"t": t, "step": step, "rank": rank, "tokens": 1024})
        return rows

    def test_curve_falls_back_to_the_probe_when_the_log_has_no_throughput_lines(self) -> None:
        # a Hugging Face log: progress bars and no "step N ... tokens/s" line
        log = self.tmp / "hf.log"
        log.write_text("".join(f" {i}/150 [00:{i % 60:02d}<00:00, 12.30it/s]\n" for i in range(1, 151)))
        probe = self.tmp / "probe.jsonl"
        probe.write_text("".join(json.dumps(r) + "\n" for r in self.probe_rows(150)))
        bare = jtool("curve", "--log", str(log))
        self.assertEqual(bare["points"], 0)
        c = jtool("curve", "--log", str(log), "--probe", str(probe))
        self.assertEqual(c["metric"], "tokens_per_s (probe)")
        self.assertEqual(c["points"], 149, "the first step has nothing to time against")
        self.assertAlmostEqual(c["baseline"], 1024 / 0.025, delta=1)
        self.assertIsNone(c["drop_step"])
        self.assertEqual(c["log"], str(probe))

    def test_probe_curve_finds_a_lasting_drop(self) -> None:
        log = self.tmp / "hf.log"
        log.write_text("nothing here\n")
        probe = self.tmp / "probe.jsonl"
        probe.write_text("".join(json.dumps(r) + "\n" for r in self.probe_rows(100, slow_from=60)))
        c = jtool("curve", "--log", str(log), "--probe", str(probe))
        self.assertIn(c["drop_step"], range(60, 64), "the rolling window reports it a step or two late")
        self.assertAlmostEqual(c["drop_pct"], -50.0, delta=1)
        self.assertEqual(c["shape"], "step")

    def test_a_log_with_throughput_lines_wins_over_the_probe(self) -> None:
        probe = self.tmp / "probe.jsonl"
        probe.write_text("".join(json.dumps(r) + "\n" for r in self.probe_rows(50)))
        c = jtool("curve", "--log", str(FIX / "memory" / "train.log"), "--probe", str(probe))
        self.assertNotIn("probe", c["metric"])

    def test_triage_numeric_log_routes_to_numeric(self) -> None:
        t = jtool("triage", "--log", str(FIX / "numeric/train.log"), "--symptom", "loss went NaN")
        self.assertEqual(t["route"], "numeric")
        self.assertFalse(t["ambiguous"])

    def test_triage_drop_in_log_routes_to_slowdown(self) -> None:
        t = jtool("triage", "--log", str(FIX / "memory/train.log"), "--symptom", "slower after a while")
        self.assertEqual(t["route"], "slowdown")
        self.assertEqual(t["curve"]["shape"], "step")

    def test_triage_crash_is_out_of_scope_while_hang_and_oom_route(self) -> None:
        crash = self.tmp / "crash.log"
        crash.write_text("Segmentation fault (core dumped)\n")
        self.assertEqual(jtool("triage", "--log", str(crash), "--symptom", "crashed")["route"], "out_of_scope")

        hang = self.tmp / "hang.log"
        hang.write_text("step: 4  tps: 4000\nWatchdog caught collective operation timeout on rank 3\n")
        th = jtool("triage", "--log", str(hang), "--symptom", "training hangs")
        self.assertEqual(th["route"], "hang")
        self.assertFalse(th["ambiguous"])

        oom = self.tmp / "oom.log"
        oom.write_text("torch.OutOfMemoryError: HIP out of memory. Tried to allocate 2.00 GiB.\n")
        to = jtool("triage", "--log", str(oom), "--symptom", "OOM at step 50")
        self.assertEqual(to["route"], "oom")
        self.assertFalse(to["ambiguous"])

    def test_triage_numeric_and_slowdown_is_ambiguous(self) -> None:
        log = self.tmp / "both.log"
        log.write_text((FIX / "memory/train.log").read_text() + "Loss is not finite at step 200\n")
        t = jtool("triage", "--log", str(log), "--symptom", "slow and NaN")
        self.assertEqual(set(t["routes"]), {"numeric", "slowdown"})
        self.assertTrue(t["ambiguous"])

    def test_triage_symptom_only_slowdown_before_any_run(self) -> None:
        t = jtool("triage", "--symptom", "throughput drops after 3 hours of training")
        self.assertEqual(t["route"], "slowdown")
        self.assertFalse(t["ambiguous"])

    def test_triage_kind_overrides_the_route(self) -> None:
        t = jtool("triage", "--symptom", "something odd", "--kind", "numeric")
        self.assertEqual(t["route"], "numeric")
        self.assertFalse(t["ambiguous"])

    def test_triage_reads_priors_from_the_incident_cards(self) -> None:
        cards = self.tmp / "incidents.jsonl"
        cards.write_text(json.dumps({"route": "slowdown", "tag": "m1", "symptom": "old"}) + "\n")
        t = jtool("triage", "--symptom", "slow", "--tag", "m1", "--incidents", str(cards))
        self.assertEqual(len(t["priors"]), 1)

    # ------------------------------------------------------------- curve

    def test_curve_finds_the_drop_for_each_shape(self) -> None:
        memory = jtool("curve", "--log", str(FIX / "memory/train.log"))
        self.assertEqual(memory["metric"], "tokens_per_s")
        self.assertLessEqual(abs(memory["drop_step"] - 120), 4)
        self.assertLess(memory["drop_pct"], -10)
        self.assertEqual(memory["shape"], "step")

    def test_curve_periodic_dips_are_not_a_lasting_drop(self) -> None:
        periodic = jtool("curve", "--log", str(FIX / "periodic/train.log"))
        self.assertIsNone(periodic["drop_step"])
        self.assertEqual(periodic["shape"], "periodic")
        self.assertEqual(periodic["period"], 25)
        self.assertGreater(periodic["spike_growth_pct"], 10)

    def test_curve_slow_short_tail_is_not_a_lasting_drop(self) -> None:
        # healthy run whose last 12 of 200 steps are 30% slower: not lasting, so no drop
        log = self.tmp / "tail.log"
        rows = [f"step {i} ms_per_iter {13.0 if i > 188 else 10.0}" for i in range(1, 201)]
        log.write_text("\n".join(rows) + "\n")
        curve = jtool("curve", "--log", str(log))
        self.assertIsNone(curve["drop_step"])

    def test_curve_three_random_dips_are_not_a_schedule(self) -> None:
        log = self.tmp / "three.log"
        rows = [f"step {i} ms_per_iter {40.0 if i in (625, 1622, 2816) else 10.0}" for i in range(1, 3001)]
        log.write_text("\n".join(rows) + "\n")
        curve = jtool("curve", "--log", str(log))
        self.assertNotEqual(curve["shape"], "periodic")

    def test_curve_one_irregular_dip_does_not_break_periodic(self) -> None:
        # dips every 25 steps from step 100, one of them 7 steps late
        log = self.tmp / "periodic.log"
        rows = []
        for i in range(1, 301):
            spike = i >= 100 and (i % 25 == 0 or i == 157)
            rows.append(f"step {i} ms_per_iter {40.0 if spike else 10.0}")
        log.write_text("\n".join(rows) + "\n")
        curve = jtool("curve", "--log", str(log))
        self.assertEqual(curve["shape"], "periodic")
        self.assertEqual(curve["period"], 25)

    def test_monitor_uses_only_the_gpus_that_carry_the_run(self) -> None:
        # HIP's device 0 is amd-smi's GPU 3: only GPU 3 holds the run's VRAM and works
        mon = self.tmp / "monitor.csv"
        header = "t,gpu,sclk_mhz,temp_c,power_w,util_pct,vram_pct,throttle,ecc_uncorrectable,iowait_pct,proc_rss_mb"
        lines = [header]
        for t in (1.0, 2.0, 3.0):
            for gpu in range(8):
                busy = gpu == 3
                lines.append(f"{t},{gpu},{2100 if busy else 95},45,{400 if busy else 220},"
                             f"{60 if busy else 0},{1.7 if busy else 0.1},0,0,,")
        mon.write_text("\n".join(lines) + "\n")
        out = jtool("score", "--curve", str(self.curve_of("memory")), "--monitor", str(mon))
        self.assertEqual(out["monitor_gpus"], ["3"])

    def test_slow_rank_ranks_that_move_together_are_not_ruled_out(self) -> None:
        # synchronous steps: both ranks slow down at the same step by the same amount
        rank0, rank1 = self.tmp / "rank0.log", self.tmp / "rank1.log"
        rows = [f"step {i} ms_per_iter {40.0 if i > 150 else 10.0}" for i in range(1, 301)]
        rank0.write_text("\n".join(rows) + "\n")
        rank1.write_text("\n".join(rows) + "\n")
        curve = self.tmp / "sync_curve.json"
        tool("curve", "--log", f"rank0={rank0}", "--log", f"rank1={rank1}", "--out", str(curve))
        out = jtool("score", "--curve", str(curve))
        slow = next(c for c in out["causes"] if c["cause"] == "slow_rank")
        self.assertEqual(slow["status"], "no_data")

    def test_slow_rank_one_rank_alone_slowing_is_supported(self) -> None:
        rank0, rank1 = self.tmp / "rank0.log", self.tmp / "rank1.log"
        steady = [f"step {i} ms_per_iter 10.0" for i in range(1, 301)]
        slowing = [f"step {i} ms_per_iter {10.0 if i <= 150 else 25.0}" for i in range(1, 301)]
        rank0.write_text("\n".join(steady) + "\n")
        rank1.write_text("\n".join(slowing) + "\n")
        curve = self.tmp / "async_curve.json"
        tool("curve", "--log", f"rank0={rank0}", "--log", f"rank1={rank1}", "--out", str(curve))
        out = jtool("score", "--curve", str(curve))
        slow = next(c for c in out["causes"] if c["cause"] == "slow_rank")
        self.assertEqual(slow["status"], "supported")

    def test_curve_healthy_run_has_no_drop(self) -> None:
        healthy = jtool("curve", "--log", str(FIX / "healthy/train.log"))
        self.assertIsNone(healthy["drop_step"])
        self.assertEqual(healthy["shape"], "none")

    def test_curve_ms_per_iter_is_inverted_so_a_rise_reads_as_a_drop(self) -> None:
        workload = jtool("curve", "--log", str(FIX / "workload/train.log"))
        self.assertEqual(workload["metric"], "ms_per_iter")
        self.assertFalse(workload["higher_is_better"])
        self.assertLess(workload["drop_pct"], -10)

    def test_curve_short_log_asks_for_more_steps(self) -> None:
        short = self.tmp / "short.log"
        short.write_text("\n".join(f"step: {s}  tps: 100" for s in range(1, 6)) + "\n")
        result = jtool("curve", "--log", str(short))
        self.assertIn("too short", result["reason"])

    def test_curve_custom_pattern_reads_any_log_format(self) -> None:
        custom = self.tmp / "custom.log"
        custom.write_text("\n".join(f"it={s} rate={4000 if s < 60 else 2000}" for s in range(1, 101)) + "\n")
        result = jtool("curve", "--log", str(custom), "--pattern", r"it=(?P<step>\d+) rate=(?P<value>[\d.]+)")
        self.assertEqual(result["metric"], "custom")
        self.assertLess(result["drop_pct"], -10)

    def test_curve_two_ranks_keep_one_summary_each(self) -> None:
        result = jtool("curve", "--log", f"rank0={FIX}/slow_rank/rank0.log", "--log", f"rank1={FIX}/slow_rank/rank1.log")
        self.assertEqual(set(result["ranks"]), {"rank0", "rank1"})
        self.assertIsNone(result["ranks"]["rank0"]["drop_step"])
        self.assertIsNotNone(result["ranks"]["rank1"]["drop_step"])

    # ------------------------------------------------------------- score

    def test_each_cause_is_recognised_on_its_own_fixture(self) -> None:
        expected = {"memory": "memory", "throttle": "throttle", "data": "data",
                    "periodic": "periodic", "workload": "workload"}
        for fixture, cause in expected.items():
            with self.subTest(fixture=fixture):
                result = self.score_of(fixture)
                self.assertEqual(result["ranked"][0], cause, result["ranked"])

    def test_slow_rank_is_recognised_from_two_rank_logs(self) -> None:
        curve = self.tmp / "ranks.json"
        tool("curve", "--log", f"rank0={FIX}/slow_rank/rank0.log", "--log", f"rank1={FIX}/slow_rank/rank1.log",
             "--out", str(curve))
        result = jtool("score", "--curve", str(curve))
        self.assertIn("slow_rank", result["ranked"])

    def test_healthy_run_supports_no_cause(self) -> None:
        result = self.score_of("healthy")
        self.assertEqual(result["ranked"], [])
        self.assertTrue(result["not_determined"])

    def test_without_a_monitor_the_monitor_causes_are_no_data_not_ruled_out(self) -> None:
        curve = self.curve_of("throttle")
        result = jtool("score", "--curve", str(curve))
        by_cause = {c["cause"]: c for c in result["causes"]}
        self.assertEqual(by_cause["throttle"]["status"], "no_data")
        self.assertEqual(by_cause["data"]["status"], "no_data")

    def test_throttle_prediction_requires_the_clock_to_match_the_slowdown(self) -> None:
        result = self.score_of("throttle")
        throttle = next(c for c in result["causes"] if c["cause"] == "throttle")
        self.assertEqual(throttle["status"], "supported")
        self.assertLessEqual(abs(throttle["numbers"]["throughput_ratio"] - throttle["numbers"]["clock_ratio"]), 0.10)

    def test_memory_prediction_uses_the_probe_gap_when_present(self) -> None:
        result = self.score_of("memory")
        memory = next(c for c in result["causes"] if c["cause"] == "memory")
        self.assertEqual(memory["numbers"]["source"], "probe allocated_mb")
        self.assertGreater(memory["numbers"]["gap_growth_pct"], 5)

    # ----------------------------------------------------------- sample

    def test_sample_reads_amd_smi_metric_json(self) -> None:
        out = self.tmp / "monitor.csv"
        for _ in range(2):   # the second sample has the iowait delta
            tool("sample", "--csv", str(out), "--from-json", str(FIX / "amd_smi_metric.json"))
        with out.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        self.assertGreater(float(rows[0]["sclk_mhz"]), 50)
        self.assertEqual(rows[0]["throttle"], "0")
        self.assertLess(float(rows[0]["vram_pct"]), 1)            # 283 MB of 294896 MB
        self.assertEqual(rows[0]["gpu"], "0")

    def test_sample_fails_loudly_when_a_field_is_missing(self) -> None:
        data = json.loads((FIX / "amd_smi_metric.json").read_text())
        del data["gpu_data"][0]["clock"]
        bad = self.tmp / "bad.json"
        bad.write_text(json.dumps(data))
        proc = tool("sample", "--csv", str(self.tmp / "m.csv"), "--from-json", str(bad), check=False)
        self.assertEqual(proc.returncode, 3)
        self.assertIn("/clock", proc.stderr)

    # ----------------------------------------------------------- bridge

    def test_bridge_writes_a_run_script_that_mirrors_madengine(self) -> None:
        discover = self.tmp / "discover.json"
        discover.write_text(json.dumps([{
            "name": "pyt_fam/pyt_fam_fastwam_geak", "scripts": "scripts/pyt_fam/run.sh", "url": "",
            "args": "--mode arm --arm geak", "_fs_rel_path": "pyt_fam"}]))
        manifest = self.tmp / "manifest.json"
        manifest.write_text(json.dumps({"built_images": {"ci-x": {
            "model": "pyt_fam/pyt_fam_fastwam_geak", "docker_image": "ci-x:latest"}}}))
        ctx = json.dumps({"docker_env_vars": {"FAM_CACHE": "/var/tmp/fam"},
                          "docker_mounts": {"/myworkspace/fam_cache": "/host/fam"}})
        out = self.tmp / "run.sh"
        tool("bridge", "--discover", str(discover), "--build-manifest", str(manifest),
             "--tag", "pyt_fam/pyt_fam_fastwam_geak", "--context", ctx, "--repo", str(REPO), "--out", str(out))
        text = out.read_text()
        self.assertIn("docker run", text)
        self.assertIn("ci-x:latest", text)
        self.assertIn("--workdir /myworkspace/scripts/pyt_fam", text)
        self.assertIn("FAM_CACHE=/var/tmp/fam", text)
        self.assertIn("/host/fam:/myworkspace/fam_cache", text)
        self.assertTrue(text.rstrip().endswith("bash run.sh --mode arm --arm geak"))
        self.assertEqual(subprocess.run(["bash", "-n", str(out)]).returncode, 0)

    def test_bridge_without_a_built_image_says_to_build(self) -> None:
        discover = self.tmp / "discover.json"
        discover.write_text(json.dumps([{"name": "m", "scripts": "run.sh"}]))
        manifest = self.tmp / "manifest.json"
        manifest.write_text(json.dumps({"built_images": {}}))
        proc = tool("bridge", "--discover", str(discover), "--build-manifest", str(manifest), "--tag", "m",
                    "--out", str(self.tmp / "r.sh"), check=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("madengine build", proc.stderr)

    # ------------------------------------------------------ intervention

    def test_memory_intervention_sets_the_allocator_and_keeps_the_mounts(self) -> None:
        base = json.dumps({"docker_mounts": {"/mad_kernel": "/var/tmp/k"}})
        result = jtool("intervention", "--cause", "memory", "--context", base)
        self.assertEqual(result["context"]["docker_env_vars"]["PYTORCH_HIP_ALLOC_CONF"], "expandable_segments:True")
        self.assertEqual(result["context"]["docker_mounts"]["/mad_kernel"], "/var/tmp/k")

    def test_data_intervention_needs_the_loader_argument(self) -> None:
        self.assertEqual(jtool("intervention", "--cause", "data")["status"], "needs_arg")
        ready = jtool("intervention", "--cause", "data", "--arg", "num_workers=8")
        self.assertEqual(ready["tag_suffix"], ":num_workers=8")

    def test_workload_intervention_gives_two_windows_around_the_drop(self) -> None:
        score = self.tmp / "score.json"
        tool("score", "--curve", str(self.curve_of("workload")), "--probe", str(FIX / "workload/probe.jsonl"),
             "--out", str(score))
        result = jtool("intervention", "--cause", "workload", "--align", str(score))
        names = [w["name"] for w in result["windows"]]
        self.assertEqual(names, ["before", "after"])
        self.assertLess(result["windows"][0]["start_s"], result["windows"][1]["start_s"])

    # ----------------------------------------------------------- verify

    def test_verify_confirms_when_the_intervention_removes_the_drop(self) -> None:
        baseline = self.curve_of("memory")
        intervention = self.curve_of("healthy")
        result = jtool("verify", "--cause", "memory", "--baseline", str(baseline), "--intervention", str(intervention))
        self.assertTrue(result["verified"])

    def test_verify_does_not_confirm_when_the_drop_stays(self) -> None:
        baseline = self.curve_of("memory")
        result = jtool("verify", "--cause", "memory", "--baseline", str(baseline), "--intervention", str(baseline))
        self.assertFalse(result["verified"])

    def test_verify_second_run_needs_a_similar_drop_step(self) -> None:
        baseline = self.curve_of("throttle")
        second = self.curve_of("throttle")
        result = jtool("verify", "--cause", "throttle", "--baseline", str(baseline), "--second", str(second),
                       "--second-supports")
        self.assertTrue(result["verified"])

    def test_verify_with_no_baseline_drop_is_not_verified(self) -> None:
        healthy = self.curve_of("healthy")
        result = jtool("verify", "--cause", "memory", "--baseline", str(healthy))
        self.assertFalse(result["verified"])

    # ------------------------------------------------------------ lease

    def test_lease_admits_within_budget_and_refuses_beyond_it(self) -> None:
        lease = self.tmp / "lease.json"
        tool("lease", "init", "--file", str(lease), "--max-runtime-sec", "3600", "--max-gpus", "8",
             "--max-llm-usd", "5")
        first = jtool("lease", "admit", "--file", str(lease), "--gpus", "8", "--runtime-sec", "3000",
                      "--llm-usd", "2", "--purpose", "sample")
        self.assertTrue(first["admitted"])
        refused = tool("lease", "admit", "--file", str(lease), "--gpus", "8", "--runtime-sec", "1000",
                       "--llm-usd", "1", check=False)
        self.assertEqual(refused.returncode, 3)
        self.assertIn("runtime budget", refused.stdout)
        too_many = tool("lease", "admit", "--file", str(lease), "--gpus", "16", "--runtime-sec", "1",
                        "--llm-usd", "0", check=False)
        self.assertEqual(too_many.returncode, 3)

    def test_lease_records_measured_against_granted(self) -> None:
        lease = self.tmp / "lease.json"
        tool("lease", "init", "--file", str(lease))
        grant = jtool("lease", "admit", "--file", str(lease), "--gpus", "1", "--runtime-sec", "600",
                      "--llm-usd", "1")["grant"]
        recorded = jtool("lease", "record", "--file", str(lease), "--id", grant["id"],
                         "--measured-runtime-sec", "540", "--measured-llm-usd", "0.8")
        self.assertEqual(recorded["granted_at"], grant["granted_at"])
        self.assertEqual(recorded["measured_runtime_sec"], 540)

    # ------------------------------------------------------------- card

    def test_card_sets_evidence_levels_and_accept_raises_one(self) -> None:
        run = self.tmp / "run"
        findings = self.tmp / "findings.json"
        findings.write_text(json.dumps([
            {"id": "f1", "title": "Memory fragmentation", "cause": "memory", "claim": "gap grows",
             "self_check": True, "verification": {"reproduced": True}, "owner": "model"},
            {"id": "f2", "title": "Input stall", "cause": "data", "claim": "waits grow", "self_check": True},
            {"id": "f3", "title": "Slow rank", "cause": "slow_rank", "claim": "rank1 drifts", "self_check": True,
             "multi_node": True},
            {"id": "f4", "title": "Guess", "cause": "periodic", "claim": "maybe"},
        ]))
        incidents = self.tmp / "incidents.jsonl"
        tool("card", "--run-dir", str(run), "--findings", str(findings), "--symptom", "slow after 3h",
             "--route", "slowdown", "--tag", "m", "--incidents", str(incidents))
        result = json.loads((run / "result.json").read_text())
        levels = {f["id"]: f["evidence"] for f in result["findings"]}
        self.assertEqual(levels, {"f1": "verified", "f2": "self_checked", "f3": "claimed", "f4": "claimed"})
        jira = (run / "jira_draft.md").read_text()
        self.assertIn("## Memory fragmentation", jira)
        self.assertNotIn("## Guess", jira)              # claimed findings are not drafted
        self.assertIn("No fix", (run / "pr_draft.md").read_text())
        self.assertEqual(len(incidents.read_text().splitlines()), 1)

        tool("accept", "--run-dir", str(run), "--finding", "f2", "--by", "reviewer")
        after = json.loads((run / "result.json").read_text())
        self.assertEqual({f["id"]: f["evidence"] for f in after["findings"]}["f2"], "accepted")
        self.assertIn("accepted", (run / "report.md").read_text())

    def test_card_with_a_fix_patch_drafts_the_pr(self) -> None:
        run = self.tmp / "run"
        run.mkdir()
        (run / "fix.patch").write_text("--- a\n+++ b\n")
        findings = self.tmp / "findings.json"
        findings.write_text(json.dumps([{"id": "f1", "title": "Fix", "cause": "memory", "claim": "c",
                                         "self_check": True, "verification": {"reproduced": True}}]))
        tool("card", "--run-dir", str(run), "--findings", str(findings), "--symptom", "s", "--route", "numeric")
        pr = (run / "pr_draft.md").read_text()
        self.assertIn("sha256", pr)
        self.assertIn("Fix", pr)

    def test_card_out_of_scope_says_so(self) -> None:
        run = self.tmp / "run"
        tool("card", "--run-dir", str(run), "--symptom", "hangs", "--route", "out_of_scope")
        result = json.loads((run / "result.json").read_text())
        self.assertTrue(result["out_of_scope"])
        self.assertIn("Out of scope", result["summary"])

    # ------------------------------------------------- inference / serving

    def test_vllm_serving_curve_and_kv_cache_cause(self) -> None:
        log = self.tmp / "vllm.log"
        lines = []
        for i in range(1, 61):
            if i < 30:
                lines.append(
                    "INFO metrics: Avg prompt throughput: 1200.0 tokens/s, "
                    "Avg generation throughput: 800.0 tokens/s, Running: 32 reqs, "
                    "Swapped: 0 reqs, Waiting: 0 reqs, GPU KV cache usage: 42.0%, "
                    "Prefix cache hit rate: 50.0%\n"
                )
            else:
                lines.append(
                    "INFO metrics: Avg prompt throughput: 1180.0 tokens/s, "
                    "Avg generation throughput: 320.0 tokens/s, Running: 16 reqs, "
                    "Swapped: 3 reqs, Waiting: 14 reqs, GPU KV cache usage: 96.5%, "
                    "Prefix cache hit rate: 48.0%\n"
                )
        log.write_text("".join(lines))
        curve_path = self.tmp / "vllm_curve.json"
        curve = jtool("curve", "--log", str(log), "--out", str(curve_path))
        self.assertEqual(curve["workload_kind"], "serving")
        self.assertEqual(curve["metric"], "gen_tokens_per_s (vllm)")
        self.assertEqual(curve["points"], 60)
        self.assertIsNotNone(curve["drop_step"])

        score = jtool("score", "--curve", str(curve_path), "--log", str(log))
        self.assertEqual(score["workload_kind"], "serving")
        self.assertEqual(score["ranked"][0], "kv_cache")
        by_cause = {c["cause"]: c for c in score["causes"]}
        self.assertEqual(by_cause["kv_cache"]["status"], "supported")
        self.assertEqual(by_cause["request_mix"]["status"], "contradicted")

    def test_sglang_serving_curve_and_request_mix_cause(self) -> None:
        log = self.tmp / "sglang.log"
        lines = []
        for i in range(1, 61):
            if i < 30:
                lines.append(
                    "Decode batch. #running-req: 16, #token: 4096, token usage: 0.40, "
                    "gen throughput (token/s): 950.0, #queue-req: 0\n"
                )
            else:
                lines.append(
                    "Decode batch. #running-req: 16, #token: 12288, token usage: 0.48, "
                    "gen throughput (token/s): 420.0, #queue-req: 0\n"
                )
        log.write_text("".join(lines))
        curve_path = self.tmp / "sglang_curve.json"
        curve = jtool("curve", "--log", str(log), "--out", str(curve_path))
        self.assertEqual(curve["workload_kind"], "serving")
        self.assertEqual(curve["metric"], "gen_tokens_per_s (sglang)")

        score = jtool("score", "--curve", str(curve_path))
        self.assertEqual(score["workload_kind"], "serving")
        by_cause = {c["cause"]: c for c in score["causes"]}
        self.assertEqual(by_cause["request_mix"]["status"], "supported")
        self.assertEqual(by_cause["kv_cache"]["status"], "contradicted")

    def test_serving_host_cpu_cause(self) -> None:
        log = self.tmp / "vllm_cpu.log"
        lines = []
        for i in range(1, 61):
            tps = 900.0 if i < 30 else 450.0
            lines.append(
                f"Avg prompt throughput: 1000.0 tokens/s, Avg generation throughput: {tps} tokens/s, "
                "Running: 16 reqs, Waiting: 0 reqs, GPU KV cache usage: 35.0%, Prefix cache hit rate: 40.0%\n"
            )
        log.write_text("".join(lines))
        curve_path = self.tmp / "cpu_curve.json"
        jtool("curve", "--log", str(log), "--out", str(curve_path))

        mon = self.tmp / "mon.csv"
        rows = ["t,gpu,sclk_mhz,temp_c,power_w,util_pct,vram_pct,throttle,ecc_uncorrectable,iowait_pct,proc_rss_mb"]
        for i in range(60):
            util = 92 if i < 30 else 58
            iow = 1.0 if i < 30 else 18.0
            rows.append(f"{1000 + i * 5},0,1800,65,300,{util},50.0,0,0,{iow},2048")
        mon.write_text("\n".join(rows) + "\n")

        score = jtool("score", "--curve", str(curve_path), "--monitor", str(mon), "--log", str(log))
        by_cause = {c["cause"]: c for c in score["causes"]}
        self.assertEqual(by_cause["host_cpu"]["status"], "supported")
        self.assertEqual(by_cause["kv_cache"]["status"], "contradicted")
        self.assertEqual(by_cause["throttle"]["status"], "contradicted")

    def test_serving_interventions(self) -> None:
        need = jtool("intervention", "--cause", "kv_cache")
        self.assertEqual(need["status"], "needs_arg")
        ready = jtool("intervention", "--cause", "kv_cache", "--arg", "max_num_seqs=16")
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["tag_suffix"], ":max_num_seqs=16")

        h_need = jtool("intervention", "--cause", "host_cpu")
        self.assertEqual(h_need["status"], "needs_arg")
        rm = jtool("intervention", "--cause", "request_mix")
        self.assertEqual(rm["status"], "ready")

    # --------------------------------------------------------- hang & OOM

    def test_diagnose_hang_collective_and_gpu_busy(self) -> None:
        log = self.tmp / "coll.log"
        log.write_text("[rank 3] ProcessGroupNCCL watchdog caught collective operation timeout in all_reduce\n")
        d = jtool("diagnose-hang", "--log", str(log))
        self.assertEqual(d["cause"], "collective_hang")
        self.assertIn(3, d["numbers"]["ranks_seen"])

        busy_log = self.tmp / "busy.log"
        busy_log.write_text("step 10 running\n")
        mon = self.tmp / "busy_mon.csv"
        rows = ["t,gpu,sclk_mhz,temp_c,power_w,util_pct,vram_pct,throttle,ecc_uncorrectable,iowait_pct,proc_rss_mb"]
        for i in range(10):
            rows.append(f"{1000 + i * 5},0,1800,72,400,99,60.0,0,0,0.5,2048")
        mon.write_text("\n".join(rows) + "\n")
        d2 = jtool("diagnose-hang", "--log", str(busy_log), "--monitor", str(mon))
        self.assertEqual(d2["cause"], "gpu_busy_hang")

        # Same busy GPUs, but the step counter moves in the tail: live run, not a hang.
        moving_log = self.tmp / "moving.log"
        moving_log.write_text("".join(f"10%|#| {s}/100000 [07:{s % 60:02d}<1:00, 24it/s]\n" for s in range(9700, 9712)))
        d3 = jtool("diagnose-hang", "--log", str(moving_log), "--monitor", str(mon))
        self.assertEqual(d3["cause"], "unknown_hang")
        self.assertTrue(d3["title"].startswith("No hang"))
        self.assertTrue(d3["numbers"]["tail_step_progress"])

    def test_diagnose_oom_fragmentation_capacity_and_host(self) -> None:
        frag = self.tmp / "frag.log"
        frag.write_text(
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 2.00 GiB. "
            "GPU 0 has a total capacity of 192.00 GiB of which 1.50 GiB is free. "
            "150.00 GiB is allocated by PyTorch, and 38.00 GiB is reserved by PyTorch but unallocated.\n"
        )
        df = jtool("diagnose-oom", "--log", str(frag))
        self.assertEqual(df["cause"], "gpu_fragmentation")
        self.assertTrue(df["can_test_expandable"])
        self.assertEqual(df["numbers"]["reserved_unallocated_gib"], 38.0)

        cap = self.tmp / "cap.log"
        cap.write_text(
            "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 4.00 GiB. "
            "GPU 0 has a total capacity of 192.00 GiB of which 200.00 MiB is free. "
            "189.00 GiB is allocated by PyTorch, and 300.00 MiB is reserved by PyTorch but unallocated.\n"
        )
        dc = jtool("diagnose-oom", "--log", str(cap))
        self.assertEqual(dc["cause"], "gpu_capacity")
        self.assertFalse(dc["can_test_expandable"])

        # Real MI350X run: 3.36 GiB unallocated against a 27 GiB request, 255 GiB allocated.
        # That is capacity, not fragmentation: unallocated is under 25% of the request.
        small_frag = self.tmp / "small_frag.log"
        small_frag.write_text(
            "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 27.16 GiB. "
            "GPU 0 has a total capacity of 287.98 GiB of which 27.25 GiB is free. "
            "255.51 GiB is allocated by PyTorch, and 3.36 GiB is reserved by PyTorch but unallocated.\n"
        )
        dsf = jtool("diagnose-oom", "--log", str(small_frag))
        self.assertEqual(dsf["cause"], "gpu_capacity")
        self.assertFalse(dsf["can_test_expandable"])

        host = self.tmp / "host.log"
        host.write_text("Out of memory: Killed process 12345 (python3)\n")
        dh = jtool("diagnose-oom", "--log", str(host))
        self.assertEqual(dh["cause"], "host_oom")

    def test_card_accepts_hang_and_oom_routes_and_renders_priors(self) -> None:
        for route in ("hang", "oom"):
            rdir = self.tmp / f"card-{route}"
            findings = self.tmp / f"findings-{route}.json"
            findings.write_text(json.dumps([{
                "id": route, "cause": route, "title": f"Test {route}", "claim": "details",
                "owner": "model owner", "self_check": True, "verification": {"reproduced": False},
            }]))
            triage = self.tmp / f"triage-{route}.json"
            triage.write_text(json.dumps({"route": route, "priors": [
                {"date": "2026-12-17", "run_id": "prev-1", "symptom": "old", "findings": {route: "verified"}}
            ]}))
            out = jtool("card", "--run-dir", str(rdir), "--findings", str(findings),
                        "--symptom", f"test {route}", "--route", route, "--triage", str(triage),
                        "--incidents", str(self.tmp / "incidents.jsonl"))
            self.assertEqual(out["findings"][route], "self_checked")
            self.assertIn("## Priors", (rdir / "report.md").read_text())

    def test_triage_routes_periodic_slowdown_log(self) -> None:
        out = jtool("triage", "--log", str(FIX / "periodic/train.log"), "--symptom", "spikes")
        self.assertEqual(out["route"], "slowdown")
        self.assertFalse(out["ambiguous"])

    def test_bridge_propagates_docker_gpus(self) -> None:
        disc = self.tmp / "discover.json"
        disc.write_text(json.dumps([{"name": "demo/m", "scripts": "scripts/demo/run.sh", "args": ""}]))
        man = self.tmp / "manifest.json"
        man.write_text(json.dumps({"built_images": {"k": {"model": "demo/m", "docker_image": "img:1"}}}))
        out_sh = self.tmp / "run.sh"
        jtool("bridge", "--discover", str(disc), "--build-manifest", str(man), "--tag", "demo/m",
              "--context", json.dumps({"docker_gpus": "0,1"}), "--repo", str(self.tmp), "--out", str(out_sh))
        text = out_sh.read_text()
        self.assertIn("HIP_VISIBLE_DEVICES=0,1", text)
        self.assertIn("ROCR_VISIBLE_DEVICES=0,1", text)


if __name__ == "__main__":
    unittest.main()
