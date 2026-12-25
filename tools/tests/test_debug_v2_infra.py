"""GPU-free unit tests for mad-debug v2 ledger, playbooks, and investigator agent."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COMMON = REPO / ".claude" / "skills" / "mad-common"
LEDGER = COMMON / "debug_ledger.py"
PLAYBOOKS = COMMON / "debug-playbooks"
INVESTIGATOR = REPO / ".claude" / "agents" / "mad-debug-investigator.md"


class TestDebugV2Infra(unittest.TestCase):
    def test_ledger_init_append_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run-123"
            subprocess.run(
                [sys.executable, str(LEDGER), "init",
                 "--run-dir", str(run_dir), "--run-id", "run-123",
                 "--tag", "pyt_huggingface_gpt2", "--route", "hang"],
                check=True, capture_output=True, text=True,
            )
            subprocess.run(
                [sys.executable, str(LEDGER), "append",
                 "--run-dir", str(run_dir), "--phase", "DIGEST",
                 "--classification", "collective_hang", "--evidence-level", "self_checked",
                 "--note", "rank 3 missing at all_reduce seq 412"],
                check=True, capture_output=True, text=True,
            )
            st = subprocess.run(
                [sys.executable, str(LEDGER), "status", "--run-dir", str(run_dir)],
                check=True, capture_output=True, text=True,
            )
            self.assertIn("run-123", st.stdout)
            self.assertIn("route=hang", st.stdout)
            self.assertIn("phase=DIGEST", st.stdout)
            self.assertIn("class=collective_hang", st.stdout)
            self.assertIn("level=self_checked", st.stdout)

            status_json = json.loads((run_dir / "status.json").read_text())
            self.assertEqual(status_json["milestones"], 2)
            ledger_md = (run_dir / "ledger.md").read_text()
            self.assertIn("**INIT**", ledger_md)
            self.assertIn("**DIGEST**", ledger_md)

    def test_playbooks_and_investigator_agent_exist(self) -> None:
        for name in ("hang.md", "oom.md", "perf.md", "serving.md"):
            p = PLAYBOOKS / name
            self.assertTrue(p.is_file(), f"missing playbook {p}")
            self.assertGreater(len(p.read_text().strip()), 100)
        self.assertTrue(INVESTIGATOR.is_file())
        text = INVESTIGATOR.read_text()
        self.assertIn("mad-debug-investigator", text)
        self.assertIn("debug-playbooks", text)


if __name__ == "__main__":
    unittest.main()
