"""Every MAD skill keeps the files amd/skills asks of a federated skill.

The catalog (https://github.com/amd/skills) vendors a skill folder as it is and
rejects one without a card and an eval dataset. This is the GPU-free subset of
its structural check, so a skill added here cannot lose federation quietly.
"""

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / ".claude" / "skills"
CARD_SECTIONS = ("Description", "Owner", "License")

# Skills that stay in this repo. primus-projection is the Expect step of the
# Claude-only mad-tune-search workflow and needs the scripts/Primus submodule,
# so it has no use in the catalog. mad-profiling and mad-slurm-multinode exist
# only on mad-rccl.
NOT_FEDERATED = {"primus-projection", "mad-profiling", "mad-slurm-multinode"}


def skill_dirs():
    return sorted(
        p
        for p in SKILLS.iterdir()
        if (p / "SKILL.md").is_file() and p.name not in NOT_FEDERATED
    )


class CatalogReadinessTest(unittest.TestCase):
    def test_the_skills_checked_are_exactly_the_ones_meant_for_the_catalog(self) -> None:
        self.assertEqual(
            {p.name for p in skill_dirs()},
            {
                "mad-add-model",
                "mad-benchmark",
                "mad-debug-numeric",
                "mad-generate-dockerfile",
                "mad-profile",
                "mad-report",
                "mad-tune",
                "mad-validate-examples",
                "mad-validate-model",
            },
        )

    def test_each_skill_has_a_card_with_three_filled_sections(self) -> None:
        for skill in skill_dirs():
            with self.subTest(skill=skill.name):
                card = (skill / "skill-card.md").read_text()
                for section in CARD_SECTIONS:
                    body = re.search(
                        rf"^## {section}\s*\n(.+?)(?=^## |\Z)", card, re.S | re.M
                    )
                    self.assertTrue(body and body.group(1).strip(), section)

    def test_each_skill_has_enough_evals_and_one_that_grades_behavior(self) -> None:
        for skill in skill_dirs():
            with self.subTest(skill=skill.name):
                data = json.loads((skill / "evals" / "evals.json").read_text())
                evals = data["evaluations"]
                positive = [e for e in evals if e["skill_should_trigger"] is True]
                negative = [e for e in evals if e["skill_should_trigger"] is False]
                self.assertGreaterEqual(len(positive), 3)
                self.assertGreaterEqual(len(negative), 2)
                self.assertTrue(
                    any(e.get("expected_behavior") or e.get("unexpected_behavior") for e in positive)
                )
                for e in negative:
                    self.assertLessEqual(set(e), {"id", "prompt", "skill_should_trigger", "note"})

    def test_eval_ids_are_unique_across_all_skills(self) -> None:
        seen = {}
        for skill in skill_dirs():
            data = json.loads((skill / "evals" / "evals.json").read_text())
            for e in data["evaluations"]:
                self.assertNotIn(e["id"], seen, f"{e['id']} in {skill.name} and {seen.get(e['id'])}")
                seen[e["id"]] = skill.name

    def test_each_skill_runs_its_evals_on_linux_only(self) -> None:
        for skill in skill_dirs():
            with self.subTest(skill=skill.name):
                text = (skill / "evals" / "machine.yml").read_text()
                self.assertIn("os: [Linux]", text)

    def test_a_workspace_fixture_named_by_an_eval_exists(self) -> None:
        for skill in skill_dirs():
            data = json.loads((skill / "evals" / "evals.json").read_text())
            for e in data["evaluations"]:
                if "workspace" in e:
                    with self.subTest(case=e["id"]):
                        self.assertTrue((skill / e["workspace"]).is_dir())


if __name__ == "__main__":
    unittest.main()
