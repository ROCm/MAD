"""GPU-free checks that the skills MAD means to federate into the AMD skills catalog
(https://github.com/amd/skills) meet that catalog's rules for a skill folder.

    python3 -m unittest tools/tests/test_skill_catalog_readiness.py

The rules come from amd/skills docs/skill-requirements.md and its importer: SKILL.md
limits, a skill-card.md and an evals/evals.json beside it, and a folder that stands
alone (no symlinks, no file over 100 KB, because the importer copies the folder as it
is and skips larger files). `skillscope structural` is the authoritative check; this
test keeps the same rules from regressing between catalog imports.
"""

import json
import re
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SKILLS_DIR = REPO / ".claude" / "skills"

# Skills that are ready to federate. Add a skill here only when it has a card, evals,
# and a "where it runs" note for the files it needs from a MAD checkout.
CATALOG_SKILLS = ("mad-report", "mad-validate-model")

MAX_FILE_BYTES = 100 * 1024
MAX_DESCRIPTION = 1024
MAX_BODY_LINES = 500


def frontmatter_and_body(path: Path) -> tuple:
    match = re.match(r"---\n(.*?)\n---\n(.*)\Z", path.read_text(), re.S)
    if not match:
        raise AssertionError(f"{path}: no frontmatter")
    return match.group(1), match.group(2)


class CatalogReadinessTest(unittest.TestCase):
    def test_skill_md_meets_the_catalog_limits(self) -> None:
        for skill in CATALOG_SKILLS:
            fm, body = frontmatter_and_body(SKILLS_DIR / skill / "SKILL.md")
            name = re.search(r"^name: (.+)$", fm, re.M)
            desc = re.search(r"^description: (.+)$", fm, re.M)
            self.assertTrue(name and name.group(1).strip() == skill, f"{skill}: name must match the folder")
            self.assertRegex(skill, r"^[a-z0-9]+(-[a-z0-9]+)*$")
            self.assertNotRegex(skill, r"anthropic|claude")
            self.assertTrue(desc and desc.group(1).strip(), f"{skill}: one-line description")
            self.assertLessEqual(len(desc.group(1)), MAX_DESCRIPTION, skill)
            self.assertLessEqual(len(body.splitlines()), MAX_BODY_LINES, skill)

    def test_skill_card_has_three_filled_sections(self) -> None:
        for skill in CATALOG_SKILLS:
            card = (SKILLS_DIR / skill / "skill-card.md").read_text()
            for section in ("Description", "Owner", "License"):
                body = re.search(rf"^## {section}\n\n(.+?)(?=\n## |\Z)", card, re.S | re.M)
                self.assertTrue(body and body.group(1).strip(), f"{skill}: {section}")

    def test_evals_meet_the_minimums_and_stay_consistent(self) -> None:
        seen = set()
        for skill in CATALOG_SKILLS:
            folder = SKILLS_DIR / skill
            evals = json.loads((folder / "evals" / "evals.json").read_text())["evaluations"]
            yes = [e for e in evals if e["skill_should_trigger"] is True]
            no = [e for e in evals if e["skill_should_trigger"] is False]
            self.assertGreaterEqual(len(yes), 3, skill)
            self.assertGreaterEqual(len(no), 2, skill)
            self.assertTrue(any(e.get("expected_behavior") or e.get("unexpected_behavior") for e in yes), skill)
            for e in no:
                self.assertLessEqual(set(e), {"id", "prompt", "note", "skill_should_trigger"}, e["id"])
            for e in evals:
                self.assertNotIn(e["id"], seen, f"duplicate id {e['id']}")
                seen.add(e["id"])
                if "workspace" in e:
                    self.assertTrue((folder / e["workspace"]).is_dir(), f"{skill}: workspace {e['workspace']}")

    def test_folder_stands_alone(self) -> None:
        for skill in CATALOG_SKILLS:
            for path in (SKILLS_DIR / skill).rglob("*"):
                self.assertFalse(path.is_symlink(), f"{path}: symlink inside a federated skill")
                if path.is_file():
                    self.assertLessEqual(path.stat().st_size, MAX_FILE_BYTES, f"{path}: not vendored")

    def test_catalog_files_are_not_git_ignored(self) -> None:
        # The root .gitignore ignores *.json and *.csv; evals.json and the fixture CSVs
        # must stay tracked, or a clean clone (CI) would not have them.
        files = []
        for skill in CATALOG_SKILLS:
            files += [SKILLS_DIR / skill / "skill-card.md", SKILLS_DIR / skill / "evals" / "evals.json"]
            files += [p for p in (SKILLS_DIR / skill / "evals").rglob("*") if p.is_file()]
        inside = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--is-inside-work-tree"],
                                capture_output=True, check=False)
        if inside.returncode != 0:
            self.skipTest("not a git checkout")
        for path in files:
            ignored = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", str(path)], check=False)
            self.assertEqual(ignored.returncode, 1, f"{path.relative_to(REPO)} is git-ignored")

    def test_catalog_skills_trigger_on_their_own(self) -> None:
        # The catalog's routing eval needs the skill to fire on its prompts, so an
        # explicit-only skill (disable-model-invocation: true) cannot be catalog-ready.
        for skill in CATALOG_SKILLS:
            fm, _ = frontmatter_and_body(SKILLS_DIR / skill / "SKILL.md")
            self.assertNotRegex(fm, r"(?m)^disable-model-invocation:\s*true", f"{skill}: explicit-only")

    def test_skill_says_what_to_do_without_a_mad_checkout(self) -> None:
        for skill in CATALOG_SKILLS:
            text = (SKILLS_DIR / skill / "SKILL.md").read_text()
            self.assertRegex(text, r"(?i)installed on its own", f"{skill}: missing installed-alone note")


if __name__ == "__main__":
    unittest.main()
