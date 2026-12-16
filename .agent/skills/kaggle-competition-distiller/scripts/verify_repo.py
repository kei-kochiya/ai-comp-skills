#!/usr/bin/env python3
"""Pre-commit verification gate for ai-comp-skills (zero external dependencies).

Run from repo root:
    uv run --no-project python .agent/skills/kaggle-competition-distiller/scripts/verify_repo.py
"""
from __future__ import annotations

import ast
import os
import re
import sys
import textwrap
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[4]

# Competition/team/column terms forbidden inside .agent/skills/ (outside Case Studies footers).
FORBIDDEN_SKILL_TERMS = [
    r"\bsubreddit\b",
    r"\bBioMassters\b",
    r"\bKelp Wanted\b",
    r"\bSNOMED\b",
    r"\bIceCube\b",
    r"\bClimSim\b",
    r"\bBELKA\b",
    r"\bAMA014\b",
    r"\bEB-NeRD\b",
    r"\bShopBench\b",
    r"\bFLARE\s*2023\b",
    r"\bVSC22\b",
    r"\bPose Bowl\b",
    r"\bPasketti\b",
    r"\bBundesliga\b",
    r"\bARC-AGI\b",
    r"\bmdlARC\b",
    r"\bAlexNot\b",
    r"\bOPINE-World\b",
    r"\bPRO-LONG\b",
    r"\bTufa Labs\b",
    r"\bFields Model\b",
    r"\bDataMate\b",
    r"\bLifeMate\b",
    r"\bTrustedAI\b",
    r"\bKaggriculture\b",
    r"\bHappywhale\b",
    r"\bVesuvius\b",
    r"\bBiohub\b",
    r"\bHuBMAP\b",
    r"\bBirdCLEF\b",
    r"\bAIMO3\b",
    r"\bKonwinski\b",
    r"\bCIBMTR\b",
    r"\bChris Deotte\b",
    r"\bcdeotte\b",
    r"/kaggle/working",
    r"/kaggle/input",
]

OS_PATH_PATTERNS = [
    r"file://",
    r"[A-Za-z]:\\Users\\",
    r"/Users/[A-Za-z0-9_.-]+/",
    r"/home/[A-Za-z0-9_.-]+/",
]

TRACK_DIRS = [
    "tabular",
    "reinforcement-learning",
    "cv",
    "nlp",
    "time_series",
    "multimodal",
    "optimization",
]


def github_slug(heading: str) -> str:
    text = heading.strip().lower()
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_~]", "", text)
    # Remove punctuation except spaces, hyphens, and word chars (preserves double dashes for 'a & b').
    out = []
    for ch in text:
        if ch.isalnum() or ch in (" ", "-", "_"):
            out.append(ch)
    return "".join(out).strip().replace(" ", "-")


def strip_code_fences(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.S)


def collect_anchors(md_path: Path) -> set[str]:
    text = strip_code_fences(md_path.read_text(encoding="utf-8", errors="replace"))
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.+?)\s*#*$", line)
        if not m:
            continue
        base = github_slug(m.group(1))
        if not base:
            continue
        idx = counts.get(base, 0)
        counts[base] = idx + 1
        anchors.add(base if idx == 0 else f"{base}-{idx}")
    return anchors


def check_dollar_balance(text: str) -> list[int]:
    """Return 1-based line numbers with unbalanced unescaped '$' outside code/display math."""
    bad: list[int] = []
    in_fence = False
    in_display = False
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if s == "$$":
            in_display = not in_display
            continue
        if in_display:
            continue
        # Remove inline code spans and inline $$...$$.
        clean = re.sub(r"`[^`]*`", "", line)
        clean = re.sub(r"\$\$.*?\$\$", "", clean)
        dollars = re.findall(r"(?<!\\)\$", clean)
        if len(dollars) % 2 == 1:
            bad.append(i)
    return bad


def main() -> int:
    md_files = sorted(ROOT.rglob("*.md"))
    md_files = [p for p in md_files if ".git" not in p.parts]
    anchor_cache = {p: collect_anchors(p) for p in md_files}
    errors: list[str] = []

    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    py_fence_re = re.compile(r"```python\s*\n(.*?)```", re.S)
    py_ok = 0

    for p in md_files:
        rel = p.relative_to(ROOT).as_posix()
        raw = p.read_text(encoding="utf-8", errors="replace")
        no_fence = strip_code_fences(raw)

        # 1. Local OS paths (skip this doc's own rule mentions if none match)
        for pat in OS_PATH_PATTERNS:
            for m in re.finditer(pat, raw):
                ln = raw[: m.start()].count("\n") + 1
                errors.append(f"OS_PATH {rel}:{ln}: {m.group(0)}")

        # 2. Relative links & anchors
        for m in link_re.finditer(no_fence):
            target = m.group(1).strip().split()[0]
            if re.match(r"^(https?|mailto|conversation):", target):
                continue
            path_part, _, frag = target.partition("#")
            path_part = unquote(path_part)
            dest = (p.parent / path_part).resolve() if path_part else p.resolve()
            if not dest.exists():
                errors.append(f"BROKEN_LINK {rel} -> {target}")
                continue
            if frag and dest.is_file() and dest.suffix == ".md":
                if frag not in anchor_cache.get(dest, set()):
                    errors.append(f"BROKEN_ANCHOR {rel} -> {target}")

        # 3. Escaped \$ inside actual inline backtick spans (except AGENTS.md rule line)
        if rel != "AGENTS.md":
            in_fence = False
            for ln_no, line in enumerate(raw.splitlines(), 1):
                if line.strip().startswith("```"):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                parts = line.split("`")
                for span in parts[1::2]:
                    if re.search(r"\\\$", span):
                        errors.append(f"ESCAPED_DOLLAR_IN_CODE {rel}:{ln_no}: `{span[:40]}`")

        # 4. Unbalanced $ per line
        for ln in check_dollar_balance(raw):
            errors.append(f"ODD_DOLLAR {rel}:{ln}")

        # 5. Skill-specific checks
        if rel.startswith(".agent/skills/"):
            for m in py_fence_re.finditer(raw):
                code = textwrap.dedent(m.group(1))
                try:
                    ast.parse(code)
                    py_ok += 1
                except SyntaxError as exc:
                    errors.append(f"PY_SYNTAX {rel}: {exc}")

            # Strip Case Studies footer lines and Handbook markdown links before leak check.
            check_lines = []
            for ln_no, line in enumerate(raw.splitlines(), 1):
                if line.lstrip().startswith("- Case Studies:"):
                    continue
                if "Handbook/" in line and "](" in line:
                    continue
                check_lines.append((ln_no, line))
            if not rel.startswith(".agent/skills/kaggle-competition-distiller/"):
                for ln_no, line in check_lines:
                    for pat in FORBIDDEN_SKILL_TERMS:
                        if re.search(pat, line, re.I):
                            errors.append(f"SKILL_LEAK {rel}:{ln_no} matched {pat}")

    # 6. Skill frontmatter spec (AgentSkills.io)
    skills_dir = ROOT / ".agent" / "skills"
    skill_mds = sorted(skills_dir.glob("*/SKILL.md"))
    for sm in skill_mds:
        folder = sm.parent.name
        txt = sm.read_text(encoding="utf-8", errors="replace")
        m = re.match(r"^---\r?\n(.*?)\r?\n---", txt, re.S)
        if not m:
            errors.append(f"FRONTMATTER_MISSING {folder}")
            continue
        fm = m.group(1)
        nm = re.search(r"^name:\s*(.+)$", fm, re.M)
        name = nm.group(1).strip().strip("\"'") if nm else ""
        if name != folder or len(name) > 64 or not re.match(r"^[a-z0-9-]+$", name):
            errors.append(f"FRONTMATTER_NAME {folder}: {name!r}")
        dm = re.search(r"^description:\s*(>-?|\|-?)?\s*(.*?)(?=^\w+:|\Z)", fm, re.M | re.S)
        desc = " ".join(dm.group(2).split()) if dm else ""
        if not desc or len(desc) > 1024 or "<" in desc or ">" in desc:
            errors.append(f"FRONTMATTER_DESC {folder}: len={len(desc)}")

    # 7. Unlinked Handbook entries & skill refs
    details = (ROOT / "DETAILS.md").read_text(encoding="utf-8", errors="replace")
    hb_readme = (ROOT / "Handbook" / "README.md").read_text(encoding="utf-8", errors="replace")
    comp_counts: dict[str, int] = {}
    for td in TRACK_DIRS:
        files = sorted((ROOT / "Handbook" / td).glob("*.md"))
        comps = [f for f in files if f.name != "simulation-competition-starter.md"]
        comp_counts[td] = len(comps)
        for f in files:
            sub = f"{td}/{f.name}"
            if sub not in details:
                errors.append(f"UNLINKED_DETAILS Handbook/{sub}")
            if sub not in hb_readme:
                errors.append(f"UNLINKED_HB_README Handbook/{sub}")

    ref_files = sorted(skills_dir.glob("*/references/*.md"))
    for rf in ref_files:
        rel = rf.relative_to(ROOT).as_posix()
        parent_sm = (rf.parent.parent / "SKILL.md").read_text(encoding="utf-8", errors="replace")
        if rf.name not in details:
            errors.append(f"UNLINKED_REF_DETAILS {rel}")
        if rf.name not in parent_sm:
            errors.append(f"UNLINKED_REF_SKILL {rel}")

    total_comps = sum(comp_counts.values())
    print(f"Scanned: {len(md_files)} .md | {total_comps} comps | {len(skill_mds)} skills | {len(ref_files)} refs | {py_ok} py blocks")
    print("Track counts:", comp_counts)
    if errors:
        print(f"FAIL: {len(errors)} issue(s):")
        for e in errors[:80]:
            print("  -", e)
        if len(errors) > 80:
            print(f"  ... and {len(errors) - 80} more")
        return 1
    print("PASS: 0 issues found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
