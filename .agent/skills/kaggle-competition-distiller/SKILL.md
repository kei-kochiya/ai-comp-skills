---
name: kaggle-competition-distiller
description: >-
  Standard operating procedure to analyze, reverse-engineer, and distill winning AI competition solutions (Kaggle, AIcrowd, ACM RecSys, Codabench, DrivenData, Zalo AI, KDD/NeurIPS/CVPR/ISMIR workshops, and other quantitative platforms) into structured handbook documentation and universal reusable agent skills. Use whenever adding a new competition to the repository or extracting competitive machine learning takeaways.
---

# AI Competition Distiller Runbook

This skill outlines the exact workflow for an AI agent to ingest completed AI/ML competitions across platforms (writeups, papers, leaderboards, posters, notebooks, repositories) and distill them into `Handbook/` and `.agent/skills/`.

---

## 1. Pre-Flight Deduplication & Scope Check

Before researching a competition:
1. **Verify It Does Not Already Exist**: Check `Handbook/<track>/`, `Handbook/README.md`, and `DETAILS.md` to confirm the competition slug has not already been ingested.
2. **Prefer Settled Competitions**: Prioritize competitions that closed **> 1 month ago** with finalized leaderboards and substantive top-medal writeups.
3. **Inspect Full Primary Sources**: Read the official Overview, Data, Metric, Leaderboard, and the **full text** of the top 4–8 winning writeups (not just titles or snippets), recording exact Private/Public scores, rank shakeups, CV schemes, architectures, and reported negative results.

---

## 2. Technical Extraction Checklist

Verify each dimension during analysis:
- [ ] **Metric & Contract Nuances**: Exact formula, asymmetry/penalties, runtime/GPU/CPU caps, rerun or dual-run mechanics.
- [ ] **Data Dynamics & Shift**: Real vs. synthetic, train-vs-test distribution shift, metadata availability at test time, corrupted/outlier samples.
- [ ] **Modeling Breakthroughs**: Dominant backbones/architectures, representation tricks, loss functions, and what created real ensemble diversity.
- [ ] **Validation Reliability**: Grouped/temporal/test-aligned CV setup, CV–LB correlation, and root causes of Public-to-Private shakeup.
- [ ] **Empirical Negative Results**: Explicitly log hypotheses tested and rejected by medalists to prevent repeating dead ends.

---

## 3. Output Generation & Universal Skill Promotion Bar

### A. Create Handbook Report (`Handbook/<track>/<competition-slug>.md`)
Capture **all** competition details—including competition-specific data quirks, exact numbers, team standings, URLs, and negative results—inside the appropriate track folder (`tabular/`, `reinforcement-learning/`, `cv/`, `nlp/`, `time_series/`, `multimodal/`, `optimization/`).

### B. Update Catalog & Indexes
Keep the short landing page and detailed catalogs synchronized:
1. Update [`Handbook/README.md`](../../../Handbook/README.md) (competition table + directory tree).
2. Update [`DETAILS.md`](../../../DETAILS.md) (competition table + directory tree + skill cookbooks if skills changed).
3. Update [`README.md`](../../../README.md) (increment track count and list any newly created skill—keep `README.md` concise!).

### C. Codify Strictly Universal Skills (`.agent/skills/`) — Evidence-Tier & Anti-Bloat Gate
Follow the **3-tier progressive-disclosure standard** (`AgentSkills.io` / Antigravity):
1. **Level 1 (Frontmatter)**: `name` matches folder (`≤ 64` chars, lowercase hyphenated); `description` is third-person, `≤ 600` chars target (`1,024` hard cap), no `<` / `>`, with explicit `Use when ...` and `Do not use for ...` boundaries.
2. **Level 2 (`SKILL.md` — keep lean!)**: Target `≤ 150` lines (`500` hard cap). Never dump long summaries of every new competition into `SKILL.md` — add **one concise row** to the `## Quick Regime Routing` table pointing to a Level-3 `references/*.md` section, and append the link to `Case Studies:`.
3. **Evidence Tiers (prevent single-comp tricks from diluting core rules)**:
   - **`Core` (`≥ 2` independent competitions)**: Eligible for default checklists in `SKILL.md` and `references/`.
   - **`Specialist` (`1` competition / niche paradigm)**: Keep inside a scoped `references/*.md` section with explicit **`When / NOT for`** triggers and caveat conditions — never present as a blanket default.
   - **`Handbook`-only (NEVER promote)**: Single-competition hacks, team/column/dataset names, magic multipliers, ephemeral checkpoint names, or engine minor-version quirks (except concrete examples kept clearly separate from principles).
4. **Reconcile Contradictions Explicitly**: Whenever two competitions disagree (e.g., spectral indices helping vs. hurting, `FP32` vs. `BF16` state, FP filter helping `PQ` vs. hurting `mAP`/`F5`), state the **exact trigger condition** that decides between them.

### D. Automated Pre-Commit Verification
Run the bundled zero-dependency verifier from the repository root and confirm **0 issues** before committing:

```bash
uv run --no-project python .agent/skills/kaggle-competition-distiller/scripts/verify_repo.py
```
