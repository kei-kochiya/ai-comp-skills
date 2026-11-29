# AGENTS.md — Portable Agent Operating Manual

This repository (`kaggle-skills`) is a dual-layer competitive machine learning knowledge base designed to work seamlessly across machines and AI coding agents (**Antigravity, Codex, Claude Code, Cursor**).

- **Do NOT overwrite or duplicate `.agent/skills/` here.** Native auto-discovered skills live under [`.agent/skills/`](.agent/skills/) (`SKILL.md` + `references/`). This root `AGENTS.md` is the portable router, continuation contract, and quality gate so any fresh session on any machine can immediately **compete with** or **expand** this repo without losing conventions.

---

## 1. Repository Architecture & Strict Separation Rule

| Layer | Path | Purpose | Inclusion Bar |
| :--- | :--- | :--- | :--- |
| **Landing Overview** | [`README.md`](README.md) | Short track counts & navigation | Keep concise (no giant tables) |
| **Detailed Catalog** | [`DETAILS.md`](DETAILS.md) | Full per-competition tables, cookbook index, repo tree | Must list every `Handbook/` & skill ref file |
| **Human Knowledge Base** | [`Handbook/`](Handbook/README.md) | Deep-dive competition post-mortems (`7` tracks + starter + workflow) | Exact scores, columns, shakeups, team names, verified Kaggle URLs, negative results |
| **Universal Agent Skills** | [`.agent/skills/`](.agent/skills/) | Actionable engineering playbooks & cookbooks (`8` skills, `27` refs) | **Strictly transferable cross-competition principles ONLY** |

### Strict Universal Skill Promotion Bar (Non-Negotiable)
- **Allowed in `.agent/skills/`**: Techniques that generalize across future competitions in the same track (CV schemes, loss/metric alignments, architectures, serving/memory patterns, verified universal anti-patterns).
- **Forbidden in `.agent/skills/`** *(keep strictly in `Handbook/`)*: Competition names, team names, dataset-specific column names, one-off external corpus quirks, or magic competition constants (the only allowed place for competition titles in a skill is the `Case Studies:` link footer pointing to `Handbook/`).

---

## 2. Mode A — Using This Repo to Compete on a New Kaggle Problem

When tasked with solving a Kaggle competition using this repo:

1. **Selective Routing (Never Read All Files):**
   - Read [`README.md`](README.md), [`DETAILS.md`](DETAILS.md), and [`Handbook/workflows/llm-agentic-kaggle-workflow.md`](Handbook/workflows/llm-agentic-kaggle-workflow.md) first.
   - Open **1 primary `SKILL.md`** in `.agent/skills/` matching the competition modality (`tabular`, `cv`, `nlp`, `time-series`, `audio`, `rl-simulation`, `scientific-optimization`).
   - Open **at most 2–3 `Handbook/` case studies** matched by **metric + data regime** (imbalance, small-N, noisy labels, group/time shift, inference cap) — not just surface topic.
   - Load individual `references/*.md` files only when entering the corresponding phase.
2. **Anti-Kitchen-Sink Discipline:**
   - Never apply synthetic/Playground recipes (digit/snap/radix/replica) unless local EDA confirms a synthetic generator.
   - Lock one shared `folds.npy` mirroring Private test mechanics (Group / Clustered-Group / Temporal / Site-Holdout) and never change folds mid-campaign.
   - Track every run in an `experiments.md` ledger (`ID | Hypothesis | Source | Fast/Fold0 CV | Full CV | Delta | Fold Std | KEEP/DROP`).
3. **Hypothesis-Driven Loop ("Explore Fast → Confirm Strictly"):**
   - Test **1 technique at a time** against the best checkpoint; drop immediately if Full CV does not improve (even if it won 1st place in another competition).
   - Fit all target-dependent transforms (TE, scaling, imputation, pseudo-labeling, calibration, stacking) strictly inside inner training folds.
   - Run an independent anti-leakage, seed-reproducibility, and runtime/submission-format audit before final submission.

---

## 3. Mode B — Expanding & Maintaining This Repo (Cross-Machine Continuation)

Follow [`.agent/skills/kaggle-competition-distiller/SKILL.md`](.agent/skills/kaggle-competition-distiller/SKILL.md) plus these operational guardrails:

### A. Competition Intake & Deduplication Criteria
1. **Deduplicate first**: Check `Handbook/<track>/`, [`DETAILS.md`](DETAILS.md), and [`Handbook/README.md`](Handbook/README.md) before researching.
2. **Settled & quantitative**: Prefer competitions closed **`> 1 month` ago** with finalized Private LB and rich Top-5/Top-10 writeups.
3. **Skip Hackathons & Classroom Tasks**: Exclude judged hackathons (no objective Private LB / CV ablations) and small classroom competitions.
4. **Community Competitions 5-Gate Filter** *(allow only elite community cups/workshops)*:
   - Quantitative metric + finalized Private LB.
   - Strong participation: `>= 200` teams (or `>= 100` teams for top scientific workshops like CLEF/CVPR/NeurIPS/MICCAI).
   - At least `2–3` detailed Top-5 Kaggle writeups reporting concrete CV/LB ablations.
   - Adds genuine universal value / fills a capability gap rather than repeating existing synthetic Playgrounds.
   - No game-breaking data leak that invalidates standard modeling lessons.

### B. Primary-Source Research & Browser Hygiene
- Verify every score, team count, metric, shakeup, and technique directly on primary Kaggle pages (`/overview`, `/data`, `/leaderboard`, `/writeups/*`, `/discussion/*`).
- Keep browser concurrency **calm (`<= 2` browser subagents/tabs concurrently)** to avoid rapid window switching and quota spikes (`429`).
- **Do NOT paginate multi-MB downloaded `.ipynb` files** (they are mostly base64-encoded PNG plots); extract findings from writeup text, comments, and structured summaries.
- Escape literal currency dollar signs as `\$` in Markdown prose (never inside backticks) so KaTeX math renders cleanly.

### C. Required Updates When Adding Competitions
1. Write `Handbook/<track>/<competition-slug>.md` with Competition DNA, Leaderboard/Shakeup table, Forensics/Validation, Modeling/FE/Ensembling breakthroughs, Verified Anti-Patterns, and Verified Solution URLs.
2. Distill **only** strictly universal patterns into the relevant `.agent/skills/<skill>/references/*.md` (creating a focused new cookbook only when a major sub-paradigm warrants it) and update `SKILL.md` routing + `Case Studies:` footer.
3. Synchronize all 3 catalog files:
   - [`README.md`](README.md) (keep short; update track counts & 1-line scopes)
   - [`DETAILS.md`](DETAILS.md) (add competition table rows, update cookbook summaries, update `Full Repository Structure` tree)
   - [`Handbook/README.md`](Handbook/README.md) (add competition table rows & `Handbook/` directory tree)

### D. Mandatory Pre-Commit Verification Gate
Before every `git commit` & `git push`, run an automated verification pass confirming:
- [ ] **0 broken relative links or GitHub-exact `#anchors`** across all `.md` files (remember GitHub slugging preserves double dashes for `A & B` → `a--b`).
- [ ] **0 local OS paths or local file-URI links** anywhere inside repository files.
- [ ] **0 single-competition leaks** inside `.agent/skills/` (outside `Case Studies:` / `Handbook/` links).
- [ ] **All Python fenced code blocks** in `.agent/skills/` pass `ast.parse(textwrap.dedent(...))`.
- [ ] **0 unlinked files**: every `Handbook/<track>/*.md` is referenced in both `DETAILS.md` and `Handbook/README.md`, and every `.agent/skills/*/references/*.md` is referenced in `DETAILS.md`.
- [ ] Track counts in `README.md` match actual file counts in `Handbook/`.

---

## 4. Current Coverage Snapshot & Optional Next Frontiers

As of the latest update (**65 competitions**, `108` Markdown files total):
- **Tabular (`17`)**: Playground S6E1–S6E10, ROGII Wellbore, CIBMTR Survival, March ML Mania 2026, Open Polymer 2025, UM MCTS Strength, OTTO RecSys, FlightRank 2025 (Community).
- **RL & Simulation (`5 + Starter`)**: Simulation Starter, Kaggriculture, Orbit Wars, Maze Crawler, Pokémon TCG, Lux AI Season 3.
- **Computer Vision (`12`)**: CSIRO Biomass, Recod.ai Forgery, RSNA Knee, Biohub Cell Tracking, Vesuvius Surface, RSNA Aneurysm, BYU Flagellar Motors, CZII CryoET, IMC 2025, Happywhale, HuBMAP Vasculature, Great Barrier Reef.
- **NLP & LLMs (`11`)**: AIMO3, Nemotron Reasoning, Deep Past Akkadian MT, Jigsaw Agile Rules, MAP Math, Make Data Count, WSDM Multilingual Arena, ARC Prize 2025, Konwinski Prize, AI Agent Security, Eedi Misconceptions.
- **Time Series (`8`)**: NFL BDB 2026, Jane Street Real-Time Market, Hull Tactical, CMI Sensor, MITSUI Commodity, MABe Mouse Behavior, Rohlik Orders Forecasting (Community), MALLORN Astronomical Classification (Community).
- **Multimodal & Audio (`9`)**: BirdCLEF+ 2026, CAFA 6, Stanford RNA 3D-2, PhysioNet ECG, Yale Geophysical FWI, Ariel Data Challenge 2025, Drawing with LLMs, Bengali.AI Speech ASR, ISIC 2024 Skin Cancer.
- **Optimization & Compression (`3`)**: Santa 2025 Tree Packing, NeuroGolf 2026, Google Code Golf 2025.
- **Autonomous Workflows (`1`)**: Multi-LLM Competitive Engineering Runbook.

### Suggested High-Value Future Additions (When Continuing on a New Machine)
1. **Newly settled 2026+ Featured/Research competitions** once closed > 1 month with Top-5 writeups.
2. **Sequence-to-Sequence Landmark CTC / Sign Language** (e.g., `asl-fingerspelling` — Squeezeformer + CTC/Seq2Seq).
3. **Video Action / Event Spotting & Audio Source Separation** (beyond static 2D tracking and bioacoustics/ASR).
4. **Multi-Table Relational / Graph & Causal / Uplift Tabular** (real-world multi-table joins and treatment-effect modeling).
5. **Optional Companion Starter Kit**: Extracting the most repeated verified utilities (CV/leakage checker, OOF Target Encoder, metric/calibration suite, submission guardrail) into a lightweight reusable code package while keeping `.agent/skills/` clean.
