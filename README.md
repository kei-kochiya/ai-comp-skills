# AI Competition Skills & Handbook 🏆

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![RAPIDS cuDF & cuML](https://img.shields.io/badge/RAPIDS-GPU%20Accelerated-76B900.svg)](https://rapids.ai/)
[![Kaggle Grandmaster Playbook](https://img.shields.io/badge/Playbook-KGMON%202026-gold.svg)](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/)

A curated, multi-platform repository of competitive machine learning knowledge (formerly `kaggle-skills`) distilled from winning solutions, post-mortems, and technical papers across **Kaggle, DrivenData, Solafune, AIcrowd, ACM RecSys, Codabench, CodaLab/MICCAI, Zalo AI**, and major scientific workshops (`95` competitions total).

- **Human Knowledge Base ([`Handbook/`](Handbook/README.md))**: Deep-dive competition post-mortems covering data forensics, architectures, CV discipline, ensembling, and anti-patterns.
- **Universal AI Agent Skills ([`.agent/skills/`](.agent/skills/))**: Auto-discovered Antigravity runbooks (`SKILL.md` + `references/`) containing **strictly transferable, cross-competition techniques** (competition-specific hacks stay in `Handbook/`).
- **Full Detailed Catalog ([`DETAILS.md`](DETAILS.md))**: Per-competition breakthrough tables, full cookbook index, and complete repository tree.
- **Portable Agent Guide ([`AGENTS.md`](AGENTS.md))**: Cross-machine, cross-agent operating manual for competing with or continuing to expand this repository without overwriting `.agent/skills/`.

---

## 📊 Coverage by Track

| Track | Entries | Core Scope | Catalog |
| :--- | :---: | :--- | :--- |
| **Tabular** | 21 | Forensics, FE, GBDTs, Tabular NNs, LLMs/TFMs, RecSys/LTR, impression leakage, UBP, survival, OOD DEL & calibration | [Details](DETAILS.md#tabular-competitions) |
| **RL & Simulation** | 6 + Starter | BC/PPO, asymmetric critics, executed-action labels, Rust/JAX engines, `64 KiB` NNUE, search & serving | [Details](DETAILS.md#reinforcement-learning--simulation-competitions) |
| **Computer Vision** | 20 | Regression, metric learning/re-ID, 2D/3D medical (`15s/4GB`), EO/SAR, video copy & spotting, 6-DoF pose & SfM | [Details](DETAILS.md#computer-vision-competitions) |
| **NLP & LLMs** | 19 | `100B+` MoE serving, coding-agent harnesses, SPRT, Web/KG/MM-RAG, `F5` NER, ontology EL, TTT, MT & non-LM looped | [Details](DETAILS.md#nlp--llm-reasoning-competitions) |
| **Time Series** | 9 | Temporal CV, kinematics, streaming finance, demand MAPE, quantiles/conformal, wearable IMU, pose & irregular curves | [Details](DETAILS.md#time-series--forecasting-competitions) |
| **Multimodal & Audio** | 16 | Bioacoustics/SED, source sep, OOD/dual/Audio-LLM ASR, EEG KL, ASL landmarks, 3D+T physics, climate, protein & RNA | [Details](DETAILS.md#multimodal-audio--science-competitions) |
| **Optimization & Compression** | 4 | Combinatorial packing, GPU/SIMD relaxation, neural-oracle permutation, LNS, ONNX circuits, code golf & factories | [Details](DETAILS.md#optimization--compression-competitions) |
| **Autonomous Workflows** | 1 | Multi-LLM competitive engineering & guardrails | [Guide](Handbook/workflows/llm-agentic-kaggle-workflow.md) |

---

## 🛠️ Agent Skills

Coding agents automatically discover skills inside `.agent/skills/` *(legacy `kaggle-*` directory names are retained for backward compatibility with existing paths/symlinks)*. Every skill follows **2026 `AgentSkills.io` / Antigravity 3-tier progressive disclosure** (`Use when` / `Do not use for` frontmatter, lean `SKILL.md` with `Core` vs. `Specialist` regime routing, and scoped `references/`) and enforces a **universal-only bar**.

| Skill | Scope | Entrypoint |
| :--- | :--- | :--- |
| **`kaggle-tabular-playbook`** | End-to-end tabular workflow: forensics, FE, OOF TE, GBDT/NN/LLM/TFM zoo, RecSys/LTR, UBP, OOD screening, survival & stacking | [`SKILL.md`](.agent/skills/kaggle-tabular-playbook/SKILL.md) |
| **`kaggle-rl-simulation`** | Simulation kickoff, heuristic/search/BC/RL selection, parity, evaluation, serving & `≤64 KiB` engine compression | [`SKILL.md`](.agent/skills/kaggle-rl-simulation/SKILL.md) |
| **`kaggle-cv-playbook`** | Dense foundation backbones, TTT/SSA, 2D/3D medical (`15s/4GB`), EO/SAR, video copy & spotting, 6-DoF pose & SfM | [`SKILL.md`](.agent/skills/kaggle-cv-playbook/SKILL.md) |
| **`kaggle-llm-reasoning-playbook`** | `100B+` MoE pruning/QAD/`TITO`, vLLM/SGLang/TIR, coding-agent harnesses, SPRT, Web/KG/MM-RAG, `F5` NER, ontology EL & non-LM looped | [`SKILL.md`](.agent/skills/kaggle-llm-reasoning-playbook/SKILL.md) |
| **`kaggle-time-series-playbook`** | Temporal/gap CV, ST encoders, streaming finance, quantiles & conformal calibration, IMU fusion, pose & landmark TFLite | [`SKILL.md`](.agent/skills/kaggle-time-series-playbook/SKILL.md) |
| **`kaggle-audio-signal-playbook`** | Cosine embedding distillation, capped soft PL, OpenVINO, source sep, dual-ASR, Audio-LLM LoRA soups, CTC & EEG KL | [`SKILL.md`](.agent/skills/kaggle-audio-signal-playbook/SKILL.md) |
| **`kaggle-scientific-optimization-playbook`** | PDE inversion, 3D+T point clouds, 1D climate emulators, ECG, DAG stacking, Best-of-K 3D, packing, oracle permutation & factories | [`SKILL.md`](.agent/skills/kaggle-scientific-optimization-playbook/SKILL.md) |
| **`kaggle-competition-distiller`** | SOP + zero-dependency [`verify_repo.py`](.agent/skills/kaggle-competition-distiller/scripts/verify_repo.py) for distilling multi-platform writeups with `Core`/`Specialist` gating | [`SKILL.md`](.agent/skills/kaggle-competition-distiller/SKILL.md) |

See [`DETAILS.md`](DETAILS.md#skill-cookbooks--references) for the complete list of cookbook references inside each skill, and [`Handbook/README.md`](Handbook/README.md) for entry templates and track taxonomy.

---

## 📄 License
MIT License. Feel free to use, adapt, and build upon these skills and handbook entries for your own AI competitions and AI agent systems.
