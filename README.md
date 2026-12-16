# AI Competition Skills & Handbook 🏆

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![RAPIDS cuDF & cuML](https://img.shields.io/badge/RAPIDS-GPU%20Accelerated-76B900.svg)](https://rapids.ai/)
[![Kaggle Grandmaster Playbook](https://img.shields.io/badge/Playbook-KGMON%202026-gold.svg)](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/)

A curated, multi-platform repository of competitive machine learning knowledge (formerly `kaggle-skills`) distilled from winning solutions, post-mortems, and technical papers across **Kaggle, AIcrowd, ACM RecSys, Codabench, Zalo AI**, and major scientific workshops.

- **Human Knowledge Base ([`Handbook/`](Handbook/README.md))**: Deep-dive competition post-mortems covering data forensics, architectures, CV discipline, ensembling, and anti-patterns.
- **Universal AI Agent Skills ([`.agent/skills/`](.agent/skills/))**: Auto-discovered Antigravity runbooks (`SKILL.md` + `references/`) containing **strictly transferable, cross-competition techniques** (competition-specific hacks stay in `Handbook/`).
- **Full Detailed Catalog ([`DETAILS.md`](DETAILS.md))**: Per-competition breakthrough tables, full cookbook index, and complete repository tree.
- **Portable Agent Guide ([`AGENTS.md`](AGENTS.md))**: Cross-machine, cross-agent operating manual for competing with or continuing to expand this repository without overwriting `.agent/skills/`.

---

## 📊 Coverage by Track

| Track | Entries | Core Scope | Catalog |
| :--- | :---: | :--- | :--- |
| **Tabular** | 18 | Forensics, FE, GBDTs, Tabular NNs, LLMs/TFMs, RecSys/LTR, universal user profiles, survival & calibration | [Details](DETAILS.md#tabular-competitions) |
| **RL & Simulation** | 5 + Starter | BC/PPO, asymmetric critics, executed-action labels, fast Rust/JAX engines, search & serving | [Details](DETAILS.md#reinforcement-learning--simulation-competitions) |
| **Computer Vision** | 12 | Regression, metric learning/re-ID, 2D det/instance seg, 3D volumetric/medical, SfM & backbones | [Details](DETAILS.md#computer-vision-competitions) |
| **NLP & LLMs** | 13 | Reasoning, agentic harnesses, SPRT voting, MM-RAG abstention, post-training, retrieval/reranking, TTT & MT | [Details](DETAILS.md#nlp--llm-reasoning-competitions) |
| **Time Series** | 8 | Temporal CV, kinematics, streaming finance, demand MAPE, wearable IMU, pose & irregular curves | [Details](DETAILS.md#time-series--forecasting-competitions) |
| **Multimodal & Audio** | 11 | Bioacoustics/SED, source separation, OOD/dual-ASR voice agents, protein DAGs, RNA 3D, ECG, 3D-TBP & physics | [Details](DETAILS.md#multimodal-audio--science-competitions) |
| **Optimization & Compression** | 3 | Combinatorial packing, GPU/SIMD relaxation, LNS, ONNX circuits, code golf & multi-LLM factories | [Details](DETAILS.md#optimization--compression-competitions) |
| **Autonomous Workflows** | 1 | Multi-LLM competitive engineering & guardrails | [Guide](Handbook/workflows/llm-agentic-kaggle-workflow.md) |

---

## 🛠️ Agent Skills

Coding agents automatically discover skills inside `.agent/skills/` *(legacy `kaggle-*` directory names are retained for backward compatibility with existing paths/symlinks)*. Every skill enforces a **universal-only bar**: techniques must generalize across competitions in their track, not overfit a single dataset.

| Skill | Scope | Entrypoint |
| :--- | :--- | :--- |
| **`kaggle-tabular-playbook`** | End-to-end tabular workflow: forensics, FE, OOF TE, GBDT/NN/LLM/TFM zoo, RecSys/UBPs, survival, calibration & stacking | [`SKILL.md`](.agent/skills/kaggle-tabular-playbook/SKILL.md) |
| **`kaggle-rl-simulation`** | Simulation kickoff, heuristic/search/BC/RL selection, parity, evaluation & submission serving | [`SKILL.md`](.agent/skills/kaggle-rl-simulation/SKILL.md) |
| **`kaggle-cv-playbook`** | Dense foundation backbones (`DINOv3`), TTT/SSA, 2D/2.5D MIL vs 3D vessel `nnU-Net`, 3D+T tracking, topology & 3D keypoints | [`SKILL.md`](.agent/skills/kaggle-cv-playbook/SKILL.md) |
| **`kaggle-llm-reasoning-playbook`** | FP8 vLLM/SGLang/TIR serving, agentic harnesses, SPRT voting, MM-RAG abstention, Trainable-Trace/per-part SFT, exact LoRA soup & retrieval | [`SKILL.md`](.agent/skills/kaggle-llm-reasoning-playbook/SKILL.md) |
| **`kaggle-time-series-playbook`** | Temporal/gap CV, ST encoders, streaming financial online learning, risk targeting, wearable IMU fusion & pose segmentation | [`SKILL.md`](.agent/skills/kaggle-time-series-playbook/SKILL.md) |
| **`kaggle-audio-signal-playbook`** | Cosine embedding distillation, zero-KD diversity, capped soft PL, OpenVINO CPU serving, source separation (`BS-RoFormer`) & dual-ASR fusion | [`SKILL.md`](.agent/skills/kaggle-audio-signal-playbook/SKILL.md) |
| **`kaggle-scientific-optimization-playbook`** | Forward-operator PDE inversion, ECG signal digitization, DAG stacking, Best-of-K 3D portfolios, GPU/SIMD packing & MCKP agent factories | [`SKILL.md`](.agent/skills/kaggle-scientific-optimization-playbook/SKILL.md) |
| **`kaggle-competition-distiller`** | SOP for distilling winning multi-platform competition writeups into `Handbook/` entries and strictly universal skills | [`SKILL.md`](.agent/skills/kaggle-competition-distiller/SKILL.md) |

See [`DETAILS.md`](DETAILS.md#skill-cookbooks--references) for the complete list of cookbook references inside each skill, and [`Handbook/README.md`](Handbook/README.md) for entry templates and track taxonomy.

---

## 📄 License
MIT License. Feel free to use, adapt, and build upon these skills and handbook entries for your own Kaggle competitions and AI agent systems.
