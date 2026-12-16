# Amazon KDD Cup 2024 (ShopBench): Multi-Task Online Shopping LLM Post-Mortem

> **Competition**: [Amazon KDD Cup 2024 — Multi-Task Online Shopping Challenge for LLMs](https://www.aicrowd.com/challenges/amazon-kdd-cup-2024-multi-task-online-shopping-challenge-for-llms) (*ShopBench*; AIcrowd; Phase 2 closed Jul 10, 2024; KDD '24 Workshop, Aug 25–29, 2024, Barcelona)  
> **Platform**: AIcrowd (organized by Amazon Search; GitLab code submission, max `100 GB`)  
> **Participation & Prize**: **`508` teams** (`1,863` users, `9,095` submissions) · **`$41,500`** (`$31,000` cash + `$10,500` AWS credits across 5 tracks)  
> **Track**: Low-Resource Multi-Task LLM Instruction Tuning (`96` dev examples → `57` tasks), Synthetic Data, WiSE-FT LoRA Merging & Calibrated 4-Bit vLLM Serving  
> **Benchmark & Scale**: `57` e-commerce tasks spanning **`20,598`** total questions across `~13,300` products, `400` categories, `1,032` attributes, `~11,200` reviews, and `~4,500` queries *(Phase 2 evaluated **`11,720`** questions: T1 `6,102`, T2 `1,896`, T3 `2,373`, T4 `1,349`, T5 all `11,720`)*. **Zero official training data** — only **`96` example questions covering `18` of `57` tasks** were released!  
> **Hardware & Runtime Caps**: Phase 1: `2× NVIDIA T4`; Phase 2: **`4× NVIDIA T4 (16 GB each, 64 GB total)`**. Phase 2 wall-clock caps: **T1 `70 min`**, **T2 `20 min`**, **T3 `30 min`**, **T4 `20 min`**, **T5 `140 min`**.  
> **5 Tracks & Task Metrics**: Each question scored in `[0, 1]` (unparseable = `0`); track score = question mean; overall rank = **sum of ranks across all 5 tracks** (lower is better):
> - *Tracks*: **T1** Shopping Concept Understanding (`27` tasks), **T2** Shopping Knowledge Reasoning (`8`), **T3** User Behavior Alignment (`15`), **T4** Multi-lingual Abilities (`7`), **T5** All-Around Overall (T1–T4).
> - *Metrics by task type*: Multiple Choice (**Accuracy**), Ranking (**nDCG**), NER (**Micro-F1**), Retrieval (**Hit@3**), Generation (**ROUGE-L / BLEU / sentence-embedding cosine**).

---

## 1. Official Final Leaderboard (`arXiv:2408.04658` Table 3)

| Overall Rank | Team *(Affiliation)* | Rank-Sum ↓ | T1 *(Concepts)* | T2 *(Reasoning)* | T3 *(Behavior)* | T4 *(Multilingual)* | T5 *(Overall)* | Primary Paper / Code |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 🥇 **1st** | **`Team_NVIDIA`** *(NVIDIA)* | **`5`** *(swept all 5!)* | **`0.8334`** | **`0.7909`** | **`0.7461`** | **`0.7609`** | **`0.7883`** | [arXiv:2408.04658](https://arxiv.org/abs/2408.04658) |
| 🥈 **2nd** | **`AML_LabCityU`** | `13` | `0.825` | `0.781` | `0.728` | `0.715` | `0.782` | — |
| 🥉 **3rd** | **`shimmering_as_the_stars`** *(LLaSA; ZJU/PKU/HIT/HKUST-GZ; Best Student)* | `18` | `0.824` *(3rd)* | `0.747` | `0.713` | `0.735` *(2nd)* | `0.763` *(3rd)*\* | [arXiv:2408.02006](https://arxiv.org/abs/2408.02006) · [Data](https://github.com/suyan-liang/EshopInstruct) |
| **4th** | **`CM_RLLM`** | `29` | `0.823` | `0.728` | `0.722` | `0.690` | `0.773` | — |
| **5th** | **`ZJU_AI4H`** *(EC-Guide; ZJU-UIUC)* | `33` | `0.791` | `0.784` *(2nd)* | `0.694` | `0.706` | `0.746` *(5th)* | [arXiv:2408.02970](https://arxiv.org/abs/2408.02970) · [GitHub](https://github.com/fzp0424/EC-Guide-KDDUP-2024) |

*\*Note: `arXiv:2408.02006` Table 3 reports T5 = `0.763` (matching NVIDIA's Table 3), while its Table 4 prints an overall value of `0.844`.*

---

## 2. Core Winning Breakthroughs

### 2.1 Base-Model Selection & Zero-Shot vs. Fine-Tuning (`Team_NVIDIA`, #1)
- **Zero-shot sweep before heavy SFT** (`arXiv:2408.04658` Table 4):

| Base Model *(Zero-Shot)* | T1 | T2 | T3 | T4 | T5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Bagel-34B-v0.5` | `0.7007` | `0.6609` | `0.6339` | `0.5871` | `0.6834` |
| `Smaug-72B` | `0.7178` | — | `0.6564` | `0.6484` | `0.6975` |
| `LLaMA3-70B` | `0.7806` | `0.6532` | `0.6658` | `0.6237` | `0.7183` |
| **`Qwen2-72B-Instruct`** | **`0.7982`** | `0.6407` | **`0.7193`** | **`0.6918`** | **`0.7486`** *(4th on T5 zero-shot!)* |

- **Fine-tuning gain (`Qwen2-72B-Instruct`, QLoRA 4-bit BF16, `r=64, α=32, dropout=0.05, lr=2e-4`, answer-token-only SFT loss, `~24 h` on `8× A100 80GB`)**: T1 `0.7982 → 0.8334`, **T2 `0.6407 → 0.7909` (`+0.1502`!)**, T3 `0.7193 → 0.7461`, T4 `0.6918 → 0.7609`, T5 `0.7486 → 0.7883`.

### 2.2 Closing the `96 → 57`-Task Data Gap (Public + Synthetic + General Anchor Mix)
- **NVIDIA (`502,435` samples across `38` subsets)**: Mixed public e-commerce datasets (`Amazon-M2`, `Amazon Reviews 2023`, `ECInstruct`, `ESCI`) with **large general-knowledge anchors** (**`MMLU` `115,700`**, **`Alpaca-Cleaned` `51,760`**) to prevent forgetting across the `39` unseen tasks! Built `3` synthetic pipelines via `LLaMA3-70B` & `GPT-4`: (1) rephrasing/combining `ECInstruct` product fields, (2) extracting labels first via LLM then rendering prompts, and (3) generating varied MCQs from `ESCI` (`Exact` = answer; `Substitute/Complement/Irrelevant` = hard distractors).
- **LLaSA (`~65,000` `EshopInstruct`)**: Combined `ECInstruct`, `ESCI`, `Amazon-M2`, `Amazon Reviews 2023`, `OA-Mine/AE-110K`, `Amazon-Category`, GPT-4 few-shot CoT for T2/T3, and Self-Instruct seeded on the `96` dev examples (GPT-3.5 generation → GPT-4 judge filtering) + multilingual samples.
  - *Dataset ablation on `Qwen2-72B GPTQ-int4` (`arXiv:2408.02006` Table 3)*: Base (`0.786 / 0.716 / 0.706 / 0.654 / 0.722`) → `+ ECInstruct` (`0.801 / 0.719 / 0.703 / 0.686 / 0.747`) → **`+ EshopInstruct` (`0.824 / 0.747 / 0.713 / 0.735 / 0.763`)**.
- **EC-Guide (`74,704` examples, `24` subtasks)**: Expanded the `96`-example dev set **`96 → 506`** via **option reordering & segment sampling**; added `IntentionQA`, `PFE`, `McAuley PQA`, `Flores`, `GSM8K+CommonsenseQA` (`7,184` with rationales), and Indonesian NER.
  - *Task-ratio ablation on `Yi-1.5-34B INT4` (`arXiv:2408.02970` Table 3)*: Full `74,704` (`0.31:0.23:0.30:0.05:0.10`) scored best on T5 (`0.7462`, T2 `0.7487`), whereas a **smaller `15,764` reasoning-heavy subset** (`0.40` T2 ratio) jumped T2 to **`0.7834`** (`+0.0347`, #2 overall in T2!) while dipping T5 to `0.7386`.
  - *Targeted CoT routing*: Checking digit-count to trigger `"Let's think step by step."` boosted Round 1 T2 **`0.7417 → 0.7908` (`+0.0491`)** without blowing the `20 min` budget on easy tasks.

### 2.3 `WiSE-FT` + Multi-Adapter LoRA Merging (`Team_NVIDIA`, #1)
- Because `4× T4` (`64 GB` total) and `20–140 min` caps permit **only 1 quantized 72B model (`~40 GB` 4-bit)** per track, NVIDIA combined base robustness + multiple specialized LoRA subsets (`v7` `417k`, `v8` `462k`, `v7b` `152k`, `v9b` `40k`) in **weight space** ($B + w_1 M_1 + w_2 M_2$, Table 6):

| Track | Single `WiSE-FT` (`B + w₁M₁`) | + 2nd Adapter (`+ w₂M₂`) | Gain |
| :--- | :---: | :---: | :---: |
| **T1** | `0.56·v8` → `0.831` | `+ 0.75·v9b` → **`0.833`** | `+0.002` |
| **T2** | `1.00·v7` → `0.787` | `+ 0.50·v7b` → **`0.791`** | `+0.004` |
| **T3** | `0.56·v8` → `0.742` | `+ 0.25·v9b` → **`0.746`** | `+0.004` |
| **T4** | `1.00·v7` → `0.758` | `+ 0.50·v7b` → **`0.761`** | `+0.003` |
| **T5** | `0.56·v8` → `0.787` | `+ 0.25·v9b` → **`0.788`** | `+0.001` |

### 2.4 In-Domain 4-Bit Quantization Calibration & Constrained Logits (`#1`, `#5`)
- **In-domain calibration is mandatory for INT4!** (`EC-Guide`, `Yi-1.5-34B`, `arXiv:2408.02970` Table 2):
  - Unquantized (`16.04 GB/GPU`, OOM/unable to run in R2): T2 Dev **`0.7968`**, T5 Dev **`0.7583`**.
  - GPTQ INT4 calibrated on **generic C4** (`4.55 GB/GPU`): **collapsed** to T2 Dev **`0.6562` (`-0.1406`!)**, T5 Dev **`0.7017` (`-0.0566`)**.
  - GPTQ INT4 calibrated on **`1,846` balanced in-domain examples** (`4.55 GB/GPU`): recovered to T2 Dev **`0.7500`** (R2 `0.7452`), T5 Dev **`0.7403`** (R2 `0.7323`).
- **AWQ vs. GPTQ & serving** (`NVIDIA`): AWQ 4-bit calibrated on the `96` dev questions (`~1.5 h` on `1× A100`) matched GPTQ in speed and accuracy; note `Qwen2-72B` required zero-padding unquantized weights for AWQ+vLLM compatibility.
- **Task-specific Logits Processors** (`NVIDIA`): Because unparseable text receives `0`, constrained MC/ranking/retrieval generation strictly to valid digits/commas and **boosted prompt-token logits for NER** so extractive spans stay verbatim in the source text.

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Out-of-domain C4 calibration for GPTQ INT4** (`EC-Guide`) | T2 Dev **`0.7968 → 0.6562` (`-0.1406`)**; T5 Dev **`0.7583 → 0.7017`** | Activation statistics on C4 prose diverge sharply from structured multi-choice/JSON/numerical shopping prompts; always calibrate AWQ/GPTQ on balanced in-domain data. |
| **Raw `ECInstruct` SFT alone on `Qwen2-72B`** (`LLaSA`) | Hurt T3 (`0.706 → 0.703`) and scored poorly on generation tasks | Narrow instruction templates and noisy labels; curating diverse `EshopInstruct` (`+ CoT` + multilingual) lifted T5 `0.747 → 0.763` and T4 `0.686 → 0.735`. |
| **Pooling all `74,704` samples blindly for T2 reasoning** (`EC-Guide`) | **`0.7487`** vs. **`0.7834`** with reasoning-weighted `15,764` subset | Severe negative transfer / inter-task mixture trade-off when non-reasoning tasks dilute a specialized reasoning track. |
| **Unquantized `34B` on `4× T4`** (`EC-Guide`) | `16.04 GB/GPU` — could not finish Round 2 | Zero headroom left for KV-cache and activations on 16 GB T4s; in-domain calibrated INT4 (`4.55 GB/GPU`) unlocked high-throughput vLLM batching. |
| **Logits processors in Phase 2** (`NVIDIA`) | Diminishing returns vs. Phase 1 | Larger, well-SFT'd 72B models already adhered tightly to format instructions (still critical safety net for smaller models and exact parsing). |

---

## 4. Verified Primary Sources
- **1st Place (`Team_NVIDIA`)**: Deotte et al., *Winning Amazon KDD Cup'24* ([arXiv:2408.04658](https://arxiv.org/abs/2408.04658))
- **3rd Place (`shimmering_as_the_stars` / LLaSA)**: Zhang et al., *LLaSA: Large Language and E-Commerce Shopping Assistant* ([arXiv:2408.02006](https://arxiv.org/abs/2408.02006)) · [EshopInstruct GitHub](https://github.com/suyan-liang/EshopInstruct)
- **5th Place / 2nd T2 (`ZJU_AI4H` / EC-Guide)**: Feng et al., *EC-Guide: A Comprehensive E-Commerce Guide for Instruction Tuning and Quantization* ([arXiv:2408.02970](https://arxiv.org/abs/2408.02970)) · [GitHub](https://github.com/fzp0424/EC-Guide-KDDUP-2024)
