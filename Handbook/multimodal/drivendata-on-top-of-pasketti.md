# DrivenData — On Top of Pasketti: Children's Word & Phonetic ASR Post-Mortem

> **Competition**: [On Top of Pasketti: Children's Speech Recognition Challenge](https://www.drivendata.org/competitions/group/childrens-asr-competition/) *(DrivenData; completed Apr 2026)*  
> **Platform**: DrivenData *(network-isolated Docker, CUDA 12.6)*  
> **Participation & Prize**: **`828` joined** overall (`2,100+` total subs) · **`$120,000`** prize pool (`$70k` Word / `$50k` Phonetic)  
> **Track**: Speech Recognition (Children's Word & IPA Phonetic ASR), Multi-Modal Audio-LLM Model Soups, N-Best Candidate Reranking & Noisy-Speech Robustness  
> **Tracks, Dataset & Runtime Caps**: **NVIDIA A100 `80 GB`**, **`2 h` max inference**.
> - **Word Track** ([`#308`](https://www.drivendata.org/competitions/308/childrens-word-asr/), `696` joined, `1,542` subs): `~95k` DrivenData utterances + `~255k` TalkBank external children's speech (`~341k–350k` total); **`220,000`** test utterances. Scored by **WER** ↓ *(after Whisper English Text Normalizer; bonus metric: **Noisy WER** ↓)*.
> - **Phonetic Track** ([`#309`](https://www.drivendata.org/competitions/309/childrens-phonetic-asr/), `430` joined, `684` subs): `~77k` utterances (`~5×` less training data than Word track); **`53–54` IPA tokens**; **`77,000`** test samples. Scored by **IPA-CER** (PER) ↓ *(after Unicode normalization to valid IPA characters)*.

---

## 1. Official Final Leaderboard (`drivendataorg/on-top-of-pasketti`)

### Word Track (WER ↓ / Noisy WER ↓)
| Rank | Winner | Final WER ↓ | Noisy WER ↓ | Core Model / Ensembling |
| :---: | :--- | :---: | :---: | :--- |
| 🥇 **1st** *(+ Noisy Bonus)* | **`ktrw`** | **`0.1937`** | `0.4950` | `Qwen3-ASR-1.7B` LoRA 2-stage weight avg (`4` quality-filtered subsets) + Parakeet CER/WER filter |
| 🥈 **2nd** *(+ Noisy Bonus)* | **`legend`** | `0.1953` | **`0.4791`** | **18-model LoRA weight soup** (`Qwen3-ASR-1.7B`) + Stage-1 semi-labels on `45 s` chunks |
| 🥉 **3rd** | **`chuxiliyixiaosa`** | `0.1984` | `0.4970` | Single full-FT `Qwen3-ASR-1.7B` (continued SFT `lr=1e-6`, `5` ep, vLLM) |
| 🏅 *Noisy Bonus* | `shiqi_47` | `0.2115` | `0.4919` | Full-FT `Qwen3-ASR-1.7B` (`lr=1e-5`, step `16k/18.27k`, vLLM greedy) |
| 🏅 *Noisy Bonus* | `mitchelld12345` | `0.2248` | `0.4868` | Full-FT `Qwen3-ASR-1.7B` + **KL distillation vs. frozen pretrained** + `~34k` Qwen3-TTS clones |

### Phonetic Track (IPA-CER ↓)
| Rank | Winner | Public IPA-CER | Private IPA-CER ↓ | Core Model / Ensembling |
| :---: | :--- | :---: | :---: | :--- |
| 🥇 **1st** | **`qingtianbairimandihong`** (`gezi` / `chenghuige`) | `0.2539` | **`0.2559`** | `11` models (`7× Parakeet-TDT-0.6B` + `4× WavLM-Large`) + **N-best (`K=10`) cross-model CTC rescore → CatBoost `YetiRankPairwise` (`212` feats)** |
| 🥈 **2nd** | **`Team Epoch VI`** | `0.2599` | `0.260728` | `13` CTC models (`6× WavLM-L`, `3× Whisper-L-v3`, `2× Whisper-M`, `2× HuBERT-L`) + **MBR (`beam=50`) → char-level ROVER** |
| 🥉 **3rd** | **`dzunglt24`** | `0.2618` | `0.2629` | `4×` **hybrid `W2v-BERT 2.0 + WavLM-Large`** (`BB_DROP`) + dual IPA/word CTC + **4-way CR-CTC KL** |

---

## 2. Core Winning Breakthroughs

### 2.1 Word Track: `Qwen3-ASR-1.7B` Sweep, Quality Filtering & Single-Model-Cost Weight Soups
- **Why every single Word winner converged on `Qwen3-ASR-1.7B`**: Scoring `220,000` utterances in `2 h` makes multi-model autoregressive decoding expensive; **`Qwen3-ASR-1.7B` crushed `Parakeet-TDT-0.6B-v2/v3` by `~0.037` WER (`0.1977` vs. `0.2347` Public)** and ran fast in vLLM.
- **2-Stage LoRA Model Soup at `1×` inference cost (`ktrw`, #1, `25–45 min` total)**:
  1. Fine-tuned `Parakeet` to score training utterances and built **age-bucket-specific CER/WER-filtered subsets** (`exp022/023/025/026`).
  2. Averaged `~3` LoRA checkpoints per run (`average_adapters.py`) → merged into base → **averaged full weights across all `4` subsets** (`average_models.py`).
  - *Ablation (Public WER / Noisy WER)*: `parakeet-v3` zero-shot (`0.3202` / `0.5680`) → `parakeet-v3` adapter ep3 (`0.2347` / `0.5609`) → `qwen_exp022` single (`0.1977` / `0.4973`) → `avg(022+023)` (`0.1914` / `0.4879`) → **`avg(022+023+025+026)` (`0.1885` / `0.4842` local table; `0.1937` / `0.4950` final)**. *(Note `legend` #2 scaled this to an **18-model LoRA soup** + Stage-1 semi-labels on `>45 s` audio split into `45 s` chunks, achieving the best Noisy WER **`0.4791`**!)*
- **Frozen-teacher KL anchor (`mitchelld12345`)**: Full-FT `Qwen3-ASR-1.7B` with KL divergence to frozen pretrained `Qwen3-ASR-1.7B` (`kl_alpha = 0.5 → 0.0` cosine) + `~34k` Qwen3-TTS voice-cloned diagnostic keywords (`236` words × `144` child speakers) + Silero VAD fallback only for `>30 s` clips.
- **vLLM serving nuance**: **`ktrw` kept a `25–45 min` runtime**; `chuxiliyixiaosa` ran continued SFT at **`lr=1e-6`** (`-0.002` Public WER, bigger Private gain) with parallel RAM audio preloading; `legend` noted `beam=1` over `beam=2` for speed.

### 2.2 Phonetic Track: Concat Mix, Dual-Head CTC, 4-Way CR-CTC & Precision Pitfall
- **Validation**: Both #1 (`StratifiedGroupKFold(child_id)`, CV-LB offset `≈ −0.008`) and #2 (`GroupKFold(child_id)`, $R^2 \approx 0.95$ with LB) grouped strictly by **`child_id`** to eliminate optimistic speaker leakage!
- **Concat Mix (`gezi`, #1 — biggest single augmentation, `−0.010` CER!)**: Concatenates up to `max_mix=8` short clips and IPA targets (`50/50` DD vs. TalkBank, constrained by `audio_sec * label_units <= 120`).
- **Dual-Head IPA + Word BPE CTC (`gezi` #1 `−0.003` CER; `dzunglt24` #3 `−0.0002`)**: Attaching a secondary **Word BPE** CTC head (`weight=0.3`) alongside the primary IPA CTC/TDT head gave regularizing lexical supervision (and beat dual *character* head).
- **4-Way CR-CTC Consistency + Hybrid Dual Backbone (`dzunglt24`, #3)**: Concatenated `W2v-BERT 2.0` + `WavLM-Large` hidden states with **stochastic backbone drop (`BB_DROP`)**, `CTCLoss(reduction="sum")`, and **4-way CR-CTC KL consistency loss (`0.2`)** — single biggest jump (**`−0.015` CER**)! Adding confidence-filtered (`>= 0.7`) pseudo IPA labels on Word-track audio added another **`−0.002` CER**.
- **CRITICAL: `FP16 + GradScaler` beat `BF16` by `0.030` PER (`Team Epoch VI`, #2!)**: On CTC fine-tuning of `WavLM`/`HuBERT`/`Whisper` encoders (`12–20` ep, EMA `0.999`, Focal CTC `γ=0.1–0.6`, differential backbone/head LR, `30 s` duration-bucketed batching, 2-layer `Linear→GELU→LN→Dropout→Linear(54)` head), `FP16 + GradScaler` beat `BF16` by **`0.03` PER**!

### 2.3 Phonetic Ensembling: Cross-Model N-Best Reranking Crushed MBR & Logit Averaging
- **`gezi` (#1) Fold-0 & LB Progression (`arXiv`/repo docs)**:
  - Fold-0 (`30,645` utts): Best single `WavLM-L` **`0.2900`** → best-of-models `0.2724` → **Full-avg MBR `0.2672`** → **5-fold CatBoost `YetiRankPairwise` (`212` feats: cross-model CTC log-probs + edit-distance consensus + audio stats) `0.2628` (`0.26086` repro)** *(Oracle `0.1685`)*.
  - Private LB ladder: `Whisper CTC` `0.5464` → `Parakeet-TDT-0.6B + EXT` `0.3017` → head LR + corpus loss `0.2936` → `ctc_weight=1.0` `0.2893` → 4-model MBR `0.2835` → 6-model N-best rescore `0.2778` → 8-model CatBoost `0.2705` → **`+ WavLM-L` (9 models) `0.2620` (`−0.0085` cross-family jump!)** → 10 models full train `0.2569` → **11 models + CatBoost `0.2559`**.
- **`Team Epoch VI` (#2) MBR-50 → Char-Level ROVER**: Per-model **MBR (`beam=50`, `50×50` edit distance)** gained `−0.001` to `−0.003` over greedy; **char-level ROVER** across `13` models (medoid backbone → edit-distance alignment → weighted char voting + strict-majority insertion) + **`1.5×` Whisper weight when median length `<= 10`** hit **`0.2599` Pub / `0.260728` Priv** (cross-family `WavLM+Whisper+HuBERT` dropped val `0.2364 → 0.2298` over `5× WavLM` alone).

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **`BF16` vs. `FP16 + GradScaler` on CTC fine-tuning** (Phon #2) | `BF16` was up to **`+0.03` PER worse** | Lower mantissa precision degrades fine-grained CTC blank/token alignment gradients on SSL speech encoders. |
| **LoRA on Phonetic CTC encoders** (Phon #1, #2) | **`~0.02` PER worse** than full fine-tuning *(unlike Word `Qwen3-ASR-1.7B` where LoRA souping won!)* | Mapping adult/word-pretrained SSL encoders to a brand-new `53–54` IPA symbol head requires full backbone adaptation. |
| **Raw CTC logit averaging** (Phon #2) | **`+0.10` PER worse** | Cross-family CTC encoders have severe blank-logit & frame-alignment calibration mismatches; fuse via **N-best rescoring/reranking** or **MBR → ROVER**. |
| **Pure MBR vs. GBDT N-best reranker** (Phon #1) | `0.2672` vs. **`0.2628`** CV | CatBoost `YetiRankPairwise` exploits exact cross-model CTC log-probs and audio duration/noise statistics, not just surface edit distance. |
| **`KenLM` N-gram shallow fusion** (Phon #1, #2) | `−0.04` local CV, **`0.00` LB gain** | N-gram LMs overfit local IPA transcription quirks and child-specific prompts. |
| **Random/additive noise aug on Word Track** (Word #1, #3) | Hurt both WER and Noisy WER (or no gain) | Synthetic noise mismatched real classroom acoustics; LoRA soups over quality-filtered subsets generalized far better. |
| **Large `7B` audio LLMs (`Qwen2.5-omni-7B`, `Kimi-Audio-7B`)** (Word #3) | Worse on test despite good val | Overfit or poorer children's-speech calibration than specialized `Qwen3-ASR-1.7B`. |
| **ROVER/MBR on homogeneous 4-model ensemble** (Phon #3) | No improvement | Without cross-family diversity, all 4 hybrids make correlated mistakes; best-score selection sufficed. |
| **Duration-sorting with vLLM** (Word #1) | Mid-run **OOM error** | Grouping the longest utterances together spikes worst-case KV-cache / encoder memory unless capped by `max_batch_duration`. |

---

## 4. Verified Primary Sources
- **Official Challenge, Blog & Winners Repo**: [DrivenData Group](https://www.drivendata.org/competitions/group/childrens-asr-competition/) · [Winner Blog](https://drivendata.co/blog/on-top-of-pasketti-winners) · [GitHub (`drivendataorg/on-top-of-pasketti`)](https://github.com/drivendataorg/on-top-of-pasketti) *(contains complete 1st–3rd place code, READMEs, `phonetic-track/1st Place/docs/SOLUTION.md`, and official Winner Documentation PDFs for both tracks)*
