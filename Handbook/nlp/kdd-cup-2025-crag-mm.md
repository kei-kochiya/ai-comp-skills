# Meta KDD Cup 2025 — CRAG-MM: Top Solutions & Multimodal RAG Abstention Post-Mortem

> **Competition**: [Meta CRAG-MM Challenge 2025 (KDD Cup 2025)](https://www.aicrowd.com/challenges/meta-crag-mm-challenge-2025/leaderboards) (*Comprehensive RAG Benchmark for Multi-modal, Multi-turn QA*; sole KDD Cup 2025 event; ~3-month campaign, winners announced Aug 5, 2025 at KDD 2025 Toronto; `~1,000` participants, `~5,000` submissions; \$33,000 prize pool)  
> **Platform**: AIcrowd / ACM SIGKDD  
> **Track**: Multimodal & Multi-Turn Retrieval-Augmented Generation (MM-RAG), Egocentric VQA & Hallucination Abstention  
> **Compute & Runtime**: Online container inference, **`≤ 30 s` per answer**, **restricted to the Llama model family** (winning systems used `Llama-3.2-11B-Vision-Instruct` served via `vLLM`, `max_output_length = 75` in BlackPearl); 3 tasks: **Task 1** (single-turn + image-indexed mock KG via CLIP), **Task 2** (single-turn + mock web search API), **Task 3** (multi-turn conversations + both sources). Benchmark spans `5,000` images (`3,000` egocentric Ray-Ban Meta smart-glasses photos) across `13` domains.  
> **Evaluation Metric**: **Truthfulness Score** (mean over examples; automatic LLM judge on all teams → **human evaluation on top-10** flipping auto-judge false negatives back to correct):
> - `Perfect` = **`+1.0`** · `Acceptable` (minor non-harmful error) = **`+0.5`** · `Missing` (`"I don't know"`) = **`0.0`** · `Incorrect` (hallucinated / missing essential details) = **`-1.0`**
> - **Multi-turn early termination (Task 3)**: Evaluation terminates a conversation if **two consecutive answers are incorrect**; all remaining turns score **`0.0`**.

---

## 1. Official Leaderboards & Auto-Judge vs. Human-Eval Shakeup

Just like [DataMate](zaic-2026-datamate.md) and [Konwinski Prize](konwinski-prize.md), a wrong answer (`-1.0`) erases a full right answer (`+1.0`), so vanilla `Llama-3.2-11B` RAG scored **`-8.6%`** single-turn truthfulness (`35.3%` acc, `20.8%` miss, **`43.9%` hallu**), whereas the winning solution hit **`+19.7%`** (`29.3%` acc, **`61.2%` miss**, **`9.6%` hallu** — **`+28.3%`** gain!).

### Final Human-Evaluated Podium (Top-3 per Task, `arXiv:2507.21520` Table 4)

| Task | 🥇 1st Place | 🥈 2nd Place | 🥉 3rd Place | Auto-Eval Top-3 (Score / Miss / Hallu / Acc) |
| :--- | :--- | :--- | :--- | :--- |
| **Task 1** *(Single-source KG)* | **Dianping-Trust-Safety** (`12.8`) | **db3** (`8.4`) | **cruise** (`6.7`) | #1 Dianping `0.073` (`M=0.711, H=0.108, A=0.181`) · #2 db3 `0.053` (`0.801, 0.073, 0.126`) · #3 BlackPearl `0.043` (`0.897, 0.030, 0.073`) |
| **Task 2** *(Multi-source Web+KG)* | **Team_NVIDIA** (`23.3`) | **db3** (`22.1`) | **AcroYAMALEX** (`21.4`) | #1 db3 `0.124` (`0.688, 0.094, 0.218`) · #2 Dianping `0.119` (`0.625, 0.128, 0.247`) · #3 BlackPearl `0.107` (`0.723, 0.085, 0.192`) · *#4 Team_NVIDIA `0.075` (`0.774, 0.075, 0.151`)* · *#5 AcroYAMALEX `0.057` (`0.665, 0.139, 0.196`)* |
| **Task 3** *(Multi-turn)* | **db3** (`36.8`, *Ego Grand Prize!*) | **BlackPearl** (`30.9`) | **Dianping-Trust-Safety** (`29.7`) | #1 BlackPearl `0.175` (`0.638, 0.094, 0.269`) · #2 db3 `0.172` (`0.533, 0.147, 0.319`) · #3 Dianping `0.121` (`0.706, 0.086, 0.208`) |

*(Note: **Critical judge-shift lesson!** The online automatic LLM judge was **far stricter** than human evaluators — flipping many correct answers to `-1`. During human evaluation, organizers corrected auto-judge false negatives back to `+1`. Consequently, teams tuned to ultra-high refusal to appease the strict auto-judge — e.g., BlackPearl Task 3 `M=63.8%, H=9.4%` — gained much less than slightly bolder teams like **db3** [`M=53.3%, H=14.7%` → jumped `17.2 → 36.8` vs. `17.5 → 30.9`!] and **Team_NVIDIA** [`#4` auto `7.5 → #1` final `23.3` on Task 2!].)*

---

## 2. Core Winning Breakthroughs

### 2.1 `db3` (Peking Univ. & Huawei 2012 Labs — #1 Task 3, #2 Task 1 & 2, Grand Prize; `arXiv:2509.09681`)

1. **Local Judge Calibration & 8:2 Stratified Split**:
   - Because the official online judge/prompt was hidden, `db3` enumerated `(prompt, LLM API)` pairs and picked **`GPT-4o-mini` with a strict 3-rule binary `'true'/'false'` prompt** that best matched online auto-eval scores. Split `~3,000` train / `~800` val stratified by `(question_type, domain)`.
2. **Domain-Adaptive Routing (`91.17%` val acc)**:
   - Merged overlapping original domains into `8` cleaner buckets (`vehicle, plant, local, math, science, food, animal, other`), fine-tuned a `Llama-3.2-VL` domain adapter (`91.17%` val acc), and routed queries to dedicated pipelines (e.g., math → `~50`-example fine-tuned calculator/base-conversion/chemistry-balancing tool adapter; plants → entity-chunk KG; general → web query rewrite).
3. **Bridging the Egocentric-vs-Wikipedia Retrieval Gap (Tasks 1–3)**:
   - **Naive CLIP top-1/3/5 image retrieval *hurt* QA accuracy** because egocentric smart-glasses photos are cluttered with background while KG index images are clean studio/Wikipedia shots.
   - **Grounding-DINO query cropping** (prompting the VLM for a short object noun phrase, or fixed per-domain phrases to save latency, then cropping before CLIP lookup) sharply improved entity recall.
   - **Image-pair reranking**: Fine-tuning `Llama-3.2-VL` (1:1 balanced pos/neg on `~15k` GPT-4o-verified pairs, only `~500` positives!) lifted QA by `+2%` (vs. **`+10%`** for GPT-4o reranker).
   - **Structured-attribute verbalization + text reranking**: Pull `~1,000` CLIP candidates, expand each structured `attribute: value` pair into a standalone sentence (e.g., `"the end of production year of Volkswagen Beetle is 2019"`), and rerank with **`BGE-reranker-v2-m3`** → **`+20%` answerable-potential ceiling**!
   - **Merged multimodal query rewriting (Table 1, Task 2 potential score)**: Rewriting the visual question into a self-contained text query (replacing pronouns like `"this car"` with the visual entity) raised potential score from **`~33%` (orig)** → **`~40%` (`Llama-3.2-VL` rewrite)** → **`~44%` (SFT-distilled from `GPT-4o` rewrites whose answers GPT-4 got right!)** — only `~2%` behind **`GPT-4o` (`~46%`)**. Interestingly, *"cheated"* rewrites (giving `GPT-4o` the gold answer) hit **`~60%`** for `GPT-4o`, yet **`Llama-distill-cheat` stayed at `~44%`** (same as non-cheated `~44%`) because the 11B model lacked internal entity knowledge.
   - **One-step context beats/matches full dialogue history (Task 3)**: Using only the **immediately preceding `(Q, A)` turn** matched full multi-turn history while drastically cutting prompt length and sampling complexity.
4. **SFT vs. DPO vs. GRPO for `(+1, -1, 0)` Refusal Training**:
   - Define **self-answerability**: run the *current* retrieval + answering pipeline on train; queries it gets wrong are labeled `"unanswerable"` (model-relative, not absolute!).
   - Compare 3 post-training objectives (`LoRA r=8, α=16, dropout=0.1, freeze_vit=True, lr=2e-4 cosine, 3 ep`):
     - **SFT** (GT if answerable, `"I don't know"` otherwise): **performed poorly — negative score!**
     - **DPO** (`β=0.1`; `(correct > IDK)` for answerable, `(IDK > hallucinated)` for unanswerable): **`~5%`** on Task 1, **more conservative** (`70–90%` missing rate).
     - **GRPO** (`β=0.04, num_generations=8`; exact reward `r = +k` correct, `0` IDK, `-1` wrong, with `k=1` matching Refusal Score): **`~5%`** on Task 1, **more proactive** (`60–80%` missing rate).
   - Because DPO and GRPO exhibited **complementary conservatism/proactivity across domains**, ensembling them via **equivalence clustering** (majority vote over semantically equivalent answers) and **domain-level blocking** (*if no checkpoint achieves positive expected score on a domain, abstain the entire domain!*) drove overall gains.

### 2.2 `BlackPearl` (Meituan — #1 Auto / #2 Final Task 3; `arXiv:2507.21520`)

Used a **single unified `Llama-3.2-11B-Vision-Instruct` LoRA (`r=64, α=128, dropout=0.05`) per task** (because `vLLM` did not support dynamic `mLlama` LoRA swapping) trained across **3 tasks simultaneously** (`query gen + listwise rerank + QA`, `10 ep, lr=5e-6` for Tasks 2/3; `2 ep, lr=5e-5` for Task 1 on `8× A100`):
- **On-policy self-consistent SFT labeling (Tasks 1–3)**: Run the base `Llama-3.2-11B` on `(image, question, retrieved context)` and judge against GT with `GPT-4o-mini`.
  - If **inconsistent** → relabel target to **`"I don't know."`**.
  - If **consistent** → **keep the model's *own* generated answer** as the SFT target (instead of raw GT!) so SFT teaches abstention/task structure rather than fighting foreign phrasing style.
  - On Task 1, also ask `GPT-4o-mini` to generate `n=10` diverse paraphrases (simplified & complexified, `< 50` words) of each verified answer and **re-verify** them before adding to train (`0.02 → 0.043`!).
- **Task 1 image retrieval**: Pull top-10 similar images, **discard the pixels**, and inject only their structured text metadata (`0.01 → 0.02`).
- **Task 2/3 multi-query retrieval + single-model listwise reranking**: Sample `3` diverse search queries at `T=0.8` (everything else stays **`T=0.0`**), retrieve up to `30` results per query, **keep the query group with the largest number of results**, then prompt the unified VLM to emit a **listwise index list `[x, xx, ...]`** (or `[]` if none relevant; keep top `10`), supervised with pointwise `GPT-4o` boolean relevance labels.

#### Task 3 Cumulative Ablations (BlackPearl, Auto-Eval)

| Step | Task 3 Auto Score | Delta |
| :--- | :---: | :---: |
| Fine-tuning (RAG only, no refusal) | `0.0700` | — |
| `+` Refusal data construction (on-policy relabeling) | `0.1322` | **`+0.0622`** *(nearly `2×`!)* |
| `+` Multi-query retrieval (`T=0.8`) | `0.1471` | `+0.0149` |
| `+` Listwise reranking (`[x, xx, ...]`) | `0.1505` | `+0.0034` |
| `+` Slightly reducing refusal-data proportion *(calibration!)* | **`0.1755`** | **`+0.0250`** |

*(Task 1 progression: FT `0.01` → `+RAG` `0.02` → `+verified paraphrase DA` `0.043`.)*

---

## 3. Benchmark Failure Slices & Empirical Negative Results

From the official CRAG-MM benchmark analysis (`arXiv:2510.26160` §5.3) and top-2 papers:
- **SOTA frontier VLM failure slices**: Low-quality images (low-light / occluded) dropped truthfulness by up to **`-46%`**; visual-only entity recognition without text clues dropped up to **`-37%`**; history-dependent multi-turn questions dropped up to **`-22%`**; even `GPT-5` (`45.0%` multi-turn truth) suffered **`27%`** early-stop terminations, while `Claude Sonnet` (`48.5%` hallu) scored **`-2.8%`** single-turn truthfulness (below `Llama-3.2-11B` winning team's **`+19.7%`**!).

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **RL (DPO / GRPO) for query rewriting** (`db3`) | **No improvement** over SFT-distilled rewriter (`~44%`) | Bottleneck was missing internal entity knowledge (only `~20%` exact entity ID on 11B vs. `~40%` on GPT-4o), not search-query formatting; RL cannot synthesize unseen entity names. |
| **Cheated GT-conditioned teacher rewrites** (`db3`) | `GPT-4o` `46% → 60%`, yet distilled `Llama` stayed **`~44%`** | Student cannot reproduce entity names the teacher only knew from peeking at the answer. |
| **Naive SFT for refusal on Task 1** (`db3`) | **Negative score** (vs. `~5%` for DPO/GRPO) | Direct SFT on raw GT answers + IDK failed to calibrate the `+1/-1/0` decision boundary (unlike BlackPearl's on-policy self-answerability + ratio tuning, or DPO/GRPO). |
| **Exhaustive per-domain checkpoint-subset enumeration** (`db3`) | Huge local gains on `N=800` val → **severe online overfitting** | Selecting over too many `(domain × checkpoint subset)` combinations overfit noisy `800`-sample val; simpler selection generalized better. |
| **Raw VLM OCR / `PaddleOCR` on every image** (`db3`) | Dropped from final pipeline | VLM OCR on book pages blew the `30 s` latency cap; `PaddleOCR` degraded on skewed/occluded egocentric photos. |
| **Over-optimizing refusal for a strict auto-judge** (`BlackPearl`) | #1 auto (`17.5`) → #2 final (`30.9` vs. `db3` `36.8`) | Strict auto-judges penalize valid paraphrases as `-1`; under final human re-scoring, slightly lower refusal rate captured larger positive flips. |

---

## 4. Verified Primary Sources
- **Official Leaderboard**: [AIcrowd Meta CRAG-MM Challenge 2025](https://www.aicrowd.com/challenges/meta-crag-mm-challenge-2025/leaderboards)
- **Official Benchmark Paper**: Wang et al., *CRAG-MM: Multi-modal Multi-turn Comprehensive RAG Benchmark* ([arXiv:2510.26160](https://arxiv.org/abs/2510.26160))
- **Team `db3` (#1 Task 3, #2 Task 1 & 2, Grand Prize)**: Xia et al., *DB3 Team's Solution For Meta KDD Cup' 25* ([arXiv:2509.09681](https://arxiv.org/abs/2509.09681)) · [AIcrowd GitLab](https://gitlab.aicrowd.com/jiazunchen/db3-team-s-solution-for-meta-kdd-cup-25)
- **Team `BlackPearl` (#1 Auto / #2 Final Task 3)**: Zhang et al., *Solution for Meta KDD Cup'25: A Comprehensive Three-Step Framework for Vision Question Answering* ([arXiv:2507.21520](https://arxiv.org/abs/2507.21520)) · [GitHub (`BlackPearl-Lab/KddCup-2025-CRAG-MM-Solution`)](https://github.com/BlackPearl-Lab/KddCup-2025-CRAG-MM-Solution)
