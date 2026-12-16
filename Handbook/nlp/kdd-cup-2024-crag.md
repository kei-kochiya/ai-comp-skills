# Meta KDD Cup 2024 (CRAG): Hallucination-Penalized Web & KG RAG Post-Mortem

> **Competition**: [Meta KDD Cup 2024 — Comprehensive RAG Benchmark](https://www.aicrowd.com/challenges/meta-comprehensive-rag-benchmark-kdd-cup-2024) (*CRAG*; AIcrowd; Phase 2 closed Jun 20, 2024; KDD '24 Workshop, Aug 2024; precursor to [CRAG-MM 2025](kdd-cup-2025-crag-mm.md))  
> **Platform**: AIcrowd (organized by Meta)  
> **Participation & Prize**: **`384` teams** (`3,213` users, `6,323` submissions) · **`$31,500`** (`$4k/$2k/$1k` per task + `$500 × 7` complex question types/task)  
> **Track**: Hybrid Web + Knowledge-Graph RAG, Regularized API Synthesis, Domain/Dynamism Routing & Asymmetric Abstention (`+1 / 0 / -1`)  
> **Benchmark & Scale**: **`4,409`** QA pairs (`30%` val / `30%` public test / `40%` private test; `2,706` released across val+public; `1,371` public test subset in `APEX` ablations) spanning **`5` domains** (finance, sports, music, movie, open), **`8` question types**, `4` dynamism levels (static, slow-changing, fast-changing, real-time), and head/torso/tail popularity. Mock KGs expose **`2.6M` entities** behind **`38` Mock APIs**.  
> **3 Tasks & Latency Cap**: **`30 s/query`** latency cap *(exact GPU/VRAM cap is not stated in the three arXiv papers)*.
> - **Task 1**: Web-based Retrieval Summarization (`5` web pages/query).
> - **Task 2**: Knowledge Graph & Web Augmentation (`5` web pages + `38` Mock APIs).
> - **Task 3**: End-to-End RAG (**`50` web pages** + `38` Mock APIs).  
> **Evaluation Metric**: **`+1`** (correct), **`0`** (missing / `"I don't know"`), **`-1`** (incorrect / hallucination). Final score = **`Accuracy − Hallucination`**. Auto-eval uses exact/rule matching + GPT-4 judge; answers **`>75` tokens** are truncated. *(Because abstaining always scores `0%`, guessing is profitable **only** when $P(\text{correct}) > 0.5$!)*

---

## 1. Verified Top-3 Solution Papers & Scores

*(None of the three arXiv papers prints a full multi-team private leaderboard table; each team's reported rank and exact evaluation slice are kept strictly distinct below.)*

| Team *(Affiliation)* | Official Final Rank | Reported Score *(Exact Slice)* | Core Paradigm | Primary Source |
| :--- | :---: | :--- | :--- | :--- |
| **`db3`** *(Peking Univ.)* | 🥇 **1st** *(all 3 tasks!)* | **Final**: T1 **`28.4%`**, T2 **`42.7%`**, T3 **`47.8%`** | `ParentDocumentRetriever` + `bge-reranker-v2-m3` + **SQL-like regularized KG API wrapper** + `Llama-3-8B` LoRA API gen & 3-step refusal SFT | [arXiv:2410.00005](https://arxiv.org/abs/2410.00005) · [GitLab](https://gitlab.aicrowd.com/jiazunchen/kdd2024cup-crag-db3) |
| **`APEX`** *(USTC)* | 🥈 **2nd** *(T2 & T3)* | **Public `1,371`**: T1 **`11.82%`**, T2 **`31.22%`**, T3 **`31.66%`** *(vs. LLM-only `-7.29%`, Direct RAG `-6.78%`)* | Zero-shot `Llama-3-70B` + dual `Llama-3-8B` LoRA routers (domain + dynamism) + BM25→BGE-M3→reranker + `newspaper` HTML parser | [arXiv:2409.15337](https://arxiv.org/abs/2409.15337) · [GitHub](https://github.com/USTCAGI/CRAG-in-KDD-Cup2024) |
| **`WeKnow-RAG`** *(Ping An / Tsinghua / CSU / Yiwo / Kwangwoon)* | 🥉 **3rd** *(T3)* | **Round 2 Online T3**: v1 `0.0743`, v2 **`0.0929`** *(Acc `0.409`, Hall `0.316`, Miss `0.276`)* | `Llama-3-70B-AWQ` + 2-stage BM25→Hybrid (`bge-large`) + domain router (`>90%` threshold) + self-assessment abstention | [arXiv:2408.07611](https://arxiv.org/abs/2408.07611) |

---

## 2. Core Winning Breakthroughs

### 2.1 Regularized SQL-Like KG API Abstraction (`db3`, #1 All 3 Tasks: `28.4% / 42.7% / 47.8%`)
- **Why raw tool APIs fail**: Generating chained calls over `38` heterogeneous Mock APIs with an 8B model causes schema errors and multi-step drift. `db3` **wrapped the 38 noisy Mock APIs into a clean, compact, SQL-like regularized DSL** (`get_person`, `get_movie`, `get_movie_person_X`, `eq/neq/ge/le`, `["len"]`, `AVG`, `sort(-key)`, `ALL`, `[:n]`).
- Built an API-generation dataset (GPT-4 + manual labels) and LoRA-SFT'd `Llama-3-8B-Instruct` (`r=8, α=16, dropout=0.1`, 6 linear targets, 4-bit, `lr=2e-4`, `2–3` epochs) to emit the regularized DSL. **Always prioritized structured KG API output over web retrieval**, falling back to Web only when the KG returned `"i don't know"`.
- **Web retrieval (`ParentDocumentRetriever`)**: `BeautifulSoup` → hierarchical **`child=200` / `parent=700`** chunks (`bge-base-en-v1.5`, `recall_k=50`) → **`bge-reranker-v2-m3`** (`reranker_k=5` or `10`, `4,000`-token cap). On Task 3 (`50` pages), pre-filtered to top `5` pages via **snippet reranking** first.
- **Public structured-data serialization (Task 1)**: Serialized public Oscar, full MovieLens, US stock (P/E, market cap, EPS), and Grammy tables into natural-language passages for Task 1 (no Mock APIs).
- **Model-relative 3-step refusal SFT (no DPO)**: Because prompt-only abstention caused excessive false refusals, `db3` relabeled training targets against a **base generator's (`p_basic`) own behavior**:
  1. Invalid premise → `"invalid question"`.
  2. `p_basic` judged correct → keep GT.
  3. `p_basic` wrong & context irrelevant → **`"i don't know"`**; wrong & context relevant → keep GT.
  *(Then LoRA-SFT `2–3` epochs — directly generalizing into `db3`'s CRAG-MM 2025 DPO/GRPO refusal recipe!)*

### 2.2 HTML Parser Selection Matters More Than Model Tweaks (`APEX`, #2 T2/T3)
- `arXiv:2409.15337` Table 4 (Task 1, `1,371` public queries) revealed a **`+6.71` percentage-point swing (`2.3×` score!)** purely from swapping the HTML-to-text extractor:

| HTML Parser | Avg. Latency (`s`) | Parse Success | Task 1 Score |
| :--- | :---: | :---: | :---: |
| `beautifulsoup` | `0.31 s` | `100.0%` | `5.11%` |
| `boilerpy3` | `0.25 s` | `97.2%` | `9.42%` |
| `trafilatura` | `0.64 s` | `96.4%` | `10.14%` |
| `markdownify` | `3.65 s` | `100.0%` | `10.94%` |
| **`newspaper`** | **`1.96 s`** | `98.8%` | **`11.82%`** |

### 2.3 Progressive 3-Stage Retrieval, Routing & Component Ablations (`APEX`)
- **Domain routing**: `open → Web only`; `movie/music → Web + Mock API`; `sports/finance → Mock API only` (avoiding stale/noisy web articles for real-time structured queries).
- **Task 3 fast funnel (`68.17 s → 5.96 s`, `11.4×` faster!)**: BM25 pre-rank `1024`-token chunks → top `50` → dense `bge-m3` (`256`-token) → top `10` → `bge-m3-v2-reranker` → top `5`.
- **Ablation ladder (`arXiv:2409.15337` Table 2, `1,371` public queries)**:

| Variant | Acc (`%`) | Hall (`%`) | Miss (`%`) | Score (`Acc−Hall`) | $\Delta$ vs. Full |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline: LLM Only | `28.01` | `35.30` | `36.69` | **`-7.29%`** | — |
| Baseline: Direct RAG | `34.79` | `41.58` | `23.63` | **`-6.78%`** | — |
| **Task 2 Full (`APEX`)** | `46.75` | `15.54` | `37.71` | **`31.22%`** | — |
| `w/o Rerank` | `43.54` | `14.37` | `42.09` | `29.17%` | `-2.05` |
| `w/o CoT` | `53.32` | `24.80` | `21.88` | `28.52%` | `-2.70` |
| `w/o Fewshot` | `51.35` | `24.22` | `24.43` | `27.13%` | `-4.09` |
| `w/o Fewshot & CoT` | `52.08` | `26.55` | `21.37` | `25.53%` | `-5.69` |
| `w/o EntityMatch` | `32.31` | `10.87` | `56.82` | `21.44%` | **`-9.78`** |
| `w/o TimeInfoExtract` | `28.45` | `9.99` | `61.56` | `18.45%` | **`-12.77`** |
| **Task 3 Full (`5.96 s`)** | `48.21` | `16.56` | `35.23` | **`31.66%`** | — |
| `w/o Prerank` (`68.17 s`, **exceeds `30 s` cap!**) | `44.34` | `14.81` | `40.85` | `29.53%` | **`-2.13`** |

*(Notice the classic hallucination-penalty paradox: removing `Fewshot & CoT` **raised** raw Accuracy `46.75% → 52.08%`, yet **dropped** net score `31.22% → 25.53%` because Hallucination jumped `15.54% → 26.55%`!)*

### 2.4 Hybrid BM25+Dense & High-Confidence Self-Assessment (`WeKnow-RAG`, #3 T3)
- Stage-1 BM25 (`K=200` page + `K=200` snippet) → Stage-2 Hybrid (`BM25 M=5 + Dense bge-large N=20`) → `bge-reranker-large` → `Llama-3-70B-AWQ`. Domain router routed strictly at **`>90%` certainty**, else `open`.
- **Offline `200`-sample KG ablation**: Single domain `0.0640` → +4 domains `0.1000` → +domain classifier `0.1499` → +open optimization **`0.1550`**.
- **Self-assessment abstention threshold (Web-only offline)**: `low (w/o SA)` `0.10` → `medium` **`0.05`** (worse!) → `high` **`0.12`** (Hall `0.28 → 0.26`, Miss `0.34 → 0.36`).

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Naive Direct RAG under `+1/0/-1`** (`APEX`) | **`-6.78%`** (worse than constant `"I don't know"` `0%`!) | Unfiltered retrieval boosted hallucination (`41.58%` vs. `35.30%` LLM-only) faster than accuracy (`34.79%`). |
| **Raw `BeautifulSoup` HTML stripping** (`APEX`) | **`5.11%`** vs. **`11.82%`** with `newspaper` | Navbars, footers, ads, and scripts pollute retrieved chunks and drown reranker precision. |
| **Prompt-only abstention (`p_ctrl`)** (`db3`) | "Not satisfying" — excess false refusals | Without SFT calibration against the model's own error boundary, base LLMs cannot calibrate the exact `P > 0.5` cutoff. |
| **Skipping BM25 pre-ranking on `50` pages** (`APEX`) | **`68.17 s/query`** (over `30 s` cap) **and** lower score (`29.53%` vs. `31.66%`) | Dense-embedding all 50 noisy pages blows both latency and false-positive noise budgets. |
| **Self-judging long answers with same family (`Llama-3`)** (`db3`) | Self-favoring bias in labeling | Use a stronger independent judge (`GPT-4`) or exact/rule checks when curating refusal-SFT labels. |
| **Offline-tuned chunk size (`750` vs. `500`)** (`WeKnow-RAG`) | Offline `750` (`0.13`) beat `500` (`0.10`), **reversed online in Round 1** (`500` beat `750`); online hallucination `0.316–0.319` vs. offline `0.185–0.190` | Small `200`-sample offline slice overfit chunk granularity and underestimated online domain/noise shift. |
| **vLLM dynamic LoRA hot-switching** (`db3`) | Failed in test environment | GPU driver incompatibility — test container parity early or merge weights. |

---

## 4. Verified Primary Sources
- **1st Place (`db3`)**: Xia, Chen, & Gao, *Winning Solution For Meta KDD Cup' 24* ([arXiv:2410.00005](https://arxiv.org/abs/2410.00005)) · [GitLab (`kdd2024cup-crag-db3`)](https://gitlab.aicrowd.com/jiazunchen/kdd2024cup-crag-db3)
- **2nd Place T2/T3 (`APEX`)**: Ouyang et al., *Revisiting the Solution of Meta KDD Cup 2024: CRAG* ([arXiv:2409.15337](https://arxiv.org/abs/2409.15337)) · [GitHub (`USTCAGI/CRAG-in-KDD-Cup2024`)](https://github.com/USTCAGI/CRAG-in-KDD-Cup2024)
- **3rd Place T3 (`WeKnow-RAG`)**: Xie et al., *WeKnow-RAG: An Adaptive Approach for Retrieval-Augmented Generation Integrating Web Search and Knowledge Graphs* ([arXiv:2408.07611](https://arxiv.org/abs/2408.07611))
