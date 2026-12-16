# Zalo AI Challenge 2026 — DataMate: Top Solutions & Agentic Harness Post-Mortem

> **Competition**: [Zalo AI Challenge 2026 — DataMate Track](https://challenge.zalo.ai/) (*"Talking To Your Data Through Agentic AI"*; Private test released Nov 20, 2026, submitted Nov 23, 2026; awarded at Zalo AI Summit Dec 12, 2026; `> 2,300` teams registered across both tracks; \$12,000 combined cash pool — \$3,500 + NVIDIA RTX PRO 2000 Blackwell 16GB for 1st, \$2,500 for 2nd per track)  
> **Platform / Intake Note**: Zalo AI (8th annual edition; ingested directly from official top-2 finalist posters plus 1st-place primary writeup and repository)  
> **Track**: Autonomous Data-Analyst Agents, Harness Engineering, Messy Tabular QA & Serving Throughput Optimization  
> **Compute & Runtime**: Offline single Docker image (`--network none`), `2× NVIDIA RTX 5090` (`32 GB` VRAM each), `6 hours` total (`21,600 s`, model loading included); open-weight models released before Oct 26, 2026, total `≤ 15B` parameters; organizer re-run must reproduce the submitted score within **`±0.03`**  
> **Splits**: Train `30` shops / `3,000` Q (gold) · Public `14` shops / `1,000` Q · Private 1: `14` shops / `500` Q · Private 2 (final): `17` unseen shops / `500` Q  
> **Evaluation Metric**: **Penalized Accuracy (PA)** — exact typed value (`number`, `percent`, `string`, `date`, `boolean`, `list`, `table`, or `unanswerable`) vs. abstention:
> $$\mathrm{PA} = \frac{1}{N} \sum_{i=1}^{N} s_i, \qquad s_i = \begin{cases} +1 & \text{correct (exact type \& value)} \\ 0 & \text{abstain} \\ -1 & \text{wrong} \end{cases}$$

---

## 1. Official Final Leaderboard & Generalization Shakeup

Under $\mathrm{PA}$, answering a question with true correctness probability $p_i$ yields expected value $2p_i - 1$, so the Bayes-optimal policy is **$\text{answer} \iff p_i > 0.5$** — abstaining is a first-class decision, not a failure. Crucially, the two finalists represent a textbook **generalization vs. Public-LB specialization** contrast across unseen Private 2 shops (`17` new businesses):

| Final Rank | Team (Member) | Private 2 PA | Public PA | Base Model (Modified?) | Core Strategy | Primary Sources |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 🥇 **1st** | **Fuho** (Đoàn Đình Toàn, solo — Deakin A2I2) | **0.598** *(incl. 43 forced abstentions from 1-shop bug!)* | `0.478 → 0.651` (dev audit); `0.724` / `0.706` (balanced 500-Q runs) | **`Ornith-1.5-9B`** (unmodified hybrid attention + Gated DeltaNet; only a 1.47B DFlash2 drafter was trained) | **Zero rulebook / zero shop-specific code**: lossless Parquet + `catalog.md` views, forked Rust **Codex CLI** + persistent MCP Python kernel (`bubblewrap`), **SPRT lead-by-2 anytime voter** (`≤ 8` attempts, coverage-first), patched **SGLang** (`cuBLAS` FP8 epilogue, `HiCache` 64 GB host RAM, `DFlash2`) | [Writeup](https://blog.toandd.com/techs/2026/12/07/zalo-ai-challenge) · [GitHub](https://github.com/zaic-fuho/zaic2026-datamate) · Official Poster |
| 🥈 **2nd** | **DUCNTM** (Nguyễn Thế Minh Đức, solo) | **0.442** (`-0.156` vs. #1) | **0.879** (`95.3%` acc on `971/1,000` answered; `29` abstain) | **`Gemma-4-12B-it`** (unmodified, thinking on, `T=1.0`, `top-p=0.95`, `top-k=64`, `≤ 24` steps) | Structure card + cleaned tables (per-line vs. per-order money tags, status labels mapped to 4 rulebook labels, fill-down), **9-tool** fresh-process sandbox (incl. silent pandas date-`<=` bug fix), **2-pass + blind Pass-3 tie-break** (2-of-3 vote, else abstain) | Official Poster |

*(Note: Both teams independently concluded that under `≤ 15B` and tight iteration budgets, **an unmodified stronger base model + better harness beat SFT/RFT of a weaker model**. Private 2 scores `0.598` vs. `0.442` are directly verified from the official ceremony final-result screen; Fuho won by **`+0.156`** despite a frozen-image preprocessing bug forcing 43 abstentions on one business — a `-0.086` ceiling cap!)*

---

## 2. Data Forensics & Real-World Messiness

Each shop provides `1–23` raw files (`.xlsx`, `.csv`, `.sqlite`: POS exports and hand-kept Vietnamese ledgers) plus a README, a `"today"` reference date, and the split's counting rulebook. Questions arrive as messy, unaccented, abbreviated Vietnamese (e.g., `"thang 9/2025 cua hang co bnhiu % don bi huy"`, `"doanh thu th8/2025 bnhiu z?"`).

Concrete structural traps measured on `train` & `public`:
- **Embedded summary rows (`biz_107`)**: A `43,605`-row sales sheet embeds `526` daily/monthly total rows (`"Tổng ngày 01/03"`, amount present, date missing). Summing the March block directly gives **`276,574,000`** (exact `2×` double-count vs. gold **`133,482,500`**); summing without filtering `"Không giao được"` (`3,133,000`) and `"trả hàng"` (`1,671,500`) gives **`138,287,000`** (`+3.6%` error → `-1` point).
- **Repeated order totals on line-item sheets (`biz_105`)**: `sobanhang` has `137,983` rows (one per line item) for `86,142` orders. **Public shops had `2.93` repeated-order-total columns per shop vs. only `0.73` in train** — summing naively double-counts revenue.
- **Dirty formats & merged cells (`biz_117`, `biz_121`)**: Header on row 2, `17` sheets representing one logical table, `473` duplicate rows, mixed date encodings (`"1/1"`, `"1 thg 1 2025"`, Excel serial `45658`/`45717`), amounts as text (`"1tr440"`, `"600.000đ"`, `"22,000"`), `9` raw status strings mapping to `4` canonical rulebook statuses, `6,436` walk-in cells (`"lẻ"` → `"Khách lẻ"`), and blank continuation rows (`biz_121` revenue **`136,532,300 → 257,202,500`** after fill-down!).
- **Silent pandas datetime boundary bug (DUCNTM, `biz_123`)**: Writing `time <= "2026-01-31"` on a pandas `datetime` column matches only `00:00:00` of the final day, silently dropping **`53` of `1,813` receipts**. Fixing this inside the sandbox raised affected train questions from **`5/34 → 23/34`** (`18` wrong→right, `0` right→wrong).

---

## 3. Core Winning Breakthroughs

### 3.1 Fuho (#1, `0.598` Private): Harness Optimization Under a Fixed Token Budget

Fuho framed the entire competition as constrained optimization over per-question attempt trajectories $\tau^{(k)}$:
$$J(h, g) = \mathbb{E}_q\!\Bigl[s\bigl(g(\tau^{(1)}, \dots, \tau^{(n_q)})\bigr)\Bigr] \quad \text{s.t.} \quad \sum_q \sum_{k \le n_q} L(\tau^{(k)}) \le R \cdot T_{\text{budget}} \implies \bar{n} \approx \frac{R \, T_{\text{budget}}}{N \, \bar{L}}$$
Every engineering choice targeted exactly one of three levers: **per-attempt accuracy $p$ / length $\bar{L}$**, **selection rule $g$**, or **effective throughput $R$** (`~1,044 tok/s/GPU` wall-clock average, generating `~45M` tokens in 6 hours on `2× RTX 5090`).

#### Summary of Measured Ablations (Fuho)

| Change | Lever | Measured Effect | Setting |
| :--- | :---: | :--- | :--- |
| Audit attempt disagreements → fix structural traps in preprocessing | $p$ | **PA `0.478 → 0.651` (`+0.173`)** | Public dev |
| Coverage-first scheduling (vs. one-question-at-a-time) | $\bar{n}$ | **PA `0.607 → 0.780` (`+0.173 ± 0.073`)** | 300 train Q, 57% time cap |
| Full tool output (`20,000` vs. `7,000` chars) | $p$ | **PA `0.847 → 0.877`** (train); **`0.597 → 0.641`** (public) | Paired comparison |
| Lead-by-two SPRT stopping (`3–1` vs. `2–1` finals) | $g$ | Finals accuracy **`83% → 96%`** | Train |
| FP8 GEMM via `cuBLAS` `torch._scaled_mm` + fused epilogue (vs. CUTLASS) | $R$ | Decode **`1,083 → 1,384 tok/s` (`+28%`, 8 sess.)**; **`2,080 → 2,563` (`+23%`, 16 sess.)**; MLP block `288 → 194 µs` | `2× RTX 5090` (`sm_120`), identical outputs |
| SGLang `HiCache` (64 GB host-RAM prefix cache) | $R$ | Prefill cache hit **`31% → 89%`**; throughput **`+24%`** | 15-min A/B, up to 16 sess. |
| `DFlash2` speculative drafter (vs. `DFlash`) | $R$ | Acceptance **`4.24 → 4.64` tok/step** (`MTP` was `3.15` vs. `DFlash` `4.84` @ blk 16); decode **`+4.5%`** | `2× RTX 5090`, 8 sess., blk 8 |

*(Compounded serving speedup: `1.28 × 1.24 × 1.045 ≈ 1.66×` if independent.)*

1. **Lossless Preprocessing & Disk Memory (`catalog.md`)**:
   - Strict invariant: **preprocessing never applies the rulebook, removes nothing, and decides nothing** — it writes Parquet tables + a compact `catalog.md` injected into every attempt's prompt, keeping raw values alongside derived views (`__source_file`, `__source_sheet`, `__excluded` for repeated headers/footers/summary rows, `__number`/`__unit`, `__filled` for blank continuation lines, duplicate-row flags instead of drops, `__base` canonical spelling, and yearless dates inferred from sheet names).
   - Lists distinct values for low-cardinality text columns (e.g., all 4 status labels) right in the catalog, plus a **one-time per-shop LLM label-alignment pass** reading raw status strings against the rulebook and appending the result to `catalog.md`.
2. **Minimal Two-Tool Persistent Sandbox (`bubblewrap` + MCP)**:
   - Only **2 tools**: a persistent stateful Python kernel exposed over MCP stdio (one per attempt, inside `bubblewrap` with `/data` read-only and no network) + typed `submit_answer`. Loading a 50k-row sheet once and iterating cheaply makes a 9B model viable.
   - Resource fences born from real crashes: `120 s` per-call alarm/hard stop, `16 GB` Python `RLIMIT_AS` (raises `MemoryError` on runaway pandas joins), **`8 GB / 2 threads` DuckDB `memory_limit`** (DuckDB's allocator crashes under `RLIMIT_AS` alone!), **`24 GB` RSS watchdog** over the whole kernel, and **temporary directory size cap** (after one dev DuckDB query spilled **`135 GB`** of temp files!).
   - **Don't over-clip tool output**: Clipping to `7,000` chars with hints looked like a free $\bar{L}$ win, but hurt both train (`0.877 → 0.847`) and public (`0.641 → 0.597`) because the model kept issuing extra calls to inspect truncated output.
3. **Forked Rust Codex CLI (`zaic-fuho/codex`) — 4 Surgical Opt-In Changes**:
   - **Real token budgets (`tokenizer.json`)**: Upstream estimates `4 bytes/token`, which severely undercounts Vietnamese text and numbers and overruns context.
   - **Session & rollout budgets**: Injects a developer message before automatic compaction so long sessions save state and exit cleanly instead of being cut mid-thought.
   - **Cache-friendly compaction**: Upstream drops the tool list during compaction, mutating the first few thousand tokens and destroying the entire prefix cache ($\ell_{\text{hit}} \to 0$). Keeping the tool list with **`tool_choice: none`** preserves the prefix for SGLang `HiCache`.
   - **Headless trimming**: Strips interactive MCP resource browsing and `request_user_input`.
4. **SPRT Anytime Voting, Coverage-First Scheduling & Disagreement Auditing**:
   - If attempt accuracy is $p$ and two wrong attempts collide on the same wrong answer with probability $\kappa$ (small for numeric totals):
     $$\Pr(\text{correct} \mid \text{2 agree}) = \frac{p^2}{p^2 + (1-p)^2 \kappa}$$
     At $p = 0.6, \kappa = 0.2$, this is **`0.92`** — unless a **structural data trap** pushes $\kappa \to 1$ (every attempt makes the same mistake).
   - **Sequential stopping rule (SPRT with symmetric boundary `±2`)**: Stop sampling a question once the leader has **`≥ 2` votes AND leads every rival by `≥ 2`** (max `8` attempts). On Private 2, **`262/457`** answerable questions settled in just `2` attempts (`2–0`), and only `25` used all `8`. (Train finding: short first attempts `< 10k` tokens were `93%` accurate vs. `63%` for `20–40k` tokens.)
   - **Final selection rule**: Submit leader if `≥ 2` votes and no tie; submit a lone answer *only* if `≤ 3` attempts ran (protects against an early deadline while rejecting 1 survivor among `4+` failed/conflicting attempts); otherwise abstain.
   - **Coverage-first anytime schedule**: Every question gets attempt `1` before any gets attempt `2`; first two-thirds of budget caps questions at `≤ 4` attempts before any gets a `5th`; final third allocates to uncertain questions (no answer, ties, narrow leads) **cheapest first**. Rewrites `submission.jsonl` after every finished attempt.
   - **Disagreement as a label-free debugging signal**: Auditing where `6` independent attempts disagreed on weak public businesses required **zero ground-truth labels** and immediately exposed every major structural trap (hidden totals, copied order totals, missed order keys, voucher/shipping lines, status drift) → fixing them structurally jumped public PA **`0.478 → 0.651`**.
   - **Reproducibility math**: Two 6-hour runs on a balanced 500-Q public sample scored **`0.724` vs. `0.706`** (gap `0.018`, `435/463 = 94%` agreement; theoretical $\operatorname{sd} \approx \sqrt{33 + 28 \cdot 2}/500 \approx 0.019$); on Private 2, `376/419 = 90%` agreement ($\operatorname{sd} \approx 0.022 < 0.03$).
5. **Patched SGLang (`zaic-fuho/sglang`) & Function-Preserving `DFlash2` Drafter**:
   - **FP8 GEMM via `cuBLAS` epilogue**: FP8 GEMMs consumed `49–56%` of decode GPU time. On `sm_120` (RTX 5090), short-wide decode shapes (`M` = few dozen, `N, K` in thousands) ran faster with `torch._scaled_mm` using unit scales followed by a single fused $s_x s_w^\top$ multiply (`194 µs` vs. `220 µs` Marlin 4-bit vs. `288 µs` default CUTLASS; note cuBLAS's native row-wise scale mode was slow on `sm_120`).
   - **Selective sampling header (`X-Sampling`) + seeded DFlash sampling**: Only voting attempts sample (`T=0.6, top-p=0.95, top-k=20`, fixed seed per attempt); all other calls stay greedy.
   - **Function-preserving `DFlash2` (`1.47B`, 6 layers, block `γ=8`)**: Copied all 69 tensors from `Ornith-1.5-9B-DFlash`, added grouped dynamic depthwise conv (`J=2`, group 16) initialized to **exact identity** ($k_0 = [1, 0], P = 0$) plus a low-rank (`256`) top-`16` bilinear transition selector initialized with **$E^{\text{succ}} = 0$** so $f_{\text{DFlash2}}(\cdot; \theta_0) \equiv f_{\text{DFlash}}(\cdot)$ at step 0. Trained in `SpecForge` on `65,139` **TRAIN-split-only** windows (stripping any row mentioning the public folder) in 3 stages: **B1** new modules only (`178.7M`, `lr=5e-4`, `600` steps) → **B2** all params (`lr=5e-5`, `2,400` steps) → **B3** continue B2 (`lr=3e-5`, new seed/order, `6,000` steps).

### 3.2 DUCNTM (#2, `0.442` Private / `0.879` Public): Structure Card, Sandbox Guards & Blind Tie-Break

DUCNTM's ablations on Public LB (`1,000` Q) and held-out train (`175` Q / `238` Q) document what moves single-model accuracy — and the exact progression across `0.560 → 0.879`:
- **Model scaling vs. SFT (held-out train)**: `Qwen3-14B` base `-0.420` → `+ SFT (27B teacher)` `+0.122` (`+0.542`); `Qwen3.5-9B` base `0.448` → `+ full rulebook in prompt` `0.608` (`+0.160`) → `+ statuses → 4 rulebook labels` `0.665` (`+0.057`); **`Gemma-4-12B-it` unmodified `0.777`** → `+ answer-format fix` `0.819` (`+0.042`) → `+ 3-pass majority vote` `0.840` (`+0.021`). On Public LB, unmodified `Gemma-4-12B-it` hit **`0.560`** on its first try vs. SFT `Qwen3-14B` peaking at **`0.253`** after a week (`+0.307` jump!).
- **Data layer built concurrently while vLLM loads** (`24` questions in parallel, `345/360 min` used).
- **Measured Structure Card**: Explicitly tells the model table granularity (`one row per LINE ITEM; 86,142 orders`) and which money columns are per-line vs. per-order. Adding `structure layer + notes v5` gave the largest single Public jump: **`0.671 → 0.803` (`+0.132`)**!
- **Harness telemetry & surgical fixes**:
  - `get_rules` cap `14 → 90` rules (`55.7%` of calls were truncating rules; teacher `94.4%` with all rules vs. `83.0%`).
  - Data-tool output cap `6k → 12k` chars (`52%` of `get_business_context` calls had been truncated).
  - Repair tool calls broken by negative numbers (`10/2,000` runs lost their answer; `+6` public answers).
  - **Tool-call telemetry (`2,808` calls on `310` train Q)**: `execute_python` = `54.7%` of calls (`14%` failure rate); `check_data_coverage` was *never called* by the model! Questions with a Python error finished **`80.5%` right vs. `92.1%` without** — proving retries do not fully recover and silent bugs must be fixed where the model cannot see them. Average calls/Q: `8.8` (right), `10.5` (wrong), `18` (abstain).
- **Blind Pass-3 tie-break (`0.803 → 0.868`)**: Run Pass 1 + Pass 2 independently (agree on `89.7%` of `175` Q, then **`96.6%` right**; when all 3 agree on `150/175` Q, **`97.3%` right**; contradicted answers are only `41%` right → abstain!). On the `10.3%` ties, run an **independent blind Pass 3** (`2-of-3` vote, else abstain). Crucially, **an arbiter LLM that read both answers scored *worse* (`0.850` vs. `0.868` Public)** because it biased toward following one side!

---

## 4. Empirical Negative Results & Production Failures

| Tested Hypothesis / Incident | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Fine-tuning weaker base (`Qwen3-14B` SFT) vs. unmodified stronger base (`Gemma-4-12B-it`)** (DUCNTM) | Public `≤ 0.253` vs. `0.560` first try; SFT v2 lower eval loss yet Public **`-0.184`** | SFT lifted answered accuracy on held-out train (`25.7% → 58.8%`) mostly by teaching *when to stay silent*, not unseen layouts; every tool change required retraining. |
| **RFT / self-training on own correct solutions** (DUCNTM) | **`+0.004`** (`0.819 → 0.823`, $p = 0.9$, no gain) | Once `~90%` right on train, remaining errors are concepts train never contains (vouchers, instalments, short names). |
| **Arbiter LLM reading both conflicting answers** (DUCNTM) | Public **`0.850` vs. `0.868`** (blind Pass 3) | Reading both drafts breaks independence; the arbiter sycophantically follows one side instead of re-deriving. |
| **Clipping tool output too aggressively** (Fuho `7k vs 20k`; DUCNTM `6k vs 12k`) | Fuho **`-0.030` train / `-0.044` public**; DUCNTM `52%` of context calls cut | Model burns extra turns re-fetching truncated data or misses critical columns/rules. |
| **BF16 recurrent (GDN) state & NVFP4 weights** (Fuho) | BF16 GDN state lost **`0.03–0.05` acc**; NVFP4 flipped **`2.5%`** greedy answers vs. **`1.41%`** for FP8 | Recurrent/DeltaNet state needs **FP32**; a small fixed-probe greedy **flip-rate proxy** cheaply rejects lossy quantizations before a 6-hour run. |
| **Whole-unit preprocessing bug (untested fallback)** (Fuho) | **43 forced abstentions on Private 2** (`1` of `17` shops completely lost!) | Duplicate-row flag existed on only `2/18` sheets → Parquet mixed `True`/`False`/blank as text → `.sum()` concatenated `'FalseFalse…'` → uncaught `int()` crash skipped `catalog.md`. Fallback had only been tested with 1 bad file inside a working shop, *never* a whole failing shop! |
| **Uncapped DuckDB temp dir & `RLIMIT_AS` alone** (Fuho) | Single query spilled **`135 GB`**; DuckDB crashed under `RLIMIT_AS` | Always set DuckDB `memory_limit`, `temp_directory` cap, and an outer RSS watchdog. |
| **Over-tuning prompt notes / micro-heuristics** (DUCNTM) | Auditing-agent `notes v7`: train **`281 → 267`** (`1` vague sentence turned `9` lists into tables); fill debt-ledger continuation: Public **`0.879 → 0.875`**; join-repeat warning: only `4.2%` wrong (noise); short-month parser v2: rejections `39% → 0` but `0` score gain | Model already solved `514/530` date filters without parser v2; vague prose edits and rule-specific patches overfit or cause regressions. |
| **Public-LB `0.879` → Private 2 `0.442` shakeup** (DUCNTM vs. Fuho `0.598`) | `-0.437` drop vs. Fuho's `0.71–0.72 → 0.598` | Hard-coded status-label mappings and Public-iterated notes/rules are brittle against `17` unseen shops & shifted rulebooks/layouts; lossless, zero-rulebook preprocessing + SPRT multi-pass voting generalized far better. |

---

## 5. Verified Primary Sources
- **Official Challenge**: [challenge.zalo.ai](https://challenge.zalo.ai/)
- **1st Place (Fuho — Đoàn Đình Toàn)**: [Full Solution Writeup (`blog.toandd.com`)](https://blog.toandd.com/techs/2026/12/07/zalo-ai-challenge) · [GitHub (`zaic-fuho/zaic2026-datamate`)](https://github.com/zaic-fuho/zaic2026-datamate) · Forks: [`zaic-fuho/codex`](https://github.com/zaic-fuho/codex), [`zaic-fuho/sglang`](https://github.com/zaic-fuho/sglang), [`zaic-fuho/SpecForge`](https://github.com/zaic-fuho/SpecForge) · Official Poster (`DataMate_Fuho.pdf`)
- **2nd Place (DUCNTM — Nguyễn Thế Minh Đức)**: Official Poster (`DataMate_DUCNTM.pdf`, *"Better Harness, Not More Training — An Agent for Messy Small-Business Data"*)
