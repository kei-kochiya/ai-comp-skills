# Santa 2024 — The Perplexity Permutation Puzzle: Black-Box LLM Combinatorial Search Post-Mortem

> **Competition**: [Santa 2024 — The Perplexity Permutation Puzzle](https://www.kaggle.com/competitions/santa-2024) *(Kaggle Featured; deadline Jan 31, 2025; closed Feb 1, 2025)*  
> **Platform**: Kaggle  
> **Participation & Prize**: **`1,514` teams** (`6,175` entrants, `1,720` participants, `23,729` submissions) · **`$50,000`** (`$12k / $10k / $10k / $8k` + `$10k` Rudolph Prize)  
> **Track**: Discrete Permutation Optimization Over an Expensive Neural Oracle (`Gemma 2 9B`), Online Surrogate Pruning, Batched GPU Scoring & Position-Bias Mitigation  
> **Task & Metric**: Reorder the words of `6` scrambled holiday passages (`id 0..5`; up to `100` words on `id 5`) to minimize **average perplexity** ↓ under `Gemma 2 9B` *(identical rows for Public & Private LB; **top `13` teams tied at `246.81784`**, broken by earliest submission timestamp!)*.

---

## 1. Official Final Top-5 Leaderboard

| Rank | Team | Final Perplexity ↓ | Entries | Core Search Algorithm | Primary Source |
| :---: | :--- | :---: | :---: | :--- | :--- |
| 🥇 **1st** | **`Hamiltonians`** | **`246.81784`** | `196` | **ILS + depth-bounded threshold DFS + online-trained `1.3M` NN pruner** (`<1/10` exact Gemma calls!) | [Writeup](https://www.kaggle.com/competitions/santa-2024/writeups/hamiltonians-1st-place-solution) · [GitHub (`Lgeu/santa2024`)](https://github.com/Lgeu/santa2024) |
| 🥈 **2nd** | **`Word Salad`** | **`246.81784`** | `111` | **3-stream basin-climbing / flip-free `k`-opt ILS / priority-queue BFS** + first-letter cross-boundary kick | [Writeup](https://www.kaggle.com/competitions/santa-2024/writeups/word-salad-2nd-place-solution) · [`@zaburo`](https://www.kaggle.com/competitions/santa-2024/discussion/560533) · [`@solverworld`](https://www.kaggle.com/competitions/santa-2024/discussion/560565) |
| 🥉 **3rd** | **`SantaMizers`** | **`246.81784`** | `295` | **Adaptive-weight `12–15`-op SA** (`1.2×` reward / `0.9–1.0×` penalty) + inverse-perplexity word importance + cyclic cooling | [Writeup](https://www.kaggle.com/competitions/santa-2024/writeups/santamizers-3rd-place-solution) |
| **4th** | **`Santa Master`** | **`246.81784`** | `58` | **ILS + beam-search delete-and-reinsert** + structural `Function + sorted(Content1) + sorted(Content2)` split | [Writeup](https://www.kaggle.com/competitions/santa-2024/writeups/santa-master-4th-place-solution) |
| **5th** | **`Moș Noël`** | **`246.81784`** | `293` | **Multi-point `best + M` threshold SA** (`bs=104`, `98%` A100 util) + ATSP `double root & stem` + **discounted perplexity** | [Writeup](https://www.kaggle.com/competitions/santa-2024/writeups/mo-no-l-5th-solution-cpmp-part) |

---

## 2. Core Winning Breakthroughs

### 2.1 Online-Trained Tiny Neural Surrogate Pruning (`>10×` Speedup, `Hamiltonians` #1)
- Evaluating `Gemma 2 9B` on every neighbor in a full `k`-opt scan is the bottleneck. `Hamiltonians` trained a **lightweight `1.3M`-parameter neural network (`< 1/5,000` the size of Gemma 2 9B!) *online during the search*** to screen candidate neighbors before calling Gemma — **cutting exact Gemma evaluations to `< 1/10` of total neighbors!**
- **ILS + depth-bounded threshold DFS**: From `best_words`, run `3` rounds of `kick` (random swap, or remove contiguous segment & randomly reinsert each word) → greedy DFS local search exploring `remove-small-set & reinsert` neighbors, immediately returning on strict improvement and recursing when `score(neighbor) < get_threshold(best_score, depth)` (e.g., `1.1 × best_score` at shallow depth, tightening to `best_score` deeper), capped by node-count limits.

### 2.2 Asymmetric Flip-Free Neighborhoods, Threshold SA & Structural Decompositions
- **Flip-free moves respect causal left-to-right asymmetry (`Word Salad`, #2)**: Because autoregressive perplexity is **not** reversal-symmetric (unlike Euclidean TSP), standard `2-opt` reversals are destructive. `#2` restricted moves to **flip-free neighborhoods**: (1) single-word delete-insert, (2) phrase delete-insert, (3) **double-bridge phrase swap**, and restricted `k`-opt (`k=3, max_moving_size=5` and `k=4, max_moving_size=1`; full `id 5` scan took `~18 min` on RTX 4090).
- **Structural space-factorization (`Santa Master`, #4; `Word Salad`, #2)**:
  - Separating `Function words` + `Content words` slashed the factorial space on `id 4` (`50! → 14! + 36!`, **`74.33 → 67.54`**) and `id 5` (`100! → 20! + 80!`, **`36.58 → 32.4`**).
  - Splitting alphabetically sorted content words into two blocks (`Function + sorted(Content1) + sorted(Content2)`) shattered the `32` barrier on `id 5` (**`32.41 → 28.574555`**, LB `246.82532`); moving `"and"` out of function words reached **`28.529695` (LB `246.81784`)**!
  - On `id 3`, sweeping fixed start/end words (`magi` start / `valid_length`-increasing holiday words) jumped **`197.5–198.93 → 191.73`**.
- **Adaptive multi-operator SA & global `best + M` threshold (`#3`, `#5`)**:
  - `#3` maintained multiplicative selection weights over `12–15` operators (`1.2×` on new best, `0.9–1.0×` penalty on misses) + word-importance inverse-perplexity sampling + explicit equal-score tie tracking.
  - `#5` ran **multi-point parallel SA (`bs=104` on A100)** replacing exponential Metropolis acceptance with a **deterministic global upper-bound `best + M`**, replacing discarded beams via crossover with `best`, and mixing `k`-opt (`k ≤ 10`), best-insertion, and ATSP **`double root and stem`** moves.
- **Fixing early-token prefix bias (`Moș Noël`, #5)**: In causal LLMs, early tokens sit near baseline perplexity variance while conditioning the entire suffix, so greedy local search under-explores prefix edits. `#5` divided token logits by the running mean logit per position (**discounted perplexity**) and ran explicit **prefix-restricted moves**.

### 2.3 Batched GPU Oracle Engineering & `fp16` Hardware-Parity Trap
- **Exact batched scoring (`use_cache=False`)**: None of the Top-5 Kaggle writeups used KV-cache prefix reuse across moves — instead, they saturated GPUs (**`98%` avg A100 util** in `#5`) with **`padding_side="right"`**, masking `pad_token_id` to `CrossEntropyLoss.ignore_index` (`use_cache=False`, `float16`; per [Deotte's discussion #548249](https://www.kaggle.com/competitions/santa-2024/discussion/548249)), paired with a **global `dict` memoizing `text → score`**!
- **Hardware & batch-size `fp16` drift**: `#2` caught **T4 vs. RTX 4090 `fp16` ranking inversions** on near-tied optimal strings, and `#5` observed batch-vs-row `fp16` drift (`495.88` vs. `495.45` on `id 0`) — **always re-verify final near-optimal candidates inside the exact host `T4` single-row scoring notebook!**

---

## 3. Empirical Negative Results & What Failed

| Tested Hypothesis | Observed Outcome | Root Cause |
| :--- | :--- | :--- |
| **Differentiable Sinkhorn permutation + KL** (`#5`) | Failed to match discrete ILS/SA | Continuous relaxation of a causal LLM's discrete token embeddings gets trapped in blurred local minima. |
| **Iterative ATSP over next-token logit matrices** (`#5`) | Failed (even with EMA) | Pairwise bigram/transition costs ignore long-range higher-order transformer context. |
| **Genetic Algorithms & MCTS + RL** (`#2`, `#5`) | Failed | No effective EAX-style crossover preserved global causal semantics; MCTS branching factor (`100!`) swamped tiny budgets. |
| **Human-phrase locking** (`#2`) | Blocked global optimum (locking `"gifts of the magi"` missed `"magi is of the grinch"` on `id 3`) | Autoregressive LLM perplexity favors strange sorted/list-like and corpus-artifact sequences, not grammatical English! |
| **Branch-and-Bound with `100×` next-token logit reuse** (`#2`) | `100×` faster lower bound, still failed to prune | Lower bounds from prefix logits were too loose/optimistic to prune `100!`. |
| **`14M` random permutations on `id 5`** (`#2`) | Best `~500` vs. **`28.5`** | Pure random exploration is exponentially blind; structural initialization + ILS/SA is mandatory. |

---

## 4. Verified Primary Sources
- **Competition**: [Kaggle — Santa 2024](https://www.kaggle.com/competitions/santa-2024) · [Batched Perplexity Guide (#548249)](https://www.kaggle.com/competitions/santa-2024/discussion/548249)
- **1st (`Hamiltonians`)**: [Writeup](https://www.kaggle.com/competitions/santa-2024/writeups/hamiltonians-1st-place-solution) · [GitHub (`Lgeu/santa2024`)](https://github.com/Lgeu/santa2024)
- **2nd (`Word Salad`)**: [Writeup](https://www.kaggle.com/competitions/santa-2024/writeups/word-salad-2nd-place-solution) · [`@zaburo` (#560533)](https://www.kaggle.com/competitions/santa-2024/discussion/560533) · [`@solverworld` (#560565)](https://www.kaggle.com/competitions/santa-2024/discussion/560565)
- **3rd (`SantaMizers`)**: [Writeup](https://www.kaggle.com/competitions/santa-2024/writeups/santamizers-3rd-place-solution)
- **4th (`Santa Master`)**: [Writeup](https://www.kaggle.com/competitions/santa-2024/writeups/santa-master-4th-place-solution)
- **5th (`Moș Noël`)**: [Writeup](https://www.kaggle.com/competitions/santa-2024/writeups/mo-no-l-5th-solution-cpmp-part)
