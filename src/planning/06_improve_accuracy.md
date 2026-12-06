# Mastermind LLM — Accuracy & Solve-Rate Improvement Analysis

## 1. Observed Baseline & Diagnostic Measurements

Training run evaluated:
```bash
./train.sh --epochs 50 --lr 0.001 --dataset-size 3600 --output custom-model.json
```

- **Training convergence**:
  - Epoch 26/50: Train Loss `0.5754`, Val Loss `0.6178`, Train Acc `73.4%`, Val Acc `71.8%` (~`15.2s/epoch`).
  - Epoch 50/50: Train Loss `0.5125`, Val Loss `0.5898`, Train Acc `76.3%`, Val Acc `73.3%` (~`15.2s/epoch`).
- **Benchmark across all 360 secret codes (`./test.sh --model custom-model.json`)**:
  - **Win Rate ($\le 10$ turns)**: `33.1% (119/360)` (`115` solved in $\le 6$ turns, `4` in 7–10 turns, `241` unsolved `>10`).
  - **Teacher Baseline (`EntropySolver`)**: `100.0% (360/360)`, `4.03` average steps, max `5` steps.
  - **Invalid Guess Rate**: `0.0% (0/2861)` (validity masking works as designed).
  - **Repeated Guess Games**: `17.2% (62/360)`.
- **Failure breakdown across the 241 unsolved games**:
  - `60 / 241` enter loops repeating an identical previously played `Code`.
  - `87 / 241` already contradict Turn 1's feedback on Turn 2.
  - Almost all wins occur within Turns 1–5 (`113/119`); once a game passes Turn 5, recovery almost never happens (`6` wins in Turns 6–10 vs `241` failures).

---

## 2. Root Cause Analysis

### 2.1 Why More Epochs Alone Will Not Fix This
At Epoch 50, `Train Loss` (`0.5125`) is already diverging downward from `Val Loss` (`0.5898`), meaning the model is beginning to overfit the `3,240` training sequences. Adding more epochs without changing the objective, data, or model architecture will only widen the generalization gap.

### 2.2 Unpredictable Tokens Pollute Loss & Accuracy
In [`TrajectoryGenerator.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/core/solver/TrajectoryGenerator.kt) and [`TrainCli.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/cli/TrainCli.kt), `crossEntropyLoss` and `computeAccuracy` evaluate **every** active token in:
```text
[BOS]  d1 d2 d3 d4  b1 w1   d1' d2' d3' d4'  b2 w2  ...  [EOS]
```
Two groups of tokens are mathematically unpredictable from the causal prefix (because the secret is hidden):
1. **Turn 1 opening digits (`d1..d4`)**: With $S_6$ permutation augmentation across batches, `[BOS] -> d1` is nearly uniform over 6 digits (theoretical max accuracy $16.7\%$).
2. **Feedback pins (`b_t, w_t`)**: Black and white pin counts depend on the unknown secret, not the preceding guess.

Roughly **30–35% of all active target tokens** are inherently stochastic, creating an artificial token-accuracy ceiling near **~75–80%** and injecting noisy gradients from feedback prediction.

### 2.3 Untrained Positional Embeddings Past Turn 5 (`posEmb[31..63]`)
- `EntropySolver` solves 100% of codes in **1 to 5 turns** ($\le 1 + 5 \times 6 + 1 = 32$ tokens, `activeLength <= 31`).
- Positions `31..63` are always `[PAD]` (`target = -1` / `ignoreIndex`) during training.
- Because causal attention masks future positions (`j > i`) in [`MultiHeadAttention.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/transformer/MultiHeadAttention.kt), positions `31..63` receive **zero cross-entropy gradient** throughout training (only AdamW weight decay).
- Whenever the LLM fails to solve within 5 turns at test time, Turn 6+ executes against **untrained random positional embeddings**, causing severe covariate shift and degenerate loops.

### 2.4 Insufficient Model Capacity
- [`TrainCli.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/cli/TrainCli.kt) defaults to `embDim = 32`, `heads = 4` (`headDim = 8`), `layers = 2`, `ffDim = 64` (**20,435 parameters** — smaller than `DEFAULT_FF_DIM = 128` in [`TransformerConfig.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/transformer/TransformerConfig.kt)).
- Intersecting multiple `(guess, B, W)` constraints across 360 permutations and up to 5 turns requires greater depth and embedding width.

### 2.5 Limited Dataset Diversity
- `datasetSize = 3600` covers only **10 of the 720** permutations in $S_6$, and `generateBaseGames()` uses a single fixed opening guess (`1 2 3 4`) with deterministic tie-breaking.
- The model therefore observes only 10 opening moves and a narrow slice of the combinatorial game tree.

### 2.6 Training Compute Waste on Padding
- Every sequence is padded to `contextLen = 64` and [`Transformer.forward`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/transformer/Transformer.kt) / `backward` runs the full `64 × 64` attention matrix on every example, even though active lengths are `~20–31` tokens (~4–6× slower per epoch than trimming to `activeLength`).

### 2.7 No Repetition Guard at Inference
- [`MastermindLlmPlayer.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/generator/MastermindLlmPlayer.kt) prevents duplicate digits *within* a single guess, but does not prevent repeating an identical previous `Code` from `history` under greedy decoding.

---

## 3. Incremental Improvement Roadmap

Apply and benchmark these changes **one step at a time**:

### Step 1: Trim Training Sequences to `activeLength` (Speedup)
- In [`TrainCli.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/cli/TrainCli.kt), pass `seq.inputTokens.copyOf(seq.activeLength)` and `seq.targetTokens.copyOf(seq.activeLength)` to `Transformer.forward`, `crossEntropyLoss`, `computeAccuracy`, and `Transformer.backward`.
- **Expected effect**: ~3–5× faster epochs without changing model math, enabling larger datasets and models.

### Step 2: Mask Loss & Accuracy on Unpredictable Tokens
- In [`TrajectoryGenerator.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/core/solver/TrajectoryGenerator.kt), set `targetTokens[i] = -1` (`ignoreIndex`) for feedback pin positions (`b_t, w_t`) and optionally Turn 1's opening digits (`d1..d4`).
- **Expected effect**: Eliminates feedback gradient noise and makes reported accuracy reflect true next-guess prediction accuracy.

### Step 3: Expand Dataset Diversity & Longer Recovery Trajectories
- Vary the opening guess across random codes (not only `perm(1 2 3 4)`), generate larger datasets or apply fresh random $S_6$ permutations each epoch, and optionally include a fraction of suboptimal/perturbed early turns so trajectories reach turns 6–8 and train `posEmb[31..]`.
- **Expected effect**: Generalizes across $S_6$, eliminates untrained `posEmb` slots, and reduces Turn-2 contradictions.

### Step 4: Scale Up Transformer Capacity & Optimizer Tuning
- Increase default training architecture (e.g., `embDim = 64`, `heads = 4`, `layers = 3` or `4`, `ffDim = 128` or `256`).
- Add learning rate scheduling (warmup + cosine decay) and exclude 1D LayerNorm/bias vectors from decoupled weight decay in [`AdamOptimizer.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/optimizer/AdamOptimizer.kt).
- **Expected effect**: Stronger multi-turn constraint representation and smoother late-epoch convergence.

### Step 5: Inference Repetition Guard (Optional Fallback)
- In [`MastermindLlmPlayer.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/generator/MastermindLlmPlayer.kt), detect if a generated `Code` was already played in `history` and fallback/resample to avoid infinite loops.
- **Expected effect**: Eliminates repeated-guess failures (`17.2% -> 0%`).
