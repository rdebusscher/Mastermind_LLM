# Multi-Threaded Training Analysis & Design

## 1. Current Bottleneck Analysis

Training with the scaled-up Step 4 architecture (`embDim = 64`, `heads = 4`, `layers = 3`, `ffDim = 128`, ~105k parameters) over 50 epochs completed in `2219.19s` (~37 minutes) while saturating only a single CPU core.

### Where Time Is Spent in [`TrainCli.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/cli/TrainCli.kt)
1. **Sequential mini-batch loop** (`TrainRunner.runTraining`, lines 285–320):
   - Every sequence `seq` in a mini-batch (`batchSize = 32`) runs sequentially on the calling thread:
     `Transformer.forward` $\rightarrow$ `crossEntropyLoss` $\rightarrow$ `computeAccuracy` $\rightarrow$ `Transformer.backward`.
   - With `datasetSize = 7200` (`6480` train sequences $\approx 203$ batches/epoch) or `3600` (`3240` train sequences $\approx 102$ batches/epoch), 100% of forward and backward FLOPs execute on one thread.
2. **Sequential validation pass** (`TrainRunner.runTraining`, lines 328–337):
   - Every sequence in `valSeqs` also runs `Transformer.forward`, `crossEntropyLoss`, and `computeAccuracy` sequentially on the same single thread.

---

## 2. Thread-Safety Audit of the Transformer & Math Layers

An audit of `src/main/kotlin/be/atbash/ai/mastermind/model/transformer/` and `model/math/` confirms that **all forward, loss, and backward operations are already stateless with respect to global/object state**:
- [`Matrix.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/math/Matrix.kt) and [`Activations.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/math/Activations.kt): Pure functions operating only on passed `FloatArray`s and local stack variables.
- [`LayerNorm.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/transformer/LayerNorm.kt), [`MultiHeadAttention.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/transformer/MultiHeadAttention.kt), [`FeedForward.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/transformer/FeedForward.kt), and [`Transformer.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/transformer/Transformer.kt):
  - `weights: TransformerWeights` is **strictly read-only** during `forward` and `backward`.
  - `ForwardCache` is allocated per `forward` call and never shared across sequences.
  - The **only** shared mutable structure in the batch loop is `grads: TransformerGradients`, which `Transformer.backward` accumulates into in place.

---

## 3. Parallelization Strategy: Data-Parallel Mini-Batches vs. Intra-Op Matrix Parallelism

### Why Not Parallelize Inside `Matrix.matmul`?
For this model, per-sequence tensor dimensions are small ($S \approx 25\text{–}45$, $D = 64$, $F = 128$, $H = 4$). Dispatching threads inside individual `matmul` calls would incur thread-synchronization overhead larger than the matrix multiply itself and cause false sharing on small output arrays.

### Recommended Approach: Data-Parallel Sequences Within Each Mini-Batch
Each mini-batch of `batchSize` (e.g., `32`) independent sequences is partitioned across $W$ worker threads (e.g., `W = Runtime.getRuntime().availableProcessors()`):

```text
Main Thread (per batch)
  ├─ Partition batch[0..B-1] into W contiguous slices (for W <= B)
  ├─ Submit W tasks to persistent ExecutorService (invokeAll)
  │    ├─ Worker 0: zero(workerGrads[0]) -> forward/loss/acc/backward on slice 0 -> return (loss, correct, total)
  │    ├─ Worker 1: zero(workerGrads[1]) -> forward/loss/acc/backward on slice 1 -> return (loss, correct, total)
  │    └─ ...
  ├─ Reduce workerGrads[0..W-1] into grads in fixed worker order (0 .. W-1)
  ├─ grads.scaleInPlace(1.0f / batch.size)
  └─ optimizer.step(weights, grads)
```

#### Key Properties
1. **Zero lock contention**: Each worker writes exclusively to its own pre-allocated `TransformerGradients` buffer (`workerGrads[w]`).
2. **Negligible memory overhead**: Each `TransformerGradients` instance for `embDim = 64, layers = 3, ffDim = 128` (~105k floats) is only **~420 KB** (~3.4 MB total for 8 workers), allocated once before the epoch loop.
3. **Exact mathematical equivalence & determinism**:
   - Reducing `workerGrads[0 until activeWorkers]` in fixed index order `0..activeWorkers-1` produces deterministic floating-point results for a given `--threads` setting.
   - `grads.scaleInPlace(1.0f / batch.size)` and `optimizer.step(weights, grads)` remain unchanged on the main thread, so learning rate schedules, gradient clipping, and AdamW updates behave identically to single-threaded training.
4. **Parallel validation pass**:
   - `valSeqs` can be partitioned across the same `ExecutorService` into $W$ slices, with each worker accumulating `(valLossSum, valCorrect, valTotal)` without any gradient buffers.

---

## 4. Implementation Plan

### 4.1 Add Gradient Accumulation Helper in [`TransformerWeights.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/model/transformer/TransformerWeights.kt)
Add a method on `TransformerGradients`:
```kotlin
fun addInPlace(other: TransformerGradients) {
    val dst = allGradientArrays()
    val src = other.allGradientArrays()
    for (i in dst.indices) {
        Matrix.addInPlace(dst[i], src[i])
    }
}
```
*(Or iterate the fields directly to avoid allocating the temporary `List<FloatArray>` on every batch.)*

### 4.2 Add `--threads` Option & Worker Pool in [`TrainCli.kt`](file:///Users/rubus/temp/kotlin/mastermind/src/main/kotlin/be/atbash/ai/mastermind/cli/TrainCli.kt)
- Add `val threads: Int = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)` to `TrainArgs` and `--threads <int>` to `parseArgs` / `printUsage`.
- When `args.threads <= 1`, keep the existing direct single-threaded loop (no executor overhead).
- When `args.threads > 1`:
  - Create a persistent fixed thread pool (`Executors.newFixedThreadPool(args.threads)`) and shut it down in a `try { ... } finally { executor.shutdown() }` block.
  - Pre-allocate `val workerGrads = List(args.threads) { TransformerGradients.create(config) }`.
  - For each mini-batch, split `batch` into `numWorkers = minOf(args.threads, batch.size)` contiguous sublists, run `executor.invokeAll(tasks)`, and accumulate `workerGrads[0 until numWorkers]` into `grads`.
  - Partition `valSeqs` across `minOf(args.threads, valSeqs.size)` tasks for the validation pass.

### 4.3 Optional Complementary Speedups
1. **Avoid temporary list allocations in `TransformerGradients.zero()` / `scaleInPlace()` / `addInPlace()`**: Iterating fields directly instead of building `allGradientArrays()` removes minor per-batch allocations.
2. **Batch size tuning with multi-threading**: When using e.g. 8 threads, `--batch-size 64` (8 sequences per worker per barrier instead of 4) cuts thread-barrier overhead in half; if raising `--batch-size`, scale `--lr` proportionally if needed.

---

## 5. Expected Speedup & Verification

- **Expected speedup**: On an 8-core CPU (e.g. Apple Silicon / modern x86), data-parallel mini-batch execution typically achieves **4×–6.5×** wall-clock speedup (reducing a `~2200s` 50-epoch run to roughly **5–9 minutes**), bounded mainly by memory bandwidth and per-batch barrier synchronization.
- **Verification**:
  1. Unit test in `TrainCliTest` verifying that `runTraining` with `threads = 1` and `threads = 4` (with `augmentEpochs = false` and fixed seed) produce matching `finalTrainLoss`, `finalValLoss`, `finalTrainAcc`, and `finalValAcc` within floating-point tolerance (`~1e-4`).
  2. CLI benchmark comparing wall-clock epoch time at `--threads 1` vs default `--threads`.
