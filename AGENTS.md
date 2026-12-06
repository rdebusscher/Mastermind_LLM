# AGENTS.md — Agent Guidelines & Repository Architecture

Welcome to the **Mastermind LLM** repository. This document defines the engineering standards, architecture, game specifications, design patterns, and CLI/UI commands for AI coding agents operating on this codebase.

All architectural decisions and specifications are derived from the design documents in [`src/planning`](file:///Users/rubus/temp/kotlin/mastermind/src/planning):
- [`01_REQUIREMENTS_ANALYSIS.md`](file:///Users/rubus/temp/kotlin/mastermind/src/planning/01_REQUIREMENTS_ANALYSIS.md): Problem breakdown, Mastermind rules, and language model formulation.
- [`02_ARCHITECTURE_AND_DESIGN.md`](file:///Users/rubus/temp/kotlin/mastermind/src/planning/02_ARCHITECTURE_AND_DESIGN.md): Scratch-built pure Kotlin Transformer math, tensor layers, and backpropagation.
- [`03_DATASET_AND_TRAINING_STRATEGY.md`](file:///Users/rubus/temp/kotlin/mastermind/src/planning/03_DATASET_AND_TRAINING_STRATEGY.md): Information-theoretic teacher solver, digit symmetry augmentation, and Adam optimizer.
- [`04_COMPOSE_UI_SPECIFICATION.md`](file:///Users/rubus/temp/kotlin/mastermind/src/planning/04_COMPOSE_UI_SPECIFICATION.md): JetBrains Compose Desktop UI layout, peg components, and interactive modes.
- [`05_IMPLEMENTATION_PLAN.md`](file:///Users/rubus/temp/kotlin/mastermind/src/planning/05_IMPLEMENTATION_PLAN.md): 7-phase implementation roadmap, directory layouts, and risk mitigations.
- [`06_improve_accuracy.md`](file:///Users/rubus/temp/kotlin/mastermind/src/planning/06_improve_accuracy.md): Diagnosis of training accuracy plateau and solve-rate bottlenecks, plus incremental improvement plan.

---

## 1. Project Mission & Non-Negotiable Principles

The mission of this repository is to create an educational, transparent, and completely self-contained **Large Language Model (LLM)** in Kotlin that plays Mastermind.

> [!IMPORTANT]
> **Zero External Deep Learning Libraries**: Do **not** import PyTorch, TensorFlow, DJL, ONNX, or any pre-packaged machine learning library.
> All tensor primitives, matrix multiplications, activation functions (GELU, Softmax), Layer Normalization, Causal Multi-Head Attention, Cross-Entropy loss, and analytical backpropagation **must be implemented from scratch in pure Kotlin** using flat `FloatArray` buffers (inspired by [w3cj/how-llms-work](https://github.com/w3cj/how-llms-work)).

---

## 2. Mastermind Domain Rules

1. **Secret Code**: Exactly 4 distinct digits selected from $\{1, 2, 3, 4, 5, 6\}$.
   - No duplicate digits allowed in a secret code.
   - Total possible secrets: $P(6, 4) = 6 \times 5 \times 4 \times 3 = 360$ permutations.
2. **Guesses**: A guess must also consist of 4 distinct digits from $\{1, 2, 3, 4, 5, 6\}$.
3. **Feedback Pins**:
   - **Black Pin ($B$)**: Correct digit in the correct slot ($B = \sum_{i=0}^3 \mathbb{I}(G_i = S_i)$).
   - **White Pin ($W$)**: Correct digit in the wrong slot ($W = (\sum_{i=0}^3 \mathbb{I}(G_i \in S)) - B$).
   - Win condition: $B = 4, W = 0$.
   - Exactly 14 possible $(B, W)$ pairs exist; $(3, 1)$ is mathematically impossible.

---

## 3. The LLM Formulation

The game trajectory is modeled as an autoregressive token sequence:
```
[BOS] 1 2 3 4 1B 1W 2 5 3 6 0B 2W 3 2 5 1 4B 0W [EOS]
```

### 3.1 Vocabulary ($V = 19$)
| Token ID | Token String | Description |
|:---|:---|:---|
| 0 | `[PAD]` | Padding token for batch alignment |
| 1 | `[BOS]` | Beginning of game sequence |
| 2 | `[EOS]` | End of game sequence (Win) |
| 3 .. 8 | `1` .. `6` | Game digits |
| 9 .. 13 | `0B` .. `4B` | Black pin counts (0 to 4) |
| 14 .. 18 | `0W` .. `4W` | White pin counts (0 to 4) |

### 3.2 Sequence Layout
- Each turn occupies 6 consecutive tokens: 4 guess digits + 2 feedback tokens ($b\text{B}$, $w\text{W}$).
- Maximum context window length: `contextLen = 64` tokens (sufficient for up to 10 turns).

### 3.3 Validity Masking during Generation
When the LLM predicts the next guess:
- Slot 1: Mask out non-digit tokens ($-\infty$). Sample or take argmax for digit $d_1$.
- Slot 2: Mask out non-digit tokens **and** digit $d_1$.
- Slot 3: Mask out non-digit tokens **and** digits $\{d_1, d_2\}$.
- Slot 4: Mask out non-digit tokens **and** digits $\{d_1, d_2, d_3\}$.
This guarantees the model generates strictly valid 4-digit distinct guesses without illegal repetition.

---

## 4. Package Architecture & Code Layout

Code is located under `src/main/kotlin/be/atbash/ai/mastermind/`:

```
be/atbash/ai/mastermind/
├── core/
│   ├── Code.kt                      # Secret/guess representation, validation
│   ├── Feedback.kt                  # Black/White pin evaluation logic
│   ├── GameState.kt                 # Active board state, turn history
│   └── solver/
│       ├── EntropySolver.kt         # Information-gain / Candidate elimination teacher solver
│       └── TrajectoryGenerator.kt   # Synthetic training game generator + S6 symmetry augmentation
├── model/
│   ├── math/
│   │   ├── Matrix.kt                # matmul, matmulTransA, matmulTransB, addInPlace, xavierInit
│   │   ├── Activations.kt           # Softmax, GELU, and analytical derivatives
│   │   └── Init.kt                  # Xavier/He parameter initialization
│   ├── transformer/
│   │   ├── TransformerConfig.kt     # Hyperparameters (embDim=32, heads=4, layers=2, contextLen=64)
│   │   ├── TransformerWeights.kt    # Parameter arrays and gradient buffers
│   │   ├── LayerNorm.kt             # LayerNorm forward and backward
│   │   ├── MultiHeadAttention.kt    # Causal scaled dot-product multi-head attention + backprop
│   │   ├── FeedForward.kt           # Linear -> GELU -> Linear forward and backward
│   │   └── Transformer.kt           # Full forward pass, cross-entropy loss, backward pass
│   ├── tokenizer/
│   │   ├── MastermindToken.kt       # Enum/sealed class of all 19 tokens
│   │   └── Tokenizer.kt             # Encode/decode between strings/game turns and IntArray
│   ├── optimizer/
│   │   └── AdamOptimizer.kt         # Adam with first/second moments and gradient clipping
│   ├── serialization/
│   │   └── ModelSerializer.kt       # Save/load model config and weights to/from JSON
│   └── generator/
│       └── MastermindLlmPlayer.kt   # Autoregressive generation with validity masking
├── cli/
│   ├── TrainCli.kt                  # Training CLI runner (progress bar, loss curves, model export)
│   └── TestCli.kt                   # Benchmark CLI runner (average steps, step distribution)
└── ui/
    ├── MainUi.kt                    # Compose Desktop application window
    ├── state/
    │   ├── GameUiState.kt           # Immutable UI state data class
    │   └── GameViewModel.kt         # Coroutine-backed UI state holder
    └── components/
        ├── BoardView.kt             # Previous turns and pin history
        ├── PegView.kt               # Colorful circular pegs (1=Red, 2=Blue, 3=Green, etc.)
        ├── PinGridView.kt           # 2x2 grid for Black and White feedback pins
        └── AiInspectorView.kt       # Live token prompt visualizer and next-digit probabilities
```

---

## 5. Development & Testing Commands

All commands are run using Maven from the repository root:

### 5.1 Build & Test
```bash
# Compile Kotlin sources
mvn compile

# Run all unit tests
mvn test

# Run a specific test class
mvn test -Dtest=TransformerTest
```

### 5.2 Training CLI (`TrainCliKt`)
```bash
# Run training with default parameters (20 epochs, saves to mastermind-model.json)
mvn exec:java -Dexec.mainClass="be.atbash.ai.mastermind.cli.TrainCliKt"

# Run training with custom arguments
mvn exec:java -Dexec.mainClass="be.atbash.ai.mastermind.cli.TrainCliKt" \
  -Dexec.args="--epochs 25 --lr 0.001 --dataset-size 3600 --output custom-model.json"
```

### 5.3 Evaluation CLI (`TestCliKt`)
```bash
# Benchmark model across all 360 secret codes
mvn exec:java -Dexec.mainClass="be.atbash.ai.mastermind.cli.TestCliKt" \
  -Dexec.args="--model mastermind-model.json"
```

### 5.4 Compose Desktop UI (`MainUiKt`)
```bash
# Launch Compose Desktop UI
mvn exec:java -Dexec.mainClass="be.atbash.ai.mastermind.ui.MainUiKt"
```

---

## 6. Implementation Guidelines for Agents

1. **Memory & Performance**:
   - Keep tensors as flat 1D `FloatArray` buffers indexed via `(row * numCols + col)`.
   - Avoid creating temporary wrapper objects inside hot forward/backward loops.
   - Pre-allocate gradient buffers in `TransformerWeights` rather than allocating on each batch.
2. **Numerical Stability**:
   - When computing `softmax(x)`, always subtract `max(x)` before exponentiation:
     $$\text{softmax}(x_i) = \frac{e^{x_i - \max(x)}}{\sum_j e^{x_j - \max(x)}}$$
   - Apply epsilon ($\epsilon = 10^{-5}$) in LayerNorm and Adam to prevent division by zero.
   - Use gradient clipping (global norm $\le 1.0$) during backpropagation.
3. **Data Augmentation**:
   - Never train exclusively on a fixed first guess like `1 2 3 4`.
   - Use digit-permutation augmentation ($S_6$) in `TrajectoryGenerator` to ensure symmetry across all digits.
4. **Compose UI State Flow**:
   - State updates must follow Unidirectional Data Flow: `GameUiState` is immutable, mutated solely via `GameViewModel` methods.
   - Do not perform heavy inference or training on the Compose UI main thread; always dispatch via `Dispatchers.Default` or `Dispatchers.IO`.
