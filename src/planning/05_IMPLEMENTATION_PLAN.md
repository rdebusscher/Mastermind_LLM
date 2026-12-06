# Mastermind LLM — Detailed Implementation Plan

## 1. Project Directory & Package Structure

```
mastermind/
├── pom.xml
├── src/
│   ├── planning/
│   │   ├── 01_REQUIREMENTS_ANALYSIS.md
│   │   ├── 02_ARCHITECTURE_AND_DESIGN.md
│   │   ├── 03_DATASET_AND_TRAINING_STRATEGY.md
│   │   ├── 04_COMPOSE_UI_SPECIFICATION.md
│   │   └── 05_IMPLEMENTATION_PLAN.md
│   ├── main/
│   │   ├── kotlin/
│   │   │   └── be/atbash/ai/mastermind/
│   │   │       ├── core/
│   │   │       │   ├── Code.kt               # 4-digit code representation & validation
│   │   │       │   ├── Feedback.kt           # Black & White pin computation
│   │   │       │   ├── GameState.kt          # Game round and turn tracker
│   │   │       │   └── solver/
│   │   │       │       ├── EntropySolver.kt  # Candidate elimination / Information Gain solver
│   │   │       │       └── TrajectoryGenerator.kt # Generates training datasets
│   │   │       ├── model/
│   │   │       │   ├── math/
│   │   │       │   │   ├── Matrix.kt         # Flat FloatArray operations (dot, add, matmul, transpose)
│   │   │       │   │   ├── Activations.kt    # Softmax, GELU, and their analytical derivatives
│   │   │       │   │   └── Init.kt           # Xavier / He weight initialization
│   │   │       │   ├── transformer/
│   │   │       │   │   ├── TransformerConfig.kt  # Dimensions (embDim, heads, layers, etc.)
│   │   │       │   │   ├── TransformerWeights.kt # Weight containers & gradients
│   │   │       │   │   ├── LayerNorm.kt          # Forward & backward layer normalization
│   │   │       │   │   ├── MultiHeadAttention.kt # Causal multi-head self-attention forward & backward
│   │   │       │   │   ├── FeedForward.kt        # MLP with GELU forward & backward
│   │   │       │   │   └── Transformer.kt        # Full model forward, backward, cross-entropy
│   │   │       │   ├── tokenizer/
│   │   │       │   │   ├── MastermindToken.kt    # Token definitions and special symbols
│   │   │       │   │   └── Tokenizer.kt          # Sequence <-> IntArray conversions
│   │   │       │   ├── optimizer/
│   │   │       │   │   └── AdamOptimizer.kt      # Adam with gradient clipping
│   │   │       │   ├── serialization/
│   │   │       │   │   └── ModelSerializer.kt    # Save/load weights to/from JSON
│   │   │       │   └── generator/
│   │   │       │       └── MastermindLlmPlayer.kt # Autoregressive guess generator
│   │   │       ├── cli/
│   │   │       │   ├── TrainCli.kt           # CLI command to train the LLM
│   │   │       │   └── TestCli.kt            # CLI command to benchmark LLM step performance
│   │   │       └── ui/
│   │   │           ├── MainUi.kt             # Compose Desktop entry point
│   │   │           ├── state/
│   │   │           │   └── GameUiState.kt    # UI reactive state & ViewModel
│   │   │           └── components/
│   │   │               ├── BoardView.kt      # Mastermind board layout
│   │   │               ├── PegView.kt        # Color pegs for digits 1..6
│   │   │               ├── PinGridView.kt    # Black/White pin grid
│   │   │               └── AiInspectorView.kt # Token view and probabilities
│   │   └── resources/
│   │       └── default-model.json            # Pre-trained checkpoint (optional)
│   └── test/
│       └── kotlin/
│           └── be/atbash/ai/mastermind/
│               ├── core/
│               │   ├── CodeTest.kt           # Validation and pin evaluation tests
│               │   └── EntropySolverTest.kt  # Solver tests verifying all 360 codes are solved
│               ├── model/
│               │   ├── MatrixTest.kt         # Matrix math & backprop gradient checking
│               │   ├── TransformerTest.kt    # Forward & backward pass sanity checks
│               │   └── TokenizerTest.kt      # Token roundtrip testing
│               └── cli/
│                   └── EvaluationTest.kt     # Verification of step counter metrics
```

---

## 2. Phased Implementation Roadmap

### Phase 1: Core Mastermind Engine & Algorithmic Solver
- **Task 1.1**: Implement `Code` (4 distinct numbers from $\{1, \dots, 6\}$), with validation and string formatting.
- **Task 1.2**: Implement `Feedback` (black and white pin calculator).
- **Task 1.3**: Implement `EntropySolver`: An information-theoretic solver that maintains the 360 candidate pool and selects moves with maximum expected information gain.
- **Task 1.4**: Unit tests verifying that every single one of the 360 secrets is solved within 6 guesses by the teacher solver.

### Phase 2: Pure Scratch Neural Network & Matrix Library
- **Task 2.1**: Implement flat `FloatArray` matrix operations (`matmul`, `matmulTransA`, `matmulTransB`, `addInPlace`, `xavierInit`, `zeros`).
- **Task 2.2**: Implement `Activations` (`softmax`, `gelu`, and analytical gradients).
- **Task 2.3**: Implement `LayerNorm` (forward and backward).
- **Task 2.4**: Implement `MultiHeadAttention` (scaled dot-product, causal upper-triangular mask $-\infty$, QKV projection, output projection, backward pass).
- **Task 2.5**: Implement `FeedForward` (two-layer MLP with GELU, forward and backward).
- **Task 2.6**: Implement `Transformer` combining blocks, token embeddings, positional embeddings, LM head, cross-entropy loss, and gradient aggregation.
- **Task 2.7**: Unit tests with finite-difference gradient checking to verify analytical backprop correctness.

### Phase 3: Tokenizer, Dataset Generation & Serialization
- **Task 3.1**: Implement `Tokenizer` mapping tokens (`[PAD]`, `[BOS]`, `[EOS]`, `1`..`6`, `0B`..`4B`, `0W`..`4W`) to/from integer arrays.
- **Task 3.2**: Implement `TrajectoryGenerator` using the `EntropySolver` and digit permutation symmetry augmentation to generate datasets of arbitrary size ($2,000$ to $10,000$ games).
- **Task 3.3**: Implement `ModelSerializer` to export and load model configuration and weights to/from standard JSON.

### Phase 4: Training CLI Program (`TrainCli`)
- **Task 4.1**: Implement `AdamOptimizer` (first/second moments, bias corrections, weight decay, gradient clipping).
- **Task 4.2**: Implement `TrainCli.kt`:
  - Parses arguments (`--epochs`, `--lr`, `--batch-size`, `--dataset-size`, `--output`).
  - Generates training & validation sets.
  - Runs training loop with live terminal progress and loss reporting.
  - Saves the resulting checkpoint (e.g. `mastermind-model.json`).

### Phase 5: Evaluation & Testing CLI Program (`TestCli`)
- **Task 5.1**: Implement `MastermindLlmPlayer` that takes game history, generates prompt tokens, performs autoregressive next-token prediction with validity masking (ensuring 4 distinct digits).
- **Task 5.2**: Implement `TestCli.kt`:
  - Loads a trained model file.
  - Evaluates against all 360 secret codes.
  - Outputs summary metrics:
    - Average steps to solve.
    - Step distribution table (percentage solved in 1, 2, 3, 4, 5, 6, 7+ steps).
    - Success rate (solved within 10 turns).
    - Rate of invalid or repeated guesses.
  - Compares results with baseline (Heuristic Solver).

### Phase 6: Kotlin Compose Desktop UI
- **Task 6.1**: Update `pom.xml` with Compose Desktop and Compose Compiler dependencies.
- **Task 6.2**: Implement `GameUiState` and `GameViewModel` supporting:
  - Mode 1: Human CodeMaker vs. LLM CodeBreaker.
  - Mode 2: Human CodeBreaker vs. Computer CodeMaker.
  - Mode 3: Self-play / Demo mode.
- **Task 6.3**: Build UI components:
  - `PegView`: Colored circular pegs for digits 1..6.
  - `PinGridView`: 2x2 grid for Black and White feedback pins.
  - `BoardView`: Scrollable game board showing history of previous guesses.
  - `AiInspectorView`: Shows current prompt tokens and token probabilities for the LLM's next move.
  - Control bar with "Next Step", "Auto Play", speed slider, and "New Game".

### Phase 7: Verification & Polishing
- Run full automated test suite (`mvn test`).
- Execute end-to-end training CLI test and ensure weights serialize properly.
- Run evaluation CLI and verify average steps output.
- Launch Compose UI and verify all 3 game modes function smoothly.

---

## 3. Risk Management & Mitigations

| Risk | Impact | Mitigation Strategy |
|---|---|---|
| Compose Desktop Maven dependency configuration | Medium | JetBrains Compose Desktop requires Skiko and the Compose Compiler plugin. In Kotlin 2.4.x, `kotlin-compose-compiler-plugin-embeddable` is officially attached via `kotlin-maven-plugin`. We will test a minimal Compose build early. |
| Scratch Transformer matrix performance | Low | Since $V=19$ and context length is $\le 64$, operations involve tiny matrices (e.g., $64 \times 32$). Pure Kotlin `FloatArray` loops run in microseconds per sequence on JVM. |
| Model repeating digits in a guess | Medium | Enforced by the autoregressive decoder via **Validity Masking**: as digits are chosen for slots 1..4, logits for already chosen digits in that turn are set to $-\infty$. |
| Model getting stuck in an infinite loop | Low | Maximum turn cutoff of 10 turns. If the LLM generates a guess that contradicts previous feedback, temperature sampling or fallback exploration guarantees progress. |
