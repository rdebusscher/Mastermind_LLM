# Mastermind LLM — Requirements Analysis

## 1. Executive Overview

The objective of this project is to create an educational, self-contained Large Language Model (LLM) implementation in **pure Kotlin** capable of playing the classic code-breaking board game **Mastermind**.

The system takes inspiration from the educational repository [w3cj/how-llms-work](https://github.com/w3cj/how-llms-work), specifically implementing neural network and transformer mechanics from first principles (matrix operations, tokenization, embeddings, causal multi-head self-attention, layer normalization, backpropagation, and autoregressive text/token generation) without external deep-learning dependencies (such as PyTorch, TensorFlow, or ONNX).

---

## 2. Detailed Game Rules & Constraints

### 2.1 Game Specifications
- **Code Alphabet**: Numbers $D \in \{1, 2, 3, 4, 5, 6\}$.
- **Code Length**: Exactly 4 numbers.
- **Uniqueness Constraint**: All 4 numbers in the secret code are distinct (no repeated digits).
- **Code Space Size**:
  $$\text{Permutations } P(6, 4) = \frac{6!}{(6-4)!} = 6 \times 5 \times 4 \times 3 = 360 \text{ possible secret codes}$$
- **Guess Constraint**: Each guess also consists of 4 distinct numbers from $\{1, 2, 3, 4, 5, 6\}$.

### 2.2 Feedback Mechanism
The CodeMaker provides feedback on each guess using two types of pins (pegs):
1. **Black Pin ($B$)**: A digit in the guess matches a digit in the secret code in the **exact same position**.
   $$B = \sum_{i=0}^{3} \mathbb{I}(G_i = S_i)$$
2. **White Pin ($W$)**: A digit in the guess is present in the secret code, but located at a **different position**.
   $$W = \left(\sum_{i=0}^{3} \mathbb{I}(G_i \in S)\right) - B$$
3. **Win Condition**: $B = 4, W = 0$ (all 4 digits correct in the right order).
4. **Feasible Feedback States**:
   There are only 14 possible $(B, W)$ pairs:
   $$(0,0), (0,1), (0,2), (0,3), (0,4)$$
   $$(1,0), (1,1), (1,2), (1,3)$$
   $$(2,0), (2,1), (2,2)$$
   $$(3,0)$$
   $$(4,0) \quad [\text{Win}]$$
   *(Note: $(3, 1)$ is mathematically impossible because if three digits are in the correct place, the remaining single digit cannot be in the wrong place).*

---

## 3. The "Kind of LLM" Concept

### 3.1 Mapping Mastermind to an Autoregressive Language Model
An LLM models sequence probabilities:
$$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$$

In Mastermind, a game trajectory is a dialogue between the CodeBreaker (Player) and CodeMaker:
- **Turn 1**: Player guesses `1 2 3 4` $\rightarrow$ CodeMaker replies `1B 1W`
- **Turn 2**: Player guesses `2 5 3 6` $\rightarrow$ CodeMaker replies `0B 2W`
- **Turn 3**: Player guesses `3 1 4 5` $\rightarrow$ CodeMaker replies `4B 0W`

By tokenizing this interaction into a structured sequence:
`[BOS] 1 2 3 4 1B 1W 2 5 3 6 0B 2W 3 1 4 5 4B 0W [EOS]`

The LLM is prompted with the game history up to the current feedback:
$$\text{Prompt: } \texttt{[BOS] 1 2 3 4 1B 1W 2 5 3 6 0B 2W}$$

The LLM then autoregressively predicts the next 4 tokens:
1. Slot 1 digit: $P(d_1 \mid \text{Prompt})$
2. Slot 2 digit: $P(d_2 \mid \text{Prompt}, d_1)$
3. Slot 3 digit: $P(d_3 \mid \text{Prompt}, d_1, d_2)$
4. Slot 4 digit: $P(d_4 \mid \text{Prompt}, d_1, d_2, d_3)$

### 3.2 Inspiration from `w3cj/how-llms-work`
The reference repository implements:
1. Pure scratch matrix math (`matrix.ts`): Vector/matrix multiplication, transposition, Xavier initialization, elementwise activations.
2. Tokenizer: Integer token ID mapping with special symbols.
3. Positional and token embeddings.
4. Causal Self-Attention: Masking future tokens to preserve causal autoregressive generation.
5. Multi-Head Attention, LayerNorm, Residual Connections, and Feed-Forward Networks.
6. Gradient backpropagation and parameter update without third-party frameworks.
7. Serialization to/from JSON weights.

Our Kotlin implementation translates these concepts into idiomatic, typed Kotlin using high-performance primitive `FloatArray` operations.

---

## 4. System Components & Deliverables

### 4.1 Core Engine (`mastermind-core`)
- Game state, rules, validation, pin evaluation.
- Dataset generator: Generates optimal/near-optimal game trajectories using candidate elimination or entropy maximization (Knuth-style).
- Tokenizer: Converts game sequences to/from token IDs.

### 4.2 LLM / Neural Network Engine (`mastermind-model`)
- Pure Kotlin tensor / matrix routines (`FloatArray`, matrix dot products, softmax, GELU, layer norm).
- Causal Self-Attention & Transformer Blocks.
- Autoregressive generator with temperature and repetition-masking support.
- JSON model serialization/deserialization for saving trained checkpoints.

### 4.3 Training CLI (`mastermind-train`)
- Console program that:
  - Generates training & validation trajectories.
  - Trains the Transformer using Adam or SGD with cross-entropy loss.
  - Displays live loss curves, learning rate, and validation perplexity.
  - Exports trained weights to disk (e.g. `mastermind-model.json`).

### 4.4 Evaluation CLI (`mastermind-test`)
- Console program that:
  - Loads the trained model.
  - Runs simulations against all 360 secret codes (or a test split).
  - Collects statistics:
    - Average number of guesses to solve.
    - Distribution/histogram of steps (1, 2, 3, 4, 5, 6+ steps).
    - Win rate within standard allowance (e.g., $\le 6$ steps, $\le 8$ steps).
    - Rate of invalid guesses (if any).
  - Formats output in a clean, human-readable terminal table.

### 4.5 Interactive UI (`mastermind-ui`)
- Desktop UI built using **Compose Multiplatform (JetBrains Compose Desktop)**.
- Features:
  - **Player vs. Computer**: Human sets secret code, LLM guesses step-by-step with animated visualization of pin feedback and guess confidence.
  - **Computer vs. Player**: Computer sets secret code, human plays.
  - **Spectator / Demo Mode**: Computer plays against itself with step-by-step breakdown.
  - Rich board aesthetics: colored pegs, pin indicators, guess history, and game metrics.

---

## 5. Technical Constraints & Environment

- **Language**: Kotlin 2.4.x (standard library + coroutines).
- **Build Tool**: Apache Maven (as precreated with `pom.xml`).
- **Dependencies**:
  - Pure Kotlin standard library for math & model.
  - `kotlinx.serialization` or lightweight JSON serializer for saving/loading weights.
  - JetBrains Compose Desktop for UI.
  - JUnit 5 for unit tests.
- **Performance Targets**:
  - Model forward pass: $< 1\text{ ms}$ on CPU.
  - Full dataset training (5,000 games, 20 epochs): $< 60\text{ seconds}$ on CPU.
  - Evaluation of 360 games: $< 5\text{ seconds}$.
