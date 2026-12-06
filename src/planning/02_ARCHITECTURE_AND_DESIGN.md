# Mastermind LLM — Architecture and Technical Design

## 1. System Architecture

The application is structured into modular layers, separating the game logic, the neural network engine, the CLI runners, and the Compose UI.

```
+-------------------------------------------------------------------------+
|                              Mastermind App                             |
+--------------------+---------------------+------------------------------+
|    Training CLI    |   Evaluation CLI    |     Compose Desktop UI       |
|  (TrainCliKt.kt)   |   (TestCliKt.kt)    |        (MainUi.kt)           |
+--------------------+---------------------+------------------------------+
                     \          |          /
                      v         v         v
+-------------------------------------------------------------------------+
|                          Mastermind Game Engine                         |
|  - SecretCode & Guess representation                                    |
|  - Pin Feedback Calculation (Black / White pins)                        |
|  - Optimal/Heuristic Game Trajectory Generator (Knuth/Entropy Solver)   |
|  - Game State & Turn Management                                         |
+-------------------------------------------------------------------------+
                                 |
                                 v
+-------------------------------------------------------------------------+
|                         LLM Sequence & Tokenizer                        |
|  - Tokenizer: Map game tokens <-> Int IDs                               |
|  - Sequence Builder: Format dialogues into token sequences              |
|  - Causal Masking & Shifted Target Labels                               |
+-------------------------------------------------------------------------+
                                 |
                                 v
+-------------------------------------------------------------------------+
|                  Pure Kotlin Transformer Engine (Scratch)               |
|  - Matrix/Vector Primitives (FloatArray, matmul, transpose, softmax)    |
|  - Causal Multi-Head Self-Attention (Q, K, V, Scaled Dot-Product)       |
|  - Transformer Block (LayerNorm, Attention, MLP/GELU, Residuals)        |
|  - LM Head & Cross-Entropy Loss                                         |
|  - Analytic Backpropagation & Adam Optimizer                            |
|  - Autoregressive Sampler (Greedy, Temperature, Distinct-Digit Mask)   |
|  - JSON Model Serialization (Weights & Config)                          |
+-------------------------------------------------------------------------+
```

---

## 2. Tokenization and Sequence Representation

### 2.1 Vocabulary Definition
The vocabulary size is intentionally compact and deterministic, allowing fast matrix multiplications while fully representing the Mastermind language.

| Token ID | Token String | Description |
|---|---|---|
| 0 | `[PAD]` | Padding token for batch alignment |
| 1 | `[BOS]` | Beginning of game sequence |
| 2 | `[EOS]` | End of game sequence (win reached) |
| 3 | `1` | Digit 1 |
| 4 | `2` | Digit 2 |
| 5 | `3` | Digit 3 |
| 6 | `4` | Digit 4 |
| 7 | `5` | Digit 5 |
| 8 | `6` | Digit 6 |
| 9 | `0B` | 0 Black pins |
| 10 | `1B` | 1 Black pin |
| 11 | `2B` | 2 Black pins |
| 12 | `3B` | 3 Black pins |
| 13 | `4B` | 4 Black pins (winning state) |
| 14 | `0W` | 0 White pins |
| 15 | `1W` | 1 White pin |
| 16 | `2W` | 2 White pins |
| 17 | `3W` | 3 White pins |
| 18 | `4W` | 4 White pins |

**Total Vocabulary Size ($V$)**: 19 tokens.

### 2.2 Turn Format
A turn is represented as 6 consecutive tokens:
$$\underbrace{g_1 \quad g_2 \quad g_3 \quad g_4}_{\text{4 Guess Digits}} \quad \underbrace{b\text{B} \quad w\text{W}}_{\text{2 Feedback Pins}}$$

### 2.3 Example Sequence
For a secret `3 2 5 1`:
```
[BOS] 1 2 3 4 1B 1W 2 5 3 6 0B 2W 3 2 5 1 4B 0W [EOS]
```
Sequence length for a 3-turn game:
$$1 + (3 \times 6) + 1 = 20 \text{ tokens}$$
Maximum sequence length ($T_{\max}$) is configured to **64 tokens** (supporting up to 10 turns, which exceeds standard Mastermind limits).

---

## 3. Transformer Model Architecture (Scratch Implementation)

Following the decoder-only transformer design from `w3cj/how-llms-work`:

```
Input Token IDs [seqLen]
         |
         v
+------------------+     +-----------------------+
| Token Embedding  |  +  | Positional Embedding  |
|   (V x embDim)   |     | (contextLen x embDim) |
+------------------+     +-----------------------+
         |
         v  x_0
+------------------------------------------------+
| Transformer Block (repeated numLayers times)   |
|                                                |
|   x_norm1 = LayerNorm(x)                       |
|   attn_out = MultiHeadCausalAttention(x_norm1) |
|   x_mid = x + attn_out           (Residual 1)  |
|                                                |
|   x_norm2 = LayerNorm(x_mid)                   |
|   ffn_out = MLP_GELU(x_norm2)                  |
|   x_out = x_mid + ffn_out        (Residual 2)  |
+------------------------------------------------+
         |
         v  x_final
+------------------------------------------------+
| Final LayerNorm                                |
+------------------------------------------------+
         |
         v
+------------------------------------------------+
| LM Head Projection (embDim -> V)               |
+------------------------------------------------+
         |
         v Logits [seqLen x V]
```

### 3.1 Model Hyperparameters
Because Mastermind has $V=19$ and sequence length $\le 64$, a compact transformer trains rapidly on CPU:
- `vocabSize`: 19
- `contextLen`: 64
- `embDim`: 32 (or 64)
- `numHeads`: 4 ($d_{\text{head}} = 8$ or 16)
- `ffDim`: 128 (4 $\times$ `embDim`)
- `numLayers`: 2 (or 3)
- Total Parameters: $\approx 25,000$ to $60,000$ floats (tiny footprint, $< 250\text{ KB}$).

### 3.2 Key Mathematical Operations
1. **Scaled Dot-Product Attention with Causal Mask**:
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$
   where $M_{i, j} = 0$ if $j \le i$, and $-\infty$ if $j > i$.
2. **Layer Normalization**:
   $$\text{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta$$
3. **Feed-Forward Network (GELU)**:
   $$\text{FFN}(x) = \text{GELU}(x W_1 + b_1) W_2 + b_2$$
   $$\text{GELU}(z) \approx 0.5z \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} (z + 0.044715 z^3)\right)\right)$$
4. **Cross-Entropy Loss**:
   $$\mathcal{L} = -\frac{1}{T} \sum_{t=1}^T \log \left(\frac{e^{z_{t, y_t}}}{\sum_{j} e^{z_{t, j}}}\right)$$

---

## 4. Backpropagation & Optimizer

Just as in `how-llms-work/src/routes/train-transformer/transformer.ts`:
- Analytical gradients are computed backward through:
  1. Loss $\rightarrow d\text{logits}$
  2. LM Head $\rightarrow dW_{\text{head}}, db_{\text{head}}$
  3. Final LayerNorm $\rightarrow d\gamma, d\beta, dx$
  4. Transformer Blocks in reverse order:
     - FFN backward (Linear2 $\rightarrow$ GELU derivative $\rightarrow$ Linear1)
     - Residual 2 addition
     - LayerNorm 2 backward
     - Multi-Head Attention backward (Softmax derivative, $dK, dQ, dV$, projection $dW_O$)
     - Residual 1 addition
     - LayerNorm 1 backward
  5. Token and Positional Embedding gradients.
- **Adam Optimizer**:
  Tracks running first moment ($m_t$) and second moment ($v_t$) per parameter with bias correction:
  $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
  $$\theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

---

## 5. Autoregressive Generation & Decoding Strategies

During gameplay, when it is the model's turn to guess:
1. Construct current sequence:
   $$\text{context} = [\texttt{[BOS]}, g_{1,1}, \dots, w_{1}, g_{2,1}, \dots, w_k]$$
2. Loop $i \in \{1, 2, 3, 4\}$ for the 4 slots:
   a. Run model forward pass on `context`.
   b. Extract logits of the last token: $L \in \mathbb{R}^V$.
   c. **Validity Masking**:
      - Mask out non-digit tokens (set logits of `[PAD]`, `[BOS]`, `[EOS]`, and feedback tokens to $-\infty$).
      - Mask out digits already chosen in the current guess (enforcing the 4 distinct digits rule).
   d. Select token via:
      - **Greedy (Argmax)**: $d_i = \arg\max_{d} L_d$
      - **Temperature Sampling**: Sample from $\text{softmax}(L / T)$
   e. Append $d_i$ to `context`.
3. Extract the 4 chosen digits as the candidate guess.

---

## 6. Model Serialization

Weights are saved in clean JSON format:
```json
{
  "config": {
    "vocabSize": 19,
    "contextLen": 64,
    "embDim": 32,
    "numHeads": 4,
    "ffDim": 128,
    "numLayers": 2
  },
  "weights": {
    "tokEmb": [...],
    "posEmb": [...],
    "blocks": [
      {
        "ln1Gamma": [...],
        "ln1Beta": [...],
        "wQ": [...],
        ...
      }
    ],
    "lnFGamma": [...],
    "lnFBeta": [...],
    "headW": [...],
    "headB": [...]
  }
}
```
This enables human inspection, model checkpointing, versioning, and fast reloading without heavyweight dependencies.
