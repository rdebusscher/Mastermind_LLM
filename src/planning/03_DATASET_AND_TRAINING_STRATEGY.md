# Mastermind LLM — Dataset and Training Strategy

## 1. Dataset Generation

Because Mastermind with 4 distinct digits from $\{1, 2, 3, 4, 5, 6\}$ has a finite search space of 360 codes, we can generate high-quality, optimal game trajectories algorithmically.

### 1.1 The Expert Solver (Teacher)
To generate realistic and successful game trajectories, we implement an information-theoretic **Candidate Elimination / Entropy Solver**:
1. **Candidate Set $C$**: Initially contains all 360 valid codes.
2. **First Guess**: Pick a high-entropy opening guess (e.g., `1 2 3 4` or randomly sampled from the 360 codes to ensure diverse training data).
3. **Turn Loop**:
   - For chosen guess $G$ and secret $S$, obtain feedback $(B, W)$.
   - Filter $C$: Retain only codes $c \in C$ such that feedback between $G$ and $c$ equals $(B, W)$.
   - Next Guess Selection:
     - Select $g \in C$ that maximizes the expected entropy (information gain) across possible feedbacks, or standard Minimax (minimizing the maximum remaining candidate subset).
   - Repeat until $B = 4$ ($G = S$).

### 1.2 Data Augmentation via Symmetry (Digit Permutations)
Mastermind rules are isomorphic under any permutation of the digit alphabet $\{1, 2, 3, 4, 5, 6\}$:
- If a game has sequence:
  `1 2 3 4 -> 1B 1W, 2 5 3 6 -> 0B 2W, ...`
- Any permutation $\pi \in S_6$ (e.g., $1 \to 6, 2 \to 3, 3 \to 1, \dots$) applied to all digits yields another strictly valid game!
- Since $|S_6| = 720$, a single base game can yield 720 distinct training trajectories.
- This provides an unlimited supply of diverse training examples without overfitting to specific numbers.

### 1.3 Sequence Dataset Format
Each game is formatted into a flat token array:
```
[BOS, g1_1, g1_2, g1_3, g1_4, b1, w1, g2_1, g2_2, g2_3, g2_4, b2, w2, ..., EOS]
```
For batched training:
- Sequences are padded to fixed `contextLen = 64` with `[PAD]`.
- Input sequence $X$: tokens from $0$ to $T-1$.
- Target sequence $Y$: tokens from $1$ to $T$.
- Loss Mask: Tokens with target `[PAD]` or target feedback pins can be masked (or the model can be trained to predict the whole dialogue, reinforcing the causal relationship between guesses and feedback).

---

## 2. Training Pipeline

### 2.1 Hyperparameters
| Parameter | Default Value | Description |
|---|---|---|
| `batchSize` | 32 | Number of games per batch |
| `learningRate` | $0.001$ | Initial learning rate |
| `epochs` | 20 | Number of passes over dataset |
| `weightDecay` | $0.01$ | L2 regularization |
| `beta1` | $0.9$ | Adam first-moment decay |
| `beta2` | $0.999$ | Adam second-moment decay |
| `epsilon` | $10^{-8}$ | Numerical stability constant |
| `datasetSize` | 3,600 | Number of training games |
| `valSplit` | 0.1 | 10% held-out validation set |

### 2.2 Training Step Execution
For each batch of sequences:
1. **Forward Pass**:
   - Look up token and position embeddings.
   - Run through 2 Transformer blocks.
   - Project through LM head to obtain logits.
2. **Loss Calculation**:
   - Softmax cross-entropy across all active (non-padded) positions.
3. **Backward Pass**:
   - Compute analytical gradients $\nabla_\theta \mathcal{L}$ for all weights.
4. **Parameter Update**:
   - Apply Adam optimizer updates with gradient clipping (norm $\le 1.0$) to maintain stability.
5. **Periodic Evaluation**:
   - Measure validation loss and next-token accuracy after each epoch.

### 2.3 Expected Convergence & Speed
- Given the compact model size ($\approx 35\text{K}$ parameters) and vocabulary ($V=19$), forward + backward pass on a batch of 32 sequences of length 32 takes $\approx 5\text{ ms}$ on modern JVM CPU.
- 20 epochs on 3,600 sequences will complete in **15 to 30 seconds**.
- Final cross-entropy loss typically drops to $< 0.4$, with digit prediction accuracy $> 85\%$.

---

## 3. Training CLI (`TrainCliKt`)

### Command-Line Usage
```bash
mvn exec:java -Dexec.mainClass="be.atbash.ai.mastermind.cli.TrainCliKt" \
  -Dexec.args="--epochs 20 --lr 0.001 --output mastermind-model.json"
```

### CLI Features & Outputs
- **Header Banner**: Architecture summary, vocabulary size, total trainable parameters.
- **Progress Bar**: Live epoch counter, batch progress, elapsed time, ETA.
- **Metrics Table**:
  ```
  Epoch  1/20 | Train Loss: 2.145 | Val Loss: 1.820 | Accuracy: 41.2% | Time: 1.2s
  Epoch  5/20 | Train Loss: 0.982 | Val Loss: 0.890 | Accuracy: 73.5% | Time: 1.1s
  Epoch 10/20 | Train Loss: 0.512 | Val Loss: 0.495 | Accuracy: 86.8% | Time: 1.2s
  Epoch 20/20 | Train Loss: 0.287 | Val Loss: 0.310 | Accuracy: 92.4% | Time: 1.2s
  ```
- **Checkpoint Export**: Automatically writes `mastermind-model.json` upon completion.
