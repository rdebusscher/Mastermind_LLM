# Mastermind LLM — Compose Desktop UI Specification

## 1. Overview and Technology Stack

The UI provides an interactive visual experience to play Mastermind, inspect the custom LLM's reasoning, and benchmark its performance.

- **Framework**: JetBrains Compose Multiplatform for Desktop (Kotlin Compose).
- **Styling**: Material 3 theme adapted for desktop windowing.
- **State Management**: Reactive state holder (`GameStateHolder` / Unidirectional Data Flow pattern).

---

## 2. Supported Game Modes

### Mode 1: Human CodeMaker vs. LLM CodeBreaker
- Human sets a 4-digit secret code (or generates one randomly).
- The LLM plays as the CodeBreaker:
  - User can click **"Next AI Step"** to watch each guess individually.
  - User can toggle **"Auto Play"** with an adjustable delay slider (e.g., 500ms to 2000ms).
- UI highlights the LLM's predicted tokens, probabilities, and pin feedback.

### Mode 2: Human CodeBreaker vs. Computer CodeMaker
- Computer selects a random secret code (hidden from view).
- Human selects 4 distinct digits using an intuitive color/number peg picker.
- Computer evaluates feedback and places Black and White pins.
- History of all guesses and pins is preserved on the board.

### Mode 3: Live Demo / Spectator Mode
- Computer picks a secret code and LLM solves it automatically.
- Shows live token generation and attention/confidence metrics.

---

## 3. Visual Board Design

```
+---------------------------------------------------------------------------------+
| Mastermind AI  [Mode: Human Maker vs LLM Breaker v]  [New Game]  [Stats]        |
+-------------------------------------------------------+-------------------------+
|                    GAME BOARD                         |       AI INSPECTION     |
|                                                       |                         |
|  Secret:  [ ? ]  [ ? ]  [ ? ]  [ ? ]  [Reveal]        | Model: Custom Transformer|
|  --------------------------------------------------   | Parameters: 35,420      |
|  Turn 1:  ( 1 )  ( 2 )  ( 3 )  ( 4 )    [*] [o]       |                         |
|                                         [ ] [ ]       | Current Prompt Tokens:  |
|  Turn 2:  ( 2 )  ( 5 )  ( 3 )  ( 6 )    [o] [o]       | [BOS] 1 2 3 4 1B 1W ... |
|                                         [ ] [ ]       |                         |
|  Turn 3:  ( 3 )  ( 2 )  ( 5 )  ( 1 )    [*] [*]       | Next Slot Probabilities:|
|                                         [*] [*] WIN!  | Digit 3: [████████] 82% |
|                                                       | Digit 5: [██      ] 12% |
|  --------------------------------------------------   | Digit 1: [█       ]  6% |
|  INPUT / CONTROLS:                                    |                         |
|  Pick:  [ 1 ] [ 2 ] [ 3 ] [ 4 ] [ 5 ] [ 6 ]           | Remaining Candidates: 1 |
|  Slot:  [ 3 ] [ 2 ] [ 5 ] [ 1 ]   [Submit Guess]      | Step Count: 3 / 10      |
|  [Auto Play: ON]  Speed: [------*---]                 | Result: SOLVED!         |
+-------------------------------------------------------+-------------------------+
```

### 3.1 Peg Color Scheme
To make the board intuitive and attractive, each number $1 \dots 6$ has an associated vibrant color:
- **1**: Crimson Red (`#E53935`)
- **2**: Royal Blue (`#1E88E5`)
- **3**: Forest Green (`#43A047`)
- **4**: Amber Yellow (`#FDD835`)
- **5**: Deep Orange (`#FB8C00`)
- **6**: Rich Purple (`#8E24AA`)

### 3.2 Feedback Pin Design
- **Black Pin (Correct position & number)**: Filled black circle (`#212121`) with a subtle gloss highlight.
- **White Pin (Wrong position, correct number)**: Light gray/white circle (`#ECEFF1`) with a dark border.
- **Empty Pin (No match)**: Subtle hollow circular indent (`#78909C`).

---

## 4. UI Architecture & Components

```
be.atbash.ai.mastermind.ui/
├── MainUi.kt                 # Application window entry point & theme
├── state/
│   ├── GameUiState.kt        # Immutable state data class
│   └── GameViewModel.kt      # State holder, coroutine dispatch, game actions
└── components/
    ├── BoardView.kt          # Rows of guesses and pins
    ├── PegView.kt            # Circular numbered color pegs
    ├── PinGridView.kt        # 2x2 grid of Black/White feedback pins
    ├── InputControlView.kt   # Buttons for selecting digits and submitting
    ├── AiInspectorView.kt    # Token sequence visualizer & probability bars
    └── HeaderBar.kt          # Mode selector, reset, speed controls
```

---

## 5. Running the UI via Maven

To run the UI directly from the command line:
```bash
mvn exec:java -Dexec.mainClass="be.atbash.ai.mastermind.ui.MainUiKt"
```
Or via a dedicated convenience profile in `pom.xml`.
