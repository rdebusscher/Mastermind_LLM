/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.ui.state

import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.GameState
import be.atbash.ai.mastermind.model.generator.GuessPrediction
import be.atbash.ai.mastermind.model.tokenizer.MastermindToken

/**
 * Supported interactive game modes in the Mastermind Desktop UI.
 */
enum class GameMode(val displayName: String) {
    HUMAN_MAKER_VS_LLM_BREAKER("Human Maker vs LLM Breaker"),
    HUMAN_BREAKER_VS_COMPUTER_MAKER("Human Breaker vs Computer Maker"),
    DEMO_SELF_PLAY("Live Demo (LLM Self-Play)")
}

/**
 * Lifecycle status of the current Mastermind game.
 */
enum class GameStatus {
    /** Waiting for the human CodeMaker to choose or randomize a 4-digit secret (Mode 1). */
    AWAITING_SECRET,

    /** Game is active and accepting guesses. */
    IN_PROGRESS,

    /** CodeBreaker solved the secret within maxTurns. */
    SOLVED,

    /** CodeBreaker reached maxTurns without solving the secret. */
    LOST
}

/**
 * Immutable UI state snapshot following Unidirectional Data Flow.
 * Mutated exclusively via [GameViewModel] actions.
 */
data class GameUiState(
    val mode: GameMode = GameMode.HUMAN_MAKER_VS_LLM_BREAKER,
    val status: GameStatus = GameStatus.AWAITING_SECRET,
    val gameState: GameState = GameState.newGame(),
    val pendingDigits: List<Int> = emptyList(),
    val isSecretRevealed: Boolean = true,
    val isAiThinking: Boolean = false,
    val isAutoPlaying: Boolean = false,
    val autoPlayDelayMs: Long = DEFAULT_AUTO_PLAY_DELAY_MS,
    val temperature: Float = 0.0f,
    val isModelLoaded: Boolean = false,
    val modelName: String = "No model loaded",
    val parameterCount: Int = 0,
    val currentPromptTokens: List<String> = listOf(MastermindToken.BOS.text),
    val lastPrediction: GuessPrediction? = null,
    val inspectedSlotIndex: Int = 0,
    val remainingCandidatesCount: Int = Code.ALL_POSSIBLE_CODES.size,
    val errorMessage: String? = null
) {
    val canSubmitPendingDigits: Boolean
        get() = pendingDigits.size == Code.CODE_LENGTH && Code.isValid(pendingDigits)

    val canStepAi: Boolean
        get() = isModelLoaded &&
            !isAiThinking &&
            status == GameStatus.IN_PROGRESS &&
            (mode == GameMode.HUMAN_MAKER_VS_LLM_BREAKER || mode == GameMode.DEMO_SELF_PLAY)

    val isGameOver: Boolean
        get() = status == GameStatus.SOLVED || status == GameStatus.LOST

    companion object {
        const val MIN_AUTO_PLAY_DELAY_MS = 200L
        const val MAX_AUTO_PLAY_DELAY_MS = 3000L
        const val DEFAULT_AUTO_PLAY_DELAY_MS = 1000L
    }
}
