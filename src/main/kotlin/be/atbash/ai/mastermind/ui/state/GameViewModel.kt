/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.ui.state

import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.Feedback
import be.atbash.ai.mastermind.core.GameState
import be.atbash.ai.mastermind.core.Turn
import be.atbash.ai.mastermind.model.generator.GuessPrediction
import be.atbash.ai.mastermind.model.generator.MastermindLlmPlayer
import be.atbash.ai.mastermind.model.serialization.ModelSerializer
import be.atbash.ai.mastermind.model.tokenizer.MastermindToken
import be.atbash.ai.mastermind.model.tokenizer.Tokenizer
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.random.Random

/**
 * Unidirectional Data Flow state holder for the Mastermind Compose Desktop UI.
 *
 * Supports all 3 game modes:
 * 1. Human CodeMaker vs. LLM CodeBreaker
 * 2. Human CodeBreaker vs. Computer CodeMaker
 * 3. Live Demo / Self-Play mode
 *
 * All heavy LLM inference and file I/O are dispatched off the UI main thread.
 */
class GameViewModel(
    initialMode: GameMode = GameMode.HUMAN_MAKER_VS_LLM_BREAKER,
    private val inferenceDispatcher: CoroutineDispatcher = Dispatchers.Default,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val random: Random = Random.Default,
    private val autoStartDemo: Boolean = true,
    private val scope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
) {
    private val _uiState = MutableStateFlow(GameUiState(mode = initialMode))
    val uiState: StateFlow<GameUiState> = _uiState.asStateFlow()

    private val aiStepMutex = Mutex()
    private var player: MastermindLlmPlayer? = null
    private var autoPlayJob: Job? = null

    init {
        resetStateForMode(initialMode)
    }

    /**
     * Loads a trained model checkpoint from [file] on [ioDispatcher].
     */
    fun loadModel(file: File): Job {
        return scope.launch {
            try {
                val checkpoint = withContext(ioDispatcher) {
                    ModelSerializer.loadFromFile(file)
                }
                val temp = _uiState.value.temperature
                val loadedPlayer = MastermindLlmPlayer(checkpoint, temperature = temp, random = random)
                applyLoadedPlayer(loadedPlayer, file.name)
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(errorMessage = "Failed to load model '${file.path}': ${e.message}")
                }
            }
        }
    }

    fun loadModel(filePath: String): Job = loadModel(File(filePath))

    /**
     * Attempts to load a default model from well-known local paths or classpath resource.
     */
    fun loadDefaultModelIfPresent(): Job {
        return scope.launch {
            try {
                val loaded = withContext(ioDispatcher) {
                    val candidateFiles = listOf(
                        File("mastermind-model.json"),
                        File("custom-model.json")
                    )
                    val existingFile = candidateFiles.firstOrNull { it.exists() && it.isFile }
                    if (existingFile != null) {
                        val cp = ModelSerializer.loadFromFile(existingFile)
                        Pair(cp, existingFile.name)
                    } else {
                        val resourceStream = GameViewModel::class.java.getResourceAsStream("/default-model.json")
                        if (resourceStream != null) {
                            val json = resourceStream.bufferedReader().use { it.readText() }
                            Pair(ModelSerializer.fromJson(json), "default-model.json")
                        } else {
                            null
                        }
                    }
                }
                if (loaded != null) {
                    val (checkpoint, name) = loaded
                    val temp = _uiState.value.temperature
                    applyLoadedPlayer(
                        MastermindLlmPlayer(checkpoint, temperature = temp, random = random),
                        name
                    )
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(errorMessage = "Failed to load default model: ${e.message}")
                }
            }
        }
    }

    /**
     * Attaches a pre-built [MastermindLlmPlayer] directly (useful for tests or embedded checkpoints).
     */
    fun setPlayer(llmPlayer: MastermindLlmPlayer, modelName: String = "Custom Transformer") {
        applyLoadedPlayer(llmPlayer, modelName)
    }

    private fun applyLoadedPlayer(llmPlayer: MastermindLlmPlayer, modelName: String) {
        player = llmPlayer
        val paramCount = llmPlayer.weights.totalParameterCount
        _uiState.update {
            it.copy(
                isModelLoaded = true,
                modelName = modelName,
                parameterCount = paramCount,
                temperature = llmPlayer.temperature,
                errorMessage = null
            )
        }
        val current = _uiState.value
        if (autoStartDemo &&
            current.mode == GameMode.DEMO_SELF_PLAY &&
            current.status == GameStatus.IN_PROGRESS &&
            !current.isAutoPlaying
        ) {
            startAutoPlay()
        }
    }

    /**
     * Switches the active game mode and starts a fresh game for that mode.
     */
    fun selectMode(mode: GameMode) {
        stopAutoPlay()
        resetStateForMode(mode)
        if (autoStartDemo && mode == GameMode.DEMO_SELF_PLAY && player != null) {
            startAutoPlay()
        }
    }

    /**
     * Resets the board and starts a new game in the current [GameMode].
     */
    fun newGame() {
        stopAutoPlay()
        val currentMode = _uiState.value.mode
        resetStateForMode(currentMode)
        if (autoStartDemo && currentMode == GameMode.DEMO_SELF_PLAY && player != null) {
            startAutoPlay()
        }
    }

    private fun resetStateForMode(mode: GameMode) {
        val secret: Code?
        val status: GameStatus
        val secretRevealed: Boolean

        when (mode) {
            GameMode.HUMAN_MAKER_VS_LLM_BREAKER -> {
                secret = null
                status = GameStatus.AWAITING_SECRET
                secretRevealed = true
            }
            GameMode.HUMAN_BREAKER_VS_COMPUTER_MAKER -> {
                secret = Code.random(random)
                status = GameStatus.IN_PROGRESS
                secretRevealed = false
            }
            GameMode.DEMO_SELF_PLAY -> {
                secret = Code.random(random)
                status = GameStatus.IN_PROGRESS
                secretRevealed = false
            }
        }

        _uiState.update { current ->
            current.copy(
                mode = mode,
                status = status,
                gameState = GameState.newGame(secret = secret),
                pendingDigits = emptyList(),
                isSecretRevealed = secretRevealed,
                isAiThinking = false,
                isAutoPlaying = false,
                currentPromptTokens = encodePromptTokens(emptyList()),
                lastPrediction = null,
                inspectedSlotIndex = 0,
                remainingCandidatesCount = Code.ALL_POSSIBLE_CODES.size,
                errorMessage = null
            )
        }
    }

    /**
     * Sets an explicit secret code in Mode 1 (Human CodeMaker vs. LLM CodeBreaker).
     */
    fun setSecret(code: Code) {
        val current = _uiState.value
        if (current.mode != GameMode.HUMAN_MAKER_VS_LLM_BREAKER) return

        stopAutoPlay()
        _uiState.update {
            it.copy(
                status = GameStatus.IN_PROGRESS,
                gameState = GameState.newGame(secret = code),
                pendingDigits = emptyList(),
                isSecretRevealed = true,
                currentPromptTokens = encodePromptTokens(emptyList()),
                lastPrediction = null,
                inspectedSlotIndex = 0,
                remainingCandidatesCount = Code.ALL_POSSIBLE_CODES.size,
                errorMessage = null
            )
        }
    }

    /**
     * Confirms [GameUiState.pendingDigits] as the secret code in Mode 1.
     */
    fun confirmPendingSecret() {
        val current = _uiState.value
        if (current.mode != GameMode.HUMAN_MAKER_VS_LLM_BREAKER ||
            current.status != GameStatus.AWAITING_SECRET
        ) {
            return
        }
        if (!current.canSubmitPendingDigits) {
            _uiState.update {
                it.copy(errorMessage = "Please select 4 distinct digits (1-6) for the secret code.")
            }
            return
        }
        setSecret(Code(current.pendingDigits))
    }

    /**
     * Generates a random secret code in Mode 1 and transitions to [GameStatus.IN_PROGRESS].
     */
    fun randomizeSecret() {
        if (_uiState.value.mode != GameMode.HUMAN_MAKER_VS_LLM_BREAKER) return
        setSecret(Code.random(random))
    }

    fun toggleSecretRevealed() {
        _uiState.update { it.copy(isSecretRevealed = !it.isSecretRevealed) }
    }

    /**
     * Appends a digit (1..6) to [GameUiState.pendingDigits] if distinct and fewer than 4 digits are selected.
     */
    fun selectDigit(digit: Int) {
        if (digit !in Code.VALID_DIGITS) return
        _uiState.update { state ->
            val acceptsInput = (state.mode == GameMode.HUMAN_MAKER_VS_LLM_BREAKER &&
                state.status == GameStatus.AWAITING_SECRET) ||
                (state.mode == GameMode.HUMAN_BREAKER_VS_COMPUTER_MAKER &&
                    state.status == GameStatus.IN_PROGRESS)

            if (!acceptsInput ||
                state.pendingDigits.size >= Code.CODE_LENGTH ||
                digit in state.pendingDigits
            ) {
                state
            } else {
                state.copy(pendingDigits = state.pendingDigits + digit, errorMessage = null)
            }
        }
    }

    fun removeDigitAt(index: Int) {
        _uiState.update { state ->
            if (index !in state.pendingDigits.indices) {
                state
            } else {
                val updated = state.pendingDigits.toMutableList().apply { removeAt(index) }
                state.copy(pendingDigits = updated, errorMessage = null)
            }
        }
    }

    fun backspaceDigit() {
        _uiState.update { state ->
            if (state.pendingDigits.isEmpty()) {
                state
            } else {
                state.copy(pendingDigits = state.pendingDigits.dropLast(1), errorMessage = null)
            }
        }
    }

    fun clearPendingDigits() {
        _uiState.update { it.copy(pendingDigits = emptyList(), errorMessage = null) }
    }

    /**
     * Submits [GameUiState.pendingDigits] as the human guess in Mode 2.
     */
    fun submitHumanGuess() {
        val current = _uiState.value
        if (current.mode != GameMode.HUMAN_BREAKER_VS_COMPUTER_MAKER ||
            current.status != GameStatus.IN_PROGRESS
        ) {
            return
        }
        if (!current.canSubmitPendingDigits) {
            _uiState.update {
                it.copy(errorMessage = "Please select 4 distinct digits (1-6) before submitting.")
            }
            return
        }

        val guess = Code(current.pendingDigits)
        val updatedGameState = current.gameState.recordTurn(guess)
        val nextStatus = deriveStatus(updatedGameState)
        val remaining = countRemainingCandidates(updatedGameState.turns)

        _uiState.update {
            it.copy(
                gameState = updatedGameState,
                status = nextStatus,
                pendingDigits = emptyList(),
                isSecretRevealed = it.isSecretRevealed || updatedGameState.isGameOver,
                currentPromptTokens = encodePromptTokens(updatedGameState.turns),
                remainingCandidatesCount = remaining,
                errorMessage = null
            )
        }
    }

    /**
     * Executes a single LLM turn asynchronously on [inferenceDispatcher].
     */
    fun stepAi(): Job? {
        val current = _uiState.value
        if (current.mode != GameMode.HUMAN_MAKER_VS_LLM_BREAKER &&
            current.mode != GameMode.DEMO_SELF_PLAY
        ) {
            return null
        }
        if (current.status != GameStatus.IN_PROGRESS) {
            return null
        }
        if (player == null) {
            _uiState.update {
                it.copy(errorMessage = "No LLM model loaded. Train or load a model JSON file first.")
            }
            return null
        }
        if (current.isAiThinking) {
            return null
        }

        return scope.launch {
            performAiStep()
        }
    }

    /**
     * Performs a single AI inference + board update step, serialized via [aiStepMutex].
     */
    suspend fun performAiStep(): Boolean = aiStepMutex.withLock {
        val snapshot = _uiState.value
        val activePlayer = player ?: run {
            _uiState.update {
                it.copy(
                    isAutoPlaying = false,
                    errorMessage = "No LLM model loaded. Train or load a model JSON file first."
                )
            }
            return false
        }

        if (snapshot.status != GameStatus.IN_PROGRESS || snapshot.gameState.isGameOver) {
            return false
        }
        if (snapshot.mode != GameMode.HUMAN_MAKER_VS_LLM_BREAKER &&
            snapshot.mode != GameMode.DEMO_SELF_PLAY
        ) {
            return false
        }

        if (snapshot.gameState.secret == null) return false

        _uiState.update { it.copy(isAiThinking = true, errorMessage = null) }

        return try {
            val prediction: GuessPrediction = withContext(inferenceDispatcher) {
                activePlayer.predictNextGuessWithDetails(snapshot.gameState.turns)
            }

            val updatedGameState = snapshot.gameState.recordTurn(prediction.guess)
            val nextStatus = deriveStatus(updatedGameState)
            val remaining = countRemainingCandidates(updatedGameState.turns)
            val shouldReveal = snapshot.isSecretRevealed || updatedGameState.isGameOver

            _uiState.update {
                it.copy(
                    gameState = updatedGameState,
                    status = nextStatus,
                    isAiThinking = false,
                    isAutoPlaying = if (updatedGameState.isGameOver) false else it.isAutoPlaying,
                    isSecretRevealed = shouldReveal,
                    lastPrediction = prediction,
                    inspectedSlotIndex = 0,
                    currentPromptTokens = encodePromptTokens(updatedGameState.turns),
                    remainingCandidatesCount = remaining
                )
            }
            true
        } catch (e: Exception) {
            _uiState.update {
                it.copy(
                    isAiThinking = false,
                    isAutoPlaying = false,
                    errorMessage = "AI inference failed: ${e.message}"
                )
            }
            false
        }
    }

    fun toggleAutoPlay() {
        if (_uiState.value.isAutoPlaying) {
            stopAutoPlay()
        } else {
            startAutoPlay()
        }
    }

    fun startAutoPlay() {
        val current = _uiState.value
        if (current.mode != GameMode.HUMAN_MAKER_VS_LLM_BREAKER &&
            current.mode != GameMode.DEMO_SELF_PLAY
        ) {
            return
        }
        if (current.status != GameStatus.IN_PROGRESS) {
            return
        }
        if (player == null) {
            _uiState.update {
                it.copy(errorMessage = "No LLM model loaded. Train or load a model JSON file first.")
            }
            return
        }

        autoPlayJob?.cancel()
        _uiState.update { it.copy(isAutoPlaying = true, errorMessage = null) }

        autoPlayJob = scope.launch {
            while (isActive &&
                _uiState.value.isAutoPlaying &&
                _uiState.value.status == GameStatus.IN_PROGRESS
            ) {
                val stepped = performAiStep()
                if (!stepped || _uiState.value.status != GameStatus.IN_PROGRESS) {
                    break
                }
                delay(_uiState.value.autoPlayDelayMs)
            }
            _uiState.update { it.copy(isAutoPlaying = false) }
        }
    }

    fun stopAutoPlay() {
        autoPlayJob?.cancel()
        autoPlayJob = null
        _uiState.update { it.copy(isAutoPlaying = false) }
    }

    fun setAutoPlayDelay(delayMs: Long) {
        val clamped = delayMs.coerceIn(
            GameUiState.MIN_AUTO_PLAY_DELAY_MS,
            GameUiState.MAX_AUTO_PLAY_DELAY_MS
        )
        _uiState.update { it.copy(autoPlayDelayMs = clamped) }
    }

    fun setTemperature(temperature: Float) {
        val clamped = temperature.coerceAtLeast(0.0f)
        player = player?.let { existing ->
            MastermindLlmPlayer(
                config = existing.config,
                weights = existing.weights,
                temperature = clamped,
                random = existing.random
            )
        }
        _uiState.update { it.copy(temperature = clamped) }
    }

    fun selectInspectedSlot(slotIndex: Int) {
        if (slotIndex in 0 until Code.CODE_LENGTH) {
            _uiState.update { it.copy(inspectedSlotIndex = slotIndex) }
        }
    }

    fun clearError() {
        _uiState.update { it.copy(errorMessage = null) }
    }

    fun dispose() {
        stopAutoPlay()
        scope.cancel()
    }

    private fun deriveStatus(gameState: GameState): GameStatus = when {
        gameState.isSolved -> GameStatus.SOLVED
        gameState.isLost -> GameStatus.LOST
        else -> GameStatus.IN_PROGRESS
    }

    private fun encodePromptTokens(turns: List<Turn>): List<String> {
        val ids = Tokenizer.encodeTurns(turns, addBos = true, addEosIfSolved = true)
        return ids.map { id -> MastermindToken.fromId(id).text }
    }

    private fun countRemainingCandidates(turns: List<Turn>): Int {
        if (turns.isEmpty()) return Code.ALL_POSSIBLE_CODES.size
        return Code.ALL_POSSIBLE_CODES.count { candidate ->
            turns.all { turn -> Feedback.evaluate(secret = candidate, guess = turn.guess) == turn.feedback }
        }
    }
}
