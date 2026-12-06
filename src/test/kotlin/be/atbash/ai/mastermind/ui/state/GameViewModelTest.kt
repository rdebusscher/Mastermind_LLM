/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.ui.state

import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.Feedback
import be.atbash.ai.mastermind.model.generator.MastermindLlmPlayer
import be.atbash.ai.mastermind.model.serialization.ModelSerializer
import be.atbash.ai.mastermind.model.transformer.TransformerConfig
import be.atbash.ai.mastermind.model.transformer.TransformerWeights
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.nio.file.Path
import kotlin.random.Random

class GameViewModelTest {

    private fun createTestPlayer(temperature: Float = 0.0f): MastermindLlmPlayer {
        val config = TransformerConfig(
            vocabSize = 19,
            contextLen = 64,
            embDim = 8,
            numHeads = 2,
            ffDim = 16,
            numLayers = 1
        )
        val weights = TransformerWeights.create(config, Random(42))
        return MastermindLlmPlayer(config, weights, temperature = temperature, random = Random(42))
    }

    @Test
    fun `mode 1 starts awaiting secret and validates pending digit selection`() {
        val vm = GameViewModel(initialMode = GameMode.HUMAN_MAKER_VS_LLM_BREAKER)
        try {
            val initial = vm.uiState.value
            assertEquals(GameMode.HUMAN_MAKER_VS_LLM_BREAKER, initial.mode)
            assertEquals(GameStatus.AWAITING_SECRET, initial.status)
            assertNull(initial.gameState.secret)
            assertTrue(initial.isSecretRevealed)
            assertEquals(360, initial.remainingCandidatesCount)
            assertEquals(listOf("[BOS]"), initial.currentPromptTokens)

            // Reject invalid / duplicate digits
            vm.selectDigit(0)
            vm.selectDigit(7)
            vm.selectDigit(2)
            vm.selectDigit(2) // duplicate ignored
            vm.selectDigit(4)
            assertEquals(listOf(2, 4), vm.uiState.value.pendingDigits)

            // Cannot confirm fewer than 4 digits
            vm.confirmPendingSecret()
            assertEquals(GameStatus.AWAITING_SECRET, vm.uiState.value.status)
            assertNotNull(vm.uiState.value.errorMessage)

            // Backspace and remove work
            vm.backspaceDigit()
            assertEquals(listOf(2), vm.uiState.value.pendingDigits)
            vm.selectDigit(5)
            vm.selectDigit(1)
            vm.removeDigitAt(1)
            assertEquals(listOf(2, 1), vm.uiState.value.pendingDigits)

            vm.selectDigit(6)
            vm.selectDigit(3)
            assertTrue(vm.uiState.value.canSubmitPendingDigits)

            vm.confirmPendingSecret()
            val ready = vm.uiState.value
            assertEquals(GameStatus.IN_PROGRESS, ready.status)
            assertEquals(Code(2, 1, 6, 3), ready.gameState.secret)
            assertTrue(ready.pendingDigits.isEmpty())
            assertNull(ready.errorMessage)
        } finally {
            vm.dispose()
        }
    }

    @Test
    fun `mode 1 randomizeSecret and AI step update turns, tokens, and prediction details`() = runBlocking {
        val vm = GameViewModel(
            initialMode = GameMode.HUMAN_MAKER_VS_LLM_BREAKER,
            inferenceDispatcher = Dispatchers.Unconfined,
            random = Random(7)
        )
        try {
            vm.randomizeSecret()
            assertEquals(GameStatus.IN_PROGRESS, vm.uiState.value.status)
            assertNotNull(vm.uiState.value.gameState.secret)

            // Stepping without a model shows an error
            assertNull(vm.stepAi())
            assertNotNull(vm.uiState.value.errorMessage)

            // Attach model and step
            val player = createTestPlayer()
            vm.setPlayer(player, "test-model.json")
            assertTrue(vm.uiState.value.isModelLoaded)
            assertEquals("test-model.json", vm.uiState.value.modelName)
            assertEquals(player.weights.totalParameterCount, vm.uiState.value.parameterCount)

            val stepped = vm.performAiStep()
            assertTrue(stepped)

            val afterStep = vm.uiState.value
            assertEquals(1, afterStep.gameState.turnCount)
            assertNotNull(afterStep.lastPrediction)
            assertEquals(4, afterStep.lastPrediction!!.slots.size)
            assertEquals(1 + 6, afterStep.currentPromptTokens.size) // [BOS] + 4 digits + 2 pins
            assertTrue(afterStep.remainingCandidatesCount in 1..360)
            assertFalse(afterStep.isAiThinking)
        } finally {
            vm.dispose()
        }
    }

    @Test
    fun `mode 2 human codebreaker evaluates guesses and detects win`() {
        val vm = GameViewModel(
            initialMode = GameMode.HUMAN_BREAKER_VS_COMPUTER_MAKER,
            random = Random(123)
        )
        try {
            val state = vm.uiState.value
            assertEquals(GameMode.HUMAN_BREAKER_VS_COMPUTER_MAKER, state.mode)
            assertEquals(GameStatus.IN_PROGRESS, state.status)
            assertFalse(state.isSecretRevealed)
            val secret = requireNotNull(state.gameState.secret)

            // Step AI should be ignored in Mode 2
            vm.setPlayer(createTestPlayer())
            assertNull(vm.stepAi())

            // Submit a non-winning guess first (unless it accidentally equals secret)
            val wrongGuess = Code.ALL_POSSIBLE_CODES.first { it != secret }
            wrongGuess.digits.forEach { vm.selectDigit(it) }
            vm.submitHumanGuess()

            val afterWrong = vm.uiState.value
            assertEquals(1, afterWrong.gameState.turnCount)
            assertEquals(GameStatus.IN_PROGRESS, afterWrong.status)
            assertFalse(afterWrong.isSecretRevealed)
            assertTrue(afterWrong.pendingDigits.isEmpty())
            assertEquals(
                Feedback.evaluate(secret, wrongGuess),
                afterWrong.gameState.turns.first().feedback
            )

            // Submit the actual secret
            secret.digits.forEach { vm.selectDigit(it) }
            vm.submitHumanGuess()

            val afterWin = vm.uiState.value
            assertEquals(GameStatus.SOLVED, afterWin.status)
            assertTrue(afterWin.isGameOver)
            assertTrue(afterWin.isSecretRevealed)
            assertEquals("[EOS]", afterWin.currentPromptTokens.last())
            assertEquals(1, afterWin.remainingCandidatesCount)
        } finally {
            vm.dispose()
        }
    }

    @Test
    fun `mode 2 transitions to LOST after 10 wrong guesses`() {
        val vm = GameViewModel(
            initialMode = GameMode.HUMAN_BREAKER_VS_COMPUTER_MAKER,
            random = Random(99)
        )
        try {
            val secret = requireNotNull(vm.uiState.value.gameState.secret)
            val wrongGuess = Code.ALL_POSSIBLE_CODES.first { it != secret }

            repeat(10) {
                wrongGuess.digits.forEach { vm.selectDigit(it) }
                vm.submitHumanGuess()
            }

            val finalState = vm.uiState.value
            assertEquals(10, finalState.gameState.turnCount)
            assertEquals(GameStatus.LOST, finalState.status)
            assertTrue(finalState.isGameOver)
            assertTrue(finalState.isSecretRevealed)
        } finally {
            vm.dispose()
        }
    }

    @Test
    fun `mode 3 demo self-play auto-runs to game completion`() = runBlocking {
        val vm = GameViewModel(
            initialMode = GameMode.HUMAN_MAKER_VS_LLM_BREAKER,
            inferenceDispatcher = Dispatchers.Unconfined,
            ioDispatcher = Dispatchers.Unconfined,
            random = Random(17),
            autoStartDemo = true
        )
        try {
            vm.setAutoPlayDelay(200L)
            assertEquals(200L, vm.uiState.value.autoPlayDelayMs)

            // Clamp out-of-range delay
            vm.setAutoPlayDelay(50L)
            assertEquals(GameUiState.MIN_AUTO_PLAY_DELAY_MS, vm.uiState.value.autoPlayDelayMs)
            vm.setAutoPlayDelay(5000L)
            assertEquals(GameUiState.MAX_AUTO_PLAY_DELAY_MS, vm.uiState.value.autoPlayDelayMs)

            // Fast delay for test
            vm.setAutoPlayDelay(200L)
            vm.setPlayer(createTestPlayer())
            vm.selectMode(GameMode.DEMO_SELF_PLAY)

            // Wait up to 5 seconds for the 10-turn max demo to finish
            val deadline = System.currentTimeMillis() + 5000L
            while (!vm.uiState.value.isGameOver && System.currentTimeMillis() < deadline) {
                kotlinx.coroutines.delay(50L)
            }

            val finalState = vm.uiState.value
            assertTrue(finalState.isGameOver)
            assertFalse(finalState.isAutoPlaying)
            assertTrue(finalState.gameState.turnCount in 1..10)
            assertTrue(finalState.isSecretRevealed)
        } finally {
            vm.dispose()
        }
    }

    @Test
    fun `loadModel loads checkpoint from file and reports missing files cleanly`(@TempDir tempDir: Path) = runBlocking {
        val player = createTestPlayer()
        val modelFile = File(tempDir.toFile(), "ui-test-model.json")
        ModelSerializer.saveToFile(modelFile, player.config, player.weights)

        val vm = GameViewModel(
            ioDispatcher = Dispatchers.Unconfined,
            autoStartDemo = false
        )
        try {
            vm.loadModel(modelFile).join()
            assertTrue(vm.uiState.value.isModelLoaded)
            assertEquals("ui-test-model.json", vm.uiState.value.modelName)
            assertEquals(player.weights.totalParameterCount, vm.uiState.value.parameterCount)
            assertNull(vm.uiState.value.errorMessage)

            vm.setTemperature(0.4f)
            assertEquals(0.4f, vm.uiState.value.temperature)
            vm.selectInspectedSlot(2)
            assertEquals(2, vm.uiState.value.inspectedSlotIndex)

            vm.loadModel(File(tempDir.toFile(), "missing.json")).join()
            assertNotNull(vm.uiState.value.errorMessage)
            vm.clearError()
            assertNull(vm.uiState.value.errorMessage)
        } finally {
            vm.dispose()
        }
    }
}
