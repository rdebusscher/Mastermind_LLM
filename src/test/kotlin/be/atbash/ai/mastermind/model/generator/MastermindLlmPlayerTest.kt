/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.generator

import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.Feedback
import be.atbash.ai.mastermind.core.Turn
import be.atbash.ai.mastermind.model.serialization.ModelSerializer
import be.atbash.ai.mastermind.model.tokenizer.Tokenizer
import be.atbash.ai.mastermind.model.transformer.TransformerConfig
import be.atbash.ai.mastermind.model.transformer.TransformerWeights
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import kotlin.random.Random

class MastermindLlmPlayerTest {

    private val testConfig = TransformerConfig(
        vocabSize = 19,
        contextLen = 64,
        embDim = 16,
        numHeads = 2,
        ffDim = 32,
        numLayers = 1
    )

    private fun createPlayer(seed: Int = 42, temperature: Float = 0.0f): MastermindLlmPlayer {
        val weights = TransformerWeights.create(testConfig, Random(seed))
        return MastermindLlmPlayer(testConfig, weights, temperature = temperature)
    }

    @Test
    fun `predictNextGuess generates strictly valid 4 distinct digits from 1 to 6`() {
        val player = createPlayer()

        // Test on empty history (turn 1)
        val guess1 = player.predictNextGuess(emptyList())
        assertEquals(4, guess1.digits.size)
        assertEquals(4, guess1.digits.toSet().size, "Digits must all be distinct")
        assertTrue(guess1.digits.all { it in 1..6 }, "Digits must be in range 1..6")

        // Test on game history (turn 2)
        val history = listOf(
            Turn(round = 1, guess = guess1, feedback = Feedback(1, 1))
        )
        val guess2 = player.predictNextGuess(history)
        assertEquals(4, guess2.digits.size)
        assertEquals(4, guess2.digits.toSet().size, "Digits must all be distinct")
        assertTrue(guess2.digits.all { it in 1..6 }, "Digits must be in range 1..6")
    }

    @Test
    fun `predictNextGuessWithDetails enforces validity masking across all 4 slots`() {
        val player = createPlayer()
        val details = player.predictNextGuessWithDetails(emptyList())

        assertEquals(4, details.slots.size)
        val chosenDigits = mutableSetOf<Int>()

        for ((slotIdx, slot) in details.slots.withIndex()) {
            assertEquals(slotIdx, slot.slotIndex)
            assertTrue(slot.chosenDigit in 1..6)
            assertFalse(slot.chosenDigit in chosenDigits, "Slot $slotIdx repeated an already chosen digit")
            chosenDigits.add(slot.chosenDigit)

            // Verify probabilities
            val nonDigitIndices = (0 until 19).filter { it !in 3..8 }
            for (idx in nonDigitIndices) {
                assertEquals(0.0f, slot.probabilities[idx], 1e-6f, "Non-digit token $idx should have 0 probability")
            }

            // Already chosen digits must have 0 probability in subsequent slots
            val digitProbs = slot.digitProbabilities
            assertEquals(6, digitProbs.size)

            val expectedAvailable = 6 - slotIdx
            val nonZeroCount = digitProbs.count { it > 1e-6f }
            assertEquals(expectedAvailable, nonZeroCount, "Slot $slotIdx should have exactly $expectedAvailable valid choices")

            // Sum of valid probabilities should equal 1.0
            val sumProbs = slot.probabilities.sum()
            assertEquals(1.0f, sumProbs, 1e-5f, "Slot probabilities should sum to 1.0")
        }

        assertEquals(details.guess, Code(details.slots.map { it.chosenDigit }))
    }

    @Test
    fun `greedy prediction is completely deterministic`() {
        val player1 = createPlayer(seed = 123, temperature = 0.0f)
        val player2 = createPlayer(seed = 123, temperature = 0.0f)

        val history = listOf(
            Turn(round = 1, guess = Code(1, 2, 3, 4), feedback = Feedback(0, 2))
        )

        val guess1 = player1.predictNextGuess(history)
        val guess2 = player2.predictNextGuess(history)

        assertEquals(guess1, guess2, "Deterministic greedy prediction should return identical guess")
    }

    @Test
    fun `temperature sampling produces valid distinct guesses`() {
        val player = createPlayer(seed = 999, temperature = 0.8f)

        for (i in 1..20) {
            val guess = player.predictNextGuess(emptyList())
            assertEquals(4, guess.digits.size)
            assertEquals(4, guess.digits.toSet().size, "Sampled digits must be distinct")
            assertTrue(guess.digits.all { it in 1..6 }, "Sampled digits must be in 1..6")
        }
    }

    @Test
    fun `play method simulates full game against secret code`() {
        val player = createPlayer(seed = 42)
        val secret = Code(2, 4, 1, 6)

        val state = player.play(secret, maxTurns = 5)

        assertTrue(state.turns.isNotEmpty(), "Turns should be recorded")
        assertTrue(state.turns.size <= 5, "Should not exceed maxTurns")

        for (turn in state.turns) {
            assertEquals(4, turn.guess.digits.size)
            assertEquals(4, turn.guess.digits.toSet().size)
            val expectedFeedback = Feedback.evaluate(secret, turn.guess)
            assertEquals(expectedFeedback, turn.feedback)
        }
    }

    @Test
    fun `sliding window prevents context window overflow on long games`() {
        // Small context length of 16 tokens
        val smallConfig = TransformerConfig(
            vocabSize = 19,
            contextLen = 16,
            embDim = 8,
            numHeads = 2,
            ffDim = 16,
            numLayers = 1
        )
        val weights = TransformerWeights.create(smallConfig, Random(42))
        val player = MastermindLlmPlayer(smallConfig, weights)

        // 3 turns = 18 tokens, which exceeds contextLen = 16
        val history = listOf(
            Turn(1, Code(1, 2, 3, 4), Feedback(1, 1)),
            Turn(2, Code(2, 5, 3, 6), Feedback(0, 2)),
            Turn(3, Code(3, 4, 5, 1), Feedback(2, 0))
        )

        // Should truncate earlier turns without error and produce a valid guess
        val guess = player.predictNextGuess(history)
        assertEquals(4, guess.digits.size)
        assertEquals(4, guess.digits.toSet().size)
    }

    @Test
    fun `cannot predict next guess on already solved game`() {
        val player = createPlayer()
        val solvedHistory = listOf(
            Turn(1, Code(1, 2, 3, 4), Feedback(4, 0))
        )

        assertThrows(IllegalStateException::class.java) {
            player.predictNextGuess(solvedHistory)
        }
    }

    @Test
    fun `serialization roundtrip fromFile loads working player`(@TempDir tempDir: File) {
        val playerOrig = createPlayer(seed = 77)
        val file = File(tempDir, "player-test.json")
        ModelSerializer.saveToFile(file, playerOrig.config, playerOrig.weights)

        val loadedPlayer = MastermindLlmPlayer.fromFile(file)
        val guessOrig = playerOrig.predictNextGuess(emptyList())
        val guessLoaded = loadedPlayer.predictNextGuess(emptyList())

        assertEquals(guessOrig, guessLoaded, "Loaded model should reproduce original predictions")
    }
}
