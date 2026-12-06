/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.cli

import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.model.generator.MastermindLlmPlayer
import be.atbash.ai.mastermind.model.serialization.ModelCheckpoint
import be.atbash.ai.mastermind.model.transformer.TransformerConfig
import be.atbash.ai.mastermind.model.transformer.TransformerWeights
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import kotlin.random.Random

class TestCliTest {

    private val miniConfig = TransformerConfig(
        vocabSize = 19,
        contextLen = 32,
        embDim = 8,
        numHeads = 2,
        ffDim = 16,
        numLayers = 1
    )

    private fun createMiniCheckpoint(seed: Int = 42): ModelCheckpoint {
        val weights = TransformerWeights.create(miniConfig, Random(seed))
        return ModelCheckpoint(miniConfig, weights)
    }

    @Test
    fun `parseArgs parses all arguments correctly`() {
        val args = arrayOf(
            "--model", "custom-model.json",
            "--temperature", "0.5",
            "--max-turns", "8",
            "--no-baseline",
            "--sample", "50",
            "--seed", "99"
        )

        val parsed = TestRunner.parseArgs(args)
        assertNotNull(parsed)
        parsed!!

        assertEquals("custom-model.json", parsed.modelPath)
        assertEquals(0.5f, parsed.temperature)
        assertEquals(8, parsed.maxTurns)
        assertFalse(parsed.compareBaseline)
        assertEquals(50, parsed.sampleSize)
        assertEquals(99, parsed.seed)
    }

    @Test
    fun `parseArgs returns null on help flags`() {
        assertNull(TestRunner.parseArgs(arrayOf("--help")))
        assertNull(TestRunner.parseArgs(arrayOf("-h")))
    }

    @Test
    fun `evaluateLlm computes valid summary metrics`() {
        val checkpoint = createMiniCheckpoint()
        val player = MastermindLlmPlayer(checkpoint)
        val secrets = listOf(
            Code(1, 2, 3, 4),
            Code(2, 5, 3, 6),
            Code(3, 4, 1, 2)
        )

        val summary = TestRunner.evaluateLlm(player, secrets, maxTurns = 5)

        assertEquals(3, summary.totalGames)
        assertEquals(0, summary.invalidGuessesCount, "Validity masking must ensure 0 invalid guesses")
        assertEquals(0.0, summary.invalidRate, "Invalid rate must be 0.0%")
        assertTrue(summary.totalGuesses >= 3)
        assertTrue(summary.elapsedMs >= 0)
    }

    @Test
    fun `evaluateBaseline achieves 100 percent win rate on sample`() {
        val secrets = listOf(
            Code(1, 2, 3, 4),
            Code(2, 4, 1, 6),
            Code(6, 5, 4, 3),
            Code(3, 1, 5, 2)
        )

        val summary = TestRunner.evaluateBaseline(secrets, maxTurns = 6)

        assertEquals(4, summary.totalGames)
        assertEquals(4, summary.solvedCount, "Teacher baseline should solve all sample codes")
        assertEquals(100.0, summary.winRate)
        assertEquals(100.0, summary.winRateWithin6)
        assertTrue(summary.maxSteps <= 5, "Teacher baseline never takes more than 5 steps")
        assertTrue(summary.avgSteps in 1.0..5.0)
    }

    @Test
    fun `runBenchmark executes workflow with checkpoint override and prints report`() {
        val checkpoint = createMiniCheckpoint()
        val args = TestArgs(
            temperature = 0.0f,
            maxTurns = 6,
            sampleSize = 5,
            compareBaseline = true
        )

        val (llmSummary, baselineSummary) = TestRunner.runBenchmark(args, checkpointOverride = checkpoint)

        assertEquals(5, llmSummary.totalGames)
        assertNotNull(baselineSummary)
        assertEquals(5, baselineSummary!!.totalGames)
        assertEquals(5, baselineSummary.solvedCount)
    }

    @Test
    fun `runBenchmark throws IllegalArgumentException if model file is missing`() {
        val args = TestArgs(modelPath = "non-existent-file-xyz.json")

        assertThrows(IllegalArgumentException::class.java) {
            TestRunner.runBenchmark(args)
        }
    }
}
