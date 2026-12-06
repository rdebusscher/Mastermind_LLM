/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.core.solver

import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.Feedback
import be.atbash.ai.mastermind.model.tokenizer.Tokenizer
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import kotlin.random.Random

class TrajectoryGeneratorTest {

    @Test
    fun `generateBaseGames produces solved games for all 360 secrets`() {
        val games = TrajectoryGenerator.generateBaseGames()
        assertEquals(360, games.size)

        for (game in games) {
            assertTrue(game.isSolved, "Game should be solved for secret ${game.secret}")
            assertTrue(game.turnCount in 1..6, "Game turns should be between 1 and 6")

            // Verify each turn's feedback against the secret
            for (turn in game.turns) {
                val expectedFeedback = Feedback.evaluate(game.secret, turn.guess)
                assertEquals(expectedFeedback, turn.feedback, "Feedback mismatch on turn ${turn.round}")
            }
        }
    }

    @Test
    fun `permuteTrajectory strictly preserves game rules and pin feedback`() {
        val baseGames = TrajectoryGenerator.generateBaseGames()
        val originalGame = baseGames.first()
        val rng = Random(123)

        // Generate 5 random permutations
        for (k in 1..5) {
            val perm = TrajectoryGenerator.randomPermutation(rng)
            val permuted = TrajectoryGenerator.permuteTrajectory(originalGame, perm)

            assertEquals(originalGame.turnCount, permuted.turnCount)
            assertTrue(permuted.isSolved)

            // Verify each permuted turn yields the exact same feedback against permuted secret
            for (i in 0 until originalGame.turnCount) {
                val origTurn = originalGame.turns[i]
                val permTurn = permuted.turns[i]

                assertEquals(origTurn.feedback, permTurn.feedback, "Feedback must remain invariant")
                val actualFeedback = Feedback.evaluate(permuted.secret, permTurn.guess)
                assertEquals(origTurn.feedback, actualFeedback, "Evaluated feedback must match original")
            }
        }
    }

    @Test
    fun `trajectoryToSequence creates aligned and shifted token arrays when unmasked`() {
        val baseGames = TrajectoryGenerator.generateBaseGames()
        val game = baseGames.first()
        val contextLen = 32

        val seq = TrajectoryGenerator.trajectoryToSequence(
            trajectory = game,
            contextLen = contextLen,
            ignoreIndex = -1,
            maskFeedbackTokens = false,
            maskOpeningGuess = false
        )

        assertEquals(contextLen, seq.inputTokens.size)
        assertEquals(contextLen, seq.targetTokens.size)
        assertTrue(seq.activeLength > 0)
        assertTrue(seq.activeLength < contextLen)

        // First token of input is BOS
        assertEquals(Tokenizer.BOS_ID, seq.inputTokens[0])
        // Target is shifted by 1: target[i] == input[i+1] for active tokens
        for (i in 0 until (seq.activeLength - 1)) {
            assertEquals(seq.inputTokens[i + 1], seq.targetTokens[i])
        }
        // Last active target token is EOS (since game is solved)
        assertEquals(Tokenizer.EOS_ID, seq.targetTokens[seq.activeLength - 1])

        // Padded positions check
        for (i in seq.activeLength until contextLen) {
            assertEquals(Tokenizer.PAD_ID, seq.inputTokens[i])
            assertEquals(-1, seq.targetTokens[i])
        }
    }

    @Test
    fun `trajectoryToSequence masks feedback pins and opening guess by default`() {
        val baseGames = TrajectoryGenerator.generateBaseGames()
        val multiTurnGame = baseGames.first { it.turnCount >= 2 }
        val contextLen = 40

        val seq = TrajectoryGenerator.trajectoryToSequence(multiTurnGame, contextLen = contextLen, ignoreIndex = -1)

        // Input tokens remain unmasked
        assertEquals(Tokenizer.BOS_ID, seq.inputTokens[0])
        for (i in 0 until seq.activeLength) {
            assertTrue(seq.inputTokens[i] in 1 until Tokenizer.VOCAB_SIZE)
        }

        // Turn 1 opening digits (indices 0..3) are masked
        for (i in 0..3) {
            assertEquals(-1, seq.targetTokens[i], "Turn 1 digit at target[$i] should be masked")
        }

        // Feedback pins (slotInTurn 4..5) are masked, Turn 2+ digits (slotInTurn 0..3) are unmasked
        for (i in 4 until seq.activeLength - 1) {
            val slotInTurn = i % 6
            if (slotInTurn >= 4) {
                assertEquals(-1, seq.targetTokens[i], "Feedback token at target[$i] should be masked")
            } else {
                assertTrue(
                    Tokenizer.isDigitToken(seq.targetTokens[i]),
                    "Turn 2+ digit at target[$i] should be unmasked digit, got ${seq.targetTokens[i]}"
                )
                assertEquals(seq.inputTokens[i + 1], seq.targetTokens[i])
            }
        }

        // Final active target is EOS (unmasked)
        assertEquals(Tokenizer.EOS_ID, seq.targetTokens[seq.activeLength - 1])
    }

    @Test
    fun `trajectoryToSequence can mask only feedback pins while keeping opening guess`() {
        val baseGames = TrajectoryGenerator.generateBaseGames()
        val game = baseGames.first { it.turnCount >= 2 }

        val seq = TrajectoryGenerator.trajectoryToSequence(
            trajectory = game,
            contextLen = 40,
            ignoreIndex = -1,
            maskFeedbackTokens = true,
            maskOpeningGuess = false
        )

        for (i in 0 until seq.activeLength - 1) {
            val slotInTurn = i % 6
            if (slotInTurn >= 4) {
                assertEquals(-1, seq.targetTokens[i])
            } else {
                assertEquals(seq.inputTokens[i + 1], seq.targetTokens[i])
            }
        }
        assertEquals(Tokenizer.EOS_ID, seq.targetTokens[seq.activeLength - 1])
    }

    @Test
    fun `generateDataset creates correct train and validation splits`() {
        val dataset = TrajectoryGenerator.generateDataset(
            totalGames = 500,
            valRatio = 0.2,
            random = Random(999),
            contextLen = 64
        )

        assertEquals(400, dataset.train.size)
        assertEquals(100, dataset.validation.size)
        assertEquals(500, dataset.totalSize)

        // Check active lengths and token validity
        for (seq in dataset.train) {
            assertTrue(seq.activeLength in 7..61, "Active length should be in 7..61, got ${seq.activeLength}")
            for (i in 0 until seq.activeLength) {
                assertTrue(seq.inputTokens[i] in 0 until Tokenizer.VOCAB_SIZE)
                val target = seq.targetTokens[i]
                assertTrue(
                    target == -1 || Tokenizer.isDigitToken(target) || target == Tokenizer.EOS_ID,
                    "Active target at $i should be -1, a digit token, or EOS, got $target"
                )
            }
        }
    }

    @Test
    fun `generateRecoveryTrajectory masks perturbed prefix turns and solves optimally`() {
        val secret = Code(4, 2, 6, 1)
        val traj = TrajectoryGenerator.generateRecoveryTrajectory(
            secret = secret,
            prefixTurns = 3,
            random = Random(42),
            maxTurns = 10
        )

        assertNotNull(traj)
        traj!!
        assertTrue(traj.isSolved)
        assertEquals(3, traj.maskedPrefixTurns)
        assertTrue(traj.turnCount >= 4, "Expected recovery trajectory to take at least 4 turns, got ${traj.turnCount}")

        val seq = TrajectoryGenerator.trajectoryToSequence(traj, contextLen = 64)
        // First 3 turns (indices 0 until 18) should have all targets masked
        for (i in 0 until 18) {
            assertEquals(-1, seq.targetTokens[i], "Prefix turn token at target[$i] should be masked")
        }
        // Recovery turns (from turn 4 onward) should have unmasked digit targets and masked feedback targets
        for (i in 18 until seq.activeLength - 1) {
            val slotInTurn = i % 6
            if (slotInTurn >= 4) {
                assertEquals(-1, seq.targetTokens[i])
            } else {
                assertTrue(Tokenizer.isDigitToken(seq.targetTokens[i]))
            }
        }
        assertEquals(Tokenizer.EOS_ID, seq.targetTokens[seq.activeLength - 1])
    }

    @Test
    fun `permuteSequence permutes digit tokens while preserving special, feedback, and masked tokens`() {
        val baseGames = TrajectoryGenerator.generateBaseGames()
        val game = baseGames.first { it.turnCount >= 2 }
        val seq = TrajectoryGenerator.trajectoryToSequence(game, contextLen = 64)
        val perm = listOf(6, 5, 4, 3, 2, 1) // reverse digits

        val permuted = TrajectoryGenerator.permuteSequence(seq, perm)

        assertEquals(seq.activeLength, permuted.activeLength)
        assertEquals(Tokenizer.BOS_ID, permuted.inputTokens[0])
        assertEquals(Tokenizer.EOS_ID, permuted.targetTokens[permuted.activeLength - 1])

        for (i in 0 until seq.activeLength) {
            val origIn = seq.inputTokens[i]
            val permIn = permuted.inputTokens[i]
            if (Tokenizer.isDigitToken(origIn)) {
                assertEquals(7 - Tokenizer.idToDigit(origIn), Tokenizer.idToDigit(permIn))
            } else {
                assertEquals(origIn, permIn)
            }

            val origTgt = seq.targetTokens[i]
            val permTgt = permuted.targetTokens[i]
            if (Tokenizer.isDigitToken(origTgt)) {
                assertEquals(7 - Tokenizer.idToDigit(origTgt), Tokenizer.idToDigit(permTgt))
            } else {
                assertEquals(origTgt, permTgt)
            }
        }
    }

    @Test
    fun `generateDataset covers diverse opening guesses and includes Turn 6+ recovery sequences`() {
        val dataset = TrajectoryGenerator.generateDataset(
            totalGames = 400,
            valRatio = 0.1,
            random = Random(77),
            contextLen = 64,
            recoveryRatio = 0.25
        )

        val distinctOpenings = dataset.train.map { seq ->
            Tokenizer.decodeGuess(seq.inputTokens, offset = 1)
        }.toSet()

        assertTrue(
            distinctOpenings.size > 50,
            "Expected diverse opening guesses across S6, got only ${distinctOpenings.size}"
        )

        val hasLongRecovery = dataset.train.any { it.activeLength > 31 }
        assertTrue(hasLongRecovery, "Expected at least one recovery sequence with activeLength > 31 (Turn 6+)")
    }
}
