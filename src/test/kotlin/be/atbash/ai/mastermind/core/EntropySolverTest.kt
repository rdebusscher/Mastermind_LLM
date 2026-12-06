/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.core

import be.atbash.ai.mastermind.core.solver.EntropySolver
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows

class EntropySolverTest {

    @Test
    fun `solve known secret code step by step`() {
        val solver = EntropySolver()
        val secret = Code(3, 2, 5, 1)

        val turns = solver.solve(secret)

        assertTrue(solver.isSolved)
        assertTrue(turns.isNotEmpty())
        assertTrue(turns.size <= 6)
        assertEquals(secret, turns.last().guess)
        assertEquals(Feedback.SOLVED, turns.last().feedback)
    }

    @Test
    fun `solver eliminates candidates monotonically`() {
        val solver = EntropySolver()
        val secret = Code(6, 4, 2, 1)

        assertEquals(360, solver.remainingCandidates.size)

        var previousCandidateCount = 360
        while (!solver.isSolved) {
            val guess = solver.nextGuess()
            val feedback = Feedback.evaluate(secret, guess)
            solver.registerFeedback(guess, feedback)

            assertTrue(
                solver.remainingCandidates.size <= previousCandidateCount,
                "Candidate count should never increase"
            )
            assertTrue(
                secret in solver.remainingCandidates || solver.isSolved,
                "The secret must remain in candidates until solved"
            )
            previousCandidateCount = solver.remainingCandidates.size
        }

        assertEquals(1, solver.remainingCandidates.size)
        assertEquals(secret, solver.remainingCandidates.first())
    }

    @Test
    fun `solver throws when feedback is contradictory`() {
        val solver = EntropySolver()
        val guess = solver.nextGuess()

        // Provide contradictory feedback
        solver.registerFeedback(guess, Feedback(4, 0))
        // Then contradict it by saying another guess also has 4B
        val anotherGuess = Code.ALL_POSSIBLE_CODES.first { it != guess }
        solver.registerFeedback(anotherGuess, Feedback(4, 0))

        assertThrows<IllegalStateException> {
            solver.nextGuess()
        }
    }

    @Test
    fun `all 360 secrets are solved within 6 guesses (Task 1_4 benchmark)`() {
        val solver = EntropySolver()
        val allCodes = Code.ALL_POSSIBLE_CODES
        assertEquals(360, allCodes.size)

        var totalGuesses = 0
        var maxGuesses = 0
        val distribution = mutableMapOf<Int, Int>()

        for (secret in allCodes) {
            val turns = solver.solve(secret)
            val numGuesses = turns.size

            assertTrue(solver.isSolved, "Failed to solve secret: $secret")
            assertEquals(secret, turns.last().guess)
            assertTrue(numGuesses <= 6, "Exceeded 6 guesses for secret $secret: $numGuesses")

            totalGuesses += numGuesses
            if (numGuesses > maxGuesses) {
                maxGuesses = numGuesses
            }
            distribution[numGuesses] = (distribution[numGuesses] ?: 0) + 1
        }

        val averageGuesses = totalGuesses.toDouble() / allCodes.size
        println("=== Teacher Entropy Solver Benchmark Across 360 Codes ===")
        println("Average steps: ${"%.3f".format(averageGuesses)}")
        println("Max steps: $maxGuesses")
        println("Step distribution: $distribution")

        assertTrue(maxGuesses <= 6, "Maximum steps should be <= 6, but got $maxGuesses")
        assertTrue(averageGuesses < 4.5, "Average steps should be < 4.5, but got $averageGuesses")
    }
}
