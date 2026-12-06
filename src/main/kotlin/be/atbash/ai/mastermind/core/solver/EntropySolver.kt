/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.core.solver

import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.Feedback
import be.atbash.ai.mastermind.core.Turn
import kotlin.math.ln

/**
 * Information-theoretic teacher solver for Mastermind.
 *
 * Maintains a pool of remaining consistent candidate codes and selects guesses
 * that maximize the expected Shannon information gain (entropy):
 *
 *   H(g) = - sum_{f} p(f) * log2(p(f))
 *
 * Tie-breaking:
 * 1. Guesses that are themselves in the candidate pool (can win immediately).
 * 2. Deterministic order for consistency.
 */
class EntropySolver(
    val allCodes: List<Code> = Code.ALL_POSSIBLE_CODES,
    val defaultOpeningGuess: Code? = Code(1, 2, 3, 4)
) {
    /**
     * Set of codes that are still mathematically consistent with all previous feedback.
     */
    var remainingCandidates: List<Code> = allCodes.toList()
        private set

    private val turnHistory = mutableListOf<Turn>()

    val turnsPlayed: Int
        get() = turnHistory.size

    val isSolved: Boolean
        get() = turnHistory.lastOrNull()?.feedback?.isSolved == true

    /**
     * Resets the solver to the initial state (all 360 candidates).
     */
    fun reset() {
        remainingCandidates = allCodes.toList()
        turnHistory.clear()
    }

    /**
     * Determines the optimal next guess based on maximum Shannon entropy.
     */
    fun nextGuess(): Code {
        check(remainingCandidates.isNotEmpty()) {
            "No consistent candidate codes remain. Inconsistent feedback was registered."
        }

        // If only one candidate remains, it is guaranteed to be the secret code
        if (remainingCandidates.size == 1) {
            return remainingCandidates.first()
        }

        // Opening move optimization: any 4-digit code has identical maximum entropy on turn 1
        if (turnHistory.isEmpty() && defaultOpeningGuess != null) {
            return defaultOpeningGuess
        }

        val totalCandidates = remainingCandidates.size.toDouble()
        val candidateSet = remainingCandidates.toSet()

        var bestGuess: Code = remainingCandidates.first()
        var maxEntropy = -1.0
        var bestIsCandidate = false

        // Evaluate all possible codes in the search space as potential test probes
        for (guess in allCodes) {
            // Count distribution of feedbacks against remaining candidates
            val feedbackCounts = IntArray(Feedback.ALL_POSSIBLE_FEEDBACKS.size)
            for (candidate in remainingCandidates) {
                val fb = getFeedback(candidate, guess)
                val fbIndex = feedbackIndex(fb)
                feedbackCounts[fbIndex]++
            }

            // Compute Shannon entropy H(guess) = - sum (p * log2(p))
            var entropy = 0.0
            for (count in feedbackCounts) {
                if (count > 0) {
                    val p = count / totalCandidates
                    entropy -= p * (ln(p) / LN2)
                }
            }

            val isCandidate = guess in candidateSet

            // Decision: higher entropy, with candidate-membership preference on tie
            val isBetter = when {
                entropy > maxEntropy + EPSILON -> true
                entropy >= maxEntropy - EPSILON -> (!bestIsCandidate && isCandidate)
                else -> false
            }

            if (isBetter) {
                maxEntropy = entropy
                bestGuess = guess
                bestIsCandidate = isCandidate
            }
        }

        return bestGuess
    }

    /**
     * Updates candidate pool by eliminating any code that would not produce [feedback] for [guess].
     */
    fun registerFeedback(guess: Code, feedback: Feedback) {
        turnHistory.add(Turn(round = turnHistory.size + 1, guess = guess, feedback = feedback))
        remainingCandidates = remainingCandidates.filter { candidate ->
            getFeedback(candidate, guess) == feedback
        }
    }

    /**
     * Automatically solves for a given [secret] code from start to finish.
     * Returns the complete sequence of turns taken.
     */
    fun solve(secret: Code, maxTurns: Int = 10): List<Turn> {
        reset()
        while (!isSolved && turnsPlayed < maxTurns) {
            val guess = nextGuess()
            val feedback = Feedback.evaluate(secret = secret, guess = guess)
            registerFeedback(guess, feedback)
        }
        return turnHistory.toList()
    }

    companion object {
        private val LN2 = ln(2.0)
        private const val EPSILON = 1e-7

        private val CODE_TO_INDEX: Map<Code, Int> =
            Code.ALL_POSSIBLE_CODES.mapIndexed { idx, code -> code to idx }.toMap()

        private val FEEDBACK_TO_INDEX: Map<Feedback, Int> =
            Feedback.ALL_POSSIBLE_FEEDBACKS.mapIndexed { idx, fb -> fb to idx }.toMap()

        /**
         * Fast lookup table for feedback between any two codes: [secretIdx][guessIdx].
         * Precomputed once for instant evaluations (360x360 = 129,600 elements).
         */
        private val FEEDBACK_MATRIX: Array<Array<Feedback>> by lazy {
            val codes = Code.ALL_POSSIBLE_CODES
            val n = codes.size
            Array(n) { s ->
                val secret = codes[s]
                Array(n) { g ->
                    Feedback.evaluate(secret, codes[g])
                }
            }
        }

        private fun getFeedback(secret: Code, guess: Code): Feedback {
            val sIdx = CODE_TO_INDEX[secret]
            val gIdx = CODE_TO_INDEX[guess]
            return if (sIdx != null && gIdx != null) {
                FEEDBACK_MATRIX[sIdx][gIdx]
            } else {
                Feedback.evaluate(secret, guess)
            }
        }

        private fun feedbackIndex(feedback: Feedback): Int {
            return FEEDBACK_TO_INDEX[feedback]
                ?: throw IllegalArgumentException("Unknown feedback: $feedback")
        }
    }
}
