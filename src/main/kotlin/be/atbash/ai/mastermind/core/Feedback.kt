/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.core

/**
 * Represents the feedback returned by the CodeMaker for a guess.
 *
 * @property black The number of correct digits in the correct positions (0 to 4).
 * @property white The number of correct digits in incorrect positions (0 to 4).
 */
data class Feedback(val black: Int, val white: Int) {

    init {
        require(black in 0..Code.CODE_LENGTH) {
            "Black pin count must be between 0 and ${Code.CODE_LENGTH}, got $black"
        }
        require(white in 0..Code.CODE_LENGTH) {
            "White pin count must be between 0 and ${Code.CODE_LENGTH}, got $white"
        }
        require(black + white <= Code.CODE_LENGTH) {
            "Total pin count (black + white) cannot exceed ${Code.CODE_LENGTH}, got ${black + white}"
        }
        require(!(black == 3 && white == 1)) {
            "Feedback (3 Black, 1 White) is mathematically impossible: with 3 correct positions, the 4th cannot be in a wrong position"
        }
    }

    /**
     * True if all 4 digits are in their exact correct positions (winning state).
     */
    val isSolved: Boolean get() = black == Code.CODE_LENGTH && white == 0

    /**
     * Standard formatted string representation (e.g., "1B 2W").
     */
    override fun toString(): String = "${black}B ${white}W"

    /**
     * Compact string representation (e.g., "1B2W").
     */
    fun toCompactString(): String = "${black}B${white}W"

    companion object {
        val SOLVED = Feedback(Code.CODE_LENGTH, 0)

        /**
         * List of all 14 mathematically possible (black, white) feedback pairs.
         */
        val ALL_POSSIBLE_FEEDBACKS: List<Feedback> by lazy {
            val list = mutableListOf<Feedback>()
            for (b in 0..Code.CODE_LENGTH) {
                for (w in 0..(Code.CODE_LENGTH - b)) {
                    if (b == 3 && w == 1) continue
                    list.add(Feedback(b, w))
                }
            }
            list
        }

        /**
         * Evaluates feedback for a [guess] against a [secret] code.
         */
        fun evaluate(secret: Code, guess: Code): Feedback {
            var black = 0
            var white = 0
            for (i in 0 until Code.CODE_LENGTH) {
                val g = guess[i]
                if (g == secret[i]) {
                    black++
                } else if (g in secret) {
                    white++
                }
            }
            return Feedback(black, white)
        }

        /**
         * Parses a Feedback from strings like "1B 2W" or "1B2W".
         */
        fun fromString(input: String): Feedback {
            val regex = Regex("""^\s*(\d)\s*B\s*(\d)\s*W\s*$""", RegexOption.IGNORE_CASE)
            val match = regex.matchEntire(input)
                ?: throw IllegalArgumentException("Invalid feedback format: '$input'. Expected format like '1B 2W' or '1B2W'")
            val (bStr, wStr) = match.destructured
            return Feedback(bStr.toInt(), wStr.toInt())
        }
    }
}

/**
 * Extension function for evaluating feedback of this [Code] as a guess against [secret].
 */
fun Code.evaluateAgainst(secret: Code): Feedback = Feedback.evaluate(secret = secret, guess = this)
