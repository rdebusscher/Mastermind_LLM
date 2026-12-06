/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.core

import kotlin.random.Random

/**
 * Represents a 4-digit Mastermind code (secret code or guess).
 *
 * Rules:
 * - Exactly 4 digits.
 * - Each digit must be between 1 and 6 (inclusive).
 * - All 4 digits must be distinct (no duplicates).
 */
data class Code(val digits: List<Int>) : Iterable<Int> {

    init {
        require(digits.size == CODE_LENGTH) {
            "Code must contain exactly $CODE_LENGTH digits, but got ${digits.size}: $digits"
        }
        require(digits.all { it in VALID_DIGITS }) {
            "All digits in code must be between ${VALID_DIGITS.first} and ${VALID_DIGITS.last}, but got: $digits"
        }
        require(digits.toSet().size == CODE_LENGTH) {
            "All digits in code must be distinct, but got duplicates in: $digits"
        }
    }

    constructor(d1: Int, d2: Int, d3: Int, d4: Int) : this(listOf(d1, d2, d3, d4))

    constructor(vararg digits: Int) : this(digits.toList())

    operator fun get(index: Int): Int = digits[index]

    operator fun contains(digit: Int): Boolean = digit in digits

    override fun iterator(): Iterator<Int> = digits.iterator()

    /**
     * Standard space-separated string representation (e.g., "1 2 3 4").
     */
    override fun toString(): String = digits.joinToString(" ")

    /**
     * Compact string representation (e.g., "1234").
     */
    fun toCompactString(): String = digits.joinToString("")

    companion object {
        const val CODE_LENGTH = 4
        val VALID_DIGITS: IntRange = 1..6

        /**
         * Precomputed list of all 360 possible distinct 4-digit permutations of {1, 2, 3, 4, 5, 6}.
         * P(6, 4) = 6 * 5 * 4 * 3 = 360.
         */
        val ALL_POSSIBLE_CODES: List<Code> by lazy {
            val list = mutableListOf<Code>()
            for (d1 in VALID_DIGITS) {
                for (d2 in VALID_DIGITS) {
                    if (d2 == d1) continue
                    for (d3 in VALID_DIGITS) {
                        if (d3 == d1 || d3 == d2) continue
                        for (d4 in VALID_DIGITS) {
                            if (d4 == d1 || d4 == d2 || d4 == d3) continue
                            list.add(Code(d1, d2, d3, d4))
                        }
                    }
                }
            }
            list
        }

        /**
         * Generates a random valid Code using the provided [Random] instance.
         */
        fun random(random: Random = Random.Default): Code {
            val shuffled = VALID_DIGITS.toList().shuffled(random)
            return Code(shuffled.take(CODE_LENGTH))
        }

        /**
         * Parses a Code from a string.
         * Supports space-separated formats (e.g. "1 2 3 4") or compact formats (e.g. "1234").
         */
        fun fromString(input: String): Code {
            val trimmed = input.trim()
            val digits = if (trimmed.contains(Regex("\\s+"))) {
                trimmed.split(Regex("\\s+")).map { token ->
                    token.toIntOrNull() ?: throw IllegalArgumentException("Invalid digit token: '$token'")
                }
            } else {
                trimmed.map { char ->
                    char.digitToIntOrNull() ?: throw IllegalArgumentException("Invalid digit character: '$char'")
                }
            }
            return Code(digits)
        }

        /**
         * Validates whether a given list of integers forms a valid Code without throwing exceptions.
         */
        fun isValid(digits: List<Int>): Boolean {
            return digits.size == CODE_LENGTH &&
                    digits.all { it in VALID_DIGITS } &&
                    digits.toSet().size == CODE_LENGTH
        }
    }
}
