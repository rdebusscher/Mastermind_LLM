/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.core

import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows

class FeedbackTest {

    @Test
    fun `valid feedback creation and properties`() {
        val fb = Feedback(1, 2)
        assertEquals(1, fb.black)
        assertEquals(2, fb.white)
        assertFalse(fb.isSolved)
        assertEquals("1B 2W", fb.toString())
        assertEquals("1B2W", fb.toCompactString())

        val solved = Feedback(4, 0)
        assertTrue(solved.isSolved)
        assertEquals(Feedback.SOLVED, solved)
    }

    @Test
    fun `validation rejects out-of-range pin counts`() {
        assertThrows<IllegalArgumentException> { Feedback(-1, 0) }
        assertThrows<IllegalArgumentException> { Feedback(0, -1) }
        assertThrows<IllegalArgumentException> { Feedback(5, 0) }
        assertThrows<IllegalArgumentException> { Feedback(0, 5) }
    }

    @Test
    fun `validation rejects total pin count greater than 4`() {
        assertThrows<IllegalArgumentException> { Feedback(3, 2) }
        assertThrows<IllegalArgumentException> { Feedback(2, 3) }
        assertThrows<IllegalArgumentException> { Feedback(4, 1) }
    }

    @Test
    fun `validation rejects mathematically impossible 3B 1W`() {
        val ex = assertThrows<IllegalArgumentException> {
            Feedback(3, 1)
        }
        assertTrue(ex.message!!.contains("mathematically impossible"))
    }

    @Test
    fun `allPossibleFeedbacks contains exactly 14 valid feedbacks`() {
        val all = Feedback.ALL_POSSIBLE_FEEDBACKS
        assertEquals(14, all.size)
        assertEquals(14, all.toSet().size)

        // Ensure (3, 1) is not in the list
        assertFalse(all.any { it.black == 3 && it.white == 1 })

        // Ensure (4, 0) is present
        assertTrue(all.contains(Feedback.SOLVED))
    }

    @Test
    fun `evaluate gives 4B 0W for exact match`() {
        val secret = Code(1, 2, 3, 4)
        val guess = Code(1, 2, 3, 4)
        val fb = Feedback.evaluate(secret, guess)
        assertEquals(Feedback(4, 0), fb)
        assertTrue(fb.isSolved)
    }

    @Test
    fun `evaluate gives 0B 4W for completely inverted permutation`() {
        val secret = Code(1, 2, 3, 4)
        val guess = Code(4, 3, 2, 1)
        val fb = Feedback.evaluate(secret, guess)
        assertEquals(Feedback(0, 4), fb)
    }

    @Test
    fun `evaluate gives correct pins for various test cases`() {
        val secret = Code(1, 2, 3, 4)

        // 2 in place, 2 swapped
        assertEquals(Feedback(2, 2), guess(secret, Code(1, 2, 4, 3)))

        // 1 in place, 2 wrong positions, 1 not in secret
        assertEquals(Feedback(1, 2), guess(secret, Code(1, 3, 2, 5)))

        // 0 in place, 2 wrong positions, 2 not in secret
        assertEquals(Feedback(0, 2), guess(secret, Code(2, 1, 5, 6)))

        // 1 in place, 1 wrong position, 2 not in secret
        assertEquals(Feedback(1, 1), guess(secret, Code(1, 5, 6, 2)))

        // 3 in place, 0 wrong position, 1 not in secret
        assertEquals(Feedback(3, 0), guess(secret, Code(1, 2, 3, 5)))

        // Example from requirements: secret 3 2 5 1, guess 1 2 3 4 -> 1B 2W
        val exampleSecret = Code(3, 2, 5, 1)
        val exampleGuess = Code(1, 2, 3, 4)
        assertEquals(Feedback(1, 2), exampleGuess.evaluateAgainst(exampleSecret))
    }

    @Test
    fun `fromString parses valid formats`() {
        assertEquals(Feedback(1, 2), Feedback.fromString("1B 2W"))
        assertEquals(Feedback(0, 0), Feedback.fromString("0B 0W"))
        assertEquals(Feedback(4, 0), Feedback.fromString("4B0W"))
        assertEquals(Feedback(2, 1), Feedback.fromString("  2b   1w  "))
    }

    @Test
    fun `fromString rejects invalid formats`() {
        assertThrows<IllegalArgumentException> { Feedback.fromString("invalid") }
        assertThrows<IllegalArgumentException> { Feedback.fromString("3B 1W") }
        assertThrows<IllegalArgumentException> { Feedback.fromString("5B 0W") }
        assertThrows<IllegalArgumentException> { Feedback.fromString("1 2") }
    }

    private fun guess(secret: Code, guess: Code): Feedback = Feedback.evaluate(secret, guess)
}
