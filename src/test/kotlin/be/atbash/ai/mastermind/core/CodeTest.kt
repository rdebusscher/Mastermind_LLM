/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.core

import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows
import kotlin.random.Random

class CodeTest {

    @Test
    fun `valid code creation with 4 distinct digits between 1 and 6`() {
        val code1 = Code(1, 2, 3, 4)
        assertEquals(listOf(1, 2, 3, 4), code1.digits)
        assertEquals("1 2 3 4", code1.toString())
        assertEquals("1234", code1.toCompactString())

        val code2 = Code(listOf(6, 5, 4, 3))
        assertEquals(listOf(6, 5, 4, 3), code2.digits)
        assertEquals(6, code2[0])
        assertEquals(5, code2[1])
        assertEquals(4, code2[2])
        assertEquals(3, code2[3])

        assertTrue(code2.contains(5))
        assertFalse(code2.contains(1))
    }

    @Test
    fun `creation fails if digit count is not 4`() {
        val exceptionShort = assertThrows<IllegalArgumentException> {
            Code(1, 2, 3)
        }
        assertTrue(exceptionShort.message!!.contains("must contain exactly 4 digits"))

        val exceptionLong = assertThrows<IllegalArgumentException> {
            Code(listOf(1, 2, 3, 4, 5))
        }
        assertTrue(exceptionLong.message!!.contains("must contain exactly 4 digits"))
    }

    @Test
    fun `creation fails if any digit is outside 1 to 6`() {
        val exceptionZero = assertThrows<IllegalArgumentException> {
            Code(0, 2, 3, 4)
        }
        assertTrue(exceptionZero.message!!.contains("between 1 and 6"))

        val exceptionSeven = assertThrows<IllegalArgumentException> {
            Code(1, 7, 3, 4)
        }
        assertTrue(exceptionSeven.message!!.contains("between 1 and 6"))

        val exceptionNegative = assertThrows<IllegalArgumentException> {
            Code(-1, 2, 3, 4)
        }
        assertTrue(exceptionNegative.message!!.contains("between 1 and 6"))
    }

    @Test
    fun `creation fails if duplicate digits exist`() {
        val exceptionDup = assertThrows<IllegalArgumentException> {
            Code(1, 1, 2, 3)
        }
        assertTrue(exceptionDup.message!!.contains("must be distinct"))

        assertThrows<IllegalArgumentException> {
            Code(3, 4, 5, 3)
        }
    }

    @Test
    fun `fromString parses space-separated string`() {
        val code = Code.fromString("3 2 5 1")
        assertEquals(Code(3, 2, 5, 1), code)

        val codeWithExtraSpaces = Code.fromString("  6   1   4   2  ")
        assertEquals(Code(6, 1, 4, 2), codeWithExtraSpaces)
    }

    @Test
    fun `fromString parses compact string`() {
        val code = Code.fromString("3251")
        assertEquals(Code(3, 2, 5, 1), code)
    }

    @Test
    fun `fromString fails on invalid format or non-digit characters`() {
        assertThrows<IllegalArgumentException> {
            Code.fromString("1 2 a 4")
        }
        assertThrows<IllegalArgumentException> {
            Code.fromString("1284") // digit 8 out of range
        }
        assertThrows<IllegalArgumentException> {
            Code.fromString("1123") // duplicates
        }
    }

    @Test
    fun `allPossibleCodes returns exactly 360 distinct valid codes`() {
        val allCodes = Code.ALL_POSSIBLE_CODES
        assertEquals(360, allCodes.size)

        // All should be distinct
        val distinctCodes = allCodes.toSet()
        assertEquals(360, distinctCodes.size)

        // Every code must be valid
        for (code in allCodes) {
            assertTrue(Code.isValid(code.digits))
        }
    }

    @Test
    fun `random generates valid code`() {
        val rng = Random(42)
        for (i in 1..50) {
            val randomCode = Code.random(rng)
            assertTrue(Code.isValid(randomCode.digits))
            assertEquals(4, randomCode.digits.toSet().size)
        }
    }

    @Test
    fun `isValid helper correctly checks validity without throwing`() {
        assertTrue(Code.isValid(listOf(1, 2, 3, 4)))
        assertTrue(Code.isValid(listOf(6, 5, 2, 1)))

        assertFalse(Code.isValid(listOf(1, 2, 3)))
        assertFalse(Code.isValid(listOf(1, 2, 3, 4, 5)))
        assertFalse(Code.isValid(listOf(1, 1, 2, 3)))
        assertFalse(Code.isValid(listOf(0, 1, 2, 3)))
        assertFalse(Code.isValid(listOf(1, 2, 3, 7)))
    }

    @Test
    fun `iterable and equality work as expected`() {
        val code = Code(1, 3, 5, 6)
        val iterated = mutableListOf<Int>()
        for (d in code) {
            iterated.add(d)
        }
        assertEquals(listOf(1, 3, 5, 6), iterated)

        val code2 = Code(1, 3, 5, 6)
        val code3 = Code(6, 5, 3, 1)
        assertEquals(code, code2)
        assertEquals(code.hashCode(), code2.hashCode())
        assertNotEquals(code, code3)
    }
}
