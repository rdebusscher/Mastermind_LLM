/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.tokenizer

import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.Feedback
import be.atbash.ai.mastermind.core.Turn
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows

class TokenizerTest {

    @Test
    fun `vocabulary size is 19 and covers all token types`() {
        assertEquals(19, MastermindToken.VOCAB_SIZE)
        assertEquals(19, Tokenizer.VOCAB_SIZE)

        for (id in 0 until 19) {
            val token = MastermindToken.fromId(id)
            assertEquals(id, token.id)
            val byText = MastermindToken.fromText(token.text)
            assertEquals(token, byText)
        }
    }

    @Test
    fun `digit encoding and decoding roundtrip`() {
        for (digit in 1..6) {
            val id = Tokenizer.digitToId(digit)
            assertTrue(Tokenizer.isDigitToken(id))
            assertEquals(digit, Tokenizer.idToDigit(id))
            assertEquals(digit.toString(), MastermindToken.fromId(id).text)
        }
    }

    @Test
    fun `black and white pin encoding and decoding roundtrip`() {
        for (black in 0..4) {
            val id = Tokenizer.blackPinToId(black)
            assertEquals(black, Tokenizer.idToBlackPin(id))
            assertEquals("${black}B", MastermindToken.fromId(id).text)
        }

        for (white in 0..4) {
            val id = Tokenizer.whitePinToId(white)
            assertEquals(white, Tokenizer.idToWhitePin(id))
            assertEquals("${white}W", MastermindToken.fromId(id).text)
        }
    }

    @Test
    fun `code guess encoding and decoding roundtrip`() {
        val code1 = Code(1, 2, 3, 4)
        val tokens1 = Tokenizer.encodeGuess(code1)
        assertArrayEquals(intArrayOf(3, 4, 5, 6), tokens1)
        assertEquals(code1, Tokenizer.decodeGuess(tokens1))

        val code2 = Code(6, 5, 4, 3)
        val tokens2 = Tokenizer.encodeGuess(code2)
        assertArrayEquals(intArrayOf(8, 7, 6, 5), tokens2)
        assertEquals(code2, Tokenizer.decodeGuess(tokens2))
    }

    @Test
    fun `feedback encoding and decoding roundtrip`() {
        val fb1 = Feedback(1, 2)
        val tokens1 = Tokenizer.encodeFeedback(fb1)
        assertArrayEquals(intArrayOf(10, 16), tokens1) // 1B=10, 2W=16
        assertEquals(fb1, Tokenizer.decodeFeedback(tokens1))

        val fb2 = Feedback(4, 0)
        val tokens2 = Tokenizer.encodeFeedback(fb2)
        assertArrayEquals(intArrayOf(13, 14), tokens2) // 4B=13, 0W=14
        assertEquals(fb2, Tokenizer.decodeFeedback(tokens2))
    }

    @Test
    fun `turn and full turns sequence encoding`() {
        val turn1 = Turn(round = 1, guess = Code(1, 2, 3, 4), feedback = Feedback(1, 1))
        val turn2 = Turn(round = 2, guess = Code(3, 2, 5, 1), feedback = Feedback(4, 0))

        val encodedSeq = Tokenizer.encodeTurns(listOf(turn1, turn2))

        // Length: 1 [BOS] + 6 (turn 1) + 6 (turn 2) + 1 [EOS] = 14 tokens
        assertEquals(14, encodedSeq.size)
        assertEquals(Tokenizer.BOS_ID, encodedSeq.first())
        assertEquals(Tokenizer.EOS_ID, encodedSeq.last())

        // Decode string
        val decodedStr = Tokenizer.decode(encodedSeq)
        assertEquals("[BOS] 1 2 3 4 1B 1W 3 2 5 1 4B 0W [EOS]", decodedStr)
    }

    @Test
    fun `text encode and decode string roundtrip`() {
        val prompt = "[BOS] 1 2 3 4 1B 1W 2 5 3 6 0B 2W"
        val tokenIds = Tokenizer.encode(prompt)
        val reconstructed = Tokenizer.decode(tokenIds)

        assertEquals(prompt, reconstructed)
        assertEquals(1 + 6 + 6, tokenIds.size)
    }

    @Test
    fun `pad helper extends array with PAD tokens`() {
        val original = intArrayOf(1, 3, 4, 5)
        val padded = Tokenizer.pad(original, 8)

        assertEquals(8, padded.size)
        assertArrayEquals(intArrayOf(1, 3, 4, 5, 0, 0, 0, 0), padded)

        // Pad to same length returns original
        assertSame(original, Tokenizer.pad(original, 4))
    }

    @Test
    fun `invalid token parsing throws descriptive exceptions`() {
        assertThrows<IllegalArgumentException> {
            Tokenizer.encode("[BOS] 1 2 7 4") // digit 7 invalid
        }
        assertThrows<IllegalArgumentException> {
            Tokenizer.encode("INVALID_TOKEN")
        }
        assertThrows<IllegalArgumentException> {
            Tokenizer.idToDigit(0) // PAD is not a digit
        }
        assertThrows<IllegalArgumentException> {
            Tokenizer.idToBlackPin(15) // 15 is white pin, not black
        }
    }
}
