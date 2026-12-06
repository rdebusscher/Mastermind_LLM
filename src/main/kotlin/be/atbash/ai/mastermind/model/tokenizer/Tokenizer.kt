/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.tokenizer

import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.Feedback
import be.atbash.ai.mastermind.core.Turn

/**
 * Tokenizer translating between Mastermind domain entities (Code, Feedback, Turn),
 * raw string prompts, and integer token sequences for the Transformer LLM.
 */
object Tokenizer {

    const val VOCAB_SIZE: Int = 19
    const val PAD_ID: Int = 0
    const val BOS_ID: Int = 1
    const val EOS_ID: Int = 2

    val DIGIT_TOKEN_IDS: IntRange = 3..8

    fun digitToId(digit: Int): Int {
        require(digit in 1..6) { "Digit must be in 1..6, got $digit" }
        return 2 + digit
    }

    fun idToDigit(id: Int): Int {
        require(id in DIGIT_TOKEN_IDS) { "Token ID $id is not a digit token (expected 3..8)" }
        return id - 2
    }

    fun blackPinToId(count: Int): Int {
        require(count in 0..4) { "Black pin count must be in 0..4, got $count" }
        return 9 + count
    }

    fun idToBlackPin(id: Int): Int {
        require(id in 9..13) { "Token ID $id is not a black pin token (expected 9..13)" }
        return id - 9
    }

    fun whitePinToId(count: Int): Int {
        require(count in 0..4) { "White pin count must be in 0..4, got $count" }
        return 14 + count
    }

    fun idToWhitePin(id: Int): Int {
        require(id in 14..18) { "Token ID $id is not a white pin token (expected 14..18)" }
        return id - 14
    }

    fun isDigitToken(id: Int): Boolean = id in DIGIT_TOKEN_IDS

    /**
     * Converts a 4-digit [Code] into an array of 4 token IDs.
     */
    fun encodeGuess(code: Code): IntArray {
        return IntArray(Code.CODE_LENGTH) { i -> digitToId(code[i]) }
    }

    /**
     * Decodes 4 token IDs starting at [offset] into a [Code].
     */
    fun decodeGuess(tokenIds: IntArray, offset: Int = 0): Code {
        require(offset + Code.CODE_LENGTH <= tokenIds.size) {
            "Not enough tokens to decode guess: needed ${Code.CODE_LENGTH} from offset $offset, array size ${tokenIds.size}"
        }
        val digits = List(Code.CODE_LENGTH) { i -> idToDigit(tokenIds[offset + i]) }
        return Code(digits)
    }

    /**
     * Converts a [Feedback] object into 2 token IDs: [blackPinToken, whitePinToken].
     */
    fun encodeFeedback(feedback: Feedback): IntArray {
        return intArrayOf(
            blackPinToId(feedback.black),
            whitePinToId(feedback.white)
        )
    }

    /**
     * Decodes 2 token IDs starting at [offset] into a [Feedback].
     */
    fun decodeFeedback(tokenIds: IntArray, offset: Int = 0): Feedback {
        require(offset + 2 <= tokenIds.size) {
            "Not enough tokens to decode feedback: needed 2 from offset $offset, array size ${tokenIds.size}"
        }
        return Feedback(
            black = idToBlackPin(tokenIds[offset]),
            white = idToWhitePin(tokenIds[offset + 1])
        )
    }

    /**
     * Converts a [Turn] into 6 token IDs (4 digits + 2 feedback tokens).
     */
    fun encodeTurn(turn: Turn): IntArray {
        val g = encodeGuess(turn.guess)
        val f = encodeFeedback(turn.feedback)
        return g + f
    }

    /**
     * Encodes a sequence of turns into a complete game token sequence.
     *
     * Example: [BOS] 1 2 3 4 1B 1W 2 5 3 6 0B 2W [EOS]
     *
     * @param turns The list of turns played.
     * @param addBos Whether to prefix with [BOS].
     * @param addEosIfSolved Whether to append [EOS] if the last turn was solved.
     */
    fun encodeTurns(
        turns: List<Turn>,
        addBos: Boolean = true,
        addEosIfSolved: Boolean = true
    ): IntArray {
        val list = mutableListOf<Int>()
        if (addBos) list.add(BOS_ID)

        for (turn in turns) {
            for (id in encodeTurn(turn)) {
                list.add(id)
            }
        }

        if (addEosIfSolved && turns.lastOrNull()?.feedback?.isSolved == true) {
            list.add(EOS_ID)
        }

        return list.toIntArray()
    }

    /**
     * Parses a string of whitespace-separated tokens (e.g. "[BOS] 1 2 3 4 1B 1W [EOS]")
     * into an integer token ID array.
     */
    fun encode(text: String): IntArray {
        val tokens = text.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
        return IntArray(tokens.size) { i ->
            MastermindToken.fromText(tokens[i]).id
        }
    }

    /**
     * Decodes an array of token IDs into a space-separated readable string.
     */
    fun decode(tokenIds: IntArray): String {
        return tokenIds.joinToString(" ") { id ->
            MastermindToken.fromId(id).text
        }
    }

    /**
     * Right-pads [tokenIds] with [padId] up to [targetLength].
     */
    fun pad(tokenIds: IntArray, targetLength: Int, padId: Int = PAD_ID): IntArray {
        require(targetLength >= tokenIds.size) {
            "Target length ($targetLength) cannot be smaller than current length (${tokenIds.size})"
        }
        if (tokenIds.size == targetLength) return tokenIds
        val out = IntArray(targetLength) { padId }
        tokenIds.copyInto(out)
        return out
    }
}
