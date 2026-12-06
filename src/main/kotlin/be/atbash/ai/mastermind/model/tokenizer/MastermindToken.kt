/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.tokenizer

enum class MastermindTokenType {
    SPECIAL,
    DIGIT,
    BLACK_PIN,
    WHITE_PIN
}

/**
 * Enumeration of all 19 tokens in the Mastermind LLM vocabulary.
 *
 * Vocabulary Layout:
 * - 0: [PAD]
 * - 1: [BOS]
 * - 2: [EOS]
 * - 3..8: Digits 1..6
 * - 9..13: Black Pins 0B..4B
 * - 14..18: White Pins 0W..4W
 */
enum class MastermindToken(
    val id: Int,
    val text: String,
    val type: MastermindTokenType
) {
    PAD(0, "[PAD]", MastermindTokenType.SPECIAL),
    BOS(1, "[BOS]", MastermindTokenType.SPECIAL),
    EOS(2, "[EOS]", MastermindTokenType.SPECIAL),

    DIGIT_1(3, "1", MastermindTokenType.DIGIT),
    DIGIT_2(4, "2", MastermindTokenType.DIGIT),
    DIGIT_3(5, "3", MastermindTokenType.DIGIT),
    DIGIT_4(6, "4", MastermindTokenType.DIGIT),
    DIGIT_5(7, "5", MastermindTokenType.DIGIT),
    DIGIT_6(8, "6", MastermindTokenType.DIGIT),

    BLACK_0(9, "0B", MastermindTokenType.BLACK_PIN),
    BLACK_1(10, "1B", MastermindTokenType.BLACK_PIN),
    BLACK_2(11, "2B", MastermindTokenType.BLACK_PIN),
    BLACK_3(12, "3B", MastermindTokenType.BLACK_PIN),
    BLACK_4(13, "4B", MastermindTokenType.BLACK_PIN),

    WHITE_0(14, "0W", MastermindTokenType.WHITE_PIN),
    WHITE_1(15, "1W", MastermindTokenType.WHITE_PIN),
    WHITE_2(16, "2W", MastermindTokenType.WHITE_PIN),
    WHITE_3(17, "3W", MastermindTokenType.WHITE_PIN),
    WHITE_4(18, "4W", MastermindTokenType.WHITE_PIN);

    companion object {
        const val VOCAB_SIZE: Int = 19

        private val ID_MAP: Map<Int, MastermindToken> = entries.associateBy { it.id }
        private val TEXT_MAP: Map<String, MastermindToken> = entries.associateBy { it.text.uppercase() }

        fun fromId(id: Int): MastermindToken =
            ID_MAP[id] ?: throw IllegalArgumentException("Invalid token ID: $id. Expected [0, ${VOCAB_SIZE - 1}].")

        fun fromText(text: String): MastermindToken =
            TEXT_MAP[text.uppercase()] ?: throw IllegalArgumentException("Unknown token string: '$text'")

        fun fromDigit(digit: Int): MastermindToken {
            require(digit in 1..6) { "Game digit must be between 1 and 6, got $digit" }
            return fromId(2 + digit)
        }

        fun fromBlackPin(count: Int): MastermindToken {
            require(count in 0..4) { "Black pin count must be between 0 and 4, got $count" }
            return fromId(9 + count)
        }

        fun fromWhitePin(count: Int): MastermindToken {
            require(count in 0..4) { "White pin count must be between 0 and 4, got $count" }
            return fromId(14 + count)
        }
    }
}
