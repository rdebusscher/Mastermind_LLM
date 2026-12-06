/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.generator

import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.Feedback
import be.atbash.ai.mastermind.core.GameState
import be.atbash.ai.mastermind.core.Turn
import be.atbash.ai.mastermind.model.serialization.ModelCheckpoint
import be.atbash.ai.mastermind.model.serialization.ModelSerializer
import be.atbash.ai.mastermind.model.tokenizer.Tokenizer
import be.atbash.ai.mastermind.model.transformer.Transformer
import be.atbash.ai.mastermind.model.transformer.TransformerConfig
import be.atbash.ai.mastermind.model.transformer.TransformerWeights
import java.io.File
import kotlin.math.exp
import kotlin.random.Random

/**
 * Detailed prediction information for a single digit slot in an autoregressive guess.
 *
 * @property slotIndex 0-based index of the digit slot in the guess (0 to 3).
 * @property chosenDigit The selected digit (1 to 6).
 * @property chosenTokenId The corresponding token ID (3 to 8).
 * @property probabilities Probability distribution over all 19 vocabulary tokens.
 *                         Only valid, unchosen digit tokens have non-zero probabilities.
 * @property promptTokens The array of token IDs passed as input to the Transformer for this slot.
 */
data class SlotPrediction(
    val slotIndex: Int,
    val chosenDigit: Int,
    val chosenTokenId: Int,
    val probabilities: FloatArray,
    val promptTokens: IntArray
) {
    /**
     * Probability of each digit 1..6 (index 0 corresponds to digit 1).
     */
    val digitProbabilities: FloatArray
        get() = FloatArray(6) { i -> probabilities[Tokenizer.digitToId(i + 1)] }
}

/**
 * Complete details for an autoregressively generated Mastermind guess.
 *
 * @property guess The resulting 4-digit distinct [Code].
 * @property slots The step-by-step predictions for each of the 4 slots.
 */
data class GuessPrediction(
    val guess: Code,
    val slots: List<SlotPrediction>
)

/**
 * Autoregressive LLM player for Mastermind with Validity Masking.
 *
 * Given previous turn history, the player prompts the scratch Transformer and predicts
 * the next 4 distinct digits slot by slot.
 *
 * Validity Masking:
 * - Slot 1: Non-digit tokens masked out.
 * - Slot 2: Non-digit tokens and digit 1 masked out.
 * - Slot 3: Non-digit tokens and digits {1, 2} masked out.
 * - Slot 4: Non-digit tokens and digits {1, 2, 3} masked out.
 *
 * Guarantees that every generated guess consists of 4 distinct digits from {1, 2, 3, 4, 5, 6}.
 *
 * @property config Model hyperparameters.
 * @property weights Trainable model parameters.
 * @property temperature Sampling temperature (<= 0.0 for greedy argmax, > 0.0 for temperature sampling).
 * @property random PRNG for stochastic sampling when temperature > 0.
 */
class MastermindLlmPlayer(
    val config: TransformerConfig,
    val weights: TransformerWeights,
    val temperature: Float = 0.0f,
    val random: Random = Random.Default
) {
    constructor(checkpoint: ModelCheckpoint, temperature: Float = 0.0f, random: Random = Random.Default) :
        this(checkpoint.config, checkpoint.weights, temperature, random)

    companion object {
        /**
         * Loads a [MastermindLlmPlayer] from a JSON checkpoint file.
         */
        fun fromFile(file: File, temperature: Float = 0.0f, random: Random = Random.Default): MastermindLlmPlayer {
            val checkpoint = ModelSerializer.fromJson(file.readText())
            return MastermindLlmPlayer(checkpoint, temperature, random)
        }

        /**
         * Loads a [MastermindLlmPlayer] from a JSON file path.
         */
        fun fromFile(filePath: String, temperature: Float = 0.0f, random: Random = Random.Default): MastermindLlmPlayer {
            return fromFile(File(filePath), temperature, random)
        }

        /**
         * Loads a [MastermindLlmPlayer] from a JSON string.
         */
        fun fromJson(json: String, temperature: Float = 0.0f, random: Random = Random.Default): MastermindLlmPlayer {
            val checkpoint = ModelSerializer.fromJson(json)
            return MastermindLlmPlayer(checkpoint, temperature, random)
        }
    }

    /**
     * Autoregressively generates the next 4-digit guess for the given [history] of turns.
     * Guarantees that the resulting [Code] has 4 distinct digits from {1, 2, 3, 4, 5, 6}.
     */
    fun predictNextGuess(history: List<Turn>): Code {
        return predictNextGuessWithDetails(history).guess
    }

    /**
     * Convenience method to predict next guess given a [GameState].
     */
    fun predictNextGuess(gameState: GameState): Code {
        return predictNextGuess(gameState.turns)
    }

    /**
     * Autoregressively generates the next 4-digit guess with full inspection details for each slot.
     */
    fun predictNextGuessWithDetails(history: List<Turn>): GuessPrediction {
        check(history.lastOrNull()?.feedback?.isSolved != true) {
            "Cannot generate next guess for an already solved game."
        }

        // Encode turn history with [BOS], omitting [EOS]
        val initialTokens = Tokenizer.encodeTurns(history, addBos = true, addEosIfSolved = false)
        val currentTokens = initialTokens.toMutableList()
        val chosenDigits = mutableSetOf<Int>()
        val slotPredictions = ArrayList<SlotPrediction>(Code.CODE_LENGTH)

        for (slotIndex in 0 until Code.CODE_LENGTH) {
            // Ensure sequence does not exceed context window
            ensureWithinContext(currentTokens, config.contextLen)

            val promptArray = currentTokens.toIntArray()
            val forwardCache = Transformer.forward(promptArray, weights, config)

            val lastOffset = (promptArray.size - 1) * config.vocabSize
            val logits = FloatArray(config.vocabSize) { j -> forwardCache.logits[lastOffset + j] }

            // Validity Masking: only allow digit tokens (3..8) whose digits are not yet chosen
            val validTokenIds = (3..8).filter { tokenId ->
                val digit = Tokenizer.idToDigit(tokenId)
                digit !in chosenDigits
            }

            check(validTokenIds.isNotEmpty()) {
                "Validity masking error: no valid digits remain for slot $slotIndex"
            }

            // Compute normalized probabilities over valid tokens
            val probs = computeMaskedProbabilities(logits, validTokenIds, temperature)

            // Select token (greedy or temperature sampling)
            val selectedTokenId = selectToken(probs, validTokenIds, temperature, random)
            val selectedDigit = Tokenizer.idToDigit(selectedTokenId)

            chosenDigits.add(selectedDigit)
            slotPredictions.add(
                SlotPrediction(
                    slotIndex = slotIndex,
                    chosenDigit = selectedDigit,
                    chosenTokenId = selectedTokenId,
                    probabilities = probs,
                    promptTokens = promptArray
                )
            )

            currentTokens.add(selectedTokenId)
        }

        val guess = Code(slotPredictions.map { it.chosenDigit })
        return GuessPrediction(guess = guess, slots = slotPredictions)
    }

    /**
     * Plays a complete game against [secret] up to [maxTurns] turns.
     *
     * @param secret The secret code to guess.
     * @param maxTurns Maximum turns allowed (default 10).
     * @return [GameState] tracking all played turns and final win/loss status.
     */
    fun play(secret: Code, maxTurns: Int = 10): GameState {
        var state = GameState(secret = secret, maxTurns = maxTurns)
        while (!state.isGameOver) {
            val guess = predictNextGuess(state.turns)
            val feedback = Feedback.evaluate(secret, guess)
            state = state.recordTurn(guess, feedback)
        }
        return state
    }

    /**
     * Truncates earlier turns if token length meets or exceeds the context window.
     */
    private fun ensureWithinContext(tokens: MutableList<Int>, maxLen: Int) {
        while (tokens.size >= maxLen) {
            // Drop the oldest turn (6 tokens) after [BOS]
            if (tokens.size > 7 && tokens[0] == Tokenizer.BOS_ID) {
                repeat(6) {
                    if (tokens.size > 1) tokens.removeAt(1)
                }
            } else {
                tokens.removeAt(0)
            }
        }
    }

    /**
     * Computes the masked probability distribution over the vocabulary.
     * All tokens not in [validTokenIds] have probability 0.0.
     */
    fun computeMaskedProbabilities(
        logits: FloatArray,
        validTokenIds: List<Int>,
        temp: Float
    ): FloatArray {
        val probs = FloatArray(logits.size)
        if (validTokenIds.isEmpty()) return probs

        val effectiveTemp = if (temp > 0.0f) temp else 1.0f

        // Max logit among valid tokens for numerical stability
        var maxLogit = Float.NEGATIVE_INFINITY
        for (id in validTokenIds) {
            val scaled = logits[id] / effectiveTemp
            if (scaled > maxLogit) {
                maxLogit = scaled
            }
        }

        var sumExp = 0.0
        for (id in validTokenIds) {
            val scaled = logits[id] / effectiveTemp
            val expVal = exp((scaled - maxLogit).toDouble())
            probs[id] = expVal.toFloat()
            sumExp += expVal
        }

        if (sumExp > 0.0) {
            for (id in validTokenIds) {
                probs[id] = (probs[id] / sumExp).toFloat()
            }
        } else {
            val uniform = 1.0f / validTokenIds.size
            for (id in validTokenIds) {
                probs[id] = uniform
            }
        }

        return probs
    }

    /**
     * Selects a token ID from [validTokenIds] based on [probs] and [temp].
     */
    fun selectToken(
        probs: FloatArray,
        validTokenIds: List<Int>,
        temp: Float,
        rng: Random
    ): Int {
        if (temp <= 0.0f) {
            // Greedy: choose valid token with highest probability
            return validTokenIds.maxByOrNull { probs[it] } ?: validTokenIds.first()
        }

        // Stochastic sampling from categorical distribution
        val r = rng.nextFloat()
        var cumulative = 0.0f
        for (id in validTokenIds) {
            cumulative += probs[id]
            if (r <= cumulative) {
                return id
            }
        }
        return validTokenIds.last()
    }
}
