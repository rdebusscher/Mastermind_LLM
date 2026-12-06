/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.transformer

/**
 * Hyperparameters defining the Decoder-Only Transformer architecture.
 *
 * @property vocabSize Number of unique tokens in vocabulary (19 for Mastermind).
 * @property contextLen Maximum sequence length (64 tokens, sufficient for up to 10 turns).
 * @property embDim Embedding dimension D (default 32).
 * @property numHeads Number of attention heads H (must divide embDim, default 4).
 * @property ffDim Intermediate dimension in FeedForward network (default 128 = 4 * embDim).
 * @property numLayers Number of stacked Transformer blocks (default 2).
 */
data class TransformerConfig(
    val vocabSize: Int = DEFAULT_VOCAB_SIZE,
    val contextLen: Int = DEFAULT_CONTEXT_LEN,
    val embDim: Int = DEFAULT_EMB_DIM,
    val numHeads: Int = DEFAULT_NUM_HEADS,
    val ffDim: Int = DEFAULT_FF_DIM,
    val numLayers: Int = DEFAULT_NUM_LAYERS
) {
    init {
        require(vocabSize > 0) { "vocabSize must be positive" }
        require(contextLen > 0) { "contextLen must be positive" }
        require(embDim > 0) { "embDim must be positive" }
        require(numHeads > 0) { "numHeads must be positive" }
        require(embDim % numHeads == 0) { "embDim ($embDim) must be divisible by numHeads ($numHeads)" }
        require(ffDim > 0) { "ffDim must be positive" }
        require(numLayers > 0) { "numLayers must be positive" }
    }

    val headDim: Int
        get() = embDim / numHeads

    companion object {
        const val DEFAULT_VOCAB_SIZE = 19
        const val DEFAULT_CONTEXT_LEN = 64
        const val DEFAULT_EMB_DIM = 32
        const val DEFAULT_NUM_HEADS = 4
        const val DEFAULT_FF_DIM = 128
        const val DEFAULT_NUM_LAYERS = 2
    }
}
