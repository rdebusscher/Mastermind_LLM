/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.transformer

import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import kotlin.math.abs
import kotlin.math.ln
import kotlin.random.Random

class TransformerTest {

    private val eps = 1e-3f

    private val testConfig = TransformerConfig(
        vocabSize = 8,
        contextLen = 10,
        embDim = 8,
        numHeads = 2,
        ffDim = 16,
        numLayers = 2
    )

    @Test
    fun `forward pass output shapes and probability normalization`() {
        val rng = Random(42)
        val weights = TransformerWeights.create(testConfig, rng)
        val tokens = intArrayOf(1, 3, 4, 5)

        val cache = Transformer.forward(tokens, weights, testConfig)

        assertEquals(tokens.size * testConfig.vocabSize, cache.logits.size)
        assertEquals(tokens.size * testConfig.vocabSize, cache.probs.size)
        assertEquals(testConfig.numLayers, cache.blockCaches.size)

        // Verify each row in probs sums to 1.0
        val v = testConfig.vocabSize
        for (i in tokens.indices) {
            var rowSum = 0f
            for (j in 0 until v) {
                rowSum += cache.probs[i * v + j]
            }
            assertEquals(1.0f, rowSum, 1e-5f, "Row $i probabilities must sum to 1.0")
        }
    }

    @Test
    fun `cross entropy loss edge cases and masking`() {
        val s = 2
        val v = 4
        val config = TransformerConfig(vocabSize = v, contextLen = 8, embDim = 4, numHeads = 2, ffDim = 8, numLayers = 1)

        // 1. Uniform distribution: P = 1/4 for all tokens -> Loss = -ln(0.25) ≈ 1.3863
        val uniformProbs = FloatArray(s * v) { 0.25f }
        val targets = intArrayOf(1, 2)
        val loss = Transformer.crossEntropyLoss(uniformProbs, targets, config)
        assertEquals(-ln(0.25).toFloat(), loss, 1e-4f)

        // 2. Ignore index excludes masked position
        val targetsWithIgnore = intArrayOf(1, -1)
        val lossIgnored = Transformer.crossEntropyLoss(uniformProbs, targetsWithIgnore, config, ignoreIndex = -1)
        assertEquals(-ln(0.25).toFloat(), lossIgnored, 1e-4f)
    }

    @Test
    fun `full transformer analytical backprop matches numerical finite differences`() {
        val rng = Random(999)
        val cfg = TransformerConfig(
            vocabSize = 6,
            contextLen = 6,
            embDim = 6,
            numHeads = 2,
            ffDim = 12,
            numLayers = 1 // 1 block for fast finite differences
        )

        val weights = TransformerWeights.create(cfg, rng)
        val tokens = intArrayOf(1, 2, 3)
        val targets = intArrayOf(2, 3, 4)

        // 1. Analytical backward pass
        val cache = Transformer.forward(tokens, weights, cfg)
        val grads = TransformerGradients.create(cfg)
        Transformer.backward(cache, targets, weights, grads, cfg)

        // 2. Loss evaluation function for finite differences
        fun evalLoss(w: TransformerWeights): Float {
            val forwardCache = Transformer.forward(tokens, w, cfg)
            return Transformer.crossEntropyLoss(forwardCache.probs, targets, cfg)
        }

        // Check headB gradients
        for (i in weights.headB.indices) {
            val bPlus = weights.headB.copyOf().also { it[i] += eps }
            val bMinus = weights.headB.copyOf().also { it[i] -= eps }
            val numGrad = (evalLoss(weights.copy(headB = bPlus)) - evalLoss(weights.copy(headB = bMinus))) / (2f * eps)
            assertEquals(numGrad, grads.headB[i], 3e-3f, "headB[$i] gradient check failed")
        }

        // Check headW gradients
        for (i in 0 until 5) {
            val wPlus = weights.headW.copyOf().also { it[i] += eps }
            val wMinus = weights.headW.copyOf().also { it[i] -= eps }
            val numGrad = (evalLoss(weights.copy(headW = wPlus)) - evalLoss(weights.copy(headW = wMinus))) / (2f * eps)
            assertEquals(numGrad, grads.headW[i], 3e-3f, "headW[$i] gradient check failed")
        }

        // Check final layer norm lnFGamma gradients
        for (i in weights.lnFGamma.indices) {
            val gPlus = weights.lnFGamma.copyOf().also { it[i] += eps }
            val gMinus = weights.lnFGamma.copyOf().also { it[i] -= eps }
            val numGrad = (evalLoss(weights.copy(lnFGamma = gPlus)) - evalLoss(weights.copy(lnFGamma = gMinus))) / (2f * eps)
            assertEquals(numGrad, grads.lnFGamma[i], 3e-3f, "lnFGamma[$i] gradient check failed")
        }

        // Check tokEmb gradients for tokens present in sequence
        for (tok in tokens) {
            for (d in 0 until 3) {
                val idx = tok * cfg.embDim + d
                val tPlus = weights.tokEmb.copyOf().also { it[idx] += eps }
                val tMinus = weights.tokEmb.copyOf().also { it[idx] -= eps }
                val numGrad = (evalLoss(weights.copy(tokEmb = tPlus)) - evalLoss(weights.copy(tokEmb = tMinus))) / (2f * eps)
                assertEquals(numGrad, grads.tokEmb[idx], 3e-3f, "tokEmb[$idx] gradient check failed")
            }
        }
    }
}
