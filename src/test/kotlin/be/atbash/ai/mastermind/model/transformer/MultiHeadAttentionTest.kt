/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.transformer

import be.atbash.ai.mastermind.model.math.Matrix
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import kotlin.random.Random

class MultiHeadAttentionTest {

    private val delta = 1e-4f
    private val eps = 1e-3f

    @Test
    fun `causal mask ensures attention strictly attends only to past and current tokens`() {
        val seqLen = 4
        val embDim = 8
        val numHeads = 2
        val rng = Random(42)

        val input = FloatArray(seqLen * embDim) { rng.nextFloat() * 2f - 1f }
        val weights = MultiHeadAttention.Weights.create(embDim, rng)

        val cache = MultiHeadAttention.forward(input, weights, seqLen, embDim, numHeads)

        assertEquals(seqLen * embDim, cache.output.size)

        // Verify attention weights causal properties
        for (h in 0 until numHeads) {
            val wBase = h * seqLen * seqLen
            for (i in 0 until seqLen) {
                var rowSum = 0f
                for (j in 0 until seqLen) {
                    val w = cache.attnWeights[wBase + i * seqLen + j]
                    if (j > i) {
                        assertEquals(0.0f, w, 1e-6f, "Future token attention at ($i, $j) must be 0")
                    } else {
                        assertTrue(w > 0.0f, "Past/current token attention at ($i, $j) must be > 0")
                        rowSum += w
                    }
                }
                assertEquals(1.0f, rowSum, 1e-5f, "Row $i attention weights must sum to 1")
            }
        }
    }

    @Test
    fun `analytical gradients match numerical finite differences`() {
        val seqLen = 3
        val embDim = 4
        val numHeads = 2
        val rng = Random(101)

        val input = FloatArray(seqLen * embDim) { rng.nextFloat() * 2f - 1f }
        val weights = MultiHeadAttention.Weights.create(embDim, rng)
        val dOut = FloatArray(seqLen * embDim) { rng.nextFloat() * 2f - 1f }

        // Forward
        val cache = MultiHeadAttention.forward(input, weights, seqLen, embDim, numHeads)

        // Analytical backward
        val grads = MultiHeadAttention.Gradients.create(embDim)
        val dInputAnalytical = MultiHeadAttention.backward(
            dOut = dOut,
            cache = cache,
            weights = weights,
            grads = grads,
            seqLen = seqLen,
            embDim = embDim,
            numHeads = numHeads
        )

        // Scalar objective: L = sum(dOut * forward(x, ...).output)
        fun loss(
            curX: FloatArray = input,
            curW: MultiHeadAttention.Weights = weights
        ): Float {
            val out = MultiHeadAttention.forward(curX, curW, seqLen, embDim, numHeads).output
            var sum = 0f
            for (i in out.indices) sum += dOut[i] * out[i]
            return sum
        }

        // 1. Verify dInput gradient
        val dInputNumerical = FloatArray(input.size)
        for (i in input.indices) {
            val xPlus = input.copyOf().also { it[i] += eps }
            val xMinus = input.copyOf().also { it[i] -= eps }
            dInputNumerical[i] = (loss(curX = xPlus) - loss(curX = xMinus)) / (2f * eps)
        }
        assertArrayEquals(dInputNumerical, dInputAnalytical, 2e-3f, "dInput gradient check failed")

        // 2. Verify bO gradient
        val dBoNumerical = FloatArray(weights.bO.size)
        for (j in weights.bO.indices) {
            val bPlus = weights.bO.copyOf().also { it[j] += eps }
            val bMinus = weights.bO.copyOf().also { it[j] -= eps }
            val lPlus = loss(curW = weights.copy(bO = bPlus))
            val lMinus = loss(curW = weights.copy(bO = bMinus))
            dBoNumerical[j] = (lPlus - lMinus) / (2f * eps)
        }
        assertArrayEquals(dBoNumerical, grads.bO, 2e-3f, "bO gradient check failed")

        // 3. Verify wO gradient
        val dWoNumerical = FloatArray(weights.wO.size)
        for (j in weights.wO.indices) {
            val wPlus = weights.wO.copyOf().also { it[j] += eps }
            val wMinus = weights.wO.copyOf().also { it[j] -= eps }
            val lPlus = loss(curW = weights.copy(wO = wPlus))
            val lMinus = loss(curW = weights.copy(wO = wMinus))
            dWoNumerical[j] = (lPlus - lMinus) / (2f * eps)
        }
        assertArrayEquals(dWoNumerical, grads.wO, 2e-3f, "wO gradient check failed")

        // 4. Verify bQ gradient
        val dBqNumerical = FloatArray(weights.bQ.size)
        for (j in weights.bQ.indices) {
            val bPlus = weights.bQ.copyOf().also { it[j] += eps }
            val bMinus = weights.bQ.copyOf().also { it[j] -= eps }
            val lPlus = loss(curW = weights.copy(bQ = bPlus))
            val lMinus = loss(curW = weights.copy(bQ = bMinus))
            dBqNumerical[j] = (lPlus - lMinus) / (2f * eps)
        }
        assertArrayEquals(dBqNumerical, grads.bQ, 2e-3f, "bQ gradient check failed")

        // 5. Verify wV gradient
        val dWvNumerical = FloatArray(weights.wV.size)
        for (j in weights.wV.indices) {
            val wPlus = weights.wV.copyOf().also { it[j] += eps }
            val wMinus = weights.wV.copyOf().also { it[j] -= eps }
            val lPlus = loss(curW = weights.copy(wV = wPlus))
            val lMinus = loss(curW = weights.copy(wV = wMinus))
            dWvNumerical[j] = (lPlus - lMinus) / (2f * eps)
        }
        assertArrayEquals(dWvNumerical, grads.wV, 2e-3f, "wV gradient check failed")
    }
}
