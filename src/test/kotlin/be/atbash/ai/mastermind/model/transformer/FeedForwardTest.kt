/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.transformer

import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import kotlin.random.Random

class FeedForwardTest {

    private val eps = 1e-3f

    @Test
    fun `forward pass output has expected dimensions`() {
        val seqLen = 3
        val embDim = 4
        val ffDim = 16
        val rng = Random(42)

        val input = FloatArray(seqLen * embDim) { rng.nextFloat() * 2f - 1f }
        val weights = FeedForward.Weights.create(embDim, ffDim, rng)

        val cache = FeedForward.forward(input, weights, seqLen, embDim, ffDim)

        assertEquals(seqLen * embDim, cache.output.size)
        assertEquals(seqLen * ffDim, cache.h1.size)
        assertEquals(seqLen * ffDim, cache.a1.size)
    }

    @Test
    fun `analytical gradients match numerical finite differences`() {
        val seqLen = 2
        val embDim = 3
        val ffDim = 6
        val rng = Random(777)

        val input = FloatArray(seqLen * embDim) { rng.nextFloat() * 2f - 1f }
        val weights = FeedForward.Weights.create(embDim, ffDim, rng)
        val dOut = FloatArray(seqLen * embDim) { rng.nextFloat() * 2f - 1f }

        // Forward
        val cache = FeedForward.forward(input, weights, seqLen, embDim, ffDim)

        // Analytical backward
        val grads = FeedForward.Gradients.create(embDim, ffDim)
        val dInputAnalytical = FeedForward.backward(
            dOut = dOut,
            cache = cache,
            weights = weights,
            grads = grads,
            seqLen = seqLen,
            embDim = embDim,
            ffDim = ffDim
        )

        // Scalar objective: L = sum(dOut * forward(x, ...).output)
        fun loss(
            curX: FloatArray = input,
            curW: FeedForward.Weights = weights
        ): Float {
            val out = FeedForward.forward(curX, curW, seqLen, embDim, ffDim).output
            var sum = 0f
            for (i in out.indices) sum += dOut[i] * out[i]
            return sum
        }

        // 1. Check dInput
        val dInputNumerical = FloatArray(input.size)
        for (i in input.indices) {
            val xPlus = input.copyOf().also { it[i] += eps }
            val xMinus = input.copyOf().also { it[i] -= eps }
            dInputNumerical[i] = (loss(curX = xPlus) - loss(curX = xMinus)) / (2f * eps)
        }
        assertArrayEquals(dInputNumerical, dInputAnalytical, 2e-3f, "dInput gradient check failed")

        // 2. Check w2
        val dW2Numerical = FloatArray(weights.w2.size)
        for (i in weights.w2.indices) {
            val wPlus = weights.w2.copyOf().also { it[i] += eps }
            val wMinus = weights.w2.copyOf().also { it[i] -= eps }
            val lPlus = loss(curW = weights.copy(w2 = wPlus))
            val lMinus = loss(curW = weights.copy(w2 = wMinus))
            dW2Numerical[i] = (lPlus - lMinus) / (2f * eps)
        }
        assertArrayEquals(dW2Numerical, grads.w2, 2e-3f, "w2 gradient check failed")

        // 3. Check b2
        val dB2Numerical = FloatArray(weights.b2.size)
        for (i in weights.b2.indices) {
            val bPlus = weights.b2.copyOf().also { it[i] += eps }
            val bMinus = weights.b2.copyOf().also { it[i] -= eps }
            val lPlus = loss(curW = weights.copy(b2 = bPlus))
            val lMinus = loss(curW = weights.copy(b2 = bMinus))
            dB2Numerical[i] = (lPlus - lMinus) / (2f * eps)
        }
        assertArrayEquals(dB2Numerical, grads.b2, 2e-3f, "b2 gradient check failed")

        // 4. Check w1
        val dW1Numerical = FloatArray(weights.w1.size)
        for (i in weights.w1.indices) {
            val wPlus = weights.w1.copyOf().also { it[i] += eps }
            val wMinus = weights.w1.copyOf().also { it[i] -= eps }
            val lPlus = loss(curW = weights.copy(w1 = wPlus))
            val lMinus = loss(curW = weights.copy(w1 = wMinus))
            dW1Numerical[i] = (lPlus - lMinus) / (2f * eps)
        }
        assertArrayEquals(dW1Numerical, grads.w1, 2e-3f, "w1 gradient check failed")

        // 5. Check b1
        val dB1Numerical = FloatArray(weights.b1.size)
        for (i in weights.b1.indices) {
            val bPlus = weights.b1.copyOf().also { it[i] += eps }
            val bMinus = weights.b1.copyOf().also { it[i] -= eps }
            val lPlus = loss(curW = weights.copy(b1 = bPlus))
            val lMinus = loss(curW = weights.copy(b1 = bMinus))
            dB1Numerical[i] = (lPlus - lMinus) / (2f * eps)
        }
        assertArrayEquals(dB1Numerical, grads.b1, 2e-3f, "b1 gradient check failed")
    }
}
