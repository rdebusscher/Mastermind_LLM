/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.transformer

import be.atbash.ai.mastermind.model.math.Matrix
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import kotlin.math.abs
import kotlin.random.Random

class LayerNormTest {

    private val delta = 1e-4f
    private val eps = 1e-3f

    @Test
    fun `forward pass produces zero mean and unit variance for each row`() {
        val seqLen = 3
        val d = 4
        val rng = Random(42)

        val x = FloatArray(seqLen * d) { rng.nextFloat() * 10f - 5f }
        val gamma = Matrix.ones(d)
        val beta = Matrix.zeros(d)

        val cache = LayerNorm.forward(x, gamma, beta, seqLen, d)

        // For gamma=1, beta=0, output equals xHat
        assertArrayEquals(cache.xHat, cache.output, delta)

        // Verify row mean ≈ 0 and row variance ≈ 1
        for (i in 0 until seqLen) {
            var sum = 0f
            var sumSq = 0f
            for (j in 0 until d) {
                val v = cache.xHat[i * d + j]
                sum += v
                sumSq += v * v
            }
            val mean = sum / d
            val variance = sumSq / d

            assertEquals(0.0f, mean, 1e-4f, "Row $i mean should be 0")
            assertEquals(1.0f, variance, 1e-3f, "Row $i variance should be 1")
        }
    }

    @Test
    fun `forward pass applies gamma scale and beta shift`() {
        val seqLen = 2
        val d = 3
        val x = floatArrayOf(
            1f, 2f, 3f,
            4f, 5f, 6f
        )
        val gamma = floatArrayOf(2f, 0.5f, -1f)
        val beta = floatArrayOf(0.1f, 0.2f, 0.3f)

        val cache = LayerNorm.forward(x, gamma, beta, seqLen, d)

        for (i in 0 until seqLen) {
            for (j in 0 until d) {
                val expected = gamma[j] * cache.xHat[i * d + j] + beta[j]
                assertEquals(expected, cache.output[i * d + j], delta)
            }
        }
    }

    @Test
    fun `analytical gradients dX, dGamma, dBeta match numerical finite differences`() {
        val seqLen = 2
        val d = 3
        val rng = Random(123)

        val x = FloatArray(seqLen * d) { rng.nextFloat() * 4f - 2f }
        val gamma = FloatArray(d) { rng.nextFloat() * 2f + 0.5f }
        val beta = FloatArray(d) { rng.nextFloat() * 0.5f }
        val dOut = FloatArray(seqLen * d) { rng.nextFloat() * 2f - 1f }

        // Forward pass
        val cache = LayerNorm.forward(x, gamma, beta, seqLen, d)

        // Analytical backward pass
        val dXAnalytical = FloatArray(seqLen * d)
        val dGammaAnalytical = FloatArray(d)
        val dBetaAnalytical = FloatArray(d)
        LayerNorm.backward(
            dOut = dOut,
            xHat = cache.xHat,
            gamma = gamma,
            variance = cache.variance,
            seqLen = seqLen,
            d = d,
            dX = dXAnalytical,
            dGamma = dGammaAnalytical,
            dBeta = dBetaAnalytical
        )

        // Objective function L = sum(dOut * forward(x, gamma, beta).output)
        fun loss(curX: FloatArray, curGamma: FloatArray, curBeta: FloatArray): Float {
            val out = LayerNorm.forward(curX, curGamma, curBeta, seqLen, d).output
            var sum = 0f
            for (i in out.indices) sum += dOut[i] * out[i]
            return sum
        }

        // 1. Check dX
        val dXNumerical = FloatArray(seqLen * d)
        for (i in x.indices) {
            val xPlus = x.copyOf().also { it[i] += eps }
            val xMinus = x.copyOf().also { it[i] -= eps }
            dXNumerical[i] = (loss(xPlus, gamma, beta) - loss(xMinus, gamma, beta)) / (2f * eps)
        }
        assertArrayEquals(dXNumerical, dXAnalytical, 1e-3f, "dX gradient check failed")

        // 2. Check dGamma
        val dGammaNumerical = FloatArray(d)
        for (j in gamma.indices) {
            val gPlus = gamma.copyOf().also { it[j] += eps }
            val gMinus = gamma.copyOf().also { it[j] -= eps }
            dGammaNumerical[j] = (loss(x, gPlus, beta) - loss(x, gMinus, beta)) / (2f * eps)
        }
        assertArrayEquals(dGammaNumerical, dGammaAnalytical, 1e-3f, "dGamma gradient check failed")

        // 3. Check dBeta
        val dBetaNumerical = FloatArray(d)
        for (j in beta.indices) {
            val bPlus = beta.copyOf().also { it[j] += eps }
            val bMinus = beta.copyOf().also { it[j] -= eps }
            dBetaNumerical[j] = (loss(x, gamma, bPlus) - loss(x, gamma, bMinus)) / (2f * eps)
        }
        assertArrayEquals(dBetaNumerical, dBetaAnalytical, 1e-3f, "dBeta gradient check failed")
    }
}
