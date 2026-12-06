/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.math

import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import kotlin.math.abs

class ActivationsTest {

    private val delta = 1e-4f
    private val eps = 1e-3f

    // ─── Softmax Tests ────────────────────────────────────────────────────────

    @Test
    fun `softmax sums to 1 and preserves relative order`() {
        val x = floatArrayOf(1f, 2f, 3f)
        val s = Activations.softmax(x)

        assertEquals(3, s.size)
        val sum = s.sum()
        assertEquals(1.0f, sum, delta)

        assertTrue(s[0] < s[1])
        assertTrue(s[1] < s[2])
        assertTrue(s.all { it in 0.0f..1.0f })
    }

    @Test
    fun `softmax is numerically stable with very large inputs`() {
        // Without max subtraction, exp(1000) would overflow to Infinity/NaN
        val x = floatArrayOf(1000f, 1001f, 1002f)
        val s = Activations.softmax(x)

        assertFalse(s.any { it.isNaN() || it.isInfinite() })
        assertEquals(1.0f, s.sum(), delta)

        // Exp differences between [1000, 1001, 1002] match [0, 1, 2]
        val normal = Activations.softmax(floatArrayOf(0f, 1f, 2f))
        assertArrayEquals(normal, s, delta)
    }

    @Test
    fun `softmaxRows normalizes each row independently`() {
        val mat = floatArrayOf(
            1f, 2f, 3f,
            10f, 20f, 30f
        )
        val s = Activations.softmaxRows(mat, 2, 3)

        val row1Sum = s[0] + s[1] + s[2]
        val row2Sum = s[3] + s[4] + s[5]

        assertEquals(1.0f, row1Sum, delta)
        assertEquals(1.0f, row2Sum, delta)
    }

    @Test
    fun `softmax analytical gradient matches numerical finite differences`() {
        val rows = 2
        val cols = 3
        val x = floatArrayOf(0.5f, -1.2f, 2.1f, -0.4f, 1.8f, 0.0f)
        val dOut = floatArrayOf(1.0f, -0.5f, 0.8f, -1.2f, 0.4f, 0.6f)

        val s = Activations.softmaxRows(x, rows, cols)
        val dInAnalytical = FloatArray(x.size)
        Activations.softmaxBackward(s, dOut, dInAnalytical, rows, cols)

        // Numerical gradient checking via central finite differences:
        // L(x) = sum_i dOut_i * softmax(x)_i
        val dInNumerical = FloatArray(x.size)
        for (i in x.indices) {
            val xPlus = x.copyOf()
            xPlus[i] += eps
            val sPlus = Activations.softmaxRows(xPlus, rows, cols)
            val lPlus = dot(dOut, sPlus)

            val xMinus = x.copyOf()
            xMinus[i] -= eps
            val sMinus = Activations.softmaxRows(xMinus, rows, cols)
            val lMinus = dot(dOut, sMinus)

            dInNumerical[i] = (lPlus - lMinus) / (2f * eps)
        }

        assertArrayEquals(dInNumerical, dInAnalytical, 1e-3f)
    }

    // ─── GELU Tests ──────────────────────────────────────────────────────────

    @Test
    fun `gelu values match known reference points`() {
        assertEquals(0.0f, Activations.gelu(0.0f), delta)

        // gelu(1.0) ≈ 0.8413
        assertEquals(0.8413f, Activations.gelu(1.0f), 1e-3f)

        // gelu(-1.0) ≈ -0.1587
        assertEquals(-0.1587f, Activations.gelu(-1.0f), 1e-3f)

        // gelu(3.0) ≈ 3.0 (identity for large positive x)
        assertEquals(2.996f, Activations.gelu(3.0f), 1e-2f)

        // gelu(-3.0) ≈ 0.0 (near zero for large negative x)
        assertEquals(-0.004f, Activations.gelu(-3.0f), 1e-2f)
    }

    @Test
    fun `gelu analytical derivative matches numerical finite differences`() {
        val testPoints = floatArrayOf(-3.0f, -1.5f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f)

        for (x in testPoints) {
            val analytical = Activations.geluDerivative(x)
            val numerical = (Activations.gelu(x + eps) - Activations.gelu(x - eps)) / (2f * eps)
            assertEquals(numerical, analytical, 1e-3f, "Failed GELU derivative check at x = $x")
        }
    }

    @Test
    fun `geluBackward vector matches numerical gradient`() {
        val x = floatArrayOf(-2.0f, -0.5f, 0.0f, 0.8f, 1.5f)
        val dOut = floatArrayOf(0.5f, -1.0f, 2.0f, 0.3f, -0.7f)

        val dInAnalytical = FloatArray(x.size)
        Activations.geluBackward(x, dOut, dInAnalytical)

        val dInNumerical = FloatArray(x.size)
        for (i in x.indices) {
            val lPlus = dOut[i] * Activations.gelu(x[i] + eps)
            val lMinus = dOut[i] * Activations.gelu(x[i] - eps)
            dInNumerical[i] = (lPlus - lMinus) / (2f * eps)
        }

        assertArrayEquals(dInNumerical, dInAnalytical, 1e-3f)
    }

    // ─── ReLU Tests ──────────────────────────────────────────────────────────

    @Test
    fun `relu forward and backward`() {
        val x = floatArrayOf(-2f, -0.1f, 0f, 0.5f, 3f)
        val r = Activations.relu(x)
        assertArrayEquals(floatArrayOf(0f, 0f, 0f, 0.5f, 3f), r, delta)

        val dOut = floatArrayOf(1f, 1f, 1f, 1f, 1f)
        val dIn = FloatArray(5)
        Activations.reluBackward(x, dOut, dIn)
        assertArrayEquals(floatArrayOf(0f, 0f, 0f, 1f, 1f), dIn, delta)
    }

    private fun dot(a: FloatArray, b: FloatArray): Float {
        var sum = 0f
        for (i in a.indices) sum += a[i] * b[i]
        return sum
    }
}
