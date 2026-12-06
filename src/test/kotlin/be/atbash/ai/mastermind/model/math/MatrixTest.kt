/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.math

import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

class MatrixTest {

    private val delta = 1e-5f

    @Test
    fun `standard matmul square matrices`() {
        // A = [[1, 2], [3, 4]] (2x2)
        // B = [[5, 6], [7, 8]] (2x2)
        // Expected = [[19, 22], [43, 50]]
        val a = floatArrayOf(1f, 2f, 3f, 4f)
        val b = floatArrayOf(5f, 6f, 7f, 8f)

        val out = Matrix.matmul(a, b, 2, 2, 2)
        val expected = floatArrayOf(19f, 22f, 43f, 50f)

        assertArrayEquals(expected, out, delta)
    }

    @Test
    fun `standard matmul rectangular matrices`() {
        // A = [[1, 2, 3], [4, 5, 6]] (2x3)
        // B = [[7, 8], [9, 1], [2, 3]] (3x2)
        // Expected (2x2):
        // row 0: 1*7 + 2*9 + 3*2 = 7 + 18 + 6 = 31
        // row 0: 1*8 + 2*1 + 3*3 = 8 + 2 + 9 = 19
        // row 1: 4*7 + 5*9 + 6*2 = 28 + 45 + 12 = 85
        // row 1: 4*8 + 5*1 + 6*3 = 32 + 5 + 18 = 55
        val a = floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f)
        val b = floatArrayOf(7f, 8f, 9f, 1f, 2f, 3f)

        val out = Matrix.matmul(a, b, 2, 3, 2)
        val expected = floatArrayOf(31f, 19f, 85f, 55f)

        assertArrayEquals(expected, out, delta)
    }

    @Test
    fun `matmulTransB matches matmul with explicit transpose`() {
        // A is (3, 4), B is (2, 4)
        // A @ B.T is (3, 2)
        val rng = Random(42)
        val m = 3
        val k = 4
        val n = 2

        val a = FloatArray(m * k) { rng.nextFloat() }
        val b = FloatArray(n * k) { rng.nextFloat() }

        val bTransposed = Matrix.transpose(b, n, k) // (4, 2)
        val expected = Matrix.matmul(a, bTransposed, m, k, n)

        val actual = Matrix.matmulTransB(a, b, m, k, n)

        assertArrayEquals(expected, actual, delta)
    }

    @Test
    fun `matmulTransA matches matmul with explicit transpose`() {
        // A is (4, 3), B is (4, 2)
        // A.T @ B is (3, 2)
        val rng = Random(123)
        val k = 4
        val m = 3
        val n = 2

        val a = FloatArray(k * m) { rng.nextFloat() }
        val b = FloatArray(k * n) { rng.nextFloat() }

        val aTransposed = Matrix.transpose(a, k, m) // (3, 4)
        val expected = Matrix.matmul(aTransposed, b, m, k, n)

        val actual = Matrix.matmulTransA(a, b, k, m, n)

        assertArrayEquals(expected, actual, delta)
    }

    @Test
    fun `addBias adds 1D vector across rows`() {
        // mat: (2, 3)
        val mat = floatArrayOf(
            1f, 2f, 3f,
            4f, 5f, 6f
        )
        val bias = floatArrayOf(10f, 20f, 30f)

        Matrix.addBias(mat, bias, 2, 3)

        val expected = floatArrayOf(
            11f, 22f, 33f,
            14f, 25f, 36f
        )
        assertArrayEquals(expected, mat, delta)
    }

    @Test
    fun `addInPlace and scaleInPlace modify array as expected`() {
        val target = floatArrayOf(1f, 2f, 3f)
        val source = floatArrayOf(4f, 5f, 6f)

        Matrix.addInPlace(target, source)
        assertArrayEquals(floatArrayOf(5f, 7f, 9f), target, delta)

        Matrix.scaleInPlace(target, 2.0f)
        assertArrayEquals(floatArrayOf(10f, 14f, 18f), target, delta)
    }

    @Test
    fun `sumCols sums along matrix columns`() {
        // (3, 2)
        val mat = floatArrayOf(
            1f, 2f,
            3f, 4f,
            5f, 6f
        )
        val sums = Matrix.sumCols(mat, 3, 2)
        val expected = floatArrayOf(9f, 12f) // [1+3+5, 2+4+6]

        assertArrayEquals(expected, sums, delta)
    }

    @Test
    fun `transpose and double transpose identity`() {
        val mat = floatArrayOf(
            1f, 2f, 3f,
            4f, 5f, 6f
        )
        val t = Matrix.transpose(mat, 2, 3)
        assertEquals(6, t.size)
        // Expected (3, 2):
        // [1, 4]
        // [2, 5]
        // [3, 6]
        val expectedT = floatArrayOf(
            1f, 4f,
            2f, 5f,
            3f, 6f
        )
        assertArrayEquals(expectedT, t, delta)

        val tt = Matrix.transpose(t, 3, 2)
        assertArrayEquals(mat, tt, delta)
    }

    @Test
    fun `zeros and ones initialization`() {
        val z = Matrix.zeros(5)
        assertEquals(5, z.size)
        assertTrue(z.all { it == 0.0f })

        val o = Matrix.ones(4)
        assertEquals(4, o.size)
        assertTrue(o.all { it == 1.0f })
    }

    @Test
    fun `xavierInit generates weights within expected bounds`() {
        val fanIn = 32
        val fanOut = 64
        val limit = sqrt(6.0f / (fanIn + fanOut))
        val weights = Matrix.xavierInit(1000, fanIn, fanOut, Random(999))

        assertEquals(1000, weights.size)
        for (w in weights) {
            assertTrue(abs(w) <= limit, "Weight $w exceeds Xavier limit $limit")
        }

        // Check variance is reasonable (not all zeroes)
        val mean = weights.average()
        assertTrue(abs(mean) < 0.05, "Mean should be close to 0, was $mean")
    }

    @Test
    fun `dot product, l2Norm and gradient clipping`() {
        val a = floatArrayOf(1f, 2f, 3f)
        val b = floatArrayOf(4f, 5f, 6f)
        val dot = Matrix.dot(a, b)
        assertEquals(32.0f, dot, delta)

        val v = floatArrayOf(3f, 4f)
        val norm = Matrix.l2Norm(v)
        assertEquals(5.0f, norm, delta)

        // Clip norm of 5.0 to 2.5
        val originalNorm = Matrix.clipNormInPlace(v, 2.5f)
        assertEquals(5.0f, originalNorm, delta)
        assertEquals(2.5f, Matrix.l2Norm(v), delta)
        assertArrayEquals(floatArrayOf(1.5f, 2.0f), v, delta)
    }
}
