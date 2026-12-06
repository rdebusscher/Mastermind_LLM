/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.math

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Standard activation functions and their analytical derivatives for neural network forward
 * and backward passes.
 *
 * Implements:
 * - Softmax with numerical max-subtraction stabilization and row-wise processing.
 * - Softmax analytical Jacobian-vector derivative for backprop.
 * - GELU (Gaussian Error Linear Unit) via tanh approximation and exact derivative.
 * - ReLU (Rectified Linear Unit) for baseline comparisons.
 */
object Activations {

    // Precomputed constants for GELU approximation
    // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    private val SQRT_2_OVER_PI = sqrt(2.0 / Math.PI).toFloat()
    private const val GELU_COEFF = 0.044715f

    // ─── Softmax ─────────────────────────────────────────────────────────────

    /**
     * Computes numerically stable softmax over a 1D FloatArray.
     * Subtracts max(x) prior to exponentiation to prevent overflow.
     */
    fun softmax(x: FloatArray): FloatArray {
        val out = FloatArray(x.size)
        softmax(x, out, 0, x.size)
        return out
    }

    /**
     * In-place buffer computation of softmax on a slice of [x] into [out].
     */
    fun softmax(x: FloatArray, out: FloatArray, offset: Int = 0, length: Int = x.size) {
        var maxVal = Float.NEGATIVE_INFINITY
        for (i in 0 until length) {
            val v = x[offset + i]
            if (v > maxVal) maxVal = v
        }

        var sum = 0.0f
        for (i in 0 until length) {
            val expVal = exp((x[offset + i] - maxVal).toDouble()).toFloat()
            out[offset + i] = expVal
            sum += expVal
        }

        val invSum = if (sum > 0.0f) 1.0f / sum else 0.0f
        for (i in 0 until length) {
            out[offset + i] *= invSum
        }
    }

    /**
     * Computes row-wise softmax for an (M, N) matrix:
     * each row i of size [cols] is normalized independently.
     */
    fun softmaxRows(x: FloatArray, rows: Int, cols: Int): FloatArray {
        val out = FloatArray(rows * cols)
        softmaxRows(x, out, rows, cols)
        return out
    }

    /**
     * In-place buffer version of [softmaxRows].
     */
    fun softmaxRows(x: FloatArray, out: FloatArray, rows: Int, cols: Int) {
        for (i in 0 until rows) {
            softmax(x, out, i * cols, cols)
        }
    }

    /**
     * Analytical backward pass through row-wise softmax.
     *
     * Given upstream gradients [dOut] and the forward softmax output [softmaxOut]:
     *   dIn[i] = S[i] * (dOut[i] - sum_j(dOut[j] * S[j]))
     *
     * @param softmaxOut Output of the forward softmax pass S (size rows * cols).
     * @param dOut Upstream gradient dL/dS (size rows * cols).
     * @param dIn Output array to store dL/dX (size rows * cols).
     */
    fun softmaxBackward(
        softmaxOut: FloatArray,
        dOut: FloatArray,
        dIn: FloatArray,
        rows: Int,
        cols: Int
    ) {
        for (r in 0 until rows) {
            val offset = r * cols

            // Compute dot product: sum_j (dOut[j] * S[j]) for this row
            var dot = 0.0f
            for (c in 0 until cols) {
                val idx = offset + c
                dot += dOut[idx] * softmaxOut[idx]
            }

            // dIn[i] = S[i] * (dOut[i] - dot)
            for (c in 0 until cols) {
                val idx = offset + c
                dIn[idx] = softmaxOut[idx] * (dOut[idx] - dot)
            }
        }
    }

    // ─── GELU ────────────────────────────────────────────────────────────────

    /**
     * Computes scalar GELU activation:
     * GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
     */
    fun gelu(x: Float): Float {
        val x3 = x * x * x
        val inner = SQRT_2_OVER_PI * (x + GELU_COEFF * x3)
        val tanhInner = tanh(inner.toDouble()).toFloat()
        return 0.5f * x * (1.0f + tanhInner)
    }

    /**
     * Analytical first derivative of GELU(x).
     *
     * Let u = sqrt(2/pi) * (x + 0.044715 * x^3), t = tanh(u).
     * du/dx = sqrt(2/pi) * (1 + 3 * 0.044715 * x^2).
     * d/dx [GELU(x)] = 0.5 * (1 + t) + 0.5 * x * (1 - t^2) * du/dx
     */
    fun geluDerivative(x: Float): Float {
        val x2 = x * x
        val x3 = x2 * x
        val inner = SQRT_2_OVER_PI * (x + GELU_COEFF * x3)
        val t = tanh(inner.toDouble()).toFloat()
        val dt_dx = (1.0f - t * t) * SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_COEFF * x2)
        return 0.5f * (1.0f + t) + 0.5f * x * dt_dx
    }

    /**
     * Applies GELU element-wise across a FloatArray.
     */
    fun gelu(x: FloatArray): FloatArray {
        val out = FloatArray(x.size)
        gelu(x, out)
        return out
    }

    /**
     * In-place buffer version of element-wise GELU.
     */
    fun gelu(x: FloatArray, out: FloatArray) {
        for (i in x.indices) {
            out[i] = gelu(x[i])
        }
    }

    /**
     * Analytical backward pass through GELU:
     * dIn[i] = dOut[i] * geluDerivative(x[i])
     *
     * @param x The original input passed to the forward GELU call.
     * @param dOut Upstream incoming gradient dL/d(geluOut).
     * @param dIn Output gradient dL/dx.
     */
    fun geluBackward(x: FloatArray, dOut: FloatArray, dIn: FloatArray) {
        require(x.size == dOut.size && x.size == dIn.size) {
            "Arrays must have identical length: x=${x.size}, dOut=${dOut.size}, dIn=${dIn.size}"
        }
        for (i in x.indices) {
            dIn[i] = dOut[i] * geluDerivative(x[i])
        }
    }

    // ─── ReLU ────────────────────────────────────────────────────────────────

    fun relu(x: Float): Float = max(0.0f, x)

    fun relu(x: FloatArray): FloatArray {
        val out = FloatArray(x.size)
        relu(x, out)
        return out
    }

    fun relu(x: FloatArray, out: FloatArray) {
        for (i in x.indices) {
            out[i] = if (x[i] > 0.0f) x[i] else 0.0f
        }
    }

    fun reluBackward(x: FloatArray, dOut: FloatArray, dIn: FloatArray) {
        for (i in x.indices) {
            dIn[i] = if (x[i] > 0.0f) dOut[i] else 0.0f
        }
    }
}
