/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.transformer

import kotlin.math.sqrt

/**
 * Layer Normalization for 2D activations of shape (seqLen, embDim).
 *
 * Normalizes activations across the feature dimension independently for each sequence position:
 *   mean = 1/D * sum(x)
 *   var  = 1/D * sum((x - mean)^2)
 *   xHat = (x - mean) / sqrt(var + eps)
 *   out  = gamma * xHat + beta
 *
 * Provides analytical forward and backward passes.
 */
object LayerNorm {

    const val DEFAULT_EPSILON: Float = 1e-5f

    /**
     * Cache holding intermediate statistics required for the backward pass.
     */
    data class Cache(
        val output: FloatArray,
        val mean: FloatArray,
        val variance: FloatArray,
        val xHat: FloatArray
    )

    /**
     * Convenient forward pass allocating output and cache buffers.
     */
    fun forward(
        x: FloatArray,
        gamma: FloatArray,
        beta: FloatArray,
        seqLen: Int,
        d: Int,
        eps: Float = DEFAULT_EPSILON
    ): Cache {
        val out = FloatArray(seqLen * d)
        val mean = FloatArray(seqLen)
        val variance = FloatArray(seqLen)
        val xHat = FloatArray(seqLen * d)
        forward(x, gamma, beta, seqLen, d, out, mean, variance, xHat, eps)
        return Cache(output = out, mean = mean, variance = variance, xHat = xHat)
    }

    /**
     * Buffer-based forward pass without heap allocations.
     *
     * @param x Input tensor of shape (seqLen, d)
     * @param gamma Scale parameter of shape (d)
     * @param beta Shift parameter of shape (d)
     * @param seqLen Number of token positions
     * @param d Embedding dimension
     * @param out Output buffer of shape (seqLen, d)
     * @param mean Buffer of shape (seqLen)
     * @param variance Buffer of shape (seqLen)
     * @param xHat Buffer of shape (seqLen, d)
     * @param eps Numerical stability constant
     */
    fun forward(
        x: FloatArray,
        gamma: FloatArray,
        beta: FloatArray,
        seqLen: Int,
        d: Int,
        out: FloatArray,
        mean: FloatArray,
        variance: FloatArray,
        xHat: FloatArray,
        eps: Float = DEFAULT_EPSILON
    ) {
        val invD = 1.0f / d

        for (i in 0 until seqLen) {
            val offset = i * d

            // Compute row mean
            var m = 0.0f
            for (j in 0 until d) {
                m += x[offset + j]
            }
            m *= invD
            mean[i] = m

            // Compute row variance
            var v = 0.0f
            for (j in 0 until d) {
                val diff = x[offset + j] - m
                v += diff * diff
            }
            v *= invD
            variance[i] = v

            // Normalize and apply affine transformation
            val invStd = 1.0f / sqrt(v + eps)
            for (j in 0 until d) {
                val idx = offset + j
                val hat = (x[idx] - m) * invStd
                xHat[idx] = hat
                out[idx] = gamma[j] * hat + beta[j]
            }
        }
    }

    /**
     * Analytical backward pass computing gradients dX, dGamma, and dBeta.
     *
     * Note: [dGamma] and [dBeta] accumulate gradients (`+=`), allowing gradient accumulation
     * across sequences or layers, while [dX] is written directly.
     *
     * @param dOut Upstream incoming gradient dL/dOut of shape (seqLen, d)
     * @param xHat Normalized inputs from forward cache of shape (seqLen, d)
     * @param gamma Scale parameter of shape (d)
     * @param variance Variance from forward cache of shape (seqLen)
     * @param seqLen Number of tokens
     * @param d Embedding dimension
     * @param dX Output gradient buffer dL/dX of shape (seqLen, d)
     * @param dGamma Gradient accumulator for gamma of shape (d)
     * @param dBeta Gradient accumulator for beta of shape (d)
     * @param eps Numerical stability constant matching forward pass
     */
    fun backward(
        dOut: FloatArray,
        xHat: FloatArray,
        gamma: FloatArray,
        variance: FloatArray,
        seqLen: Int,
        d: Int,
        dX: FloatArray,
        dGamma: FloatArray,
        dBeta: FloatArray,
        eps: Float = DEFAULT_EPSILON
    ) {
        val invD = 1.0f / d

        for (i in 0 until seqLen) {
            val offset = i * d
            val invStd = 1.0f / sqrt(variance[i] + eps)

            // Step 1: Compute row-level projections of dOut * gamma
            var sumDxHat = 0.0f
            var sumDxHatXHat = 0.0f
            for (j in 0 until d) {
                val idx = offset + j
                val dxh = dOut[idx] * gamma[j]
                sumDxHat += dxh
                sumDxHatXHat += dxh * xHat[idx]
            }

            // Step 2: Compute input gradient dX
            for (j in 0 until d) {
                val idx = offset + j
                val dxh = dOut[idx] * gamma[j]
                dX[idx] = invStd * (dxh - (sumDxHat * invD) - (xHat[idx] * sumDxHatXHat * invD))
            }

            // Step 3: Accumulate parameter gradients dGamma and dBeta
            for (j in 0 until d) {
                val idx = offset + j
                dGamma[j] += dOut[idx] * xHat[idx]
                dBeta[j] += dOut[idx]
            }
        }
    }
}
