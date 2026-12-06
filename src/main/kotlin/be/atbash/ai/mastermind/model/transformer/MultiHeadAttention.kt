/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.transformer

import be.atbash.ai.mastermind.model.math.Activations
import be.atbash.ai.mastermind.model.math.Matrix
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Causal Multi-Head Self-Attention forward and analytical backward pass.
 *
 * Implements:
 * 1. Q, K, V linear projections with bias.
 * 2. Scaled dot-product attention with upper-triangular causal masking (-Infinity for j > i).
 * 3. Softmax attention weighting.
 * 4. Value aggregation across H heads.
 * 5. Output linear projection with bias.
 * 6. Analytical backward pass computing parameter gradients (wQ, bQ, wK, bK, wV, bV, wO, bO)
 *    and input gradients dX.
 */
object MultiHeadAttention {

    data class Weights(
        val wQ: FloatArray,
        val bQ: FloatArray,
        val wK: FloatArray,
        val bK: FloatArray,
        val wV: FloatArray,
        val bV: FloatArray,
        val wO: FloatArray,
        val bO: FloatArray
    ) {
        companion object {
            fun create(embDim: Int, random: Random = Random.Default): Weights {
                return Weights(
                    wQ = Matrix.xavierInit(embDim * embDim, embDim, embDim, random),
                    bQ = Matrix.zeros(embDim),
                    wK = Matrix.xavierInit(embDim * embDim, embDim, embDim, random),
                    bK = Matrix.zeros(embDim),
                    wV = Matrix.xavierInit(embDim * embDim, embDim, embDim, random),
                    bV = Matrix.zeros(embDim),
                    wO = Matrix.xavierInit(embDim * embDim, embDim, embDim, random),
                    bO = Matrix.zeros(embDim)
                )
            }
        }
    }

    data class Gradients(
        val wQ: FloatArray,
        val bQ: FloatArray,
        val wK: FloatArray,
        val bK: FloatArray,
        val wV: FloatArray,
        val bV: FloatArray,
        val wO: FloatArray,
        val bO: FloatArray
    ) {
        companion object {
            fun create(embDim: Int): Gradients {
                return Gradients(
                    wQ = Matrix.zeros(embDim * embDim),
                    bQ = Matrix.zeros(embDim),
                    wK = Matrix.zeros(embDim * embDim),
                    bK = Matrix.zeros(embDim),
                    wV = Matrix.zeros(embDim * embDim),
                    bV = Matrix.zeros(embDim),
                    wO = Matrix.zeros(embDim * embDim),
                    bO = Matrix.zeros(embDim)
                )
            }
        }

        fun zero() {
            wQ.fill(0f)
            bQ.fill(0f)
            wK.fill(0f)
            bK.fill(0f)
            wV.fill(0f)
            bV.fill(0f)
            wO.fill(0f)
            bO.fill(0f)
        }
    }

    data class Cache(
        val input: FloatArray,
        val q: FloatArray,
        val k: FloatArray,
        val v: FloatArray,
        val attnWeights: FloatArray,
        val attnVals: FloatArray,
        val output: FloatArray
    )

    /**
     * Forward pass through Causal Multi-Head Attention.
     *
     * @param input Input activations of shape (seqLen, embDim).
     * @param weights Projection parameters.
     * @param seqLen Sequence length S.
     * @param embDim Embedding dimension D.
     * @param numHeads Number of attention heads H (embDim must be divisible by numHeads).
     */
    fun forward(
        input: FloatArray,
        weights: Weights,
        seqLen: Int,
        embDim: Int,
        numHeads: Int
    ): Cache {
        require(embDim % numHeads == 0) {
            "embDim ($embDim) must be divisible by numHeads ($numHeads)"
        }
        val headDim = embDim / numHeads
        val scale = 1.0f / sqrt(headDim.toFloat())

        // 1. Compute Q, K, V projections: (S, D) x (D, D) + bias -> (S, D)
        val q = Matrix.matmul(input, weights.wQ, seqLen, embDim, embDim)
        Matrix.addBias(q, weights.bQ, seqLen, embDim)

        val k = Matrix.matmul(input, weights.wK, seqLen, embDim, embDim)
        Matrix.addBias(k, weights.bK, seqLen, embDim)

        val v = Matrix.matmul(input, weights.wV, seqLen, embDim, embDim)
        Matrix.addBias(v, weights.bV, seqLen, embDim)

        val attnWeights = FloatArray(numHeads * seqLen * seqLen)
        val attnVals = FloatArray(seqLen * embDim)

        // 2. Multi-Head Scaled Dot-Product Attention with causal upper-triangular masking
        for (h in 0 until numHeads) {
            val headOffset = h * headDim
            val scores = FloatArray(seqLen * seqLen)

            for (i in 0 until seqLen) {
                val qOffset = i * embDim + headOffset
                val rowOffset = i * seqLen

                for (j in 0 until seqLen) {
                    if (j > i) {
                        // Future tokens are strictly masked out
                        scores[rowOffset + j] = Float.NEGATIVE_INFINITY
                    } else {
                        val kOffset = j * embDim + headOffset
                        var dot = 0.0f
                        for (d in 0 until headDim) {
                            dot += q[qOffset + d] * k[kOffset + d]
                        }
                        scores[rowOffset + j] = dot * scale
                    }
                }
            }

            // Normalize scores to probabilities via softmax
            val headWeights = Activations.softmaxRows(scores, seqLen, seqLen)

            // Save head weights to cache
            val wBase = h * seqLen * seqLen
            for (idx in 0 until seqLen * seqLen) {
                attnWeights[wBase + idx] = headWeights[idx]
            }

            // Multiply weights by V: (S, S) x (S, headDim) -> (S, headDim)
            for (i in 0 until seqLen) {
                val rowOffset = i * seqLen
                val outOffset = i * embDim + headOffset

                for (d in 0 until headDim) {
                    var sum = 0.0f
                    for (j in 0..i) {
                        sum += headWeights[rowOffset + j] * v[j * embDim + headOffset + d]
                    }
                    attnVals[outOffset + d] = sum
                }
            }
        }

        // 3. Final linear projection: (S, D) x (D, D) + bias -> (S, D)
        val output = Matrix.matmul(attnVals, weights.wO, seqLen, embDim, embDim)
        Matrix.addBias(output, weights.bO, seqLen, embDim)

        return Cache(
            input = input,
            q = q,
            k = k,
            v = v,
            attnWeights = attnWeights,
            attnVals = attnVals,
            output = output
        )
    }

    /**
     * Analytical backward pass through Causal Multi-Head Attention.
     * Accumulates gradients into [grads] and returns input gradient dX.
     *
     * @param dOut Upstream incoming gradient dL/dOutput of shape (seqLen, embDim).
     * @param cache Intermediate activations from forward pass.
     * @param weights Forward parameters.
     * @param grads Accumulator for parameter gradients.
     * @param seqLen Sequence length S.
     * @param embDim Embedding dimension D.
     * @param numHeads Number of attention heads H.
     * @return Input gradient dL/dInput of shape (seqLen, embDim).
     */
    fun backward(
        dOut: FloatArray,
        cache: Cache,
        weights: Weights,
        grads: Gradients,
        seqLen: Int,
        embDim: Int,
        numHeads: Int
    ): FloatArray {
        val headDim = embDim / numHeads
        val scale = 1.0f / sqrt(headDim.toFloat())

        // 1. Gradients for output projection (wO, bO)
        Matrix.sumCols(dOut, grads.bO, seqLen, embDim)
        val dWo = Matrix.matmulTransA(cache.attnVals, dOut, seqLen, embDim, embDim)
        Matrix.addInPlace(grads.wO, dWo)

        // Gradient backpropagated into attnVals: dAttnVals = dOut @ wO.T
        val dAttnVals = Matrix.matmulTransB(dOut, weights.wO, seqLen, embDim, embDim)

        val dQ = FloatArray(seqLen * embDim)
        val dK = FloatArray(seqLen * embDim)
        val dV = FloatArray(seqLen * embDim)

        // 2. Gradients through scaled dot-product attention per head
        for (h in 0 until numHeads) {
            val headOffset = h * headDim
            val wBase = h * seqLen * seqLen
            val dWeights = FloatArray(seqLen * seqLen)

            // Step 2a: dL/dWeights and dL/dV
            for (i in 0 until seqLen) {
                val rowOffset = i * seqLen
                val outOffset = i * embDim + headOffset

                for (j in 0..i) {
                    val kOffset = j * embDim + headOffset
                    var dot = 0.0f
                    for (d in 0 until headDim) {
                        dot += dAttnVals[outOffset + d] * cache.v[kOffset + d]
                    }
                    dWeights[rowOffset + j] = dot
                }

                for (d in 0 until headDim) {
                    val dVal = dAttnVals[outOffset + d]
                    for (j in 0..i) {
                        dV[j * embDim + headOffset + d] += cache.attnWeights[wBase + rowOffset + j] * dVal
                    }
                }
            }

            // Step 2b: Backprop through Softmax: dScores = S * (dW - sum(dW * S)) * scale
            val dScores = FloatArray(seqLen * seqLen)
            for (i in 0 until seqLen) {
                val rowOffset = i * seqLen
                var dotSum = 0.0f
                for (j in 0..i) {
                    val w = cache.attnWeights[wBase + rowOffset + j]
                    dotSum += dWeights[rowOffset + j] * w
                }

                for (j in 0..i) {
                    val w = cache.attnWeights[wBase + rowOffset + j]
                    dScores[rowOffset + j] = w * (dWeights[rowOffset + j] - dotSum) * scale
                }
            }

            // Step 2c: Backprop from dScores to dQ and dK
            for (i in 0 until seqLen) {
                val rowOffset = i * seqLen
                val qOffset = i * embDim + headOffset

                for (j in 0..i) {
                    val sGrad = dScores[rowOffset + j]
                    val kOffset = j * embDim + headOffset

                    for (d in 0 until headDim) {
                        dQ[qOffset + d] += sGrad * cache.k[kOffset + d]
                        dK[kOffset + d] += sGrad * cache.q[qOffset + d]
                    }
                }
            }
        }

        // 3. Gradients for Q, K, V projection parameters (wQ, bQ, wK, bK, wV, bV)
        Matrix.sumCols(dQ, grads.bQ, seqLen, embDim)
        Matrix.addInPlace(grads.wQ, Matrix.matmulTransA(cache.input, dQ, seqLen, embDim, embDim))

        Matrix.sumCols(dK, grads.bK, seqLen, embDim)
        Matrix.addInPlace(grads.wK, Matrix.matmulTransA(cache.input, dK, seqLen, embDim, embDim))

        Matrix.sumCols(dV, grads.bV, seqLen, embDim)
        Matrix.addInPlace(grads.wV, Matrix.matmulTransA(cache.input, dV, seqLen, embDim, embDim))

        // 4. Backprop to input dX: dX = dQ @ wQ.T + dK @ wK.T + dV @ wV.T
        val dInput = Matrix.matmulTransB(dQ, weights.wQ, seqLen, embDim, embDim)
        Matrix.addInPlace(dInput, Matrix.matmulTransB(dK, weights.wK, seqLen, embDim, embDim))
        Matrix.addInPlace(dInput, Matrix.matmulTransB(dV, weights.wV, seqLen, embDim, embDim))

        return dInput
    }
}
