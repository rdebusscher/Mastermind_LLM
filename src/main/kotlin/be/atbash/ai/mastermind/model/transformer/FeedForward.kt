/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.transformer

import be.atbash.ai.mastermind.model.math.Activations
import be.atbash.ai.mastermind.model.math.Matrix
import kotlin.random.Random

/**
 * Two-layer position-wise Feed-Forward Network (MLP) with GELU non-linearity.
 *
 * Architecture:
 *   h1 = x @ W1 + b1          (expands embDim -> ffDim)
 *   a1 = GELU(h1)             (non-linear activation)
 *   out = a1 @ W2 + b2        (projects ffDim -> embDim)
 *
 * Implements analytical forward and backward passes.
 */
object FeedForward {

    data class Weights(
        val w1: FloatArray, // (embDim, ffDim)
        val b1: FloatArray, // (ffDim)
        val w2: FloatArray, // (ffDim, embDim)
        val b2: FloatArray  // (embDim)
    ) {
        companion object {
            fun create(embDim: Int, ffDim: Int, random: Random = Random.Default): Weights {
                return Weights(
                    w1 = Matrix.xavierInit(embDim * ffDim, embDim, ffDim, random),
                    b1 = Matrix.zeros(ffDim),
                    w2 = Matrix.xavierInit(ffDim * embDim, ffDim, embDim, random),
                    b2 = Matrix.zeros(embDim)
                )
            }
        }
    }

    data class Gradients(
        val w1: FloatArray,
        val b1: FloatArray,
        val w2: FloatArray,
        val b2: FloatArray
    ) {
        companion object {
            fun create(embDim: Int, ffDim: Int): Gradients {
                return Gradients(
                    w1 = Matrix.zeros(embDim * ffDim),
                    b1 = Matrix.zeros(ffDim),
                    w2 = Matrix.zeros(ffDim * embDim),
                    b2 = Matrix.zeros(embDim)
                )
            }
        }

        fun zero() {
            w1.fill(0f)
            b1.fill(0f)
            w2.fill(0f)
            b2.fill(0f)
        }
    }

    data class Cache(
        val input: FloatArray,
        val h1: FloatArray,
        val a1: FloatArray,
        val output: FloatArray
    )

    /**
     * Forward pass through the Feed-Forward network.
     *
     * @param input Input tensor of shape (seqLen, embDim).
     * @param weights Network parameters.
     * @param seqLen Sequence length S.
     * @param embDim Embedding dimension D.
     * @param ffDim Intermediate dimension F.
     */
    fun forward(
        input: FloatArray,
        weights: Weights,
        seqLen: Int,
        embDim: Int,
        ffDim: Int
    ): Cache {
        // 1. First linear layer: (S, D) x (D, F) + b1 -> (S, F)
        val h1 = Matrix.matmul(input, weights.w1, seqLen, embDim, ffDim)
        Matrix.addBias(h1, weights.b1, seqLen, ffDim)

        // 2. GELU non-linear activation: (S, F)
        val a1 = Activations.gelu(h1)

        // 3. Second linear layer: (S, F) x (F, D) + b2 -> (S, D)
        val output = Matrix.matmul(a1, weights.w2, seqLen, ffDim, embDim)
        Matrix.addBias(output, weights.b2, seqLen, embDim)

        return Cache(
            input = input,
            h1 = h1,
            a1 = a1,
            output = output
        )
    }

    /**
     * Analytical backward pass through the Feed-Forward network.
     * Accumulates gradients into [grads] and returns input gradient dX.
     *
     * @param dOut Upstream incoming gradient dL/dOutput of shape (seqLen, embDim).
     * @param cache Intermediate forward activations.
     * @param weights Forward parameters.
     * @param grads Gradient accumulator for w1, b1, w2, b2.
     * @param seqLen Sequence length S.
     * @param embDim Embedding dimension D.
     * @param ffDim Intermediate dimension F.
     * @return Input gradient dL/dInput of shape (seqLen, embDim).
     */
    fun backward(
        dOut: FloatArray,
        cache: Cache,
        weights: Weights,
        grads: Gradients,
        seqLen: Int,
        embDim: Int,
        ffDim: Int
    ): FloatArray {
        // 1. Gradients for second linear layer (w2, b2)
        Matrix.sumCols(dOut, grads.b2, seqLen, embDim)
        val dW2 = Matrix.matmulTransA(cache.a1, dOut, seqLen, ffDim, embDim)
        Matrix.addInPlace(grads.w2, dW2)

        // Backprop through second linear layer: da1 = dOut @ w2.T (S, F)
        val da1 = Matrix.matmulTransB(dOut, weights.w2, seqLen, embDim, ffDim)

        // 2. Backprop through GELU activation: dh1 = da1 * GELU'(h1) (S, F)
        val dh1 = FloatArray(seqLen * ffDim)
        Activations.geluBackward(cache.h1, da1, dh1)

        // 3. Gradients for first linear layer (w1, b1)
        Matrix.sumCols(dh1, grads.b1, seqLen, ffDim)
        val dW1 = Matrix.matmulTransA(cache.input, dh1, seqLen, embDim, ffDim)
        Matrix.addInPlace(grads.w1, dW1)

        // 4. Backprop to input: dX = dh1 @ w1.T (S, D)
        return Matrix.matmulTransB(dh1, weights.w1, seqLen, ffDim, embDim)
    }
}
