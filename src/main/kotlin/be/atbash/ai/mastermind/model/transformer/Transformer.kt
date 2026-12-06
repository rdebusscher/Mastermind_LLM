/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.transformer

import be.atbash.ai.mastermind.model.math.Activations
import be.atbash.ai.mastermind.model.math.Matrix
import kotlin.math.ln

/**
 * Pure Kotlin Decoder-Only Transformer (Scratch implementation).
 *
 * Architecture:
 *   Token Embeddings + Positional Embeddings
 *   -> N Transformer Blocks:
 *        LayerNorm -> Multi-Head Causal Attention -> Residual Addition
 *        -> LayerNorm -> Feed-Forward (MLP with GELU) -> Residual Addition
 *   -> Final LayerNorm
 *   -> LM Head Projection (embDim -> vocabSize)
 *   -> Softmax -> Logits & Probabilities
 *
 * Implements full forward pass, cross-entropy loss, and analytical backpropagation.
 */
object Transformer {

    /**
     * Intermediate activations saved during a Transformer block forward pass.
     */
    data class BlockCache(
        val input: FloatArray,
        val ln1Cache: LayerNorm.Cache,
        val attnCache: MultiHeadAttention.Cache,
        val x1: FloatArray,
        val ln2Cache: LayerNorm.Cache,
        val ffnCache: FeedForward.Cache,
        val output: FloatArray
    )

    /**
     * Complete activation cache preserved for the backward pass.
     */
    data class ForwardCache(
        val tokenIds: IntArray,
        val x0: FloatArray,
        val blockCaches: List<BlockCache>,
        val lnFCache: LayerNorm.Cache,
        val logits: FloatArray,
        val probs: FloatArray
    )

    /**
     * Executes the forward pass of the Transformer.
     *
     * @param tokenIds Sequence of integer token IDs (length <= contextLen).
     * @param weights Trainable model parameters.
     * @param config Model hyperparameters.
     * @return [ForwardCache] containing logits, probabilities, and all intermediate activations.
     */
    fun forward(
        tokenIds: IntArray,
        weights: TransformerWeights,
        config: TransformerConfig
    ): ForwardCache {
        val s = tokenIds.size
        require(s > 0) { "Token sequence cannot be empty." }
        require(s <= config.contextLen) {
            "Sequence length ($s) exceeds maximum context length (${config.contextLen})."
        }

        val d = config.embDim
        val v = config.vocabSize

        // 1. Embedding lookup: Token Embeddings + Positional Embeddings
        val x0 = FloatArray(s * d)
        for (i in 0 until s) {
            val tok = tokenIds[i]
            require(tok in 0 until v) { "Token ID $tok out of vocabulary bounds [0, $v)" }
            val tokOffset = tok * d
            val posOffset = i * d
            val xOffset = i * d
            for (j in 0 until d) {
                x0[xOffset + j] = weights.tokEmb[tokOffset + j] + weights.posEmb[posOffset + j]
            }
        }

        // 2. Transformer Blocks
        val blockCaches = ArrayList<BlockCache>(weights.blocks.size)
        var x = x0

        for (bIdx in weights.blocks.indices) {
            val bw = weights.blocks[bIdx]

            // Sub-layer 1: Pre-LN Causal Multi-Head Attention + Residual
            val ln1Cache = LayerNorm.forward(x, bw.ln1Gamma, bw.ln1Beta, s, d)
            val attnCache = MultiHeadAttention.forward(ln1Cache.output, bw.attn, s, d, config.numHeads)

            val x1 = FloatArray(s * d)
            for (i in x1.indices) {
                x1[i] = x[i] + attnCache.output[i]
            }

            // Sub-layer 2: Pre-LN Feed-Forward (MLP + GELU) + Residual
            val ln2Cache = LayerNorm.forward(x1, bw.ln2Gamma, bw.ln2Beta, s, d)
            val ffnCache = FeedForward.forward(ln2Cache.output, bw.ffn, s, d, config.ffDim)

            val blockOutput = FloatArray(s * d)
            for (i in blockOutput.indices) {
                blockOutput[i] = x1[i] + ffnCache.output[i]
            }

            blockCaches.add(
                BlockCache(
                    input = x,
                    ln1Cache = ln1Cache,
                    attnCache = attnCache,
                    x1 = x1,
                    ln2Cache = ln2Cache,
                    ffnCache = ffnCache,
                    output = blockOutput
                )
            )

            x = blockOutput
        }

        // 3. Final LayerNorm
        val lnFCache = LayerNorm.forward(x, weights.lnFGamma, weights.lnFBeta, s, d)

        // 4. LM Head Projection: (S, D) x (D, V) + b -> (S, V)
        val logits = Matrix.matmul(lnFCache.output, weights.headW, s, d, v)
        Matrix.addBias(logits, weights.headB, s, v)

        // 5. Vocabulary Probabilities via row-wise Softmax
        val probs = Activations.softmaxRows(logits, s, v)

        return ForwardCache(
            tokenIds = tokenIds,
            x0 = x0,
            blockCaches = blockCaches,
            lnFCache = lnFCache,
            logits = logits,
            probs = probs
        )
    }

    /**
     * Computes the mean cross-entropy loss over active target tokens:
     *   Loss = -1/N * sum_{i} ln(P(target_i) + eps)
     *
     * @param probs Softmax probabilities of shape (seqLen, vocabSize).
     * @param targets Array of target token IDs of length seqLen.
     * @param config Model hyperparameters.
     * @param ignoreIndex Token ID to mask out from loss computation (e.g. padding).
     * @return Mean cross-entropy loss (Float).
     */
    fun crossEntropyLoss(
        probs: FloatArray,
        targets: IntArray,
        config: TransformerConfig,
        ignoreIndex: Int = -1
    ): Float {
        val s = targets.size
        val v = config.vocabSize
        var totalLoss = 0.0
        var activeCount = 0

        for (i in 0 until s) {
            val target = targets[i]
            if (target != ignoreIndex) {
                require(target in 0 until v) { "Target token $target out of bounds [0, $v)" }
                val p = probs[i * v + target].toDouble()
                totalLoss -= ln(p + 1e-12)
                activeCount++
            }
        }

        return if (activeCount > 0) (totalLoss / activeCount).toFloat() else 0.0f
    }

    /**
     * Analytical backward pass through the full Transformer.
     * Accumulates gradients into [grads].
     *
     * @param cache Intermediate forward activations from [forward].
     * @param targets Target token IDs matching sequence length.
     * @param weights Trainable model parameters.
     * @param grads Gradient accumulator structure.
     * @param config Model hyperparameters.
     * @param ignoreIndex Token ID to ignore in loss backprop (e.g. padding).
     */
    fun backward(
        cache: ForwardCache,
        targets: IntArray,
        weights: TransformerWeights,
        grads: TransformerGradients,
        config: TransformerConfig,
        ignoreIndex: Int = -1
    ) {
        val s = cache.tokenIds.size
        val d = config.embDim
        val v = config.vocabSize

        // Count active non-ignored targets
        var activeCount = 0
        for (i in 0 until s) {
            if (targets[i] != ignoreIndex) activeCount++
        }
        if (activeCount == 0) return

        val invActive = 1.0f / activeCount

        // 1. Compute loss gradient with respect to logits:
        // dLogits = (probs - 1(y == j)) / activeCount
        val dLogits = FloatArray(s * v)
        for (i in 0 until s) {
            val target = targets[i]
            if (target != ignoreIndex) {
                val rowOffset = i * v
                for (j in 0 until v) {
                    dLogits[rowOffset + j] = cache.probs[rowOffset + j] * invActive
                }
                dLogits[rowOffset + target] -= invActive
            }
        }

        // 2. Gradients for LM Head (headW, headB)
        Matrix.sumCols(dLogits, grads.headB, s, v)
        Matrix.addInPlace(grads.headW, Matrix.matmulTransA(cache.lnFCache.output, dLogits, s, d, v))

        // Backprop through LM Head: dLnFOut = dLogits @ headW.T (S, D)
        var dX = Matrix.matmulTransB(dLogits, weights.headW, s, v, d)

        // 3. Final LayerNorm backward
        val lastBlockOut = if (cache.blockCaches.isNotEmpty()) {
            cache.blockCaches.last().output
        } else {
            cache.x0
        }

        val dXPostLN = FloatArray(s * d)
        LayerNorm.backward(
            dOut = dX,
            xHat = cache.lnFCache.xHat,
            gamma = weights.lnFGamma,
            variance = cache.lnFCache.variance,
            seqLen = s,
            d = d,
            dX = dXPostLN,
            dGamma = grads.lnFGamma,
            dBeta = grads.lnFBeta
        )
        dX = dXPostLN

        // 4. Backward through Transformer Blocks in reverse order
        for (bIdx in weights.blocks.indices.reversed()) {
            val bw = weights.blocks[bIdx]
            val bg = grads.blocks[bIdx]
            val bc = cache.blockCaches[bIdx]

            // Residual 2: output = x1 + ffn.output
            // Gradient dX splits into dX1 (residual branch) and dFFNOut (feedforward branch)
            val dX1 = dX.copyOf()
            val dFFNOut = dX

            // FFN backward
            val dLn2Out = FeedForward.backward(dFFNOut, bc.ffnCache, bw.ffn, bg.ffn, s, d, config.ffDim)

            // LayerNorm 2 backward: dLn2Out -> dLn2In
            val dLn2In = FloatArray(s * d)
            LayerNorm.backward(
                dOut = dLn2Out,
                xHat = bc.ln2Cache.xHat,
                gamma = bw.ln2Gamma,
                variance = bc.ln2Cache.variance,
                seqLen = s,
                d = d,
                dX = dLn2In,
                dGamma = bg.ln2Gamma,
                dBeta = bg.ln2Beta
            )
            Matrix.addInPlace(dX1, dLn2In)

            // Residual 1: x1 = input + attn.output
            // Gradient dX1 splits into dInput (residual branch) and dAttnOut (attention branch)
            val dInput = dX1.copyOf()
            val dAttnOut = dX1

            // Attention backward
            val dLn1Out = MultiHeadAttention.backward(dAttnOut, bc.attnCache, bw.attn, bg.attn, s, d, config.numHeads)

            // LayerNorm 1 backward: dLn1Out -> dLn1In
            val dLn1In = FloatArray(s * d)
            LayerNorm.backward(
                dOut = dLn1Out,
                xHat = bc.ln1Cache.xHat,
                gamma = bw.ln1Gamma,
                variance = bc.ln1Cache.variance,
                seqLen = s,
                d = d,
                dX = dLn1In,
                dGamma = bg.ln1Gamma,
                dBeta = bg.ln1Beta
            )
            Matrix.addInPlace(dInput, dLn1In)

            dX = dInput
        }

        // 5. Embedding Gradients: Accumulate dX into tokEmb and posEmb
        for (i in 0 until s) {
            val tok = cache.tokenIds[i]
            val tokOffset = tok * d
            val posOffset = i * d
            val xOffset = i * d
            for (j in 0 until d) {
                val grad = dX[xOffset + j]
                grads.tokEmb[tokOffset + j] += grad
                grads.posEmb[posOffset + j] += grad
            }
        }
    }
}
