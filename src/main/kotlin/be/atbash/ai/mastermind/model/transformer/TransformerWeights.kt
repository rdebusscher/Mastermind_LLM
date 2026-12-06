/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.transformer

import be.atbash.ai.mastermind.model.math.Matrix
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Weights and biases for a single Transformer block.
 */
data class BlockWeights(
    val ln1Gamma: FloatArray,
    val ln1Beta: FloatArray,
    val attn: MultiHeadAttention.Weights,
    val ln2Gamma: FloatArray,
    val ln2Beta: FloatArray,
    val ffn: FeedForward.Weights
) {
    companion object {
        fun create(config: TransformerConfig, random: Random = Random.Default): BlockWeights {
            val d = config.embDim
            val f = config.ffDim
            return BlockWeights(
                ln1Gamma = Matrix.ones(d),
                ln1Beta = Matrix.zeros(d),
                attn = MultiHeadAttention.Weights.create(d, random),
                ln2Gamma = Matrix.ones(d),
                ln2Beta = Matrix.zeros(d),
                ffn = FeedForward.Weights.create(d, f, random)
            )
        }
    }

    fun allParameterArrays(): List<FloatArray> = listOf(
        ln1Gamma, ln1Beta,
        attn.wQ, attn.bQ, attn.wK, attn.bK, attn.wV, attn.bV, attn.wO, attn.bO,
        ln2Gamma, ln2Beta,
        ffn.w1, ffn.b1, ffn.w2, ffn.b2
    )

    /**
     * Weight-decay eligibility flags aligned 1:1 with [allParameterArrays].
     * True for 2D projection matrices, false for 1D LayerNorm scales and biases.
     */
    fun parameterDecayFlags(): List<Boolean> = listOf(
        false, false,
        true, false, true, false, true, false, true, false,
        false, false,
        true, false, true, false
    )
}

/**
 * Gradient buffers for a single Transformer block.
 */
data class BlockGradients(
    val ln1Gamma: FloatArray,
    val ln1Beta: FloatArray,
    val attn: MultiHeadAttention.Gradients,
    val ln2Gamma: FloatArray,
    val ln2Beta: FloatArray,
    val ffn: FeedForward.Gradients
) {
    companion object {
        fun create(config: TransformerConfig): BlockGradients {
            val d = config.embDim
            val f = config.ffDim
            return BlockGradients(
                ln1Gamma = Matrix.zeros(d),
                ln1Beta = Matrix.zeros(d),
                attn = MultiHeadAttention.Gradients.create(d),
                ln2Gamma = Matrix.zeros(d),
                ln2Beta = Matrix.zeros(d),
                ffn = FeedForward.Gradients.create(d, f)
            )
        }
    }

    fun zero() {
        ln1Gamma.fill(0f)
        ln1Beta.fill(0f)
        attn.zero()
        ln2Gamma.fill(0f)
        ln2Beta.fill(0f)
        ffn.zero()
    }

    fun addInPlace(other: BlockGradients) {
        Matrix.addInPlace(ln1Gamma, other.ln1Gamma)
        Matrix.addInPlace(ln1Beta, other.ln1Beta)
        Matrix.addInPlace(attn.wQ, other.attn.wQ)
        Matrix.addInPlace(attn.bQ, other.attn.bQ)
        Matrix.addInPlace(attn.wK, other.attn.wK)
        Matrix.addInPlace(attn.bK, other.attn.bK)
        Matrix.addInPlace(attn.wV, other.attn.wV)
        Matrix.addInPlace(attn.bV, other.attn.bV)
        Matrix.addInPlace(attn.wO, other.attn.wO)
        Matrix.addInPlace(attn.bO, other.attn.bO)
        Matrix.addInPlace(ln2Gamma, other.ln2Gamma)
        Matrix.addInPlace(ln2Beta, other.ln2Beta)
        Matrix.addInPlace(ffn.w1, other.ffn.w1)
        Matrix.addInPlace(ffn.b1, other.ffn.b1)
        Matrix.addInPlace(ffn.w2, other.ffn.w2)
        Matrix.addInPlace(ffn.b2, other.ffn.b2)
    }

    fun allGradientArrays(): List<FloatArray> = listOf(
        ln1Gamma, ln1Beta,
        attn.wQ, attn.bQ, attn.wK, attn.bK, attn.wV, attn.bV, attn.wO, attn.bO,
        ln2Gamma, ln2Beta,
        ffn.w1, ffn.b1, ffn.w2, ffn.b2
    )
}

/**
 * Complete set of trainable weights for the Decoder-Only Transformer.
 */
data class TransformerWeights(
    val tokEmb: FloatArray,
    val posEmb: FloatArray,
    val blocks: List<BlockWeights>,
    val lnFGamma: FloatArray,
    val lnFBeta: FloatArray,
    val headW: FloatArray,
    val headB: FloatArray
) {
    companion object {
        fun create(config: TransformerConfig, random: Random = Random.Default): TransformerWeights {
            val v = config.vocabSize
            val d = config.embDim
            val maxLen = config.contextLen

            val tokEmb = Matrix.xavierInit(v * d, v, d, random)
            val posEmb = Matrix.xavierInit(maxLen * d, maxLen, d, random)

            val blocks = (0 until config.numLayers).map {
                BlockWeights.create(config, random)
            }

            val lnFGamma = Matrix.ones(d)
            val lnFBeta = Matrix.zeros(d)

            val headW = Matrix.xavierInit(d * v, d, v, random)
            val headB = Matrix.zeros(v)

            return TransformerWeights(
                tokEmb = tokEmb,
                posEmb = posEmb,
                blocks = blocks,
                lnFGamma = lnFGamma,
                lnFBeta = lnFBeta,
                headW = headW,
                headB = headB
            )
        }
    }

    /**
     * Total number of trainable scalar parameters in the model.
     */
    val totalParameterCount: Int
        get() = allParameterArrays().sumOf { it.size }

    fun allParameterArrays(): List<FloatArray> {
        val list = mutableListOf<FloatArray>()
        list.add(tokEmb)
        list.add(posEmb)
        for (b in blocks) {
            list.addAll(b.allParameterArrays())
        }
        list.add(lnFGamma)
        list.add(lnFBeta)
        list.add(headW)
        list.add(headB)
        return list
    }

    /**
     * Weight-decay eligibility flags aligned 1:1 with [allParameterArrays].
     * Excludes 1D LayerNorm parameters and bias vectors from decoupled weight decay.
     */
    fun parameterDecayFlags(): List<Boolean> {
        val flags = mutableListOf<Boolean>()
        flags.add(true) // tokEmb
        flags.add(true) // posEmb
        for (b in blocks) {
            flags.addAll(b.parameterDecayFlags())
        }
        flags.add(false) // lnFGamma
        flags.add(false) // lnFBeta
        flags.add(true)  // headW
        flags.add(false) // headB
        return flags
    }
}

/**
 * Pre-allocated gradient buffers matching all parameters in [TransformerWeights].
 */
data class TransformerGradients(
    val tokEmb: FloatArray,
    val posEmb: FloatArray,
    val blocks: List<BlockGradients>,
    val lnFGamma: FloatArray,
    val lnFBeta: FloatArray,
    val headW: FloatArray,
    val headB: FloatArray
) {
    companion object {
        fun create(config: TransformerConfig): TransformerGradients {
            val v = config.vocabSize
            val d = config.embDim
            val maxLen = config.contextLen

            val tokEmb = Matrix.zeros(v * d)
            val posEmb = Matrix.zeros(maxLen * d)
            val blocks = (0 until config.numLayers).map { BlockGradients.create(config) }
            val lnFGamma = Matrix.zeros(d)
            val lnFBeta = Matrix.zeros(d)
            val headW = Matrix.zeros(d * v)
            val headB = Matrix.zeros(v)

            return TransformerGradients(
                tokEmb = tokEmb,
                posEmb = posEmb,
                blocks = blocks,
                lnFGamma = lnFGamma,
                lnFBeta = lnFBeta,
                headW = headW,
                headB = headB
            )
        }
    }

    /**
     * Resets all gradient buffers to zero before accumulating a new batch.
     */
    fun zero() {
        tokEmb.fill(0f)
        posEmb.fill(0f)
        blocks.forEach { it.zero() }
        lnFGamma.fill(0f)
        lnFBeta.fill(0f)
        headW.fill(0f)
        headB.fill(0f)
    }

    /**
     * Accumulates all gradient buffers from [other] into this instance in place.
     */
    fun addInPlace(other: TransformerGradients) {
        Matrix.addInPlace(tokEmb, other.tokEmb)
        Matrix.addInPlace(posEmb, other.posEmb)
        for (i in blocks.indices) {
            blocks[i].addInPlace(other.blocks[i])
        }
        Matrix.addInPlace(lnFGamma, other.lnFGamma)
        Matrix.addInPlace(lnFBeta, other.lnFBeta)
        Matrix.addInPlace(headW, other.headW)
        Matrix.addInPlace(headB, other.headB)
    }

    fun allGradientArrays(): List<FloatArray> {
        val list = mutableListOf<FloatArray>()
        list.add(tokEmb)
        list.add(posEmb)
        for (b in blocks) {
            list.addAll(b.allGradientArrays())
        }
        list.add(lnFGamma)
        list.add(lnFBeta)
        list.add(headW)
        list.add(headB)
        return list
    }

    /**
     * Scales all gradient buffers in place by [factor].
     * Typically used to divide accumulated batch gradients by batch size: `factor = 1.0f / batchSize`.
     */
    fun scaleInPlace(factor: Float) {
        for (arr in allGradientArrays()) {
            Matrix.scaleInPlace(arr, factor)
        }
    }

    /**
     * Computes the global L2 norm across all gradient buffers and clips in place
     * if the norm exceeds [maxNorm].
     *
     * @return The original L2 norm prior to clipping.
     */
    fun clipNormInPlace(maxNorm: Float): Float {
        var totalSumSq = 0.0f
        val arrays = allGradientArrays()
        for (arr in arrays) {
            for (v in arr) {
                totalSumSq += v * v
            }
        }
        val totalNorm = sqrt(totalSumSq)
        if (totalNorm > maxNorm && totalNorm > 0.0f) {
            val scale = maxNorm / totalNorm
            for (arr in arrays) {
                Matrix.scaleInPlace(arr, scale)
            }
        }
        return totalNorm
    }
}
