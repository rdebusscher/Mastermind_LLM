/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.transformer

import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import kotlin.math.abs
import kotlin.math.max
import kotlin.random.Random

/**
 * Systematic verification of analytical backpropagation gradients against numerical central
 * finite differences:
 *
 *   dNumerical(theta_i) = (Loss(theta_i + eps) - Loss(theta_i - eps)) / (2 * eps)
 *   Relative Error = |dAnalytical - dNumerical| / max(|dAnalytical|, |dNumerical|, 1e-7)
 */
class GradientCheckTest {

    private val eps = 1e-3f
    private val maxAllowedRelError = 5e-2f // 5% tolerance for Float32 precision accumulation

    private val cfg = TransformerConfig(
        vocabSize = 8,
        contextLen = 8,
        embDim = 8,
        numHeads = 2,
        ffDim = 16,
        numLayers = 2 // multi-layer test
    )

    @Test
    fun `exhaustive gradient check across all parameter groups in a multi-layer transformer`() {
        val rng = Random(12345)
        val weights = TransformerWeights.create(cfg, rng)
        val tokens = intArrayOf(1, 3, 5, 2)
        val targets = intArrayOf(3, 5, 2, 0)

        // 1. Analytical backward pass
        val cache = Transformer.forward(tokens, weights, cfg)
        val grads = TransformerGradients.create(cfg)
        Transformer.backward(cache, targets, weights, grads, cfg)

        // 2. Scalar loss function
        fun computeLoss(w: TransformerWeights): Float {
            val fwd = Transformer.forward(tokens, w, cfg)
            return Transformer.crossEntropyLoss(fwd.probs, targets, cfg)
        }

        // Helper to check parameter array gradients
        fun checkParamArray(
            param: FloatArray,
            analyticalGrad: FloatArray,
            name: String,
            sampleIndices: IntProgression = param.indices step max(1, param.size / 6),
            updateWeights: (FloatArray) -> TransformerWeights
        ) {
            for (i in sampleIndices) {
                val plusArr = param.copyOf().also { it[i] += eps }
                val minusArr = param.copyOf().also { it[i] -= eps }

                val lPlus = computeLoss(updateWeights(plusArr))
                val lMinus = computeLoss(updateWeights(minusArr))
                val numGrad = (lPlus - lMinus) / (2f * eps)
                val anaGrad = analyticalGrad[i]

                val diff = abs(anaGrad - numGrad)
                val denom = max(abs(anaGrad), abs(numGrad)) + 1e-5f
                val relErr = diff / denom

                assertTrue(
                    relErr < maxAllowedRelError || diff < 1e-3f,
                    "Gradient check failed for $name[$i]: analytical=$anaGrad, numerical=$numGrad, relErr=$relErr"
                )
            }
        }

        // 3. Verify Final LM Head
        checkParamArray(weights.headB, grads.headB, "headB") { weights.copy(headB = it) }
        checkParamArray(weights.headW, grads.headW, "headW") { weights.copy(headW = it) }

        // 4. Verify Final LayerNorm
        checkParamArray(weights.lnFBeta, grads.lnFBeta, "lnFBeta") { weights.copy(lnFBeta = it) }
        checkParamArray(weights.lnFGamma, grads.lnFGamma, "lnFGamma") { weights.copy(lnFGamma = it) }

        // 5. Verify Transformer Blocks (Both Block 0 and Block 1)
        for (b in 0 until cfg.numLayers) {
            val bw = weights.blocks[b]
            val bg = grads.blocks[b]

            fun updateBlock(newBw: BlockWeights): TransformerWeights {
                val newBlocks = weights.blocks.toMutableList()
                newBlocks[b] = newBw
                return weights.copy(blocks = newBlocks)
            }

            // FFN parameters
            checkParamArray(bw.ffn.b2, bg.ffn.b2, "Block$b.ffn.b2") {
                updateBlock(bw.copy(ffn = bw.ffn.copy(b2 = it)))
            }
            checkParamArray(bw.ffn.w2, bg.ffn.w2, "Block$b.ffn.w2") {
                updateBlock(bw.copy(ffn = bw.ffn.copy(w2 = it)))
            }
            checkParamArray(bw.ffn.b1, bg.ffn.b1, "Block$b.ffn.b1") {
                updateBlock(bw.copy(ffn = bw.ffn.copy(b1 = it)))
            }
            checkParamArray(bw.ffn.w1, bg.ffn.w1, "Block$b.ffn.w1") {
                updateBlock(bw.copy(ffn = bw.ffn.copy(w1 = it)))
            }

            // LN2 parameters
            checkParamArray(bw.ln2Beta, bg.ln2Beta, "Block$b.ln2Beta") {
                updateBlock(bw.copy(ln2Beta = it))
            }
            checkParamArray(bw.ln2Gamma, bg.ln2Gamma, "Block$b.ln2Gamma") {
                updateBlock(bw.copy(ln2Gamma = it))
            }

            // Attention parameters
            checkParamArray(bw.attn.bO, bg.attn.bO, "Block$b.attn.bO") {
                updateBlock(bw.copy(attn = bw.attn.copy(bO = it)))
            }
            checkParamArray(bw.attn.wO, bg.attn.wO, "Block$b.attn.wO") {
                updateBlock(bw.copy(attn = bw.attn.copy(wO = it)))
            }
            checkParamArray(bw.attn.bV, bg.attn.bV, "Block$b.attn.bV") {
                updateBlock(bw.copy(attn = bw.attn.copy(bV = it)))
            }
            checkParamArray(bw.attn.wV, bg.attn.wV, "Block$b.attn.wV") {
                updateBlock(bw.copy(attn = bw.attn.copy(wV = it)))
            }
            checkParamArray(bw.attn.bK, bg.attn.bK, "Block$b.attn.bK") {
                updateBlock(bw.copy(attn = bw.attn.copy(bK = it)))
            }
            checkParamArray(bw.attn.wK, bg.attn.wK, "Block$b.attn.wK") {
                updateBlock(bw.copy(attn = bw.attn.copy(wK = it)))
            }
            checkParamArray(bw.attn.bQ, bg.attn.bQ, "Block$b.attn.bQ") {
                updateBlock(bw.copy(attn = bw.attn.copy(bQ = it)))
            }
            checkParamArray(bw.attn.wQ, bg.attn.wQ, "Block$b.attn.wQ") {
                updateBlock(bw.copy(attn = bw.attn.copy(wQ = it)))
            }

            // LN1 parameters
            checkParamArray(bw.ln1Beta, bg.ln1Beta, "Block$b.ln1Beta") {
                updateBlock(bw.copy(ln1Beta = it))
            }
            checkParamArray(bw.ln1Gamma, bg.ln1Gamma, "Block$b.ln1Gamma") {
                updateBlock(bw.copy(ln1Gamma = it))
            }
        }

        // 6. Verify Embeddings for active tokens/positions
        for (tok in tokens.toSet()) {
            val offset = tok * cfg.embDim
            val indices = offset until (offset + cfg.embDim)
            checkParamArray(weights.tokEmb, grads.tokEmb, "tokEmb(token=$tok)", indices) {
                weights.copy(tokEmb = it)
            }
        }

        for (pos in tokens.indices) {
            val offset = pos * cfg.embDim
            val indices = offset until (offset + cfg.embDim)
            checkParamArray(weights.posEmb, grads.posEmb, "posEmb(pos=$pos)", indices) {
                weights.copy(posEmb = it)
            }
        }
    }

    @Test
    fun `gradient check correctly handles masked ignoreIndex targets`() {
        val rng = Random(456)
        val weights = TransformerWeights.create(cfg, rng)
        val tokens = intArrayOf(1, 2, 3, 4)
        // Position 1 and 3 are ignored (-1)
        val targets = intArrayOf(2, -1, 4, -1)
        val ignoreIndex = -1

        val cache = Transformer.forward(tokens, weights, cfg)
        val grads = TransformerGradients.create(cfg)
        Transformer.backward(cache, targets, weights, grads, cfg, ignoreIndex = ignoreIndex)

        fun computeMaskedLoss(w: TransformerWeights): Float {
            val fwd = Transformer.forward(tokens, w, cfg)
            return Transformer.crossEntropyLoss(fwd.probs, targets, cfg, ignoreIndex = ignoreIndex)
        }

        // Verify headB with ignoreIndex
        for (i in weights.headB.indices) {
            val bPlus = weights.headB.copyOf().also { it[i] += eps }
            val bMinus = weights.headB.copyOf().also { it[i] -= eps }
            val numGrad = (computeMaskedLoss(weights.copy(headB = bPlus)) - computeMaskedLoss(weights.copy(headB = bMinus))) / (2f * eps)
            assertEquals(numGrad, grads.headB[i], 3e-3f, "Masked headB[$i] gradient mismatch")
        }
    }

    @Test
    fun `gradient clipping maintains direction and scales norm`() {
        val grads = TransformerGradients.create(cfg)
        // Set some dummy large gradients
        grads.headB[0] = 3.0f
        grads.headB[1] = 4.0f
        // L2 norm of [3, 4] is 5.0

        val maxNorm = 2.5f
        val origNorm = grads.clipNormInPlace(maxNorm)

        assertEquals(5.0f, origNorm, 1e-4f)
        assertEquals(1.5f, grads.headB[0], 1e-4f)
        assertEquals(2.0f, grads.headB[1], 1e-4f)
    }
}
