/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.optimizer

import be.atbash.ai.mastermind.model.transformer.Transformer
import be.atbash.ai.mastermind.model.transformer.TransformerConfig
import be.atbash.ai.mastermind.model.transformer.TransformerGradients
import be.atbash.ai.mastermind.model.transformer.TransformerWeights
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import kotlin.math.abs
import kotlin.random.Random

class AdamOptimizerTest {

    @Test
    fun `adam converges on quadratic loss function`() {
        // Minimize f(x) = (x - 4)^2 -> df/dx = 2 * (x - 4)
        val param = floatArrayOf(0.0f) // start at 0
        val grad = FloatArray(1)
        val m = FloatArray(1)
        val v = FloatArray(1)
        val lr = 0.1f

        var bc1 = 1.0f
        var bc2 = 1.0f
        val beta1 = 0.9f
        val beta2 = 0.999f
        val eps = 1e-8f

        for (t in 1..80) {
            bc1 *= beta1
            bc2 *= beta2
            val currentBc1 = 1.0f - bc1
            val currentBc2 = 1.0f - bc2

            grad[0] = 2.0f * (param[0] - 4.0f)

            AdamOptimizer.updateParam(
                param = param,
                grad = grad,
                m = m,
                v = v,
                lr = lr,
                bc1 = currentBc1,
                bc2 = currentBc2,
                beta1 = beta1,
                beta2 = beta2,
                eps = eps
            )
        }

        // Value of x should have converged close to 4.0
        assertEquals(4.0f, param[0], 0.1f, "Parameter should converge to minimum at 4.0")
    }

    @Test
    fun `step 1 update magnitude is approximately lr times sign of gradient`() {
        val param = floatArrayOf(1.0f)
        val grad = floatArrayOf(5.0f)
        val m = FloatArray(1)
        val v = FloatArray(1)
        val lr = 0.01f

        // t = 1: bc1 = 1 - 0.9 = 0.1, bc2 = 1 - 0.999 = 0.001
        AdamOptimizer.updateParam(
            param = param,
            grad = grad,
            m = m,
            v = v,
            lr = lr,
            bc1 = 0.1f,
            bc2 = 0.001f,
            beta1 = 0.9f,
            beta2 = 0.999f,
            eps = 1e-8f
        )

        // At step 1: mHat = g, vHat = g^2, step ≈ lr * g / |g| = lr * 1 = 0.01
        // New param ≈ 1.0 - 0.01 = 0.99
        assertEquals(0.99f, param[0], 1e-4f)
    }

    @Test
    fun `weight decay shrinks weights towards zero`() {
        val param = floatArrayOf(2.0f)
        val grad = floatArrayOf(0.0f) // Zero gradient, only weight decay acts
        val m = FloatArray(1)
        val v = FloatArray(1)

        AdamOptimizer.updateParam(
            param = param,
            grad = grad,
            m = m,
            v = v,
            lr = 0.1f,
            bc1 = 0.1f,
            bc2 = 0.001f,
            beta1 = 0.9f,
            beta2 = 0.999f,
            eps = 1e-8f,
            weightDecay = 0.1f
        )

        // param should have decreased due to weight decay
        assertTrue(param[0] < 2.0f)
    }

    @Test
    fun `full transformer single optimization step strictly reduces training loss`() {
        val cfg = TransformerConfig(
            vocabSize = 8,
            contextLen = 8,
            embDim = 8,
            numHeads = 2,
            ffDim = 16,
            numLayers = 1
        )
        val weights = TransformerWeights.create(cfg, Random(42))
        val grads = TransformerGradients.create(cfg)
        val optimizer = AdamOptimizer(lr = 0.02f)

        val tokens = intArrayOf(1, 3, 4, 5)
        val targets = intArrayOf(3, 4, 5, 2)

        // 1. Initial forward pass and loss
        val cacheBefore = Transformer.forward(tokens, weights, cfg)
        val lossBefore = Transformer.crossEntropyLoss(cacheBefore.probs, targets, cfg)

        // 2. Backward pass
        Transformer.backward(cacheBefore, targets, weights, grads, cfg)

        // 3. Optimizer step
        optimizer.step(weights, grads)

        // 4. Forward pass after optimization step
        val cacheAfter = Transformer.forward(tokens, weights, cfg)
        val lossAfter = Transformer.crossEntropyLoss(cacheAfter.probs, targets, cfg)

        println("Loss before Adam step: $lossBefore, Loss after: $lossAfter")
        assertTrue(lossAfter < lossBefore, "Optimization step should strictly decrease training loss")
        assertEquals(1, optimizer.stepCount)
    }

    @Test
    fun `step excludes 1D LayerNorm and bias vectors from decoupled weight decay`() {
        val cfg = TransformerConfig(
            vocabSize = 8,
            contextLen = 8,
            embDim = 8,
            numHeads = 2,
            ffDim = 16,
            numLayers = 1
        )
        val weights = TransformerWeights.create(cfg, Random(42))
        val grads = TransformerGradients.create(cfg)
        grads.zero()

        // Set non-zero values on a 1D LayerNorm scale, a bias vector, and a 2D weight matrix
        weights.lnFGamma.fill(2.0f)
        weights.headB.fill(2.0f)
        val initialHeadW0 = weights.headW[0]

        val optimizer = AdamOptimizer(lr = 0.1f, weightDecay = 0.1f)
        optimizer.step(weights, grads)

        // With zero gradients, 1D LayerNorm and bias vectors must remain untouched
        assertEquals(2.0f, weights.lnFGamma[0], 1e-6f)
        assertEquals(2.0f, weights.headB[0], 1e-6f)
        // 2D matrix weights must shrink toward zero
        assertTrue(abs(weights.headW[0]) < abs(initialHeadW0))
    }

    @Test
    fun `cosineWarmupLr warms up linearly and decays smoothly to minLr`() {
        val maxLr = 0.001f
        val minLr = 0.00005f
        val totalSteps = 100
        val warmupSteps = 10

        val lrStep1 = AdamOptimizer.cosineWarmupLr(1, totalSteps, maxLr, warmupSteps, minLr)
        val lrStep5 = AdamOptimizer.cosineWarmupLr(5, totalSteps, maxLr, warmupSteps, minLr)
        val lrWarmupEnd = AdamOptimizer.cosineWarmupLr(10, totalSteps, maxLr, warmupSteps, minLr)
        val lrMid = AdamOptimizer.cosineWarmupLr(55, totalSteps, maxLr, warmupSteps, minLr)
        val lrEnd = AdamOptimizer.cosineWarmupLr(100, totalSteps, maxLr, warmupSteps, minLr)

        assertEquals(0.0001f, lrStep1, 1e-7f)
        assertEquals(0.0005f, lrStep5, 1e-7f)
        assertEquals(maxLr, lrWarmupEnd, 1e-7f)
        assertTrue(lrMid in minLr..maxLr)
        assertEquals(minLr, lrEnd, 1e-7f)
    }
}
