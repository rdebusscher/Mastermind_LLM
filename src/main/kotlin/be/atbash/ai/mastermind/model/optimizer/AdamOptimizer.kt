/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.optimizer

import be.atbash.ai.mastermind.model.transformer.TransformerGradients
import be.atbash.ai.mastermind.model.transformer.TransformerWeights
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Adam (Adaptive Moment Estimation) optimizer with decoupled weight decay (AdamW)
 * and gradient clipping.
 *
 * Algorithm (Kingma & Ba, 2014):
 *   m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
 *   v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
 *   mHat_t = m_t / (1 - beta1^t)
 *   vHat_t = v_t / (1 - beta2^t)
 *   theta_t = theta_{t-1} - lr * (mHat_t / (sqrt(vHat_t) + eps) + weightDecay * theta_{t-1})
 *
 * @param lr Learning rate (default 0.001)
 * @param beta1 First moment exponential decay factor (default 0.9)
 * @param beta2 Second moment exponential decay factor (default 0.999)
 * @param eps Numerical stability constant to prevent division by zero (default 1e-8)
 * @param weightDecay Decoupled weight decay regularization factor (default 0.0)
 * @param maxGradNorm Global gradient norm clipping threshold (default 1.0, null or <= 0 disables)
 */
class AdamOptimizer(
    var lr: Float = DEFAULT_LR,
    val beta1: Float = DEFAULT_BETA1,
    val beta2: Float = DEFAULT_BETA2,
    val eps: Float = DEFAULT_EPS,
    val weightDecay: Float = DEFAULT_WEIGHT_DECAY,
    val maxGradNorm: Float? = DEFAULT_MAX_GRAD_NORM
) {
    var stepCount: Int = 0
        private set

    private var momentBuffers: List<MomentBuffer>? = null

    private class MomentBuffer(
        val m: FloatArray,
        val v: FloatArray
    )

    /**
     * Resets optimizer state (clears step count and moment buffers).
     */
    fun reset() {
        stepCount = 0
        momentBuffers?.forEach {
            it.m.fill(0f)
            it.v.fill(0f)
        }
    }

    /**
     * Performs a single Adam optimization step updating all parameters in [weights]
     * using gradients from [grads].
     *
     * @param weights Trainable model parameters (updated in place).
     * @param grads Gradient buffers containing accumulated gradients.
     * @return The pre-clipping global gradient norm.
     */
    fun step(weights: TransformerWeights, grads: TransformerGradients): Float {
        // 1. Gradient clipping
        val globalNorm = if (maxGradNorm != null && maxGradNorm > 0.0f) {
            grads.clipNormInPlace(maxGradNorm)
        } else {
            0.0f
        }

        stepCount++
        val t = stepCount

        // Bias correction terms
        val bc1 = (1.0 - beta1.toDouble().pow(t)).toFloat()
        val bc2 = (1.0 - beta2.toDouble().pow(t)).toFloat()

        val params = weights.allParameterArrays()
        val decayFlags = weights.parameterDecayFlags()
        val gradArrays = grads.allGradientArrays()

        // Initialize moment buffers on first step
        val moments = momentBuffers ?: run {
            val list = params.map { MomentBuffer(FloatArray(it.size), FloatArray(it.size)) }
            momentBuffers = list
            list
        }

        // 2. Update each parameter array (excluding 1D LayerNorm and bias vectors from weight decay)
        for (idx in params.indices) {
            val param = params[idx]
            val grad = gradArrays[idx]
            val mb = moments[idx]
            val effectiveWeightDecay = if (decayFlags[idx]) weightDecay else 0.0f

            updateParam(
                param = param,
                grad = grad,
                m = mb.m,
                v = mb.v,
                lr = lr,
                bc1 = bc1,
                bc2 = bc2,
                beta1 = beta1,
                beta2 = beta2,
                eps = eps,
                weightDecay = effectiveWeightDecay
            )
        }

        return globalNorm
    }

    companion object {
        const val DEFAULT_LR: Float = 0.001f
        const val DEFAULT_BETA1: Float = 0.9f
        const val DEFAULT_BETA2: Float = 0.999f
        const val DEFAULT_EPS: Float = 1e-8f
        const val DEFAULT_WEIGHT_DECAY: Float = 0.0f
        const val DEFAULT_MAX_GRAD_NORM: Float = 1.0f

        /**
         * Computes a learning rate with linear warmup followed by cosine decay.
         *
         * @param step 1-based optimization step (`1..totalSteps`).
         * @param totalSteps Total optimization steps in the run.
         * @param maxLr Peak learning rate reached at the end of warmup.
         * @param warmupSteps Number of linear warmup steps.
         * @param minLr Floor learning rate at the end of cosine decay.
         */
        fun cosineWarmupLr(
            step: Int,
            totalSteps: Int,
            maxLr: Float,
            warmupSteps: Int = 0,
            minLr: Float = maxLr * 0.05f
        ): Float {
            if (totalSteps <= 1) return maxLr
            val clampedStep = step.coerceIn(1, totalSteps)
            if (warmupSteps > 0 && clampedStep <= warmupSteps) {
                return maxLr * (clampedStep.toFloat() / warmupSteps.toFloat())
            }
            val decaySteps = (totalSteps - warmupSteps).coerceAtLeast(1)
            val progress = ((clampedStep - warmupSteps).toFloat() / decaySteps.toFloat()).coerceIn(0.0f, 1.0f)
            val cosine = 0.5f * (1.0f + cos(PI.toFloat() * progress))
            return minLr + (maxLr - minLr) * cosine
        }

        /**
         * In-place update of a single flat parameter buffer using the Adam formula.
         */
        fun updateParam(
            param: FloatArray,
            grad: FloatArray,
            m: FloatArray,
            v: FloatArray,
            lr: Float,
            bc1: Float,
            bc2: Float,
            beta1: Float,
            beta2: Float,
            eps: Float,
            weightDecay: Float = 0.0f
        ) {
            val oneMinusBeta1 = 1.0f - beta1
            val oneMinusBeta2 = 1.0f - beta2

            for (i in param.indices) {
                val g = grad[i]

                // Update biased first and second moment estimates
                m[i] = beta1 * m[i] + oneMinusBeta1 * g
                v[i] = beta2 * v[i] + oneMinusBeta2 * (g * g)

                // Compute bias-corrected estimates
                val mHat = m[i] / bc1
                val vHat = v[i] / bc2

                // Parameter update with optional decoupled weight decay
                val step = (mHat / (sqrt(vHat) + eps)) + (weightDecay * param[i])
                param[i] -= lr * step
            }
        }
    }
}
