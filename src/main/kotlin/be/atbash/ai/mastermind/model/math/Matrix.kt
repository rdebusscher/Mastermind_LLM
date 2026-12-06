/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.math

import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * High-performance matrix and vector operations operating on flat [FloatArray] buffers.
 *
 * All 2D matrices are stored in standard row-major order:
 * element (i, j) of an (M, N) matrix resides at index `i * N + j`.
 *
 * Inspired by w3cj/how-llms-work (matrix.ts).
 */
object Matrix {

    /**
     * Standard matrix multiplication: (M, K) x (K, N) -> (M, N).
     *
     * @param a Flat matrix of size M x K
     * @param b Flat matrix of size K x N
     * @param m Number of rows in A and result
     * @param k Number of columns in A and rows in B
     * @param n Number of columns in B and result
     * @return Newly allocated FloatArray of size M x N
     */
    fun matmul(a: FloatArray, b: FloatArray, m: Int, k: Int, n: Int): FloatArray {
        val out = FloatArray(m * n)
        matmul(a, b, out, m, k, n)
        return out
    }

    /**
     * Matrix multiplication into a pre-allocated output buffer [out]:
     * out = A x B, where A is (M, K), B is (K, N), and out is (M, N).
     *
     * Optimized loop order (i, k, j) for cache-friendly sequential access to B and out.
     */
    fun matmul(a: FloatArray, b: FloatArray, out: FloatArray, m: Int, k: Int, n: Int) {
        for (i in 0 until m) {
            val iM = i * n
            val iK = i * k
            for (p in 0 until k) {
                val aVal = a[iK + p]
                if (aVal == 0.0f) continue
                val pN = p * n
                for (j in 0 until n) {
                    out[iM + j] += aVal * b[pN + j]
                }
            }
        }
    }

    /**
     * Multiplies A by transposed B: (M, K) x (N, K)^T -> (M, N).
     * Equivalent to `A @ B.T` without explicitly creating the transposed matrix B.
     */
    fun matmulTransB(a: FloatArray, b: FloatArray, m: Int, k: Int, n: Int): FloatArray {
        val out = FloatArray(m * n)
        matmulTransB(a, b, out, m, k, n)
        return out
    }

    /**
     * In-place buffer version of [matmulTransB].
     */
    fun matmulTransB(a: FloatArray, b: FloatArray, out: FloatArray, m: Int, k: Int, n: Int) {
        for (i in 0 until m) {
            val iM = i * n
            val iK = i * k
            for (j in 0 until n) {
                val jK = j * k
                var sum = 0.0f
                for (p in 0 until k) {
                    sum += a[iK + p] * b[jK + p]
                }
                out[iM + j] = sum
            }
        }
    }

    /**
     * Multiplies transposed A by B: (K, M)^T x (K, N) -> (M, N).
     * Equivalent to `A.T @ B` without explicitly creating the transposed matrix A.
     */
    fun matmulTransA(a: FloatArray, b: FloatArray, k: Int, m: Int, n: Int): FloatArray {
        val out = FloatArray(m * n)
        matmulTransA(a, b, out, k, m, n)
        return out
    }

    /**
     * In-place buffer version of [matmulTransA].
     */
    fun matmulTransA(a: FloatArray, b: FloatArray, out: FloatArray, k: Int, m: Int, n: Int) {
        for (p in 0 until k) {
            val pM = p * m
            val pN = p * n
            for (i in 0 until m) {
                val aVal = a[pM + i]
                if (aVal == 0.0f) continue
                val iN = i * n
                for (j in 0 until n) {
                    out[iN + j] += aVal * b[pN + j]
                }
            }
        }
    }

    /**
     * Transposes matrix A of dimensions (rows, cols) into an allocated matrix of (cols, rows).
     */
    fun transpose(a: FloatArray, rows: Int, cols: Int): FloatArray {
        val out = FloatArray(rows * cols)
        for (r in 0 until rows) {
            val rCols = r * cols
            for (c in 0 until cols) {
                out[c * rows + r] = a[rCols + c]
            }
        }
        return out
    }

    /**
     * Adds a 1D bias vector to each row of an (rows, cols) matrix:
     * `out[i * cols + j] += bias[j]`.
     */
    fun addBias(out: FloatArray, bias: FloatArray, rows: Int, cols: Int) {
        for (i in 0 until rows) {
            val offset = i * cols
            for (j in 0 until cols) {
                out[offset + j] += bias[j]
            }
        }
    }

    /**
     * Element-wise in-place addition: `target[i] += source[i]`.
     */
    fun addInPlace(target: FloatArray, source: FloatArray) {
        require(target.size == source.size) {
            "Arrays must have identical length for addition: target=${target.size}, source=${source.size}"
        }
        for (i in target.indices) {
            target[i] += source[i]
        }
    }

    /**
     * Element-wise in-place scaling: `target[i] *= factor`.
     */
    fun scaleInPlace(target: FloatArray, factor: Float) {
        for (i in target.indices) {
            target[i] *= factor
        }
    }

    /**
     * Computes column sums: for an (M, N) matrix, returns an (N,) vector
     * where `out[j] = sum_{i=0}^{M-1} mat[i * N + j]`.
     * Frequently used in backpropagation for bias gradients.
     */
    fun sumCols(mat: FloatArray, rows: Int, cols: Int): FloatArray {
        val out = FloatArray(cols)
        sumCols(mat, out, rows, cols)
        return out
    }

    /**
     * In-place accumulation version of [sumCols]: `out[j] += sum_i mat[i][j]`.
     */
    fun sumCols(mat: FloatArray, out: FloatArray, rows: Int, cols: Int) {
        for (i in 0 until rows) {
            val offset = i * cols
            for (j in 0 until cols) {
                out[j] += mat[offset + j]
            }
        }
    }

    /**
     * Returns a zero-filled array of given length.
     */
    fun zeros(length: Int): FloatArray = FloatArray(length)

    /**
     * Returns an array of given length filled with 1.0f.
     * Used for layer normalization gamma initialization.
     */
    fun ones(length: Int): FloatArray = FloatArray(length) { 1.0f }

    /**
     * Xavier / Glorot uniform initialization:
     * Uniform distribution in [-limit, limit] where limit = sqrt(6 / (fanIn + fanOut)).
     */
    fun xavierInit(
        length: Int,
        fanIn: Int,
        fanOut: Int,
        random: Random = Random.Default
    ): FloatArray {
        val limit = sqrt(6.0f / (fanIn + fanOut))
        val out = FloatArray(length)
        for (i in 0 until length) {
            out[i] = (random.nextFloat() * 2.0f - 1.0f) * limit
        }
        return out
    }

    /**
     * Computes the dot product of two 1D vectors.
     */
    fun dot(a: FloatArray, b: FloatArray): Float {
        require(a.size == b.size) { "Vectors must have identical length: ${a.size} != ${b.size}" }
        var sum = 0.0f
        for (i in a.indices) {
            sum += a[i] * b[i]
        }
        return sum
    }

    /**
     * Computes the L2 (Euclidean) norm of a vector: sqrt(sum(x_i^2)).
     */
    fun l2Norm(vec: FloatArray): Float {
        var sumSq = 0.0f
        for (v in vec) {
            sumSq += v * v
        }
        return sqrt(sumSq)
    }

    /**
     * Clips the global norm of [grad] to [maxNorm] in place.
     * Used during backpropagation to prevent exploding gradients.
     *
     * @return The original L2 norm before clipping.
     */
    fun clipNormInPlace(grad: FloatArray, maxNorm: Float): Float {
        val totalNorm = l2Norm(grad)
        if (totalNorm > maxNorm && totalNorm > 0.0f) {
            val scale = maxNorm / totalNorm
            scaleInPlace(grad, scale)
        }
        return totalNorm
    }
}
