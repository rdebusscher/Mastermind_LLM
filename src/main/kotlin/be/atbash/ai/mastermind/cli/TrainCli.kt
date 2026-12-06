/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.cli

import be.atbash.ai.mastermind.core.solver.Dataset
import be.atbash.ai.mastermind.core.solver.TrajectoryGenerator
import be.atbash.ai.mastermind.core.solver.TrainingSequence
import be.atbash.ai.mastermind.model.optimizer.AdamOptimizer
import be.atbash.ai.mastermind.model.serialization.ModelSerializer
import be.atbash.ai.mastermind.model.transformer.Transformer
import be.atbash.ai.mastermind.model.transformer.TransformerConfig
import be.atbash.ai.mastermind.model.transformer.TransformerGradients
import be.atbash.ai.mastermind.model.transformer.TransformerWeights
import java.io.File
import java.util.concurrent.Callable
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.random.Random
import kotlin.system.measureTimeMillis

/**
 * Command-line options for the Mastermind LLM training session.
 */
data class TrainArgs(
    val epochs: Int = 20,
    val lr: Float = 0.001f,
    val batchSize: Int = 32,
    val datasetSize: Int = 3600,
    val valRatio: Double = 0.1,
    val output: String = "mastermind-model.json",
    val seed: Int = 42,
    val embDim: Int = 64,
    val heads: Int = 4,
    val layers: Int = 3,
    val ffDim: Int = 128,
    val weightDecay: Float = 0.01f,
    val augmentEpochs: Boolean = true,
    val lrSchedule: Boolean = true,
    val warmupFraction: Float = 0.05f,
    val threads: Int = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
)

/**
 * Result metrics returned after a training run.
 */
data class TrainResult(
    val finalTrainLoss: Float,
    val finalValLoss: Float,
    val finalTrainAcc: Float,
    val finalValAcc: Float,
    val totalTimeMs: Long,
    val outputFile: File
)

/**
 * Training execution engine and CLI entry point for Mastermind LLM.
 */
object TrainRunner {

    fun parseArgs(args: Array<String>): TrainArgs? {
        var epochs = 20
        var lr = 0.001f
        var batchSize = 32
        var datasetSize = 3600
        var valRatio = 0.1
        var output = "mastermind-model.json"
        var seed = 42
        var embDim = 64
        var heads = 4
        var layers = 3
        var ffDim = 128
        var weightDecay = 0.01f
        var augmentEpochs = true
        var lrSchedule = true
        var threads = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)

        var i = 0
        while (i < args.size) {
            when (args[i]) {
                "--help", "-h" -> {
                    printUsage()
                    return null
                }
                "--epochs" -> {
                    require(i + 1 < args.size) { "Missing value for --epochs" }
                    epochs = args[++i].toInt()
                }
                "--lr" -> {
                    require(i + 1 < args.size) { "Missing value for --lr" }
                    lr = args[++i].toFloat()
                }
                "--batch-size" -> {
                    require(i + 1 < args.size) { "Missing value for --batch-size" }
                    batchSize = args[++i].toInt()
                }
                "--dataset-size" -> {
                    require(i + 1 < args.size) { "Missing value for --dataset-size" }
                    datasetSize = args[++i].toInt()
                }
                "--val-ratio" -> {
                    require(i + 1 < args.size) { "Missing value for --val-ratio" }
                    valRatio = args[++i].toDouble()
                }
                "--output" -> {
                    require(i + 1 < args.size) { "Missing value for --output" }
                    output = args[++i]
                }
                "--seed" -> {
                    require(i + 1 < args.size) { "Missing value for --seed" }
                    seed = args[++i].toInt()
                }
                "--emb-dim" -> {
                    require(i + 1 < args.size) { "Missing value for --emb-dim" }
                    embDim = args[++i].toInt()
                }
                "--heads" -> {
                    require(i + 1 < args.size) { "Missing value for --heads" }
                    heads = args[++i].toInt()
                }
                "--layers" -> {
                    require(i + 1 < args.size) { "Missing value for --layers" }
                    layers = args[++i].toInt()
                }
                "--ff-dim" -> {
                    require(i + 1 < args.size) { "Missing value for --ff-dim" }
                    ffDim = args[++i].toInt()
                }
                "--weight-decay" -> {
                    require(i + 1 < args.size) { "Missing value for --weight-decay" }
                    weightDecay = args[++i].toFloat()
                }
                "--no-augment-epochs" -> {
                    augmentEpochs = false
                }
                "--no-lr-schedule" -> {
                    lrSchedule = false
                }
                "--threads" -> {
                    require(i + 1 < args.size) { "Missing value for --threads" }
                    threads = args[++i].toInt()
                    require(threads >= 1) { "--threads must be >= 1, got $threads" }
                }
                else -> {
                    System.err.println("Unknown option: ${args[i]}")
                    printUsage()
                    return null
                }
            }
            i++
        }

        return TrainArgs(
            epochs = epochs,
            lr = lr,
            batchSize = batchSize,
            datasetSize = datasetSize,
            valRatio = valRatio,
            output = output,
            seed = seed,
            embDim = embDim,
            heads = heads,
            layers = layers,
            ffDim = ffDim,
            weightDecay = weightDecay,
            augmentEpochs = augmentEpochs,
            lrSchedule = lrSchedule,
            threads = threads
        )
    }

    private fun printUsage() {
        println(
            """
            Usage: mvn exec:java -Dexec.mainClass="be.atbash.ai.mastermind.cli.TrainCliKt" [OPTIONS]

            Options:
              --epochs <int>        Number of training epochs (default: 20)
              --lr <float>          Learning rate (default: 0.001)
              --batch-size <int>    Batch size (default: 32)
              --dataset-size <int>  Total synthetic games to generate (default: 3600)
              --val-ratio <double>  Fraction of games held out for validation (default: 0.1)
              --output <file>       Output checkpoint path (default: mastermind-model.json)
              --seed <int>          PRNG seed for dataset and weights (default: 42)
              --emb-dim <int>       Embedding dimension (default: 64)
              --heads <int>         Number of attention heads (default: 4)
              --layers <int>        Number of Transformer layers (default: 3)
              --ff-dim <int>        Feed-forward inner dimension (default: 128)
              --weight-decay <float> Decoupled weight decay (default: 0.01)
              --no-augment-epochs   Disable fresh S6 permutation augmentation each epoch
              --no-lr-schedule      Disable warmup + cosine learning rate decay
              --threads <int>       Worker threads for batch/val parallelism (default: CPU cores)
              -h, --help            Show this help message and exit
            """.trimIndent()
        )
    }

    /**
     * Executes the training workflow with the given options.
     */
    fun runTraining(args: TrainArgs, datasetOverride: Dataset? = null): TrainResult {
        println("========================================================================")
        println("                 MASTERMIND LLM — TRAINING PIPELINE")
        println("========================================================================")

        val config = TransformerConfig(
            vocabSize = 19,
            contextLen = 64,
            embDim = args.embDim,
            numHeads = args.heads,
            ffDim = args.ffDim,
            numLayers = args.layers
        )

        val weights = TransformerWeights.create(config, Random(args.seed))
        val grads = TransformerGradients.create(config)
        val optimizer = AdamOptimizer(
            lr = args.lr,
            weightDecay = args.weightDecay,
            maxGradNorm = 1.0f
        )

        val totalParams = weights.allParameterArrays().sumOf { it.size }

        println("Model Architecture:")
        println("  • Vocabulary Size: ${config.vocabSize} ([PAD], [BOS], [EOS], 1-6, 0B-4B, 0W-4W)")
        println("  • Context Length:  ${config.contextLen}")
        println("  • Embedding Dim:   ${config.embDim}")
        println("  • Attention Heads: ${config.numHeads} (headDim = ${config.embDim / config.numHeads})")
        println("  • Layers:          ${config.numLayers}")
        println("  • FF Inner Dim:    ${config.ffDim}")
        println("  • Total Params:    $totalParams")
        println()

        // Generate or use existing dataset
        print("Dataset Preparation: generating ${args.datasetSize} games with S6 symmetry... ")
        val datasetTime = measureTimeMillis {
            // timed block
        }
        val dataset = datasetOverride ?: run {
            var ds: Dataset
            val ms = measureTimeMillis {
                ds = TrajectoryGenerator.generateDataset(
                    totalGames = args.datasetSize,
                    valRatio = args.valRatio,
                    random = Random(args.seed),
                    contextLen = config.contextLen
                )
            }
            println("Done in ${ms}ms.")
            ds
        }
        if (datasetOverride != null) {
            println("Using provided dataset.")
        }

        println("  • Train Sequences: ${dataset.train.size}")
        println("  • Val Sequences:   ${dataset.validation.size}")
        println("  • Batch Size:      ${args.batchSize}")
        println("  • Batches/Epoch:   ${(dataset.train.size + args.batchSize - 1) / args.batchSize}")
        println("  • Worker Threads:  ${args.threads}")
        println("  • Output File:     ${args.output}")
        println("========================================================================")
        println(String.format("%-10s | %-12s | %-12s | %-11s | %-11s | %-8s", "Epoch", "Train Loss", "Val Loss", "Train Acc", "Val Acc", "Time"))
        println("-----------+--------------+--------------+-------------+-------------+---------")

        val trainSeqs = dataset.train.map { trimToActiveLength(it, config.contextLen) }
        val valSeqs = dataset.validation.map { trimToActiveLength(it, config.contextLen) }

        val batchesPerEpoch = ((trainSeqs.size + args.batchSize - 1) / args.batchSize).coerceAtLeast(1)
        val totalSteps = (args.epochs * batchesPerEpoch).coerceAtLeast(1)
        val warmupSteps = (totalSteps * args.warmupFraction).toInt().coerceIn(0, totalSteps / 2)
        var globalStep = 0

        var finalTrainLoss = 0.0f
        var finalValLoss = 0.0f
        var finalTrainAcc = 0.0f
        var finalValAcc = 0.0f

        val totalStartTime = System.currentTimeMillis()
        val numThreads = args.threads.coerceAtLeast(1)
        val executor: ExecutorService? = if (numThreads > 1) {
            Executors.newFixedThreadPool(numThreads)
        } else {
            null
        }
        val workerGrads: List<TransformerGradients> = if (numThreads > 1) {
            List(numThreads) { TransformerGradients.create(config) }
        } else {
            emptyList()
        }

        try {
            for (epoch in 1..args.epochs) {
                val epochStartTime = System.currentTimeMillis()
                val epochRng = Random(args.seed + epoch)

                // 1. Training pass (with optional fresh per-epoch S6 permutation augmentation)
                val epochTrainSeqs = if (args.augmentEpochs && datasetOverride == null) {
                    trainSeqs.map { seq ->
                        TrajectoryGenerator.permuteSequence(seq, TrajectoryGenerator.randomPermutation(epochRng))
                    }
                } else {
                    trainSeqs
                }
                val shuffledTrain = epochTrainSeqs.shuffled(epochRng)
                val batches = shuffledTrain.chunked(args.batchSize)

                var epochTrainLossSum = 0.0
                var epochTrainCorrect = 0
                var epochTrainTotal = 0

                for (batch in batches) {
                    grads.zero()

                    val batchMetrics = if (executor == null || batch.size <= 1) {
                        processSequenceSlice(batch, weights, config, grads)
                    } else {
                        val slices = partitionEvenly(batch, numThreads)
                        val tasks = slices.mapIndexed { workerIdx, slice ->
                            Callable {
                                val localGrads = workerGrads[workerIdx]
                                localGrads.zero()
                                processSequenceSlice(slice, weights, config, localGrads)
                            }
                        }
                        val results = executor.invokeAll(tasks).map { it.get() }
                        // Reduce in fixed worker order for deterministic floating-point results
                        var lossSum = 0.0
                        var correctSum = 0
                        var totalSum = 0
                        for (workerIdx in slices.indices) {
                            grads.addInPlace(workerGrads[workerIdx])
                            val m = results[workerIdx]
                            lossSum += m.lossSum
                            correctSum += m.correct
                            totalSum += m.total
                        }
                        SliceMetrics(lossSum, correctSum, totalSum)
                    }

                    epochTrainLossSum += batchMetrics.lossSum
                    epochTrainCorrect += batchMetrics.correct
                    epochTrainTotal += batchMetrics.total

                    // Average gradients over the batch
                    grads.scaleInPlace(1.0f / batch.size)

                    // Learning rate schedule (linear warmup + cosine decay)
                    globalStep++
                    if (args.lrSchedule) {
                        optimizer.lr = AdamOptimizer.cosineWarmupLr(
                            step = globalStep,
                            totalSteps = totalSteps,
                            maxLr = args.lr,
                            warmupSteps = warmupSteps
                        )
                    }

                    // Adam optimizer step
                    optimizer.step(weights, grads)
                }

                val epochTrainLoss = (epochTrainLossSum / trainSeqs.size).toFloat()
                val epochTrainAcc = if (epochTrainTotal > 0) (epochTrainCorrect.toFloat() / epochTrainTotal) * 100.0f else 0.0f

                // 2. Validation pass
                val valMetrics = if (executor == null || valSeqs.size <= 1) {
                    processSequenceSlice(valSeqs, weights, config, grads = null)
                } else {
                    val slices = partitionEvenly(valSeqs, numThreads)
                    val tasks = slices.map { slice ->
                        Callable { processSequenceSlice(slice, weights, config, grads = null) }
                    }
                    val results = executor.invokeAll(tasks).map { it.get() }
                    var lossSum = 0.0
                    var correctSum = 0
                    var totalSum = 0
                    for (m in results) {
                        lossSum += m.lossSum
                        correctSum += m.correct
                        totalSum += m.total
                    }
                    SliceMetrics(lossSum, correctSum, totalSum)
                }

                val epochValLoss = if (valSeqs.isNotEmpty()) (valMetrics.lossSum / valSeqs.size).toFloat() else 0.0f
                val epochValAcc = if (valMetrics.total > 0) (valMetrics.correct.toFloat() / valMetrics.total) * 100.0f else 0.0f

                val epochDurationMs = System.currentTimeMillis() - epochStartTime

                println(
                    String.format(
                        "Epoch %3d/%-3d | Loss: %6.4f | Loss: %6.4f | Acc: %5.1f%% | Acc: %5.1f%% | %4.1fs",
                        epoch,
                        args.epochs,
                        epochTrainLoss,
                        epochValLoss,
                        epochTrainAcc,
                        epochValAcc,
                        epochDurationMs / 1000.0
                    )
                )

                finalTrainLoss = epochTrainLoss
                finalValLoss = epochValLoss
                finalTrainAcc = epochTrainAcc
                finalValAcc = epochValAcc
            }
        } finally {
            executor?.shutdown()
        }

        val totalTimeMs = System.currentTimeMillis() - totalStartTime

        println("========================================================================")
        println("Training finished in ${String.format("%.2f", totalTimeMs / 1000.0)}s.")

        // Save model checkpoint
        val outputFile = File(args.output)
        print("Saving checkpoint to ${outputFile.path}... ")
        ModelSerializer.saveToFile(outputFile, config, weights)
        val fileSizeKb = outputFile.length() / 1024.0
        println("Done (${String.format("%.1f", fileSizeKb)} KB).")
        println("========================================================================")

        return TrainResult(
            finalTrainLoss = finalTrainLoss,
            finalValLoss = finalValLoss,
            finalTrainAcc = finalTrainAcc,
            finalValAcc = finalValAcc,
            totalTimeMs = totalTimeMs,
            outputFile = outputFile
        )
    }

    private data class SliceMetrics(
        val lossSum: Double,
        val correct: Int,
        val total: Int
    )

    private fun processSequenceSlice(
        slice: List<TrainingSequence>,
        weights: TransformerWeights,
        config: TransformerConfig,
        grads: TransformerGradients?
    ): SliceMetrics {
        var lossSum = 0.0
        var correctSum = 0
        var totalSum = 0

        for (seq in slice) {
            val cache = Transformer.forward(seq.inputTokens, weights, config)
            val loss = Transformer.crossEntropyLoss(cache.probs, seq.targetTokens, config)
            lossSum += loss

            val (correct, total) = computeAccuracy(cache.probs, seq.targetTokens, config.vocabSize)
            correctSum += correct
            totalSum += total

            if (grads != null) {
                Transformer.backward(cache, seq.targetTokens, weights, grads, config)
            }
        }

        return SliceMetrics(lossSum, correctSum, totalSum)
    }

    internal fun <T> partitionEvenly(items: List<T>, numBuckets: Int): List<List<T>> {
        val count = minOf(numBuckets, items.size).coerceAtLeast(1)
        val baseSize = items.size / count
        val remainder = items.size % count
        val result = ArrayList<List<T>>(count)
        var offset = 0
        for (i in 0 until count) {
            val size = baseSize + if (i < remainder) 1 else 0
            result.add(items.subList(offset, offset + size))
            offset += size
        }
        return result
    }

    /**
     * Trims a padded [TrainingSequence] down to its [TrainingSequence.activeLength] (clamped by [maxContextLen])
     * so causal attention and backpropagation skip trailing `[PAD]` positions.
     */
    internal fun trimToActiveLength(seq: TrainingSequence, maxContextLen: Int): TrainingSequence {
        val activeLen = seq.activeLength.coerceIn(
            1,
            minOf(seq.inputTokens.size, seq.targetTokens.size, maxContextLen)
        )
        if (activeLen == seq.inputTokens.size && activeLen == seq.targetTokens.size) {
            return seq
        }
        return TrainingSequence(
            inputTokens = seq.inputTokens.copyOf(activeLen),
            targetTokens = seq.targetTokens.copyOf(activeLen),
            activeLength = activeLen
        )
    }

    /**
     * Computes the number of correctly predicted active target tokens.
     */
    fun computeAccuracy(
        probs: FloatArray,
        targets: IntArray,
        vocabSize: Int,
        ignoreIndex: Int = -1
    ): Pair<Int, Int> {
        var correct = 0
        var total = 0
        val seqLen = targets.size

        for (i in 0 until seqLen) {
            val target = targets[i]
            if (target != ignoreIndex) {
                total++
                val rowOffset = i * vocabSize
                var maxIdx = 0
                var maxProb = probs[rowOffset]
                for (j in 1 until vocabSize) {
                    val p = probs[rowOffset + j]
                    if (p > maxProb) {
                        maxProb = p
                        maxIdx = j
                    }
                }
                if (maxIdx == target) {
                    correct++
                }
            }
        }

        return Pair(correct, total)
    }
}

/**
 * CLI main entry point.
 */
fun main(args: Array<String>) {
    val trainArgs = TrainRunner.parseArgs(args) ?: return
    try {
        TrainRunner.runTraining(trainArgs)
    } catch (e: Exception) {
        System.err.println("Training error: ${e.message}")
        e.printStackTrace()
        System.exit(1)
    }
}
