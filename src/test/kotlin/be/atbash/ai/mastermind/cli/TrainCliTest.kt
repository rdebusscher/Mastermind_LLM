/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.cli

import be.atbash.ai.mastermind.core.solver.TrajectoryGenerator
import be.atbash.ai.mastermind.model.serialization.ModelSerializer
import be.atbash.ai.mastermind.model.transformer.Transformer
import be.atbash.ai.mastermind.model.transformer.TransformerConfig
import be.atbash.ai.mastermind.model.transformer.TransformerGradients
import be.atbash.ai.mastermind.model.transformer.TransformerWeights
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import kotlin.random.Random

class TrainCliTest {

    @Test
    fun `parseArgs parses standard arguments correctly`() {
        val args = arrayOf(
            "--epochs", "15",
            "--lr", "0.002",
            "--batch-size", "16",
            "--dataset-size", "1000",
            "--val-ratio", "0.2",
            "--output", "test-model.json",
            "--seed", "123",
            "--emb-dim", "64",
            "--heads", "8",
            "--layers", "4",
            "--ff-dim", "128",
            "--weight-decay", "0.05",
            "--threads", "6"
        )

        val parsed = TrainRunner.parseArgs(args)
        assertNotNull(parsed)
        parsed!!

        assertEquals(15, parsed.epochs)
        assertEquals(0.002f, parsed.lr)
        assertEquals(16, parsed.batchSize)
        assertEquals(1000, parsed.datasetSize)
        assertEquals(0.2, parsed.valRatio, 1e-6)
        assertEquals("test-model.json", parsed.output)
        assertEquals(123, parsed.seed)
        assertEquals(64, parsed.embDim)
        assertEquals(8, parsed.heads)
        assertEquals(4, parsed.layers)
        assertEquals(128, parsed.ffDim)
        assertEquals(0.05f, parsed.weightDecay)
        assertEquals(6, parsed.threads)
    }

    @Test
    fun `parseArgs returns null on help flag`() {
        val parsedHelp = TrainRunner.parseArgs(arrayOf("--help"))
        assertNull(parsedHelp)

        val parsedH = TrainRunner.parseArgs(arrayOf("-h"))
        assertNull(parsedH)
    }

    @Test
    fun `computeAccuracy correctly calculates active token predictions`() {
        val vocabSize = 4
        val seqLen = 3
        // Row 0: argmax is 2
        // Row 1: argmax is 1
        // Row 2: argmax is 3
        val probs = floatArrayOf(
            0.1f, 0.2f, 0.6f, 0.1f, // row 0: pred = 2
            0.1f, 0.7f, 0.1f, 0.1f, // row 1: pred = 1
            0.0f, 0.1f, 0.2f, 0.7f  // row 2: pred = 3
        )

        // Targets: [2 (correct), 0 (wrong), -1 (ignored)]
        val targets = intArrayOf(2, 0, -1)

        val (correct, total) = TrainRunner.computeAccuracy(probs, targets, vocabSize, ignoreIndex = -1)
        assertEquals(1, correct)
        assertEquals(2, total)
    }

    @Test
    fun `runTraining executes small training session and produces valid model file`(@TempDir tempDir: File) {
        val outputFile = File(tempDir, "small-model.json")

        // Miniature dataset of 10 games
        val dataset = TrajectoryGenerator.generateDataset(
            totalGames = 10,
            valRatio = 0.2,
            random = Random(42),
            contextLen = 32
        )

        val args = TrainArgs(
            epochs = 2,
            lr = 0.01f,
            batchSize = 4,
            datasetSize = 10,
            valRatio = 0.2,
            output = outputFile.absolutePath,
            seed = 42,
            embDim = 8,
            heads = 2,
            layers = 1,
            ffDim = 16,
            weightDecay = 0.0f
        )

        val result = TrainRunner.runTraining(args, datasetOverride = dataset)

        assertTrue(result.outputFile.exists(), "Output model file should exist")
        assertTrue(result.outputFile.length() > 0, "Output model file should not be empty")
        assertTrue(result.finalTrainLoss > 0.0f, "Train loss should be positive")
        assertTrue(result.finalTrainAcc in 0.0f..100.0f, "Train accuracy should be a valid percentage")

        // Reload checkpoint and verify validity
        val checkpoint = ModelSerializer.fromJson(result.outputFile.readText())
        assertEquals(8, checkpoint.config.embDim)
        assertEquals(2, checkpoint.config.numHeads)
        assertEquals(1, checkpoint.config.numLayers)
        assertEquals(16, checkpoint.config.ffDim)
    }

    @Test
    fun `trimToActiveLength produces identical loss, accuracy, and gradients as padded sequence`() {
        val dataset = TrajectoryGenerator.generateDataset(
            totalGames = 5,
            valRatio = 0.0,
            random = Random(7),
            contextLen = 64
        )
        val padded = dataset.train.first()
        val trimmed = TrainRunner.trimToActiveLength(padded, maxContextLen = 64)

        assertEquals(padded.activeLength, trimmed.inputTokens.size)
        assertEquals(padded.activeLength, trimmed.targetTokens.size)
        assertTrue(trimmed.inputTokens.size < padded.inputTokens.size)

        val config = TransformerConfig(
            vocabSize = 19,
            contextLen = 64,
            embDim = 8,
            numHeads = 2,
            ffDim = 16,
            numLayers = 1
        )
        val weights = TransformerWeights.create(config, Random(42))

        val gradsPadded = TransformerGradients.create(config)
        val cachePadded = Transformer.forward(padded.inputTokens, weights, config)
        val lossPadded = Transformer.crossEntropyLoss(cachePadded.probs, padded.targetTokens, config)
        val accPadded = TrainRunner.computeAccuracy(cachePadded.probs, padded.targetTokens, config.vocabSize)
        Transformer.backward(cachePadded, padded.targetTokens, weights, gradsPadded, config)

        val gradsTrimmed = TransformerGradients.create(config)
        val cacheTrimmed = Transformer.forward(trimmed.inputTokens, weights, config)
        val lossTrimmed = Transformer.crossEntropyLoss(cacheTrimmed.probs, trimmed.targetTokens, config)
        val accTrimmed = TrainRunner.computeAccuracy(cacheTrimmed.probs, trimmed.targetTokens, config.vocabSize)
        Transformer.backward(cacheTrimmed, trimmed.targetTokens, weights, gradsTrimmed, config)

        assertEquals(lossPadded, lossTrimmed, 1e-6f)
        assertEquals(accPadded, accTrimmed)

        val paddedArrays = gradsPadded.allGradientArrays()
        val trimmedArrays = gradsTrimmed.allGradientArrays()
        for (idx in paddedArrays.indices) {
            assertArrayEquals(paddedArrays[idx], trimmedArrays[idx], 1e-5f)
        }
    }

    @Test
    fun `multithreaded training matches single-threaded training metrics and weights`(@TempDir tempDir: File) {
        val dataset = TrajectoryGenerator.generateDataset(
            totalGames = 24,
            valRatio = 0.25,
            random = Random(99),
            contextLen = 64
        )

        val singleArgs = TrainArgs(
            epochs = 2,
            lr = 0.005f,
            batchSize = 6,
            datasetSize = 24,
            valRatio = 0.25,
            output = File(tempDir, "single.json").absolutePath,
            seed = 17,
            embDim = 8,
            heads = 2,
            layers = 1,
            ffDim = 16,
            weightDecay = 0.01f,
            augmentEpochs = false,
            threads = 1
        )
        val multiArgs = singleArgs.copy(
            output = File(tempDir, "multi.json").absolutePath,
            threads = 4
        )

        val singleResult = TrainRunner.runTraining(singleArgs, datasetOverride = dataset)
        val multiResult = TrainRunner.runTraining(multiArgs, datasetOverride = dataset)

        assertEquals(singleResult.finalTrainLoss, multiResult.finalTrainLoss, 1e-4f)
        assertEquals(singleResult.finalValLoss, multiResult.finalValLoss, 1e-4f)
        assertEquals(singleResult.finalTrainAcc, multiResult.finalTrainAcc, 1e-3f)
        assertEquals(singleResult.finalValAcc, multiResult.finalValAcc, 1e-3f)

        val singleWeights = ModelSerializer.fromJson(singleResult.outputFile.readText()).weights.allParameterArrays()
        val multiWeights = ModelSerializer.fromJson(multiResult.outputFile.readText()).weights.allParameterArrays()
        assertEquals(singleWeights.size, multiWeights.size)
        for (idx in singleWeights.indices) {
            // Adam can amplify tiny 1e-7 float-addition rounding differences in near-zero gradients
            assertArrayEquals(singleWeights[idx], multiWeights[idx], 2e-3f)
        }
    }
}
