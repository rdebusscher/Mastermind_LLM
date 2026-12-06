/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.cli

import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.solver.EntropySolver
import be.atbash.ai.mastermind.model.generator.MastermindLlmPlayer
import be.atbash.ai.mastermind.model.serialization.ModelCheckpoint
import be.atbash.ai.mastermind.model.serialization.ModelSerializer
import java.io.File
import kotlin.random.Random

/**
 * Command-line options for running the Mastermind LLM evaluation benchmark.
 */
data class TestArgs(
    val modelPath: String = "mastermind-model.json",
    val temperature: Float = 0.0f,
    val maxTurns: Int = 10,
    val compareBaseline: Boolean = true,
    val sampleSize: Int? = null,
    val seed: Int = 42
)

/**
 * Aggregate metrics summarizing the solver benchmark across a set of secret codes.
 */
data class BenchmarkSummary(
    val totalGames: Int,
    val solvedCount: Int,
    val solvedWithin6Count: Int,
    val avgSteps: Double,
    val minSteps: Int,
    val maxSteps: Int,
    val stepDistribution: Map<Int, Int>,
    val unsolvedCount: Int,
    val totalGuesses: Int,
    val invalidGuessesCount: Int,
    val repeatedGuessesGamesCount: Int,
    val elapsedMs: Long
) {
    val winRate: Double get() = if (totalGames > 0) (solvedCount.toDouble() / totalGames) * 100.0 else 0.0
    val winRateWithin6: Double get() = if (totalGames > 0) (solvedWithin6Count.toDouble() / totalGames) * 100.0 else 0.0
    val invalidRate: Double get() = if (totalGuesses > 0) (invalidGuessesCount.toDouble() / totalGuesses) * 100.0 else 0.0
    val repeatedRate: Double get() = if (totalGames > 0) (repeatedGuessesGamesCount.toDouble() / totalGames) * 100.0 else 0.0
}

/**
 * Benchmark runner and CLI entry point for evaluating Mastermind LLM against all secret codes.
 */
object TestRunner {

    fun parseArgs(args: Array<String>): TestArgs? {
        var modelPath = "mastermind-model.json"
        var temperature = 0.0f
        var maxTurns = 10
        var compareBaseline = true
        var sampleSize: Int? = null
        var seed = 42

        var i = 0
        while (i < args.size) {
            when (args[i]) {
                "--help", "-h" -> {
                    printUsage()
                    return null
                }
                "--model" -> {
                    require(i + 1 < args.size) { "Missing value for --model" }
                    modelPath = args[++i]
                }
                "--temperature", "--temp" -> {
                    require(i + 1 < args.size) { "Missing value for --temperature" }
                    temperature = args[++i].toFloat()
                }
                "--max-turns" -> {
                    require(i + 1 < args.size) { "Missing value for --max-turns" }
                    maxTurns = args[++i].toInt()
                }
                "--no-baseline" -> {
                    compareBaseline = false
                }
                "--sample" -> {
                    require(i + 1 < args.size) { "Missing value for --sample" }
                    sampleSize = args[++i].toInt()
                }
                "--seed" -> {
                    require(i + 1 < args.size) { "Missing value for --seed" }
                    seed = args[++i].toInt()
                }
                else -> {
                    System.err.println("Unknown option: ${args[i]}")
                    printUsage()
                    return null
                }
            }
            i++
        }

        return TestArgs(
            modelPath = modelPath,
            temperature = temperature,
            maxTurns = maxTurns,
            compareBaseline = compareBaseline,
            sampleSize = sampleSize,
            seed = seed
        )
    }

    private fun printUsage() {
        println(
            """
            Usage: mvn exec:java -Dexec.mainClass="be.atbash.ai.mastermind.cli.TestCliKt" [OPTIONS]
               or: ./test.sh [OPTIONS]

            Options:
              --model <file>         Path to trained model JSON (default: mastermind-model.json)
              --temperature <float>  Sampling temperature (0.0 for greedy argmax) (default: 0.0)
              --max-turns <int>      Maximum turns allowed before game cutoff (default: 10)
              --sample <int>         Evaluate on a random subset of codes (default: all 360)
              --seed <int>           PRNG seed for sampling (default: 42)
              --no-baseline          Do not run the teacher solver baseline comparison
              -h, --help             Show this help message and exit
            """.trimIndent()
        )
    }

    /**
     * Evaluates the LLM player across the given list of secret codes.
     */
    fun evaluateLlm(
        player: MastermindLlmPlayer,
        secrets: List<Code>,
        maxTurns: Int = 10
    ): BenchmarkSummary {
        val startTime = System.currentTimeMillis()
        val stepDist = mutableMapOf<Int, Int>()
        var totalSteps = 0
        var solvedCount = 0
        var solvedWithin6 = 0
        var minSteps = Int.MAX_VALUE
        var maxSteps = 0
        var unsolvedCount = 0
        var totalGuesses = 0
        var invalidGuesses = 0
        var gamesWithRepeatedGuesses = 0

        for (secret in secrets) {
            val state = player.play(secret, maxTurns = maxTurns)
            val turns = state.turns
            totalGuesses += turns.size

            val seenGuesses = mutableSetOf<Code>()
            var hadRepeated = false
            for (turn in turns) {
                if (!Code.isValid(turn.guess.digits)) {
                    invalidGuesses++
                }
                if (!seenGuesses.add(turn.guess)) {
                    hadRepeated = true
                }
            }
            if (hadRepeated) gamesWithRepeatedGuesses++

            if (state.isSolved) {
                solvedCount++
                val steps = turns.size
                if (steps <= 6) solvedWithin6++
                totalSteps += steps
                stepDist[steps] = (stepDist[steps] ?: 0) + 1
                if (steps < minSteps) minSteps = steps
                if (steps > maxSteps) maxSteps = steps
            } else {
                unsolvedCount++
                if (turns.size > maxSteps) maxSteps = turns.size
            }
        }

        val elapsedMs = System.currentTimeMillis() - startTime
        val avgSteps = if (solvedCount > 0) totalSteps.toDouble() / solvedCount else 0.0

        return BenchmarkSummary(
            totalGames = secrets.size,
            solvedCount = solvedCount,
            solvedWithin6Count = solvedWithin6,
            avgSteps = avgSteps,
            minSteps = if (minSteps == Int.MAX_VALUE) 0 else minSteps,
            maxSteps = maxSteps,
            stepDistribution = stepDist,
            unsolvedCount = unsolvedCount,
            totalGuesses = totalGuesses,
            invalidGuessesCount = invalidGuesses,
            repeatedGuessesGamesCount = gamesWithRepeatedGuesses,
            elapsedMs = elapsedMs
        )
    }

    /**
     * Evaluates the teacher EntropySolver baseline across the given secret codes.
     */
    fun evaluateBaseline(
        secrets: List<Code>,
        maxTurns: Int = 10
    ): BenchmarkSummary {
        val solver = EntropySolver()
        val startTime = System.currentTimeMillis()
        val stepDist = mutableMapOf<Int, Int>()
        var totalSteps = 0
        var solvedCount = 0
        var solvedWithin6 = 0
        var minSteps = Int.MAX_VALUE
        var maxSteps = 0
        var unsolvedCount = 0
        var totalGuesses = 0

        for (secret in secrets) {
            val turns = solver.solve(secret)
            totalGuesses += turns.size
            val isSolved = turns.lastOrNull()?.feedback?.isSolved == true

            if (isSolved && turns.size <= maxTurns) {
                solvedCount++
                val steps = turns.size
                if (steps <= 6) solvedWithin6++
                totalSteps += steps
                stepDist[steps] = (stepDist[steps] ?: 0) + 1
                if (steps < minSteps) minSteps = steps
                if (steps > maxSteps) maxSteps = steps
            } else {
                unsolvedCount++
                if (turns.size > maxSteps) maxSteps = turns.size
            }
        }

        val elapsedMs = System.currentTimeMillis() - startTime
        val avgSteps = if (solvedCount > 0) totalSteps.toDouble() / solvedCount else 0.0

        return BenchmarkSummary(
            totalGames = secrets.size,
            solvedCount = solvedCount,
            solvedWithin6Count = solvedWithin6,
            avgSteps = avgSteps,
            minSteps = if (minSteps == Int.MAX_VALUE) 0 else minSteps,
            maxSteps = maxSteps,
            stepDistribution = stepDist,
            unsolvedCount = unsolvedCount,
            totalGuesses = totalGuesses,
            invalidGuessesCount = 0,
            repeatedGuessesGamesCount = 0,
            elapsedMs = elapsedMs
        )
    }

    /**
     * Executes the complete benchmark workflow.
     */
    fun runBenchmark(
        args: TestArgs,
        checkpointOverride: ModelCheckpoint? = null
    ): Pair<BenchmarkSummary, BenchmarkSummary?> {
        println("========================================================================")
        println("                 MASTERMIND LLM — BENCHMARK EVALUATION")
        println("========================================================================")

        val checkpoint = checkpointOverride ?: run {
            val modelFile = File(args.modelPath)
            if (!modelFile.exists()) {
                throw IllegalArgumentException(
                    "Model checkpoint not found at: '${modelFile.absolutePath}'.\n" +
                    "Please train a model first with './train.sh' or specify a checkpoint via '--model <path>'."
                )
            }
            print("Loading model checkpoint from ${modelFile.path}... ")
            val cp = ModelSerializer.fromJson(modelFile.readText())
            println("Done.")
            cp
        }

        val config = checkpoint.config
        val weights = checkpoint.weights
        val totalParams = weights.allParameterArrays().sumOf { it.size }

        println("Model Architecture:")
        println("  • Parameters:    $totalParams")
        println("  • Vocabulary:    ${config.vocabSize} tokens")
        println("  • Context Len:   ${config.contextLen}")
        println("  • Dim / Heads:   ${config.embDim} / ${config.numHeads}")
        println("  • Layers / FF:   ${config.numLayers} / ${config.ffDim}")
        println("  • Decoding:      ${if (args.temperature <= 0.0f) "Greedy argmax" else "Temperature ${args.temperature}"}")
        println("  • Max Turns:     ${args.maxTurns}")
        println()

        val allSecrets = Code.ALL_POSSIBLE_CODES
        val testSecrets = if (args.sampleSize != null && args.sampleSize < allSecrets.size) {
            allSecrets.shuffled(Random(args.seed)).take(args.sampleSize)
        } else {
            allSecrets
        }

        println("Evaluating LLM player on ${testSecrets.size} secret codes...")
        val player = MastermindLlmPlayer(
            config = config,
            weights = weights,
            temperature = args.temperature,
            random = Random(args.seed)
        )

        val llmSummary = evaluateLlm(player, testSecrets, args.maxTurns)
        println("LLM evaluation completed in ${String.format("%.2f", llmSummary.elapsedMs / 1000.0)}s.")

        val baselineSummary = if (args.compareBaseline) {
            print("Evaluating teacher baseline (EntropySolver)... ")
            val bl = evaluateBaseline(testSecrets, args.maxTurns)
            println("Done in ${String.format("%.2f", bl.elapsedMs / 1000.0)}s.")
            bl
        } else {
            null
        }

        printReport(llmSummary, baselineSummary)
        return Pair(llmSummary, baselineSummary)
    }

    /**
     * Formats and prints the comparison tables and step distribution histogram.
     */
    fun printReport(llm: BenchmarkSummary, baseline: BenchmarkSummary?) {
        println()
        println("------------------------------------------------------------------------")
        println("                        PERFORMANCE SUMMARY")
        println("------------------------------------------------------------------------")
        if (baseline != null) {
            println(String.format("%-30s | %-18s | %-18s", "Metric", "LLM Player", "Teacher Baseline"))
            println("-------------------------------+--------------------+-------------------")
            println(String.format("%-30s | %5.1f%% (%d/%d)    | %5.1f%% (%d/%d)", "Win Rate (<= 10 turns)", llm.winRate, llm.solvedCount, llm.totalGames, baseline.winRate, baseline.solvedCount, baseline.totalGames))
            println(String.format("%-30s | %5.1f%% (%d/%d)    | %5.1f%% (%d/%d)", "Win Rate (<= 6 turns)", llm.winRateWithin6, llm.solvedWithin6Count, llm.totalGames, baseline.winRateWithin6, baseline.solvedWithin6Count, baseline.totalGames))
            println(String.format("%-30s | %5.2f steps        | %5.2f steps", "Average Steps to Solve", llm.avgSteps, baseline.avgSteps))
            println(String.format("%-30s | %d / %d steps        | %d / %d steps", "Min / Max Steps", llm.minSteps, llm.maxSteps, baseline.minSteps, baseline.maxSteps))
            println(String.format("%-30s | %5.1f%% (%d/%d)      | %5.1f%% (%d/%d)", "Invalid Guess Rate", llm.invalidRate, llm.invalidGuessesCount, llm.totalGuesses, baseline.invalidRate, baseline.invalidGuessesCount, baseline.totalGuesses))
            println(String.format("%-30s | %5.1f%% (%d/%d)      | %5.1f%% (%d/%d)", "Repeated Guess Games", llm.repeatedRate, llm.repeatedGuessesGamesCount, llm.totalGames, baseline.repeatedRate, baseline.repeatedGuessesGamesCount, baseline.totalGames))
        } else {
            println(String.format("%-30s | %-18s", "Metric", "LLM Player"))
            println("-------------------------------+--------------------")
            println(String.format("%-30s | %5.1f%% (%d/%d)", "Win Rate (<= 10 turns)", llm.winRate, llm.solvedCount, llm.totalGames))
            println(String.format("%-30s | %5.1f%% (%d/%d)", "Win Rate (<= 6 turns)", llm.winRateWithin6, llm.solvedWithin6Count, llm.totalGames))
            println(String.format("%-30s | %5.2f steps", "Average Steps to Solve", llm.avgSteps))
            println(String.format("%-30s | %d / %d steps", "Min / Max Steps", llm.minSteps, llm.maxSteps))
            println(String.format("%-30s | %5.1f%% (%d/%d)", "Invalid Guess Rate", llm.invalidRate, llm.invalidGuessesCount, llm.totalGuesses))
            println(String.format("%-30s | %5.1f%% (%d/%d)", "Repeated Guess Games", llm.repeatedRate, llm.repeatedGuessesGamesCount, llm.totalGames))
        }

        println("------------------------------------------------------------------------")
        println()
        println("------------------------------------------------------------------------")
        println("                        STEP DISTRIBUTION")
        println("------------------------------------------------------------------------")

        val maxStep = maxOf(llm.maxSteps, baseline?.maxSteps ?: 0, 6)
        if (baseline != null) {
            println(String.format("%-6s | %-10s | %-8s | %-10s | %-8s | %s", "Steps", "LLM Count", "LLM %", "Base Count", "Base %", "Distribution"))
            println("-------+------------+----------+------------+----------+----------------")
            for (step in 1..maxStep) {
                val llmCount = llm.stepDistribution[step] ?: 0
                val llmPct = (llmCount.toDouble() / llm.totalGames) * 100.0
                val baseCount = baseline.stepDistribution[step] ?: 0
                val basePct = (baseCount.toDouble() / baseline.totalGames) * 100.0
                val barLen = (llmPct / 2.5).toInt().coerceAtLeast(0)
                val bar = "#".repeat(barLen)

                println(String.format("%-6d | %10d | %6.1f%%  | %10d | %6.1f%%  | %s", step, llmCount, llmPct, baseCount, basePct, bar))
            }
            if (llm.unsolvedCount > 0 || baseline.unsolvedCount > 0) {
                val llmUnsolvedPct = (llm.unsolvedCount.toDouble() / llm.totalGames) * 100.0
                val baseUnsolvedPct = (baseline.unsolvedCount.toDouble() / baseline.totalGames) * 100.0
                println(String.format("%-6s | %10d | %6.1f%%  | %10d | %6.1f%%  |", ">10", llm.unsolvedCount, llmUnsolvedPct, baseline.unsolvedCount, baseUnsolvedPct))
            }
        } else {
            println(String.format("%-6s | %-10s | %-8s | %s", "Steps", "LLM Count", "LLM %", "Distribution"))
            println("-------+------------+----------+----------------------------------------")
            for (step in 1..maxStep) {
                val llmCount = llm.stepDistribution[step] ?: 0
                val llmPct = (llmCount.toDouble() / llm.totalGames) * 100.0
                val barLen = (llmPct / 2.5).toInt().coerceAtLeast(0)
                val bar = "#".repeat(barLen)
                println(String.format("%-6d | %10d | %6.1f%%  | %s", step, llmCount, llmPct, bar))
            }
            if (llm.unsolvedCount > 0) {
                val llmUnsolvedPct = (llm.unsolvedCount.toDouble() / llm.totalGames) * 100.0
                println(String.format("%-6s | %10d | %6.1f%%  |", ">10", llm.unsolvedCount, llmUnsolvedPct))
            }
        }
        println("========================================================================")
    }
}

/**
 * CLI main entry point.
 */
fun main(args: Array<String>) {
    val testArgs = TestRunner.parseArgs(args) ?: return
    try {
        TestRunner.runBenchmark(testArgs)
    } catch (e: Exception) {
        System.err.println("Evaluation error: ${e.message}")
        System.exit(1)
    }
}
