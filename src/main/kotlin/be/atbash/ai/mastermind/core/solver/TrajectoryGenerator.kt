/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.core.solver

import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.Feedback
import be.atbash.ai.mastermind.core.Turn
import be.atbash.ai.mastermind.model.tokenizer.Tokenizer
import kotlin.random.Random

/**
 * Represents a complete Mastermind game trajectory.
 *
 * @property secret The hidden secret code.
 * @property turns The sequence of turns played.
 * @property maskedPrefixTurns Number of leading turns whose guess digits are unpredictable/suboptimal
 *                             and should be masked in training targets (default 1 for Turn 1 opening guess).
 */
data class GameTrajectory(
    val secret: Code,
    val turns: List<Turn>,
    val maskedPrefixTurns: Int = 1
) {
    val turnCount: Int get() = turns.size
    val isSolved: Boolean get() = turns.lastOrNull()?.feedback?.isSolved == true
}

/**
 * A pair of input and shifted target token IDs prepared for causal autoregressive training.
 *
 * For a sequence of tokens [T0, T1, T2, ..., Tk]:
 *   inputTokens  = [T0, T1, ..., Tk-1, PAD, ..., PAD]
 *   targetTokens = [T1, T2, ..., Tk,   -1,  ..., -1 ] (where -1 is ignoreIndex)
 */
data class TrainingSequence(
    val inputTokens: IntArray,
    val targetTokens: IntArray,
    val activeLength: Int
)

/**
 * Container holding training and validation datasets.
 */
data class Dataset(
    val train: List<TrainingSequence>,
    val validation: List<TrainingSequence>
) {
    val totalSize: Int get() = train.size + validation.size
}

/**
 * Synthetic game trajectory generator.
 *
 * Uses the information-theoretic [EntropySolver] as a teacher to generate optimal games,
 * and applies digit permutation symmetries ($S_6$) to augment the dataset into thousands
 * of balanced, diverse training trajectories.
 */
object TrajectoryGenerator {

    /**
     * Generates optimal game trajectories for all 360 secret codes.
     */
    fun generateBaseGames(
        openingGuess: Code = Code(1, 2, 3, 4),
        secrets: List<Code> = Code.ALL_POSSIBLE_CODES
    ): List<GameTrajectory> {
        val solver = EntropySolver(defaultOpeningGuess = openingGuess)
        return secrets.map { secret ->
            val turns = solver.solve(secret)
            GameTrajectory(secret = secret, turns = turns)
        }
    }

    /**
     * Applies a digit permutation $\pi \in S_6$ to a game trajectory.
     *
     * Mastermind rules are invariant under digit permutations:
     * applying $\pi$ to the secret and all guesses leaves black and white pin counts unchanged.
     *
     * @param trajectory The original game trajectory.
     * @param permutation Array of size 6 mapping digit (d) -> permutation[d - 1].
     */
    fun permuteTrajectory(trajectory: GameTrajectory, permutation: List<Int>): GameTrajectory {
        require(permutation.size == 6 && permutation.toSet().size == 6) {
            "Permutation must be a bijection of 6 distinct digits, got $permutation"
        }

        fun mapCode(code: Code): Code {
            val newDigits = code.digits.map { d -> permutation[d - 1] }
            return Code(newDigits)
        }

        val newSecret = mapCode(trajectory.secret)
        val newTurns = trajectory.turns.map { turn ->
            Turn(
                round = turn.round,
                guess = mapCode(turn.guess),
                feedback = turn.feedback // Feedback is strictly preserved under permutation
            )
        }

        return GameTrajectory(
            secret = newSecret,
            turns = newTurns,
            maskedPrefixTurns = trajectory.maskedPrefixTurns
        )
    }

    /**
     * Applies a digit permutation $\pi \in S_6$ directly to a [TrainingSequence] in token space.
     * Preserves special tokens (`[PAD]`, `[BOS]`, `[EOS]`), feedback pins, and `-1` ignore masks.
     */
    fun permuteSequence(seq: TrainingSequence, permutation: List<Int>): TrainingSequence {
        require(permutation.size == 6 && permutation.toSet().size == 6) {
            "Permutation must be a bijection of 6 distinct digits, got $permutation"
        }

        val newInput = seq.inputTokens.copyOf()
        val newTarget = seq.targetTokens.copyOf()

        for (i in 0 until seq.activeLength) {
            val inId = newInput[i]
            if (Tokenizer.isDigitToken(inId)) {
                newInput[i] = Tokenizer.digitToId(permutation[Tokenizer.idToDigit(inId) - 1])
            }
            val tgtId = newTarget[i]
            if (Tokenizer.isDigitToken(tgtId)) {
                newTarget[i] = Tokenizer.digitToId(permutation[Tokenizer.idToDigit(tgtId) - 1])
            }
        }

        return TrainingSequence(
            inputTokens = newInput,
            targetTokens = newTarget,
            activeLength = seq.activeLength
        )
    }

    /**
     * Generates a random permutation of $\{1, 2, 3, 4, 5, 6\}$.
     */
    fun randomPermutation(random: Random = Random.Default): List<Int> {
        return (1..6).toList().shuffled(random)
    }

    /**
     * Generates a longer recovery trajectory by playing [prefixTurns] random non-winning
     * guesses first, then letting [EntropySolver] solve optimally from that state.
     *
     * This exercises Turn 6–9 positions (`posEmb[31..]`) while keeping targets restricted
     * to optimal recovery moves (`maskedPrefixTurns = prefixTurns`).
     */
    fun generateRecoveryTrajectory(
        secret: Code,
        prefixTurns: Int = 3,
        random: Random = Random.Default,
        maxTurns: Int = 10
    ): GameTrajectory? {
        require(prefixTurns in 1 until maxTurns) {
            "prefixTurns ($prefixTurns) must be in 1..${maxTurns - 1}"
        }

        val solver = EntropySolver(defaultOpeningGuess = null)
        solver.reset()

        val turns = mutableListOf<Turn>()
        val nonSecretCodes = Code.ALL_POSSIBLE_CODES.filter { it != secret }

        for (round in 1..prefixTurns) {
            val guess = nonSecretCodes[random.nextInt(nonSecretCodes.size)]
            val feedback = Feedback.evaluate(secret = secret, guess = guess)
            turns.add(Turn(round = round, guess = guess, feedback = feedback))
            solver.registerFeedback(guess, feedback)
        }

        while (!solver.isSolved && solver.turnsPlayed < maxTurns) {
            val guess = solver.nextGuess()
            val feedback = Feedback.evaluate(secret = secret, guess = guess)
            turns.add(Turn(round = turns.size + 1, guess = guess, feedback = feedback))
            solver.registerFeedback(guess, feedback)
        }

        return if (solver.isSolved) {
            GameTrajectory(secret = secret, turns = turns, maskedPrefixTurns = prefixTurns)
        } else {
            null
        }
    }

    /**
     * Converts a [GameTrajectory] into a padded [TrainingSequence].
     *
     * Unpredictable tokens (feedback pins `b_t, w_t` and optionally Turn 1's opening digits
     * `d1..d4` or perturbed prefix turns) can be masked out in `targetTokens` with [ignoreIndex]
     * so they do not contribute noisy gradients to cross-entropy loss or distort next-guess
     * prediction accuracy.
     *
     * @param trajectory The game trajectory to format.
     * @param contextLen Maximum context window length (default 64).
     * @param ignoreIndex Token ID for ignored/padded positions in targetTokens (default -1).
     * @param maskFeedbackTokens Whether to mask feedback pin tokens (`0B..4B`, `0W..4W`) in targets.
     * @param maskOpeningGuess Whether to mask leading [GameTrajectory.maskedPrefixTurns] guess digits in targets.
     */
    fun trajectoryToSequence(
        trajectory: GameTrajectory,
        contextLen: Int = 64,
        ignoreIndex: Int = -1,
        maskFeedbackTokens: Boolean = true,
        maskOpeningGuess: Boolean = true
    ): TrainingSequence {
        val fullTokens = Tokenizer.encodeTurns(
            turns = trajectory.turns,
            addBos = true,
            addEosIfSolved = true
        )

        val totalTokens = fullTokens.size
        require(totalTokens <= contextLen + 1) {
            "Encoded game tokens ($totalTokens) exceed contextLen + 1 (${contextLen + 1})"
        }

        val seqLen = totalTokens - 1
        val input = IntArray(contextLen) { Tokenizer.PAD_ID }
        val target = IntArray(contextLen) { ignoreIndex }

        for (i in 0 until seqLen) {
            input[i] = fullTokens[i]
            val nextToken = fullTokens[i + 1]
            val turnIndex = i / 6
            val slotInTurn = i % 6
            val isFeedback = nextToken != Tokenizer.EOS_ID && slotInTurn >= 4
            val isMaskedPrefix = nextToken != Tokenizer.EOS_ID &&
                turnIndex < trajectory.maskedPrefixTurns &&
                slotInTurn < 4

            target[i] = if ((maskFeedbackTokens && isFeedback) || (maskOpeningGuess && isMaskedPrefix)) {
                ignoreIndex
            } else {
                nextToken
            }
        }

        return TrainingSequence(
            inputTokens = input,
            targetTokens = target,
            activeLength = seqLen
        )
    }

    /**
     * Generates a complete dataset with training and validation splits.
     *
     * Applies an independent random $S_6$ permutation to each game so all 360 opening guesses
     * are represented, and optionally mixes in longer recovery trajectories ([recoveryRatio])
     * that reach turns 6–9 to train later positional embeddings.
     *
     * @param totalGames Total number of game sequences to generate (e.g. 3600).
     * @param valRatio Fraction of games held out for validation (e.g. 0.1 for 10%).
     * @param random PRNG for reproducible dataset generation.
     * @param contextLen Maximum sequence length (default 64).
     * @param maskFeedbackTokens Whether to mask feedback pin tokens in targets (default true).
     * @param maskOpeningGuess Whether to mask leading prefix guess digits in targets (default true).
     * @param recoveryRatio Fraction of games generated as longer recovery trajectories (default 0.2).
     * @return [Dataset] containing train and validation sequences.
     */
    fun generateDataset(
        totalGames: Int = 3600,
        valRatio: Double = 0.1,
        random: Random = Random(42),
        contextLen: Int = 64,
        maskFeedbackTokens: Boolean = true,
        maskOpeningGuess: Boolean = true,
        recoveryRatio: Double = 0.2
    ): Dataset {
        require(recoveryRatio in 0.0..1.0) { "recoveryRatio must be in [0.0, 1.0], got $recoveryRatio" }

        val maxTurns = (contextLen - 1) / 6
        val baseGames = generateBaseGames()
        val numBase = baseGames.size

        val recoveryCount = (totalGames * recoveryRatio).toInt().coerceAtMost(totalGames)
        val optimalCount = totalGames - recoveryCount

        val allTrajectories = ArrayList<GameTrajectory>(totalGames)

        // 1. Optimal trajectories with independent per-game S6 permutations
        for (i in 0 until optimalCount) {
            val base = baseGames[i % numBase]
            val perm = randomPermutation(random)
            allTrajectories.add(permuteTrajectory(base, perm))
        }

        // 2. Longer recovery trajectories (up to 360 unique base recovery games, then S6-permuted)
        if (recoveryCount > 0 && maxTurns >= 6) {
            val recoveryPoolSize = minOf(recoveryCount, numBase)
            val recoveryPool = ArrayList<GameTrajectory>(recoveryPoolSize)
            val secrets = Code.ALL_POSSIBLE_CODES.shuffled(random)
            var idx = 0
            while (recoveryPool.size < recoveryPoolSize) {
                val secret = secrets[idx % secrets.size]
                val prefixTurns = 2 + (idx % 3) // 2, 3, or 4 early turns -> total ~6-9 turns
                val traj = generateRecoveryTrajectory(
                    secret = secret,
                    prefixTurns = minOf(prefixTurns, maxTurns - 1),
                    random = random,
                    maxTurns = maxTurns
                )
                if (traj != null) {
                    recoveryPool.add(traj)
                }
                idx++
            }

            for (i in 0 until recoveryCount) {
                val base = recoveryPool[i % recoveryPool.size]
                val perm = randomPermutation(random)
                allTrajectories.add(permuteTrajectory(base, perm))
            }
        } else {
            for (i in 0 until recoveryCount) {
                val base = baseGames[i % numBase]
                val perm = randomPermutation(random)
                allTrajectories.add(permuteTrajectory(base, perm))
            }
        }

        // 3. Shuffle trajectories to mix optimal, recovery, and permutations
        val shuffled = allTrajectories.shuffled(random)

        // 4. Split into train and validation sets
        val valCount = (totalGames * valRatio).toInt()
        val trainCount = totalGames - valCount

        val trainSeqs = shuffled.take(trainCount).map {
            trajectoryToSequence(
                trajectory = it,
                contextLen = contextLen,
                maskFeedbackTokens = maskFeedbackTokens,
                maskOpeningGuess = maskOpeningGuess
            )
        }
        val valSeqs = shuffled.drop(trainCount).map {
            trajectoryToSequence(
                trajectory = it,
                contextLen = contextLen,
                maskFeedbackTokens = maskFeedbackTokens,
                maskOpeningGuess = maskOpeningGuess
            )
        }

        return Dataset(train = trainSeqs, validation = valSeqs)
    }
}
