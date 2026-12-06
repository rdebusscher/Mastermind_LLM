/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.core

/**
 * Represents a single turn in a Mastermind game.
 *
 * @property round The 1-based turn number (e.g. 1, 2, 3...).
 * @property guess The 4-digit code guessed by the player.
 * @property feedback The black and white pin feedback received for the guess.
 */
data class Turn(
    val round: Int,
    val guess: Code,
    val feedback: Feedback
)

/**
 * Immutable state of an active or completed Mastermind game.
 *
 * @property secret The secret code to be guessed (null if hidden/unknown to the player).
 * @property turns The history of turns played so far.
 * @property maxTurns Maximum allowed turns before the game is lost (default 10).
 */
data class GameState(
    val secret: Code? = null,
    val turns: List<Turn> = emptyList(),
    val maxTurns: Int = DEFAULT_MAX_TURNS
) {
    /**
     * True if the last turn was solved (4 Black pins).
     */
    val isSolved: Boolean
        get() = turns.lastOrNull()?.feedback?.isSolved == true

    /**
     * True if the game has ended (either solved or maximum turns reached).
     */
    val isGameOver: Boolean
        get() = isSolved || turns.size >= maxTurns

    /**
     * True if the maximum turns were reached without solving the secret code.
     */
    val isLost: Boolean
        get() = !isSolved && turns.size >= maxTurns

    /**
     * The number of turns played so far.
     */
    val turnCount: Int
        get() = turns.size

    /**
     * Records a new turn with the given [guess] and [feedback].
     */
    fun recordTurn(guess: Code, feedback: Feedback): GameState {
        check(!isGameOver) { "Cannot record a turn on a completed game." }
        val newTurn = Turn(round = turns.size + 1, guess = guess, feedback = feedback)
        return copy(turns = turns + newTurn)
    }

    /**
     * Records a new turn with the given [guess], evaluating feedback automatically against [secret].
     */
    fun recordTurn(guess: Code): GameState {
        val s = checkNotNull(secret) { "Secret code must be provided to evaluate feedback automatically." }
        val feedback = Feedback.evaluate(secret = s, guess = guess)
        return recordTurn(guess, feedback)
    }

    companion object {
        const val DEFAULT_MAX_TURNS = 10

        fun newGame(secret: Code? = null, maxTurns: Int = DEFAULT_MAX_TURNS): GameState {
            return GameState(secret = secret, maxTurns = maxTurns)
        }
    }
}
