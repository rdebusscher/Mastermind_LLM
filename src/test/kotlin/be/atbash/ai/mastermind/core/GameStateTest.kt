/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.core

import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows

class GameStateTest {

    @Test
    fun `new game initializes with clean state`() {
        val game = GameState.newGame(secret = Code(1, 2, 3, 4))
        assertEquals(0, game.turnCount)
        assertFalse(game.isGameOver)
        assertFalse(game.isSolved)
        assertFalse(game.isLost)
    }

    @Test
    fun `recording turns updates state and detects win`() {
        val secret = Code(1, 2, 3, 4)
        var game = GameState.newGame(secret = secret)

        game = game.recordTurn(Code(5, 6, 1, 2))
        assertEquals(1, game.turnCount)
        assertFalse(game.isGameOver)

        game = game.recordTurn(Code(1, 2, 3, 4))
        assertEquals(2, game.turnCount)
        assertTrue(game.isSolved)
        assertTrue(game.isGameOver)
        assertFalse(game.isLost)

        assertThrows<IllegalStateException> {
            game.recordTurn(Code(4, 3, 2, 1))
        }
    }

    @Test
    fun `reaching max turns marks game as lost`() {
        val secret = Code(1, 2, 3, 4)
        var game = GameState.newGame(secret = secret, maxTurns = 3)

        game = game.recordTurn(Code(6, 5, 4, 3))
        game = game.recordTurn(Code(6, 5, 4, 2))
        game = game.recordTurn(Code(6, 5, 4, 1))

        assertEquals(3, game.turnCount)
        assertTrue(game.isGameOver)
        assertFalse(game.isSolved)
        assertTrue(game.isLost)
    }
}
