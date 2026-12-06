/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.Turn
import be.atbash.ai.mastermind.ui.state.GameMode
import be.atbash.ai.mastermind.ui.state.GameStatus
import be.atbash.ai.mastermind.ui.state.GameUiState

/**
 * Displays the secret code bar and scrollable Mastermind turn history with pegs and 2x2 feedback pins.
 */
@Composable
fun BoardView(
    state: GameUiState,
    onToggleRevealSecret: () -> Unit,
    modifier: Modifier = Modifier
) {
    val listState = rememberLazyListState()
    val turns = state.gameState.turns

    LaunchedEffect(turns.size) {
        if (turns.isNotEmpty()) {
            listState.animateScrollToItem(turns.lastIndex)
        }
    }

    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(12.dp),
        tonalElevation = 1.dp,
        shadowElevation = 2.dp
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(16.dp)
        ) {
            SecretRow(
                state = state,
                onToggleRevealSecret = onToggleRevealSecret
            )

            Spacer(modifier = Modifier.height(12.dp))
            HorizontalDivider()
            Spacer(modifier = Modifier.height(12.dp))

            if (turns.isEmpty()) {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    contentAlignment = Alignment.Center
                ) {
                    val hint = when {
                        state.mode == GameMode.HUMAN_MAKER_VS_LLM_BREAKER &&
                            state.status == GameStatus.AWAITING_SECRET ->
                            "Select 4 distinct digits below (or click Random Secret) for the AI to crack."
                        state.mode == GameMode.HUMAN_MAKER_VS_LLM_BREAKER ->
                            "Secret locked in! Click \"Next AI Step\" or enable \"Auto Play\"."
                        state.mode == GameMode.HUMAN_BREAKER_VS_COMPUTER_MAKER ->
                            "Pick 4 distinct pegs below and submit your first guess."
                        !state.isModelLoaded ->
                            "Load a trained model JSON file to start Live Demo self-play."
                        else ->
                            "Starting LLM self-play..."
                    }
                    Text(
                        text = hint,
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            } else {
                LazyColumn(
                    state = listState,
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    items(turns, key = { it.round }) { turn ->
                        TurnRow(turn = turn)
                    }
                }
            }

            if (state.isGameOver) {
                Spacer(modifier = Modifier.height(10.dp))
                ResultBanner(state)
            }
        }
    }
}

@Composable
private fun SecretRow(
    state: GameUiState,
    onToggleRevealSecret: () -> Unit
) {
    val secret = state.gameState.secret
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.55f))
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                text = "Secret:",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold
            )

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for (i in 0 until Code.CODE_LENGTH) {
                    when {
                        secret == null -> {
                            val pendingDigit = state.pendingDigits.getOrNull(i)
                            PegView(digit = pendingDigit, size = 38.dp)
                        }
                        state.isSecretRevealed -> {
                            PegView(digit = secret[i], size = 38.dp)
                        }
                        else -> {
                            PegView(digit = null, hidden = true, size = 38.dp)
                        }
                    }
                }
            }
        }

        if (secret != null) {
            OutlinedButton(onClick = onToggleRevealSecret) {
                Text(if (state.isSecretRevealed) "Hide" else "Reveal")
            }
        }
    }
}

@Composable
private fun TurnRow(turn: Turn) {
    val isSolved = turn.feedback.isSolved
    val bgColor = if (isSolved) {
        Color(0xFF43A047).copy(alpha = 0.12f)
    } else {
        MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.35f)
    }
    val borderColor = if (isSolved) {
        Color(0xFF43A047).copy(alpha = 0.6f)
    } else {
        Color.Transparent
    }

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(bgColor)
            .border(1.dp, borderColor, RoundedCornerShape(10.dp))
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                text = "Turn ${turn.round}",
                modifier = Modifier.width(64.dp),
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold
            )

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for (digit in turn.guess.digits) {
                    PegView(digit = digit, size = 36.dp, fontSize = 15.sp)
                }
            }
        }

        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                text = turn.feedback.toString(),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            PinGridView(feedback = turn.feedback)
            if (isSolved) {
                Text(
                    text = "WIN!",
                    color = Color(0xFF2E7D32),
                    fontWeight = FontWeight.ExtraBold,
                    style = MaterialTheme.typography.labelLarge
                )
            }
        }
    }
}

@Composable
private fun ResultBanner(state: GameUiState) {
    val solved = state.status == GameStatus.SOLVED
    val bannerColor = if (solved) Color(0xFFE8F5E9) else Color(0xFFFFEBEE)
    val textColor = if (solved) Color(0xFF1B5E20) else Color(0xFFB71C1C)
    val message = if (solved) {
        "Solved in ${state.gameState.turnCount} turn(s)!"
    } else {
        "Out of turns (${state.gameState.maxTurns}). Secret was ${state.gameState.secret}."
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(bannerColor)
            .padding(horizontal = 12.dp, vertical = 8.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(
            text = message,
            color = textColor,
            fontWeight = FontWeight.Bold,
            style = MaterialTheme.typography.bodyMedium
        )
    }
}
