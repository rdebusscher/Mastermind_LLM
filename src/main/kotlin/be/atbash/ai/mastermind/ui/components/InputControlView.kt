/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.ui.state.GameMode
import be.atbash.ai.mastermind.ui.state.GameStatus
import be.atbash.ai.mastermind.ui.state.GameUiState
import kotlin.math.roundToLong

/**
 * Bottom input and control bar supporting:
 * - Peg picking for Mode 1 secret setup and Mode 2 human guesses.
 * - AI execution controls ("Next Step", "Auto Play", speed slider, and "New Game").
 */
@Composable
fun InputControlView(
    state: GameUiState,
    onSelectDigit: (Int) -> Unit,
    onRemoveDigitAt: (Int) -> Unit,
    onClearDigits: () -> Unit,
    onConfirmSecret: () -> Unit,
    onRandomizeSecret: () -> Unit,
    onSubmitGuess: () -> Unit,
    onNextStep: () -> Unit,
    onToggleAutoPlay: () -> Unit,
    onDelayChange: (Long) -> Unit,
    onNewGame: () -> Unit,
    modifier: Modifier = Modifier
) {
    val showHumanInput = (state.mode == GameMode.HUMAN_MAKER_VS_LLM_BREAKER &&
        state.status == GameStatus.AWAITING_SECRET) ||
        (state.mode == GameMode.HUMAN_BREAKER_VS_COMPUTER_MAKER &&
            state.status == GameStatus.IN_PROGRESS)

    val showAiControls = state.mode == GameMode.HUMAN_MAKER_VS_LLM_BREAKER ||
        state.mode == GameMode.DEMO_SELF_PLAY

    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(12.dp),
        tonalElevation = 1.dp,
        shadowElevation = 2.dp
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            if (showHumanInput) {
                HumanPegPickerRow(
                    state = state,
                    onSelectDigit = onSelectDigit,
                    onRemoveDigitAt = onRemoveDigitAt,
                    onClearDigits = onClearDigits,
                    onConfirmSecret = onConfirmSecret,
                    onRandomizeSecret = onRandomizeSecret,
                    onSubmitGuess = onSubmitGuess
                )
            }

            if (showAiControls || !showHumanInput) {
                AiControlBarRow(
                    state = state,
                    showAiActions = showAiControls,
                    onNextStep = onNextStep,
                    onToggleAutoPlay = onToggleAutoPlay,
                    onDelayChange = onDelayChange,
                    onNewGame = onNewGame
                )
            }
        }
    }
}

@Composable
private fun HumanPegPickerRow(
    state: GameUiState,
    onSelectDigit: (Int) -> Unit,
    onRemoveDigitAt: (Int) -> Unit,
    onClearDigits: () -> Unit,
    onConfirmSecret: () -> Unit,
    onRandomizeSecret: () -> Unit,
    onSubmitGuess: () -> Unit
) {
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = "Pick:",
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.width(44.dp)
                )
                for (digit in Code.VALID_DIGITS) {
                    val available = digit !in state.pendingDigits &&
                        state.pendingDigits.size < Code.CODE_LENGTH
                    PegView(
                        digit = digit,
                        size = 38.dp,
                        fontSize = 15.sp,
                        enabled = available,
                        onClick = { onSelectDigit(digit) }
                    )
                }
            }

            if (state.mode == GameMode.HUMAN_MAKER_VS_LLM_BREAKER) {
                OutlinedButton(onClick = onRandomizeSecret) {
                    Text("Random Secret")
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = if (state.mode == GameMode.HUMAN_MAKER_VS_LLM_BREAKER) "Code:" else "Slot:",
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.width(44.dp)
                )
                for (i in 0 until Code.CODE_LENGTH) {
                    val digit = state.pendingDigits.getOrNull(i)
                    PegView(
                        digit = digit,
                        size = 38.dp,
                        fontSize = 15.sp,
                        highlighted = digit == null && i == state.pendingDigits.size,
                        onClick = if (digit != null) {
                            { onRemoveDigitAt(i) }
                        } else {
                            null
                        }
                    )
                }
                if (state.pendingDigits.isNotEmpty()) {
                    TextButton(onClick = onClearDigits) {
                        Text("Clear")
                    }
                }
            }

            if (state.mode == GameMode.HUMAN_MAKER_VS_LLM_BREAKER) {
                Button(
                    onClick = onConfirmSecret,
                    enabled = state.canSubmitPendingDigits
                ) {
                    Text("Set Secret")
                }
            } else {
                Button(
                    onClick = onSubmitGuess,
                    enabled = state.canSubmitPendingDigits
                ) {
                    Text("Submit Guess")
                }
            }
        }
    }
}

@Composable
private fun AiControlBarRow(
    state: GameUiState,
    showAiActions: Boolean,
    onNextStep: () -> Unit,
    onToggleAutoPlay: () -> Unit,
    onDelayChange: (Long) -> Unit,
    onNewGame: () -> Unit
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        if (showAiActions) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Button(
                    onClick = onNextStep,
                    enabled = state.canStepAi && !state.isAutoPlaying
                ) {
                    Text(if (state.isAiThinking) "Thinking..." else "Next Step")
                }

                val autoPlayActive = state.isAutoPlaying
                Button(
                    onClick = onToggleAutoPlay,
                    enabled = state.isModelLoaded && state.status == GameStatus.IN_PROGRESS,
                    colors = if (autoPlayActive) {
                        ButtonDefaults.buttonColors(containerColor = Color(0xFFD84315))
                    } else {
                        ButtonDefaults.buttonColors()
                    }
                ) {
                    Text(if (autoPlayActive) "Auto Play: ON" else "Auto Play: OFF")
                }

                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = "Speed (${state.autoPlayDelayMs} ms):",
                        style = MaterialTheme.typography.bodySmall,
                        fontWeight = FontWeight.Medium
                    )
                    Slider(
                        value = state.autoPlayDelayMs.toFloat(),
                        onValueChange = { raw ->
                            val snapped = (raw / 100f).roundToLong() * 100L
                            onDelayChange(snapped)
                        },
                        valueRange = GameUiState.MIN_AUTO_PLAY_DELAY_MS.toFloat()..
                            GameUiState.MAX_AUTO_PLAY_DELAY_MS.toFloat(),
                        modifier = Modifier.width(140.dp)
                    )
                }
            }
        } else {
            Spacer(modifier = Modifier.width(1.dp))
        }

        OutlinedButton(onClick = onNewGame) {
            Text("New Game")
        }
    }
}
