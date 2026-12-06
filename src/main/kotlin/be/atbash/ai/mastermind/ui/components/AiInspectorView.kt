/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import be.atbash.ai.mastermind.ui.state.GameStatus
import be.atbash.ai.mastermind.ui.state.GameUiState
import kotlin.math.roundToInt

/**
 * Right-hand inspector panel showing model metadata, current prompt tokens,
 * per-slot digit probabilities for the LLM's move, and candidate metrics.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun AiInspectorView(
    state: GameUiState,
    onSelectSlot: (Int) -> Unit,
    onTemperatureChange: (Float) -> Unit,
    onLoadModelClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(12.dp),
        tonalElevation = 1.dp,
        shadowElevation = 2.dp
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "AI Inspection",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold
                )
                OutlinedButton(onClick = onLoadModelClick) {
                    Text(if (state.isModelLoaded) "Switch Model" else "Load Model")
                }
            }

            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                MetadataRow("Model", state.modelName)
                MetadataRow(
                    "Parameters",
                    if (state.isModelLoaded) "%,d".format(state.parameterCount) else "-"
                )
                MetadataRow(
                    "Candidates",
                    "${state.remainingCandidatesCount} / 360"
                )
                MetadataRow(
                    "Step Count",
                    "${state.gameState.turnCount} / ${state.gameState.maxTurns}"
                )
                MetadataRow(
                    "Result",
                    when (state.status) {
                        GameStatus.AWAITING_SECRET -> "Awaiting Secret"
                        GameStatus.IN_PROGRESS -> if (state.isAiThinking) "Thinking..." else "In Progress"
                        GameStatus.SOLVED -> "SOLVED!"
                        GameStatus.LOST -> "LOST"
                    }
                )
            }

            Column {
                val tempLabel = if (state.temperature <= 0.01f) {
                    "Temperature: 0.00 (Greedy)"
                } else {
                    "Temperature: %.2f".format(state.temperature)
                }
                Text(
                    text = tempLabel,
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Slider(
                    value = state.temperature.coerceIn(0f, 1.5f),
                    onValueChange = { raw ->
                        val stepped = (raw * 20f).roundToInt() / 20f
                        onTemperatureChange(stepped)
                    },
                    valueRange = 0f..1.5f
                )
            }

            HorizontalDivider()

            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    text = "Current Prompt Tokens (${state.currentPromptTokens.size})",
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.SemiBold
                )
                FlowRow(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f))
                        .padding(8.dp),
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    state.currentPromptTokens.forEach { token ->
                        TokenChip(token)
                    }
                }
            }

            HorizontalDivider()

            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    text = "LLM Slot Probabilities",
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.SemiBold
                )

                val prediction = state.lastPrediction
                if (prediction == null) {
                    Text(
                        text = "Run an AI step to inspect next-digit probabilities.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                } else {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        prediction.slots.forEach { slot ->
                            FilterChip(
                                selected = state.inspectedSlotIndex == slot.slotIndex,
                                onClick = { onSelectSlot(slot.slotIndex) },
                                label = {
                                    Text(
                                        text = "S${slot.slotIndex + 1}:${slot.chosenDigit}",
                                        fontSize = 12.sp
                                    )
                                }
                            )
                        }
                    }

                    val inspectedSlot = prediction.slots.getOrNull(state.inspectedSlotIndex)
                        ?: prediction.slots.firstOrNull()

                    if (inspectedSlot != null) {
                        val probs = inspectedSlot.digitProbabilities
                        val rankedDigits = (1..6).sortedByDescending { d -> probs[d - 1] }

                        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            rankedDigits.forEach { digit ->
                                val prob = probs[digit - 1].coerceIn(0f, 1f)
                                val isChosen = digit == inspectedSlot.chosenDigit
                                ProbabilityBarRow(
                                    digit = digit,
                                    probability = prob,
                                    isChosen = isChosen
                                )
                            }
                        }
                    }
                }
            }

            Spacer(modifier = Modifier.height(4.dp))
        }
    }
}

@Composable
private fun MetadataRow(label: String, value: String) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
        Text(
            text = value,
            style = MaterialTheme.typography.bodySmall,
            fontWeight = FontWeight.SemiBold
        )
    }
}

@Composable
private fun TokenChip(token: String) {
    val bgColor = when {
        token == "[BOS]" || token == "[EOS]" || token == "[PAD]" -> Color(0xFF455A64)
        token.endsWith("B") -> Color(0xFF212121)
        token.endsWith("W") -> Color(0xFF78909C)
        else -> {
            val d = token.toIntOrNull()
            if (d != null && d in 1..6) PegColors.colorForDigit(d) else Color(0xFF607D8B)
        }
    }
    val textColor = if (token == "4") Color(0xFF212121) else Color.White

    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(4.dp))
            .background(bgColor)
            .padding(horizontal = 6.dp, vertical = 2.dp)
    ) {
        Text(
            text = token,
            color = textColor,
            fontSize = 11.sp,
            fontFamily = FontFamily.Monospace,
            fontWeight = FontWeight.Bold
        )
    }
}

@Composable
private fun ProbabilityBarRow(
    digit: Int,
    probability: Float,
    isChosen: Boolean
) {
    val pct = (probability * 100f).roundToInt()
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        PegView(digit = digit, size = 22.dp, fontSize = 11.sp, highlighted = isChosen)

        Box(
            modifier = Modifier
                .weight(1f)
                .height(14.dp)
                .clip(RoundedCornerShape(4.dp))
                .background(MaterialTheme.colorScheme.surfaceVariant)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxHeight()
                    .fillMaxWidth(probability)
                    .clip(RoundedCornerShape(4.dp))
                    .background(
                        if (isChosen) PegColors.colorForDigit(digit)
                        else PegColors.colorForDigit(digit).copy(alpha = 0.55f)
                    )
            )
        }

        Text(
            text = "%3d%%".format(pct),
            modifier = Modifier.width(38.dp),
            fontSize = 12.sp,
            fontFamily = FontFamily.Monospace,
            fontWeight = if (isChosen) FontWeight.Bold else FontWeight.Normal
        )
    }
}
