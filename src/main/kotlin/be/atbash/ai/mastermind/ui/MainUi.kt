/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.rememberWindowState
import be.atbash.ai.mastermind.ui.components.AiInspectorView
import be.atbash.ai.mastermind.ui.components.BoardView
import be.atbash.ai.mastermind.ui.components.HeaderBar
import be.atbash.ai.mastermind.ui.components.InputControlView
import be.atbash.ai.mastermind.ui.state.GameViewModel
import java.awt.FileDialog
import java.awt.Frame
import java.io.File

private val MastermindColorScheme = lightColorScheme(
    primary = Color(0xFF1565C0),
    secondary = Color(0xFF2E7D32),
    surface = Color(0xFFFAFAFA),
    background = Color(0xFFF0F4F8),
    surfaceVariant = Color(0xFFE3EAF2)
)

/**
 * Root Compose Desktop application entry point.
 */
fun main() = application {
    val viewModel = remember { GameViewModel() }
    val windowState = rememberWindowState(size = DpSize(1120.dp, 760.dp))

    LaunchedEffect(Unit) {
        viewModel.loadDefaultModelIfPresent()
    }

    DisposableEffect(Unit) {
        onDispose {
            viewModel.dispose()
        }
    }

    Window(
        onCloseRequest = {
            viewModel.dispose()
            exitApplication()
        },
        state = windowState,
        title = "Mastermind LLM"
    ) {
        MastermindAppContent(
            viewModel = viewModel,
            onRequestLoadModel = {
                val chosenFile = promptForModelFile()
                if (chosenFile != null) {
                    viewModel.loadModel(chosenFile)
                }
            }
        )
    }
}

/**
 * Reusable top-level Compose UI layout bound to [GameViewModel] via Unidirectional Data Flow.
 */
@Composable
fun MastermindAppContent(
    viewModel: GameViewModel,
    onRequestLoadModel: () -> Unit = {}
) {
    val state by viewModel.uiState.collectAsState()

    MaterialTheme(colorScheme = MastermindColorScheme) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(MaterialTheme.colorScheme.background)
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            HeaderBar(
                state = state,
                onSelectMode = viewModel::selectMode,
                onNewGame = viewModel::newGame,
                onLoadModel = onRequestLoadModel
            )

            if (state.errorMessage != null) {
                ErrorBanner(
                    message = state.errorMessage!!,
                    onDismiss = viewModel::clearError
                )
            }

            Row(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight(),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    BoardView(
                        state = state,
                        onToggleRevealSecret = viewModel::toggleSecretRevealed,
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth()
                    )

                    InputControlView(
                        state = state,
                        onSelectDigit = viewModel::selectDigit,
                        onRemoveDigitAt = viewModel::removeDigitAt,
                        onClearDigits = viewModel::clearPendingDigits,
                        onConfirmSecret = viewModel::confirmPendingSecret,
                        onRandomizeSecret = viewModel::randomizeSecret,
                        onSubmitGuess = viewModel::submitHumanGuess,
                        onNextStep = { viewModel.stepAi() },
                        onToggleAutoPlay = viewModel::toggleAutoPlay,
                        onDelayChange = viewModel::setAutoPlayDelay,
                        onNewGame = viewModel::newGame
                    )
                }

                AiInspectorView(
                    state = state,
                    onSelectSlot = viewModel::selectInspectedSlot,
                    onTemperatureChange = viewModel::setTemperature,
                    onLoadModelClick = onRequestLoadModel,
                    modifier = Modifier
                        .width(340.dp)
                        .fillMaxHeight()
                )
            }
        }
    }
}

@Composable
private fun ErrorBanner(
    message: String,
    onDismiss: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(Color(0xFFFFEBEE))
            .padding(horizontal = 12.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(
            text = message,
            color = Color(0xFFB71C1C),
            style = MaterialTheme.typography.bodySmall,
            modifier = Modifier.weight(1f)
        )
        TextButton(onClick = onDismiss) {
            Text("Dismiss")
        }
    }
}

private fun promptForModelFile(): File? {
    val dialog = FileDialog(null as Frame?, "Select Mastermind Model JSON", FileDialog.LOAD).apply {
        setFilenameFilter { _, name -> name.endsWith(".json", ignoreCase = true) }
        isVisible = true
    }
    val dir = dialog.directory ?: return null
    val file = dialog.file ?: return null
    return File(dir, file)
}
