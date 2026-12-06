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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import be.atbash.ai.mastermind.core.Feedback

private enum class PinState {
    BLACK,
    WHITE,
    EMPTY
}

private object PinColors {
    val blackCore = Color(0xFF212121)
    val blackHighlight = Color(0xFF616161)
    val whiteFill = Color(0xFFECEFF1)
    val whiteBorder = Color(0xFF455A64)
    val emptyBorder = Color(0xFF78909C)
    val gridContainer = Color(0xFFE0E5E9)
}

/**
 * 2x2 grid displaying Black (exact match), White (misplaced match), and Empty feedback pins.
 */
@Composable
fun PinGridView(
    feedback: Feedback,
    modifier: Modifier = Modifier,
    pinSize: Dp = 13.dp
) {
    val pins = buildList(4) {
        repeat(feedback.black) { add(PinState.BLACK) }
        repeat(feedback.white) { add(PinState.WHITE) }
        while (size < 4) add(PinState.EMPTY)
    }

    Column(
        modifier = modifier
            .clip(RoundedCornerShape(8.dp))
            .background(PinColors.gridContainer)
            .padding(6.dp),
        verticalArrangement = Arrangement.spacedBy(5.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Row(horizontalArrangement = Arrangement.spacedBy(5.dp)) {
            PinDot(pins[0], pinSize)
            PinDot(pins[1], pinSize)
        }
        Row(horizontalArrangement = Arrangement.spacedBy(5.dp)) {
            PinDot(pins[2], pinSize)
            PinDot(pins[3], pinSize)
        }
    }
}

@Composable
private fun PinDot(state: PinState, size: Dp) {
    when (state) {
        PinState.BLACK -> {
            Box(
                modifier = Modifier
                    .size(size)
                    .clip(CircleShape)
                    .background(
                        Brush.radialGradient(
                            colors = listOf(PinColors.blackHighlight, PinColors.blackCore)
                        )
                    )
                    .border(1.dp, Color.Black, CircleShape)
            )
        }
        PinState.WHITE -> {
            Box(
                modifier = Modifier
                    .size(size)
                    .clip(CircleShape)
                    .background(PinColors.whiteFill)
                    .border(1.5.dp, PinColors.whiteBorder, CircleShape)
            )
        }
        PinState.EMPTY -> {
            Box(
                modifier = Modifier
                    .size(size)
                    .clip(CircleShape)
                    .background(PinColors.emptyBorder.copy(alpha = 0.15f))
                    .border(1.dp, PinColors.emptyBorder, CircleShape)
            )
        }
    }
}
