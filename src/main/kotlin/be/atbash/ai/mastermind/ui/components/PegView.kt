/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * Peg color palette matching the Compose UI specification (digits 1..6).
 */
object PegColors {
    val digit1 = Color(0xFFE53935) // Crimson Red
    val digit2 = Color(0xFF1E88E5) // Royal Blue
    val digit3 = Color(0xFF43A047) // Forest Green
    val digit4 = Color(0xFFFDD835) // Amber Yellow
    val digit5 = Color(0xFFFB8C00) // Deep Orange
    val digit6 = Color(0xFF8E24AA) // Rich Purple

    val emptyFill = Color(0xFFCFD8DC)
    val emptyBorder = Color(0xFF90A4AE)
    val hiddenFill = Color(0xFF37474F)
    val hiddenBorder = Color(0xFF546E7A)

    fun colorForDigit(digit: Int): Color = when (digit) {
        1 -> digit1
        2 -> digit2
        3 -> digit3
        4 -> digit4
        5 -> digit5
        6 -> digit6
        else -> emptyFill
    }

    fun textColorForDigit(digit: Int): Color = when (digit) {
        4 -> Color(0xFF212121) // Dark text on Amber Yellow for contrast
        in 1..6 -> Color.White
        else -> Color(0xFF455A64)
    }
}

/**
 * Circular Mastermind peg representing a digit (1..6), an empty slot (null),
 * or a concealed secret peg (hidden = true).
 */
@Composable
fun PegView(
    digit: Int?,
    modifier: Modifier = Modifier,
    size: Dp = 40.dp,
    fontSize: TextUnit = 16.sp,
    hidden: Boolean = false,
    enabled: Boolean = true,
    highlighted: Boolean = false,
    onClick: (() -> Unit)? = null
) {
    val shape = CircleShape
    val clickModifier = if (onClick != null && enabled) {
        Modifier.clickable(onClick = onClick)
    } else {
        Modifier
    }

    when {
        hidden -> {
            Box(
                modifier = modifier
                    .size(size)
                    .shadow(2.dp, shape)
                    .clip(shape)
                    .background(PegColors.hiddenFill)
                    .border(2.dp, PegColors.hiddenBorder, shape)
                    .then(clickModifier),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = "?",
                    color = Color.White,
                    fontSize = fontSize,
                    fontWeight = FontWeight.Bold
                )
            }
        }
        digit == null -> {
            Box(
                modifier = modifier
                    .size(size)
                    .clip(shape)
                    .background(PegColors.emptyFill.copy(alpha = 0.45f))
                    .border(
                        width = if (highlighted) 2.5.dp else 1.5.dp,
                        color = if (highlighted) Color(0xFF1E88E5) else PegColors.emptyBorder,
                        shape = shape
                    )
                    .then(clickModifier),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = "·",
                    color = PegColors.emptyBorder,
                    fontSize = fontSize,
                    fontWeight = FontWeight.Bold
                )
            }
        }
        else -> {
            val baseColor = PegColors.colorForDigit(digit)
            val alpha = if (enabled) 1f else 0.35f
            val borderColor = if (highlighted) Color(0xFF111111) else baseColor.copy(alpha = alpha * 0.85f)
            val gradient = Brush.radialGradient(
                colors = listOf(
                    baseColor.copy(alpha = alpha),
                    baseColor.copy(alpha = alpha * 0.82f)
                )
            )
            Box(
                modifier = modifier
                    .size(size)
                    .shadow(if (enabled) 3.dp else 0.dp, shape)
                    .clip(shape)
                    .background(gradient)
                    .border(if (highlighted) 2.5.dp else 1.dp, borderColor, shape)
                    .then(clickModifier),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = digit.toString(),
                    color = PegColors.textColorForDigit(digit).copy(alpha = if (enabled) 1f else 0.55f),
                    fontSize = fontSize,
                    fontWeight = FontWeight.Bold
                )
            }
        }
    }
}
