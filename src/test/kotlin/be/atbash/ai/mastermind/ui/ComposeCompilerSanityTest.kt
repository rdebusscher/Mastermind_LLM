/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.renderComposeScene
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class ComposeCompilerSanityTest {

    @Composable
    fun DummyComposable(initialValue: Int): Int {
        var count by remember { mutableStateOf(initialValue) }
        return count
    }

    @Test
    fun `compose runtime and compiler plugin are successfully configured`() {
        val state = mutableStateOf(42)
        assertEquals(42, state.value)
        state.value = 99
        assertEquals(99, state.value)
    }

    @Test
    fun `compose desktop skiko native runtime renders material3 scene headlessly`() {
        var renderedCount = -1
        val image = renderComposeScene(width = 120, height = 60) {
            MaterialTheme {
                renderedCount = DummyComposable(7)
                Text("Mastermind $renderedCount")
            }
        }
        try {
            assertEquals(7, renderedCount)
            assertEquals(120, image.width)
            assertEquals(60, image.height)
        } finally {
            image.close()
        }
    }
}
