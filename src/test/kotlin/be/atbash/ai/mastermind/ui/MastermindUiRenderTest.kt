/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.ui

import androidx.compose.ui.renderComposeScene
import be.atbash.ai.mastermind.core.Code
import be.atbash.ai.mastermind.core.Feedback
import be.atbash.ai.mastermind.model.generator.MastermindLlmPlayer
import be.atbash.ai.mastermind.model.transformer.TransformerConfig
import be.atbash.ai.mastermind.model.transformer.TransformerWeights
import be.atbash.ai.mastermind.ui.components.PegView
import be.atbash.ai.mastermind.ui.components.PinGridView
import be.atbash.ai.mastermind.ui.state.GameMode
import be.atbash.ai.mastermind.ui.state.GameViewModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.random.Random

class MastermindUiRenderTest {

    private fun createTestPlayer(): MastermindLlmPlayer {
        val config = TransformerConfig(
            vocabSize = 19,
            contextLen = 64,
            embDim = 8,
            numHeads = 2,
            ffDim = 16,
            numLayers = 1
        )
        val weights = TransformerWeights.create(config, Random(42))
        return MastermindLlmPlayer(config, weights, temperature = 0.0f, random = Random(42))
    }

    @Test
    fun `full MastermindAppContent renders cleanly across modes with AI inspector data`() = runBlocking {
        val vm = GameViewModel(
            initialMode = GameMode.HUMAN_MAKER_VS_LLM_BREAKER,
            inferenceDispatcher = Dispatchers.Unconfined,
            ioDispatcher = Dispatchers.Unconfined,
            autoStartDemo = false,
            random = Random(7)
        )
        try {
            vm.setPlayer(createTestPlayer(), "render-test-model.json")
            vm.setSecret(Code(1, 2, 3, 4))
            assertTrue(vm.performAiStep())

            val mode1Image = renderComposeScene(width = 1120, height = 760) {
                MastermindAppContent(viewModel = vm)
            }
            try {
                assertEquals(1120, mode1Image.width)
                assertEquals(760, mode1Image.height)
            } finally {
                mode1Image.close()
            }

            vm.selectMode(GameMode.HUMAN_BREAKER_VS_COMPUTER_MAKER)
            vm.selectDigit(1)
            vm.selectDigit(3)
            val mode2Image = renderComposeScene(width = 1120, height = 760) {
                MastermindAppContent(viewModel = vm)
            }
            try {
                assertEquals(1120, mode2Image.width)
                assertEquals(760, mode2Image.height)
            } finally {
                mode2Image.close()
            }
        } finally {
            vm.dispose()
        }
    }

    @Test
    fun `peg and pin grid components render cleanly for all variants`() {
        val pegImage = renderComposeScene(width = 64, height = 64) {
            PegView(digit = 4, highlighted = true)
        }
        try {
            assertEquals(64, pegImage.width)
            assertEquals(64, pegImage.height)
        } finally {
            pegImage.close()
        }

        val pinImage = renderComposeScene(width = 64, height = 64) {
            PinGridView(feedback = Feedback(black = 2, white = 1))
        }
        try {
            assertEquals(64, pinImage.width)
            assertEquals(64, pinImage.height)
        } finally {
            pinImage.close()
        }
    }
}
