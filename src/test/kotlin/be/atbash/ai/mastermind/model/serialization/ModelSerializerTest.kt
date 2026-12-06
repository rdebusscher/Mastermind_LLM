/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.serialization

import be.atbash.ai.mastermind.model.transformer.TransformerConfig
import be.atbash.ai.mastermind.model.transformer.TransformerWeights
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows
import java.io.File
import kotlin.random.Random

class ModelSerializerTest {

    private val delta = 1e-5f

    private val config = TransformerConfig(
        vocabSize = 19,
        contextLen = 32,
        embDim = 16,
        numHeads = 2,
        ffDim = 32,
        numLayers = 2
    )

    @Test
    fun `serialize and deserialize model checkpoint roundtrip`() {
        val rng = Random(42)
        val originalWeights = TransformerWeights.create(config, rng)

        val json = ModelSerializer.toJson(config, originalWeights)
        assertNotNull(json)
        assertTrue(json.contains("\"config\""))
        assertTrue(json.contains("\"weights\""))
        assertTrue(json.contains("\"blocks\""))

        val checkpoint = ModelSerializer.fromJson(json)

        // Verify config
        assertEquals(config, checkpoint.config)

        // Verify all weights
        val origArrays = originalWeights.allParameterArrays()
        val loadedArrays = checkpoint.weights.allParameterArrays()
        assertEquals(origArrays.size, loadedArrays.size)

        for (i in origArrays.indices) {
            assertArrayEquals(
                origArrays[i],
                loadedArrays[i],
                delta,
                "Mismatch in parameter array index $i"
            )
        }
    }

    @Test
    fun `saveToFile and loadFromFile from disk`() {
        val rng = Random(101)
        val originalWeights = TransformerWeights.create(config, rng)
        val tempFile = File.createTempFile("mastermind-test-model", ".json")
        tempFile.deleteOnExit()

        try {
            ModelSerializer.saveToFile(tempFile, config, originalWeights)
            assertTrue(tempFile.exists())
            assertTrue(tempFile.length() > 0)

            val checkpoint = ModelSerializer.loadFromFile(tempFile)
            assertEquals(config, checkpoint.config)
            assertEquals(originalWeights.totalParameterCount, checkpoint.weights.totalParameterCount)

            assertArrayEquals(originalWeights.tokEmb, checkpoint.weights.tokEmb, delta)
            assertArrayEquals(originalWeights.headW, checkpoint.weights.headW, delta)
            assertArrayEquals(originalWeights.headB, checkpoint.weights.headB, delta)
        } finally {
            tempFile.delete()
        }
    }

    @Test
    fun `deserializer rejects invalid and malformed JSON`() {
        assertThrows<IllegalArgumentException> {
            ModelSerializer.fromJson("{ \"invalid\": 123 }")
        }

        assertThrows<IllegalArgumentException> {
            ModelSerializer.fromJson("{ \"config\": { \"vocabSize\": 19 } }") // missing weights
        }

        assertThrows<IllegalArgumentException> {
            ModelSerializer.fromJson("Not valid JSON at all")
        }
    }
}
