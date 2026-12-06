/*
 * Copyright (c) 2026 Rudy De Busscher (Atbash)
 * SPDX-License-Identifier: MIT
 */

package be.atbash.ai.mastermind.model.serialization

import be.atbash.ai.mastermind.model.transformer.BlockWeights
import be.atbash.ai.mastermind.model.transformer.FeedForward
import be.atbash.ai.mastermind.model.transformer.MultiHeadAttention
import be.atbash.ai.mastermind.model.transformer.TransformerConfig
import be.atbash.ai.mastermind.model.transformer.TransformerWeights
import java.io.File
import java.io.StringWriter

/**
 * Encapsulates a model configuration and its weights.
 */
data class ModelCheckpoint(
    val config: TransformerConfig,
    val weights: TransformerWeights
)

/**
 * Self-contained, dependency-free JSON serializer and deserializer for Transformer models.
 *
 * Saves and loads model configuration and weights to/from standard human-readable JSON files,
 * matching the architecture format defined in w3cj/how-llms-work.
 */
object ModelSerializer {

    // ─── Serialization ────────────────────────────────────────────────────────

    /**
     * Serializes a [ModelCheckpoint] to a JSON string.
     */
    fun toJson(checkpoint: ModelCheckpoint): String {
        return toJson(checkpoint.config, checkpoint.weights)
    }

    /**
     * Serializes a [TransformerConfig] and [TransformerWeights] to a JSON string.
     */
    fun toJson(config: TransformerConfig, weights: TransformerWeights): String {
        val sw = StringWriter()
        sw.append("{\n")

        // Config section
        sw.append("  \"config\": {\n")
        sw.append("    \"vocabSize\": ${config.vocabSize},\n")
        sw.append("    \"contextLen\": ${config.contextLen},\n")
        sw.append("    \"embDim\": ${config.embDim},\n")
        sw.append("    \"numHeads\": ${config.numHeads},\n")
        sw.append("    \"ffDim\": ${config.ffDim},\n")
        sw.append("    \"numLayers\": ${config.numLayers}\n")
        sw.append("  },\n")

        // Weights section
        sw.append("  \"weights\": {\n")
        appendArray(sw, "tokEmb", weights.tokEmb, indent = 4)
        sw.append(",\n")
        appendArray(sw, "posEmb", weights.posEmb, indent = 4)
        sw.append(",\n")

        // Blocks array
        sw.append("    \"blocks\": [\n")
        for (b in weights.blocks.indices) {
            val block = weights.blocks[b]
            sw.append("      {\n")
            appendArray(sw, "ln1Gamma", block.ln1Gamma, indent = 8); sw.append(",\n")
            appendArray(sw, "ln1Beta", block.ln1Beta, indent = 8); sw.append(",\n")
            appendArray(sw, "wQ", block.attn.wQ, indent = 8); sw.append(",\n")
            appendArray(sw, "bQ", block.attn.bQ, indent = 8); sw.append(",\n")
            appendArray(sw, "wK", block.attn.wK, indent = 8); sw.append(",\n")
            appendArray(sw, "bK", block.attn.bK, indent = 8); sw.append(",\n")
            appendArray(sw, "wV", block.attn.wV, indent = 8); sw.append(",\n")
            appendArray(sw, "bV", block.attn.bV, indent = 8); sw.append(",\n")
            appendArray(sw, "wO", block.attn.wO, indent = 8); sw.append(",\n")
            appendArray(sw, "bO", block.attn.bO, indent = 8); sw.append(",\n")
            appendArray(sw, "ln2Gamma", block.ln2Gamma, indent = 8); sw.append(",\n")
            appendArray(sw, "ln2Beta", block.ln2Beta, indent = 8); sw.append(",\n")
            appendArray(sw, "ff1W", block.ffn.w1, indent = 8); sw.append(",\n")
            appendArray(sw, "ff1B", block.ffn.b1, indent = 8); sw.append(",\n")
            appendArray(sw, "ff2W", block.ffn.w2, indent = 8); sw.append(",\n")
            appendArray(sw, "ff2B", block.ffn.b2, indent = 8, trailingComma = false)
            sw.append("\n      }")
            if (b < weights.blocks.size - 1) sw.append(",")
            sw.append("\n")
        }
        sw.append("    ],\n")

        appendArray(sw, "lnFGamma", weights.lnFGamma, indent = 4); sw.append(",\n")
        appendArray(sw, "lnFBeta", weights.lnFBeta, indent = 4); sw.append(",\n")
        appendArray(sw, "headW", weights.headW, indent = 4); sw.append(",\n")
        appendArray(sw, "headB", weights.headB, indent = 4, trailingComma = false)
        sw.append("\n  }\n")
        sw.append("}\n")

        return sw.toString()
    }

    private fun appendArray(
        sw: StringWriter,
        name: String,
        array: FloatArray,
        indent: Int,
        trailingComma: Boolean = true
    ) {
        val pad = " ".repeat(indent)
        sw.append("$pad\"$name\": [")
        for (i in array.indices) {
            sw.append(array[i].toString())
            if (i < array.size - 1) sw.append(", ")
        }
        sw.append("]")
        if (trailingComma) sw.append("")
    }

    /**
     * Saves a model checkpoint directly to a [File].
     */
    fun saveToFile(file: File, config: TransformerConfig, weights: TransformerWeights) {
        file.parentFile?.mkdirs()
        file.writeText(toJson(config, weights))
    }

    fun saveToFile(filePath: String, config: TransformerConfig, weights: TransformerWeights) {
        saveToFile(File(filePath), config, weights)
    }

    // ─── Deserialization ──────────────────────────────────────────────────────

    /**
     * Parses a model checkpoint from a JSON string.
     */
    fun fromJson(json: String): ModelCheckpoint {
        val parser = SimpleJsonParser(json)
        val root = parser.parseObject()

        val configObj = root["config"] as? Map<*, *>
            ?: throw IllegalArgumentException("Missing 'config' object in model JSON")
        val weightsObj = root["weights"] as? Map<*, *>
            ?: throw IllegalArgumentException("Missing 'weights' object in model JSON")

        val config = TransformerConfig(
            vocabSize = (configObj["vocabSize"] as Number).toInt(),
            contextLen = (configObj["contextLen"] as Number).toInt(),
            embDim = (configObj["embDim"] as Number).toInt(),
            numHeads = (configObj["numHeads"] as Number).toInt(),
            ffDim = (configObj["ffDim"] as Number).toInt(),
            numLayers = (configObj["numLayers"] as Number).toInt()
        )

        val tokEmb = extractFloatArray(weightsObj["tokEmb"], "tokEmb")
        val posEmb = extractFloatArray(weightsObj["posEmb"], "posEmb")

        val rawBlocks = weightsObj["blocks"] as? List<*>
            ?: throw IllegalArgumentException("Missing 'blocks' array in weights JSON")

        val blocks = rawBlocks.mapIndexed { idx, rawBlock ->
            val bMap = rawBlock as? Map<*, *>
                ?: throw IllegalArgumentException("Block $idx is not a valid JSON object")

            val attnWeights = MultiHeadAttention.Weights(
                wQ = extractFloatArray(bMap["wQ"], "block[$idx].wQ"),
                bQ = extractFloatArray(bMap["bQ"], "block[$idx].bQ"),
                wK = extractFloatArray(bMap["wK"], "block[$idx].wK"),
                bK = extractFloatArray(bMap["bK"], "block[$idx].bK"),
                wV = extractFloatArray(bMap["wV"], "block[$idx].wV"),
                bV = extractFloatArray(bMap["bV"], "block[$idx].bV"),
                wO = extractFloatArray(bMap["wO"], "block[$idx].wO"),
                bO = extractFloatArray(bMap["bO"], "block[$idx].bO")
            )

            val ffnWeights = FeedForward.Weights(
                w1 = extractFloatArray(bMap["ff1W"], "block[$idx].ff1W"),
                b1 = extractFloatArray(bMap["ff1B"], "block[$idx].ff1B"),
                w2 = extractFloatArray(bMap["ff2W"], "block[$idx].ff2W"),
                b2 = extractFloatArray(bMap["ff2B"], "block[$idx].ff2B")
            )

            BlockWeights(
                ln1Gamma = extractFloatArray(bMap["ln1Gamma"], "block[$idx].ln1Gamma"),
                ln1Beta = extractFloatArray(bMap["ln1Beta"], "block[$idx].ln1Beta"),
                attn = attnWeights,
                ln2Gamma = extractFloatArray(bMap["ln2Gamma"], "block[$idx].ln2Gamma"),
                ln2Beta = extractFloatArray(bMap["ln2Beta"], "block[$idx].ln2Beta"),
                ffn = ffnWeights
            )
        }

        val lnFGamma = extractFloatArray(weightsObj["lnFGamma"], "lnFGamma")
        val lnFBeta = extractFloatArray(weightsObj["lnFBeta"], "lnFBeta")
        val headW = extractFloatArray(weightsObj["headW"], "headW")
        val headB = extractFloatArray(weightsObj["headB"], "headB")

        val weights = TransformerWeights(
            tokEmb = tokEmb,
            posEmb = posEmb,
            blocks = blocks,
            lnFGamma = lnFGamma,
            lnFBeta = lnFBeta,
            headW = headW,
            headB = headB
        )

        return ModelCheckpoint(config = config, weights = weights)
    }

    /**
     * Loads a [ModelCheckpoint] from a JSON [File].
     */
    fun loadFromFile(file: File): ModelCheckpoint {
        require(file.exists()) { "Model file does not exist: ${file.absolutePath}" }
        return fromJson(file.readText())
    }

    fun loadFromFile(filePath: String): ModelCheckpoint {
        return loadFromFile(File(filePath))
    }

    private fun extractFloatArray(raw: Any?, fieldName: String): FloatArray {
        return when (raw) {
            is FloatArray -> raw
            is List<*> -> {
                val out = FloatArray(raw.size)
                for (i in raw.indices) {
                    val elem = raw[i] as? Number
                        ?: throw IllegalArgumentException("Element $i of $fieldName is not a number: ${raw[i]}")
                    out[i] = elem.toFloat()
                }
                out
            }
            else -> throw IllegalArgumentException("Expected float array for '$fieldName', got $raw")
        }
    }

    // ─── Minimal High-Performance JSON Parser ────────────────────────────────

    private class SimpleJsonParser(private val src: String) {
        private var idx = 0
        private val len = src.length

        fun parseObject(): Map<String, Any?> {
            skipWhitespace()
            expect('{')
            val map = mutableMapOf<String, Any?>()

            skipWhitespace()
            if (peek() == '}') {
                expect('}')
                return map
            }

            while (idx < len) {
                skipWhitespace()
                val key = parseString()
                skipWhitespace()
                expect(':')
                skipWhitespace()

                // Optimization: if array of numbers, parse directly to FloatArray
                val value = if (peek() == '[') {
                    parseArrayOrFloatArray()
                } else {
                    parseValue()
                }

                map[key] = value
                skipWhitespace()

                val next = peek()
                if (next == ',') {
                    idx++
                } else if (next == '}') {
                    idx++
                    break
                } else {
                    throw IllegalArgumentException("Expected ',' or '}' at position $idx, found '$next'")
                }
            }
            return map
        }

        private fun parseValue(): Any? {
            skipWhitespace()
            return when (val ch = peek()) {
                '{' -> parseObject()
                '[' -> parseArrayOrFloatArray()
                '"' -> parseString()
                't', 'f' -> parseBoolean()
                'n' -> parseNull()
                else -> {
                    if (ch in '0'..'9' || ch == '-') {
                        parseNumber()
                    } else {
                        throw IllegalArgumentException("Unexpected character at $idx: '$ch'")
                    }
                }
            }
        }

        private fun parseArrayOrFloatArray(): Any {
            expect('[')
            skipWhitespace()
            if (peek() == ']') {
                expect(']')
                return FloatArray(0)
            }

            // Check if first element is object or number
            if (peek() == '{') {
                val list = mutableListOf<Any?>()
                while (idx < len) {
                    list.add(parseObject())
                    skipWhitespace()
                    if (peek() == ',') {
                        idx++
                    } else if (peek() == ']') {
                        idx++
                        break
                    }
                }
                return list
            }

            // Otherwise, it's an array of numbers -> parse into FloatArray
            val floats = mutableListOf<Float>()
            while (idx < len) {
                floats.add(parseNumber().toFloat())
                skipWhitespace()
                if (peek() == ',') {
                    idx++
                } else if (peek() == ']') {
                    idx++
                    break
                }
            }
            return floats.toFloatArray()
        }

        private fun parseString(): String {
            expect('"')
            val start = idx
            while (idx < len) {
                val ch = src[idx++]
                if (ch == '\\') {
                    idx++ // skip escaped char
                } else if (ch == '"') {
                    return src.substring(start, idx - 1)
                }
            }
            throw IllegalArgumentException("Unterminated string literal")
        }

        private fun parseNumber(): Number {
            skipWhitespace()
            val start = idx
            if (peek() == '-') idx++
            while (idx < len) {
                val c = src[idx]
                if (c in '0'..'9' || c == '.') {
                    idx++
                } else if (c == 'e' || c == 'E') {
                    idx++
                    if (idx < len && (src[idx] == '+' || src[idx] == '-')) {
                        idx++
                    }
                } else {
                    break
                }
            }
            val str = src.substring(start, idx)
            return if (str.contains('.') || str.contains('e') || str.contains('E')) {
                str.toDouble()
            } else {
                str.toLong()
            }
        }

        private fun parseBoolean(): Boolean {
            if (src.startsWith("true", idx)) {
                idx += 4
                return true
            } else if (src.startsWith("false", idx)) {
                idx += 5
                return false
            }
            throw IllegalArgumentException("Expected boolean at $idx")
        }

        private fun parseNull(): Any? {
            if (src.startsWith("null", idx)) {
                idx += 4
                return null
            }
            throw IllegalArgumentException("Expected null at $idx")
        }

        private fun skipWhitespace() {
            while (idx < len && src[idx].isWhitespace()) {
                idx++
            }
        }

        private fun peek(): Char = if (idx < len) src[idx] else '\u0000'

        private fun expect(ch: Char) {
            skipWhitespace()
            if (idx >= len || src[idx] != ch) {
                throw IllegalArgumentException("Expected '$ch' at position $idx, found '${peek()}'")
            }
            idx++
        }
    }
}
