package com.example.har.deeplearning

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * Android TensorFlow Lite Helper for Human Activity Recognition
 * Loads har_lstm_model.tflite and performs live inference on 128x9 sensor buffers.
 */
class ActivityClassifier(context: Context) {

    private var interpreter: Interpreter? = null

    companion object {
        const val WINDOW_SIZE = 128
        const val NUM_CHANNELS = 9
        const val NUM_CLASSES = 6
        
        val LABELS = arrayOf(
            "Walking",
            "Walking Upstairs",
            "Walking Downstairs",
            "Sitting",
            "Standing",
            "Laying"
        )
    }

    init {
        try {
            val assetFileDescriptor = context.assets.openFd("har_lstm_model.tflite")
            val inputStream = assetFileDescriptor.createInputStream()
            val fileChannel = inputStream.channel
            val startOffset = assetFileDescriptor.startOffset
            val declaredLength = assetFileDescriptor.declaredLength
            val modelBuffer = fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
            
            val options = Interpreter.Options().apply {
                setNumThreads(4)
            }
            interpreter = Interpreter(modelBuffer, options)
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    /**
     * Classifies a 2D sensor buffer of shape [128][9]
     * @param inputBuffer Sensor matrix (128 samples x 9 channels)
     * @return ClassificationResult containing predicted label, confidence, and probability array
     */
    fun classifyWindow(inputBuffer: Array<FloatArray>): ClassificationResult {
        val inputByteCapacity = 1 * WINDOW_SIZE * NUM_CHANNELS * 4
        val inputData = ByteBuffer.allocateDirect(inputByteCapacity).apply {
            order(ByteOrder.nativeOrder())
        }

        // Populate Float32 ByteBuffer
        for (i in 0 until WINDOW_SIZE) {
            for (j in 0 until NUM_CHANNELS) {
                inputData.putFloat(inputBuffer[i][j])
            }
        }
        inputData.rewind()

        // Output probability buffer [1][6]
        val outputProbabilities = Array(1) { FloatArray(NUM_CLASSES) }

        // Run TFLite Inference
        interpreter?.run(inputData, outputProbabilities)

        val probs = outputProbabilities[0]
        var maxIdx = 0
        var maxProb = probs[0]

        for (k in 1 until NUM_CLASSES) {
            if (probs[k] > maxProb) {
                maxProb = probs[k]
                maxIdx = k
            }
        }

        return ClassificationResult(
            activity = LABELS[maxIdx],
            confidence = maxProb,
            classProbabilities = probs
        )
    }

    fun close() {
        interpreter?.close()
    }
}

data class ClassificationResult(
    val activity: String,
    val confidence: Float,
    val classProbabilities: FloatArray
)
