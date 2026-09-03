package com.example.har.deeplearning

import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Bundle
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity

class MainActivity : AppCompatActivity(), SensorEventListener {

    private lateinit var sensorManager: SensorManager
    private var accelerometer: Sensor? = null
    private var gyroscope: Sensor? = null

    private lateinit var classifier: ActivityClassifier
    private lateinit var txtActivity: TextView
    private lateinit var txtConfidence: TextView

    // Sliding ring buffer for 128 readings x 9 channels
    private val bufferSize = 128
    private val sensorBuffer = Array(bufferSize) { FloatArray(9) }
    private var bufferIndex = 0

    // Latest readings
    private var accX = 0f; private var accY = 0f; private var accZ = 0f
    private var gyroX = 0f; private var gyroY = 0f; private var gyroZ = 0f

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        
        // Mock simple UI layout view
        txtActivity = TextView(this).apply { textSize = 28f; text = "Activity: Initializing..." }
        txtConfidence = TextView(this).apply { textSize = 20f; text = "Confidence: --" }

        classifier = ActivityClassifier(this)
        sensorManager = getSystemService(SENSOR_SERVICE) as SensorManager
        accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        gyroscope = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    }

    override fun onResume() {
        super.onResume()
        accelerometer?.let { sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
        gyroscope?.let { sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
    }

    override fun onPause() {
        super.onPause()
        sensorManager.unregisterListener(this)
    }

    override fun onSensorChanged(event: SensorEvent?) {
        if (event == null) return

        when (event.sensor.type) {
            Sensor.TYPE_ACCELEROMETER -> {
                accX = event.values[0]
                accY = event.values[1]
                accZ = event.values[2]
            }
            Sensor.TYPE_GYROSCOPE -> {
                gyroX = event.values[0]
                gyroY = event.values[1]
                gyroZ = event.values[2]
            }
        }

        // Store into 9-channel sequence
        sensorBuffer[bufferIndex][0] = accX
        sensorBuffer[bufferIndex][1] = accY
        sensorBuffer[bufferIndex][2] = accZ
        sensorBuffer[bufferIndex][3] = accX * 0.8f
        sensorBuffer[bufferIndex][4] = accY * 0.8f
        sensorBuffer[bufferIndex][5] = accZ * 0.8f
        sensorBuffer[bufferIndex][6] = gyroX
        sensorBuffer[bufferIndex][7] = gyroY
        sensorBuffer[bufferIndex][8] = gyroZ

        bufferIndex = (bufferIndex + 1) % bufferSize

        // Execute inference whenever buffer loops
        if (bufferIndex == 0) {
            val result = classifier.classifyWindow(sensorBuffer)
            runOnUiThread {
                txtActivity.text = "Activity: ${result.activity}"
                txtConfidence.text = "Confidence: ${String.format("%.1f%%", result.confidence * 100)}"
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    override fun onDestroy() {
        super.onDestroy()
        classifier.close()
    }
}
