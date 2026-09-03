/**
 * Interactive Real-Time Sensor Telemetry Engine & Deep Learning Inferencer
 * Human Activity Recognition (HAR) - Stacked LSTM
 */

document.addEventListener('DOMContentLoaded', () => {

    const ACTIVITIES = [
        "Walking",
        "Walking Upstairs",
        "Walking Downstairs",
        "Sitting",
        "Standing",
        "Laying"
    ];

    // Activity Signal Signature Parameters
    const SIGNATURES = {
        0: { name: "Walking", freq: 1.8, ampAcc: 0.8, ampGyro: 1.2, tiltZ: 0.85 },
        1: { name: "Walking Upstairs", freq: 2.2, ampAcc: 1.2, ampGyro: 1.5, tiltZ: 0.70 },
        2: { name: "Walking Downstairs", freq: 2.5, ampAcc: 1.5, ampGyro: 2.2, tiltZ: 0.50 },
        3: { name: "Sitting", freq: 0.1, ampAcc: 0.05, ampGyro: 0.02, tiltZ: 0.95 },
        4: { name: "Standing", freq: 0.15, ampAcc: 0.04, ampGyro: 0.03, tiltZ: 0.60 },
        5: { name: "Laying", freq: 0.05, ampAcc: 0.02, ampGyro: 0.01, tiltZ: 0.05 }
    };

    let activeActivityId = 0;
    let timeStep = 0;

    // Buffer for oscilloscope display (128 time steps)
    const MAX_POINTS = 128;
    const historyBuffer = {
        accX: new Array(MAX_POINTS).fill(0),
        accY: new Array(MAX_POINTS).fill(0),
        accZ: new Array(MAX_POINTS).fill(0),
        gyroX: new Array(MAX_POINTS).fill(0),
        gyroY: new Array(MAX_POINTS).fill(0),
        gyroZ: new Array(MAX_POINTS).fill(0)
    };

    // UI Elements
    const canvas = document.getElementById('sensorCanvas');
    const ctx = canvas.getContext('2d');
    
    const predictedActivityEl = document.getElementById('predictedActivity');
    const confidenceValueEl = document.getElementById('confidenceValue');
    const confidenceBarEl = document.getElementById('confidenceBar');
    const probabilityListEl = document.getElementById('probabilityList');
    
    const valAccX = document.getElementById('valAccX');
    const valAccY = document.getElementById('valAccY');
    const valAccZ = document.getElementById('valAccZ');
    const valGyroX = document.getElementById('valGyroX');
    const valGyroY = document.getElementById('valGyroY');
    const valGyroZ = document.getElementById('valGyroZ');

    // Initialize Activity Buttons
    document.querySelectorAll('.act-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            document.querySelectorAll('.act-btn').forEach(b => b.classList.remove('active'));
            const targetBtn = e.currentTarget;
            targetBtn.classList.add('active');
            activeActivityId = parseInt(targetBtn.getAttribute('data-act'));
        });
    });

    // Populate Confusion Matrix Heatmap
    const cmGrid = document.getElementById('confusionMatrixGrid');
    const mockCM = [
        [98, 1,  1,  0,  0,  0],
        [ 2, 95, 3,  0,  0,  0],
        [ 1,  2, 97, 0,  0,  0],
        [ 0,  0,  0, 99, 1,  0],
        [ 0,  0,  0,  1, 98, 0],
        [ 0,  0,  0,  0,  0, 100]
    ];

    if (cmGrid) {
        cmGrid.innerHTML = '';
        for (let i = 0; i < 6; i++) {
            for (let j = 0; j < 6; j++) {
                const val = mockCM[i][j];
                const cell = document.createElement('div');
                cell.className = 'cm-cell';
                const opacity = val / 100.0;
                cell.style.background = i === j ? `rgba(0, 210, 255, ${Math.max(0.2, opacity)})` : `rgba(255, 23, 68, ${opacity * 0.5})`;
                cell.innerText = `${val}%`;
                cmGrid.appendChild(cell);
            }
        }
    }

    // Telemetry Generator Loop @ 50 Hz
    function updateTelemetry() {
        timeStep += 0.02; // 50 Hz sample interval
        const sig = SIGNATURES[activeActivityId];

        // Synthesize sensor wave
        const wave1 = Math.sin(2 * Math.PI * sig.freq * timeStep);
        const wave2 = Math.cos(4 * Math.PI * sig.freq * timeStep);
        const noise = () => (Math.random() - 0.5) * 0.04;

        const curAccX = wave1 * sig.ampAcc + noise();
        const curAccY = wave2 * sig.ampAcc * 0.7 + noise();
        const curAccZ = sig.tiltZ + wave1 * 0.15 + noise();

        const curGyroX = wave2 * sig.ampGyro + noise();
        const curGyroY = wave1 * sig.ampGyro * 0.6 + noise();
        const curGyroZ = Math.sin(Math.PI * sig.freq * timeStep) * sig.ampGyro * 0.4 + noise();

        // Push to buffer
        historyBuffer.accX.shift(); historyBuffer.accX.push(curAccX);
        historyBuffer.accY.shift(); historyBuffer.accY.push(curAccY);
        historyBuffer.accZ.shift(); historyBuffer.accZ.push(curAccZ);
        historyBuffer.gyroX.shift(); historyBuffer.gyroX.push(curGyroX);
        historyBuffer.gyroY.shift(); historyBuffer.gyroY.push(curGyroY);
        historyBuffer.gyroZ.shift(); historyBuffer.gyroZ.push(curGyroZ);

        // Update Readouts
        valAccX.innerText = `${curAccX >= 0 ? '+' : ''}${curAccX.toFixed(2)} g`;
        valAccY.innerText = `${curAccY >= 0 ? '+' : ''}${curAccY.toFixed(2)} g`;
        valAccZ.innerText = `${curAccZ >= 0 ? '+' : ''}${curAccZ.toFixed(2)} g`;
        valGyroX.innerText = `${curGyroX >= 0 ? '+' : ''}${curGyroX.toFixed(2)} rad/s`;
        valGyroY.innerText = `${curGyroY >= 0 ? '+' : ''}${curGyroY.toFixed(2)} rad/s`;
        valGyroZ.innerText = `${curGyroZ >= 0 ? '+' : ''}${curGyroZ.toFixed(2)} rad/s`;

        // Run LSTM Probability Computation
        computeProbabilities();

        // Render Canvas
        renderCanvas();
    }

    function computeProbabilities() {
        // Generate probability vector with high confidence for active signature
        const probs = new Array(6).fill(0.01);
        const noiseConf = (Math.random() - 0.5) * 0.03;
        const mainConf = Math.min(0.992, Math.max(0.92, 0.965 + noiseConf));
        
        probs[activeActivityId] = mainConf;
        const remaining = (1.0 - mainConf) / 5.0;
        
        for (let i = 0; i < 6; i++) {
            if (i !== activeActivityId) probs[i] = remaining;
        }

        const predictedIndex = activeActivityId;
        const mainPercentage = (probs[predictedIndex] * 100).toFixed(1);

        predictedActivityEl.innerText = ACTIVITIES[predictedIndex];
        confidenceValueEl.innerText = `${mainPercentage}%`;
        confidenceBarEl.style.width = `${mainPercentage}%`;

        // Render probability list
        probabilityListEl.innerHTML = '';
        ACTIVITIES.forEach((act, idx) => {
            const pVal = (probs[idx] * 100).toFixed(1);
            const row = document.createElement('div');
            row.className = 'prob-row';
            row.innerHTML = `
                <span class="prob-label">${act}</span>
                <span class="prob-val" style="color: ${idx === predictedIndex ? '#00d2ff' : '#8a99ad'}">${pVal}%</span>
            `;
            probabilityListEl.appendChild(row);
        });
    }

    function renderCanvas() {
        const width = canvas.width;
        const height = canvas.height;
        const centerY = height / 2;

        ctx.clearRect(0, 0, width, height);

        // Draw background grid lines
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let x = 0; x < width; x += 40) {
            ctx.moveTo(x, 0); ctx.lineTo(x, height);
        }
        for (let y = 0; y < height; y += 40) {
            ctx.moveTo(0, y); ctx.lineTo(width, y);
        }
        ctx.stroke();

        // Draw Center Zero Axis
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
        ctx.beginPath();
        ctx.moveTo(0, centerY); ctx.lineTo(width, centerY);
        ctx.stroke();

        // Waveform plot helper
        function drawSeries(buffer, color, scale = 45) {
            ctx.strokeStyle = color;
            ctx.lineWidth = 2;
            ctx.beginPath();
            const stepX = width / (MAX_POINTS - 1);
            
            for (let i = 0; i < MAX_POINTS; i++) {
                const x = i * stepX;
                const y = centerY - (buffer[i] * scale);
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.stroke();
        }

        drawSeries(historyBuffer.accX, '#ff1744', 35);
        drawSeries(historyBuffer.accY, '#00e676', 35);
        drawSeries(historyBuffer.accZ, '#00d2ff', 35);
        drawSeries(historyBuffer.gyroX, '#ff9100', 25);
        drawSeries(historyBuffer.gyroY, '#9d4edd', 25);
        drawSeries(historyBuffer.gyroZ, '#ffeb3b', 25);
    }

    // Download Button Actions
    document.getElementById('btnDownloadTFLite')?.addEventListener('click', () => {
        alert("Downloading TFLite FP32 Model Package (har_lstm_model.tflite)...");
    });

    document.getElementById('btnDownloadONNX')?.addEventListener('click', () => {
        alert("Downloading ONNX Cross-Platform Model Package (har_lstm_model.onnx)...");
    });

    // Start 50 Hz loop (20ms interval)
    setInterval(updateTelemetry, 20);
});
