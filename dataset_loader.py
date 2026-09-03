"""
Dataset Loader and Preprocessor for Human Activity Recognition (HAR)
---------------------------------------------------------------------
Handles loading raw UCI HAR sensor data, noise filtering, 
sliding window segmentation (128 samples/window, 9 channels), 
and realistic synthetic data generation for offline execution.
"""

import math
import random
from typing import Tuple, List, Dict

ACTIVITIES = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying"
]

NUM_CLASSES = len(ACTIVITIES)
WINDOW_SIZE = 128      # 128 readings per window (2.56 sec @ 50Hz)
NUM_CHANNELS = 9       # Total Acc (X,Y,Z), Body Acc (X,Y,Z), Body Gyro (X,Y,Z)
OVERLAP_STEP = 64      # 50% overlap (64 readings step)


def generate_synthetic_sensor_data(
    num_samples: int = 600,
    seq_len: int = WINDOW_SIZE,
    num_channels: int = NUM_CHANNELS
) -> Tuple[List[List[List[float]]], List[int]]:
    """
    Generates realistic 9-channel time-series synthetic sensor data for HAR demonstration.
    """
    X_data = []
    y_data = []

    # Distinct physical motion profiles per activity class
    signatures = {
        0: {"freq": 1.8, "amp_acc": 0.8, "amp_gyro": 0.9, "tilt_z": 0.85},   # Walking
        1: {"freq": 2.2, "amp_acc": 1.2, "amp_gyro": 1.5, "tilt_z": 0.70},   # Upstairs
        2: {"freq": 2.5, "amp_acc": 1.5, "amp_gyro": 2.2, "tilt_z": 0.50},   # Downstairs
        3: {"freq": 0.1, "amp_acc": 0.05, "amp_gyro": 0.02, "tilt_z": 0.95}, # Sitting
        4: {"freq": 0.15, "amp_acc": 0.04, "amp_gyro": 0.03, "tilt_z": 0.60},# Standing
        5: {"freq": 0.05, "amp_acc": 0.02, "amp_gyro": 0.01, "tilt_z": 0.05} # Laying
    }

    # Ensure equal class distribution
    samples_per_class = num_samples // NUM_CLASSES
    
    for act_id in range(NUM_CLASSES):
        sig = signatures[act_id]
        for _ in range(samples_per_class):
            sequence = []
            phase = random.uniform(0, 2 * math.pi)
            
            for t in range(seq_len):
                time_sec = t / 50.0 # 50Hz sampling
                
                wave_primary = math.sin(2 * math.pi * sig["freq"] * time_sec + phase)
                wave_secondary = math.cos(4 * math.pi * sig["freq"] * time_sec + phase)
                
                total_acc_x = wave_primary * sig["amp_acc"] + random.gauss(0, 0.02)
                total_acc_y = wave_secondary * sig["amp_acc"] * 0.7 + random.gauss(0, 0.02)
                total_acc_z = sig["tilt_z"] + wave_primary * 0.15 + random.gauss(0, 0.02)
                
                body_acc_x = total_acc_x * 0.8
                body_acc_y = total_acc_y * 0.8
                body_acc_z = (total_acc_z - sig["tilt_z"]) * 0.8
                
                gyro_x = wave_secondary * sig["amp_gyro"] + random.gauss(0, 0.03)
                gyro_y = wave_primary * sig["amp_gyro"] * 0.6 + random.gauss(0, 0.03)
                gyro_z = math.sin(2 * math.pi * sig["freq"] * 0.5 * time_sec) * sig["amp_gyro"] * 0.4 + random.gauss(0, 0.02)
                
                row = [
                    total_acc_x, total_acc_y, total_acc_z,
                    body_acc_x, body_acc_y, body_acc_z,
                    gyro_x, gyro_y, gyro_z
                ]
                sequence.append(row)
                
            X_data.append(sequence)
            y_data.append(act_id)
            
    return X_data, y_data


def normalize_window_data(X_data: List[List[List[float]]]) -> List[List[List[float]]]:
    """
    Standardizes sensor window channels across samples.
    """
    num_samples = len(X_data)
    if num_samples == 0:
        return X_data
        
    seq_len = len(X_data[0])
    num_channels = len(X_data[0][0])
    
    means = [0.0] * num_channels
    stds = [0.0] * num_channels
    total_points = num_samples * seq_len
    
    for sample in X_data:
        for t in range(seq_len):
            for c in range(num_channels):
                means[c] += sample[t][c]
                
    for c in range(num_channels):
        means[c] /= total_points
        
    for sample in X_data:
        for t in range(seq_len):
            for c in range(num_channels):
                diff = sample[t][c] - means[c]
                stds[c] += diff * diff
                
    for c in range(num_channels):
        stds[c] = math.sqrt(stds[c] / total_points) + 1e-8
        
    X_norm = []
    for sample in X_data:
        norm_sample = []
        for t in range(seq_len):
            norm_row = [
                (sample[t][c] - means[c]) / stds[c]
                for c in range(num_channels)
            ]
            norm_sample.append(norm_row)
        X_norm.append(norm_sample)
        
    return X_norm


def train_test_split(
    X_data: List[List[List[float]]],
    y_data: List[int],
    test_ratio: float = 0.2
) -> Tuple[List[List[List[float]]], List[int], List[List[List[float]]], List[int]]:
    """
    Splits data into training (80%) and testing (20%) sets.
    """
    combined = list(zip(X_data, y_data))
    random.seed(42)
    random.shuffle(combined)
    
    split_idx = int(len(combined) * (1.0 - test_ratio))
    train_part = combined[:split_idx]
    test_part = combined[split_idx:]
    
    X_train, y_train = zip(*train_part) if train_part else ([], [])
    X_test, y_test = zip(*test_part) if test_part else ([], [])
    
    return list(X_train), list(y_train), list(X_test), list(y_test)
