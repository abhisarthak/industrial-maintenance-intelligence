"""Reproduce the historical acoustic feature extraction."""

import librosa
import numpy as np

from src.config import FEATURE_COLUMNS


def extract_features(path):

    audio, sample_rate = librosa.load(
        path,
        sr=None,
        mono=True,
        dtype=np.float32
    )

    if sample_rate != 16000:
        raise ValueError(
            f"Unexpected sampling rate: {sample_rate}"
        )

    if audio.shape != (160000,):
        raise ValueError(
            f"Unexpected waveform shape: {audio.shape}"
        )

    if not np.isfinite(audio).all():
        raise ValueError("Non-finite waveform")

    features = {}

    features["ZCR"] = (
        librosa.feature.zero_crossing_rate(audio).mean()
    )

    features["RMS"] = (
        librosa.feature.rms(y=audio).mean()
    )

    features["Spectral_Centroid"] = (
        librosa.feature.spectral_centroid(
            y=audio,
            sr=sample_rate
        ).mean()
    )

    features["Spectral_Bandwidth"] = (
        librosa.feature.spectral_bandwidth(
            y=audio,
            sr=sample_rate
        ).mean()
    )

    features["Spectral_Rolloff"] = (
        librosa.feature.spectral_rolloff(
            y=audio,
            sr=sample_rate
        ).mean()
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=13
    )

    for i in range(13):

        features[f"MFCC_{i+1}"] = mfcc[i].mean()

    if list(features) != FEATURE_COLUMNS:
        raise ValueError("Unexpected feature schema")

    if not np.isfinite(
        list(features.values())
    ).all():

        raise ValueError("Non-finite acoustic features")

    return features
