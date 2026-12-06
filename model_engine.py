import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

FS = 2000  # Sampling frequency (Hz)
WINDOW_SEC = 1.0
N_SAMPLES = int(FS * WINDOW_SEC)

FAULT_CLASSES = {
    0: "Normal Operation",
    1: "High-Pressure Micro-Leak (200-bar Valve)",
    2: "Regulator Diaphragm Fatigue (Pressure Oscillation)",
    3: "Thermal / Injector Fouling Drift",
}

def simulate_single_window(fault_class=0, pressure_bar=200.0, rpm=2500.0, ambient_temp=32.0, seed=None):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, WINDOW_SEC, N_SAMPLES, endpoint=False)

    # Base mechanical vibration + engine firing harmonics
    f_engine = (rpm / 60.0) * 2.0
    acoustic = (
        0.35 * np.sin(2 * np.pi * f_engine * t)
        + 0.15 * np.sin(2 * np.pi * 2 * f_engine * t)
        + rng.normal(0, 0.12, N_SAMPLES)
    )
    pressure = np.full(N_SAMPLES, pressure_bar) + rng.normal(0, 0.4, N_SAMPLES)
    # Joule-Thomson cooling baseline (~18-24°C regulator body)
    temp = np.full(N_SAMPLES, ambient_temp - 11.0) + rng.normal(0, 0.25, N_SAMPLES)

    if fault_class == 1:
        # High-frequency ultrasonic hiss (450-850 Hz band) + rapid J-T cooling drop
        leak_freq = rng.uniform(520, 780)
        acoustic += 0.65 * np.sin(2 * np.pi * leak_freq * t) + rng.normal(0, 0.28, N_SAMPLES)
        pressure -= np.linspace(0, 3.2, N_SAMPLES)
        temp -= np.linspace(2.5, 6.0, N_SAMPLES)

    elif fault_class == 2:
        # Low-frequency diaphragm hunting oscillation (6-14 Hz)
        hunt_freq = rng.uniform(6.0, 14.0)
        pressure += 11.5 * np.sin(2 * np.pi * hunt_freq * t)
        acoustic += 0.30 * np.sin(2 * np.pi * hunt_freq * t) * np.sin(2 * np.pi * 140 * t)

    elif fault_class == 3:
        # Elevated regulator/injector thermal drift + combustion roughness
        temp += rng.uniform(14.0, 22.0)
        acoustic += 0.40 * np.sin(2 * np.pi * 190 * t) + rng.normal(0, 0.20, N_SAMPLES)
        pressure += rng.normal(0, 1.4, N_SAMPLES)

    return t, acoustic, pressure, temp

def extract_features(acoustic, pressure, temp):
    rms_acoustic = float(np.sqrt(np.mean(acoustic ** 2)))
    kurtosis_acoustic = float(pd.Series(acoustic).kurt())

    yf = np.abs(rfft(acoustic - np.mean(acoustic)))
    xf = rfftfreq(len(acoustic), 1.0 / FS)
    hf_mask = (xf >= 400) & (xf <= 900)
    lf_mask = (xf >= 5) & (xf <= 30)
    hf_energy = float(np.sum(yf[hf_mask] ** 2) / (np.sum(yf ** 2) + 1e-9))
    lf_energy = float(np.sum(yf[lf_mask] ** 2) / (np.sum(yf ** 2) + 1e-9))

    p_mean = float(np.mean(pressure))
    p_std = float(np.std(pressure))
    p_slope = float(pressure[-1] - pressure[0])
    t_mean = float(np.mean(temp))
    t_std = float(np.std(temp))

    return {
        "rms_acoustic": rms_acoustic,
        "kurtosis_acoustic": kurtosis_acoustic,
        "hf_spectral_ratio": hf_energy,
        "lf_spectral_ratio": lf_energy,
        "pressure_mean_bar": p_mean,
        "pressure_std_bar": p_std,
        "pressure_drop_bar": p_slope,
        "temp_mean_c": t_mean,
        "temp_std_c": t_std,
    }

def build_and_train_model(n_per_class=180, random_state=42):
    rng = np.random.default_rng(random_state)
    rows, labels = [], []
    for cls in FAULT_CLASSES:
        for _ in range(n_per_class):
            p0 = rng.uniform(175.0, 205.0)
            rpm = rng.uniform(1200.0, 4200.0)
            amb = rng.uniform(25.0, 38.0)
            _, ac, pr, tp = simulate_single_window(cls, p0, rpm, amb)
            rows.append(extract_features(ac, pr, tp))
            labels.append(cls)

    X = pd.DataFrame(rows)
    y = np.array(labels)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=150, random_state=random_state)),
    ])
    pipe.fit(X, y)
    return pipe, list(X.columns)
