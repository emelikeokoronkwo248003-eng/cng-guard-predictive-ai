import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
from model_engine import (
    FS,
    FAULT_CLASSES,
    simulate_single_window,
    extract_features,
    build_and_train_model,
)

st.set_page_config(
    page_title="CNG-Guard AI | Predictive Maintenance",
    page_icon="🛡️",
    layout="wide",
)

@st.cache_resource
def load_trained_pipeline():
    return build_and_train_model(n_per_class=180, random_state=42)

model, feature_cols = load_trained_pipeline()

st.title("🛡️ CNG-Guard AI: High-Pressure Acoustic–Thermal Diagnostics")
st.markdown(
    "Physics-informed predictive maintenance simulator for **200-bar Compressed Natural Gas (CNG)** "
    "conversion regulators, high-pressure valves, and fuel rails."
)

with st.sidebar:
    st.header("⚙️ Telemetry Simulation Controls")
    selected_fault = st.selectbox(
        "Inject Operating / Fault Scenario",
        options=list(FAULT_CLASSES.keys()),
        format_func=lambda k: f"[{k}] {FAULT_CLASSES[k]}",
    )
    pressure_bar = st.slider("Nominal Cylinder Pressure (bar)", 150.0, 210.0, 200.0, 1.0)
    rpm = st.slider("Engine Speed (RPM)", 1000, 4500, 2500, 100)
    ambient_temp = st.slider("Ambient Temperature (°C)", 20.0, 42.0, 32.0, 0.5)
    seed = st.number_input("Sensor Window Seed", min_value=1, max_value=9999, value=42)

t, acoustic, pressure, temp = simulate_single_window(
    fault_class=selected_fault,
    pressure_bar=pressure_bar,
    rpm=rpm,
    ambient_temp=ambient_temp,
    seed=int(seed),
)

feats = extract_features(acoustic, pressure, temp)
X_live = pd.DataFrame([feats])[feature_cols]
pred_class = int(model.predict(X_live)[0])
probs = model.predict_proba(X_live)[0]
confidence = float(np.max(probs) * 100.0)

col1, col2, col3, col4 = st.columns(4)
col1.metric("AI Diagnostic Verdict", FAULT_CLASSES[pred_class])
col2.metric("Model Confidence", f"{confidence:.1f}%")
col3.metric("Mean Rail Pressure", f"{feats['pressure_mean_bar']:.1f} bar", f"{feats['pressure_drop_bar']:.2f} bar/s")
col4.metric("Regulator Temp", f"{feats['temp_mean_c']:.1f} °C")

if pred_class == 0:
    st.success("✅ **System Healthy:** Acoustic emissions and Joule–Thomson thermal gradient are within nominal 200-bar bounds.")
else:
    st.error(f"🚨 **Anomaly Detected ({FAULT_CLASSES[pred_class]}):** Immediate inspection recommended.")

st.subheader("📊 Multi-Modal Sensor Telemetry & Spectral Signature")
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(t[:400], acoustic[:400], color="#1f77b4", linewidth=1)
axes[0].set_title("Acoustic Emission (First 0.2s)")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Amplitude (g)")
axes[0].grid(True, alpha=0.3)

xf = rfftfreq(len(acoustic), 1.0 / FS)
yf = np.abs(rfft(acoustic - np.mean(acoustic)))
axes[1].plot(xf, yf, color="#d62728", linewidth=1)
axes[1].set_title("Acoustic FFT Spectrum (0–1000 Hz)")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Magnitude")
axes[1].grid(True, alpha=0.3)

axes[2].plot(t, pressure, color="#2ca02c", linewidth=1.5)
axes[2].set_title("High-Pressure Rail Stability (bar)")
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("Pressure (bar)")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
st.pyplot(fig)

with st.expander("🔍 Inspect Extracted Physics-Informed Features & Class Probabilities"):
    prob_df = pd.DataFrame({
        "Condition": [FAULT_CLASSES[i] for i in FAULT_CLASSES],
        "Probability (%)": [round(p * 100, 2) for p in probs],
    })
    st.dataframe(prob_df, use_container_width=True)
    st.json(feats)
