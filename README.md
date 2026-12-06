**Live Interactive App:** https://cng-guard-predictive-ai-baxhjgddzwfntq4zvbxqso.streamlit.app
**Technical Report (PDF):** `./cng_predictive_maintenance_report.pdf`
# 🛡️ CNG-Guard AI: Physics-Informed Predictive Maintenance for 200-Bar CNG Systems

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cng-guard-predictive-ai-baxhjgddzwfntq4zvbxqso.streamlit.app)
[![Technical Report](https://img.shields.io/badge/IEEE_Paper-PDF_Report-blue)](./cng_predictive_maintenance_report.pdf)

**Live Interactive Simulator:** [Launch CNG-Guard AI Dashboard](https://cng-guard-predictive-ai-baxhjgddzwfntq4zvbxqso.streamlit.app)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20SciPy-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit%20Dashboard-red)
![Domain](https://img.shields.io/badge/Domain-Clean%20Energy%20%26%20Materials%20Safety-green)

**CNG-Guard AI** is a physics-informed machine learning and digital signal processing (DSP) diagnostic system designed to detect early-stage micro-leaks, solenoid valve wear, and Joule-Thomson thermal anomalies in Compressed Natural Gas (CNG) vehicle conversion systems.

---

## 🎯 Engineering Motivation
As Nigeria and West Africa rapidly transition commercial and passenger vehicles to Compressed Natural Gas (CNG) to reduce fuel costs, safety compliance relies heavily on manual, periodic leak inspections. Operating at **200 bar (~2,900 psi)**, undetected regulator seal degradation, injector valve fatigue, or rapid Joule-Thomson cooling anomalies can lead to catastrophic pressure loss or component failure.

Drawing directly from hands-on field experience as a **CNG Control Engineer** and a **B.Eng. in Metallurgical & Materials Engineering**, this project bridges physical sensor diagnostics with lightweight edge-deployable machine learning.

---

## 🏗️ System Architecture

```text
┌──────────────────────────┐     ┌───────────────────────────────┐     ┌────────────────────────────┐
│  3-Channel Telemetry     │     │  Physics & DSP Feature Engine │     │  Stratified ML Classifier  │
│  • Rail Pressure (bar)   │────▶│  • Linear Pressure Slope      │────▶│  • Balanced Random Forest  │
│  • Regulator Temp (°C)   │     │  • Thermal Gradient (°C/s)    │     │  • 5-Fold Cross-Validation │
│  • Piezo Vibration (g)   │     │  • FFT Spectral Band Energy   │     │  • Real-Time Risk Scoring  │
└──────────────────────────┘     └───────────────────────────────┘     └────────────────────────────┘
                                                                                      │
                                                                                      ▼
                                                                       ┌────────────────────────────┐
                                                                       │  Streamlit Live Dashboard  │
                                                                       │  & IEEE Technical Report   │
                                                                       └────────────────────────────┘
