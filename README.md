# ⚙️ Industrial Edge-Based Predictive Maintenance

A lightweight, real-time machine learning architecture designed to detect mechanical anomalies at the edge using acoustic sensor data. 

Unlike traditional cloud-based architectures, this system processes audio signals locally, extracts Mel-Frequency Cepstral Coefficients (MFCCs), and runs inference through a quantized TensorFlow Lite Autoencoder. This eliminates cloud compute costs, mitigates latency, and ensures continuous monitoring even with spotty industrial internet connections.

## DEMO LINK
https://edge-anomaly-detection-system-69svufatupkxyc4gqgkqym.streamlit.app/

## 🚀 Key Features

*   **Edge Inference Engine:** Runs locally on microcontrollers/Raspberry Pi using a quantized `.tflite` model.
*   **Acoustic Feature Extraction:** Processes raw `.wav` machinery audio into localized math features (MFCCs) to radically reduce payload size.
*   **Live Mission Control Dashboard:** Built with Streamlit to serve live anomaly detection alerts and system health metrics to factory operators.

## 🧠 System Architecture
1. **Data Ingestion:** Captures acoustic data from industrial machinery (valves, pumps, slide rails).
2. **Feature Engineering:** Converts raw audio to MFCCs using `librosa`.
3. **Anomaly Detection:** An Autoencoder attempts to reconstruct the acoustic fingerprint. High reconstruction error (MSE) triggers an anomaly alert.
4. **Dashboard Serving:** The Streamlit web app receives the lightweight edge decision and displays the live status.

## 🛠️ Tech Stack
*   **Machine Learning:** TensorFlow, Keras, Scikit-Learn
*   **Audio Processing:** Librosa, NumPy
*   **Deployment:** Streamlit, Streamlit Community Cloud
*   **Edge Optimization:** TensorFlow Lite
