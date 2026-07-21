import streamlit as st
import pandas as pd
import numpy as np
import time

# Keep the page wide and clean
st.set_page_config(page_title="Edge Maintenance Dashboard", layout="wide")

st.title("⚙️ Edge-Based Predictive Maintenance")
st.markdown("Real-time acoustic anomaly detection serving live edge inferences.")

st.divider()

# --- CARD UI FOR KPI METRICS ---
col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True): 
        st.metric(label="System Status", value="ONLINE", delta="Connected to Edge Node")
        
with col2:
    with st.container(border=True):
        st.metric(label="Total Inferences", value="1,204")
        
with col3:
    with st.container(border=True):
        st.metric(label="Anomalies Detected", value="2", delta="-1 from yesterday", delta_color="inverse")

st.divider()

# --- CARD UI FOR THE LIVE FEED ---
with st.container(border=True):
    st.subheader("📡 Live Edge Node Feed (Acoustic Sensors)")
    st.markdown("Monitoring **Valve A** for acoustic anomalies...")
    
    # The empty box where our table will flash is declared here
    placeholder = st.empty()

st.divider()

# --- MOVED & UPGRADED: EDUCATIONAL EXPLANATION CARDS ---
st.subheader("System Overview & Methodology")

info1, info2, info3 = st.columns(3)

with info1:
    with st.container(border=True):
        st.markdown("#### 1️⃣ Edge Node Architecture")
        st.markdown("A tiny, low-power computer (like a Raspberry Pi) attached directly to the factory machine. It listens to the equipment and processes the audio locally, so we don't have to rely on cloud servers or Wi-Fi.")

with info2:
    with st.container(border=True):
        st.markdown("#### 2️⃣ Feature Extraction (MFCC)")
        st.markdown("Raw audio files are too heavy. Our system automatically shrinks the machine's sound waves into a mathematical 'acoustic fingerprint' called an MFCC. This is the number you see in the live feed.")

with info3:
    with st.container(border=True):
        st.markdown("#### 3️⃣ Automated Anomaly Detection")
        st.markdown("The AI brain was trained on thousands of hours of 'healthy' machine sounds. If the live audio ever deviates from that baseline, the system instantly flags it as an **Anomaly** so you can fix it before it breaks.")

# --- THE LIVE DATA LOOP ---
# This loop runs at the end so it can continuously update the placeholder created above
for seconds in range(30): 
    
    simulated_data = pd.DataFrame({
        "Timestamp": [pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")],
        "Sensor": ["Valve A"],
        "MFCC Mean": [round(np.random.uniform(-20.0, -10.0), 4)],
        "Status": [np.random.choice(["✅ Normal", "✅ Normal", "⚠️ Anomaly Detected!"])]
    })
    
    with placeholder.container():
        st.dataframe(simulated_data, use_container_width=True, hide_index=True)
        
    time.sleep(1)