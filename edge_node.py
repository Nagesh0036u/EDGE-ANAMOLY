import numpy as np
import tensorflow as tf
import librosa
import time

# 1. Load the Quantized Edge Model
print("Loading TFLite model on edge device...")
interpreter = tf.lite.Interpreter(model_path="model/edge_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def extract_live_audio(file_path):
    """Simulates capturing live audio from a machine."""
    audio, sample_rate = librosa.load(file_path, sr=None)
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    return np.mean(mfccs.T, axis=0).astype(np.float32)

def run_inference(input_data):
    """Runs the data through the TFLite autoencoder."""
    # Reshape to match model input (1, 40)
    input_data = np.expand_dims(input_data, axis=0)
    
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    
    output_data = interpreter.get_tensor(output_details[0]['index'])
    
    # Calculate Mean Squared Error (MSE) - How badly did it reconstruct the sound?
    mse = np.mean(np.power(input_data - output_data, 2))
    return mse

if __name__ == "__main__":
    # Threshold for anomaly (you will tune this based on your normal training data)
    ANOMALY_THRESHOLD = 0.05 
    
    print("Edge Node Active. Listening to machinery...")
    
    # Simulate a loop of continuous monitoring
    try:
        while True:
            # In a real scenario, this is your mic stream. Here, we test a file.
            test_audio = "data/abnormal/sample_fail_01.wav" # Replace with real file
            
            features = extract_live_audio(test_audio)
            error_score = run_inference(features)
            
            if error_score > ANOMALY_THRESHOLD:
                print(f"⚠️ ANOMALY DETECTED! Error Score: {error_score:.4f}")
                # Here is where you trigger an alert to your Streamlit Dashboard!
            else:
                print(f"✅ Machine operating normally. Error Score: {error_score:.4f}")
                
            time.sleep(5) # Wait 5 seconds before the next check
            
    except KeyboardInterrupt:
        print("Edge Node Shutting Down.")