import tensorflow as tf
import numpy as np
import sounddevice as sd
import librosa
import socket
import time

ESP_IP = "192.168.159.117"  
ESP_PORT = 12345       
THRESHOLD = 0.8  


def record_audio(duration=3, sample_rate=16000):
    print("Recording...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1)
    sd.wait()
    print("Done recording")
    return audio.flatten()


def extract_features(audio, sample_rate=16000):
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
    return mfccs.T


def send_command_to_esp(command):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((ESP_IP, ESP_PORT))
            s.sendall((command + '\n').encode())
            response = s.recv(1024).decode().strip()
            print(f"Sent command to ESP32: {command}")
            print("ESP32 response:", response)
    except Exception as e:
        print(f"Failed to send command to ESP32: {e}")


def test_authentication():
    model = tf.keras.models.load_model("voice_authentication_model.keras")
    
    print("Say something to authenticate...")
    audio = record_audio(duration=3)
    
    features = extract_features(audio)
    
    expected_length = model.input_shape[1]
    if features.shape[0] < expected_length:
        padding = np.zeros((expected_length - features.shape[0], features.shape[1]))
        features = np.vstack((features, padding))
    else:
        features = features[:expected_length]
    
    features = np.expand_dims(features, axis=0)
    
    prediction = model.predict(features)[0][0]
    print(f"Authentication score: {prediction:.4f}")
    
    if prediction > THRESHOLD:
        print("✅ Authentication SUCCESSFUL")
        send_command_to_esp("ON")
    else:
        print("❌ Authentication FAILED")
        send_command_to_esp("OFF")


if __name__ == "__main__":
    test_authentication()
