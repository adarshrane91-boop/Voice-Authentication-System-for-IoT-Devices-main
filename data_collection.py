import numpy as np
import librosa
import sounddevice as sd
import matplotlib.pyplot as plt
import os
from datetime import datetime


os.makedirs("voice_samples/you", exist_ok=True)
os.makedirs("voice_samples/others", exist_ok=True)

def record_audio(duration=3, sample_rate=16000):
    print("Recording...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1)
    sd.wait()
    print("Done recording")
    return audio.flatten()

def extract_features(audio, sample_rate=16000):
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
    return mfccs.T


def visualize_audio(audio, sample_rate=16000):
    plt.figure(figsize=(10, 4))
    plt.plot(np.linspace(0, len(audio)/sample_rate, len(audio)), audio)
    plt.title("Audio Waveform")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.show()


def collect_samples(person_type="you", num_samples=20, duration=3, sample_rate=16000):
    i = 0
    while i < num_samples:
        if person_type == "you":
            print(f"\nRecording YOUR voice sample {i+1}/{num_samples}")
            print("Say a command like 'Turn on the lights' or 'Turn off the lights'")
        else:
            print(f"\nRecording OTHER person's voice sample {i+1}/{num_samples}")
            print("Have someone else say similar commands")

        input("Press Enter to start recording...")
        audio = record_audio(duration, sample_rate)

        visualize_audio(audio, sample_rate)

        features = extract_features(audio, sample_rate)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        audio_filename = f"voice_samples/{person_type}/audio_{timestamp}_{i}.npy"
        features_filename = f"voice_samples/{person_type}/features_{timestamp}_{i}.npy"

        np.save(audio_filename, audio)
        np.save(features_filename, features)

        print(f"Saved to {audio_filename} and {features_filename}")

        response = input("Was this recording good? (y/n): ")
        if response.lower() == 'y':
            i += 1
        else:
            print("Let's try again for this sample.")


if __name__ == "__main__":
    print("Voice Sample Collection")
    while True:
        print("\nMenu:")
        print("1. Record YOUR voice samples")
        print("2. Record OTHER person's voice samples")
        print("3. Exit")

        choice = input("Enter your choice (1/2/3): ").strip()

        if choice == "1":
            collect_samples("you", num_samples=30)
        elif choice == "2":
            collect_samples("others", num_samples=30)
        elif choice == "3":
            print("Exiting program.")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")
