import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd
import os

# Constants
MODEL_PATH = "voice_authentication_model.keras"
YOUR_VOICE_DIR = "voice_samples/you"
OTHERS_VOICE_DIR = "voice_samples/others"
EXPECTED_FRAMES = 49
MFCC_DIM = 13
THRESHOLD_SAMPLES = 25

# Process and pad/crop MFCC to expected shape
def process_mfcc(mfcc):
    if len(mfcc.shape) != 2 or mfcc.shape[1] != MFCC_DIM:
        print(f"⚠️ Invalid shape: {mfcc.shape}")
        return None

    if mfcc.shape[0] < EXPECTED_FRAMES:
        pad_width = EXPECTED_FRAMES - mfcc.shape[0]
        mfcc = np.vstack((mfcc, np.zeros((pad_width, MFCC_DIM))))
    else:
        mfcc = mfcc[:EXPECTED_FRAMES]

    mfcc = np.expand_dims(mfcc, axis=-1)  # Shape: (49, 13, 1)
    return mfcc

# Load and preprocess all MFCC files in a folder
def load_and_process_folder(folder_path, label):
    data = []
    for file in os.listdir(folder_path):
        if file.endswith(".npy"):
            path = os.path.join(folder_path, file)
            mfcc = np.load(path)
            mfcc = process_mfcc(mfcc)
            if mfcc is not None:
                data.append((mfcc, label))
    return data

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load samples
print("🔊 Loading your voice samples...")
your_samples = load_and_process_folder(YOUR_VOICE_DIR, 1)
print(f"✅ Loaded {len(your_samples)} of your samples")

print("🔉 Loading others' voice samples...")
others_samples = load_and_process_folder(OTHERS_VOICE_DIR, 0)
print(f"✅ Loaded {len(others_samples)} others' samples")

# Apply threshold
your_samples = your_samples[:THRESHOLD_SAMPLES]
others_samples = others_samples[:THRESHOLD_SAMPLES]
print(f"\n🎯 Using {len(your_samples)} samples from each class (threshold = {THRESHOLD_SAMPLES})")

# Prepare dataset
all_data = your_samples + others_samples
X = np.array([item[0] for item in all_data])  # Shape: (N, 49, 13, 1)
y = np.array([item[1] for item in all_data])  # Labels

# Predict
print("🤖 Running predictions...")
y_pred_probs = model.predict(X)
y_pred = (y_pred_probs > 0.7).astype("int32").flatten()

# Accuracy and report
accuracy = accuracy_score(y, y_pred)
print(f"\n✅ Test Accuracy: {accuracy * 100:.2f}%\n")

report = classification_report(y, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose()
report_df.to_csv("evaluation_log.csv", index=True)
print("📁 Evaluation log saved to evaluation_log.csv")

conf_matrix = confusion_matrix(y, y_pred)
print("\n🔢 Confusion Matrix:")
print(conf_matrix)
