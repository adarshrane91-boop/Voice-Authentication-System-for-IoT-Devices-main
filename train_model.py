import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def load_data():
    your_features = []
    other_features = []
    
    
    for file in glob.glob("voice_samples/you/features_*.npy"):
        feature = np.load(file)
        your_features.append(feature)
    
    
    for file in glob.glob("voice_samples/others/features_*.npy"):
        feature = np.load(file)
        other_features.append(feature)
    
   
    max_length = max([x.shape[0] for x in your_features + other_features])
    
    
    your_features_padded = []
    other_features_padded = []
    
    for feature in your_features:
        if feature.shape[0] < max_length:
            padding = np.zeros((max_length - feature.shape[0], feature.shape[1]))
            feature = np.vstack((feature, padding))
        else:
            feature = feature[:max_length]
        your_features_padded.append(feature)
    
    for feature in other_features:
        if feature.shape[0] < max_length:
            padding = np.zeros((max_length - feature.shape[0], feature.shape[1]))
            feature = np.vstack((feature, padding))
        else:
            feature = feature[:max_length]
        other_features_padded.append(feature)
    
  
    your_labels = np.ones(len(your_features_padded))
    other_labels = np.zeros(len(other_features_padded))
    
 
    X = np.array(your_features_padded + other_features_padded)
    y = np.concatenate([your_labels, other_labels])
    
  
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test


def create_voice_model(input_shape):
    model = models.Sequential([
        layers.Conv1D(64, 5, activation='relu', input_shape=input_shape),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 5, activation='relu'),
        layers.MaxPooling1D(2),
        layers.Conv1D(256, 5, activation='relu'),
        layers.GlobalAveragePooling1D(),
        layers.Dense(512, activation='relu'),
        layers.Dense(128, activation='relu'),
        layers.Dense(1, activation='sigmoid')  
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


def train_model():
   
    X_train, X_test, y_train, y_test = load_data()
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
   
    input_shape = (X_train.shape[1], X_train.shape[2])
    

    model = create_voice_model(input_shape)
    
    
    history = model.fit(
        X_train, y_train,
        epochs=30,
        validation_data=(X_test, y_test),
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
        ]
    )
    
 
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test accuracy: {accuracy:.4f}")
    
    
    model.save("voice_authentication_model.keras")
    print("Model saved to 'voice_authentication_model'")
    
   
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()
    
    return model

if __name__ == "__main__":
   
    model = train_model()