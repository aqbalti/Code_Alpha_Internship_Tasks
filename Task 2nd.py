import importlib.util
import subprocess
import sys

def install_if_missing(package):
    if importlib.util.find_spec(package) is None:
        print(f"{package} not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])


for pkg in ["pandas", "numpy", "matplotlib", "seaborn", "scikit-learn", "tensorflow", "librosa"]:
    install_if_missing(pkg)
    
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
import warnings
warnings.filterwarnings('ignore')


SAMPLE_RATE = 22050
DURATION = 3  
N_MFCC = 40
MAX_PAD_LENGTH = 130  

def create_synthetic_data(num_samples=1000):
    """
    Create synthetic MFCC features for demonstration.
    In practice, you would extract these from real audio files.
    """
    emotions = ['happy', 'sad', 'angry', 'neutral']
    X = []
    y = []
    
    for i in range(num_samples):
        emotion = np.random.choice(emotions)
        
        mfccs = np.random.randn(N_MFCC, MAX_PAD_LENGTH) * 0.1
        
        if emotion == 'happy':
            mfccs[0:5, :] += np.sin(np.linspace(0, 5*np.pi, MAX_PAD_LENGTH)) * 0.5
            mfccs[10:15, :] += np.random.rand(5, MAX_PAD_LENGTH) * 0.3
        elif emotion == 'sad':
            mfccs[5:10, :] -= np.sin(np.linspace(0, 3*np.pi, MAX_PAD_LENGTH)) * 0.4
            mfccs[15:20, :] -= np.random.rand(5, MAX_PAD_LENGTH) * 0.2
        elif emotion == 'angry':
            mfccs[0:10, :] += (np.random.rand(10, MAX_PAD_LENGTH) - 0.5) * 0.8
            mfccs[20:25, :] += np.random.rand(5, MAX_PAD_LENGTH) * 0.4
        
        X.append(mfccs)
        y.append(emotion)
    
    return np.array(X), np.array(y)

print("Creating synthetic data...")
X, y = create_synthetic_data(1000)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42, stratify=y_encoded)

X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

print(f"Training data shape: {X_train.shape}")
print(f"Test data shape: {X_test.shape}")

def create_cnn_model(input_shape, num_classes):
    model = models.Sequential()
    
    # First CNN layer
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Second CNN layer
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Third CNN layer
    model.add(layers.Conv2D(128, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Flatten and dense layers
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation='softmax'))
    
    return model

# Create model
input_shape = (N_MFCC, MAX_PAD_LENGTH, 1)
num_classes = len(np.unique(y_encoded))
model = create_cnn_model(input_shape, num_classes)

# Compile model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

print("Training model...")
history = model.fit(X_train, y_train,
                    epochs=50,
                    batch_size=32,
                    validation_split=0.2,
                    verbose=1)

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()

# Evaluate on test set
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")

# Predictions
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

# Classification report
print("\nClassification Report:")
print(classification_report(y_true_classes, y_pred_classes, 
                            target_names=label_encoder.classes_))

# Confusion matrix
cm = confusion_matrix(y_true_classes, y_pred_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

def extract_mfcc_from_audio(file_path, n_mfcc=40, max_pad_len=130):
    """
    Extract MFCC features from an audio file.
    Use this function when working with real audio data.
    """
    try:
        # Load audio file
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)
        
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        
        # Pad or truncate to max_pad_len
        if mfccs.shape[1] < max_pad_len:
            pad_width = max_pad_len - mfccs.shape[1]
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
        else:
            mfccs = mfccs[:, :max_pad_len]
            
        return mfccs
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

print("""
To use this with real data:

1. Download a speech emotion dataset (RAVDESS, TESS, or EMO-DB)
2. Organize the audio files by emotion in folders
3. Replace the synthetic data generation with code that:
   a. Iterates through all audio files
   b. Extracts MFCC features using extract_mfcc_from_audio()
   c. Creates labels based on folder names or file naming conventions

Example for RAVDESS:
- Files are named like "03-01-06-01-01-01-12.wav"
- The third number represents emotion (01=neutral, 02=calm, 03=happy, etc.)
""")