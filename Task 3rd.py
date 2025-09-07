import importlib.util
import subprocess
import sys

package_name = "tensorflow"

if importlib.util.find_spec(package_name) is None:
    print(f"{package_name} not found. Installing...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
else:
    print(f"{package_name} is already installed.")

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# 1. Load and Prepare Data
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()  # using MNIST for demo

# Preprocessing
X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
X_test = X_test.reshape(-1, 28, 28, 1) / 255.0

y_train = tf.keras.utils.to_categorical(y_train, num_classes=10)
y_test = tf.keras.utils.to_categorical(y_test, num_classes=10)

# 2. Create CNN Model
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 3. Train the Model
print("Training the model...")
history = model.fit(X_train, y_train, 
                    epochs=2,
                    batch_size=128,
                    validation_split=0.1)

# 4. Evaluate on Test Set
print("\nModel Evaluation:")
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\nTest Accuracy: {test_acc:.4f}")
