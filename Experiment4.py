
# ============================================================
# EXPERIMENT 4: MULTICLASS FLOWER CLASSIFICATION USING ANN
# ============================================================

# 1. IMPORT LIBRARIES

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from tensorflow.keras.utils import to_categorical

# 2. LOAD IRIS DATASET

iris = load_iris()

X = iris.data
y = iris.target

print("Dataset loaded successfully!")

print("\nFeatures:")
print(iris.feature_names)

print("\nFlower classes:")
print(iris.target_names)

print("\nDataset shape:", X.shape)
print("Labels shape:", y.shape)

# 3. DATA PREPROCESSING

# Convert labels into one-hot encoded format

y = to_categorical(y, num_classes=3)

print("\nOne-hot encoded labels:")
print(y[:5])

# 4. SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=np.argmax(y, axis=1)
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# 5. FEATURE SCALING

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature scaling completed!")

# 6. BUILD ANN MODEL

model = tf.keras.Sequential([

    # Input layer
    tf.keras.layers.Input(shape=(4,)),

    # Hidden layer
    tf.keras.layers.Dense(16, activation='relu'),

    # Second hidden layer
    tf.keras.layers.Dense(8, activation='relu'),

    # Output layer: 3 flower classes
    tf.keras.layers.Dense(3, activation='softmax')

])

# 7. COMPILE MODEL

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 8. TRAIN MODEL

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=8,
    validation_split=0.2,
    verbose=1
)

# 9. EVALUATE MODEL

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test
)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

# 10. MAKE PREDICTIONS

predictions = model.predict(X_test)

# Get class with highest probability
y_pred = np.argmax(predictions, axis=1)

# Convert one-hot actual labels into class numbers
y_actual = np.argmax(y_test, axis=1)

print("\nPredicted classes:", y_pred[:10])
print("Actual classes:", y_actual[:10])

# 11. CLASSIFICATION REPORT

print("\nClassification Report:")

print(classification_report(
    y_actual,
    y_pred,
    target_names=iris.target_names
))

# 12. CONFUSION MATRIX

cm = confusion_matrix(y_actual, y_pred)

plt.figure(figsize=(7, 5))

plt.imshow(cm, cmap='Blues')

plt.title("Iris Flower Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks([0, 1, 2], iris.target_names)
plt.yticks([0, 1, 2], iris.target_names)

for i in range(3):
    for j in range(3):
        plt.text(j, i, cm[i, j],
                 ha='center', va='center', fontsize=14)

plt.colorbar()
plt.show()

# 13. PLOT ACCURACY AND LOSS

plt.figure(figsize=(12, 4))

# Accuracy graph
plt.subplot(1, 2, 1)

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

# Loss graph
plt.subplot(1, 2, 2)

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

# 14. CUSTOM FLOWER PREDICTION

def predict_flower(features):

    # Features: sepal length, sepal width,
    # petal length, petal width

    features = np.array(features).reshape(1, -1)

    # Scale input features
    features = scaler.transform(features)

    # Predict probabilities
    prediction = model.predict(features, verbose=0)

    # Get predicted class
    predicted_class = np.argmax(prediction, axis=1)[0]

    print("\nPredicted Flower:", iris.target_names[predicted_class])

    print("Class Probabilities:")

    for i, name in enumerate(iris.target_names):
        print(name, ":", round(float(prediction[0][i]) * 100, 2), "%")


# Example prediction

sample_flower = [
    5.1,  # Sepal length
    3.5,  # Sepal width
    1.4,  # Petal length
    0.2   # Petal width
]

predict_flower(sample_flower)

# ============================================================
# EXPERIMENT COMPLETED
# ============================================================
