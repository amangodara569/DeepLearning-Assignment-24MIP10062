
# ============================================================
# EXPERIMENT 5: EFFECT OF HIDDEN LAYERS AND HYPERPARAMETERS
# ON ANN PERFORMANCE
# ============================================================

# 1. IMPORT LIBRARIES

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# 2. LOAD BREAST CANCER WISCONSIN DATASET

data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset loaded successfully!")

print("\nDataset shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeatures:")
print(data.feature_names)

print("\nClasses:")
print(data.target_names)

# 3. DATA PREPROCESSING

# Split dataset into training and testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# 4. FUNCTION TO BUILD ANN MODEL

def build_model(hidden_layers, learning_rate=0.001, dropout=0.0):

    model = tf.keras.Sequential()

    model.add(
        tf.keras.layers.Input(shape=(X_train.shape[1],))
    )

    for neurons in hidden_layers:

        model.add(
            tf.keras.layers.Dense(
                neurons,
                activation='relu'
            )
        )

        if dropout > 0:
            model.add(
                tf.keras.layers.Dropout(dropout)
            )

    model.add(
        tf.keras.layers.Dense(1, activation='sigmoid')
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate
    )

    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


# 5. EXPERIMENT 1: EFFECT OF NUMBER OF HIDDEN LAYERS

architectures = {
    "1 Hidden Layer": [64],
    "2 Hidden Layers": [64, 32],
    "3 Hidden Layers": [64, 32, 16]
}

architecture_results = {}
architecture_histories = {}

for name, layers in architectures.items():

    print("\nTraining:", name)

    model = build_model(layers)

    history = model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )

    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    architecture_results[name] = accuracy
    architecture_histories[name] = history

    print("Test Accuracy:", accuracy * 100, "%")


# 6. COMPARE DIFFERENT ARCHITECTURES

plt.figure(figsize=(10, 5))

plt.bar(
    architecture_results.keys(),
    architecture_results.values()
)

plt.title("Effect of Hidden Layers on ANN Accuracy")
plt.xlabel("ANN Architecture")
plt.ylabel("Test Accuracy")

plt.ylim(0, 1.05)
plt.grid(axis='y')

plt.show()


# 7. PLOT LOSS CURVES FOR DIFFERENT ARCHITECTURES

plt.figure(figsize=(10, 5))

for name, history in architecture_histories.items():

    plt.plot(
        history.history['val_loss'],
        label=name
    )

plt.title("Validation Loss - Different Hidden Layers")
plt.xlabel("Epochs")
plt.ylabel("Validation Loss")
plt.legend()
plt.grid()

plt.show()


# 8. EXPERIMENT 2: EFFECT OF LEARNING RATE

learning_rates = [0.1, 0.01, 0.001, 0.0001]

lr_results = {}

for lr in learning_rates:

    print("\nLearning Rate:", lr)

    model = build_model(
        [64, 32],
        learning_rate=lr
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )

    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    lr_results[lr] = accuracy

    print("Test Accuracy:", accuracy * 100, "%")


# Plot learning rate comparison

plt.figure(figsize=(8, 5))

plt.plot(
    list(lr_results.keys()),
    list(lr_results.values()),
    marker='o'
)

plt.xscale('log')

plt.title("Effect of Learning Rate on ANN Accuracy")
plt.xlabel("Learning Rate")
plt.ylabel("Test Accuracy")
plt.grid()

plt.show()


# 9. EXPERIMENT 3: EFFECT OF BATCH SIZE

batch_sizes = [16, 32, 64, 128]

batch_results = {}

for batch in batch_sizes:

    print("\nBatch Size:", batch)

    model = build_model([64, 32])

    history = model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=batch,
        validation_split=0.2,
        verbose=0
    )

    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    batch_results[batch] = accuracy

    print("Test Accuracy:", accuracy * 100, "%")


# Plot batch size comparison

plt.figure(figsize=(8, 5))

plt.plot(
    list(batch_results.keys()),
    list(batch_results.values()),
    marker='o'
)

plt.title("Effect of Batch Size on ANN Accuracy")
plt.xlabel("Batch Size")
plt.ylabel("Test Accuracy")
plt.grid()

plt.show()


# 10. EXPERIMENT 4: EFFECT OF DROPOUT

dropout_rates = [0.0, 0.2, 0.3, 0.5]

dropout_results = {}

for rate in dropout_rates:

    print("\nDropout Rate:", rate)

    model = build_model(
        [64, 32],
        dropout=rate
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )

    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    dropout_results[rate] = accuracy

    print("Test Accuracy:", accuracy * 100, "%")


# Plot dropout comparison

plt.figure(figsize=(8, 5))

plt.plot(
    list(dropout_results.keys()),
    list(dropout_results.values()),
    marker='o'
)

plt.title("Effect of Dropout on ANN Accuracy")
plt.xlabel("Dropout Rate")
plt.ylabel("Test Accuracy")
plt.grid()

plt.show()


# 11. EFFECT OF NUMBER OF EPOCHS

model = build_model([64, 32])

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    verbose=0
)

plt.figure(figsize=(10, 5))

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.title("Effect of Epochs on ANN Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.legend()
plt.grid()

plt.show()


# 12. TRAINING AND VALIDATION LOSS

plt.figure(figsize=(10, 5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.title("Training vs Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")

plt.legend()
plt.grid()

plt.show()


# 13. FINAL MODEL EVALUATION

final_model = build_model(
    [64, 32],
    learning_rate=0.001,
    dropout=0.2
)

final_history = final_model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=0
)

test_loss, test_accuracy = final_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n========== FINAL MODEL RESULTS ==========")

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")


# 14. CLASSIFICATION REPORT

y_pred = (
    final_model.predict(X_test) >= 0.5
).astype(int).flatten()

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=data.target_names
    )
)


# 15. HYPERPARAMETER COMPARISON TABLE

print("\n========== HYPERPARAMETER RESULTS ==========")

print("\nHidden Layer Results:")
print(pd.Series(architecture_results))

print("\nLearning Rate Results:")
print(pd.Series(lr_results))

print("\nBatch Size Results:")
print(pd.Series(batch_results))

print("\nDropout Results:")
print(pd.Series(dropout_results))

# ============================================================
# EXPERIMENT COMPLETED
# ============================================================
