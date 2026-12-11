
# ============================================================
# EXPERIMENT 2: EMAIL / SMS SPAM CLASSIFICATION USING ANN
# ============================================================

# 1. IMPORT LIBRARIES

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from google.colab import files

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 2. LOAD DATASET

uploaded = files.upload()

file_name = next(iter(uploaded))

df = pd.read_csv(file_name, encoding='latin-1')

print("Dataset loaded successfully!")
print(df.head())

# 3. DATA PREPROCESSING

# Keep only required columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['label', 'message']

# Convert labels into numerical values
# ham = 0, spam = 1

df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

# Remove missing values
df.dropna(inplace=True)

print("\nDataset information:")
print(df.info())

print("\nLabel distribution:")
print(df['label'].value_counts())

# 4. SEPARATE FEATURES AND LABELS

X = df['message']
y = df['label']

# 5. SPLIT DATASET INTO TRAINING AND TESTING

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. FEATURE EXTRACTION USING TF-IDF

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english'
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Convert sparse matrices into dense arrays
X_train_tfidf = X_train_tfidf.toarray().astype('float32')
X_test_tfidf = X_test_tfidf.toarray().astype('float32')

y_train = np.asarray(y_train).astype('float32')
y_test = np.asarray(y_test).astype('float32')

print("\nTraining data shape:", X_train_tfidf.shape)
print("Testing data shape:", X_test_tfidf.shape)

# 7. BUILD ANN MODEL

model = tf.keras.Sequential([

    # Input layer
    tf.keras.layers.Input(shape=(X_train_tfidf.shape[1],)),

    # Hidden layer
    tf.keras.layers.Dense(128, activation='relu'),

    # Dropout to reduce overfitting
    tf.keras.layers.Dropout(0.3),

    # Hidden layer
    tf.keras.layers.Dense(64, activation='relu'),

    # Output layer: Binary classification
    tf.keras.layers.Dense(1, activation='sigmoid')

])

# 8. COMPILE MODEL

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 9. TRAIN MODEL

history = model.fit(
    X_train_tfidf,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# 10. EVALUATE MODEL

test_loss, test_accuracy = model.evaluate(
    X_test_tfidf,
    y_test
)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

# 11. MAKE PREDICTIONS

predictions = model.predict(X_test_tfidf)

# Convert probabilities into 0 or 1
y_pred = (predictions >= 0.5).astype(int).flatten()

print("\nPredicted labels:", y_pred[:15])
print("Actual labels:   ", y_test[:15].astype(int))

# 12. CLASSIFICATION REPORT

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    target_names=['Ham', 'Spam']
))

# 13. CONFUSION MATRIX

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')

plt.xticks([0, 1], ['Ham', 'Spam'])
plt.yticks([0, 1], ['Ham', 'Spam'])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j],
                 ha='center', va='center', fontsize=14)

plt.colorbar()
plt.show()

# 14. PLOT ACCURACY AND LOSS

plt.figure(figsize=(12, 4))

# Accuracy
plt.subplot(1, 2, 1)

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# Loss
plt.subplot(1, 2, 2)

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()

# 15. TEST WITH YOUR OWN MESSAGE

def predict_message(message):

    # Convert message into TF-IDF features
    message_tfidf = vectorizer.transform([message])

    # Convert to dense array
    message_tfidf = message_tfidf.toarray().astype('float32')

    # Predict probability
    probability = model.predict(message_tfidf, verbose=0)[0][0]

    # Classify
    if probability >= 0.5:
        print("Prediction: SPAM")
    else:
        print("Prediction: HAM")

    print("Spam Probability:", round(float(probability) * 100, 2), "%")


# Try custom messages

predict_message("Congratulations! You have won a free iPhone. Claim now!")

predict_message("Hey, are we meeting tomorrow for the college project?")
