
# ============================================================
# EXPERIMENT 2: SMS SPAM CLASSIFICATION USING ANN
# ============================================================

# 1. INSTALL AND IMPORT LIBRARIES

!pip install -q kagglehub

import kagglehub
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, classification_report

# 2. DOWNLOAD DATASET USING KAGGLEHUB

path = kagglehub.dataset_download(
    "uciml/sms-spam-collection-dataset"
)

print("Dataset downloaded at:", path)

# Find CSV file automatically
csv_files = glob.glob(os.path.join(path, "*.csv"))

if not csv_files:
    raise FileNotFoundError("CSV dataset not found!")

df = pd.read_csv(csv_files[0], encoding='latin-1')

print("\nDataset loaded successfully!")
print(df.head())

# 3. DATA PREPROCESSING

df = df[['v1', 'v2']]

df.columns = ['label', 'message']

df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

df.dropna(inplace=True)

print("\nDataset information:")
print(df.info())

print("\nLabel distribution:")
print(df['label'].value_counts())

# 4. SEPARATE FEATURES AND LABELS

X = df['message']
y = df['label']

# 5. TRAIN-TEST SPLIT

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

X_train_tfidf = X_train_tfidf.toarray().astype('float32')
X_test_tfidf = X_test_tfidf.toarray().astype('float32')

y_train = np.asarray(y_train).astype('float32')
y_test = np.asarray(y_test).astype('float32')

print("\nTraining shape:", X_train_tfidf.shape)
print("Testing shape:", X_test_tfidf.shape)

# 7. BUILD ANN MODEL

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(X_train_tfidf.shape[1],)),

    tf.keras.layers.Dense(128, activation='relu'),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(64, activation='relu'),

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

# 11. PREDICTIONS

predictions = model.predict(X_test_tfidf)

y_pred = (predictions >= 0.5).astype(int).flatten()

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

# 14. ACCURACY AND LOSS GRAPHS

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()

# 15. CUSTOM MESSAGE PREDICTION

def predict_message(message):

    message_tfidf = vectorizer.transform([message])

    message_tfidf = message_tfidf.toarray().astype('float32')

    probability = model.predict(
        message_tfidf,
        verbose=0
    )[0][0]

    if probability >= 0.5:
        print("Prediction: SPAM")
    else:
        print("Prediction: HAM")

    print("Spam Probability:", round(float(probability) * 100, 2), "%")


# TEST CUSTOM MESSAGES

predict_message(
    "Congratulations! You have won a free iPhone. Claim now!"
)

predict_message(
    "Hey, are we meeting tomorrow for the college project?"
)
