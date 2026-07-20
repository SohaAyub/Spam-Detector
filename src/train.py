# ==========================================
# Spam Detector - Training Script
# ==========================================

# Import libraries
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# -------------------------------
# Load Dataset
# -------------------------------

df = pd.read_csv("spam.csv", encoding="latin-1")

# Remove unnecessary columns
df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], inplace=True)

# Rename columns
df.rename(columns={
    "v1": "label",
    "v2": "message"
}, inplace=True)

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Convert labels into numbers
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# -------------------------------
# Features and Target
# -------------------------------

X = df["message"]
y = df["label"]

# -------------------------------
# Train-Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# TF-IDF Vectorization
# -------------------------------

vectorizer = TfidfVectorizer(stop_words="english")

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# -------------------------------
# Train Model
# -------------------------------

model = MultinomialNB()

model.fit(X_train, y_train)

# -------------------------------
# Evaluate
# -------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy:.2%}")

# -------------------------------
# Save Model
# -------------------------------

joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model saved successfully!")
