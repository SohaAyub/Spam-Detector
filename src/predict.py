# ==========================================
# Spam Detector - Prediction Script
# ==========================================

import joblib

# -------------------------------
# Load Saved Model
# -------------------------------

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# -------------------------------
# Custom Messages
# -------------------------------

messages = [

    "Congratulations! You won a free iPhone.",

    "Hi Soha, class starts at 9 AM tomorrow.",

    "Claim your FREE vacation now!",

    "Meeting is scheduled for tomorrow afternoon.",

    "You have won a $1000 gift card. Click here!"

]

# -------------------------------
# Convert Text
# -------------------------------

messages_vector = vectorizer.transform(messages)

# -------------------------------
# Predict
# -------------------------------

predictions = model.predict(messages_vector)

# -------------------------------
# Display Results
# -------------------------------

for message, prediction in zip(messages, predictions):

    if prediction == 1:
        label = "Spam"
    else:
        label = "Ham"

    print("=" * 50)
    print("Message:")
    print(message)
    print("Prediction:", label)
