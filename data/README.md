# 📧 Spam Detector using Machine Learning

## 📖 Project Overview

This project is a Machine Learning and Natural Language Processing (NLP) application that classifies SMS messages as **Spam** or **Ham (Not Spam)**. It uses the **SMS Spam Collection Dataset**, converts text messages into numerical features using **TF-IDF Vectorization**, and trains a **Multinomial Naive Bayes** classifier to identify spam messages.

---

## 🎯 Project Objectives

- Load and explore the SMS Spam Collection dataset.
- Clean and preprocess text messages.
- Convert text into numerical features using TF-IDF.
- Train a Multinomial Naive Bayes classifier.
- Evaluate the model using Accuracy, Precision, Recall, and F1 Score.
- Test the model with custom SMS messages.

---

## 📂 Project Structure

```text
Spam-Detector/
│
├── data/
│   └── README.md
│
├── images/
│
├── notebook/
│   └── Spam_Detector.ipynb
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── README.md
├── requirements.txt
```

---

## 📊 Dataset

**Dataset Name:** SMS Spam Collection

- Total Messages: 5,572
- Classes:
  - Ham (Legitimate Message)
  - Spam (Unwanted Message)

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes

---

## 🤖 Machine Learning Workflow

1. Import Libraries
2. Load Dataset
3. Explore Dataset
4. Clean Data
5. Convert Labels to Numbers
6. Split Dataset into Training and Testing Sets
7. Convert Text to Numerical Features (TF-IDF)
8. Train Multinomial Naive Bayes Model
9. Evaluate Model Performance
10. Predict Custom Messages

---

## 📈 Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

## 🚀 How to Run the Project

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Spam-Detector.git
```

### Navigate to the Project Folder

```bash
cd Spam-Detector
```

### Install Required Libraries

```bash
pip install -r requirements.txt
```

### Run the Notebook

Open the notebook inside the `notebook` folder using Jupyter Notebook or Google Colab.

---

## 📷 Results

The project includes:

- Spam vs Ham Distribution Chart
- Confusion Matrix
- Word Cloud for Spam Messages
- Word Cloud for Ham Messages

---

## 📌 Future Improvements

- Use Logistic Regression for comparison.
- Train an LSTM Deep Learning model.
- Deploy the model using Streamlit.
- Build a web application for real-time spam detection.

---

## 👨‍💻 Author

**Soha Ayub**

Software Engineering Student

AI & Machine Learning Enthusiast

---

## ⭐ If you like this project

Please consider giving this repository a ⭐ on GitHub.
