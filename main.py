import pandas as pd
import numpy as np
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("Loading dataset...")

# Load CSV files
indian = pd.read_excel("indian_news.xlsx")

# select correct columns
indian = indian[["Text", "Label"]]

# rename columns to match other datasets
indian = indian.rename(columns={"Text": "text", "Label": "label"})

# remove empty rows
indian = indian.dropna()
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine datasets
data = pd.concat([fake, true, indian])

# Keep only text and label columns
data = data[["text", "label"]]

print("Cleaning text...")

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

data["text"] = data["text"].apply(clean_text)

# Split data
X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

print("Converting text to numbers (TF-IDF)...")

# Convert text to numerical vectors
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Training model...")

# Train model
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# Predict
y_pred = model.predict(X_test_tfidf)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# User input prediction
def predict_news(news):
    news = clean_text(news)
    vector = vectorizer.transform([news])
    prediction = model.predict(vector)

    if prediction[0] == 1:
        print("This news is REAL ✅")
    else:
        print("This news is FAKE ❌")

print("\nEnter your own news text to test:")
user_input = input()
predict_news(user_input)
