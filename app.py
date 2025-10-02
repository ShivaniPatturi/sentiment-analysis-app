import streamlit as st
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords if not done yet
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Function to clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = text.split()
    text = [word for word in text if word not in stop_words]
    return " ".join(text)

st.title("📝 Sentiment Analysis Tool")
st.write("Type any review, and I will predict if it's Positive or Negative!")

# Input from user
user_input = st.text_area("Enter Review:")

# Load model and vectorizer (trained earlier)
with open("sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

if st.button("Analyze"):
    cleaned_input = clean_text(user_input)
    vect_input = vectorizer.transform([cleaned_input]).toarray()
    prediction = model.predict(vect_input)[0]
    st.write("Prediction:", "Positive" if prediction==1 else "Negative")
