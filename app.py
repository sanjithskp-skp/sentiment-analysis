import streamlit as st
import joblib
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
model = joblib.load("models/sentiment_model.pkl")

tfidf = joblib.load("models/tfidf_vectorizer.pkl")
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def clean_text(text):

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    text = text.lower()

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)
st.title("🎬 Movie Sentiment Analyzer")
review = st.text_area(
    "Enter Movie Review"
)
if st.button("Predict"):
    clean = clean_text(review)

    vector = tfidf.transform([clean])

    prediction = model.predict(vector)
    if prediction[0] == 1:
      st.success("😊 Positive Review")
    else:
      st.error("😞 Negative Review")