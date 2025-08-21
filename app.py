import streamlit as st
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import pandas as pd

# Dummy Model Training
data = pd.DataFrame({
    'text': ['I love this', 'Horrible Movie', 'Amazing', 'Worst Product Ever', 'Very good experience'],
    'label': [1, 0, 1, 0, 1]
    })

X = data['text']
y = data['label']
model = make_pipeline(TfidfVectorizer(), LogisticRegression())
model.fit(X, y)

def fetch_news():
    url = 'https://inshorts.com/en/read'
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    headlines = [span.text for span in soup.find_all('span', itemprop = 'headline')]
    return headlines

# Prediction
def predict_sentiments(news_list):
    return model.predict(news_list)

# Streamlit UI
st.title("Live News Sentiment Analyzer")

news = fetch_news()
predictions = predict_sentiments(news)

for h, p in zip(news, predictions):
    st.write(f'**{h}**')
    st.markdown(f'Sentiment:{'😊 Positive' if p == 1 else '😠 Negative'}')
    st.markdown('---')

    
