# Sentiment Analysis Demo

Simple Streamlit app for sentiment analysis using Logistic Regression and Naive Bayes models trained on the Sentiment140 dataset.

## Quick Start (Local)

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Run the app:
   ```bash
   streamlit run streamlit_app.py
   ```

## Features

- Real-time sentiment analysis
- Side-by-side model comparison (Logistic Regression vs Naive Bayes)
- Confidence scores
- Text preprocessing display

## Models

- **Logistic Regression**: ~82% accuracy
- **Naive Bayes**: ~78% accuracy

Trained on 1.6M+ tweets from Sentiment140 dataset.

## Try These Examples

**Positive:**

- "I love this product!"
- "Great job, well done!"

**Negative:**

- "This is terrible"
- "I hate this service"
