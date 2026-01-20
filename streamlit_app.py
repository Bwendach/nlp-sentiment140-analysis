import streamlit as st
import joblib
import re
import string

# Set page config
st.set_page_config(
    page_title="Sentiment Analysis Demo",
    page_icon="😊",
    layout="centered",
    initial_sidebar_state="collapsed",
    menu_items=None
)

model_lr = joblib.load('model/logistic_regression_model.pkl')
model_nb = joblib.load('model/naive_bayes_model.pkl')
vectorizer = joblib.load('model/tfidf_vectorizer.pkl')

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    return text.strip()

st.markdown("""
<style>
    .header {
        text-align: center;
        margin-bottom: 2rem;
    }
    .header h1 {
        color: #333;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    .header p {
        color: #666;
        font-size: 1.1rem;
    }

    .status-indicator {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .online {
        background-color: #4CAF50;
        color: white;
    }

    .error-message {
        background-color: #ffebee;
        color: #c62828;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .results-section {
        margin-top: 2rem;
    }
    .results-section h2 {
        color: #333;
        margin-bottom: 1rem;
    }

    .result-card {
        border: 2px solid #e0e0e0;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        background-color: #fafafa;
        min-height: 180px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .result-card h3 {
        margin-bottom: 0.5rem;
        color: #333;
        font-size: 1.1rem;
    }

    .sentiment-display {
        margin-bottom: 0.5rem;
    }
    .sentiment-emoji {
        font-size: 2.5rem;
        display: block;
        margin-bottom: 0.25rem;
    }
    .sentiment-label {
        font-size: 1.2rem;
        font-weight: bold;
    }
    .confidence {
        color: #666;
        font-size: 0.9rem;
    }

    .input-summary {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 8px;
        margin-top: 1rem;
    }
    .input-summary h4 {
        margin-bottom: 0.5rem;
        color: #333;
    }
    .text-comparison div {
        margin-bottom: 0.5rem;
    }

    .footer {
        text-align: center;
        margin-top: 3rem;
        padding-top: 2rem;
        border-top: 1px solid #e0e0e0;
        color: #666;
    }
    .footer p {
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="header"><h1>Sentiment Analysis Demo</h1><p>Test your text with Logistic Regression and Naive Bayes models</p></div>', unsafe_allow_html=True)

models_loaded = True
st.markdown(f"""
<div class="status-indicator online">
    <span class="status-dot" style="width: 10px; height: 10px; border-radius: 50%; background-color: white; display: inline-block;"></span>
    <span class="status-text">Models Loaded</span>
</div>
<div style="font-size: 0.9rem; color: #666; margin-bottom: 1rem;">LR: ✅ | NB: ✅ | Vec: ✅</div>
""", unsafe_allow_html=True)

text = st.text_area(
    "Enter text to analyze sentiment...",
    placeholder="e.g., 'I love this product!' or 'This is terrible service'",
    height=100
)

col1, col2 = st.columns(2)
with col1:
    analyze_clicked = st.button("Analyze Sentiment", type="primary", use_container_width=True)
with col2:
    clear_clicked = st.button("Clear", use_container_width=True)

if clear_clicked:
    st.rerun()

error = ""

if analyze_clicked:
    if not text.strip():
        error = "Please enter some text to analyze"
    elif not models_loaded:
        error = "Models are not loaded"
    else:
        clean = clean_text(text)
        X = vectorizer.transform([clean])
        
        lr_pred = model_lr.predict(X)[0]
        nb_pred = model_nb.predict(X)[0]
        
        lr_conf = max(model_lr.predict_proba(X)[0])
        nb_conf = max(model_nb.predict_proba(X)[0])
        
        st.markdown('<div class="results-section"><h2>Analysis Results</h2></div>', unsafe_allow_html=True)
        
        col_lr, col_nb = st.columns(2)
        
        with col_lr:
            lr_pred_str = str(lr_pred)
            sentiment_lr = "Positive" if "4" in lr_pred_str else "Negative"
            color_lr = "#4CAF50" if "4" in lr_pred_str else "#f44336"
            emoji_lr = "😊" if "4" in lr_pred_str else "😔"
            
            st.markdown(f"""
            <div class="result-card">
                <h3>Logistic Regression</h3>
                <div class="sentiment-display">
                    <span class="sentiment-emoji" style="color: {color_lr};">{emoji_lr}</span>
                    <span class="sentiment-label" style="color: {color_lr};">{sentiment_lr}</span>
                </div>
                <div class="confidence">Confidence: {lr_conf:.1%}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col_nb:
            nb_pred_str = str(nb_pred)
            sentiment_nb = "Positive" if "4" in nb_pred_str else "Negative"
            color_nb = "#4CAF50" if "4" in nb_pred_str else "#f44336"
            emoji_nb = "😊" if "4" in nb_pred_str else "😔"
            
            st.markdown(f"""
            <div class="result-card">
                <h3>Naive Bayes</h3>
                <div class="sentiment-display">
                    <span class="sentiment-emoji" style="color: {color_nb};">{emoji_nb}</span>
                    <span class="sentiment-label" style="color: {color_nb};">{sentiment_nb}</span>
                </div>
                <div class="confidence">Confidence: {nb_conf:.1%}</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="input-summary">
            <h4>Text Processing</h4>
            <div class="text-comparison">
                <div><strong>Original:</strong> "{text}"</div>
                <div><strong>Cleaned:</strong> "{clean}"</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

if error:
    st.markdown(f"""
    <div class="error-message">
        <span>⚠️</span>
        <span>{error}</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    <p><strong>Sentiment Analysis Demo</strong> - Group 2 NLP Final Project</p>
    <p>Built with Streamlit • Models trained on Sentiment140 dataset</p>
</div>
""", unsafe_allow_html=True)