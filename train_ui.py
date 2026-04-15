import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import re
import joblib
import time

# Set page config
st.set_page_config(page_title="Emotion Classifier Trainer", page_icon="😊", layout="wide")

# Title
st.title("Emotion Classification Model Trainer")
st.markdown("Train a machine learning model to classify emotions from text data.")

# Load the data
@st.cache_data
def load_data(file_path):
    texts = []
    labels = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if ';' in line:
                text, label = line.rsplit(';', 1)
                texts.append(text.strip())
                labels.append(label.strip())
    return pd.DataFrame({'text': texts, 'emotion': labels})

# Preprocess text
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = ' '.join(text.split())
    return text

# Train the model
@st.cache_data
def train_model(_df):
    # Preprocess texts
    df = _df.copy()
    df['processed_text'] = df['text'].apply(preprocess_text)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'], df['emotion'],
        test_size=0.2, random_state=42, stratify=df['emotion']
    )

    # Vectorize text
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train classifier
    classifier = LogisticRegression(random_state=42, max_iter=1000)
    classifier.fit(X_train_vec, y_train)

    # Predict and evaluate
    y_pred = classifier.predict(X_test_vec)

    return classifier, vectorizer, X_test, y_test, y_pred

# Main app
def main():
    # Load data
    try:
        df = load_data('train.txt')
        st.success(f"✅ Loaded {len(df)} samples from train.txt")
    except FileNotFoundError:
        st.error("❌ train.txt file not found!")
        return

    # Data overview
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Data Overview")
        st.write(f"**Total samples:** {len(df)}")
        st.write("**Emotion distribution:**")
        emotion_counts = df['emotion'].value_counts()
        st.bar_chart(emotion_counts)

    with col2:
        st.subheader("📝 Sample Data")
        st.dataframe(df.head(10), use_container_width=True)

    # Training section
    st.header("🚀 Model Training")

    if st.button("Train Model", type="primary"):
        with st.spinner("Training model... This may take a few moments."):
            progress_bar = st.progress(0)
            time.sleep(0.5)  # Simulate loading

            # Train model
            classifier, vectorizer, X_test, y_test, y_pred = train_model(df)
            progress_bar.progress(50)

            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)
            progress_bar.progress(100)

            # Save model
            joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
            joblib.dump(classifier, 'emotion_classifier.pkl')

            st.success("✅ Model trained successfully!")

            # Display results
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("📈 Performance Metrics")
                st.metric("Accuracy", f"{accuracy:.1%}")
                st.metric("Precision (weighted)", f"{report['weighted avg']['precision']:.1%}")
                st.metric("Recall (weighted)", f"{report['weighted avg']['recall']:.1%}")
                st.metric("F1-Score (weighted)", f"{report['weighted avg']['f1-score']:.1%}")

            with col2:
                st.subheader("📋 Classification Report")
                report_df = pd.DataFrame(report).transpose()
                st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)

    # Prediction section
    st.header("🔮 Test Predictions")

    # Load model if exists
    try:
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        classifier = joblib.load('emotion_classifier.pkl')
        model_loaded = True
    except:
        st.warning("⚠️ No trained model found. Please train the model first.")
        model_loaded = False

    if model_loaded:
        test_text = st.text_area("Enter text to classify:", "I am so happy today!")

        if st.button("Predict Emotion"):
            if test_text.strip():
                # Preprocess and predict
                processed = preprocess_text(test_text)
                vectorized = vectorizer.transform([processed])
                prediction = classifier.predict(vectorized)[0]
                probabilities = classifier.predict_proba(vectorized)[0]
                emotions = classifier.classes_

                # Get top 3 predictions
                top_indices = probabilities.argsort()[-3:][::-1]
                top_emotions = [(emotions[i], probabilities[i]) for i in top_indices]

                st.success(f"Predicted emotion: **{prediction}**")

                st.subheader("Top 3 Predictions:")
                for emotion, prob in top_emotions:
                    st.write(f"- {emotion}: {prob:.1%}")
            else:
                st.error("Please enter some text to classify.")

if __name__ == "__main__":
    main()