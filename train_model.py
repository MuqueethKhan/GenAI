import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import re

# Load the data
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
    # Convert to lowercase
    text = text.lower()
    # Remove punctuation and special characters
    text = re.sub(r'[^\w\s]', '', text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text

# Main training function
def train_emotion_classifier():
    # Load data
    df = load_data('train.txt')
    print(f"Loaded {len(df)} samples")
    print("Emotion distribution:")
    print(df['emotion'].value_counts())
    print()

    # Preprocess texts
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

    print("Model Performance:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save model (optional)
    import joblib
    joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
    joblib.dump(classifier, 'emotion_classifier.pkl')
    print("\nModel and vectorizer saved as 'emotion_classifier.pkl' and 'tfidf_vectorizer.pkl'")

    return classifier, vectorizer

if __name__ == "__main__":
    train_emotion_classifier()