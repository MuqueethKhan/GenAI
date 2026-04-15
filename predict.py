import joblib
import re

# Load the trained model and vectorizer
def load_model():
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    classifier = joblib.load('emotion_classifier.pkl')
    return vectorizer, classifier

# Preprocess text (same as in training)
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = ' '.join(text.split())
    return text

# Predict emotion
def predict_emotion(text, vectorizer, classifier):
    processed = preprocess_text(text)
    vectorized = vectorizer.transform([processed])
    prediction = classifier.predict(vectorized)[0]
    probabilities = classifier.predict_proba(vectorized)[0]
    emotions = classifier.classes_

    # Get top 3 predictions with probabilities
    top_indices = probabilities.argsort()[-3:][::-1]
    top_emotions = [(emotions[i], probabilities[i]) for i in top_indices]

    return prediction, top_emotions

if __name__ == "__main__":
    # Load model
    vectorizer, classifier = load_model()

    # Test with some examples
    test_texts = [
        "I am so happy today!",
        "This makes me really angry",
        "I feel scared about the future",
        "I love spending time with you",
        "What a surprising turn of events!"
    ]

    print("Emotion Prediction Test:")
    print("=" * 50)

    for text in test_texts:
        pred, top3 = predict_emotion(text, vectorizer, classifier)
        print(f"Text: {text}")
        print(f"Predicted emotion: {pred}")
        print("Top3 predictions:")
        for emotion, prob in top3:
            print(".3f")
        print("-" * 30)