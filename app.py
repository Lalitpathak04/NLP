import joblib
import gradio as gr
import numpy as np

# Load saved artifacts
vectorizer = joblib.load("tfidf_vectorizer.pkl")
model = joblib.load("svm_fake_news.pkl")

def predict_news(text):
    if not text.strip():
        return "⚠️ Please enter some text.", 0.0

    X = vectorizer.transform([text])

    # Prediction
    pred = model.predict(X)[0]

    # Confidence from decision function
    score = model.decision_function(X)[0]
    confidence = 1 / (1 + np.exp(-abs(score)))  # sigmoid for readability

    label = "🛑 Fake News" if pred == 1 else "✅ Real News"
    return label, round(confidence * 100, 2)

iface = gr.Interface(
    fn=predict_news,
    inputs=gr.Textbox(lines=10, placeholder="Paste the news article here..."),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Number(label="Confidence (%)")
    ],
    title="Fake News Detection System",
    description="TF-IDF + Linear SVM | Deployed on Hugging Face",
    examples=[
        ["Breaking: Government announces new policy amid protests."],
        ["Click here to win $10,000 instantly! Shocking truth revealed."]
    ]
)

iface.launch()
