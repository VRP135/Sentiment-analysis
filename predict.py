import torch
import torch.nn as nn
import joblib
import re

from transformers import BertTokenizer, BertForSequenceClassification
from textblob import TextBlob

# ================================
# DEVICE
# ================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================================
# LOAD MODELS
# ================================
nb_model = joblib.load("models/nb.pkl")
lr_model = joblib.load("models/lr.pkl")
svm_model = joblib.load("models/svm.pkl")
vectorizer = joblib.load("models/tfidf.pkl")

vocab = joblib.load("models/vocab.pkl")

# ================================
# LSTM SETUP
# ================================
max_len = 200

def tokenize(text):
    return text.split()

def encode(text):
    return [vocab.get(word, 0) for word in tokenize(text)]

def pad(seq):
    return seq[:max_len] + [0]*(max_len - len(seq))

class LSTMModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size+1, 128)
        self.lstm = nn.LSTM(128, 64, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        x = self.embedding(x)
        _, (h, _) = self.lstm(x)
        return torch.sigmoid(self.fc(h[-1]))

model_lstm = LSTMModel(len(vocab))
model_lstm.load_state_dict(torch.load("models/lstm.pth", map_location=device))
model_lstm.to(device)
model_lstm.eval()

# ================================
# BERT SETUP
# ================================
bert_model = BertForSequenceClassification.from_pretrained("models/bert")
bert_model.to(device)
bert_model.eval()

bert_tokenizer = BertTokenizer.from_pretrained("models/bert")

# ================================
# CLEAN TEXT
# ================================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# ================================
# SUBJECTIVITY
# ================================
def get_subjectivity(text):
    blob = TextBlob(text)
    return "Subjective" if blob.sentiment.subjectivity >= 0.5 else "Objective"

# ================================
# MAIN PREDICTION
# ================================
def predict(text, model_choice):

    text = clean_text(text)
    tfidf = vectorizer.transform([text])

    # ML Models
    if model_choice == "Naive Bayes":
        prob = nb_model.predict_proba(tfidf)[:, 1][0]

    elif model_choice == "Logistic Regression":
        prob = lr_model.predict_proba(tfidf)[:, 1][0]

    elif model_choice == "SVM":
        score = svm_model.decision_function(tfidf)[0]
        prob = (score - (-1)) / (1 - (-1))

    # LSTM
    elif model_choice == "LSTM":
        seq = pad(encode(text))
        seq = torch.tensor([seq]).to(device)
        with torch.no_grad():
            prob = model_lstm(seq).item()

    # BERT
    elif model_choice == "BERT":
        inputs = bert_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = bert_model(**inputs)
            prob = torch.softmax(outputs.logits, dim=1)[0][1].item()

    else:
        return {"error": "Invalid model"}

    sentiment = "Positive" if prob >= 0.5 else "Negative"
    subjectivity = get_subjectivity(text)

    return {
        "sentiment": sentiment,
        "subjectivity": subjectivity
    }

# ================================
# TERMINAL MODE
# ================================
if __name__ == "__main__":
    print("\nSelect Model:")
    print("1. Naive Bayes")
    print("2. Logistic Regression")
    print("3. SVM")
    print("4. LSTM")
    print("5. BERT")

    choice = input("Enter choice (1-5): ")
    text = input("Enter text: ")

    model_map = {
        "1": "Naive Bayes",
        "2": "Logistic Regression",
        "3": "SVM",
        "4": "LSTM",
        "5": "BERT"
    }

    model_choice = model_map.get(choice)

    if model_choice is None:
        print("Invalid choice")
    else:
        result = predict(text, model_choice)

        print("\nResult:")
        print("Model:", model_choice)
        print("Sentiment:", result["sentiment"])
        print("Subjectivity:", result["subjectivity"])