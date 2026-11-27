"""Train a simple SMS spam text classifier."""
from pathlib import Path
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "messages.csv"
MODEL_FILE = BASE_DIR / "spam_model.pkl"

data = pd.read_csv(DATA_FILE)
X = data["message"].astype(str)
y = data["label"].astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
    ("classifier", MultinomialNB())
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print(f"Demo test accuracy: {accuracy_score(y_test, predictions):.2%}")
print(classification_report(y_test, predictions, zero_division=0))

with open(MODEL_FILE, "wb") as f:
    pickle.dump(model, f)

print(f"Model saved to {MODEL_FILE.name}")
print("Note: Results use a small illustrative dataset and are not representative of real-world performance.")
