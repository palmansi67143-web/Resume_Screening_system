"""Train an actual resume-category ML classifier and save it for app.py."""
from pathlib import Path
import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "resume_classifier.pkl"

DATASET_NAME = "C0ldSmi1e/resume-dataset"
print(f"Loading dataset: {DATASET_NAME}")
dataset = load_dataset(DATASET_NAME)
frames = []
for split_name in dataset.keys():
    frame = dataset[split_name].to_pandas()
    if "text" in frame.columns and "category" in frame.columns:
        frames.append(frame[["text", "category"]])
if not frames:
    raise RuntimeError("Dataset did not contain the expected 'text' and 'category' columns.")
import pandas as pd
data = pd.concat(frames, ignore_index=True).dropna(subset=["text", "category"])
data["text"] = data["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
data["category"] = data["category"].astype(str).str.strip()
data = data[(data["text"].str.len() > 20) & (data["category"] != "")].drop_duplicates(subset=["text", "category"])
# Categories with fewer than 2 examples cannot be stratified reliably.
counts = data["category"].value_counts()
data = data[data["category"].isin(counts[counts >= 2].index)]
if data["category"].nunique() < 2:
    raise RuntimeError("At least two categories with multiple examples are needed to train the classifier.")
X_train, X_test, y_train, y_test = train_test_split(data["text"], data["category"], test_size=0.2, random_state=42, stratify=data["category"])
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50000, sublinear_tf=True, min_df=1)),
    ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced"))
])
print(f"Training on {len(X_train)} examples; testing on {len(X_test)} examples; categories: {data['category'].nunique()}")
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(f"Hold-out accuracy: {accuracy_score(y_test, predictions):.4f}")
print(classification_report(y_test, predictions, zero_division=0))
joblib.dump(model, MODEL_PATH)
print(f"Saved trained model to: {MODEL_PATH}")
