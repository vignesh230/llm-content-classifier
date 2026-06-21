"""
Main pipeline — LLM-Powered Content Classification
  1. Load and clean 50,000 tweets from Sentiment140
  2. Extract TF-IDF features
  3. Extract LLM sentence embeddings
  4. Train classical models (LogReg, RandomForest) on TF-IDF
  5. Train classifier on LLM embeddings
  6. Fine-tune DistilBERT transformer
  7. Compare all models and visualize results
"""

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import pandas as pd

from src.data_pipeline import load_data
from src.features.tfidf import extract_tfidf
from src.features.llm_embeddings import extract_embeddings
from src.models.classical import train_logistic_regression, train_random_forest
from src.models.transformer_classifier import train_transformer

# --- Step 1: Load data ---
print("=" * 55)
print("Step 1: Loading Sentiment140 dataset...")
df = load_data(n_samples=50000)
X, y = df["text"].values, df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# --- Step 2: TF-IDF baseline ---
print("\n" + "=" * 55)
print("Step 2: TF-IDF Feature Extraction + Classical Models")
X_train_tfidf, X_test_tfidf, vectorizer = extract_tfidf(X_train, X_test)

logreg_model, logreg_acc = train_logistic_regression(X_train_tfidf, y_train, X_test_tfidf, y_test)
rf_model, rf_acc = train_random_forest(X_train_tfidf, y_train, X_test_tfidf, y_test)

# --- Step 3: LLM Embeddings + LogReg ---
print("\n" + "=" * 55)
print("Step 3: LLM Sentence Embeddings")
train_embeddings = extract_embeddings(X_train.tolist())
test_embeddings = extract_embeddings(X_test.tolist())

print("\nTraining Logistic Regression on LLM embeddings...")
emb_clf = LogisticRegression(max_iter=1000, C=1.0, n_jobs=-1)
emb_clf.fit(train_embeddings, y_train)
emb_preds = emb_clf.predict(test_embeddings)
emb_acc = accuracy_score(y_test, emb_preds)
print(f"  LLM Embedding + LogReg Accuracy: {emb_acc:.4f}")
print(classification_report(y_test, emb_preds, target_names=["Negative", "Positive"]))

# --- Step 4: Fine-tune DistilBERT ---
print("\n" + "=" * 55)
print("Step 4: Fine-tuning DistilBERT Transformer")
# Use a subset for fine-tuning to keep it fast without GPU
transformer_model, tokenizer, bert_acc = train_transformer(
    X_train[:5000], y_train[:5000],
    X_test[:1000], y_test[:1000],
    epochs=2
)

# --- Step 5: Results comparison ---
print("\n" + "=" * 55)
print("FINAL RESULTS COMPARISON")
print("-" * 40)
results = {
    "TF-IDF + Logistic Regression": logreg_acc,
    "TF-IDF + Random Forest":       rf_acc,
    "LLM Embeddings + LogReg":      emb_acc,
    "DistilBERT Fine-tuned":        bert_acc,
}
for model_name, acc in sorted(results.items(), key=lambda x: -x[1]):
    print(f"  {model_name:35s}: {acc:.4f} ({acc*100:.1f}%)")

# Bar chart
plt.figure(figsize=(10, 5))
plt.barh(list(results.keys()), list(results.values()), color=["#3498db", "#2ecc71", "#e74c3c", "#9b59b6"])
plt.xlabel("Accuracy")
plt.title("Model Comparison — Tweet Sentiment Classification")
plt.xlim(0.7, 1.0)
for i, (name, acc) in enumerate(results.items()):
    plt.text(acc + 0.002, i, f"{acc:.3f}", va="center")
plt.tight_layout()
plt.savefig("results_comparison.png", dpi=150)
plt.show()
print("\nSaved results_comparison.png")
