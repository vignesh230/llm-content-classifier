"""
Classical ML classifiers: Logistic Regression and Random Forest.
These are the baseline models trained on TF-IDF features.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import time


def train_logistic_regression(X_train, y_train, X_test, y_test):
    """
    Logistic Regression — fast, interpretable, strong baseline for text.
    Uses L2 regularization to prevent overfitting.
    """
    print("\nTraining Logistic Regression...")
    t = time.time()
    model = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", n_jobs=-1)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    elapsed = time.time() - t
    print(f"  Accuracy: {acc:.4f} | Time: {elapsed:.1f}s")
    print(classification_report(y_test, preds, target_names=["Negative", "Positive"]))
    return model, acc


def train_random_forest(X_train, y_train, X_test, y_test, n_estimators=100):
    """
    Random Forest — ensemble of decision trees, handles non-linear patterns.
    Slower than LogReg on sparse TF-IDF but shows feature importance.
    """
    print("\nTraining Random Forest...")
    t = time.time()
    model = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    elapsed = time.time() - t
    print(f"  Accuracy: {acc:.4f} | Time: {elapsed:.1f}s")
    print(classification_report(y_test, preds, target_names=["Negative", "Positive"]))
    return model, acc
