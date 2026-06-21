"""
TF-IDF feature extraction.

TF-IDF (Term Frequency-Inverse Document Frequency):
  - TF: how often a word appears in THIS document
  - IDF: penalizes words that appear in EVERY document (common words like "the")
  - Result: high score = word is important in this doc but rare across all docs

This is a classic baseline before using deep learning embeddings.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


def extract_tfidf(train_texts, test_texts, max_features=20000):
    """
    Fit TF-IDF on training data and transform both train and test.

    Args:
        train_texts: List of training tweet strings
        test_texts: List of test tweet strings
        max_features: Vocabulary size cap

    Returns:
        X_train, X_test: Sparse feature matrices
        vectorizer: Fitted TfidfVectorizer (for later use)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),   # unigrams + bigrams
        min_df=2,              # ignore very rare words
        sublinear_tf=True      # apply log normalization to TF
    )

    print(f"Fitting TF-IDF on {len(train_texts)} documents...")
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    print(f"TF-IDF feature matrix: train={X_train.shape}, test={X_test.shape}")
    return X_train, X_test, vectorizer
