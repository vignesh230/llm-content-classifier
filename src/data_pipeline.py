"""
Downloads and preprocesses the Sentiment140 dataset (1.6M tweets).
Dataset: https://huggingface.co/datasets/sentiment140
Labels: 0 = negative, 4 = positive (we map to 0/1)
"""

from datasets import load_dataset
import pandas as pd
import re


def clean_text(text):
    """Basic tweet preprocessing."""
    text = re.sub(r'http\S+', '', text)       # remove URLs
    text = re.sub(r'@\w+', '', text)           # remove mentions
    text = re.sub(r'#(\w+)', r'\1', text)      # strip hashtag symbol
    text = re.sub(r'\s+', ' ', text).strip()   # collapse whitespace
    return text.lower()


def load_data(n_samples=50000, seed=42):
    """
    Load Sentiment140 from HuggingFace and return a clean DataFrame.

    Args:
        n_samples: How many tweets to use (full dataset = 1.6M)
        seed: Random seed for sampling

    Returns:
        DataFrame with columns: text, label (0=negative, 1=positive)
    """
    print("Downloading Sentiment140 dataset from HuggingFace...")
    dataset = load_dataset("sentiment140", trust_remote_code=True)
    df = dataset["train"].to_pandas()

    # Sample n_samples tweets
    df = df.sample(n=min(n_samples, len(df)), random_state=seed).reset_index(drop=True)

    # Clean text
    df["text"] = df["text"].apply(clean_text)

    # Map labels: 0 -> 0 (negative), 4 -> 1 (positive)
    df["label"] = df["sentiment"].map({0: 0, 4: 1})
    df = df[["text", "label"]].dropna()

    print(f"Loaded {len(df)} tweets")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    return df
