"""
Downloads and preprocesses the tweet_eval sentiment dataset.
Dataset: https://huggingface.co/datasets/cardiffnlp/tweet_eval
Labels: 0 = negative, 1 = neutral, 2 = positive (we keep binary: 0/1)
"""

from datasets import load_dataset, concatenate_datasets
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
    Load tweet_eval sentiment dataset from HuggingFace and return a clean DataFrame.

    Args:
        n_samples: How many tweets to use
        seed: Random seed for sampling

    Returns:
        DataFrame with columns: text, label (0=negative, 1=positive)
    """
    print("Downloading tweet_eval sentiment dataset from HuggingFace...")
    dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")

    # Combine train + validation + test splits
    combined = concatenate_datasets([
        dataset["train"],
        dataset["validation"],
        dataset["test"]
    ])
    df = combined.to_pandas()

    # Keep only negative (0) and positive (2), map to binary
    df = df[df["label"].isin([0, 2])].copy()
    df["label"] = df["label"].map({0: 0, 2: 1})

    # Sample n_samples tweets
    df = df.sample(n=min(n_samples, len(df)), random_state=seed).reset_index(drop=True)

    # Clean text
    df["text"] = df["text"].apply(clean_text)
    df = df[["text", "label"]].dropna()

    print(f"Loaded {len(df)} tweets")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    return df
