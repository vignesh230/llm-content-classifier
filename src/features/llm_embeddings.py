"""
LLM-based sentence embeddings using sentence-transformers.

Instead of counting words (TF-IDF), we use a pre-trained transformer
to produce a dense 768-dim vector that captures MEANING.

Model used: all-MiniLM-L6-v2 (fast, good quality, free)
  - 22M parameters, runs on CPU
  - Trained on 1B+ sentence pairs

For stronger embeddings (need API key):
  - OpenAI text-embedding-3-small
  - Cohere embed-english-v3.0
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm


def extract_embeddings(texts, model_name="all-MiniLM-L6-v2", batch_size=256):
    """
    Generate dense sentence embeddings using a pre-trained transformer.

    Args:
        texts: List of tweet strings
        model_name: HuggingFace sentence-transformer model
        batch_size: How many sentences to encode at once

    Returns:
        embeddings: numpy array of shape (n_texts, embedding_dim)
    """
    print(f"Loading sentence transformer: {model_name}")
    model = SentenceTransformer(model_name)

    print(f"Encoding {len(texts)} sentences in batches of {batch_size}...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True  # L2 normalize for cosine similarity
    )

    print(f"Embedding shape: {embeddings.shape}")
    return embeddings
