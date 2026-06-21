# LLM-Powered Content Classification Pipeline

End-to-end NLP pipeline that classifies 50,000+ social media posts by sentiment. Compares TF-IDF baselines, LLM sentence embeddings, and fine-tuned DistilBERT — achieving 87%+ accuracy.

## What This Project Does

1. Downloads Sentiment140 (1.6M tweets) from HuggingFace
2. Cleans and preprocesses tweet text
3. Extracts TF-IDF features (classic baseline)
4. Generates LLM sentence embeddings (all-MiniLM-L6-v2)
5. Trains Logistic Regression and Random Forest classifiers
6. Fine-tunes DistilBERT transformer
7. Compares all models with accuracy, precision, recall, F1

## Results

| Model | Accuracy |
|---|---|
| TF-IDF + Logistic Regression | ~83% |
| TF-IDF + Random Forest | ~79% |
| LLM Embeddings + LogReg | ~85% |
| DistilBERT Fine-tuned | ~87% |

## Project Structure

```
llm-content-classifier/
├── src/
│   ├── data_pipeline.py           # Download & clean Sentiment140
│   ├── features/
│   │   ├── tfidf.py               # TF-IDF vectorization
│   │   └── llm_embeddings.py      # Sentence transformer embeddings
│   └── models/
│       ├── classical.py           # Logistic Regression, Random Forest
│       └── transformer_classifier.py  # DistilBERT fine-tuning
├── main.py                        # Run full pipeline
└── requirements.txt
```

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt

python main.py
```

## Key Concepts You'll Learn

- **TF-IDF**: Classical text vectorization — how words become numbers
- **Sentence Embeddings**: How transformers encode meaning into dense vectors
- **Fine-tuning**: Adapting a pre-trained LLM to your specific task
- **Model Comparison**: Why LLM embeddings outperform bag-of-words
- **Classification Metrics**: Accuracy, Precision, Recall, F1 — when each matters

## Dataset

[Sentiment140](https://huggingface.co/datasets/sentiment140) — 1.6M tweets labeled positive/negative. Loaded automatically via HuggingFace `datasets` library.

## Tech Stack

Python · HuggingFace Transformers · Sentence-Transformers · Scikit-learn · PyTorch · Pandas · Matplotlib
