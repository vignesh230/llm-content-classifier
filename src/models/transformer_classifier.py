"""
Transformer-based classifier using HuggingFace.
Fine-tunes DistilBERT for sentiment classification.

DistilBERT: a smaller, faster version of BERT (66M params vs 110M)
  - 40% smaller, 60% faster, retains 97% of BERT's performance
  - Great for learning fine-tuning without needing a GPU cluster
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import accuracy_score
import numpy as np
from tqdm import tqdm


class TweetDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt"
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx]
        }


def train_transformer(train_texts, train_labels, test_texts, test_labels,
                      model_name="distilbert-base-uncased", epochs=3, batch_size=32):
    """
    Fine-tune DistilBERT on tweet sentiment data.

    Args:
        train/test texts and labels
        model_name: HuggingFace model to fine-tune
        epochs: Number of training epochs
        batch_size: Training batch size

    Returns:
        model, tokenizer, accuracy
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nFine-tuning {model_name} on {device}...")

    tokenizer = DistilBertTokenizer.from_pretrained(model_name)
    model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)

    train_dataset = TweetDataset(train_texts, train_labels, tokenizer)
    test_dataset = TweetDataset(test_texts, test_labels, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

    for epoch in range(epochs):
        # Training
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # Evaluation
        model.eval()
        all_preds = []
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = outputs.logits.argmax(dim=-1).cpu().numpy()
                all_preds.extend(preds)

        acc = accuracy_score(test_labels, all_preds)
        print(f"  Epoch {epoch+1} | Loss: {avg_loss:.4f} | Accuracy: {acc:.4f}")

    return model, tokenizer, acc
