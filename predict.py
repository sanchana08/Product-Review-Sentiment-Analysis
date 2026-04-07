"""
predict.py — Classify a Flipkart product review as positive, neutral, or negative.

Usage:
    python predict.py "Your review text here"

Requires a fine-tuned model saved at models/bert_sentiment_model/.
Run the notebook first to generate it.
"""

import sys
import os
import json

import torch
from transformers import BertTokenizer, BertForSequenceClassification

MODEL_DIR = os.path.join("models", "bert_sentiment_model")
EMOJI     = {"positive": "😁", "neutral": "😐", "negative": "☹️"}


def load_model():
    if not os.path.isdir(MODEL_DIR):
        print(
            f"Error: model directory '{MODEL_DIR}' not found.\n"
            "Run the notebook first to fine-tune and save the model."
        )
        sys.exit(1)

    model     = BertForSequenceClassification.from_pretrained(MODEL_DIR)
    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)

    with open(os.path.join(MODEL_DIR, "label_classes.json")) as f:
        label_classes = json.load(f)

    return model, tokenizer, label_classes


def predict(text: str, model, tokenizer, label_classes: list) -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits

    pred_idx = torch.argmax(logits, dim=1).item()
    return label_classes[pred_idx]


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py \"<review text>\"")
        sys.exit(1)

    text                          = " ".join(sys.argv[1:])
    model, tokenizer, label_classes = load_model()
    sentiment                     = predict(text, model, tokenizer, label_classes)
    emoji                         = EMOJI.get(sentiment, "")

    print(f"\nReview   : {text}")
    print(f"Sentiment: {emoji} {sentiment}\n")


if __name__ == "__main__":
    main()
