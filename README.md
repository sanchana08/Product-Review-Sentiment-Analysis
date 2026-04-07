# 🛍️ Flipkart Product Review Sentiment Analysis

Fine-tunes **BERT** (`bert-base-uncased`) on Flipkart product reviews to classify customer sentiment as **positive**, **neutral**, or **negative** — achieving ~94% weighted accuracy.

---

## 🗂️ Project Structure

```
flipkart-sentiment-analysis/
├── Flipkart_Sentiment_Analysis.ipynb   # Main training & evaluation notebook
├── predict.py                          # CLI inference script
├── requirements.txt                    # Python dependencies
├── .gitignore
├── data/
│   └── Flipkart_reviews_dupe.csv       # Dataset (download separately — see below)
└── models/
    └── bert_sentiment_model/           # Saved fine-tuned model (generated after training)
        ├── config.json
        ├── model.safetensors
        ├── tokenizer_config.json
        ├── tokenizer.json
        ├── vocab.txt
        └── label_classes.json
```

---

## 📊 Dataset

**Flipkart Product Customer Reviews Dataset** — 10,000 labelled product reviews.

Download from Kaggle and place it at `data/Flipkart_reviews_dupe.csv`:  
🔗 https://www.kaggle.com/datasets/niraliivaghani/flipkart-product-customer-reviews-dataset

| Sentiment | Approx. Count |
|-----------|--------------|
| Positive  | ~8,350        |
| Negative  | ~1,000        |
| Neutral   | ~  650        |

---

## 🤖 Model

| Property | Value |
|----------|-------|
| Base model | `bert-base-uncased` |
| Task | 3-class sequence classification |
| Input | Review text + Summary (concatenated) |
| Max sequence length | 128 tokens |
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Weighted accuracy | ~94% |

---

## ⚙️ Setup

### 1 — Clone the repo
```bash
git clone https://github.com/<your-username>/flipkart-sentiment-analysis.git
cd flipkart-sentiment-analysis
```

### 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### 3 — Download the dataset
Place `Flipkart_reviews_dupe.csv` inside the `data/` folder (see Dataset section above).

### 4 — Run the notebook
Open `Flipkart_Sentiment_Analysis.ipynb` in Jupyter or Google Colab (GPU recommended) and run all cells.  
The fine-tuned model is saved to `models/bert_sentiment_model/`.

---

## 🚀 Quick Predict (CLI)

After training, classify a review from the command line:

```bash
python predict.py "Amazing product! Great quality and fast delivery."
# → ✅ positive

python predict.py "Worst product ever. Completely useless."
# → ❌ negative

python predict.py "It is okay, nothing special."
# → 😐 neutral
```

---

## 🔍 Methodology

1. **Load** the Flipkart reviews CSV.
2. **Preprocess** — combine `Review` + `Summary` into a single text field; encode labels.
3. **Split** 80 / 20 stratified train-test split.
4. **Tokenize** with `BertTokenizer` (max length 128, padding + truncation).
5. **Fine-tune** `bert-base-uncased` with HuggingFace `Trainer` for 3 epochs.
6. **Evaluate** with classification report (precision, recall, F1 per class).
7. **Save** model, tokenizer, and label classes to `models/bert_sentiment_model/`.

---

## 📈 Results

```
              precision    recall  f1-score   support

    negative       0.85      0.86      0.85       ~200
     neutral       0.90      0.24      0.38       ~130
    positive       0.96      0.99      0.97      ~1670

    accuracy                           0.94      2000
   macro avg       0.90      0.70      0.73      2000
weighted avg       0.94      0.94      0.94      2000
```

> Note: The neutral class has lower recall due to class imbalance. Consider weighted loss or oversampling for improvement.

---

## 📦 Requirements

See `requirements.txt`. Key packages:

- `transformers`
- `datasets`
- `torch`
- `scikit-learn`
- `accelerate`
- `pandas`

---

## 📄 License

MIT
