# Install libraries (uncomment these lines if running in a fresh environment, e.g. Colab/Jupyter)
# !pip install -q transformers torch sentencepiece nltk

import torch
import nltk
import numpy as np

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from nltk.tokenize import sent_tokenize

# Download NLTK sentence tokenizer
nltk.download("punkt")

# -----------------------------
# 1. Load FinBERT model
# -----------------------------
MODEL = "ProsusAI/finbert"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL)

print("FinBERT Loaded Successfully!")
print("Label mapping (id2label):", model.config.id2label)

# -----------------------------
# 2. Input article
# -----------------------------
article = """
U.S. stocks closed higher as investor optimism grew around expected Federal Reserve rate cuts.
Boeing shares surged after forecasting stronger aircraft deliveries.
Technology stocks gained while consumer goods stocks declined.
"""

# -----------------------------
# 3. Split article into sentences
# -----------------------------
sentences = sent_tokenize(article)

id2label = model.config.id2label  # e.g. {0: 'neutral', 1: 'positive', 2: 'negative'}
label_ids = sorted(id2label.keys())  # [0, 1, 2] in order

results = []

# -----------------------------
# 4. Run FinBERT on each sentence
# -----------------------------
for sent in sentences:
    sent = sent.strip()
    if not sent:
        continue

    # Tokenize sentence
    inputs = tokenizer(
        sent,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512,
    )

    # Disable gradient calculation (inference only)
    with torch.no_grad():
        outputs = model(**inputs)

    # Convert logits to probabilities
    probs = torch.softmax(outputs.logits, dim=1).numpy()[0]

    # Get predicted label index and name
    pred_idx = int(np.argmax(probs))
    pred_label = id2label[pred_idx]

    # Build a dict of probabilities using true label names
    prob_dict = {
        id2label[i].lower(): float(probs[i]) for i in label_ids
    }

    result = {
        "sentence": sent,
        **prob_dict,
        "predicted_sentiment": pred_label.lower(),
    }

    results.append(result)

# -----------------------------
# 5. Print sentence-level results
# -----------------------------
print("\nSentence-level sentiment:")
for r in results:
    print("-" * 80)
    print("Sentence:", r["sentence"])
    for label_name in sorted([k for k in r.keys() if k in ["negative", "neutral", "positive"]]):
        print(f"  {label_name}: {r[label_name]:.4f}")
    print("  Predicted:", r["predicted_sentiment"])

# -----------------------------
# 6. Compute overall sentiment (average probs)
# -----------------------------
# Ensure keys exist even if model uses capitalized labels
def get_prob(r, label):
    return r.get(label, r.get(label.capitalize(), 0.0))

avg_neg = np.mean([get_prob(r, "negative") for r in results])
avg_neu = np.mean([get_prob(r, "neutral") for r in results])
avg_pos = np.mean([get_prob(r, "positive") for r in results])

overall_probs = {
    "negative": float(avg_neg),
    "neutral": float(avg_neu),
    "positive": float(avg_pos),
}

# Determine overall sentiment
labels = list(overall_probs.keys())
overall_sentiment = labels[int(np.argmax([overall_probs[l] for l in labels]))]

overall = {
    "negative": round(avg_neg, 4),
    "neutral": round(avg_neu, 4),
    "positive": round(avg_pos, 4),
    "final_sentiment": overall_sentiment,
}

print("\n" + "=" * 80)
print("Overall sentiment (average probabilities):")
print(overall)
