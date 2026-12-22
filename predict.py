"""Classify a review using the locally saved fine-tuned model."""
import argparse
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='artifacts/bert-imdb')
    p.add_argument('--text', required=True)
    args = p.parse_args()
    if not args.text.strip():
        p.error('Review must not be empty.')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=True)
    model.eval()
    inputs = tokenizer(args.text, return_tensors='pt', truncation=True, max_length=512)
    with torch.inference_mode():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    idx = int(probs.argmax())
    print(json.dumps({'sentiment': model.config.id2label[idx], 'confidence': round(float(probs[idx]), 4)}, indent=2))

if __name__ == '__main__':
    main()
