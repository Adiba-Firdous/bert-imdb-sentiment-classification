import numpy as np
from sklearn.metrics import accuracy_score, f1_score

LABELS = {0: 'NEGATIVE', 1: 'POSITIVE'}

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    predictions = np.argmax(logits, axis=-1)
    return {'accuracy': float(accuracy_score(labels, predictions)),
            'f1': float(f1_score(labels, predictions, average='binary', zero_division=0))}

def tokenize_batch(batch, tokenizer, max_length):
    return tokenizer(batch['text'], truncation=True, max_length=max_length)
