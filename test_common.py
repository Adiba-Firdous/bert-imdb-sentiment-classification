import numpy as np
from src.common import compute_metrics, tokenize_batch


def test_metrics():
    metrics = compute_metrics((np.array([[3, 1], [1, 3], [3, 1], [1, 3]]), np.array([0, 1, 1, 1])))
    assert metrics['accuracy'] == 0.75
    assert abs(metrics['f1'] - 0.8) < 1e-9


def test_zero_positive():
    metrics = compute_metrics((np.array([[2, 0]]), np.array([0])))
    assert metrics == {'accuracy': 1.0, 'f1': 0.0}


def test_tokenize():
    def tokenizer(text, **kwargs):
        assert kwargs == {'truncation': True, 'max_length': 128}
        return {'input_ids': [[1, 2] for _ in text]}
    assert tokenize_batch({'text': ['good']}, tokenizer, 128)['input_ids'] == [[1, 2]]
