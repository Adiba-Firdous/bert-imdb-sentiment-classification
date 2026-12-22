# BERT IMDB Sentiment Classification

Fine-tune `bert-base-uncased` with Hugging Face Transformers and PyTorch on the Stanford IMDB movie review dataset. Predict positive (1) or negative (0) sentiment. The training script uses a seeded, stratified validation split from the official training set; the official test set is not used for model selection.

## Project structure

```
bert-imdb-sentiment/
  train.py                 # download, tokenize, fine-tune, evaluate and save
  predict.py               # local inference from saved model
  src/common.py            # tokenization and accuracy/F1
  tests/test_common.py     # lightweight unit tests
  artifacts/.gitkeep       # trained model and metrics saved here after training
  requirements.txt
  .gitignore
  README.md
```

## Setup (Windows PowerShell, Python 3.11)

Open this folder in VS Code. In the terminal:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

For GPU training, install the appropriate PyTorch build for your hardware using the official PyTorch instructions before installing the remaining requirements. CPU works but BERT fine-tuning can be very slow. Internet is required for the first model and dataset download; allow several GB of disk space and adequate RAM. Training on a GPU notebook is recommended for larger runs.

## Train and evaluate

```powershell
.\.venv\Scripts\python.exe train.py
```

Default: 5,000 training reviews, 1,000 validation reviews, 1 epoch, batch size 8, maximum 128 tokens. This is a subset experiment, not full-dataset training. The classification head starts randomly initialized; a warning about newly initialized weights is expected. Accuracy and binary F1 (positive class) are computed on validation data after training and saved in `artifacts/bert-imdb/validation_metrics.json`. The best checkpoint by validation F1 is saved to the output folder along with the tokenizer. No metrics are claimed before training completes.

For all remaining training reviews after the validation split:

```powershell
.\.venv\Scripts\python.exe train.py --train-size 0 --epochs 2 --batch-size 8
```

For a smaller smoke run:

```powershell
.\.venv\Scripts\python.exe train.py --train-size 128 --val-size 64 --epochs 1 --batch-size 4 --output artifacts/smoke
```

## Inference

After training completes:

```powershell
.\.venv\Scripts\python.exe predict.py --text "This movie was wonderful and beautifully acted."
.\.venv\Scripts\python.exe predict.py --text "The plot was boring and the acting was poor."
```

For the smoke model, add `--model artifacts/smoke`. Confidence is the model's softmax score, not a calibrated probability of correctness.

## Submission checklist

1. Run training and record actual validation accuracy and F1 from the metrics JSON.
2. Run inference on positive and negative examples; capture terminal screenshots.
3. Upload the source files to a public GitHub repository. Large model weights are ignored by Git; to share them, use a Hugging Face model repository or Git LFS with appropriate storage limits, and document the location. The source can reproduce training.
4. Add real metrics and screenshots to this README or an evidence folder, then submit the public GitHub URL.

## Limitations

Validation is used for checkpoint selection, so it is not an unbiased final test estimate. Short token limits truncate long reviews. The dataset contains English movie reviews; performance may not transfer to other domains. Dataset and pretrained model usage are subject to their respective licenses.
