"""Fine-tune BERT on IMDB. Run from the project root."""
import argparse
import json
from pathlib import Path
from functools import partial
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)
from src.common import LABELS, compute_metrics, tokenize_batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='bert-base-uncased')
    p.add_argument('--output', default='artifacts/bert-imdb')
    p.add_argument('--train-size', type=int, default=5000, help='0 uses all training examples after validation split')
    p.add_argument('--val-size', type=int, default=1000)
    p.add_argument('--epochs', type=float, default=1)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-length', type=int, default=128)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if not (1 <= args.val_size < 25000) or args.train_size < 0 or args.train_size > 25000 - args.val_size:
        p.error('Invalid train/validation sizes for IMDB (25000 training rows).')
    if args.epochs <= 0 or args.batch_size < 1 or not 8 <= args.max_length <= 512:
        p.error('Use positive epochs/batch size and max-length 8..512.')
    set_seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset('stanfordnlp/imdb', split='train')
    split = dataset.train_test_split(test_size=args.val_size, seed=args.seed, stratify_by_column='label')
    train = split['train'].shuffle(seed=args.seed)
    if args.train_size:
        train = train.select(range(args.train_size))
    val = split['test']
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encode = partial(tokenize_batch, tokenizer=tokenizer, max_length=args.max_length)
    train = train.map(encode, batched=True, remove_columns=['text'])
    val = val.map(encode, batched=True, remove_columns=['text'])
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label=LABELS, label2id={v:k for k,v in LABELS.items()})
    training = TrainingArguments(
        output_dir=str(out / 'checkpoints'), learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs, weight_decay=0.01, eval_strategy='epoch',
        save_strategy='epoch', load_best_model_at_end=True, metric_for_best_model='f1',
        greater_is_better=True, save_total_limit=1, seed=args.seed, report_to='none')
    trainer = Trainer(model=model, args=training, train_dataset=train, eval_dataset=val,
                      processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
                      compute_metrics=compute_metrics)
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    (out / 'validation_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    (out / 'training_config.json').write_text(json.dumps({**vars(args), 'actual_train_size':len(train), 'actual_val_size':len(val), 'labels':LABELS}, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
