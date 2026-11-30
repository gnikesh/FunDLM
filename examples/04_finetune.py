"""Example 4: fine-tune FunDLM to classify DNA sequences.

This teaches FunDLM a new task from your own labelled sequences. Two kinds of task are
supported:

1. One yes/no question, for example "centromere" (label 1) against "not centromere"
   (label 0). The CSV files have the columns sequence and label.

    python examples/04_finetune.py \
        --train sample_data/centromere/train.csv \
        --valid sample_data/centromere/valid.csv \
        --output_dir outputs/centromere_classifier

2. Several yes/no questions at once, for example three histone marks, where one sequence
   can carry none, one or several marks. The CSV files have the column sequence and one
   0/1 column per question. Name these columns with --labels.

    python examples/04_finetune.py \
        --train sample_data/histone_marks/train.csv \
        --valid sample_data/histone_marks/valid.csv \
        --labels H3K27me3 H3K4me3 H3K9me3 \
        --output_dir outputs/histone_classifier

We use LoRA, the method used in the FunDLM paper: the big pre-trained model is kept
frozen and only a few small added layers (the "adapter") are trained. This is much
faster than training the whole model, and the saved adapter is small.

All sequences must have the same length, at most the model's window (512 or 1,024 bases).
The trained adapter is saved in <output_dir>/adapter. Use it with 05_predict.py.
Each sample task takes about ten minutes on one GPU. Run from the repository folder.
"""

import argparse

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

parser = argparse.ArgumentParser()
parser.add_argument("--train", required=True, help="CSV file with the training sequences and their labels")
parser.add_argument("--valid", required=True, help="CSV file with the validation sequences and their labels")
parser.add_argument("--labels", nargs="+",
                    help="only for several yes/no questions at once: the names of the 0/1 columns")
parser.add_argument("--output_dir", required=True, help="folder for checkpoints and the final adapter")
parser.add_argument("--model", default="gnikesh/FunDLM-Small-1024bp")
parser.add_argument("--epochs", type=float, default=3, help="how many times to go through the training data")
parser.add_argument("--batch_size", type=int, default=16, help="sequences per GPU step; lower it if memory runs out")
parser.add_argument("--accumulate", type=int, default=1,
                    help="collect this many batches before each update (batch_size x accumulate sequences per update)")
parser.add_argument("--learning_rate", type=float, default=1e-4)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)


def read_data(path):
    """Read a CSV file and turn its DNA letters into numbers the model understands."""
    table = pd.read_csv(path)
    input_ids = tokenizer(table["sequence"].tolist())["input_ids"]
    if args.labels:
        # several answers per sequence, for example [1.0, 0.0, 0.0]
        # (written as decimal numbers because the training loss needs them that way)
        labels = table[args.labels].astype(float).values.tolist()
    else:
        labels = table["label"].tolist()        # one answer per sequence: 0 or 1
    return Dataset.from_dict({"input_ids": input_ids, "label": labels})


train_data = read_data(args.train)
valid_data = read_data(args.valid)
print(f"{len(train_data)} training and {len(valid_data)} validation sequences")

# Load the pre-trained model with a new, untrained output layer.
if args.labels:
    # one output per question; each output is trained as its own yes/no answer
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, trust_remote_code=True,
        num_labels=len(args.labels), problem_type="multi_label_classification")
else:
    # two outputs: one for label 0 and one for label 1
    model = AutoModelForSequenceClassification.from_pretrained(args.model, trust_remote_code=True, num_labels=2)

# Add the LoRA adapter (same settings as in the paper).
#   target_modules   the layers inside FunDLM that receive small trainable additions
#   modules_to_save  "score" is the new output layer; it is trained fully and saved too
lora_settings = LoraConfig(
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["in_proj", "out_proj"],
    modules_to_save=["score"],
)
model = get_peft_model(model, lora_settings)
model.print_trainable_parameters()


def compute_metrics(prediction):
    """Measure how good the model is on the validation data after each epoch.

    AUROC is 1.0 for a perfect ranking of the sequences and 0.5 for random guessing.
    """
    logits, labels = prediction
    logits = torch.tensor(logits).float()
    if args.labels:
        probability = torch.sigmoid(logits).numpy()             # one probability per question
        return {f"auroc_{name}": roc_auc_score(labels[:, i], probability[:, i])
                for i, name in enumerate(args.labels)}
    probability = torch.softmax(logits, dim=1)[:, 1].numpy()    # probability of label 1
    return {
        "accuracy": accuracy_score(labels, probability > 0.5),
        "auroc": roc_auc_score(labels, probability),
    }


settings = TrainingArguments(
    output_dir=args.output_dir,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    gradient_accumulation_steps=args.accumulate,
    learning_rate=args.learning_rate,
    lr_scheduler_type="cosine",     # the learning rate slowly goes down to zero
    warmup_ratio=0.1,               # ... after rising from zero during the first 10% of steps
    weight_decay=0.01,
    max_grad_norm=1.0,
    bf16=True,                      # use 16-bit numbers on the GPU: faster and less memory
    eval_strategy="epoch",          # check the validation data after every epoch
    save_strategy="epoch",          # and save a checkpoint
    save_total_limit=2,
    logging_steps=10,
    label_names=["labels"],         # tells the trainer where the true answers are
    remove_unused_columns=False,
    report_to="none",
    seed=42,
)

trainer = Trainer(
    model=model,
    args=settings,
    train_dataset=train_data,
    eval_dataset=valid_data,
    compute_metrics=compute_metrics,
)
trainer.train()

# Save only the small adapter (not the big pre-trained model).
adapter_dir = f"{args.output_dir}/adapter"
model.save_pretrained(adapter_dir)
print(f"Saved the adapter to {adapter_dir}")
