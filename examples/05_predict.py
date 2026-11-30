"""Example 5: classify DNA sequences with a fine-tuned FunDLM adapter.

The adapter can be
  * one of the released adapters on Hugging Face, for example PlantG3/FunDLM-Small-1024bp-Mini
    (see the README for the full list), or
  * the output folder of 04_finetune.py, for example outputs/centromere_classifier.

Input : a CSV file with a column named "sequence" (other columns are kept)
Output: the same table with the predicted probability added

A released adapter (mini-chromosome or core chromosome):
    python examples/05_predict.py \
        --adapter PlantG3/FunDLM-Small-1024bp-Mini \
        --input sample_data/mini_chromosome/test.csv \
        --output outputs/mini_chromosome_predictions.csv

Your own adapter from 04_finetune.py:
    python examples/05_predict.py \
        --adapter outputs/centromere_classifier \
        --input sample_data/centromere/test.csv \
        --output outputs/centromere_predictions.csv

An adapter that answers several yes/no questions at once (trained with --labels, or the
released PlantG3/FunDLM-Medium-1024bp-Histone-Multilabel). Name its outputs, in the order
used for training, with --labels:
    python examples/05_predict.py \
        --adapter outputs/histone_classifier \
        --labels H3K27me3 H3K4me3 H3K9me3 \
        --input sample_data/histone_marks/test.csv \
        --output outputs/histone_predictions.csv
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from peft import PeftConfig, PeftModel
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--adapter", required=True, help="Hugging Face name or local folder of the adapter")
parser.add_argument("--input", required=True, help="CSV file with a 'sequence' column")
parser.add_argument("--output", required=True, help="where to save the predictions (CSV)")
parser.add_argument("--labels", nargs="+",
                    help="only for adapters with several yes/no outputs: the names of the outputs, in order")
parser.add_argument("--batch_size", type=int, default=16)
args = parser.parse_args()

# The adapter remembers which FunDLM model it was trained on. An adapter only works
# with that model, so we read the name from the adapter instead of asking for it.
base_name = PeftConfig.from_pretrained(args.adapter, subfolder="adapter").base_model_name_or_path
print(f"Adapter {args.adapter} belongs to the model {base_name}")

# Number of outputs: 2 (label 0 / label 1) for a normal classifier,
# or one output per name given with --labels.
num_outputs = len(args.labels) if args.labels else 2

tokenizer = AutoTokenizer.from_pretrained(base_name, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(base_name, trust_remote_code=True, num_labels=num_outputs)

# Put the adapter into the model. PeftModel is a wrapper around FunDLM; ".base_model.model"
# gives back FunDLM itself, which now contains the adapter layers.
# Do not use merge_and_unload() here: FunDLM shares its weights between the two DNA
# strands, and merging the adapter into them changes the predictions.
model = PeftModel.from_pretrained(model, args.adapter, subfolder="adapter").base_model.model
model = model.cuda().eval()

table = pd.read_csv(args.input)
sequences = table["sequence"].tolist()

probabilities = []
for start in range(0, len(sequences), args.batch_size):
    batch = sequences[start:start + args.batch_size]
    input_ids = tokenizer(batch, return_tensors="pt")["input_ids"].cuda()
    # autocast = use 16-bit numbers on the GPU (faster; the adapters were trained this way)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=input_ids).logits.float()
    if args.labels:
        batch_probabilities = torch.sigmoid(logits)             # each output is its own yes/no question
    else:
        batch_probabilities = torch.softmax(logits, dim=1)[:, 1]    # probability of label 1
    probabilities.append(batch_probabilities.cpu().numpy())
    print(f"{start + len(batch)} / {len(sequences)} sequences done")
probabilities = np.concatenate(probabilities)

# Add the probabilities to the table. If the table also has the true answers, report the
# AUROC (1.0 = perfect ranking, 0.5 = random guessing).
if args.labels:
    for i, name in enumerate(args.labels):
        table[f"probability_{name}"] = probabilities[:, i]
        if name in table.columns:
            print(f"AUROC {name}: {roc_auc_score(table[name], probabilities[:, i]):.3f}")
else:
    table["probability"] = probabilities
    if "label" in table.columns:
        print(f"AUROC: {roc_auc_score(table['label'], probabilities):.3f}")

os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
table.to_csv(args.output, index=False)
print(f"Saved predictions to {args.output}")
