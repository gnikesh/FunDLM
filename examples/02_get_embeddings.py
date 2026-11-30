"""Example 2: turn DNA sequences into embeddings (one vector of numbers per sequence).

An embedding is the model's internal summary of a sequence. Embeddings can be used as
input features for your own machine-learning model, for clustering, or for plotting.

Input : a CSV file with a column named "sequence"
Output: a .npy file with one row per sequence (768 numbers each)

Run from the repository folder:
    python examples/02_get_embeddings.py \
        --input sample_data/centromere/test.csv \
        --output outputs/centromere_test_embeddings.npy
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="CSV file with a 'sequence' column")
parser.add_argument("--output", required=True, help="where to save the embeddings (.npy)")
parser.add_argument("--model", default="gnikesh/FunDLM-Small-1024bp")
parser.add_argument("--batch_size", type=int, default=16)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
model = AutoModel.from_pretrained(args.model, trust_remote_code=True).cuda().eval()
d_model = model.config.d_model      # size of one embedding (768)

# All sequences must have the same length, and not be longer than the model's
# window (512 or 1,024 bases).
sequences = pd.read_csv(args.input)["sequence"].tolist()

embeddings = []
for start in range(0, len(sequences), args.batch_size):
    batch = sequences[start:start + args.batch_size]
    input_ids = tokenizer(batch, return_tensors="pt")["input_ids"].cuda()
    with torch.no_grad():
        hidden = model(input_ids=input_ids).last_hidden_state

    # The model reads both DNA strands. For every base it returns 2 x 768 numbers:
    # the first 768 are for the forward strand, the last 768 for the reverse-complement
    # strand (stored in flipped order, so we flip them back).
    forward_strand = hidden[:, :, :d_model]
    reverse_strand = hidden[:, :, d_model:].flip(dims=[1, 2])

    # Average over all bases of the sequence, then average the two strands.
    # This way a sequence and its reverse complement get the same embedding.
    pooled = (forward_strand.mean(dim=1) + reverse_strand.mean(dim=1)) / 2
    embeddings.append(pooled.float().cpu().numpy())
    print(f"{start + len(batch)} / {len(sequences)} sequences done")

embeddings = np.concatenate(embeddings)
os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
np.save(args.output, embeddings)
print(f"Saved embeddings with shape {embeddings.shape} to {args.output}")
