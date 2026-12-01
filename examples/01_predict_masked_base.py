"""Example 1: load FunDLM and let it guess a hidden DNA base.

FunDLM was trained by hiding bases of a DNA sequence and asking the model to guess them
from the bases around them. Here we hide one base of a yeast sequence and print the guess.

Run from the repository folder:
    python examples/01_predict_masked_base.py
"""

import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

# Any of the four models works here:
#   gnikesh/FunDLM-Small-512bp    gnikesh/FunDLM-Small-1024bp
#   gnikesh/FunDLM-Medium-512bp   gnikesh/FunDLM-Medium-1024bp
MODEL = "gnikesh/FunDLM-Small-1024bp"

# trust_remote_code=True is needed because the model's own Python code is downloaded
# from Hugging Face together with its weights.
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForMaskedLM.from_pretrained(MODEL, trust_remote_code=True)
model = model.cuda().eval()

# Take one 1,024-bp yeast sequence from the sample data.
table = pd.read_csv("sample_data/yeast_missense.tsv", sep="\t")
sequence = table["sequences"][0]
position = 511                      # we hide the 512th base (Python counts from 0)
true_base = sequence[position]

# The tokenizer turns the letters into numbers, one number per base.
# We then replace the number of the chosen base with the special [MASK] number.
input_ids = tokenizer(sequence, return_tensors="pt")["input_ids"].cuda()
input_ids[0, position] = tokenizer.mask_token_id

with torch.no_grad():
    logits = model(input_ids=input_ids).logits      # one row of scores per position

# Keep the scores of A, C, G and T at the hidden position and turn them into probabilities.
base_ids = tokenizer.convert_tokens_to_ids(["a", "c", "g", "t"])
probabilities = torch.softmax(logits[0, position, base_ids], dim=0)

print(f"True base at position {position + 1}: {true_base}")
for base, probability in zip("ACGT", probabilities.tolist()):
    print(f"  P({base}) = {probability:.3f}")
