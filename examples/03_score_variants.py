"""Example 3: score DNA variants without any extra training ("zero-shot").

For each variant we hide the changed base and ask FunDLM how likely the reference base
(ref) and the alternative base (alt) are at that place, given the bases around it:

    score = log( P(alt) / P(ref) )

A strongly negative score means the model finds the alternative base unlikely there,
which suggests the variant is harmful. A score near zero means the model sees little
difference between the two bases.

Two kinds of input are accepted:

1. A tab-separated table with the columns ref, alt and sequences. "sequences" holds the
   DNA window around the variant, with the variant base in the middle (base number 512
   of a 1,024-bp window, or base number 256 of a 512-bp window).

    python examples/03_score_variants.py \
        --table sample_data/yeast_variants.tsv \
        --output outputs/yeast_variant_scores.tsv

2. A VCF file plus the genome FASTA file it refers to. The windows are cut for you.

    python examples/03_score_variants.py \
        --vcf sample_data/yeast_chrI.vcf --fasta sample_data/yeast_chrI.fa \
        --output outputs/yeast_chrI_scores.tsv

Use --window 512 together with a 512bp model.
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForMaskedLM, AutoTokenizer


def read_fasta(path):
    """Read a FASTA file into a dictionary: chromosome name -> sequence."""
    genome = {}
    name = None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:].split()[0]      # first word after ">"
            genome[name] = []
        elif line:
            genome[name].append(line)
    return {name: "".join(parts) for name, parts in genome.items()}


def read_vcf(vcf_path, fasta_path, window):
    """Read single-base variants from a VCF file and cut the DNA window around each one."""
    genome = read_fasta(fasta_path)
    left = window // 2 - 1          # number of bases before the variant (511 for 1,024)
    rows = []
    for line in open(vcf_path):
        if line.startswith("#"):
            continue
        chrom, pos, _, ref, alts = line.split("\t")[:5]
        pos = int(pos)                              # VCF positions start at 1
        start = pos - 1 - left                      # Python positions start at 0
        chromosome = genome[chrom]
        sequence = chromosome[max(start, 0):start + window].upper()
        # Near a chromosome end the window is too short: fill the missing side with N.
        if start < 0:
            sequence = sequence.rjust(window, "N")
        sequence = sequence.ljust(window, "N")
        for alt in alts.split(","):                 # one row per alternative base
            rows.append({"chr": chrom, "pos": pos, "ref": ref.upper(), "alt": alt.upper(),
                         "sequences": sequence})
    return pd.DataFrame(rows)


parser = argparse.ArgumentParser()
parser.add_argument("--table", help="tab-separated file with the columns ref, alt, sequences")
parser.add_argument("--vcf", help="VCF file (use together with --fasta)")
parser.add_argument("--fasta", help="genome FASTA file of the VCF")
parser.add_argument("--output", required=True, help="where to save the scores (tab-separated)")
parser.add_argument("--model", default="gnikesh/FunDLM-Small-1024bp")
parser.add_argument("--window", type=int, default=1024, help="window length cut from the FASTA (512 or 1024)")
parser.add_argument("--batch_size", type=int, default=16)
args = parser.parse_args()

# 1. Read the variants.
if args.table:
    variants = pd.read_csv(args.table, sep="\t")
else:
    variants = read_vcf(args.vcf, args.fasta, args.window)

# Only single-base changes between A, C, G and T can be scored.
bases = ["A", "C", "G", "T"]
variants = variants[variants["ref"].isin(bases) & variants["alt"].isin(bases)].reset_index(drop=True)
sequences = variants["sequences"].tolist()

# The variant sits in the middle of the window: index 511 of 1,024 bases, 255 of 512.
middle = len(sequences[0]) // 2 - 1
print(f"{len(variants)} variants, window of {len(sequences[0])} bases, variant at base number {middle + 1}")

# 2. Load the model.
tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
model = AutoModelForMaskedLM.from_pretrained(args.model, trust_remote_code=True).cuda().eval()
base_ids = tokenizer.convert_tokens_to_ids(["a", "c", "g", "t"])

# 3. Hide the variant base and ask the model for the probability of A, C, G and T there.
probabilities = []
for start in range(0, len(sequences), args.batch_size):
    batch = sequences[start:start + args.batch_size]
    input_ids = tokenizer(batch, return_tensors="pt")["input_ids"].cuda()
    input_ids[:, middle] = tokenizer.mask_token_id          # hide the variant base
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits
    batch_probabilities = torch.softmax(logits[:, middle, base_ids], dim=1)
    probabilities.append(batch_probabilities.cpu().numpy())
    print(f"{start + len(batch)} / {len(sequences)} variants done")
probabilities = np.concatenate(probabilities)       # one row per variant, columns A C G T

# 4. score = log( P(alt) / P(ref) )
rows = np.arange(len(variants))
ref_probability = probabilities[rows, [bases.index(base) for base in variants["ref"]]]
alt_probability = probabilities[rows, [bases.index(base) for base in variants["alt"]]]
variants["zeroShotScore"] = np.log(alt_probability / ref_probability)

# 5. Save everything except the long sequence column.
os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
variants.drop(columns="sequences").to_csv(args.output, sep="\t", index=False)
print(f"Saved scores to {args.output}")

# 6. If the table says which variants are harmful (label 1) and which are harmless
#    (label 0), report how well the score separates them. AUROC is 1.0 for a perfect
#    separation and 0.5 for random guessing. Harmful variants get low scores, so we
#    flip the sign of the score.
if "label" in variants.columns:
    auroc = roc_auc_score(variants["label"], -variants["zeroShotScore"])
    print(f"AUROC (label 1 against label 0): {auroc:.3f}")
