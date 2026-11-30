"""Cut a genome into DNA windows for pre-training.

The genome is cut into windows of a fixed length (512 or 1,024 bases). Each window starts
half a window after the previous one, so neighbouring windows overlap by half, as in the
FunDLM paper. Windows that are shorter than the window length (chromosome ends) or that
contain letters other than A, C, G and T are skipped.

If the FASTA file is "soft-masked" (repeats written in lower case, for example by
RepeatMasker), the lower-case letters are kept. make_dataset.py can then remove the
windows that are repeats from start to end.

Input : a genome FASTA file
Output: a text file with one window per line

Run from the repository folder:
    python pretrain/make_windows.py --fasta sample_data/yeast_chrI.fa \
        --window 1024 --output outputs/windows/yeast_chrI.tsv
"""

import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--fasta", required=True, help="genome FASTA file")
parser.add_argument("--window", type=int, default=1024, help="window length in bases (512 or 1024)")
parser.add_argument("--output", required=True, help="text file to write, one window per line")
args = parser.parse_args()

# Read the FASTA file into a dictionary: chromosome name -> sequence.
genome = {}
name = None
for line in open(args.fasta):
    line = line.strip()
    if line.startswith(">"):
        name = line[1:].split()[0]
        genome[name] = []
    elif line:
        genome[name].append(line)

step = args.window // 2     # the next window starts half a window later
kept = 0
os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
with open(args.output, "w") as output:
    for name, parts in genome.items():
        chromosome = "".join(parts)
        for start in range(0, len(chromosome) - args.window + 1, step):
            window = chromosome[start:start + args.window]
            if set(window.upper()) <= set("ACGT"):      # only A, C, G, T allowed
                output.write(window + "\n")
                kept += 1
print(f"Wrote {kept} windows of {args.window} bases to {args.output}")
