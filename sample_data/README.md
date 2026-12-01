# Sample data

Small files to try the example scripts. They are random subsets of the data used in the
FunDLM paper, so numbers computed on them differ from the numbers in the paper.

All DNA windows are 1,024 bases long and are written on the forward strand.

## Variant scoring (yeast)

| File | Contents |
|---|---|
| `yeast_missense.tsv` | 200 single-base missense variants of *Saccharomyces cerevisiae* S288C that are linked to a phenotype, with the DNA window around each one |
| `yeast_synonymous.tsv` | 200 single-base synonymous variants of the same genome (they change the DNA but not the protein), with the DNA window around each one |
| `yeast_chrI.fa` | chromosome I of the S288C reference genome (NCBI NC_001133.9, 230,218 bp) |
| `yeast_chrI.vcf` | 30 of the benchmark variants that lie on chromosome I (15 missense, 15 synonymous), as a VCF file |

The two tables are random rows of the two benchmark files of the paper and have the same
columns (tab-separated):

| Column | Meaning |
|---|---|
| `chr`, `pos` | chromosome and position of the variant (positions start at 1) |
| `start`, `end` | where the window lies on the chromosome (start counted from 0, end not included) |
| `ref`, `alt` | reference base and alternative base |
| `sequences` | the 1,024-bp reference window; the variant is base number 512 |

## Fine-tuning: centromeres of the blast fungus isolate B71

`centromere/train.csv`, `centromere/valid.csv` and `centromere/test.csv` hold windows of the
public *Pyricularia oryzae* B71 assembly (B71Ref2, GenBank GCA_004785725.2). The genome was
cut into windows that do not overlap. A window has `label` 1 when its middle lies inside a
centromere mapped by CENP-A ChIP-seq (Yadav et al. 2019, mBio), and `label` 0 otherwise.
Each file holds all centromere windows of its chromosomes and the same number of randomly
chosen other windows.

| File | Chromosomes | Windows |
|---|---|---|
| `train.csv` | 1 to 5 and the mini-chromosome | 1,002 |
| `valid.csv` | 6 | 138 |
| `test.csv` | 7 | 160 |

Columns: `chrom`, `start`, `end` (start counted from 0, end not included), `label`, `sequence`.

## Fine-tuning: three histone marks of the blast fungus isolate Guy11

`histone_marks/train.csv`, `histone_marks/valid.csv` and `histone_marks/test.csv` hold
windows of *Pyricularia oryzae* Guy11 that are labelled for three histone marks. The
columns `H3K27me3`, `H3K4me3` and `H3K9me3` are 1 when at least half of the window lies in
a ChIP-seq peak of that mark and 0 when at least half of it lies outside the peaks. One
window can carry none, one or several marks. Windows inside peaks were cut with a smaller
step than the other windows, so neighbouring windows of one file can overlap.

| File | Chromosomes | Windows |
|---|---|---|
| `train.csv` | 1 to 5 | 1,000 |
| `valid.csv` | 6 | 150 |
| `test.csv` | 7 | 300 |

Columns: `isolate`, `chrom`, `start`, `end`, `H3K27me3`, `H3K4me3`, `H3K9me3`, `sequence`.

## Prediction with a released adapter

`mini_chromosome/test.csv` holds 300 windows of three *Pyricularia* isolates that were not
used to train the mini-chromosome adapters (Br62, G239 and JP37): for each isolate 50 windows
of mini-chromosomes (`label` 1) and 50 windows of core chromosomes (`label` 0).

Columns: `isolate`, `chrom`, `start`, `end`, `label`, `sequence`.
