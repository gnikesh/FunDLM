# FunDLM: A Foundation DNA Language Model for Fungi

FunDLM is a family of DNA language models for fungal genomes. The models were pre-trained
from scratch on 426 fungal reference assemblies (217 genera, 14.3 Gb of sequence). They read
DNA one base at a time and can be used to

- score the effect of DNA variants without any extra training,
- turn DNA sequences into embeddings (numeric features) for your own analyses,
- be fine-tuned to recognize genomic features such as mini-chromosomes, centromeres and
  histone marks.

Paper: Gyawali et al., *FunDLM: A Foundation DNA Language Model for Fungi*, bioRxiv 2026.
<https://www.biorxiv.org/content/10.64898/2026.11.26.769524v1>

This repository contains short example scripts, small sample data to try them, and the
pre-training code. The model weights and the pre-training datasets are on Hugging Face and
are downloaded automatically the first time a script needs them.

## Models

| Model | Input length | Layers | Parameters | Hugging Face |
|---|---|---|---|---|
| FunDLM-Small-512bp | 512 bp | 24 | 88 million | [gnikesh/FunDLM-Small-512bp](https://huggingface.co/gnikesh/FunDLM-Small-512bp) |
| FunDLM-Small-1024bp | 1,024 bp | 24 | 88 million | [gnikesh/FunDLM-Small-1024bp](https://huggingface.co/gnikesh/FunDLM-Small-1024bp) |
| FunDLM-Medium-512bp | 512 bp | 64 | 471 million | [gnikesh/FunDLM-Medium-512bp](https://huggingface.co/gnikesh/FunDLM-Medium-512bp) |
| FunDLM-Medium-1024bp | 1,024 bp | 64 | 471 million | [gnikesh/FunDLM-Medium-1024bp](https://huggingface.co/gnikesh/FunDLM-Medium-1024bp) |

The Small models are faster and need less GPU memory. In the paper, FunDLM-Medium-1024bp
was the most accurate model for scoring missense variants. The examples below use
FunDLM-Small-1024bp so that they run quickly; add `--model gnikesh/FunDLM-Medium-1024bp`
to use the larger model.

Fine-tuned adapters (small add-ons for one task, trained on blast fungus (*Pyricularia*)
genomes):

| Task | Adapter on Hugging Face | Output |
|---|---|---|
| Mini-chromosome | [PlantG3/FunDLM-Small-1024bp-Mini](https://huggingface.co/PlantG3/FunDLM-Small-1024bp-Mini), [PlantG3/FunDLM-Medium-1024bp-Mini](https://huggingface.co/PlantG3/FunDLM-Medium-1024bp-Mini) | probability that a 1,024-bp window is from a mini-chromosome |
| Centromere | [PlantG3/FunDLM-Small-1024bp-Centromere](https://huggingface.co/PlantG3/FunDLM-Small-1024bp-Centromere), [PlantG3/FunDLM-Medium-1024bp-Centromere](https://huggingface.co/PlantG3/FunDLM-Medium-1024bp-Centromere) | probability that a window is centromeric |
| One histone mark | [PlantG3/FunDLM-Medium-1024bp-H3K27me3](https://huggingface.co/PlantG3/FunDLM-Medium-1024bp-H3K27me3), [-H3K4me3](https://huggingface.co/PlantG3/FunDLM-Medium-1024bp-H3K4me3), [-H3K9me3](https://huggingface.co/PlantG3/FunDLM-Medium-1024bp-H3K9me3) | probability that a window carries the mark |
| Three histone marks at once | [PlantG3/FunDLM-Medium-1024bp-Histone-Multilabel](https://huggingface.co/PlantG3/FunDLM-Medium-1024bp-Histone-Multilabel) | three probabilities, in the order H3K27me3, H3K4me3, H3K9me3 |

Collections on Hugging Face: [models](https://huggingface.co/collections/PlantG3/fundlm-models),
[fine-tuned adapters](https://huggingface.co/collections/PlantG3/fine-tuned-fundlm),
[pre-training datasets](https://huggingface.co/collections/PlantG3/fundlm-dataset).

## Installation

You need a computer with an NVIDIA GPU. FunDLM is built on Mamba layers, which run on the
GPU only.

```bash
git clone https://github.com/gnikesh/FunDLM.git
cd FunDLM

conda create -n fundlm python=3.11
conda activate fundlm
pip install -r requirements.txt

# The two Mamba packages are built on your computer and must be installed after PyTorch:
pip install mamba-ssm==2.2.4 causal-conv1d==1.5.0.post8 --no-build-isolation

# Check the installation. This should print: True
python -c "import torch, mamba_ssm; print(torch.cuda.is_available())"
```

`requirements.txt` installs PyTorch 2.5.1 for CUDA 12.4. If your computer has another CUDA
version, install the matching PyTorch build first (see <https://pytorch.org/get-started>)
and then the other packages. If `import mamba_ssm` fails, the usual reason is that the CUDA
compiler (`nvcc --version`) does not match the CUDA version of PyTorch
(`python -c "import torch; print(torch.version.cuda)"`).

Tested with Python 3.11 on Linux, with PyTorch 2.5.1 / CUDA 12.4 and with
PyTorch 2.9.1 / CUDA 13.0.

## Quick start

```python
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

name = "gnikesh/FunDLM-Small-1024bp"
tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
model = AutoModelForMaskedLM.from_pretrained(name, trust_remote_code=True).cuda().eval()

sequence = "ACGT" * 256                     # your DNA sequence, up to 1,024 bases
input_ids = tokenizer(sequence, return_tensors="pt")["input_ids"].cuda()
with torch.no_grad():
    logits = model(input_ids=input_ids).logits
print(logits.shape)                         # (1 sequence, 1024 bases, 8 tokens)
```

`trust_remote_code=True` is required because the model's Python code is stored together
with its weights on Hugging Face.

## Examples

Run all commands from the repository folder. Results are written to the folder `outputs/`.
Every script starts with a description, and `python examples/<script> --help` lists its options.

### 1. Let the model guess a hidden base

```bash
python examples/01_predict_masked_base.py
```

Hides one base of a yeast sequence and prints how likely the model finds A, C, G and T there.

### 2. Get embeddings

```bash
python examples/02_get_embeddings.py \
    --input sample_data/centromere/test.csv \
    --output outputs/centromere_test_embeddings.npy
```

The input is a CSV file with a column `sequence`. The output is a NumPy file with one row
of 768 numbers per sequence, which you can load with `numpy.load`.

### 3. Score variants (zero-shot)

For each variant the model is asked how likely the reference base and the alternative base
are at the variant position, given the bases around it. The score is
`log(P(alt) / P(ref))`. A strongly negative score suggests a harmful variant.

From a table that already contains the DNA window around each variant:

```bash
python examples/03_score_variants.py \
    --table sample_data/yeast_missense.tsv \
    --output outputs/yeast_missense_scores.tsv

python examples/03_score_variants.py \
    --table sample_data/yeast_synonymous.tsv \
    --output outputs/yeast_synonymous_scores.tsv
```

From a VCF file and its genome FASTA file:

```bash
python examples/03_score_variants.py \
    --vcf sample_data/yeast_chrI.vcf --fasta sample_data/yeast_chrI.fa \
    --output outputs/yeast_chrI_scores.tsv
```

The output is the input table with the column `zeroShotScore` added (the long `sequences`
column is left out).

The sample data has two tables from the yeast benchmark of the paper:
`yeast_missense.tsv` (200 missense variants that are linked to a phenotype) and
`yeast_synonymous.tsv` (200 synonymous variants, which change the DNA but not the protein).
With FunDLM-Small-1024bp the median score is about -4.1 for the missense variants and about
-0.1 for the synonymous variants.

With a 512bp model, the windows in the table must be 512 bases long (variant at base 256).
For a VCF file add `--window 512`.

### 4. Fine-tune on your own labelled sequences

The script uses LoRA as in the paper: FunDLM itself is kept frozen and only a small adapter
is trained and saved (about 10 MB for a Small model). Two kinds of task are supported.

**One yes/no question.** The CSV files have the columns `sequence` and `label` (0 or 1).
The sample task is to tell centromere windows from other windows of the blast fungus
isolate B71:

```bash
python examples/04_finetune.py \
    --train sample_data/centromere/train.csv \
    --valid sample_data/centromere/valid.csv \
    --output_dir outputs/centromere_classifier
```

**Several yes/no questions at once.** The CSV files have the column `sequence` and one 0/1
column per question, which you name with `--labels`. The sample task is to predict three
histone marks of the blast fungus isolate Guy11, where one window can carry none, one or
several marks:

```bash
python examples/04_finetune.py \
    --train sample_data/histone_marks/train.csv \
    --valid sample_data/histone_marks/valid.csv \
    --labels H3K27me3 H3K4me3 H3K9me3 \
    --output_dir outputs/histone_classifier
```

Each sample task takes about ten minutes on one GPU and prints the AUROC on the validation
file after every epoch. The sample files are small, so the results are only a
demonstration: on the test files (example 5) the centromere adapter reaches an AUROC of
about 0.99, and the histone adapter about 0.80 (H3K27me3), 0.88 (H3K4me3) and 0.96
(H3K9me3) with its 1,000 training windows. The released histone adapters were trained on
150,000 to 520,000 windows.

For your own task, replace the two CSV files. Useful options are `--epochs`,
`--learning_rate`, `--batch_size` and `--accumulate` (see `--help`).

### 5. Predict with a fine-tuned adapter

The input is a CSV file with a column `sequence`. The output is the same table with the
predicted probability added. If the table also holds the true labels, the script prints
the AUROC.

With your own adapters from example 4 (for the histone adapter, name its three outputs
with `--labels` again):

```bash
python examples/05_predict.py \
    --adapter outputs/centromere_classifier \
    --input sample_data/centromere/test.csv \
    --output outputs/centromere_predictions.csv

python examples/05_predict.py \
    --adapter outputs/histone_classifier \
    --labels H3K27me3 H3K4me3 H3K9me3 \
    --input sample_data/histone_marks/test.csv \
    --output outputs/histone_predictions.csv
```

With a released adapter, which is downloaded by its name (see the table of adapters above):

```bash
python examples/05_predict.py \
    --adapter PlantG3/FunDLM-Small-1024bp-Mini \
    --input sample_data/mini_chromosome/test.csv \
    --output outputs/mini_chromosome_predictions.csv
```

The released three-mark adapter is used in the same way, with
`--adapter PlantG3/FunDLM-Medium-1024bp-Histone-Multilabel --labels H3K27me3 H3K4me3 H3K9me3`.
Guy11 was one of the isolates it was trained on, so the sample file is not an independent
test for that adapter.

The message "Some weights ... were not initialized ... You should probably TRAIN this
model" is expected: the missing output layer is loaded from the adapter right afterwards.

## Sample data

The folder `sample_data/` holds small files for the examples. See
[sample_data/README.md](sample_data/README.md) for what each file contains.

## Pre-training

The code and settings used to pre-train FunDLM, and how the training data was prepared, are
in [pretrain/](pretrain/README.md). Use it to train a model on your own genomes.

## Citation

```bibtex
@article{gyawali2026fundlm,
  title   = {FunDLM: A Foundation DNA Language Model for Fungi},
  author  = {Gyawali, Nikesh and Moradi, Azam and Bika, Ravi and Calderon, Lidia and Liu, Hui and
             Huguet-Tapia, Jose C. and Andorf, Carson and Kim, HyeSeon and Cook, David E. and
             White, Frank and Caragea, Doina and Liu, Sanzhen},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.11.26.769524},
  url     = {https://www.biorxiv.org/content/10.64898/2026.11.26.769524v1}
}
```

## License and acknowledgements

The code in this repository is released under the MIT License ([LICENSE](LICENSE)), except
the three model code files in `pretrain/model/`, which are released under the Apache
License 2.0 ([pretrain/model/LICENSE](pretrain/model/LICENSE)).

FunDLM uses the Caduceus architecture
([Schiff et al. 2024](https://github.com/kuleshov-group/caduceus)) with Mamba-2 blocks, as
PlantCAD2 does for plants. The model code in `pretrain/model/` is the code released with
PlantCAD2 (see [pretrain/model/README.md](pretrain/model/README.md)); the same files are
stored with the FunDLM models on Hugging Face.
