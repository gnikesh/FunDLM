# Pre-training FunDLM

This folder holds the code that trains a FunDLM model from scratch. You only need it if you
want to train a new model, for example on your own collection of genomes. To use the
released models, see the examples in the main [README](../README.md).

| File | What it does |
|---|---|
| `pretrain.py` | trains a model (masked language modelling) |
| `pretrain.sh` | starts `pretrain.py` with the settings of the paper |
| `make_windows.py` | cuts a genome FASTA file into DNA windows |
| `make_dataset.py` | filters the windows and bundles them into a training dataset |
| `model/` | the model code, its settings (`config.json`) and the tokenizer (see [model/README.md](model/README.md)) |

## Train on the released datasets

The windows used in the paper are on Hugging Face and are read directly by `pretrain.py`:

| Dataset | Window length | Training windows |
|---|---|---|
| [gnikesh/FunDLM-512bp](https://huggingface.co/datasets/gnikesh/FunDLM-512bp) | 512 bp | 38,978,633 |
| [gnikesh/FunDLM-1024bp](https://huggingface.co/datasets/gnikesh/FunDLM-1024bp) | 1,024 bp | 20,386,917 |

Edit the first lines of `pretrain.sh` (model size, dataset, number of GPUs) and run

```bash
bash pretrain/pretrain.sh
```

Pre-training is expensive. The Medium models of the paper were trained on eight A100 GPUs,
and the Small models on a single GPU.

To check that everything works, train a tiny model for a few steps on one GPU (about one
minute):

```bash
python pretrain/pretrain.py --output_dir outputs/pretrain_test \
    --n_layer 2 --max_steps 20 --warmup_steps 5 --save_steps 10 --eval_steps 10 \
    --batch_size 4 --accumulate 1 --eval_sequences 64
```

## Model sizes

`model/config.json` describes the Small model. The Medium model differs in three settings,
which are options of `pretrain.py`:

| | `--n_layer` | `--d_state` | `--expand` | Parameters |
|---|---|---|---|---|
| Small | 24 | 64 | 2 | 88 million |
| Medium | 64 | 128 | 4 | 471 million |

The window length (512 or 1,024 bp) is not a model setting. It is the length of the
sequences in the dataset the model is trained on.

## Train on your own genomes

```bash
# 1. Cut each genome into windows (one output file per genome, all in one folder).
python pretrain/make_windows.py --fasta sample_data/yeast_chrI.fa \
    --window 1024 --output outputs/windows/yeast_chrI.tsv

# 2. Filter the windows and bundle them into a dataset.
python pretrain/make_dataset.py --input_dir outputs/windows \
    --output_dir outputs/pretrain_dataset --remove_all_lower

# 3. Train on that dataset.
python pretrain/pretrain.py --dataset outputs/pretrain_dataset --output_dir outputs/my_model
```

The trained model is saved in the output folder. Use this folder (or one of its
`checkpoint-...` folders) in the example scripts in place of a model name, for example
`--model outputs/my_model`.

## How the pre-training data of the paper was prepared

1. **Genomes.** All fungal reference assemblies at chromosome or complete level were
   downloaded from NCBI on September 25, 2025 (428 genomes). Two genomes larger than 1 Gb
   were removed, which left 426 genomes.

   ```bash
   datasets download genome taxon fungi --reference \
       --include genome,protein,cds,gff3 \
       --assembly-level chromosome,complete --assembly-version latest \
       --filename fungi.zip
   ```

2. **Repeat library.** Repeats were found in every genome with EDTA v2.2.0
   (`EDTA.pl --genome <genome>`). The libraries of all genomes were merged into one library
   of 64,477 sequences with CD-HIT v4.8.1:

   ```bash
   cd-hit-est -i all_repeats.fa -o repeat_library.fa -T 16 -sc 1 -d 0 -g 1 -s 0.95 -c 0.95 -r 0
   ```

3. **Soft-masking.** Every genome was soft-masked (repeats written in lower case) with
   RepeatMasker v4.1.2-p1: `RepeatMasker -lib repeat_library.fa -xsmall <genome>`.

4. **Windows.** Every soft-masked genome was cut into windows of 512 or 1,024 bp, each
   starting half a window after the previous one. Only windows of the full length that
   consist of A, C, G and T were kept. `make_windows.py` does this step.

5. **Repeat index.** All 15-base words (15-mers) of each genome were counted. The repeat
   index of a window is the median count, in its own genome, of the 15-mers it contains.
   A window of unique sequence has a repeat index of 1. The index is the column
   `median_count` of the released datasets.

6. **Filtering and splitting.** Windows that were soft-masked from start to end and windows
   with a repeat index above 5 were removed. The rest was shuffled and split into training
   (90%), validation (5%) and test (5%) parts. `make_dataset.py` does this step
   (`--remove_all_lower --max_median_count 5`).

`make_windows.py` does not compute the repeat index. Without it, `make_dataset.py` can
still remove the fully soft-masked windows (`--remove_all_lower`).
