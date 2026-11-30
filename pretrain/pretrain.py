"""Pre-train a FunDLM model from scratch.

The model learns DNA by a fill-in-the-blank game ("masked language modelling"): 15% of the
bases of each training sequence are hidden, and the model is trained to guess them from
the bases around them. No labels are needed, only DNA sequences.

Training data: a Hugging Face dataset with a column "seq" (DNA windows that all have the
same length) and the splits "train" and "validation". This is either
  * one of the released datasets: gnikesh/FunDLM-512bp or gnikesh/FunDLM-1024bp, or
  * a folder made with make_dataset.py from your own genomes.

The architecture (model code, tokenizer and settings) is read from the folder pretrain/model.
The two released sizes differ in three settings only:
    Small  (88 million parameters):  --n_layer 24 --d_state 64  --expand 2   (the defaults)
    Medium (471 million parameters): --n_layer 64 --d_state 128 --expand 4

Quick test on one GPU (a tiny model, a few steps, about one minute):
    python pretrain/pretrain.py --output_dir outputs/pretrain_test \
        --n_layer 2 --max_steps 20 --warmup_steps 5 --save_steps 10 --eval_steps 10 \
        --batch_size 4 --accumulate 1 --eval_sequences 64

The settings used for the released models are in pretrain.sh.
"""

import argparse
import os

import torch
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="gnikesh/FunDLM-1024bp", help="Hugging Face dataset name or local folder")
parser.add_argument("--model_dir", default="pretrain/model", help="folder with the model code, config.json and tokenizer")
parser.add_argument("--output_dir", required=True, help="folder for the checkpoints and the final model")
# model size
parser.add_argument("--n_layer", type=int, default=24, help="number of layers (24 = Small, 64 = Medium)")
parser.add_argument("--d_state", type=int, default=64, help="64 = Small, 128 = Medium")
parser.add_argument("--expand", type=int, default=2, help="2 = Small, 4 = Medium")
# training settings (the defaults are the ones used in the paper)
parser.add_argument("--max_steps", type=int, default=240000, help="number of model updates")
parser.add_argument("--batch_size", type=int, default=16, help="sequences per GPU step")
parser.add_argument("--accumulate", type=int, default=32,
                    help="collect this many batches before each update "
                         "(sequences per update = GPUs x batch_size x accumulate)")
parser.add_argument("--learning_rate", type=float, default=2e-4)
parser.add_argument("--warmup_steps", type=int, default=30000)
parser.add_argument("--save_steps", type=int, default=10000, help="save a checkpoint every this many updates")
parser.add_argument("--eval_steps", type=int, default=5000, help="check the validation data every this many updates")
parser.add_argument("--eval_sequences", type=int, default=10000, help="number of validation sequences to check")
parser.add_argument("--workers", type=int, default=4, help="background processes that prepare the data")
parser.add_argument("--bf16", action="store_true", help="use 16-bit numbers on the GPU (faster, less memory)")
args = parser.parse_args()

# 1. Build a new model with random weights. Nothing is copied from a trained model.
tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
config = AutoConfig.from_pretrained(args.model_dir, trust_remote_code=True)
config.n_layer = args.n_layer
config.ssm_cfg["d_state"] = args.d_state
config.ssm_cfg["expand"] = args.expand
model = AutoModelForMaskedLM.from_config(config, trust_remote_code=True)
# Save the model's Python code next to its weights in every checkpoint,
# so that a saved model can be loaded later without this folder.
model.register_for_auto_class("AutoModelForMaskedLM")
print(f"Model with {sum(p.numel() for p in model.parameters()) / 1e6:.0f} million parameters")

# 2. Open the training data. streaming=True reads the data piece by piece, so the
#    whole dataset (tens of gigabytes) is never loaded into memory at once.
data = load_dataset(args.dataset, streaming=True)


def tokenize(batch):
    """Turn the DNA letters into numbers, one number per base."""
    batch["input_ids"] = tokenizer(batch["seq"])["input_ids"]
    return batch


train_data = data["train"].map(tokenize, batched=True)
valid_data = data["validation"].take(args.eval_sequences).map(tokenize, batched=True)

# 3. Hide 15% of the bases in every batch. Of these, 80% are replaced by [MASK],
#    10% by a random token and 10% are left as they are. "labels" holds the true
#    bases at the hidden places (and -100 everywhere else, which means "ignore").
masker = DataCollatorForLanguageModeling(tokenizer, mlm_probability=0.15)


def make_batch(examples):
    input_ids = torch.tensor([example["input_ids"] for example in examples])
    input_ids, labels = masker.torch_mask_tokens(input_ids)
    return {"input_ids": input_ids, "labels": labels}


# 4. Train.
settings = TrainingArguments(
    output_dir=args.output_dir,
    max_steps=args.max_steps,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    gradient_accumulation_steps=args.accumulate,
    learning_rate=args.learning_rate,
    lr_scheduler_type="cosine",         # the learning rate slowly goes down to zero
    warmup_steps=args.warmup_steps,     # ... after rising from zero during the first steps
    weight_decay=1e-5,
    max_grad_norm=1.0,
    bf16=args.bf16,
    eval_strategy="steps",
    eval_steps=args.eval_steps,
    prediction_loss_only=True,          # on the validation data we only need the loss
    save_strategy="steps",
    save_steps=args.save_steps,
    save_total_limit=20,
    save_safetensors=False,             # the model shares weights between the two DNA strands,
                                        # which the "safetensors" file format cannot store
    logging_steps=10,
    dataloader_num_workers=args.workers,
    ddp_find_unused_parameters=False,   # needed when training on several GPUs
    report_to="none",
    seed=32,
)

trainer = Trainer(
    model=model,
    args=settings,
    train_dataset=train_data,
    eval_dataset=valid_data,
    data_collator=make_batch,
    processing_class=tokenizer,         # saves the tokenizer with every checkpoint
)

# If the output folder already has checkpoints (an earlier run was interrupted),
# continue from the last one instead of starting again.
has_checkpoint = False
if os.path.isdir(args.output_dir):
    has_checkpoint = any(name.startswith("checkpoint-") for name in os.listdir(args.output_dir))
trainer.train(resume_from_checkpoint=has_checkpoint)

# 5. Save the final model. The folder (and every checkpoint folder) can then be used in
#    the example scripts in place of a model name such as gnikesh/FunDLM-Small-1024bp.
trainer.save_model(args.output_dir)
print(f"Saved the model to {args.output_dir}")
