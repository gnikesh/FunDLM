# Model code and tokenizer

| File | Contents |
|---|---|
| `config.json` | settings of the Small model (see [../README.md](../README.md) for the Medium model) |
| `configuration_caduceus.py`, `modeling_caduceus.py`, `modeling_rcps.py` | the model code |
| `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` | the tokenizer (one token per base) |
| `LICENSE` | license of the three model code files (Apache License 2.0) |

## Where the model code comes from

The three Python files are unchanged copies of the model code released with
[PlantCAD2](https://huggingface.co/kuleshov-group/PlantCAD2-Small-l24-d0768). That code is
the [Caduceus](https://github.com/kuleshov-group/caduceus) model code (Schiff et al. 2024),
changed by the PlantCAD2 authors to use Mamba-2 blocks. Both projects are released under
the Apache License 2.0, and so are these three files (see `LICENSE` in this folder). The
same three files are stored with every FunDLM model on Hugging Face.

The rest of this repository is released under the MIT License.
