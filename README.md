# Arabic Sign Language Gloss → Text (mBART Fine-tune)

A fine-tuned **mBART-large-50** model that translates Arabic Sign Language (ArSL) **gloss sequences** into fluent **Modern Standard Arabic** text.

**Test set results:**
| Metric | Score |
|--------|-------|
| BLEU-1 | 58.40 |
| BLEU-2 | 49.41 |
| BLEU-3 | 42.42 |
| BLEU-4 | 37.74 |
| ROUGE-L | 57.96 |
| METEOR | 52.11 |
| chrF | 61.11 |

---

## Model files

The model is **not stored in this repo** (it's ~2 GB). Download it from Hugging Face Hub *(or see [Getting the model weights](#getting-the-model-weights) below for the Modal volume method)*.

Expected file layout after download:
```
final-model/
├── config.json
├── generation_config.json
├── model.safetensors
├── sentencepiece.bpe.model
├── special_tokens_map.json
├── tokenizer_config.json
└── tokenizer.json
```

---

## Quick start

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Install dependencies
```bash
pip install transformers torch accelerate sentencepiece
```
> Python 3.9+ recommended. GPU is optional — CPU works fine for inference.

### 3. Download the model weights
See [Getting the model weights](#getting-the-model-weights).

### 4. Run inference
```python
from transformers import AutoModelForSeq2SeqLM, MBart50TokenizerFast

MODEL_PATH = "./final-model"   # path to the downloaded model folder

tokenizer = MBart50TokenizerFast.from_pretrained(MODEL_PATH)
model     = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)

tokenizer.src_lang = "ar_AR"
tokenizer.tgt_lang = "ar_AR"

def translate_gloss(gloss: str) -> str:
    inputs = tokenizer(gloss, return_tensors="pt")
    forced_bos = tokenizer.lang_code_to_id["ar_AR"]
    output_ids = model.generate(
        **inputs,
        forced_bos_token_id=forced_bos,
        max_length=64,
        num_beams=5,
        early_stopping=True,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

# Example
gloss = "ولد لعب كرة"
print(translate_gloss(gloss))
```

Or just run the included script:
```bash
python inference.py --gloss "ولد لعب كرة"
```

---

## Getting the model weights


```bash
pip install huggingface_hub
huggingface-cli download yousefehab4704/arsl-mbart-gloss2text --local-dir ./final-model
```



## Repository structure
```
.
├── README.md
├── inference.py          # CLI inference script
├── requirements.txt
└── final-model/          # ← not committed; download separately
```

---

## Training details
| Setting | Value |
|---------|-------|
| Base model | `facebook/mbart-large-50` |
| Task | Seq2Seq (gloss → Arabic text) |
| Source / Target lang | `ar_AR` / `ar_AR` |
| Max input / output length | 64 tokens |
| Epochs | 10 |
| Batch size | 4 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Mixed precision | fp16 |
| Optimizer | AdamW |
| Seed | 42 |

Training was done on a GPU via [Modal](https://modal.com) using the Hugging Face `Seq2SeqTrainer`.

---

## License
This project is released for research purposes. The base model is subject to Meta's [mBART license](https://github.com/facebookresearch/fairseq/blob/main/LICENSE).
