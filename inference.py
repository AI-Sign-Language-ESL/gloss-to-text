"""
inference.py — Run ArSL gloss → Arabic text translation locally.

Usage:
    # Load directly from Hugging Face Hub (no download needed):
    python inference.py --gloss "ولد لعب كرة"

    # Or load from a local folder:
    python inference.py --gloss "ولد لعب كرة" --model_path ./final-model
"""

import argparse
import torch
from transformers import AutoModelForSeq2SeqLM, MBart50TokenizerFast

# Set this to your Hugging Face repo ID after uploading
HF_REPO_ID = "yousefehab4704/arsl-mbart-gloss2text"


def load_model(model_path: str):
    print(f"Loading model from: {model_path}")
    tokenizer = MBart50TokenizerFast.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    tokenizer.src_lang = "ar_AR"
    tokenizer.tgt_lang = "ar_AR"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    print(f"Model loaded on {device}")
    return tokenizer, model, device


def translate(gloss: str, tokenizer, model, device: str) -> str:
    inputs = tokenizer(gloss, return_tensors="pt").to(device)
    forced_bos_token_id = tokenizer.lang_code_to_id["ar_AR"]
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_length=64,
            num_beams=5,
            early_stopping=True,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="ArSL Gloss → Arabic Text")
    parser.add_argument(
        "--gloss",
        type=str,
        required=True,
        help="Arabic Sign Language gloss sequence to translate",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=HF_REPO_ID,
        help=f"HuggingFace repo ID or local folder path (default: {HF_REPO_ID})",
    )
    args = parser.parse_args()

    tokenizer, model, device = load_model(args.model_path)
    result = translate(args.gloss, tokenizer, model, device)

    print(f"\nGloss  : {args.gloss}")
    print(f"Arabic : {result}")


if __name__ == "__main__":
    main()