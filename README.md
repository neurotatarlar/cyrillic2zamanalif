# Cyrillic to Zamanalif Converter

A notebook for converting individual Tatar words from Cyrillic to Zamanalif. An optional sentence provides context for words whose spelling depends on usage.

The model is fine-tuned from [google/byt5-small](https://huggingface.co/google/byt5-small). Trained weights are available on Hugging Face: **https://huggingface.co/yasalma/cyrillic2zamanalif**.

## Files

- `train_zamanalif_converter.ipynb` — data preparation, training, evaluation, and inference;
- `requirements.txt` — dependencies.

## Input and output

The model accepts a word:

```text
сүз: акт
```

It can also use a sentence as context:

```text
сүз: акт
контекст: Сүз бу акт турында бара.
```

The output is the converted **word**, not the entire sentence.

## Inference

```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_ID = "yasalma/cyrillic2zamanalif"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID).to(device).eval()

def convert(word: str, sentence: str = "") -> str:
    prompt = f"сүз: {word}"
    if sentence.strip():
        prompt += f"\nконтекст: {sentence.strip()}"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    ).to(device)

    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=64)

    return tokenizer.decode(ids[0], skip_special_tokens=True).strip()

print(convert("акт", "Сүз бу акт турында бара."))
```