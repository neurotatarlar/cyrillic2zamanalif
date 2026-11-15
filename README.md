# Cyrillic to Zamanalif Converter

A notebook for converting individual Tatar words from Cyrillic to Zamanalif. An optional sentence provides context for words whose spelling depends on usage.

The model is fine-tuned from [google/byt5-small](https://huggingface.co/google/byt5-small). Trained weights are available on Hugging Face: **https://huggingface.co/yasalma/cyrillic2zamanalif**.

## Files

- `train_zamanalif_converter.ipynb` — data preparation, training, evaluation, and inference for ByT5;
- `train_zamanalif_char_experiment.ipynb` — character-level CANINE experiment and comparison with ByT5;
- `train_zamanalif_canine_ctc_experiment.ipynb` — CANINE + CTC experiment and standalone inference;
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
device = torch.device(
    "mps" if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available() else "cpu"
)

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


## CANINE experiment

The `train_zamanalif_char_experiment.ipynb` notebook fine-tunes [google/canine-c](https://huggingface.co/google/canine-c) for the same Cyrillic-to-Zamanalif task. It learns a Latin output segment for each Cyrillic character; a segment can be empty or contain multiple characters. When a sentence is available, the model uses it as context while converting only the selected word. Trained weights are available on Hugging Face: **https://huggingface.co/yasalma/cyrillic2zamanalif_canine**.


### Inference
```python
import torch
from transformers import AutoTokenizer, CanineForTokenClassification

MODEL_ID = "yasalma/cyrillic2zamanalif_canine"
device = torch.device(
    "mps" if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available() else "cpu"
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = CanineForTokenClassification.from_pretrained(MODEL_ID).to(device).eval()

def convert_canine(word: str, sentence: str = "") -> str:
    word = word.strip()
    if not word:
        raise ValueError("The source word is empty")
    text = word + ("\nконтекст: " + sentence.strip() if sentence.strip() else "")
    if len(word) + 2 > 256:
        raise ValueError("The source word exceeds the 256-character input limit")
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
    if inputs["input_ids"].shape[1] < len(word) + 2:
        raise ValueError("The source word was truncated")
    with torch.inference_mode():
        logits = model(**inputs).logits[0, 1:1 + len(word)]
    return "".join(model.config.id2label[i] for i in logits.argmax(-1).tolist())

print(convert_canine("акт", "Сүз бу акт турында бара."))
```


## CANINE + CTC experiment

`train_zamanalif_canine_ctc_experiment.ipynb` trains a second CANINE variant using CTC. It learns from complete Cyrillic-to-Zamanalif word pairs. Trained weights are available on Hugging Face: **https://huggingface.co/yasalma/cyrillic2zamanalif_canine_ctc**.