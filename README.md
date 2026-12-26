# Cyrillic to Zamanalif Converter

A notebook for converting Tatar sentences from Cyrillic to Zamanalif.

The model is fine-tuned from [google/byt5-small](https://huggingface.co/google/byt5-small) on sentence pairs from [yasalma/tt-cyrillic-to-latin-zamanalif](https://huggingface.co/datasets/yasalma/tt-cyrillic-to-latin-zamanalif).

## Files

- `train_zamanalif_sentences.ipynb` — data preparation, training, evaluation, and inference for ByT5;
- `requirements.txt` — dependencies.

## Input and output

The model accepts a sentence:

```text
Мин татарча сөйләшәм.
```

The output is the entire sentence in Zamanalif:

```text
Min tatarça söyläşäm.
```

## Inference

The notebook loads the best checkpoint from `zamanalif_sentences/best` after training.

```python
print(convert("Мин татарча сөйләшәм."))
```
