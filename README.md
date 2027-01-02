This project is intended solely for research into AI systems for the Tatar language. It explores how AI models can process Tatar texts written in Cyrillic and Latin scripts and transliterate between them. 

# Tatar Cyrillic ↔ Zamanalif
[Train one ByT5 model for both directions](train_byt5_bidirectional.ipynb).

Install with `pip install -r requirements.txt` and run the notebook from the repository root.

After training, use `convert("Мин татарча сөйләшәм.", target="zamanalif")` or
`convert("Min tatarça söyläşäm.", target="cyrillic")` for inference examples.

The best checkpoint is saved in `byt5_bidirectional/best`.

Trained model: https://huggingface.co/yasalma/tt-byt5-bidirectional

## Original Cyrillic → Zamanalif notebook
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

Trained model: https://huggingface.co/yasalma/cyrillic2zamanalif

Demo: https://huggingface.co/spaces/yasalma/cyrillic2zamanalif

# Other experiments
- https://huggingface.co/yasalma/cyrillic2zamanalif_canine_ctc
- https://huggingface.co/yasalma/cyrillic2zamanalif_canine
