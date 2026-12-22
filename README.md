# bart-headline-generation

News headline generator with BART and LoRA.

[Report](docs/report.pdf)

DAT410, Chalmers, 2025, with Elvina Fahlgren

## What This Does

- [notebooks](notebooks): Data exploration and original training run, with output.
- [src](src): Scripts for training, evaluation and generating a headline from one text.

## Build and Run

```bash
pip install -r requirements.txt
```

Download [News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset) and set `data.dataset_path` in `configs/default.json`.

Train:
```bash
python -m src.train --config configs/default.json
```

Evaluate:
```bash
python -m src.evaluate \
  --config configs/default.json \
  --adapter-path checkpoints/bart-lora-headline/final
```

Generate:
```bash
python -m src.infer \
  --config configs/default.json \
  --adapter-path checkpoints/bart-lora-headline/final \
  --text "A short news article description goes here."
```
