# CST 620 Week 2 — Linear probe vs LoRA vs full fine-tuning on NEU-DET

DeiT-tiny (`facebook/deit-tiny-patch16-224`) adapted three ways to classify the 6 NEU-DET steel surface defect classes: a linear probe, full fine-tuning, and LoRA (r=4 on query/value). Each strategy is scored on a held-out test set, both clean and with Gaussian noise or darkening added. The write-up and deployment recommendation are in [results/comparison.md](results/comparison.md).

## Setup

- CPU only. Tested with Python 3.14, torch 2.14 (CPU), torchvision 0.29, transformers 4.57, peft 0.21, scikit-learn 1.8, pandas 3.0, matplotlib 3.11, psutil 7.2.
- Download NEU-DET from Kaggle (`kaustubhdikshit/neu-surface-defect-database`).
- Copy `data_path.example.txt` to `data_path.txt` and put your local `NEU-DET` folder path in it. `data_path.txt` is git-ignored.

## Run

```
python run.py    # make splits (once), train probe/full/lora each in its own subprocess
python eval.py   # score the test set once: clean, noise sigma 0.05/0.1/0.2, brightness -25/-50/-75%
```

`run.py` writes `results/metrics.csv`, `results/val_curves.png`, and the trained weights in `weights/`. `eval.py` writes `results/robustness.csv` and `results/degradation_curves.png`, and saves the LoRA adapter on its own to `weights/lora_adapter/`.

Two guards prevent accidental leakage. `splits/` is created once and never overwritten. `eval.py` reuses `results/robustness.csv` if it exists instead of scoring the test set again. Delete either one on purpose if you need to regenerate it.

## Files

| File | Role |
|---|---|
| `data.py` | Pools train and validation images, removes MD5 duplicates, makes a stratified 70/15/15 split, and builds the loaders |
| `models.py` | Builds DeiT-tiny and the probe, full and LoRA versions; counts parameters |
| `train.py` | Trains one strategy; logs validation accuracy, time and peak memory |
| `run.py` | Runs all strategies, prints the comparison table, plots validation curves |
| `eval.py` | Scores the test set clean and perturbed, plots degradation, saves the LoRA adapter |
