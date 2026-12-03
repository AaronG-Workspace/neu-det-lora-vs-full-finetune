# neu-det-lora-vs-full-finetune

I took one small vision transformer (DeiT-tiny) and adapted it three ways to classify steel surface defects: a linear probe, full fine-tuning, and LoRA. I trained all three under matched conditions on a CPU, then tested each one on clean images and on noisy and darkened copies.

**Main result:** on clean test images the three methods are within 3 images of each other. On degraded images they are not. Full fine-tuning holds up worst on dark images. LoRA holds up best under moderate noise, and its retrained weights ship as a file about 140× smaller.

![Test accuracy under Gaussian noise and brightness reduction](results/degradation_curves.png)

## Results

All numbers come from a 270-image held-out test set that each model saw exactly once. One test image is worth 0.37 points.

**Accuracy**

| Strategy | Clean | Noise σ 0.1 | 50% darker | 75% darker |
|---|---|---|---|---|
| Linear probe | 100.00% | 76.30% | 98.15% | **85.19%** |
| Full fine-tuning | 98.89% | 84.07% | 91.48% | 55.56% |
| LoRA r=4 | 98.89% | **90.74%** | **98.15%** | 79.63% |

**Cost**

| Strategy | Trainable params | Train time (5 epochs, CPU) | Peak memory | Update size |
|---|---|---|---|---|
| Linear probe | 1,158 (0.02%) | 159.5 s* | 600 MB | n/a |
| Full fine-tuning | 5,525,574 (100%) | 608.2 s | 1,567 MB | ~21 MB checkpoint |
| LoRA r=4 | 38,022 (0.68%) | 673.0 s | 1,406 MB | ~160 KB adapter |

\*The probe was trained in an earlier session when the machine ran faster. Full fine-tuning took 459.1 s in that session, so the probe was about 2.9× faster than full fine-tuning.

**What I found**

- **Clean accuracy doesn't pick a winner.** All three land between 98.89% and 100%, which is a 3-image spread.
- **Full fine-tuning breaks on dark images.** It drops to 55.56% at 75% darker. LoRA keeps 79.63% and the probe keeps 85.19%. Updating all 5.5M weights on only 1,259 training images looks like it fit the lighting of the training set.
- **LoRA holds up best under moderate noise.** At σ 0.1 it loses 8.2% of its accuracy, compared with 15.0% for full fine-tuning and 23.7% for the probe.
- **LoRA didn't save time or much memory on CPU.** It was a bit slower than full fine-tuning and used about 10% less memory. Its real advantages here are robustness and update size.

**Recommendation:** for a drone inspection team with limited labeled data and edge hardware, I'd deploy LoRA. A new adapter is small enough to push over a weak data link, and several adapters can share one frozen backbone on the device. The full write-up is in [results/comparison.md](results/comparison.md).

## How it works

**Data.** NEU-DET has 1,800 grayscale images of hot-rolled steel strip across 6 defect classes: crazing, inclusion, patches, pitted surface, rolled-in scale, and scratches. I pooled the original train and validation folders, removed one exact duplicate found by MD5 hash (`patches_101.jpg` and `patches_105.jpg`), and split the remaining 1,799 images once. The split is stratified 70/15/15 with seed 42, which gives 1,259 train, 270 val, and 270 test.

**Model.** The backbone is `facebook/deit-tiny-patch16-224` from Hugging Face transformers, with a new 6-class head.

| Strategy | What trains |
|---|---|
| Linear probe | Only the classifier head. The backbone is frozen. |
| Full fine-tuning | Every parameter |
| LoRA | Rank-4 adapters on the query and value projections in all 12 blocks (alpha 8, dropout 0.1) plus the head, using `peft` |

**Matched conditions.** Full fine-tuning and LoRA share the same seed, 5 epochs, batch size 32, AdamW at lr 2e-4, and the exact same random horizontal flips from a seeded generator. The probe uses lr 1e-2 because a head trained alone doesn't converge at 2e-4 in 5 epochs. Each strategy trains in its own subprocess so peak memory is measured per strategy.

**Robustness test.** Gaussian noise (σ 0.05, 0.1, 0.2) and brightness cuts (25%, 50%, 75%) are applied to the [0, 1] pixels before normalization. The report gives accuracy, the drop in points, and relative degradation (drop divided by clean accuracy).

![Validation accuracy per epoch](results/val_curves.png)

## Keeping the test set clean

With a dataset this small, a little leakage would make every number meaningless. These guards are built into the code:

1. **No statistics from the data.** Normalization uses the checkpoint's own mean and std from `AutoImageProcessor`.
2. **Dedup before the split**, so a duplicate image can't end up in both train and test.
3. **Split once.** `splits/*.csv` is written one time, and `make_splits()` refuses to overwrite it.
4. **Training never opens `test.csv`.** Each model is simply the final epoch after a fixed 5 epochs, so nothing is picked based on test results.
5. **Test is scored once.** `eval.py` reuses `results/robustness.csv` if it exists instead of scoring again.

## Limitations

- One training seed and one noise draw. Differences under about 2 points shouldn't be read as real.
- Inference speed wasn't measured. Once the adapter is merged, LoRA runs the same 5.5M-parameter model as the other two.
- NEU-DET is close-up steel strip, not aerial footage. Any deployment would need validation on real drone images.
- Next steps would be noise and brightness augmentation during training, and repeating each run across several seeds.

## Reproduce it

**Setup**

1. CPU only. Tested with Python 3.14, torch 2.14 (CPU), torchvision 0.29, transformers 4.57, peft 0.21, scikit-learn 1.8, pandas 3.0, matplotlib 3.11, and psutil 7.2.
2. Download NEU-DET from Kaggle: `kaustubhdikshit/neu-surface-defect-database`.
3. Copy `data_path.example.txt` to `data_path.txt` and put your local `NEU-DET` folder path in it. `data_path.txt` is git-ignored.

**Run**

```
python run.py
python eval.py
```

`run.py` creates the splits if they're missing, trains the probe, full, and LoRA models, and writes `results/metrics.csv`, `results/val_curves.png`, and the weights in `weights/`. Use `python run.py --strategies lora` to retrain just one.

`eval.py` scores the test set (clean, then noise σ 0.05/0.1/0.2 and brightness −25/−50/−75%), writes `results/robustness.csv` and `results/degradation_curves.png`, and saves the LoRA adapter by itself to `weights/lora_adapter/`. It also checks that the base model plus the adapter reproduces the trained LoRA model.

To regenerate on purpose, delete `splits/` or `results/robustness.csv` first.

## Repo layout

| Path | Role |
|---|---|
| `data.py` | Pools images, removes MD5 duplicates, makes the stratified split, builds loaders and transforms |
| `models.py` | Builds DeiT-tiny and the probe, full, and LoRA versions, and counts parameters |
| `train.py` | Trains one strategy and logs val accuracy, time, and peak memory |
| `run.py` | Runs every strategy in its own subprocess, prints the comparison table, plots val curves |
| `eval.py` | Scores the test set clean and perturbed, plots degradation, saves the LoRA adapter |
| `splits/` | The frozen train/val/test split |
| `results/` | Metrics, robustness scores, per-epoch history, plots, and the full write-up |
| `weights/` | Trained checkpoints and the standalone LoRA adapter |
| `CLAUDE.md` | Project spec covering the experiment design and the leakage rules |

## Context

Built for CST 620 Computer Vision (Week 2) in the M.S. in Computer Science program at Concordia University Saint Paul. The code was written with Claude Code, working from the spec in `CLAUDE.md`.
