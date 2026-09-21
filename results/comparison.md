# Linear probe vs full fine-tuning vs LoRA on NEU-DET

DeiT-tiny (`facebook/deit-tiny-patch16-224`) adapted to 6 steel surface defect classes. After removing one exact duplicate, 1,799 images were split once, stratified 70/15/15 with seed 42: 1,259 train, 270 val, 270 test. Each strategy trained for 5 epochs on CPU with batch size 32 and AdamW. The learning rate was 2e-4 for full and LoRA, and 1e-2 for the probe because a head trained alone does not converge at 2e-4 in 5 epochs. Each model was scored once on the clean test set and once on each perturbed copy. Noise and darkening were applied to the [0, 1] pixels before normalization.

## Per-strategy results

### Linear probe (`probe`)

| Metric | Value | Drop (pts) | Relative degradation |
|---|---|---|---|
| Trainable / total parameters | 1,158 / 5,525,574 (0.02%) | — | — |
| Val accuracy, best / final | 99.63% / 99.63% | — | — |
| Training time (5 epochs, CPU) | 159.5 s | — | — |
| Peak memory | 600 MB | — | — |
| Test, clean | 100.00% | — | — |
| Test, Gaussian noise σ 0.05 | 96.30% | 3.70 | 3.7% |
| Test, Gaussian noise σ 0.1 | 76.30% | 23.70 | 23.7% |
| Test, Gaussian noise σ 0.2 | 70.00% | 30.00 | 30.0% |
| Test, brightness −25% | 99.26% | 0.74 | 0.7% |
| Test, brightness −50% | 98.15% | 1.85 | 1.8% |
| Test, brightness −75% | 85.19% | 14.81 | 14.8% |

### Full fine-tuning (`full`)

| Metric | Value | Drop (pts) | Relative degradation |
|---|---|---|---|
| Trainable / total parameters | 5,525,574 / 5,525,574 (100.00%) | — | — |
| Val accuracy, best / final | 100.00% / 98.89% | — | — |
| Training time (5 epochs, CPU) | 608.2 s | — | — |
| Peak memory | 1,567 MB | — | — |
| Test, clean | 98.89% | — | — |
| Test, Gaussian noise σ 0.05 | 97.41% | 1.48 | 1.5% |
| Test, Gaussian noise σ 0.1 | 84.07% | 14.81 | 15.0% |
| Test, Gaussian noise σ 0.2 | 61.11% | 37.78 | 38.2% |
| Test, brightness −25% | 98.52% | 0.37 | 0.4% |
| Test, brightness −50% | 91.48% | 7.41 | 7.5% |
| Test, brightness −75% | 55.56% | 43.33 | 43.8% |

### LoRA r=4 (`lora`)

| Metric | Value | Drop (pts) | Relative degradation |
|---|---|---|---|
| Trainable / total parameters | 38,022 / 5,563,596 (0.68%) | — | — |
| Val accuracy, best / final | 100.00% / 100.00% | — | — |
| Training time (5 epochs, CPU) | 673.0 s | — | — |
| Peak memory | 1,406 MB | — | — |
| Test, clean | 98.89% | — | — |
| Test, Gaussian noise σ 0.05 | 98.15% | 0.74 | 0.8% |
| Test, Gaussian noise σ 0.1 | 90.74% | 8.15 | 8.2% |
| Test, Gaussian noise σ 0.2 | 65.19% | 33.70 | 34.1% |
| Test, brightness −25% | 99.63% | −0.74 | −0.8% |
| Test, brightness −50% | 98.15% | 0.74 | 0.8% |
| Test, brightness −75% | 79.63% | 19.26 | 19.5% |

**Notes**

- **Sources:** the parameter, validation, time and memory rows come from `metrics.csv`; the test rows come from `robustness.csv`.
- **Terms:** drop is clean accuracy minus perturbed accuracy, in percentage points. Relative degradation is drop ÷ clean. A negative value means accuracy went up.
- **How big a difference matters:** one test image is worth 0.37 points, and this is one training seed and one noise draw. Treat differences under about 2 points as noise.
- **Training times:** full and LoRA were trained back to back. The probe was trained in an earlier session when the same machine ran faster; full fine-tuning took 459.1 s in that session versus 608.2 s here. In that earlier session the probe (159.5 s) was about 2.9× faster than full fine-tuning (459.1 s) and LoRA (498.9 s).
- **Augmentation:** all three used the same random horizontal flip (probability 0.5). Full and LoRA saw exactly the same flips, drawn from a seeded generator; the probe's flips were drawn differently.

## Recommendation

For a drone inspection company with limited labeled data and edge hardware, deploy LoRA. Clean accuracy doesn't separate the three strategies: they are within 3 test images of each other (98.89–100%). What separates them is how they hold up on degraded images, and drone footage is often darker or noisier than a clean training set. With only 1,259 labeled training images, full fine-tuning updates all 5.5 M weights and turns out the most fragile. It loses 7.5% of its accuracy on images darkened by 50% and 43.8% at 75%, a collapse consistent with fitting the lighting of the training set; overcast days, shadowed structures and late-day flights are exactly where that would hurt. LoRA trains only 38,022 parameters and leaves the pretrained backbone untouched. It stays at 98.15% at 50% darker and is the most robust of the three to moderate sensor noise, losing 8.2% at σ = 0.1 against 15.0% for full fine-tuning and 23.7% for the probe. On edge hardware, running the models doesn't separate them: once the adapter is merged into the base weights, LoRA runs the same 5.5 M-parameter DeiT-tiny as the other two (inference speed was not measured here). Updates do separate them: a retrained LoRA adapter is 162 KB against 21 MB for a fully fine-tuned checkpoint. That makes new defect classes or site-specific adapters practical to push over a drone's limited data link, and several adapters can share one frozen backbone on the device. The linear probe is the fallback if retraining must happen on the constrained hardware itself: it trained about 2.9× faster than full fine-tuning, peaked at 600 MB against 1.4–1.6 GB, and scored best of the three under the harshest settings (70.0% at σ = 0.2 and 85.19% at 75% darker). However, its 76.30% at σ = 0.1 is a costly weakness at a noise level well short of extreme. LoRA saved neither training time nor much memory over full fine-tuning on this CPU; its advantages here are robustness and update size. Before committing, validate on real drone imagery, since NEU-DET shows hot-rolled steel strip, not aerial footage. Adding noise and brightness augmentation during training is the obvious next step for every strategy.
