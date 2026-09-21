"""DeiT-tiny backbone and the three adaptation strategies: probe, full, lora."""
from functools import lru_cache

import torch.nn as nn

CHECKPOINT = "facebook/deit-tiny-patch16-224"
NUM_LABELS = 6
STRATEGIES = ("probe", "full", "lora")
LORA_CONFIG = dict(r=4, lora_alpha=8, target_modules=["query", "value"],
                   lora_dropout=0.1, bias="none", modules_to_save=["classifier"])


@lru_cache(maxsize=1)
def get_image_stats() -> tuple[list, list]:
    """Return (image_mean, image_std) from AutoImageProcessor for CHECKPOINT."""
    from transformers import AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(CHECKPOINT, use_fast=True)
    return list(proc.image_mean), list(proc.image_std)


def load_backbone() -> nn.Module:
    """Load DeiT-tiny with a fresh 6-way head (ignore_mismatched_sizes=True)."""
    from transformers import AutoModelForImageClassification
    return AutoModelForImageClassification.from_pretrained(
        CHECKPOINT, num_labels=NUM_LABELS, ignore_mismatched_sizes=True)


def build_linear_probe_model() -> nn.Module:
    """Load the backbone and freeze everything except the classifier head."""
    model = load_backbone()
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("classifier.")
    return model


def build_full_finetune_model() -> nn.Module:
    """Load the backbone with every parameter trainable."""
    model = load_backbone()
    for p in model.parameters():
        p.requires_grad = True
    return model


def build_lora_model() -> nn.Module:
    """Wrap the backbone with a peft LoRA adapter on query/value; classifier trains in full."""
    from peft import LoraConfig, get_peft_model
    return get_peft_model(load_backbone(), LoraConfig(**LORA_CONFIG))


def build_model(strategy: str) -> nn.Module:
    """Return the model for 'probe', 'full', or 'lora'."""
    builders = {"probe": build_linear_probe_model,
                "full": build_full_finetune_model,
                "lora": build_lora_model}
    return builders[strategy]()


def count_params(model: nn.Module) -> tuple[int, int]:
    """Return (trainable, total) parameter counts."""
    params = list(model.parameters())
    return sum(p.numel() for p in params if p.requires_grad), sum(p.numel() for p in params)


if __name__ == "__main__":
    for s in STRATEGIES:
        trainable, total = count_params(build_model(s))
        print(f"{s:6s} trainable {trainable:>10,}  total {total:>10,}  ({100 * trainable / total:.2f}%)")
