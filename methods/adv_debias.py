"""Optional adversarial baseline interfaces.

This module deliberately does not train a model without a valid task label,
case-disjoint split, and explicit architecture/training budget.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class AdversarialSpec:
    task_label: str
    tone_label: str
    group_key: str
    seed: int = 20261225
    epochs: int = 20
    learning_rate: float = 1e-4
    adversary_weight: float = 1.0


def validate_spec(spec: AdversarialSpec) -> None:
    for name in ("task_label", "tone_label", "group_key"):
        if not getattr(spec, name).strip():
            raise ValueError(f"{name} must be specified")
    if spec.epochs < 1 or spec.learning_rate <= 0 or spec.adversary_weight < 0:
        raise ValueError("Invalid training parameters")


def train(*args, **kwargs):
    raise NotImplementedError(
        "No task dataset or backbone is configured. Implement gradient reversal "
        "only after the eligible data audit and baseline training budget are fixed."
    )
