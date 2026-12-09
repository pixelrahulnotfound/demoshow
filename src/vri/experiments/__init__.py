"""Paired blinded hypothesis experiment comparing baseline vs reference-enabled demo specs."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vri.experiments.paired_eval import (
        BlindedPairResult,
        PairedExperimentReport,
        run_paired_hypothesis_experiment,
    )

__all__ = [
    "BlindedPairResult",
    "PairedExperimentReport",
    "run_paired_hypothesis_experiment",
]


def __getattr__(name: str):
    if name in __all__:
        from vri.experiments import paired_eval

        return getattr(paired_eval, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
