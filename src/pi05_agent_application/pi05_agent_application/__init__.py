"""Conformal runtime arbitration and ARX dynamics identification for frozen VLAs."""

from .arx_dynamics import ARXDynamicsObserver, DisturbanceEstimate
from .conformal_arbitrator import (
    ArbitrationDecision,
    ConformalArbitrator,
    DecisionCriticalScorer,
    ExpectedPostState,
    FailureAttribution,
    NonconformitySignal,
    RecoveryAction,
    compute_3d_residual,
    compute_proprio_residual,
)

__all__ = [
    "ARXDynamicsObserver",
    "ArbitrationDecision",
    "ConformalArbitrator",
    "DecisionCriticalScorer",
    "DisturbanceEstimate",
    "ExpectedPostState",
    "FailureAttribution",
    "NonconformitySignal",
    "RecoveryAction",
    "compute_3d_residual",
    "compute_proprio_residual",
]
