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
from .stac_detector import STACConsistencyDetector
from .tabletop_rua import (
    DeterministicTabletopRUAPolicy,
    OpenAIMultimodalVLMToolPolicy,
    TabletopRecoveryContext,
    TabletopRecoveryToolRegistry,
    TabletopRUAAgent,
    TabletopRUAPolicy,
    TabletopRUARunResult,
    TabletopToolCall,
    TabletopToolResult,
    normalize_tabletop_instruction,
)

__all__ = [
    "ARXDynamicsObserver",
    "ArbitrationDecision",
    "ConformalArbitrator",
    "DecisionCriticalScorer",
    "DeterministicTabletopRUAPolicy",
    "DisturbanceEstimate",
    "ExpectedPostState",
    "FailureAttribution",
    "NonconformitySignal",
    "OpenAIMultimodalVLMToolPolicy",
    "RecoveryAction",
    "STACConsistencyDetector",
    "TabletopRUAAgent",
    "TabletopRUAPolicy",
    "TabletopRUARunResult",
    "TabletopRecoveryContext",
    "TabletopRecoveryToolRegistry",
    "TabletopToolCall",
    "TabletopToolResult",
    "compute_3d_residual",
    "compute_proprio_residual",
    "normalize_tabletop_instruction",
]
