"""Client-Server inference runtime decoupling heavy GPU models from the robot brain."""

from .async_executor import AsyncChunkExecutor, AsyncExecutionReport, PhysicsSafetyFilter
from .client import RemoteRuntimeClient
from .closed_loop import (
    ClosedLoopEpisodeResult,
    DualSystemClosedLoopController,
    RecoveryOutcome,
)
from .dashboard import TelemetryStore, render_dashboard_html
from .protocol import (
    ModelMetadata,
    RecoveryDistillRequest,
    ResidualFeedbackRequest,
    VLAActionRequest,
    VLAActionResponse,
)
from .residual_adapter import RecoveryDemo, ResidualActionAdapter, encode_context_text
from .server import (
    LeRobotVLAPolicyBackend,
    RuntimeInferenceServer,
    StubVLAPolicyBackend,
    VLAPolicyBackend,
)
from .visual_drift import (
    DINOv2VisualEncoder,
    SpatialPatchVisualEncoder,
    VisualDriftEstimator,
    VisualFeatureEncoder,
)

__all__ = [
    "AsyncChunkExecutor",
    "AsyncExecutionReport",
    "ClosedLoopEpisodeResult",
    "DINOv2VisualEncoder",
    "DualSystemClosedLoopController",
    "LeRobotVLAPolicyBackend",
    "ModelMetadata",
    "PhysicsSafetyFilter",
    "RecoveryDemo",
    "RecoveryDistillRequest",
    "RecoveryOutcome",
    "RemoteRuntimeClient",
    "ResidualActionAdapter",
    "ResidualFeedbackRequest",
    "RuntimeInferenceServer",
    "SpatialPatchVisualEncoder",
    "StubVLAPolicyBackend",
    "TelemetryStore",
    "VLAActionRequest",
    "VLAActionResponse",
    "VLAPolicyBackend",
    "VisualDriftEstimator",
    "VisualFeatureEncoder",
    "encode_context_text",
    "render_dashboard_html",
]
