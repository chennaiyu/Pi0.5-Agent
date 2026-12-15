"""Client-Server inference runtime decoupling GPU VLA/VLM models from the robot brain."""

from .client import RemoteRuntimeClient, RemoteVLASkillAdapter
from .protocol import ModelMetadata, VLAActionRequest, VLAActionResponse
from .server import (
    LeRobotVLAPolicyBackend,
    RuntimeInferenceServer,
    StubVLAPolicyBackend,
    VLAPolicyBackend,
)

__all__ = [
    "LeRobotVLAPolicyBackend",
    "ModelMetadata",
    "RemoteRuntimeClient",
    "RemoteVLASkillAdapter",
    "RuntimeInferenceServer",
    "StubVLAPolicyBackend",
    "VLAActionRequest",
    "VLAActionResponse",
    "VLAPolicyBackend",
]
