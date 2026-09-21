from pi05_agent_core.domain import SearchCandidate


class Nav2NavigationAdapter:
    """ROS-free seam for a Nav2 Action client implementation."""

    def __init__(self, action_name: str = "/navigate_to_pose") -> None:
        self.action_name = action_name

    def navigate(self, candidate: SearchCandidate, timeout_s: float) -> bool:
        raise NotImplementedError("connect this adapter to nav2_msgs/action/NavigateToPose")
