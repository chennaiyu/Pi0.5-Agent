# Launch placeholder

The ROS 2 launch package will be added after the exact ROS 2 distribution and vendor driver APIs are confirmed. Expected entry points:

- `bringup_sim.launch.py`: simulator, camera, Nav2 adapter, task manager.
- `bringup_real.launch.py`: camera and base adapters, task manager, diagnostics.

The core orchestrator is already ROS-independent and covered by tests.
