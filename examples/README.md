# Examples

Run them from the repository root after `pip install -e .`.

| Script | What it shows |
| :--- | :--- |
| [`quickstart.py`](quickstart.py) | Bake a demo capsule, render RGB-D, query the 3D-ESDF, sweep throughput from 64 to 4,096 worlds. No assets needed. |
| [`simulators/mujoco_visual_rl.py`](simulators/mujoco_visual_rl.py) | Batched visual RL on MuJoCo, no OpenGL or EGL context. Uses the demo-only bridge in [`mujoco_demo.py`](mujoco_demo.py). Needs `pip install -e ".[mujoco]"`. |

```bash
python examples/quickstart.py
PYTHONPATH=. python examples/simulators/mujoco_visual_rl.py
```

Benchmarks live in [`benchmarks/`](../benchmarks).
