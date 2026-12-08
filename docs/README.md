# SpatialRT Documentation

SpatialRT renders photorealistic RGB-D for embodied AI without a graphics pipeline: one pure-CUDA operator, SplitSpace, draws every camera of thousands of worlds on one GPU.

## Getting started

- [Installation](installation.md): pip, CMake, Docker, clusters without `nvcc`
- [Quickstart](quickstart.md): your first batch of frames in Python

## User guide

- [Simulator Adapters](adapters.md): Isaac Lab and RoboLab, MuJoCo, Unreal Engine 5.8.2, AirSim, OpenFlyV2, and any other physics engine
- [Scene Capsules](scene_capsules.md): the capsule format, and baking from meshes or from Unreal Engine
- [SpatialWorld-Bench](spatialworld_bench.md): `WorldMutator` and the paired evaluation protocol

## Design

- [Architecture](architecture.md): how SplitSpace splits a frame, the four kernels, and the code layout

## More

- [Examples](../examples/README.md)
- [Contributing](../.github/CONTRIBUTING.md)
