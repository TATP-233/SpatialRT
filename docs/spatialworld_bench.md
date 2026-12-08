# SpatialWorld, WorldMutator & SpatialWorld-Bench

Alongside the pure-CUDA `SplitSpace` runtime engine, SpatialRT introduces a standardized protocol for **intervenable embodied evaluation**: testing whether embodied policies genuinely perceive and adapt to physical 3D world changes rather than memorizing static trajectories.

---

## 1. SpatialWorld Asset Hierarchy

**SpatialWorld** organizes continuous metric indoor-to-outdoor environments under a unified coordinate frame:
- **17,288** physics-ready furnished building interiors connected seamlessly to arterial city blocks and aerial urban canyons;
- **2.07M** interactive rigid and articulated objects (`doors`, `drawers`, `chairs`, `tables`, `YCB manipulation items`, `street barricades`) with watertight collision hulls and PBR materials;
- Exported as lightweight **Scene Capsules** (`6–95 MiB` per local zone) for non-RTX GPU cluster training, paired with optional live headless **UE 5.8.2** verification maps.

---

## 2. `WorldMutator`: Counterfactual Spatial Intervention & Deterministic Rollback

`spatialrt.WorldMutator` exposes a 4-primitive runtime intervention API with **84.5 ms** median live engine latency (and sub-millisecond pure-GPU capsule registry updates):

```python
from spatialrt import DynamicMeshRegistry, WorldMutator

mutator = WorldMutator()

# 1. Spawn physical obstacles along a previously memorized corridor or flight path
mutator.spawn_obstacle(kind="road_barrier", pos_m=(2.4, 0.0, 0.0), quat_wxyz=(1.0, 0.0, 0.0, 0.0))
mutator.spawn_obstacle(kind="crate", pos_m=(1.8, -0.6, 0.0))

# 2. Mutate door connectivity or furniture layout
mutator.set_door_state("building_04/door_main", mode="closed")
mutator.mutate_furniture("building_04", "building_04/Layout_Desk/2", pose={"p": [1.2, 0.5, 0.0]})

# 3. Compile spawned counterfactual geometry directly into DynamicMeshRegistry for SplitSpace CUDA rendering
dyn_reg = DynamicMeshRegistry()
obstacle_poses = mutator.register_into_dynamic_meshes(dyn_reg)

# 4. Deterministic rollback to canonical pre-episode world state (zero residual drift across 1,000 cycles)
mutator.rollback()
```

---

## 3. `SpatialWorld-Bench` Evaluation Protocol (3,600 Paired Episodes)

`SpatialWorld-Bench` evaluates embodied policies across **3,600 paired `(Nominal, Mutated)` episodes** spanning three task families:
1. **Articulated Tabletop & Mobile Manipulation** (object relocation, distractor injection, lighting/tabletop perturbation);
2. **Indoor Goal & Vision-Language Navigation** (corridor barricade injection, shortcut door closure requiring topological detour);
3. **3D Urban Aerial Navigation & VLN** (canyon obstacle injection, dynamic peer UAV occlusion, and held-out district generalization under the official `25.0 m` `OpenFlyV2` protocol).

### Primary Metrics
- **Nominal SR / SPL**: Success Rate and Success weighted by Path Length in the unmodified scene.
- **Post-Mutation SR / SPL ($\text{SR}_{\text{mut}}$)**: Success Rate when `WorldMutator` injects a physical obstruction or topological change along the nominal trajectory after `rollback()`.
- ** Sim-to-Engine Parity Gap ($|\Delta \text{SR}|$)**: Absolute success-rate discrepancy between pure-CUDA `SplitSpace` evaluation and closed-loop live `Unreal Engine 5.8.2` (`Nanite + Lumen + Chaos`) execution.
