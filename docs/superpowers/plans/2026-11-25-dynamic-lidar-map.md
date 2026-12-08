# Dynamic LiDAR voxel-map storage plan

**Goal:** Default configurable 100 m map radius; no temporal expiry or fixed total voxel-node ceiling, on both CPU and CUDA.

**Approved specification:** The user's current instruction explicitly sets 100 m, requests a YAML field and removes the 120-second and 120000-node limits. Implement inline in the existing dirty workspace, preserving unrelated work and outputs. No approval, commit or delegation is needed for this authorized change.

**Design:** Keep the existing flat hierarchical hash geometry. `map_radius_m` defaults to 100 and applies to scan selection, queries, insertion and spatial pruning. Remove age-based and memory-pressure expiry. Rename the former capacity setting to `voxel_initial_capacity` (default 4096), an initial allocation only; old `voxel_capacity`/`map_max_age_s` keys no longer control retention. Grow node/free-list buffers and rebuild hash indices before a batch could exhaust storage, preserving keys, samples, statistics and free entries. Full-table probing must not silently drop colliding keys. CUDA exports honor the requested point count rather than a fixed 240000-point staging limit. Physical allocation failures remain explicit exceptions.

## Tasks

- [x] Back up touched source/config files; add and run failing CPU/CUDA tests for growth, old-node retention, >120000 nodes, large exports, spatial pruning and 100 m YAML behavior.
- [x] Add shared host allocation-size checks, CPU/CUDA growth, spatial-only pruning and configurable radius; update active YAML, logs, VS header registration and documentation.
- [x] Build CPU and CUDA targets and default native app. Run all CTest targets, static checks and a short real Hilti LIO replay; inspect source changes and preserve verification receipts.

**Verification:** `results/dynamic_lidar_map_20261125/verification.json`; CPU ALL_BUILD and native Release builds succeeded, CTest 11/11 passed. CPU/CUDA retained 120001 nodes and in-range planes after 3601 seconds, spatial pruning/growth/collision/large exports passed. Native CUDA Hilti10 LIO replay accepted 80 states, grew beyond the initial 4096 allocation to 7720 nodes with dropped=0 and terminal_fault=0. Runtime logs confirmed radius=100, age expiry disabled and dynamic node storage. Scoped git diff --check passed; the task-only source diff is archived alongside receipts.

**Review focus:** Existing geometry must survive growth/rehash; no TTL path may remain; failed allocations must not leave dangling device pointers; radius boundaries remain spatial; exported final maps must not inherit a display staging ceiling. Neither initial pool size nor per-frame query/display budgets are total map limits.
