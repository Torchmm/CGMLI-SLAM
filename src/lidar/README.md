# Selected LiDAR map policies

The initial IMU state requires two consecutive stationary seconds. Afterwards the
map accumulates at least `bootstrap_static_duration_s: 0.5` seconds of complete,
stationary scans. Motion or incomplete coverage resets accumulation. Bootstrap
retains full clouds, uses one retired static reference, and does not expose a
matching map until enough valid planes are fitted.

For stationary recovery in LIO, `stationaryScans` compares two complete raw
intervals after the IMU startup check. It uses near-field patches from 1 to
12 m, with at most 24,000 samples per scan. At least 24 patches and 75% of
the reference planes must agree within 35 mm RMS. The linearized motion
must be observable and smaller than 15 mm and 0.0035 rad. This test only
vetoes a restart. Its estimated shift is never applied to the state.

For a retiring anchor the stored points use the factor's velocity, gravity
and bias corrections evaluated at the accepted state. The original motion
limits still reject corrections outside the linearized model. Updating the
point coordinates does not remove the fixed-map approximation.

## Retention and memory

The following keys belong under `lidar`. The values shown are defaults.

```yaml
lidar:
  map_radius_m: 100.0
  voxel_initial_capacity: 4096
  map_pool_budget_mib: 2048
```

`map_radius_m` limits accepted point range for matching and insertion. At each
update the map prunes stored roots by the 3D distance from their centre to
the current map-update position. All descendants share their root's fate.
There is no time-based expiry. Shortening the radius can change association
geometry as well as memory usage.

`map_pool_budget_mib` is a positive integer. It bounds storage for the nodes,
free list and two hash tables, including temporary allocations during growth.
CUDA stores nodes in 8192-node pages. Complete pages retain their addresses
during growth. Only a partial tail needs copying, and rehash reads keys from
the existing slots. The page table counts toward the budget. Admission keeps
the conservative old-plus-new limit, while the reported peak and the free
VRAM check credit reused pages. CPU storage is contiguous.
The initial pool must fit. CUDA also checks free device memory before reserving
a pool and leaves at least 256 MiB of headroom at that check. Input and display
buffers, deskew, the solver, driver allocations and other GPU users have
separate costs. Configure `point_ring_capacity` for the input point ring.

CPU and CUDA use the same admission policy. If a batch's worst-case node
demand exceeds the permitted capacity, the map reserves existing geometry
and new subtrees in shells from near to far, in units of one root voxel.
A shell that cannot retain its existing nodes is evicted with all farther
shells. Within a retained shell a new group must fit as a whole. The policy
stops before the next shell when less than about 10% capacity remains.
This conservative bound can skip groups even if the final fitted surface
would use fewer nodes. Tune against trajectory accuracy and plane support.

`Statistics` reports the current `capacity`, `poolBytes` and estimated
`peakPoolBytes`. Counters `pressureEvents`, `skippedGroups` and
`evictedNodes` track capacity pressure since the last clear. Ordinary radius
pruning is excluded. `dropped` indicates an unexpected insertion failure.
If allocation or insertion throws, stop processing that map. The cached
`LocalMap::size()` and `statistics()` remain safe to log after the writer
stops and reflect the last completed update.

`HashVoxelMapTest` exercises near-field replacement under a 256 KiB budget
and complete split subtrees under a 1 MiB budget on both supported backends.

## Plane association

Default plane requirements include at least six points, minimum eigenvalue at
most 0.0025 m², minimum/maximum eigenvalue ratio at most 0.25, and the existing
middle-eigenvalue, two-dimensional support and curvature checks. Association
also checks finite tangential support, range-adaptive search and normalized
innovation. These settings do not introduce reference-pose uncertainty into the
fixed map model.
