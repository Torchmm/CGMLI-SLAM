# Selected LiDAR map policies

The initial IMU state requires two consecutive stationary seconds. Afterwards the
map accumulates at least `bootstrap_static_duration_s: 0.5` seconds of complete,
stationary scans. Motion or incomplete coverage resets accumulation. Bootstrap
retains full clouds, uses one retired static reference, and does not expose a
matching map until enough valid planes are fitted.

`map_radius_m: 100.0` defines the three-dimensional spatial retention radius.
There is no age expiry or configured total-node limit. `voxel_initial_capacity`
is an initial allocation, not a maximum. CPU/CUDA storage grows and rehashes
before insertion; it remains bounded by available memory and integer limits.
The raw input point ring has its separate `point_ring_capacity` setting.

Default plane requirements include at least six points, minimum eigenvalue at
most 0.0025 m², minimum/maximum eigenvalue ratio at most 0.25, and the existing
middle-eigenvalue, two-dimensional support and curvature checks. Association
also checks finite tangential support, range-adaptive search and normalized
innovation. These settings do not introduce reference-pose uncertainty into the
fixed map model.
