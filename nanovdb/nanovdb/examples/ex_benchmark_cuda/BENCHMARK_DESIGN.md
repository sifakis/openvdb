# Benchmark design

**Status: draft 41 (2026-12-05). The plan was carried out: every part ran on the benchmark machine on 2026-12-02 and
2026-12-03. The report is `BENCHMARK.md` and its raw log `results/2026-12-03_rtx5090.log`. Section 12 says what was
decided on the way, what the runs showed and what stays open.** This document says what the benchmark of the paper measures, how, and what makes each comparison
fair. The code follows it; a deviation is written here first.

## 1. What is measured

| Part | Question | Compared with | Paper |
|---|---|---|---|
| Examples (section 4) | How long does each example simulate, and on how many voxels? | nothing: a report of our own runs | the closing table of Applications |
| Ball certification (section 5) | Down to which gap width is the space between two thin plates signed correctly? | OpenVDB, both judged against the exact geometry | first subsection of the evaluation |
| Comparison with OpenVDB (section 6) | For each operator: how fast is it against the OpenVDB function that does the same work, and how do both grow with the size of the problem? | OpenVDB on the CPU; for CSG also our own baseline | second subsection, a paragraph per operator |
| Sensitivity to the input (section 7) | Which inputs make an operator gain or lose against its counterpart? | | put off, not in the first draft |

**Scope.** A comparison belongs here only where a contribution of this paper affects the result. Tools that this
work inherits (the unsigned rasterization `MeshToGrid`, `DilateGrid`, `PruneGrid`, `MergeGrids`) are not compared
on their own; they are measured only as parts of the operators that use them.

**Placement in the paper.** Everything is planned as if it went into the main text. What moves to the supplementary
material is decided later, when the page budget is applied; that choice changes no measurement.

## 2. Fairness rules

A comparison is fair when a reader who repeats it gets the same numbers, and when neither side was given less work,
a worse configuration or a more favourable way of counting. The rules:

1. **Same input.** Both sides get the same mesh or the same voxels: the same voxel size, the same narrow-band
   half-width (3 voxels, inside and outside, unless a row says otherwise), the same index space (voxel `(i, j, k)`
   centred at `(i, j, k) * voxelSize`), the same value precision (32-bit float).
2. **Same work.** The two timed regions produce the same result. Where one function does more than the other, the
   difference is removed (by an option of that function) or added to the other side, and the report says which.
3. **Checked results.** Every comparison verifies that the two results agree and reports how: identical, or the
   number and the place of the differences. A time without this check is not reported.
4. **Each side at its best ordinary configuration.** OpenVDB is built in Release mode from the same commit as the
   NanoVDB headers, uses TBB with all cores of the machine, and is called through the function its documentation
   gives for the task. Where OpenVDB offers a faster variant with a different contract, both variants are listed
   (CSG in place, which consumes its inputs, and CSG on copies). Options that change speed are written down.
5. **Same timing boundary.** On both sides the input is already in the operator's memory (GPU: on the device; CPU:
   in host memory) and the output stays there. Allocating outputs and scratch is inside the time on both sides;
   freeing the outputs is outside. Host-to-device transfer is written in the log but is not part of a comparison.
6. **No selection after the fact.** The inputs and the sizes are fixed in this document before the runs. Every case
   that was run is reported, including the ones where OpenVDB is faster.
7. **The hardware difference is stated, not hidden.** The comparison is one GPU against the CPU of the same
   machine. Both are named with their models, core count and memory, next to every table and plot. A speedup is a
   statement about these two devices.
8. **"No counterpart" is a valid answer.** Where OpenVDB has no function for the task, the report says so. A
   comparison against another NanoVDB path may be given instead and is labelled as such.
9. **Memory is device memory, with its definition.** The largest number of bytes in use in the CUDA memory pool
   during the operation (the pool's own high-water mark, reset before the operation), with the inputs included and
   stated. OpenVDB's host memory is not measured, and no memory comparison with OpenVDB is made.
10. **Numbers come from logs.** Every table and plot is produced by a script from the raw log of the run. No number
    is typed by hand. The log, the script and the commit are kept together.

## 3. Method common to all parts

**Machine.** One machine for everything: the workstation with the GeForce RTX 5090 (32,607 MiB, stock power limit
575 W), 24 CPU cores, 125 GB RAM, Ubuntu 24.04. NanoVDB runs on its GPU, OpenVDB on its CPU with all cores. The
exact CPU model, driver, CUDA, compiler, TBB and OpenVDB versions are read by the run script and written at the top
of the log. Numbers of other machines never share a table with these.

**Build.** One commit of this branch for both sides. NanoVDB code: `-O3 -DNDEBUG`, native architecture of the GPU.
OpenVDB: Release (`-O3 -DNDEBUG`), default options; `OPENVDB_SIMD` and the thread count are written in the log.
"Default" is the build a user gets with no option given (decided 2026-12-01): Release, Zstd and zlib on, no SIMD
option, and no memory allocator linked. OpenVDB's build links jemalloc or TBB malloc only into its own executables
and unit tests and leaves the choice to the programs that use the library; the benchmark's programs link none, so
both sides use the C library's malloc. On a laptop (16 threads, a trial) TBB malloc changed OpenVDB's large
operations by at most 3% and its short ones (CSG, segmentation) by up to 1.6 times, in both directions.

**Code.** Written anew for this folder, plain. Earlier benchmark programs are read for reference only. Every driver
takes its meshes, the voxel size and the band half-width as arguments; no input is compiled in.

**Timing.**
- Wall-clock time of the whole operation. GPU: the device is synchronized before the timer starts and after the
  operator returns. Debugging options that wait for the device between stages are off.
- GPU allocations use NanoVDB's default resource (`cudaMallocAsync` on the default pool), as a caller gets by
  default. Per-stage times use a build with timers; the total is always taken from a build without them.
- One warm-up run, then N timed runs; the report gives the median, and the log keeps every run. N = 5; N = 3 for
  cases above 1 billion active voxels. The spread (minimum and maximum) is in the report.
- Each case runs in its own process. No other process uses the GPU or loads the CPU; the script checks this before
  each case and records it.
- Before a timed GPU block the GPU is loaded for 2 s so that it is out of its idle state; an NVML sampler records
  power and temperature during every block. Before a timed CPU block the script waits until the CPU package is at
  or below a fixed temperature. A block that ran throttled is repeated and the repeat is recorded.
- As implemented (`scripts/run.py`, `src/common.h`): the unit that is watched and repeated is a case (one process).
  Idle means no other compute process on the GPU, GPU load of at most 5% and CPU load of at most 5% over one second;
  the script waits up to two minutes for it and records what it saw. Throttled means that the driver's counters show
  time under thermal slowdown or a power brake during the case, or that the CPU's package throttle time grew (the
  counter exists on Intel CPUs only); time at the GPU's power limit is recorded but does not count. A throttled case
  is repeated once and the first attempt stays in the log behind `#throttled`. The wait for the CPU temperature is
  per timed CPU block, inside the programs, for at most ten minutes; the limit is an argument of the run script.
- A case that is throttled in its repeat as well stands, and the report marks its times (decided 2026-12-01). The
  machine runs with its stock cooling and limits, as it does for anyone who repeats the run; when a load drives it
  to its thermal limit by itself, that is the machine's speed under this load, on either side. The repeat is kept
  because it removes the other cause, heat left by the case before. In the trial run of 2026-11-30, 3 of 103 cases
  were marked: 6, 25 and 10 ms under the CPU's package throttle in cases of 103, 369 and 490 s.

**Sweeps and their ends.** A sweep that runs "until it no longer fits" stops at the first step whose NanoVDB
conversion does not fit in device memory; the last step that fits is reported as the largest. OpenVDB is run at the
same steps. Where OpenVDB runs out of host memory or does not finish, the plot shows that step as such; it is not
left out. An OpenVDB call that takes more than 10 minutes is timed once instead of N times, and one that has not
finished after 1 hour is stopped and reported as not finished. A program ends with status 2 when a NanoVDB call does
not fit in device memory, 3 when an OpenVDB call was stopped after the hour, 4 when it ran out of host memory; the
run script writes each into the log. After OpenVDB failed at a step, the larger steps of that sweep run without
OpenVDB and the log says "not run" for them (open point, section 12).

**When a run looks wrong.** A case that fails, or a number that looks wrong, is reported with what was seen; the
plan of this document is not changed to get around it without a decision.

**Output.** One raw log per run (`results/raw_<date>_<gpu>.log`), one script that turns it into the tables and
plots of `BENCHMARK.md`, and a section "Reproducing" with the exact commands. Public meshes are fetched by a script
that checks their hashes.

**Log format.** Plain text that a person can read and a script can parse without guessing: one measurement per
line, as `name=value` fields separated by spaces, the fields in a fixed order, units in the field names. Lines
that start with `#` are comments and carry the machine, the versions and the commit.

```
# 2026-12-01 host=<name> gpu="GeForce RTX 5090" cpu="<model>, 24 cores" commit=<hash> openvdb=<version>
part=comparison op=MeshToSDF+PropagateSign input=hydra voxel_size=0.5 side=nanovdb mode=ball run=1 time_ms=... active_voxels=... peak_MiB=...
part=comparison op=meshToVolume input=hydra voxel_size=0.5 side=openvdb flags=no_renorm,no_isect_removal run=1 time_ms=...
part=comparison op=MeshToSDF+PropagateSign input=hydra voxel_size=0.5 check=sign_and_distance differing_voxels=... largest_difference_voxels=...
```

An example ends its run with one line of the same kind, which is all the report script reads of it:

```
part=examples example=city_flood steps=... sim_time_s=... per_step_ms=... active_voxels_start=... active_voxels_end=... active_voxels_max=... peak_MiB=... stage_ms="grid=... advect=... pressure=..."
```

## 4. Examples: the closing table of Applications

Every example is run again for this table, under the method of section 3; times of the runs that made the paper's
pictures are not reused. For each example:

| Reported | Definition |
|---|---|
| Computation time | **The simulation only**: the time steps (or, for a construction example, the construction call). Reading and preparing inputs, one-time setup, writing files and rendering are outside. The run for this table writes no files during the steps. |
| Breakdown | Time per stage of a step, as the example's driver names its stages (for instance: grid update, advection, pressure solve), and within it the time of `MeshToSDF` where a mesh is converted every step. |
| Size | Active voxels at the start and at the end (or the largest), and the share of the bounding box they fill. |
| Steps | Number of time steps or iterations, and the time per step. |
| Memory | Peak device memory. |
| Input | Triangle counts of the meshes, voxel size, band half-width. |

| Example | Folder on this branch | What the time covers |
|---|---|---|
| Mesh pile | `ex_mesh_to_sdf_pile_cuda` | `MeshToSDF` of the assembled scene |
| City flood | `ex_fluid_city_flood_cuda` | per step: level-set advection, band update, sign propagation, pressure solve |
| CSG: hydra | `ex_csg_nanovdb_cuda/hydra` | the whole sequence of its assembly: 17 conversions, 17 sign propagations, 8 intersections, 8 unions |
| Mean curvature flow of the hydra | `ex_mean_curvature_flow_cuda` | per step: curvature motion, volume correction, band update |
| Shrink wrapping | not on this branch yet | put off: the example is still being worked out with collaborators |
| CPU cooler | not on this branch yet | put off: its scene is not final |

There is no OpenVDB column: the examples are GPU programs with no CPU twin. Their operators are compared in
section 6.

The two armadillos of the CSG figure are not in the table (decided 2026-12-02): they are a figure that explains the
operations, not an example with a run of its own, and the figure stays as it is.

**How the method of section 3 applies to an example** (decided 2026-12-01):

- A simulation (city flood, mean curvature flow) runs once, from its first step to its last; the table has its total
  time and its time per step. One warm-up run and N repeats are for a call, not for a run of hours.
- A construction (mesh pile, the assembly of the hydra) has one warm-up run and
  N timed runs, as in section 3. The row of the mesh pile is read from the pile case of section 6.1, which is the
  same conversion with the same settings; the pile is not converted a second time for this table.
- The total comes from a run without timers between the stages; the times per stage come from a run of their own
  with the timers on. The city flood solver waits for the device at the end of every part of a step in any run, so
  its one run gives both.

**As implemented (2026-12-05; prototyped on 2026-12-02 in copies of the drivers and run on the benchmark machine before
it went into the repository's drivers):**

- The line that ends a run. A simulation prints the line of section 3. A construction prints
  `runs=`, `time_ms=` (the median), `time_min_ms=`, `time_max_ms=`, the active voxels and `peak_MiB=`.
- Peak device memory. Mean curvature flow, hydra: the high-water mark of the memory pool, as in section 6. City
  flood: the solver's own meter, which samples the device's free memory every 0.5 ms and counts what is in use above
  the level before the solver's state was made; the obstacle is not in it (the solver prints the obstacle's device
  memory on a line of its own when it loads it). The solver also allocates outside the pool, so the pool's mark
  would miss part of it.
- Mean curvature flow (`mean_curvature_flow.cu`): a last argument turns the stage times on. The stages are those of
  the driver: `curvature` (the motion and the volume correction, which are one call of `MeanCurvature.cuh` and are
  not separated), `sign_propagation` (the construction of the tracker on the moved values) and `track`. With one
  frame asked for, files are written before the first step and after the last only. `mesh_to_sdf_file.cu` takes the
  signing mode as a last argument.
- Hydra (`hydra.cu`): ball certification by default, `--heuristic` for the other. `--runs N` makes the hydra N + 1
  times from meshes already loaded and placed, with nothing downloaded or written, the first time not timed, before
  the pass that writes the files. The time of an assembly is the sum of its 17 conversions, 17 sign propagations and
  16 Boolean operations, each timed by itself with the device waited for; the host copy that turns a conversion's
  output into the operand of a Boolean operation is not in it, as in the example's numbers so far. So this row has
  no total "without timers": its total is the sum of its stages.
- City flood (`eulerian.cu`): the line is made from the solver's timers of the six parts of a step, each of which
  waits for the device; reports, frames and checkpoints are made between steps and are outside. `first_step=` is 1
  unless the process continued from a checkpoint; the row needs a run of one process. `WATER=<file>` writes the level
  set that the first step's band update takes, after the wall rule and before the tracker dilates it, and ends the
  run with that step: with the checkpoint at 50 s this gives the water of 6.1 without a file written inside a timed
  step. `gen_sdf.cu` takes the signing mode as a last argument. The band is dilated once before the wall rule
  (`bandGrow` = 1; it was 3), decided 2026-12-02.
- Not in the examples' programs: the 2 s of load before a timed block, the idle check and the throttle counters.
  They are the run script's: `scripts/run.py` runs the examples as its parts `ex_hydra`, `ex_flow` and `ex_flood`
  under the conditions of section 3 (`scripts/build_examples.sh` builds their programs); a construction's first run
  takes the place of the load. An example that runs for hours is not repeated when it ran throttled; the log says
  that it did. `ex_flow` runs the flow twice, without and with the stage times.
- A flood process that fails. The solver writes a state file every 5 simulated seconds between two steps (no file
  is written inside a step). If its process fails, `run.py` starts a new one from the newest state file, at most 6
  processes in all, and the log has a line for the process that failed. The report takes the line of the process
  that ended the run, so the table's row needs a run of one process; a run that was continued is not summed.

Seen in the laptop trials (no number of them is a result): the hydra at 220 voxels with the heuristic is byte for
byte the repository's earlier output; with ball certification its band has 1,646,341 voxels instead of 1,760,421
(the 114,080 missing ones are inside, at the clamp of the interior distance), and of the voxels in both, the sign
differs at 47,434 within 0.55 voxel of the surface, at 122 between 0.55 and 1 voxel and at 3 beyond. The models have
23 million triangles for 220 voxels, so this is far below the resolution of the paper's run; the comparison that
counts is the one at 1024 voxels on the benchmark machine. The water written at 2 s of a 1 m city flood went through
`level_set_operators --ops track`: 699,153 voxels, largest difference from OpenVDB 0.0030 voxel, no sign differs.

**Ball certification in the examples.** The paper says that every result uses ball certification, so the examples
that convert their meshes with the heuristic today are switched when they are rerun. Checked against the code on
2026-11-30:

| Example | Band at conversion | Ball certification |
|---|---|---|
| Mesh pile | 3 | already used |
| CSG: armadillos | 3 | not rerun: the figure stays as it is (2026-12-02) |
| Hydra | 3 | switched: ball certification is the default of `hydra.cu` (`--heuristic` for the other) |
| Mean curvature flow of the hydra | 5 | switched: its level set is made by `mesh_to_sdf_file ... ball`, through the wide band path (`../ex_mesh_to_sdf_cuda/WIDE_BAND_BALL_DESIGN.md`) |
| City flood | 6 | switched: `run_city.sh` calls `gen_sdf ... ball`, after the ground blocks' long triangles were cut (`build_city.py`) and the whole scene was checked at 0.25 m on the benchmark machine (section 12) |

The city flood was run and rendered with both modes and its two movies were put side by side (2026-12-03). The
hydra and its flow were run and rendered again with ball certification; their pictures were not compared one by
one with the earlier ones.

## 5. Ball certification: narrow gaps

What ball certification buys, measured against OpenVDB and an exact reference, not against our heuristic, which is
our own recent implementation and a weaker witness. What it costs is read in section 6, where the mesh conversion
is given with both of our signing modes, so that no measurement appears twice. After this subsection every result
of the paper uses ball certification; the one exception is the heuristic curve of the mesh conversion in section 6.

A block of thin parallel plates like the heat sink of the cooler example, defined by three numbers: plate
thickness, gap width, and the rotation of the block against the lattice. Because the block is defined by formulas,
whether a point lies inside a plate is known exactly; this exact answer, computed on the CPU from the formulas, is
the reference for both methods. This is the accuracy evaluation of the benchmark: it uses a shape whose ground
truth is not in question.

The block, as in the cooler example and as `src/narrow_gaps.cpp` builds it: 60 plates, 172 voxels high and 192
voxels long, stand on a base 12 voxels thick under a cover 8 voxels thick, so that every gap is a tunnel open at its
two ends only. Its surface is one closed mesh of 2,152 triangles. The block is turned about its centre and placed
a part of a voxel off the lattice (0.37, 0.61, 0.83).

- Compared: OpenVDB `meshToVolume` (flags as in section 6) and `MeshToSDF` with ball certification, from the same
  mesh of the block.
- Swept: gap widths of 4, 3.5, 3, 2.5, 2, 1.75, 1.5, 1.25 and 1 voxel; plate thickness 1.25 voxels (that of the
  cooler example); three rotations of the block against the lattice: none, the one of the cooler example (17, 3
  and 6 degrees about z, x and y), and one more that is not aligned with any lattice axis (17, 11 and 23 degrees,
  proposed). The gap of 1 voxel is there to show where the methods stop working, not as a case of use.
- **Sign error.** Only the sign is judged; distance values are not. Per case and method: the number and the share
  of lattice points with the wrong sign, separately for the points that lie in a gap (wrong when signed inside)
  and in a plate (wrong when signed outside), and whether every gap is connected to the outside. Shown as a plot
  of the wrongly signed share against the gap width, one curve per method and rotation, with the table behind it.
- As implemented: judged is every lattice point between the base and the cover, within the plates' length and the
  block's width, whether a method made it an active voxel or not (the sign of an inactive point is the side the
  method gives the inactive space). A gap counts as connected to the outside when a walk that starts outside the
  block and steps between face neighbours signed outside reaches a point of the gap within half a voxel of the
  middle of the tunnel's length. A walk that only enters the mouth of a gap does not count: with that weaker rule
  every gap counted as open for OpenVDB at a width of 2 voxels, where it signs 97.5% of the gap points inside.
- Every case is reported, including the widths where ball certification fails too.

A first look outside the protocol (2026-11-30, scratch, one block: plates 1.25 voxels thick, gaps of 2 voxels, one
rotation; the 7,515,824 voxels of a band of 3 voxels judged against the block's formulas):

| Method | Plate voxels signed outside | Gap voxels signed inside |
|---|---|---|
| `MeshToSDF`, ball certification | 0 of 2,476,734 | 114,026 of 3,896,728 (2.93%), all within 0.46 voxel of a plate |
| `MeshToSDF`, heuristic | 1,273,095 (51.40%) | 23,257 (0.60%) |
| OpenVDB `meshToLevelSet` | 5,966 (0.24%) | 3,820,383 (98.04%) |

So the three fail differently: OpenVDB closes the gaps, our heuristic loses half of the thin plates, and ball
certification errs only toward the solid and only next to a surface. The sign error of ball certification is not
zero and is reported as it is.

## 6. Comparison with OpenVDB

One subsection of the paper with a paragraph per operator. Each paragraph shows the operator and its OpenVDB
counterpart over a range of problem sizes, so that one plot answers both "which is faster" and "how do they grow".

### 6.1 Inputs and sweeps

**The mesh.** The surface of the finished hydra of the CSG example (our own model) as extracted at 220 voxels
across its body, made while that example still signed with the heuristic (`hydra ... --heuristic` gives it again):
856,596 triangles, in the voxel units of that extraction, so that a voxel size of 1 reproduces
that resolution: `MeshToSDF` gives the mesh 1,622,471 active voxels with a band of 3 (the band of the example's
own result, from which the surface was extracted, has 1,760,421; an earlier draft gave that number here). Every
sweep starts at the same point: one copy of the mesh as it is, voxel size 1.

| Sweep | What grows | Steps |
|---|---|---|
| Finer voxels | the active voxels (about double per step); triangles and surfaces fixed | voxel size 1, 0.707, 0.5, 0.354, 0.25, ... (the factor 1/sqrt(2) per step), until it no longer fits |
| More triangles | the triangles (4 times per step); voxels and surfaces fixed. Every triangle is split into four at its edge midpoints, which leaves the surface exactly as it was; the run checks that the voxels did not change | voxel size 1, 0 to 4 splits (table below) |
| More copies | n copies of the mesh on a lattice, apart by more than the band: triangles, voxels and surfaces all grow with n | voxel size 1, n = 1, 2, 4, 8, ..., until it no longer fits |

| Splits | Triangles | Triangles per active voxel |
|---|---|---|
| 0 | 856,596 | 0.53 |
| 1 | 3,426,384 | 2.1 |
| 2 | 13,705,536 | 8.4 |
| 3 | 54,822,144 | 34 |
| 4 | 219,288,576 | 135 |

For scale, the mesh pile has 0.07 triangles per active voxel; the sweep stops at 4 splits, well past what meshes in
use reach, rather than at the limit of memory. The sweep of copies is shown as the time per copy against n: flat
means the number of separate surfaces adds no cost of its own.

**The largest scene.** The mesh pile of `ex_mesh_to_sdf_pile_cuda` (eight bins shaped like the letters of SIGGRAPH
filled with 1,589 meshes: 104,428,862 triangles, 1,416,920,079 active voxels at 2048 voxels per unit) is one more
point of the mesh conversion, at its own size: the sweeps of the hydra do not reach a scene of this kind. It is
converted as in its example: nesting rule `Solid`, and moved by -7905 voxels along x for the conversion.

**The water.** The water's level set of the city flood at 50 s of the simulation (the time of the paper's picture),
as the solver hands it to `track()` after one step of advection.

### 6.2 The paragraphs

| Paragraph | NanoVDB (GPU) | OpenVDB (CPU) | Input and sweep | Agreement check |
|---|---|---|---|---|
| Mesh to SDF | `MeshToSDF` + `PropagateSign`, with ball certification and, as a second curve, with our heuristic | `tools::meshToVolume` with the flags of 6.3, and the default `tools::meshToLevelSet` as a second curve | the hydra: finer voxels, more triangles, more copies; and the mesh pile as one point | sign and distance per voxel; differences counted and located by distance to the surface |
| Connected components | `ConnectedComponents` | `tools::extractActiveVoxelSegmentMasks` | the bands of "finer voxels", as a topology-only grid on both sides | component count and voxels per component |
| Partitioning | `ConnectedComponents` + `PartitionGrid`; and `PartitionGrid` alone | `tools::segmentActiveVoxels`; for `PartitionGrid` alone there is no counterpart, so NanoVDB `PruneGrid` once per label, labelled as such | the bands of "more copies": n copies give n components and n labels | grids equal; byte-identical against `PruneGrid` |
| Sign propagation | `PropagateSign` | `tools::signedFloodFill` | the bands of "finer voxels"; OpenVDB gets a `FloatTree` with the same leaves and a positive background | sign of every inactive node and voxel |
| CSG | union, intersection, difference: bitwise (the version of this branch), and our baseline that merges the bands and reruns `PropagateSign` | `csgUnionCopy` and the like (copy), `csgUnion` and the like (in place) | two copies of the hydra, the second moved, over "finer voxels" (6.6) | value, sign and active state of every voxel, between all methods |
| Mean curvature step | one step of motion by mean curvature with volume preservation off, followed by `track()` | `tools::LevelSetFilter::meanCurvature` | the hydra with a band of 5 voxels, over "finer voxels" (6.5) | values of the band |
| Level-set tracking | `LevelSetTracker::track()`, and its three parts `dilate()`, `normalize()`, `prune()` | `tools::LevelSetTracker::track()`, `dilate()`, `normalize()`, `prune()` | the water, at its one size (6.4) | values of the band, voxel by voxel |

Reported per point and side: the time; for NanoVDB also the peak device memory and, for `MeshToSDF`, the time per
stage (rasterization, components, signing, composition). OpenVDB exposes no matching stages. Each paragraph is
shown as a plot over its sweep, one curve per method, the measured points marked, logarithmic axes; the paper's
text quotes numbers at one size, and the full tables are in the generated report (`BENCHMARK.md`).

### 6.3 Mesh to SDF: OpenVDB's settings and our two modes

`meshToLevelSet` is `meshToVolume` called with one band half-width for both sides and with no flags. With no flags
`meshToVolume` does three clean-up steps, each switched off by a flag that only `meshToVolume` takes.

| Step of OpenVDB | What it does | `MeshToSDF` | Main comparison |
|---|---|---|---|
| Renormalization | after the band is built, shifts the values, runs one first-order renormalization step over every active voxel and takes the minimum with the old values, to smooth bumps where parts of the mesh intersect or overlap | no such pass. With ball certification the interior voxels (only those) get new distances, each the distance to the boundary of the union of the certified balls; exterior values stay the exact distances. This is different work, and it stays inside our time | off. OpenVDB then does less than its default, so the setting cannot favour our side |
| Removal of intersecting voxels | where a piece of the mesh surface lies inside the solid (meshes that overlap), the voxels around that buried piece are deactivated, so the band follows only the outer surface | not done: the band around a buried piece stays, with negative values | off |
| Band trimming | for half-widths under 4 voxels, deactivates every active voxel whose value reached the band limit | no separate step; the rasterization activates the voxels near the triangles, and its code notes that some active voxels can be left with the band-limit value | on: it gives the band both sides aim for; the agreement check counts the voxels active on one side only |

The default `meshToLevelSet` (all three on) is timed as well and shown next to the main comparison. OpenVDB also
signs the inactive space, so the NanoVDB side is `MeshToSDF` + `PropagateSign`; `MeshToSDF` alone is in the log.

Our two signing modes are both shown here and only here. The heuristic has the same logic as OpenVDB's signing
with a narrower barrier (0.501 voxel against OpenVDB's 0.75) and is not changed to match OpenVDB: the benchmark
measures the tool as it is. These two curves are also where the cost of ball certification is read: for each mode
the total time, the time of the signing stage and the peak device memory. The cost is compared with our heuristic
because that is the alternative inside the same tool.

### 6.4 Level-set tracking: the same work on both sides

Both trackers do the same three things in `track()`: grow the band by one layer of face neighbours, renormalize,
and remove the voxels that reached the background. Both read a stencil tap outside the band as plus or minus the
background with the exact sign of that region: NanoVDB from the invert masks of `PropagateSign`, OpenVDB from the
signed values its tree stores for inactive voxels and tiles.

| | NanoVDB | OpenVDB | In the benchmark |
|---|---|---|---|
| Spatial scheme | fifth-order WENO only | fifth-order WENO by default, others selectable | fifth-order WENO on both |
| Time integration | second-order TVD Runge-Kutta only | first order by default; second and third selectable | second order on both |
| Renormalization steps per `track()` | 3 by default | 3 by default (the half-width) | 3 on both |
| Pseudo-time step | 0.9 / sqrt(3) voxel by default, settable (`setNormStep`) | 0.9 voxel for second order, fixed in the code | 0.9 voxel on both: OpenVDB runs unmodified and the NanoVDB tracker is given the same step |
| Sign of the inactive space after the band changed | recomputed by `PropagateSign` inside `dilate()` and `prune()` | carried by the stored values, no extra pass | NanoVDB's recomputation is inside its time |

As implemented: `track()` is timed on a tracker constructed before the timer starts, on both sides. The three parts
are timed in a second pass, one after the other. OpenVDB's first part is the call its `track()` makes
(`tools::dilateActiveValues` by one layer of face neighbours); its public `dilate()` does more (it raises the
background and renormalizes the new layer) and is not what `track()` runs.

The examples keep the tracker's own step; they are not compared with OpenVDB. The water has one size, so this
paragraph is a table, not a plot; how tracking grows with the size shows in the mean curvature step, which ends in
`track()`. There is no offset comparison: OpenVDB's `LevelSetFilter::offset` is a loop of "shift the values by at
most half a voxel, then `track()`", and the NanoVDB offset is the same shift followed by `track()`, so it would
measure `track()` again.

### 6.5 Mean curvature step

The NanoVDB step is example code (`ex_mean_curvature_flow_cuda/MeanCurvature.cuh`), with a switch for volume
preservation. With the switch off it is the update of OpenVDB's `LevelSetFilter::meanCurvature`, with the same time
step (one third of the squared voxel size), and both then call `track()`. Same work: volume preservation off, one
step, the same input band with a half-width of 5 voxels on both sides (the NanoVDB step needs 5), and `track()` set
as in 6.4. Volume preservation has no OpenVDB counterpart and appears only in the examples' table.

As implemented, the NanoVDB time covers what the example does per step: the curvature update, the construction of
a tracker on the moved values (which runs `PropagateSign`) and `track()`. The OpenVDB time is
`LevelSetFilter::meanCurvature()` on a filter constructed before the timer starts, as a caller keeps it between
steps. The difference goes against the NanoVDB side.

### 6.6 CSG

| Method | What it does | Inputs afterwards |
|---|---|---|
| NanoVDB, bitwise | builds the result band from the retained voxels and combines the two operands' inside and outside masks with bit operations at the leaf, lower and upper levels | intact |
| NanoVDB, `PropagateSign` baseline | merges the two bands, prunes the voxels outside the result band, reruns `PropagateSign` | intact |
| OpenVDB, copy | result in a new grid | intact |
| OpenVDB, in place | result in the first operand | consumed |

- The contract that matches the NanoVDB operations is "copy": the inputs stay valid. "In place" is shown next to it
  because it is what OpenVDB users often call, and it is the faster one in some cases.
- **OpenVDB's options.** The in-place functions take `prune` (on by default) and `pruneCancelledTiles` (off by
  default). `prune` replaces the nodes that the operation left without an active voxel by tiles; the NanoVDB
  result never holds such a node, by construction. `pruneCancelledTiles` removes the regions where the two inputs
  cancel exactly, which the NanoVDB difference does only with its own option, off by default as well. So OpenVDB
  runs with its defaults, the setting that leaves both results in the same state. The copy functions take no
  option.
- Inputs: two copies of the finished hydra, the second one moved along one axis by a quarter of the longest side of
  the hydra's bounding box, so that the two partly overlap. The same pair serves the three operations. The offset
  was looked at in a picture of the two solids and accepted (2026-11-30): at voxel size 1 it is 66 voxels along x
  and the intersection is 24.4% of one hydra.
- As implemented: the first operand is the band `MeshToSDF` (ball certification) makes of the mesh; the second is
  the same voxels moved by a whole number of voxels (the quarter of the longest side of the bounding box of the
  lattice points inside the solid, rounded), so that no value is resampled. OpenVDB gets the same two sets of
  voxels as level sets.
- The times of the two NanoVDB methods are split into their stages, so that the report shows where the bitwise
  version saves time.
- The whole assembly of the hydra (all its operations in a row) is a number of the example (section 4); it is not
  compared with OpenVDB.

An earlier comparison is in `ex_csg_nanovdb_cuda/openvdb_comparison/` (dragon and armadillo); it is read for
reference. Its meshes are not reused: the Stanford dragon's terms ask that no Boolean operations be applied to it.

## 7. Put off

Not part of the first draft of the evaluation (2026-11-30):

| Item | Note |
|---|---|
| Sensitivity to the input: for each operator, families of inputs along which its advantage grows, shrinks or turns into a loss | Planned families: `ConnectedComponents` on one tube along a space-filling curve and on a stack of thin plates; `PropagateSign` to be chosen after its code has been read. The families by number of components and of labels are already in section 6 (the sweep of copies) |
| The wide band of ball certification as an experiment | to show that certifying 3 voxels and signing the rest of the band with `PropagateSign` costs less than certifying the whole band. A certification of a wider band does not exist to compare with; measurable today are the cost of certification against the half-width up to 3 voxels and the cost of the added steps at half-widths 5 and 6 |
| Shrink wrapping and CPU cooler in the examples' table | see section 4 |

## 8. Layout of this folder

| Path | Content |
|---|---|
| `BENCHMARK_DESIGN.md` | this document |
| `BENCHMARK.md` | the report: tables and plots, written by the report script |
| `src/common.h` | meshes and the sweeps' ways to enlarge them, the command line, timing of the OpenVDB side, the log's lines, exit statuses |
| `src/gpu.h`, `src/gpu.cu` | the NanoVDB side of every program (compiled by nvcc) |
| `src/host_grid.h` | NanoVDB results read on the host, the same voxels as OpenVDB grids, the comparison of a NanoVDB level set with an OpenVDB one |
| `src/narrow_gaps.cpp` | section 5 |
| `src/mesh_to_sdf.cpp` | section 6, Mesh to SDF |
| `src/band_operators.cpp` | section 6, connected components, partitioning, sign propagation |
| `src/level_set_operators.cpp` | section 6, CSG, mean curvature step, level-set tracking |
| `scripts/build.sh` | builds the programs into `bin/` |
| `scripts/build_examples.sh` | builds the programs of the examples of section 4, each into the `bin/` of its own folder |
| `scripts/run.py` | runs every case in its own process under the conditions of section 3 and writes the raw log |
| `scripts/report.py` | writes `BENCHMARK.md` and the plots from a raw log |
| `results/` | the raw log of the paper's run, named by date and GPU, and the plots as PNG files (`results/plots/`; the PDF copies that `report.py` writes next to them are not versioned); `results/examples_work/` is where `run.py` lets the examples write (not versioned) |

## 9. Changes outside this folder (approved 2026-11-30 to 2026-12-02)

| Change | State |
|---|---|
| `LevelSetTracker::setNormStep()`: the pseudo-time step of `normalize()`, default unchanged | done; the default is the same float as before |
| `csgIntersectionPropagateSign`, `csgDifferencePropagateSign` next to `csgUnionPropagateSign` | done; `csg_union_baselines` shows each byte-identical to `csgIntersection` and `csgDifference` on its 7 sphere pairs |
| `MeshToSDF` with ball certification and a band wider than 3 voxels | done; design and tests in `../ex_mesh_to_sdf_cuda/WIDE_BAND_BALL_DESIGN.md` |
| One summary line from each example (the log format of section 3) | done: `hydra.cu`, `mean_curvature_flow.cu`, `eulerian.cu` (section 4); the mesh pile's row is read from the benchmark's own case |
| An option of the city flood solver that writes the water's level set at 50 s, as it enters the band update (approved 2026-12-01) | done: `WATER=<file>` of `eulerian.cu` (section 4); the input of level-set tracking (6.4) |
| An argument `verbose` of the six Boolean operations of `CSG.cuh`: with 1 the time of every stage is printed, the stream waited for after each (approved 2026-12-02) | done; the default 0 makes no timer. The benchmark calls each operation once more with it (6.6) |
| The signing mode as a last argument of `gen_sdf.cu` and `mesh_to_sdf_file.cu` (default: the heuristic, as before); ball certification as the default of `hydra.cu`; `run_city.sh` converts the city with ball certification | done (section 4) |
| The city flood solver dilates its band once before the wall rule, not three times (decided 2026-12-02) | done: the default of `bandGrow` in `eulerian.cu` |
| `MeanCurvature.cuh`: OpenVDB's guard against a vanishing gradient (decided 2026-12-01) | done (section 12) |
| `build_city.py`: the faces of the ground blocks cut into pieces of at most 16 m (decided 2026-12-01) | done (section 12) |

## 10. Considered and left out

| Candidate | Why it is left out |
|---|---|
| Round trips: a mesh converted to an SDF, its surface extracted as a mesh, converted again, and so on | Tried in scratch on 2026-11-30 (8 rounds, band 3, the same OpenVDB `volumeToMesh` after both): it does not favour ball certification. Hydra at 220 voxels: the lattice points inside grow by 1.54% over 8 rounds with `MeshToSDF` and by 0.24% with OpenVDB, where it levels off. Plate block with gaps of 2 voxels: OpenVDB closes the gaps in round 1; `MeshToSDF` keeps them open for two rounds and has closed them by round 6. It goes into the paper's limitations |
| Accuracy on general meshes against an exact reference | A ground truth for the sign exists only for a closed surface that does not intersect itself; for meshes with overlapping or open parts "inside" depends on a rule, so there is nothing to be exact against. Accuracy is measured in section 5, on a shape defined by formulas |
| Another GPU mesh-to-SDF implementation | The comparison is only fair against a method that also builds a narrow-band signed distance field on a sparse grid; a method on a dense grid does different work and cannot hold the mesh pile at all (its bounding box of 15,659 x 2,230 x 774 voxels has 27.0 billion cells). Other methods are discussed in the paper's related work |
| End-to-end time with transfers | The benchmark follows the convention of timing each operator per call with its input already in memory. The time to upload the mesh is still written in the log |
| The unsigned rasterization, `DilateGrid`, `PruneGrid`, `MergeGrids` on their own; a level-set offset | inherited tools (see the scope in section 1); the offset would measure `track()` again |

## 11. The paper: outline and what its text must say

Outline that this plan is written for (the paper's sections are the author's to decide; this is the working plan):

| Section | Subsection | Content | Section here |
|---|---|---|---|
| Applications | one per example | what the example shows of the contributions | |
| | closing table | the simulation time, voxels and steps of every example | 4 |
| Evaluation | Setup | the machine, and the rules of the comparison in a few sentences | 2, 3 |
| | Ball certification | narrow gaps, against OpenVDB and the exact geometry; its cost is pointed to in the next subsection. From here on every result uses ball certification | 5 |
| | Comparison with OpenVDB | a paragraph per operator, each over a range of sizes: Mesh to SDF (ball certification and heuristic; voxels, triangles, copies; the mesh pile). Connected components. Partitioning. Sign propagation. CSG. Mean curvature step. Level-set tracking | 6 |

What the text must say:

- Why the cost of ball certification is measured against our heuristic signing (the alternative inside the same
  tool) and its benefit against OpenVDB and an exact reference (our heuristic is our own recent implementation and
  a weaker witness).
- That ball certification recomputes the distances of the interior voxels and that this time is inside ours, and
  which OpenVDB flags the main comparison uses, with the default shown next to it.
- That the comparison is one GPU against the CPU of the same machine, with both named.
- In the limitations: ball certification errs only toward the solid (a voxel next to the surface that it cannot
  certify counts as inside), so over repeated round trips of mesh to SDF to mesh the solid grows and narrow gaps
  close after a few rounds. One conversion, the use in every example, is not affected.
- In the section on ball certification: why a band of 3 voxels is where certification is run (the doubtful voxels
  are the ones near the surface, and the cost of certification grows with the band), and that the sign of a wider
  band comes from `PropagateSign`. This also supports the case for `PropagateSign` itself: it is what lets a
  result that is certified near the surface speak for all of space.


## 12. State after the runs (2026-12-05)

Everything of sections 4 to 6 is implemented and was run on the benchmark machine (GeForce RTX 5090; Core Ultra 9
285K, 24 threads; OpenVDB 14.0.0): 108 cases. `BENCHMARK.md` is the report, `results/2026-12-03_rtx5090.log` its raw
log. The log holds two runs of the same code: the run started on 2026-12-02 at 22:00 (the machine's time), without
its city flood, whose process ended with CUDA error 702 (a kernel launch that timed out) 1,487.9 s after its start,
at about step 1,900 (11 simulated seconds); and the run started on 2026-12-03 at 05:05 of the parts `ex_flood` and `track` alone, after the rule of section 4
for a flood process that fails had been added to `run.py`. That flood ran in one process. The log's header names the
commit before the code of the examples and of the benchmark was committed ("with uncommitted changes"): the code
that ran is the code of the commit that adds the log.

Conditions of the 108 cases: 5 were repeated because their first attempt ran throttled; 1 ran throttled in the
repeat as well and is marked in the report; none started on a machine that was not idle; the 8 that ended with a
status other than 0 are the ends of the sweeps, the step at which the NanoVDB side did not fit in device memory.
OpenVDB failed at no step.

The agreement checks, in short (the report has every number): the two NanoVDB forms of each Boolean operation are
byte-identical in all 27 cases; against OpenVDB every value and every sign of the Boolean operations is equal, in
place and as a copy (27 cases each); connected components, partitioning and sign propagation give what OpenVDB gives
in every case (10, 8 and 10); the mean curvature step is within 0.0037 to 0.0090 voxel of OpenVDB's at the eight
voxel sizes, with no sign difference; level-set tracking on the water is within 0.0026 voxel, with no sign
difference. Mesh to SDF against `meshToVolume`: the signs differ at voxels next to the surface, where the two
methods decide differently; the report counts them by distance from the surface.

How the open points of the earlier drafts were settled:

| Point | Settled |
|---|---|
| After OpenVDB fails at a step of a sweep | the larger steps run without OpenVDB (2026-12-02). It did not happen: OpenVDB finished every step that NanoVDB could hold |
| What counts as throttled | the rule of section 3; a case throttled in its repeat as well is marked in the report, not dropped (2026-12-01) |
| The CPU temperature limit before a timed CPU block | an argument of the run script; without it, the temperature at the start of the run plus 10 degrees (47 C in the run) |
| Stage times of CSG | timers in `CSG.cuh` (section 9), measured and in the report; whether the paper uses these numbers is not decided |
| The third rotation of the plate block (17, 11 and 23 degrees about z, x and y) | kept (2026-12-02) |
| The commit of a run | see above: the commit that adds the log holds the code that ran |

What the runs showed beyond the report's tables:

- **The city flood does not repeat exactly from run to run.** It ran twice on the benchmark machine with the same
  settings (ball certification, one dilation, 0.25 m, 80 simulated seconds): on 2026-12-02 for the movie and on
  2026-12-03 for the table. Both took 13,788 steps. Their reports agree up to step 29 and differ from step 50 on; at
  the end the water's volume is 125.399% of the start in the first run and 124.502% in the second, and the steps took
  16,555 s and 16,290 s. The cause was not examined. The earlier run of the example, with the heuristic and three
  dilations, took 13,787 steps and ended at 123.8% (its README describes this gain of volume): 1.6 and 0.7 points
  below the two runs here, which are 0.9 points apart.
- **The values inside the solids differ between the two signing modes**, not only the signs next to the surface.
  Ball certification computes every interior value again from the exterior voxels, up to 3 voxels deep; the
  heuristic keeps the distance to the nearest triangle, buried triangles included. Where the two differ, ball
  certification's value is the deeper one; the positive values are the same. The flood solver reads these values in
  its wall rule, so a flood with one mode is not the flood with the other, step for step.
- **CUDA error 702 in the flood.** It ended the first run's flood 25 minutes after its start, at about step 1,900 of
  13,788. The two runs named above and the example's earlier run went through without it on the same machine. The
  rule of section 4 lets a run go on from the newest state file; why the kernel was ended was not examined.

Still open:

- Whether the paper uses the stage times of CSG.
- The report does not sum a flood that was continued from a state file (section 4).
- The cause of the flood's differences from run to run, and of its gain of volume.
- Section 7, which is put off as before.

Found in the trial runs on the way, kept as the record of two decisions:

- **Mean curvature step, voxel size 0.5 (trial run of 2026-11-30): one voxel differs from OpenVDB by 0.61 voxel**, against 0.004 to 0.009 at
  the other voxel sizes. The cause is the guard against a vanishing gradient. Both sides leave a voxel unmoved when
  its squared gradient is below a tolerance: OpenVDB compares differences in world units, in double, with 1e-15;
  `MeanCurvature.cuh` compares differences in voxels, in float, with 1e-8. At the end of a slot one voxel wide the
  squared gradient is 9.1e-9 in voxels (2.3e-9 in world units): OpenVDB moves the voxel by 2/3 voxel, the example
  does not, and `track()` spreads the difference to 219 voxels. With the step alone the two differ at this one
  voxel of 10.9 million; `track()` alone, from the same input, differs by at most 0.007 voxel.
  Measured on a laptop GPU with a copy of `MeanCurvature.cuh` that has OpenVDB's guard (the squared gradient in
  voxels compared with 1e-15 / dx^2): the step alone then agrees with OpenVDB to 0.000002 voxel at the voxel sizes
  1, 0.707, 0.5 and 0.354, and step + `track()` to 0.0037 to 0.0089 voxel, 0.0071 at 0.5. What the two guards change
  in a flow: from the benchmark's input at 0.5, 2,000 steps with each guard differ by 0.34 voxel after 2 steps (38
  voxels above 0.01 voxel, of 4.3 million within 2 voxels of the surface), 0.024 after 7 steps, 0.0043 after 16 and
  0.00002 after 2,000; the hydra of the flow example at resolution 256, 15,500 volume-preserving steps, gives the
  same values in every frame with either guard. Decided 2026-12-01: `MeanCurvature.cuh` takes OpenVDB's guard (the
  squared gradient in voxels compared with `Tolerance<double>` / dx^2). With that header the laptop GPU gives the
  numbers above again: the step alone within 0.000002 voxel of OpenVDB, step + `track()` within 0.0037, 0.0052,
  0.0071 and 0.0089 voxel at the voxel sizes 1, 0.707, 0.5 and 0.354. The run on the benchmark machine has this header
  (the numbers above in this section).
- **City flood with ball certification: the ground block north of the river comes out as outside at a voxel size of
  0.5 m.** The scene's solids were converted with both signing modes at 1 m and at 0.5 m (band 6). At 1 m the signs
  differ at 41,834 of 49.0 million voxels, all within 0.55 voxel of the mesh, and the solver's solid (value below
  0.6 voxel) is the same set of voxels. At 0.5 m ball certification signs the band of the northern ground block (a
  closed surface) as outside: 64.2 million voxels are solid with the heuristic only. A band of 3 voxels gives the
  same, so the wide band path is not the cause.
  The cause (found 2026-12-01, on the laptop GPU): the distances next to the block's long triangles are too large by
  more than the certifier's tolerance. The block's top and bottom are triangles 2 m wide and up to 708 m long. Against
  the exact distance (double precision, over a sample of 57,672 voxels within 1 voxel of the mesh at 0.5 m), the
  distance of `MeshToGrid` is too large by up to 0.0058 voxel where the nearest triangle is 256 m or longer, and
  within 0.00024 voxel where it is shorter than 64 m. The certifier accepts two voxels as on one side when their
  distances sum to more than their spacing plus 0.001 voxel. At voxels (25, 41, 301) and (25, 40, 301), on the two
  sides of the block's top, the exact distances are 0.20000 and 0.80000 voxel, sum 1.0; the computed ones are
  0.20099 and 0.80025, sum 1.00124, so the certificate crosses the surface there and spreads through the band inside
  the block. A replay of the certifier's rule on the host gives the same leak at 0.5 m and none at 1 m. The
  heuristic is not affected: its barrier is 0.5 voxel wide.
  Check in the other direction: with every edge of the mesh split until none is longer than 16 m (156,791 triangles
  become 3,158,425), the distances are within 0.00024 voxel of exact over the same sample, ball certification does
  not leak at 0.5 m, the signs of the two modes differ at 120,380 voxels, all within 0.55 voxel of the mesh, and the
  solver's solid is the same set of voxels. Not tested: 0.25 m, the paper's voxel size, where the same error in
  meters is twice as large in voxels.
  Decided 2026-12-01: `build_city.py` cuts the faces of the ground blocks into pieces of at most 16 m (done; the
  scene's mesh goes from 156,791 to 331,815 triangles), and the city flood moves to ball certification once the
  whole scene is checked at 0.25 m on the benchmark machine. Checked on the laptop GPU with this change: at 1 m and
  at 0.5 m the two modes differ only within 0.55 voxel of the mesh (41,834 and 119,391 voxels) and the solver's
  solid is the same set of voxels; at 0.25 m, on the part of the scene east of x = 1200 m (333 million voxels), the
  same (93,451 voxels), while the mesh without the change leaks there (61.7 million voxels solid with the heuristic
  only). Other triangles longer than 64 m remain in the scene (4,978: the city's own faces, the basin, the bank
  walls); they did not leak in these checks.
  The whole scene at 0.25 m on the benchmark machine (2026-12-02; 331,815 triangles, band 6): both modes give the
  same 1,083,861,759 active voxels, the signs differ at 273,182 voxels, all within 0.55 voxel of the mesh, and the
  solver's solid is the same set of 719,398,904 voxels. The city flood uses ball certification since (section 4).
