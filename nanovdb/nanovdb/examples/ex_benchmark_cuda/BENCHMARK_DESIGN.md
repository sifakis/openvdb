# Benchmark design

**Status: draft 35 for review (rewritten on 2026-11-30 after the comparison and the scalability were merged). Nothing
in this folder is implemented yet.** This document says what the benchmark of the paper measures, how, and what
makes each comparison fair. Code is written only after this document is agreed, and follows it; a deviation is
written here first.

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

**Sweeps and their ends.** A sweep that runs "until it no longer fits" stops at the first step whose NanoVDB
conversion does not fit in device memory; the last step that fits is reported as the largest. OpenVDB is run at the
same steps. Where OpenVDB runs out of host memory or does not finish, the plot shows that step as such; it is not
left out. An OpenVDB call that takes more than 10 minutes is timed once instead of N times, and one that has not
finished after 1 hour is stopped and reported as not finished.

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
| CSG: armadillos, hydra | `ex_csg_nanovdb_cuda` | each Boolean operation; for the hydra the whole sequence of its assembly |
| Mean curvature flow of the hydra | `ex_mean_curvature_flow_cuda` | per step: curvature motion, volume correction, band update |
| Shrink wrapping | not on this branch yet | put off: the example is still being worked out with collaborators |
| CPU cooler | not on this branch yet | put off: its scene is not final |

There is no OpenVDB column: the examples are GPU programs with no CPU twin. Their operators are compared in
section 6.

**Ball certification in the examples.** The paper says that every result uses ball certification, so the examples
that convert their meshes with the heuristic today are switched when they are rerun. Checked against the code on
2026-11-30:

| Example | Band at conversion | Ball certification |
|---|---|---|
| Mesh pile | 3 | already used |
| CSG: armadillos | 3 | possible as is: the converter takes the mode as an argument |
| Hydra | 3 | possible: its converter needs the mode set |
| Mean curvature flow of the hydra | 5 | possible since the wide band path (`../ex_mesh_to_sdf_cuda/WIDE_BAND_BALL_DESIGN.md`) |
| City flood | 6 | the band is possible since the wide band path; open question: the city's surfaces are open sheets and shells, which have no interior for a certificate to leave uncertified |

Every example that is switched is run and rendered next to its heuristic run before its numbers are taken, and the
pictures are compared; the city flood first.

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

- Compared: OpenVDB `meshToVolume` (flags as in section 6) and `MeshToSDF` with ball certification, from the same
  mesh of the block.
- Swept: gap widths of 4, 3.5, 3, 2.5, 2, 1.75, 1.5, 1.25 and 1 voxel; plate thickness 1.25 voxels (that of the
  cooler example); three rotations of the block against the lattice: none, the one of the cooler example, and one
  more that is not aligned with any lattice axis. The gap of 1 voxel is there to show where the methods stop
  working, not as a case of use.
- **Sign error.** Only the sign is judged; distance values are not. Per case and method: the number and the share
  of lattice points with the wrong sign, separately for the points that lie in a gap (wrong when signed inside)
  and in a plate (wrong when signed outside), and whether every gap is connected to the outside. Shown as a plot
  of the wrongly signed share against the gap width, one curve per method and rotation, with the table behind it.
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
across its body: 856,596 triangles, in the voxel units of that extraction, so that a voxel size of 1 reproduces
that resolution (1,760,421 active voxels with a band of 3). Every sweep starts at the same point: one copy of the
mesh as it is, voxel size 1.

| Sweep | What grows | Steps |
|---|---|---|
| Finer voxels | the active voxels (about double per step); triangles and surfaces fixed | voxel size 1, 0.707, 0.5, 0.354, 0.25, ... (the factor 1/sqrt(2) per step), until it no longer fits |
| More triangles | the triangles (4 times per step); voxels and surfaces fixed. Every triangle is split into four at its edge midpoints, which leaves the surface exactly as it was; the run checks that the voxels did not change | voxel size 1, 0 to 4 splits (table below) |
| More copies | n copies of the mesh on a lattice, apart by more than the band: triangles, voxels and surfaces all grow with n | voxel size 1, n = 1, 2, 4, 8, ..., until it no longer fits |

| Splits | Triangles | Triangles per active voxel |
|---|---|---|
| 0 | 856,596 | 0.49 |
| 1 | 3,426,384 | 1.9 |
| 2 | 13,705,536 | 7.8 |
| 3 | 54,822,144 | 31 |
| 4 | 219,288,576 | 125 |

For scale, the mesh pile has 0.07 triangles per active voxel; the sweep stops at 4 splits, well past what meshes in
use reach, rather than at the limit of memory. The sweep of copies is shown as the time per copy against n: flat
means the number of separate surfaces adds no cost of its own.

**The largest scene.** The mesh pile of `ex_mesh_to_sdf_pile_cuda` (eight bins shaped like the letters of SIGGRAPH
filled with 1,589 meshes: 104,428,862 triangles, 1,416,920,079 active voxels at 2048 voxels per unit) is one more
point of the mesh conversion, at its own size: the sweeps of the hydra do not reach a scene of this kind.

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
  the hydra's bounding box, so that the two partly overlap. The same pair serves the three operations. The choice
  of the offset is to be looked at in a picture of the two solids before the runs.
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

## 8. Layout of this folder (proposed)

| Path | Content |
|---|---|
| `BENCHMARK_DESIGN.md` | this document |
| `BENCHMARK.md` | the report: tables and plots, written by the report script |
| `src/` | the drivers, and the OpenVDB-side programs |
| `scripts/` | build, download of the meshes, run, report |
| `results/` | raw logs, named by date and GPU |

## 9. Changes outside this folder (approved 2026-11-30)

| Change | State |
|---|---|
| `LevelSetTracker::setNormStep()`: the pseudo-time step of `normalize()`, default unchanged | done; the default is the same float as before |
| `csgIntersectionPropagateSign`, `csgDifferencePropagateSign` next to `csgUnionPropagateSign` | done; `csg_union_baselines` shows each byte-identical to `csgIntersection` and `csgDifference` on its 7 sphere pairs |
| `MeshToSDF` with ball certification and a band wider than 3 voxels | done; design and tests in `../ex_mesh_to_sdf_cuda/WIDE_BAND_BALL_DESIGN.md` |
| One summary line from each example (the log format of section 3) | to do together with the rerun of each example, so that an example is changed and checked once |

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
