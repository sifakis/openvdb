# Ball certification with a band wider than 3 voxels

**Status: agreed on 2026-11-30 and implemented in `tools/cuda/MeshToSDF.cuh` (`narrowToCertifiedBand()`,
`widenBand()`); not committed. The results of the tests are at the end.**

## The problem

`MeshToSDF` with `BarrierSigning::Ball` accepts a band half-width of at most 3 voxels, because `SignCertifier` does
(`MaxBandWidth`). The limit is one of the implementation, not of the method: a GPU block holds a leaf and a halo
around it in shared memory, and the pass that recomputes the interior distances reads neighbours up to twice the
band half-width away. At a half-width of 5 that halo no longer fits (it needs 9 voxels; 8 voxels is already 55 KB
against the 48 KB a block may use, and the widest the 27 neighbouring leaves cover).

Two examples need more: the mean curvature flow reads a band of 5 voxels, the city flood one of 6.

## The idea

Narrow gaps and thin walls are a matter of the voxels close to the surface. A voxel more than 3 voxels from the
surface lies in the middle of a region at least 6 voxels wide; nothing about its side is in doubt once the side of
the voxels next to the surface is known. So:

- ball certification runs, unchanged, on the voxels within 3 voxels of the surface;
- a voxel of the band beyond that takes the side of the region it lies in, and keeps its distance to the mesh.

"The side of the region it lies in" is exactly what `PropagateSign` computes for the space outside a band. No new
propagation is written, and `SignCertifier` is not touched.

## The algorithm

For a requested half-width W above 3 voxels, with `BarrierSigning::Ball`:

1. **Rasterize** the mesh with half-width W, as today: the wide grid and the unsigned distance of each of its
   voxels.
2. **Inner grid**: the voxels of the wide grid whose unsigned distance is at most 3 voxels (`PruneGrid`), with
   their distances copied over.
3. **Sign the inner grid** with the stages `MeshToSDF` has today, unchanged, at half-width 3: partition into
   components, ball certification of each (which recomputes the interior distances within 3 voxels), nesting rule.
4. **`PropagateSign`** on the signed inner grid: the invert masks, which give the side of every point outside it.
5. **Wide result**: for every voxel of the wide grid,
   - if it is a voxel of the inner grid: the signed distance of step 3;
   - otherwise: its unsigned distance, negated where the invert masks of step 4 mark the point as inside.

For W of at most 3 nothing changes: steps 2, 4 and 5 are skipped and the output is the one of today, bit for bit.

## Why the sign of step 5 is right

Take a voxel p of the wide grid that is not in the inner grid; its distance to the mesh is above 3 voxels. Its
open ball of that radius holds no surface. Any face neighbour q of p is at most one voxel away, well inside that
ball, so p and q are on the same side. Walking from p through voxels farther than 3 voxels from the mesh therefore
never changes side, and the walk ends at voxels of the inner grid, whose sign step 3 decided. That is the rule by
which `PropagateSign` signs an inactive region: by the active voxels that border it. Its precondition, one sign
along the border of each inactive region, is the one a caller of today's band of 3 already relies on.

## What the values are

| Voxel | Value |
|---|---|
| inner, certified outside | its exact distance to the mesh (as today) |
| inner, not certified | the negative distance that ball certification recomputes, at least -3 voxels (as today) |
| beyond 3 voxels, outside | its exact distance to the mesh |
| beyond 3 voxels, inside | minus its exact distance to the mesh |

At the seam an inner interior value stops at -3 voxels and the next voxel inward continues from just below it with
the distance to the mesh. The recomputed inner value can be deeper than the distance to the mesh (the certified
balls stay off the surface inside creases), so at the seam the value can step by the amount of that difference; it
does not change sign and stays monotone toward the inside.

## Costs

- Time: one `PruneGrid`, one `PropagateSign` and one pass over the wide grid more than a band of 3; and the
  rasterization of the wider band itself, which a heuristic conversion of that width pays as well.
- Peak memory: the wide grid and its distances stay allocated while the inner grid is signed.

## Points of the design (confirmed)

1. **Components are found on the inner grid** (half-width 3), not on the wide one. Two surfaces between 6 and 2W
   voxels apart are then separate components, as they are for a band of 3 today, and the sign of the wide band
   between them comes from the composed inner result.
2. **Interior voxels beyond 3 voxels take minus the distance to the mesh**, not a distance recomputed from the
   certified balls.
3. **No new option**: `setNarrowBandWidth(W)` with W above 3 and `BarrierSigning::Ball` takes this path; today it
   throws.
4. **The inner grid is pruned from the wide rasterization**, not rasterized a second time. At its rim it can differ
   by single voxels from the grid a direct conversion at half-width 3 gives; inside it the two agree.

## Tests

1. Half-width 3 and below: output bit-identical to today's on the meshes of the existing checks.
2. A sphere mesh at half-widths 5 and 6 against the analytic signed distance: sign and value of every voxel.
3. Closed meshes at half-width 6: against the heuristic conversion of the same width, the voxels where the signs
   differ, by distance to the surface (expected: only within about half a voxel of the surface, as at half-width 3).
4. The plate block with gaps of 2 voxels at half-width 5: every gap open.
5. `PropagateSign` accepts the wide result.

## Results of the tests (2026-11-30, RTX PRO 3000 laptop GPU)

Meshes: a sphere of radius 30 voxels (81,920 triangles), the armadillo and the bunny at 200 voxels across, and the
plate block of the cooler example (60 plates 1.25 voxels thick, gaps of 2 voxels, turned against the lattice).

| Test | Result |
|---|---|
| 1. Half-widths 2 and 3, against the header of before the change | grid bytes and distances identical on all four meshes (8 runs) |
| 2. Sphere at half-widths 5 and 6 against the analytic distance | beyond 3 voxels from the surface: no voxel with the wrong sign, values within 0.0021 voxel (the mesh is a polyhedron). Within 3 voxels as at half-width 3: 130 voxels with the wrong sign, all within 0.029 voxel of the surface; interior values within 0.068 voxel |
| 3. Against the heuristic at the same half-width (5 and 6) | the signs differ only at voxels within 0.55 voxel of the mesh, and at none beyond: sphere 130, armadillo 4,626, bunny 3,312, plate block 1,389,474 (the same counts at 5 and at 6) |
| 4. Half-width 5 against half-width 3, on the voxels both have | every value identical on all four meshes; no voxel of the half-width 3 result is missing from the wide one. On the plate block the wide band adds 686,512 voxels (474,285 outside, 212,227 inside) |
| 5. `PropagateSign` on the wide results | accepted in all 16 runs |

Before the change, half-width 5 with ball certification threw (`the band width must be between 3D and MaxBandWidth`).
The programs of these tests are scratch (`wide_ball_test.cu`, `analyze.py`), not in the repository.
