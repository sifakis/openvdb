# RefineGrid: refinement types

Status: implemented on branch `refine-grid-design` (based on `develop/nanovdb` at `1b010f05e`).

## 1. Current behavior

`tools::cuda::RefineGrid` refines the topology of a device `ValueOnIndex` grid by a factor of 2. Each active voxel
(i, j, k) of the source creates the 8 active voxels 2i, 2i + 1 by 2j, 2j + 1 by 2k, 2k + 1 of the refined grid.
Coordinates refine as 2n for either sign (`util::morphology::refineComponent`), so source voxel -1 creates refined
voxels -2 and -1. The refined grid has 8 times the source's active voxel count. Only topology is refined: the output
is a new index grid with its own value numbering, and value tiles are not supported.

## 2. New refinement type: the origin child

The new type creates only one of the 8 children: the child at offset (0, 0, 0) of each active voxel (i, j, k), the
voxel (2i, 2j, 2k).

- The refined grid has exactly the source's active voxel count, and every active voxel has even coordinates.
- Each 2x2x2 block of the refined grid holds at most one active voxel, at its lowest corner.
- The refined grid has the same nodes as with all children (section 5); its leaves are just sparser.

## 3. Naming

The refinement types are `tools::morphology::RefineType`:

```cpp
enum RefineType { REFINE_ALL_CHILDREN, REFINE_ORIGIN_CHILD };
```

`REFINE_ALL_CHILDREN` is the current behavior, and the default. "Children" is used in the tree's own sense: the 8
refined voxels of a source voxel, like the children of a node. "Origin" names which child, in the same sense as a
node's `origin()`: the child at offset (0, 0, 0).

Names considered and set aside:

- **Cell-centered / vertex-centered.** These presume area elements (cells) or nodes that a grid of voxels does not
  have. A voxel is a coordinate, nothing more, so the names would bring in an interpretation the operator does not
  make.
- **Injection.** Mathematically apt, since (i, j, k) to (2i, 2j, 2k) is an injective embedding of the source lattice
  into the refined one. But in multigrid, injection is the name of a restriction, the fine-to-coarse transfer that
  samples fine values at the points shared with the coarse grid: the opposite direction.
- **Single child / multiple children, duplication / no duplication.** These do not say which child is kept.

## 4. Interface

The type is chosen at run time with a setter, as `DilateGrid` chooses its neighbors with `setOperation`:

```cpp
nanovdb::tools::cuda::RefineGrid<nanovdb::ValueOnIndex> refiner(d_grid, stream);
refiner.setOperation(nanovdb::tools::morphology::REFINE_ORIGIN_CHILD); // default: REFINE_ALL_CHILDREN
auto handle = refiner.getHandle();
```

The enum lives next to `NearestNeighbors` in `util/MorphologyHelpers.h`. Nothing else in the interface changes, and
code that never calls `setOperation` gets the same output as before.

## 5. Which stages depend on the refinement type

`RefineGrid` runs the standard `TopologyBuilder` pipeline. Only one stage depends on the type:

| Stage | Depends on the type? | Why |
|---|---|---|
| `refineRoot` (host) | No | The refined box of each upper node ends at 2 max + 1 with all children, and at 2 max with the origin child. Root tiles have even edges, so both ends lie in the same tile, and the speculative root tiles are the same. |
| `refineInternalNodes` | No | A refined leaf exists for each source octant (4x4x4 voxels) with an active voxel. A voxel's origin child lies in the same refined leaf as all its children, so the same leaves, lower nodes and upper nodes exist. No refined leaf is ever empty: a non-empty octant always has an origin child. |
| node counting, allocation, upper and lower nodes | No | They follow from the masks above. |
| `refineLeafNodes` | **Yes** | It writes each refined leaf's value mask. |
| leaf offsets, bounding boxes, grid and tree data | No | They are derived from the final leaf masks. |

## 6. The leaf-mask kernel

`RefineLeafMasksFunctor` handles one source leaf per thread. For each of the up to 8 refined leaves of that source
leaf, it extracts the matching octant of the source mask (`>> (4*bk + 32*bj)` on words `4*bi`, ..., `4*bi + 3`), and
`refineMask` expands the octant into a full leaf mask.

In a `Mask<3>`, word x is one x-slice of the leaf, and its 64 bits are y * 8 + z. `refineMask` moves each source bit
to the even position 2x, 2y, 2z, and with all children it also copies the bit into the odd positions next to it:

- **z:** two masked shifts spread the 4 z bits of each row to the even bits, and `word |= word << 1` copies them
  into the odd bits.
- **y:** two masked shifts spread the 4 rows to the even rows, and `word |= word << 8` copies them into the odd rows.
- **x:** a descending loop sets word w from word w / 2, so the even words take the refined slices and the odd words
  copy them.

The origin child is the same expansion without the copies. The functor takes the type as a template parameter
(defaulting to `REFINE_ALL_CHILDREN`), and the three copies become conditional:

```cpp
if constexpr (allChildren) word |= (word << 1);   // z
if constexpr (allChildren) word |= (word << 8);   // y
mask.words()[w] = (allChildren || !(w & 1)) ? mask.words()[w>>1] : 0UL;   // x
```

`RefineGrid::refineLeafNodes` launches the functor specialized for the chosen type, as `DilateGrid` does for its
neighbor types.

## 7. Relation to CoarsenGrid

`CoarsenGrid` maps refined voxel f to source voxel floor(f / 2). Since floor(2c / 2) = floor((2c + 1) / 2) = c, it
restores the source from either refinement type.

On a general fine grid, `CoarsenGrid` keeps a coarse voxel when any voxel of its 2x2x2 block is active. The
counterpart of the origin child would keep a coarse voxel only when the block's origin voxel, at even coordinates, is
active. That is the topology of multigrid injection. It is not part of this change.

## 8. The 27-voxel neighborhood of the origin child

A further refinement of interest has each active voxel c = (i, j, k) create the 27 voxels 2c + d, for every d with
components in {-1, 0, 1}: the origin child (2i, 2j, 2k) and its 26 face, edge and vertex neighbors, that is,
2i - 1, 2i, 2i + 1 by 2j - 1, 2j, 2j + 1 by 2k - 1, 2k, 2k + 1.

This needs no new operator. It is a cascade of two existing ones:

```cpp
namespace morphology = nanovdb::tools::morphology;

nanovdb::tools::cuda::RefineGrid<nanovdb::ValueOnIndex> refiner(d_grid, stream);
refiner.setOperation(morphology::REFINE_ORIGIN_CHILD);
auto originHandle = refiner.getHandle();

nanovdb::tools::cuda::DilateGrid<nanovdb::ValueOnIndex> dilator(originHandle.deviceGrid<nanovdb::ValueOnIndex>(), stream);
dilator.setOperation(morphology::NN_FACE_EDGE_VERTEX);
auto handle = dilator.getHandle();
```

The origin-child refinement creates the voxel 2c for each active voxel c, and the 26-neighbor dilation adds the 26
neighbors of each voxel. Dilation of a union is the union of the dilations, so the cascade creates, for all active
voxels c together, exactly the union of their 27-voxel neighborhoods.

Properties of the result:

- **Overlaps.** Neighborhoods of adjacent source voxels share voxels: for neighbors c and c + 1 along an axis, the
  refined coordinate 2c + 1 = 2(c + 1) - 1 belongs to both. So 27 n voxels result only from n isolated source voxels;
  a full m x m x m block of source voxels gives a full block of (2m + 1)^3 refined voxels. Along each axis, a refined
  coordinate f is created by the source coordinate f / 2 when f is even, and by (f - 1) / 2 or (f + 1) / 2 when f is
  odd.
- **Containment.** The result contains the output of `REFINE_ALL_CHILDREN`, whose offsets 0, 1 are among -1, 0, 1.
- **Intermediate grid.** The cascade allocates the origin-child grid in between. It has the source's active voxel
  count, and the same nodes as `REFINE_ALL_CHILDREN` would create (section 5).

A third refinement type that produced this in one pass would change more than the leaf-mask kernel. The voxel
2c - 1 can lie outside the refined leaf of the octant that holds c: the refined box starts at 2 min - 1, which is odd
and can cross a root-tile edge; a refined leaf can exist with an empty source octant, next to a non-empty one in +x,
+y or +z; and a refined leaf's mask takes bits from up to 8 source octants in up to 8 source leaves. That is the
cross-leaf work `DilateGrid` already does, so the cascade is the intended implementation. A fused operator is only
worth considering if the cascade proves too slow in practice, and the cascade would serve as its test oracle.

## 9. Trilinear interpolation of sidecars

Status: design only.

### 9.1 Setting

The inputs are a coarse grid G with a sidecar u, indexed by the value indices of G, and the fine grid F built from G
by the cascade of section 8. The output is a sidecar v, indexed by the value indices of F, holding the trilinear
interpolation of u at every active voxel of F.

Coarse voxel c and fine voxel 2c are taken to be at the same location. Along each axis, a fine coordinate f is then
either on a coarse coordinate (f even) or halfway between two (f odd):

| f along an axis | coarse coordinates it interpolates from | weight of each |
|---|---|---|
| even | f / 2 | 1 |
| odd | (f - 1) / 2 and (f + 1) / 2 | 1/2 |

The coarse voxels that fine voxel f interpolates from are its *parents*: the products of these per-axis choices, with
the products of the per-axis weights. A fine voxel with k odd coordinates has 2^k parents, each of weight 2^-k: one
parent (a copy), or the average of 2, 4 or 8.

The parents of f are exactly the coarse voxels c whose 27-voxel neighborhood 2c + {-1, 0, 1}^3 contains f. So the
cascade of section 8 creates exactly the fine voxels that have an active parent:

- every active voxel of F has at least one active parent;
- a fine voxel with all coordinates even has a single parent, c = f / 2, and that parent is active, so those voxels
  are always plain copies of u.

Slot 0 of v (the background of F) takes slot 0 of u.

### 9.2 Inactive parents

A fine voxel near the edge of G can have inactive parents, which have no value in u. Reading such a parent through
`getValue` gives value index 0, slot 0 of u. The operator takes a policy for these parents:

- **`BACKGROUND`.** Use slot 0 of u as stored. With a background of 0, v is then a linear map of u, the transpose
  of full-weighting restriction (up to its factor 1/8).
- **`RENORMALIZE`.** Interpolate over the active parents only, with their weights divided by their sum, so that the
  weights still add up to 1. A constant field stays constant up to the edge of G.
- **`SIGNED_BACKGROUND`**, for signed distance fields with a narrow band. If every parent is active, interpolate as
  usual. Otherwise, if all active parents have the same sign s, each inactive parent takes the value s |u0|, where u0
  is slot 0 of u. This is the narrow-band convention, where off-band values are plus or minus the background, with
  the sign inferred from the active parents rather than stored. Two edge cases:
  - *Mixed signs.* If the active parents have both signs and some parent is inactive, the rule does not apply. On a
    well-formed band this does not happen when the background exceeds sqrt(3) coarse voxels: a sign change within
    the 2x2x2 parents puts every parent within sqrt(3) coarse voxels of the zero crossing, so every parent is
    active. Seeing it means the band is too thin or the data is not a distance field. The proposed fallback is
    `RENORMALIZE` for that voxel, which avoids choosing a sign and keeps the value between the active values. A
    debug-build count of fallbacks would flag such inputs.
  - *Zeros.* An active parent with value exactly 0 has no sign. Zeros are ignored when determining s; if every
    active parent is 0, the voxel is treated as the mixed case.

Where the coarse grid carries the invert masks of `PropagateSign`, the sign of each inactive parent is known exactly
rather than inferred. By the argument in the mixed-sign case, both agree on a well-formed band. A fourth policy could
take the masks as an optional input, with `SIGNED_BACKGROUND` used when they are absent.

`SIGNED_BACKGROUND` applies to signed scalar channels only. Other channels, such as `Vec3f`, use `BACKGROUND` or
`RENORMALIZE`.

### 9.3 Kernel

The interpolation is a gather: each fine voxel reads its parents and writes its own value once. It needs no atomics,
and with a fixed summation order its floating-point results are reproducible. The weights 1, 1/2, 1/4 and 1/8 are
exact in binary. A scatter, where each coarse value is added into its 27 fine voxels, would need atomics and would
not be reproducible.

A fine leaf with origin F0 (a multiple of 8) reads coarse coordinates F0 / 2, ..., F0 / 2 + 4 along each axis: a 5x5x5
block, which is the coarse octant (4x4x4) of the fine leaf plus one more layer in +x, +y and +z. Since F0 / 2 is a
multiple of 4, that layer lies in the next coarse leaf along an axis exactly when the octant is the upper half of its
coarse leaf there. So a fine leaf reads from 1 to 8 coarse leaves.

A natural kernel takes one block per fine leaf: it stages the 125 coarse value indices (0 for an inactive or absent
coarse voxel) and their values in shared memory, finding the coarse leaves by origin with `probeLeaf`, and then each
thread computes fine voxels from the staged block. `tools/cuda/VoxelBlockManager.cuh` should be checked as a basis
for the staging before designing it by hand.

### 9.4 The fine grid's map

`TopologyBuilder` copies the source's map unchanged (`TopologyBuilder.cuh`, "grid.mMap expected to have been copied
verbatim from input"), and so do `RefineGrid` and `DilateGrid`. The fine grid therefore has the coarse voxel size,
and its index 2c maps to twice the world position of coarse index c. The interpolation works in index space and does
not depend on the map, but a consumer that uses world positions needs a fine map that matches section 9.1: the coarse
map with the voxel size halved and the same origin. For `REFINE_ALL_CHILDREN`, whose children surround the coarse
voxel, the matching map would also be offset by a quarter of a coarse voxel. Whether refinement sets the map,
depending on its type, or leaves it to the caller is open.

### 9.5 Scope and open points

- **Value types.** `float` first; other channels follow from templating on the value type.
- **Restriction.** Full-weighting restriction from fine to coarse uses the same parent relation in reverse: coarse c
  takes the 27 fine voxels 2c + {-1, 0, 1}^3, with the product weights times 1/8, which add up to 1. Whether to
  design it alongside is open.
- **Checking the inputs.** Whether the operator checks that F is the cascade of G (for example, in debug builds), or
  assumes it.
- **Name.** "Trilinear interpolation" describes the operator; in multigrid terms it is prolongation. Candidates:
  `tools::cuda::InterpolateGrid`, `TrilinearProlongation`.

## 10. Tests

`TestNanoVDBCUDA.RefineGrid_OriginChild` refines one source with each type. The source has a full leaf at negative
coordinates, 4000 random voxels around the origin, and voxels whose refined children fall on either side of root-tile
boundaries. It checks that:

- the default output is byte-identical to `REFINE_ALL_CHILDREN`;
- each source voxel c creates all 8 children with `REFINE_ALL_CHILDREN`, and the voxel 2c with `REFINE_ORIGIN_CHILD`,
  and the voxel counts are 8 times and exactly the source's, so no other voxel is active;
- both types create the same nodes, with the same leaf origins in the same order;
- `CoarsenGrid` restores the source from either output (full checksums equal).

A mutation that copies the even x-slices into the odd ones for `REFINE_ORIGIN_CHILD` fails the voxel-count check.
The existing `RefineCoarsen_ValueOnIndex` and `TopologyBuilderBatch_ValueOnIndex` tests pass unchanged; the batch test
uses `RefineLeafMasksFunctor<BuildT>` directly, and the template default keeps it on all children.

## 11. Open questions

- **Example.** `ex_refine_nanovdb_cuda` compares against a reference refined on the host with OpenVDB, and is
  unchanged. It could take the type as a command-line option, with a matching host reference.
- **Values.** Both types refine topology only. Carrying a sidecar over is a separate operator; see section 9.
- **Coarsening counterpart.** See section 7.
