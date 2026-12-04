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

## 8. Tests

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

## 9. Open questions

- **Example.** `ex_refine_nanovdb_cuda` compares against a reference refined on the host with OpenVDB, and is
  unchanged. It could take the type as a command-line option, with a matching host reference.
- **Values.** Both types refine topology only. Carrying a value sidecar over (for example, copying each source value
  to its origin child, and leaving the other refined voxels to a later step) would be a separate operation.
- **Coarsening counterpart.** See section 7.
