// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

// host_grid.h: a NanoVDB index grid that gpu.cu handed back as bytes, read on the host, the same voxels as OpenVDB
// trees, and the comparison of a NanoVDB level set with an OpenVDB one. Used by the drivers; needs NanoVDB's host
// headers and OpenVDB.
#pragma once

#include "gpu.h"

#include <nanovdb/HostBuffer.h>
#include <nanovdb/NanoVDB.h>

#include <openvdb/openvdb.h>
#include <openvdb/tools/SignedFloodFill.h>
#include <openvdb/tree/LeafManager.h>

#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>
#include <tbb/task_arena.h>

#include <cstring>
#include <vector>

namespace bench {

using IndexGridT = nanovdb::NanoGrid<nanovdb::ValueOnIndex>;

/// @brief The OpenVDB library, the threads TBB uses and the instruction set OpenVDB's headers were compiled for, for the log.
inline std::string openvdbDescription()
{
#if defined(OPENVDB_USE_AVX)
    const char* simd = "AVX";
#elif defined(OPENVDB_USE_SSE42)
    const char* simd = "SSE4.2";
#else
    const char* simd = "off";
#endif
    return "openvdb=" + std::string(openvdb::getLibraryAbiVersionString()) + " tbb_threads=" + std::to_string(tbb::this_task_arena::max_concurrency()) +
           " openvdb_simd=" + simd;
}

/// @brief A NanoVDB grid buffer must be aligned to 32 bytes, which a std::vector<char> does not promise: a copy that is.
inline nanovdb::HostBuffer alignedCopy(const std::vector<char>& bytes)
{
    nanovdb::HostBuffer buffer = nanovdb::HostBuffer::create(bytes.size());
    std::memcpy(buffer.data(), bytes.data(), bytes.size());
    return buffer;
}

inline const IndexGridT* asGrid(const nanovdb::HostBuffer& buffer) { return reinterpret_cast<const IndexGridT*>(buffer.data()); }

/// @brief The active voxels of @a grid as an OpenVDB topology-only grid: the same leaves with the same value masks.
/// @note A voxel of a leaf has the offset 64 x + 8 y + z in both libraries.
inline openvdb::MaskGrid::Ptr toMaskGrid(const IndexGridT& grid)
{
    using LeafT = openvdb::MaskTree::LeafNodeType;
    openvdb::MaskGrid::Ptr out = openvdb::MaskGrid::create();
    const auto* leaves = grid.tree().getFirstLeaf();
    for (uint32_t l = 0; l < grid.tree().nodeCount(0); ++l) {
        const nanovdb::Coord origin = leaves[l].origin();
        auto* leaf = new LeafT(openvdb::Coord(origin[0], origin[1], origin[2]), false, false);
        for (auto it = leaves[l].valueMask().beginOn(); it; ++it) leaf->setValueOn(*it);
        out->tree().addLeaf(leaf);
    }
    return out;
}

/// @brief The level set @a grid and @a values hold (slot 0 the background) as an OpenVDB float tree with the same
///        leaves: an active voxel has its value, and every inactive value is the positive background. This is a narrow
///        band before its sign is spread: openvdb::tools::signedFloodFill gives the inactive values their sign.
inline openvdb::FloatTree::Ptr toFloatTree(const IndexGridT& grid, const std::vector<float>& values)
{
    using LeafT = openvdb::FloatTree::LeafNodeType;
    const float background = values[0];
    openvdb::FloatTree::Ptr out(new openvdb::FloatTree(background));
    const auto* leaves = grid.tree().getFirstLeaf();
    for (uint32_t l = 0; l < grid.tree().nodeCount(0); ++l) {
        const nanovdb::Coord origin = leaves[l].origin();
        auto* leaf = new LeafT(openvdb::Coord(origin[0], origin[1], origin[2]), background, false);
        for (auto it = leaves[l].valueMask().beginOn(); it; ++it) leaf->setValueOn(*it, values[leaves[l].getValue(*it)]);
        out->addLeaf(leaf);
    }
    return out;
}

/// @brief The voxels of a band as a list.
inline VoxelList toVoxelList(const IndexGridT& grid, const std::vector<float>& values, double voxelSize)
{
    VoxelList list;
    list.voxelSize = voxelSize, list.background = values[0];
    list.coords.reserve(grid.activeVoxelCount()), list.values.reserve(grid.activeVoxelCount());
    const auto* leaves = grid.tree().getFirstLeaf();
    for (uint32_t l = 0; l < grid.tree().nodeCount(0); ++l)
        for (auto it = leaves[l].valueMask().beginOn(); it; ++it) {
            const nanovdb::Coord ijk = leaves[l].offsetToGlobalCoord(*it);
            list.coords.push_back({ijk[0], ijk[1], ijk[2]});
            list.values.push_back(values[leaves[l].getValue(*it)]);
        }
    return list;
}

/// @brief The list moved by a whole number of voxels, so that no value is resampled.
inline VoxelList moved(VoxelList list, int dx, int dy, int dz)
{
    for (auto& c : list.coords) c[0] += dx, c[1] += dy, c[2] += dz;
    return list;
}

/// @brief A voxel list as an OpenVDB level set: the voxels active with their values, and the inactive space signed
///        by openvdb::tools::signedFloodFill.
inline openvdb::FloatGrid::Ptr toLevelSetGrid(const VoxelList& list)
{
    openvdb::FloatGrid::Ptr grid = openvdb::FloatGrid::create(list.background);
    grid->setTransform(openvdb::math::Transform::createLinearTransform(list.voxelSize));
    grid->setGridClass(openvdb::GRID_LEVEL_SET);
    auto accessor = grid->getAccessor();
    for (size_t i = 0; i < list.coords.size(); ++i)
        accessor.setValue(openvdb::Coord(list.coords[i][0], list.coords[i][1], list.coords[i][2]), list.values[i]);
    openvdb::tools::signedFloodFill(grid->tree());
    return grid;
}

/// @brief The side of any lattice point, as a NanoVDB level set with its invert masks gives it.
/// @throw std::runtime_error for a point in no upper node: its side is in the root-level result, which is not read here.
inline bool isInside(const IndexGridT& grid, const std::vector<float>& values, const InvertMasks& masks, const nanovdb::Coord& ijk)
{
    using UpperT = nanovdb::NanoUpper<nanovdb::ValueOnIndex>;
    using LowerT = nanovdb::NanoLower<nanovdb::ValueOnIndex>;
    using LeafT  = nanovdb::NanoLeaf<nanovdb::ValueOnIndex>;
    auto bitOn = [](const std::vector<uint64_t>& words, size_t node, size_t wordsPerNode, uint32_t n) {
        return ((words[node * wordsPerNode + (n >> 6)] >> (n & 63)) & 1) != 0;
    };
    const auto&   tree = grid.tree();
    const UpperT* upper = tree.root().probeChild(ijk);
    if (!upper) throw std::runtime_error("isInside: a point outside every upper node");
    uint32_t n = UpperT::CoordToOffset(ijk);
    if (!upper->isChild(n)) return bitOn(masks.upper, size_t(upper - tree.getFirstUpper()), 512, n);
    const LowerT* lower = upper->getChild(n);
    n = LowerT::CoordToOffset(ijk);
    if (!lower->isChild(n)) return bitOn(masks.lower, size_t(lower - tree.getFirstLower()), 64, n);
    const LeafT* leaf = lower->getChild(n);
    n = LeafT::CoordToOffset(ijk);
    if (!leaf->isActive(n)) return bitOn(masks.leaf, size_t(leaf - tree.getFirstLeaf()), 8, n);
    return values[leaf->getValue(n)] < 0;
}

/// @brief How a NanoVDB level set agrees with an OpenVDB one.
struct LevelSetAgreement
{
    uint64_t both = 0, nanovdbOnly = 0, openvdbOnly = 0; // voxels active in both, and in one of the two only
    uint64_t nanovdbOnlyInBand = 0, openvdbOnlyInBand = 0; // of the latter two: the value is closer to zero than the background
    uint64_t valueDiffers = 0;      // of "both": the two floats are not the same
    uint64_t signDiffers = 0;       // of "both" and of "nanovdbOnly": one value is negative, the other is not
    double   largestDifference = 0; // of "both": |value - value| in voxels
    uint64_t inactive[3] = {0, 0, 0}, inactiveSignDiffers[3] = {0, 0, 0}; // with invert masks: the inactive voxels of
                                    // the NanoVDB leaves and the slots without a child of its lower and upper nodes,
                                    // and those of them that the two put on different sides

    void join(const LevelSetAgreement& o)
    {
        both += o.both, nanovdbOnly += o.nanovdbOnly, openvdbOnly += o.openvdbOnly, valueDiffers += o.valueDiffers, signDiffers += o.signDiffers;
        nanovdbOnlyInBand += o.nanovdbOnlyInBand, openvdbOnlyInBand += o.openvdbOnlyInBand;
        largestDifference = std::max(largestDifference, o.largestDifference);
        for (int i = 0; i < 3; ++i) inactive[i] += o.inactive[i], inactiveSignDiffers[i] += o.inactiveSignDiffers[i];
    }
};

/// @param masks the invert masks of the NanoVDB level set, or null to compare the active voxels only
inline LevelSetAgreement compare(const IndexGridT& grid, const std::vector<float>& values, const InvertMasks* masks, const openvdb::FloatGrid& theirs)
{
    const auto& tree = grid.tree();
    const float voxel = float(grid.voxelSize()[0]), background = values[0];
    auto bitOn = [](const std::vector<uint64_t>& words, size_t node, size_t wordsPerNode, uint32_t n) {
        return ((words[node * wordsPerNode + (n >> 6)] >> (n & 63)) & 1) != 0;
    };
    auto join = [](LevelSetAgreement x, const LevelSetAgreement& y) { x.join(y); return x; };
    using RangeT = tbb::blocked_range<uint32_t>;
    LevelSetAgreement a = tbb::parallel_reduce(RangeT(0, tree.nodeCount(0)), LevelSetAgreement(), [&](const RangeT& range, LevelSetAgreement sum) {
        auto accessor = theirs.getConstAccessor();
        const auto* leaves = tree.getFirstLeaf();
        for (uint32_t l = range.begin(); l != range.end(); ++l)
            for (uint32_t n = 0; n < 512; ++n) {
                const nanovdb::Coord ijk = leaves[l].offsetToGlobalCoord(n);
                float      value;
                const bool active = accessor.probeValue(openvdb::Coord(ijk[0], ijk[1], ijk[2]), value);
                if (leaves[l].isActive(n)) {
                    const float ours = values[leaves[l].getValue(n)];
                    ++(active ? sum.both : sum.nanovdbOnly);
                    if (!active) sum.nanovdbOnlyInBand += std::abs(ours) < background;
                    sum.signDiffers += (ours < 0) != (value < 0);
                    if (active) sum.valueDiffers += ours != value, sum.largestDifference = std::max(sum.largestDifference, double(std::abs(ours - value) / voxel));
                } else if (masks && !active) {
                    ++sum.inactive[0], sum.inactiveSignDiffers[0] += (value < 0) != bitOn(masks->leaf, l, 8, n);
                }
            }
        return sum;
    }, join);
    // The voxels that are active in the OpenVDB level set only.
    const openvdb::tree::LeafManager<const openvdb::FloatTree> theirLeaves(theirs.tree());
    using LeafRangeT = openvdb::tree::LeafManager<const openvdb::FloatTree>::LeafRange;
    a = join(a, tbb::parallel_reduce(theirLeaves.leafRange(), LevelSetAgreement(), [&](const LeafRangeT& range, LevelSetAgreement sum) {
        const auto accessor = grid.getAccessor();
        for (auto leaf = range.begin(); leaf; ++leaf)
            for (auto it = leaf->cbeginValueOn(); it; ++it) {
                const openvdb::Coord ijk = it.getCoord();
                if (!accessor.isActive(nanovdb::Coord(ijk[0], ijk[1], ijk[2]))) ++sum.openvdbOnly, sum.openvdbOnlyInBand += std::abs(*it) < background;
            }
        return sum;
    }, join));
    if (!masks) return a;
    auto accessor = theirs.getConstAccessor();
    auto inside = [&](const nanovdb::Coord& ijk) { return accessor.getValue(openvdb::Coord(ijk[0], ijk[1], ijk[2])) < 0; };
    const auto* lowers = tree.getFirstLower();
    for (uint32_t l = 0; l < tree.nodeCount(1); ++l)
        for (uint32_t n = 0; n < 4096; ++n)
            if (!lowers[l].isChild(n)) ++a.inactive[1], a.inactiveSignDiffers[1] += inside(lowers[l].offsetToGlobalCoord(n)) != bitOn(masks->lower, l, 64, n);
    const auto* uppers = tree.getFirstUpper();
    for (uint32_t l = 0; l < tree.nodeCount(2); ++l)
        for (uint32_t n = 0; n < 32768; ++n)
            if (!uppers[l].isChild(n)) ++a.inactive[2], a.inactiveSignDiffers[2] += inside(uppers[l].offsetToGlobalCoord(n)) != bitOn(masks->upper, l, 512, n);
    return a;
}

/// @brief The fields of an agreement, added to a line of the log.
inline LogLine& add(LogLine& line, const LevelSetAgreement& a, bool withMasks)
{
    line.add("active_in_both", a.both).add("active_in_nanovdb_only", a.nanovdbOnly).add("nanovdb_only_closer_than_background", a.nanovdbOnlyInBand)
        .add("active_in_openvdb_only", a.openvdbOnly).add("openvdb_only_closer_than_background", a.openvdbOnlyInBand)
        .add("values_differ", a.valueDiffers).add("largest_difference_voxels", a.largestDifference, 6).add("signs_differ", a.signDiffers);
    if (withMasks)
        line.add("inactive_leaf_voxels", a.inactive[0]).add("differ", a.inactiveSignDiffers[0]).add("childless_lower_slots", a.inactive[1])
            .add("differ_lower", a.inactiveSignDiffers[1]).add("childless_upper_slots", a.inactive[2]).add("differ_upper", a.inactiveSignDiffers[2]);
    return line;
}

} // namespace bench
