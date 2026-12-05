// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

// band_operators.cpp: the paragraphs "Connected components", "Partitioning" and "Sign propagation" of the comparison
// with OpenVDB (BENCHMARK_DESIGN.md, section 6). The input of all three is the narrow band that MeshToSDF (ball
// certification) makes of the mesh; both sides get the same voxels:
//   cc         ConnectedComponents                  against  openvdb::tools::extractActiveVoxelSegmentMasks
//   partition  ConnectedComponents + PartitionGrid  against  openvdb::tools::segmentActiveVoxels;
//              PartitionGrid alone has no counterpart and is timed against NanoVDB's PruneGrid once per label
//   sign       PropagateSign                        against  openvdb::tools::signedFloodFill
//
// usage: band_operators <mesh.obj> --voxel <size> --ops cc,partition,sign [--band 3] [--copies 1] [--runs 5]
//                       [--input <name for the log>] [--sweep <name for the log>] [--openvdb 1]
//   --ops      which of the three to run
//   --copies   copies of the mesh on a lattice, 2 * band + 4 voxels apart: n copies give n components
//
// Output: lines of the log on the standard output. The exit statuses are those of common.h. An OpenVDB call that
// takes more than 10 minutes is its own only measurement. Above a billion active voxels there are 3 timed runs at most.
#include "gpu.h"
#include "host_grid.h"

#include <openvdb/tools/LevelSetUtil.h>   // extractActiveVoxelSegmentMasks, segmentActiveVoxels
#include <openvdb/tools/SignedFloodFill.h>

using namespace bench;

namespace {

struct Case
{
    std::string input, sweep;
    double      voxelSize;
    int         copies, runs;
    uint64_t    activeVoxels;

    /// @brief The fields that name the case, at the start of every line.
    LogLine line(const std::string& operation) const
    {
        LogLine l;
        l.add("part", "comparison").add("op", operation).add("input", input).add("sweep", sweep).add("voxel_size", voxelSize)
         .add("copies", copies).add("active_voxels", activeVoxels);
        return l;
    }
    void times(const std::string& operation, const std::string& side, const std::vector<double>& ms, uint64_t peakBytes = 0) const
    {
        for (size_t run = 0; run < ms.size(); ++run) {
            LogLine l = line(operation);
            l.add("side", side).add("run", run + 1).add("runs", ms.size()).add("time_ms", ms[run], 3);
            if (peakBytes) l.add("peak_MiB", double(peakBytes) / (1 << 20), 1);
            l.print();
        }
    }
};

std::vector<uint64_t> largestFirst(std::vector<uint64_t> counts)
{
    std::sort(counts.rbegin(), counts.rend());
    return counts;
}

void connectedComponents(const Case& c, const Band& band, const IndexGridT& grid, bool withOpenVDB)
{
    const ConnectedComponentsRuns ours = runConnectedComponents(band, c.runs);
    c.times("ConnectedComponents", "nanovdb", ours.ms, ours.peakBytes);
    if (!withOpenVDB) return;

    const openvdb::MaskGrid::Ptr input = toMaskGrid(grid);
    std::vector<openvdb::BoolGrid::Ptr> masks;
    c.times("extractActiveVoxelSegmentMasks", "openvdb", timedCalls(c.runs, [&] {
        std::vector<openvdb::BoolGrid::Ptr> out;
        const auto start = Clock::now();
        openvdb::tools::extractActiveVoxelSegmentMasks(*input, out);
        const double ms = msSince(start);
        masks = std::move(out); // the grids of the call before are freed here, outside the time
        return ms;
    }, c.line("extractActiveVoxelSegmentMasks").add("side", "openvdb")));
    std::vector<uint64_t> theirs;
    for (const auto& mask : masks) theirs.push_back(mask->activeVoxelCount());
    c.line("ConnectedComponents").add("check", "against_extractActiveVoxelSegmentMasks").add("components_nanovdb", ours.componentVoxels.size())
     .add("components_openvdb", theirs.size()).add("same_voxels_per_component", int(ours.componentVoxels == largestFirst(theirs))).print();
}

void partition(const Case& c, const Band& band, const IndexGridT& grid, bool withOpenVDB)
{
    const PartitionRuns ours = runPartition(band, c.runs);
    c.times("ConnectedComponents+PartitionGrid", "nanovdb", ours.labelAndPartitionMs, ours.peakBytes);
    c.times("PartitionGrid", "nanovdb", ours.partitionMs);
    c.times("PruneGrid_per_label", "nanovdb", ours.pruneEachMs);
    c.line("PartitionGrid").add("check", "against_PruneGrid_per_label").add("labels", ours.gridVoxels.size())
     .add("byte_identical", int(ours.pruneMatchesPartition)).print();
    if (!withOpenVDB) return;

    const openvdb::MaskGrid::Ptr input = toMaskGrid(grid);
    std::vector<openvdb::MaskGrid::Ptr> segments;
    c.times("segmentActiveVoxels", "openvdb", timedCalls(c.runs, [&] {
        std::vector<openvdb::MaskGrid::Ptr> out;
        const auto start = Clock::now();
        openvdb::tools::segmentActiveVoxels(*input, out);
        const double ms = msSince(start);
        segments = std::move(out);
        return ms;
    }, c.line("segmentActiveVoxels").add("side", "openvdb")));
    std::vector<uint64_t> theirs;
    for (const auto& segment : segments) theirs.push_back(segment->activeVoxelCount());
    c.line("ConnectedComponents+PartitionGrid").add("check", "against_segmentActiveVoxels").add("grids_nanovdb", ours.gridVoxels.size())
     .add("grids_openvdb", theirs.size()).add("same_voxels_per_grid", int(ours.gridVoxels == largestFirst(theirs))).print();
}

void signPropagation(const Case& c, const Band& band, const IndexGridT& grid, bool withOpenVDB)
{
    const PropagateSignRuns ours = runPropagateSign(band, c.runs);
    c.times("PropagateSign", "nanovdb", ours.ms, ours.peakBytes);
    if (!withOpenVDB) return;

    const openvdb::FloatTree::Ptr input = toFloatTree(grid, band.sdf);
    openvdb::FloatTree::Ptr filled;
    c.times("signedFloodFill", "openvdb", timedCalls(c.runs, [&] {
        openvdb::FloatTree::Ptr tree(new openvdb::FloatTree(*input)); // a deep copy, outside the time: the fill is in place
        const auto start = Clock::now();
        openvdb::tools::signedFloodFill(*tree);
        const double ms = msSince(start);
        filled = std::move(tree);
        return ms;
    }, c.line("signedFloodFill").add("side", "openvdb")));

    // Where the two disagree on which inactive space is inside: the inactive voxels of the leaves, then the slots
    // without a child of the lower and of the upper nodes. The root level is not compared.
    auto bitOn = [](const std::vector<uint64_t>& words, size_t node, size_t wordsPerNode, uint32_t n) {
        return (words[node * wordsPerNode + (n >> 6)] >> (n & 63)) & 1;
    };
    openvdb::tree::ValueAccessor<const openvdb::FloatTree> accessor(*filled);
    auto inside = [&](const nanovdb::Coord& ijk) { return accessor.getValue(openvdb::Coord(ijk[0], ijk[1], ijk[2])) < 0; };
    const auto& tree = grid.tree();
    uint64_t slots[3] = {0, 0, 0}, differ[3] = {0, 0, 0};
    const auto* leaves = tree.getFirstLeaf();
    for (uint32_t l = 0; l < tree.nodeCount(0); ++l)
        for (uint32_t n = 0; n < 512; ++n)
            if (!leaves[l].isActive(n)) ++slots[0], differ[0] += inside(leaves[l].offsetToGlobalCoord(n)) != bitOn(ours.masks.leaf, l, 8, n);
    const auto* lowers = tree.getFirstLower();
    for (uint32_t l = 0; l < tree.nodeCount(1); ++l)
        for (uint32_t n = 0; n < 4096; ++n)
            if (!lowers[l].isChild(n)) ++slots[1], differ[1] += inside(lowers[l].offsetToGlobalCoord(n)) != bitOn(ours.masks.lower, l, 64, n);
    const auto* uppers = tree.getFirstUpper();
    for (uint32_t l = 0; l < tree.nodeCount(2); ++l)
        for (uint32_t n = 0; n < 32768; ++n)
            if (!uppers[l].isChild(n)) ++slots[2], differ[2] += inside(uppers[l].offsetToGlobalCoord(n)) != bitOn(ours.masks.upper, l, 512, n);
    c.line("PropagateSign").add("check", "against_signedFloodFill").add("inactive_leaf_voxels", slots[0]).add("differ", differ[0])
     .add("childless_lower_slots", slots[1]).add("differ_lower", differ[1]).add("childless_upper_slots", slots[2]).add("differ_upper", differ[2])
     .add("root_origins", ours.masks.rootOrigins).print();
}

} // namespace

int main(int argc, char** argv)
{
    return runProgram([&] {
    const Args args(argc, argv);
    const std::string ops = "," + args.get("ops", "") + ",";
    if (args.positional.empty() || args.get("voxel", "").empty() || ops == ",,") {
        std::printf("usage: band_operators <mesh.obj> --voxel <size> --ops cc,partition,sign [--band 3] [--copies 1] [--runs 5] [--input name] [--sweep name] [--openvdb 1]\n");
        return 1;
    }
    Case c;
    c.input = args.get("input", args.positional[0]), c.sweep = args.get("sweep", "point");
    c.voxelSize = args.number("voxel", 1.0), c.copies = int(args.number("copies", 1)), c.runs = int(args.number("runs", 5));
    const float bandWidth   = float(args.number("band", 3.0));
    const bool  withOpenVDB = args.number("openvdb", 1) != 0;

    Mesh mesh = readMesh(args.positional[0]);
    if (c.copies > 1) mesh = copiesOnLattice(mesh, c.copies, float((2 * bandWidth + 4) * c.voxelSize));
    const Band band = convertToBand(mesh, c.voxelSize, bandWidth);
    const nanovdb::HostBuffer buffer = alignedCopy(band.grid);
    const IndexGridT& grid = *asGrid(buffer);
    c.activeVoxels = grid.activeVoxelCount();
    if (c.activeVoxels > 1000000000ull) c.runs = std::min(c.runs, 3);
    std::printf("# gpu=\"%s\" %s mesh=%s triangles=%zu band_voxels=%llu\n", gpuDescription().c_str(), openvdbDescription().c_str(),
                args.positional[0].c_str(), mesh.triangles.size(), (unsigned long long)c.activeVoxels);

    if (withOpenVDB) openvdb::initialize();
    if (ops.find(",cc,") != std::string::npos) connectedComponents(c, band, grid, withOpenVDB);
    if (ops.find(",partition,") != std::string::npos) partition(c, band, grid, withOpenVDB);
    if (ops.find(",sign,") != std::string::npos) signPropagation(c, band, grid, withOpenVDB);
    return 0;
    });
}
