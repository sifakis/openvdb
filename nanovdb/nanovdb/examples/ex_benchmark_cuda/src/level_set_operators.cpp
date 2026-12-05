// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

// level_set_operators.cpp: the paragraphs "CSG", "Mean curvature step" and "Level-set tracking" of the comparison
// with OpenVDB (BENCHMARK_DESIGN.md, sections 6.4 to 6.6). The input is a narrow-band level set; both sides get the
// same voxels with the same values:
//   csg        union, intersection and difference of the level set and a copy of it moved by a quarter of its longest
//              side: NanoVDB bitwise (csgUnion, ...) and through PropagateSign (csgUnionPropagateSign, ...), against
//              OpenVDB on copies (csgUnionCopy, ...) and in place (csgUnion, ..., with its default options)
//   curvature  one step of motion by mean curvature without volume preservation, then track(): the step of
//              ex_mean_curvature_flow_cuda against openvdb::tools::LevelSetFilter::meanCurvature
//   track      LevelSetTracker::track() and its three parts against openvdb::tools::LevelSetTracker
// Both trackers run fifth-order WENO with second-order TVD Runge-Kutta; the NanoVDB tracker is given the pseudo-time
// step that OpenVDB's has in its code for that scheme (0.9 voxel).
//
// usage: level_set_operators <mesh.obj | voxels.band> --voxel <size> --ops csg|curvature|track [--band 3] [--runs 5]
//                            [--norm-step 0.9] [--norm-count 3] [--input <name for the log>] [--sweep <name for the log>]
//                            [--openvdb 1]
//   input        a mesh, converted by MeshToSDF with ball certification to a band of --band voxels on each side, or
//                a band file: a 64-bit voxel count, then per voxel three 32-bit index coordinates and a 32-bit float
//                value in world units; --band is then the background of the level set, in voxels
//   --ops        one or more of the three, separated by commas
//   --norm-step  the pseudo-time step of the NanoVDB tracker's normalize(), in voxels
//   --norm-count the pseudo-time steps per normalize(), on both sides
//
// What is inside a time:
//   csg        the operation. OpenVDB in place consumes its operands: they are deep copies made before the timer starts.
//              The time of each stage of the two NanoVDB forms comes from one more call of each, with the
//              operation's own timers, which wait for the device after every stage: not parts of the totals.
//   track      track() on a tracker constructed before the timer starts, on both sides. The three parts are timed in
//              a second pass, one after the other on a level set of their own; OpenVDB's first part is the call its
//              track() makes (tools::dilateActiveValues by one layer of face neighbours), not its public dilate(),
//              which also raises the background and renormalizes the new layer.
//   curvature  NanoVDB: the step, the construction of a tracker on the moved values, and track(), as the example does
//              a step. OpenVDB: LevelSetFilter::meanCurvature() on a filter constructed before the timer starts.
//
// Output: lines of the log on the standard output. The exit statuses are those of common.h. An OpenVDB call that
// takes more than 10 minutes is its own only measurement. Above a billion active voxels there are 3 timed runs at most.
#include "gpu.h"
#include "host_grid.h"

#include <openvdb/tools/Composite.h>
#include <openvdb/tools/LevelSetFilter.h>
#include <openvdb/tools/LevelSetTracker.h>
#include <openvdb/tools/Morphology.h>

using namespace bench;

namespace {

struct Case
{
    std::string input, sweep;
    double      voxelSize;
    float       band, normStep;
    int         runs, normCount;
    uint64_t    activeVoxels;

    /// @brief The fields that name the case, at the start of every line.
    LogLine line(const std::string& operation) const
    {
        LogLine l;
        l.add("part", "comparison").add("op", operation).add("input", input).add("sweep", sweep).add("voxel_size", voxelSize)
         .add("band", band).add("active_voxels", activeVoxels);
        return l;
    }
    void times(const std::string& operation, const std::string& side, const std::string& method, const std::vector<double>& ms,
               uint64_t peakBytes = 0) const
    {
        for (size_t run = 0; run < ms.size(); ++run) {
            LogLine l = line(operation);
            l.add("side", side).add("method", method).add("run", run + 1).add("runs", ms.size()).add("time_ms", ms[run], 3);
            if (peakBytes) l.add("peak_MiB", double(peakBytes) / (1 << 20), 1);
            l.print();
        }
    }
    void check(const std::string& operation, const std::string& against, const Band& ours, const InvertMasks* masks,
               const openvdb::FloatGrid& theirs) const
    {
        const nanovdb::HostBuffer buffer = alignedCopy(ours.grid);
        LogLine l = line(operation);
        l.add("check", against).add("active_voxels_nanovdb", asGrid(buffer)->activeVoxelCount()).add("active_voxels_openvdb", theirs.activeVoxelCount());
        add(l, compare(*asGrid(buffer), ours.sdf, masks, theirs), masks != nullptr).print();
    }
};

VoxelList readBandFile(const std::string& path, double voxelSize, float band)
{
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("cannot open " + path);
    uint64_t count = 0;
    if (std::fread(&count, sizeof(count), 1, file) != 1) throw std::runtime_error("cannot read " + path);
    VoxelList list;
    list.voxelSize = voxelSize, list.background = float(band * voxelSize);
    list.coords.resize(count), list.values.resize(count);
    for (uint64_t i = 0; i < count; ++i)
        if (std::fread(list.coords[i].data(), sizeof(int32_t), 3, file) != 3 || std::fread(&list.values[i], sizeof(float), 1, file) != 1)
            throw std::runtime_error(path + " ends before its last voxel");
    std::fclose(file);
    return list;
}

/// @brief The move of the second operand: a quarter of the longest side of the bounding box of the lattice points
///        inside the solid, rounded to a whole number of voxels, along that side.
std::array<int, 3> quarterOfLongestSide(const VoxelList& list)
{
    int low[3] = {INT32_MAX, INT32_MAX, INT32_MAX}, high[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
    for (size_t i = 0; i < list.coords.size(); ++i)
        if (list.values[i] < 0)
            for (int a = 0; a < 3; ++a) low[a] = std::min(low[a], list.coords[i][a]), high[a] = std::max(high[a], list.coords[i][a]);
    int longest = 0;
    for (int a = 1; a < 3; ++a)
        if (high[a] - low[a] > high[longest] - low[longest]) longest = a;
    std::array<int, 3> move = {0, 0, 0};
    move[longest] = int(std::lround((high[longest] - low[longest] + 1) / 4.0));
    return move;
}

void csg(const Case& c, const VoxelList& a, bool withOpenVDB)
{
    using GridT = openvdb::FloatGrid;
    const std::array<int, 3> move = quarterOfLongestSide(a);
    const VoxelList          b = moved(a, move[0], move[1], move[2]);
    std::printf("# csg: the second operand is the first moved by (%d, %d, %d) voxels\n", move[0], move[1], move[2]);

    const char* names[3] = {"csgUnion", "csgIntersection", "csgDifference"};
    const std::array<CsgOperationRuns, 3> ours = runCsg(a, b, c.runs);
    for (int op = 0; op < 3; ++op) {
        c.times(names[op], "nanovdb", "bitwise", ours[op].bitwiseMs, ours[op].bitwisePeakBytes);
        c.times(names[op], "nanovdb", "propagate_sign_baseline", ours[op].baselineMs, ours[op].baselinePeakBytes);
        c.line(names[op]).add("check", "bitwise_against_propagate_sign_baseline").add("byte_identical", int(ours[op].baselineIdentical)).print();
    }
    // One more call of each operation in each form, timed stage by stage by the operation's own timers.
    const std::array<CsgStages, 3> stages = csgStages(a, b);
    for (int op = 0; op < 3; ++op)
        for (int form = 0; form < 2; ++form)
            for (const auto& stage : form == 0 ? stages[op].bitwise : stages[op].baseline) {
                std::string name = stage.first; // as the operation prints it; in the log lower case with underscores
                for (char& ch : name) ch = ch == ' ' ? '_' : char(std::tolower(ch));
                c.line(names[op]).add("side", "nanovdb").add("method", form == 0 ? "bitwise" : "propagate_sign_baseline").add("stage", name)
                 .add("time_ms", stage.second, 3).print();
            }
    if (!withOpenVDB) return;

    const GridT::Ptr gridA = toLevelSetGrid(a), gridB = toLevelSetGrid(b);
    for (int op = 0; op < 3; ++op) {
        GridT::Ptr copy, inPlace;
        c.times(names[op], "openvdb", "copy", timedCalls(c.runs, [&] {
            const auto start = Clock::now();
            GridT::Ptr out = op == 0 ? openvdb::tools::csgUnionCopy(*gridA, *gridB)
                           : op == 1 ? openvdb::tools::csgIntersectionCopy(*gridA, *gridB) : openvdb::tools::csgDifferenceCopy(*gridA, *gridB);
            const double ms = msSince(start);
            copy = out; // the result of the call before is freed here, outside the time
            return ms;
        }, c.line(names[op]).add("side", "openvdb").add("method", "copy")));
        c.times(names[op], "openvdb", "in_place", timedCalls(c.runs, [&] {
            GridT::Ptr first = gridA->deepCopy(), second = gridB->deepCopy(); // the operation consumes both
            const auto start = Clock::now();
            if (op == 0) openvdb::tools::csgUnion(*first, *second);
            else if (op == 1) openvdb::tools::csgIntersection(*first, *second);
            else openvdb::tools::csgDifference(*first, *second);
            const double ms = msSince(start);
            inPlace = first;
            return ms;
        }, c.line(names[op]).add("side", "openvdb").add("method", "in_place")));
        c.check(names[op], "bitwise_against_openvdb_copy", ours[op].result, &ours[op].resultMasks, *copy);
        c.check(names[op], "bitwise_against_openvdb_in_place", ours[op].result, &ours[op].resultMasks, *inPlace);
    }
}

void configure(openvdb::tools::LevelSetTracker<openvdb::FloatGrid>& tracker, int normCount)
{
    tracker.setSpatialScheme(openvdb::math::HJWENO5_BIAS);
    tracker.setTemporalScheme(openvdb::math::TVD_RK2);
    tracker.setNormCount(normCount);
}

void track(const Case& c, const VoxelList& list, bool withOpenVDB)
{
    using GridT = openvdb::FloatGrid;
    using TrackerT = openvdb::tools::LevelSetTracker<GridT>;
    const TrackRuns ours = runTrack(list, c.normStep, c.normCount, c.runs);
    c.times("track", "nanovdb", "track", ours.trackMs, ours.peakBytes);
    c.times("track", "nanovdb", "dilate", ours.dilateMs);
    c.times("track", "nanovdb", "normalize", ours.normalizeMs);
    c.times("track", "nanovdb", "prune", ours.pruneMs);
    if (!withOpenVDB) return;

    const GridT::Ptr input = toLevelSetGrid(list);
    GridT::Ptr tracked;
    c.times("track", "openvdb", "track", timedCalls(c.runs, [&] {
        GridT::Ptr grid = input->deepCopy();
        TrackerT   tracker(*grid);
        configure(tracker, c.normCount);
        const auto start = Clock::now();
        tracker.track();
        const double ms = msSince(start);
        tracked = grid;
        return ms;
    }, c.line("track").add("side", "openvdb").add("method", "track")));
    std::vector<double> dilateMs, normalizeMs, pruneMs;
    for (int run = -1; run < c.runs; ++run) {
        GridT::Ptr grid = input->deepCopy();
        TrackerT   tracker(*grid);
        configure(tracker, c.normCount);
        const auto start = Clock::now();
        openvdb::tools::dilateActiveValues(tracker.leafs(), 1, openvdb::tools::NN_FACE, openvdb::tools::IGNORE_TILES);
        const double dilated = msSince(start);
        tracker.normalize();
        const double normalized = msSince(start);
        tracker.prune();
        const double pruned = msSince(start);
        if (run >= 0) dilateMs.push_back(dilated), normalizeMs.push_back(normalized - dilated), pruneMs.push_back(pruned - normalized);
    }
    c.times("track", "openvdb", "dilate", dilateMs);
    c.times("track", "openvdb", "normalize", normalizeMs);
    c.times("track", "openvdb", "prune", pruneMs);
    c.check("track", "against_openvdb_track", ours.result, nullptr, *tracked);
}

void curvature(const Case& c, const VoxelList& list, bool withOpenVDB)
{
    using GridT = openvdb::FloatGrid;
    const CurvatureRuns ours = runMeanCurvatureStep(list, c.normStep, c.normCount, c.runs);
    c.times("meanCurvatureStep", "nanovdb", "step+track", ours.ms, ours.peakBytes);
    if (!withOpenVDB) return;

    const GridT::Ptr input = toLevelSetGrid(list);
    GridT::Ptr moved;
    c.times("meanCurvatureStep", "openvdb", "LevelSetFilter::meanCurvature", timedCalls(c.runs, [&] {
        GridT::Ptr grid = input->deepCopy();
        openvdb::tools::LevelSetFilter<GridT> filter(*grid);
        configure(filter, c.normCount);
        const auto start = Clock::now();
        filter.meanCurvature();
        const double ms = msSince(start);
        moved = grid;
        return ms;
    }, c.line("meanCurvatureStep").add("side", "openvdb").add("method", "LevelSetFilter::meanCurvature")));
    c.check("meanCurvatureStep", "against_openvdb_meanCurvature", ours.result, nullptr, *moved);
}

} // namespace

int main(int argc, char** argv)
{
    return runProgram([&] {
    const Args args(argc, argv);
    const std::string ops = "," + args.get("ops", "") + ",";
    if (args.positional.empty() || args.get("voxel", "").empty() || ops == ",,") {
        std::printf("usage: level_set_operators <mesh.obj | voxels.band> --voxel <size> --ops csg|curvature|track [--band 3] [--runs 5] "
                    "[--norm-step 0.9] [--norm-count 3] [--input name] [--sweep name] [--openvdb 1]\n");
        return 1;
    }
    Case c;
    const std::string path = args.positional[0];
    c.input = args.get("input", path), c.sweep = args.get("sweep", "point");
    c.voxelSize = args.number("voxel", 1.0), c.band = float(args.number("band", 3.0)), c.runs = int(args.number("runs", 5));
    c.normStep = float(args.number("norm-step", 0.9)), c.normCount = int(args.number("norm-count", 3));
    const bool withOpenVDB = args.number("openvdb", 1) != 0;

    VoxelList list;
    if (path.size() > 4 && path.compare(path.size() - 4, 4, ".obj") == 0) {
        const Band band = convertToBand(readMesh(path), c.voxelSize, c.band);
        const nanovdb::HostBuffer buffer = alignedCopy(band.grid);
        list = toVoxelList(*asGrid(buffer), band.sdf, c.voxelSize);
    } else {
        list = readBandFile(path, c.voxelSize, c.band);
    }
    c.activeVoxels = list.coords.size();
    if (c.activeVoxels > 1000000000ull) c.runs = std::min(c.runs, 3);
    std::printf("# gpu=\"%s\" %s input=%s voxels=%zu background=%g norm_step_voxels=%g norm_count=%d\n", gpuDescription().c_str(),
                openvdbDescription().c_str(), path.c_str(), list.coords.size(), list.background, c.normStep, c.normCount);

    if (withOpenVDB) openvdb::initialize();
    if (ops.find(",csg,") != std::string::npos) csg(c, list, withOpenVDB);
    if (ops.find(",curvature,") != std::string::npos) curvature(c, list, withOpenVDB);
    if (ops.find(",track,") != std::string::npos) track(c, list, withOpenVDB);
    return 0;
    });
}
