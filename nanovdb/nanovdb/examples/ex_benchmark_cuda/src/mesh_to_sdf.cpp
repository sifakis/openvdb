// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

// mesh_to_sdf.cpp: the paragraph "Mesh to SDF" of the comparison with OpenVDB (BENCHMARK_DESIGN.md, section 6): one
// mesh at one size, converted by
//   NanoVDB   MeshToSDF + PropagateSign, with ball certification and with the heuristic signing (GPU), and
//   OpenVDB   meshToVolume without renormalization and without the removal of intersecting voxels (the setting that
//             matches MeshToSDF), and the default meshToLevelSet (CPU, all cores),
// each timed, and each NanoVDB result checked against OpenVDB's matching one.
//
// usage: mesh_to_sdf <mesh> --voxel <size> [--band 3] [--splits 0] [--copies 1] [--runs 5] [--nesting even_odd]
//                    [--shift-x 0] [--shift-y 0] [--shift-z 0] [--input <name for the log>] [--sweep <name for the log>]
//                    [--openvdb 1] [--stages 1]
//   <mesh>     an OBJ file, or a binary triangle soup (common.h, readMesh)
//   --voxel    world size of a voxel
//   --nesting  the nesting rule of MeshToSDF: even_odd (its default) or solid
//   --shift-x, -y, -z   the mesh is moved by this many voxels before it is converted, on both sides
//   --splits   times every triangle is split into four (the sweep "more triangles")
//   --copies   copies of the mesh on a lattice, 2 * band + 4 voxels apart (the sweep "more copies")
//   --runs     timed runs per method, after one that is not timed; 3 at most above a billion active voxels
//   --openvdb  0 leaves the OpenVDB side and the checks out
//   --stages   0 leaves out the time per stage of MeshToSDF, which one more conversion per mode measures with the
//              converter's own timers after the timed runs
//
// Output: lines of the log on the standard output. The order within the process is: NanoVDB with ball certification
// and with the heuristic, the stages of both, then OpenVDB matching, the two checks and OpenVDB default. The exit
// statuses are those of common.h: a NanoVDB conversion that does not fit in device memory ends the process with
// status 2, an OpenVDB call that has not finished after an hour with status 3; the lines printed before stay. An
// OpenVDB call that takes more than 10 minutes is its own only measurement (the log says runs=1).
#include "gpu.h"
#include "host_grid.h"

#include <openvdb/tools/MeshToVolume.h>

#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>

using namespace bench;

namespace {

struct Case
{
    std::string input, sweep;
    double      voxelSize;
    float       band;
    int         splits, copies, runs;
    size_t      triangles;
    bool        solidNesting;

    /// @brief The fields that name the case, at the start of every line.
    LogLine line(const std::string& operation) const
    {
        LogLine l;
        l.add("part", "comparison").add("op", operation).add("input", input).add("sweep", sweep).add("voxel_size", voxelSize)
         .add("band", band).add("nesting", solidNesting ? "solid" : "even_odd").add("splits", splits).add("copies", copies).add("triangles", triangles);
        return l;
    }
};

/// @brief Runs MeshToSDF + PropagateSign in one signing mode and writes a line per timed run.
MeshToSdfRuns runNanoVDB(const Case& c, const Mesh& mesh, bool ballCertification, bool keepOutput)
{
    const MeshToSdfRuns r = runMeshToSdf(mesh, c.voxelSize, c.band, ballCertification, c.solidNesting, c.runs, keepOutput);
    for (size_t run = 0; run < r.totalMs.size(); ++run)
        c.line("MeshToSDF+PropagateSign").add("side", "nanovdb").add("mode", ballCertification ? "ball" : "heuristic")
         .add("run", run + 1).add("runs", r.totalMs.size()).add("time_ms", r.totalMs[run], 3).add("mesh_to_sdf_only_ms", r.sdfMs[run], 3)
         .add("active_voxels", r.activeVoxels).add("peak_MiB", double(r.peakBytes) / (1 << 20), 1)
         .add("mesh_MiB", double(r.meshBytes) / (1 << 20), 1).add("upload_ms", r.uploadMs, 3).print();
    return r;
}

/// @brief One more conversion in the mode, for the time of each stage of MeshToSDF.
void stages(const Case& c, const Mesh& mesh, bool ballCertification)
{
    for (const auto& stage : meshToSdfStages(mesh, c.voxelSize, c.band, ballCertification, c.solidNesting)) {
        std::string name = stage.first; // as the converter prints it; in the log lower case with underscores
        for (char& ch : name) ch = ch == ' ' ? '_' : char(std::tolower(ch));
        c.line("MeshToSDF").add("side", "nanovdb").add("mode", ballCertification ? "ball" : "heuristic").add("stage", name)
         .add("time_ms", stage.second, 3).print();
    }
}

/// @brief Runs OpenVDB's conversion and writes a line per timed run. matching: meshToVolume without renormalization and
///        without the removal of intersecting voxels; otherwise the default meshToLevelSet. Returns the last grid.
openvdb::FloatGrid::Ptr runOpenVDB(const Case& c, const Mesh& mesh, bool matching)
{
    using namespace openvdb;
    std::vector<Vec3s> points(mesh.points.size());
    std::vector<Vec3I> triangles(mesh.triangles.size());
    for (size_t i = 0; i < points.size(); ++i) points[i] = Vec3s(mesh.points[i][0], mesh.points[i][1], mesh.points[i][2]);
    for (size_t i = 0; i < triangles.size(); ++i) triangles[i] = Vec3I(mesh.triangles[i][0], mesh.triangles[i][1], mesh.triangles[i][2]);
    const math::Transform::Ptr transform = math::Transform::createLinearTransform(c.voxelSize);

    FloatGrid::Ptr grid;
    auto convert = [&] {
        const auto start = Clock::now();
        if (matching) {
            // As meshToLevelSet does, with the two flags: the points in index space, behind the adapter of meshToVolume.
            std::vector<Vec3s> indexPoints(points.size());
            for (size_t i = 0; i < points.size(); ++i) indexPoints[i] = Vec3s(transform->worldToIndex(Vec3d(points[i])));
            tools::QuadAndTriangleDataAdapter<Vec3s, Vec3I> adapter(indexPoints.data(), indexPoints.size(), triangles.data(), triangles.size());
            grid = tools::meshToVolume<FloatGrid>(adapter, *transform, c.band, c.band,
                                                  tools::DISABLE_RENORMALIZATION | tools::DISABLE_INTERSECTING_VOXEL_REMOVAL);
        } else {
            grid = tools::meshToLevelSet<FloatGrid>(*transform, points, triangles, c.band);
        }
        return msSince(start);
    };
    const std::string name = matching ? "meshToVolume" : "meshToLevelSet";
    const std::vector<double> ms = timedCalls(c.runs, convert, c.line(name).add("side", "openvdb"));
    for (size_t run = 0; run < ms.size(); ++run)
        c.line(name).add("side", "openvdb")
         .add("flags", matching ? "no_renormalization,no_intersecting_voxel_removal" : "default")
         .add("run", run + 1).add("runs", ms.size()).add("time_ms", ms[run], 3).add("active_voxels", grid->activeVoxelCount()).print();
    return grid;
}

/// @brief How a NanoVDB result agrees with an OpenVDB grid, over the voxels active in either.
struct Agreement
{
    uint64_t both = 0, nanovdbOnly = 0; // active in both; active in the NanoVDB result only
    uint64_t signDiffers[3] = {0, 0, 0}; // of "both", by the distance to the mesh in voxels: below 0.55, below 1, beyond
    double   largestDifference = 0;      // of "both" with the same sign: |value - value| in voxels

    void join(const Agreement& other)
    {
        both += other.both, nanovdbOnly += other.nanovdbOnly;
        for (int i = 0; i < 3; ++i) signDiffers[i] += other.signDiffers[i];
        largestDifference = std::max(largestDifference, other.largestDifference);
    }
};

void check(const Case& c, const std::string& mode, const MeshToSdfRuns& nanovdb, const openvdb::FloatGrid& openvdbGrid)
{
    const nanovdb::HostBuffer buffer = alignedCopy(nanovdb.grid);
    const IndexGridT* grid = asGrid(buffer);
    const auto* firstLeaf = grid->tree().getFirstNode<0>();
    const float voxel = float(c.voxelSize);
    const Agreement a = tbb::parallel_reduce(tbb::blocked_range<uint32_t>(0, grid->tree().nodeCount(0)), Agreement(),
        [&](const tbb::blocked_range<uint32_t>& leaves, Agreement sum) {
            auto accessor = openvdbGrid.getConstAccessor();
            for (uint32_t l = leaves.begin(); l != leaves.end(); ++l) {
                const auto& leaf = firstLeaf[l];
                for (uint32_t n = 0; n < 512; ++n) {
                    if (!leaf.isActive(n)) continue;
                    const nanovdb::Coord ijk = leaf.offsetToGlobalCoord(n);
                    const float ours = nanovdb.sdf[leaf.getValue(n)] / voxel;
                    float       theirs;
                    if (!accessor.probeValue(openvdb::Coord(ijk[0], ijk[1], ijk[2]), theirs)) { ++sum.nanovdbOnly; continue; }
                    theirs /= voxel;
                    ++sum.both;
                    if ((ours < 0) != (theirs < 0)) ++sum.signDiffers[std::abs(theirs) < 0.55f ? 0 : std::abs(theirs) < 1.f ? 1 : 2];
                    else sum.largestDifference = std::max(sum.largestDifference, double(std::abs(ours - theirs)));
                }
            }
            return sum;
        },
        [](Agreement x, const Agreement& y) { x.join(y); return x; });
    c.line("MeshToSDF+PropagateSign").add("check", "against_meshToVolume").add("mode", mode)
     .add("active_in_both", a.both).add("active_in_nanovdb_only", a.nanovdbOnly).add("active_in_openvdb_only", openvdbGrid.activeVoxelCount() - a.both)
     .add("sign_differs_within_0.55_voxel", a.signDiffers[0]).add("sign_differs_0.55_to_1_voxel", a.signDiffers[1])
     .add("sign_differs_beyond_1_voxel", a.signDiffers[2]).add("largest_difference_voxels", a.largestDifference, 4).print();
}

} // namespace

int main(int argc, char** argv)
{
    return runProgram([&] {
    const Args args(argc, argv);
    if (args.positional.empty() || args.get("voxel", "").empty()) {
        std::printf("usage: mesh_to_sdf <mesh> --voxel <size> [--band 3] [--splits 0] [--copies 1] [--runs 5] [--nesting even_odd] "
                    "[--shift-x 0] [--shift-y 0] [--shift-z 0] [--input name] [--sweep name] [--openvdb 1] [--stages 1]\n");
        return 1;
    }
    Case c;
    c.input = args.get("input", args.positional[0]), c.sweep = args.get("sweep", "point");
    c.voxelSize = args.number("voxel", 1.0), c.band = float(args.number("band", 3.0));
    c.splits = int(args.number("splits", 0)), c.copies = int(args.number("copies", 1)), c.runs = int(args.number("runs", 5));
    c.solidNesting = args.get("nesting", "even_odd") == "solid";
    const bool withOpenVDB = args.number("openvdb", 1) != 0;

    Mesh mesh = readMesh(args.positional[0]);
    const double shift[3] = {args.number("shift-x", 0) * c.voxelSize, args.number("shift-y", 0) * c.voxelSize, args.number("shift-z", 0) * c.voxelSize};
    if (shift[0] != 0 || shift[1] != 0 || shift[2] != 0)
        for (auto& p : mesh.points)
            for (int a = 0; a < 3; ++a) p[a] = float(double(p[a]) + shift[a]);
    for (int s = 0; s < c.splits; ++s) mesh = splitInFour(mesh);
    if (c.copies > 1) mesh = copiesOnLattice(mesh, c.copies, float((2 * c.band + 4) * c.voxelSize));
    c.triangles = mesh.triangles.size();
    std::printf("# gpu=\"%s\" %s mesh=%s points=%zu triangles=%zu\n", gpuDescription().c_str(), openvdbDescription().c_str(),
                args.positional[0].c_str(), mesh.points.size(), mesh.triangles.size());

    const MeshToSdfRuns ball = runNanoVDB(c, mesh, true, withOpenVDB);
    c.runs = int(ball.totalMs.size()); // 3 above a billion voxels, on both sides
    const MeshToSdfRuns heuristic = runNanoVDB(c, mesh, false, withOpenVDB);
    if (args.number("stages", 1) != 0) stages(c, mesh, true), stages(c, mesh, false);
    if (withOpenVDB) {
        openvdb::initialize();
        const openvdb::FloatGrid::Ptr matching = runOpenVDB(c, mesh, true);
        check(c, "ball", ball, *matching);
        check(c, "heuristic", heuristic, *matching);
        runOpenVDB(c, mesh, false);
    }
    return 0;
    });
}
