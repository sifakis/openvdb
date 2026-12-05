// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

// narrow_gaps.cpp: the part "Ball certification: narrow gaps" (BENCHMARK_DESIGN.md, section 5). A block of thin
// parallel plates is converted by MeshToSDF with ball certification and by OpenVDB's meshToVolume (the flags of
// mesh_to_sdf.cpp), and the sign each gives is judged against the block's formulas. Only signs are judged.
//
// The block, in its own frame and in voxels: --plates plates of --thickness with gaps of --gap between them stand
// along x on a base (y from 0 to --base) and under a cover (the --cover voxels above the plates, which are --height
// high), and run along z over --length: every gap is a tunnel that is open at its two ends only. The block is turned
// about its centre by --turn-z, then --turn-x, then --turn-y degrees and its centre is put at --offset-x, -y, -z of
// the lattice.
//
// usage: narrow_gaps --gap <voxels> [--thickness 1.25] [--plates 60] [--base 12] [--height 172] [--cover 8]
//                    [--length 192] [--turn-z 0] [--turn-x 0] [--turn-y 0] [--offset-x 0.37] [--offset-y 0.61]
//                    [--offset-z 0.83] [--band 3] [--rotation <name for the log>] [--write-mesh <file.obj>]
//
// Judged: every lattice point that lies between the base and the cover and within the plates' length and the block's
// width. Such a point is in a plate or in a gap, by the formulas; a point exactly on a face of a plate is left out and
// counted. Per method, one line of the log:
//   plate_points_signed_outside, gap_points_signed_inside   the points with the wrong sign
//   gaps_open_to_their_middle   a walk starts outside the block and steps between face neighbours that the method
//                               signs outside; a gap counts when the walk reaches one of its points within half a voxel
//                               of the middle of the tunnel's length, the place farthest from the two open ends
// A method's sign of a point is the sign of its value there, or, at an inactive point, the side that the method
// gives the inactive space (NanoVDB: the invert masks of PropagateSign; OpenVDB: the stored inactive value).
#include "gpu.h"
#include "host_grid.h"

#include <openvdb/tools/MeshToVolume.h>

#include <tbb/parallel_for.h>

#include <map>

using namespace bench;

namespace {

struct Block
{
    int    plates;
    double thickness, gap, base, height, cover, length;
    double turn[3][3]; // lattice = turn * (local - centre) + offset
    double offset[3];

    double pitch() const { return thickness + gap; }
    double width() const { return (plates - 1) * pitch() + thickness; }
    double top() const { return base + height + cover; }

    void setTurn(double zDegrees, double xDegrees, double yDegrees)
    {
        const double degree = 3.14159265358979323846 / 180.0;
        const double cz = std::cos(zDegrees * degree), sz = std::sin(zDegrees * degree);
        const double cx = std::cos(xDegrees * degree), sx = std::sin(xDegrees * degree);
        const double cy = std::cos(yDegrees * degree), sy = std::sin(yDegrees * degree);
        const double aboutZ[3][3] = {{cz, -sz, 0}, {sz, cz, 0}, {0, 0, 1}};
        const double aboutX[3][3] = {{1, 0, 0}, {0, cx, -sx}, {0, sx, cx}};
        const double aboutY[3][3] = {{cy, 0, sy}, {0, 1, 0}, {-sy, 0, cy}};
        double xz[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) xz[i][j] = aboutX[i][0] * aboutZ[0][j] + aboutX[i][1] * aboutZ[1][j] + aboutX[i][2] * aboutZ[2][j];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) turn[i][j] = aboutY[i][0] * xz[0][j] + aboutY[i][1] * xz[1][j] + aboutY[i][2] * xz[2][j];
    }

    std::array<double, 3> toLattice(const std::array<double, 3>& local) const
    {
        const double d[3] = {local[0] - width() / 2, local[1] - top() / 2, local[2]};
        std::array<double, 3> p;
        for (int i = 0; i < 3; ++i) p[i] = turn[i][0] * d[0] + turn[i][1] * d[1] + turn[i][2] * d[2] + offset[i];
        return p;
    }
    std::array<double, 3> toLocal(const std::array<double, 3>& lattice) const
    {
        const double d[3] = {lattice[0] - offset[0], lattice[1] - offset[1], lattice[2] - offset[2]};
        std::array<double, 3> p;
        for (int i = 0; i < 3; ++i) p[i] = turn[0][i] * d[0] + turn[1][i] * d[1] + turn[2][i] * d[2];
        p[0] += width() / 2, p[1] += top() / 2;
        return p;
    }

    enum Place { Elsewhere, Plate, Gap, OnFace };

    /// @brief Where a point of the block's frame lies, and for a point in a gap which gap (0 is the first).
    /// @param gapIndex set for a point in a gap; for one within half a voxel of the middle of the tunnel's length the
    ///        number of gaps is added to it
    Place place(const std::array<double, 3>& p, int& gapIndex) const
    {
        const double x = p[0], y = p[1], z = std::abs(p[2]);
        if (x < 0 || x > width() || y < base || y > base + height || z > length / 2) return Elsewhere;
        if (y == base || y == base + height || z == length / 2) return OnFace;
        const int    k = std::min(int(x / pitch()), plates - 1);
        const double r = x - k * pitch(); // from the near face of plate k
        if (r == 0 || r == thickness) return OnFace;
        if (r < thickness) return Plate;
        gapIndex = k + (z <= 0.5 ? plates - 1 : 0);
        return Gap;
    }

    /// @brief The surface of the block as one closed mesh, in lattice coordinates, the triangles facing outward.
    Mesh mesh() const
    {
        // The cross-section is a set of rectangles on the lines x = xs[i], y = ys[j]: under and over every interval of
        // xs a piece of the base and of the cover, and between them a plate over every second interval.
        std::vector<double> xs;
        for (int k = 0; k < plates; ++k) xs.push_back(k * pitch()), xs.push_back(k * pitch() + thickness);
        const double ys[4] = {0, base, base + height, top()};
        struct Cell { int x, y0, y1; }; // the rectangle [xs[x], xs[x + 1]] x [ys[y0], ys[y1]]
        std::vector<Cell> cells;
        for (int n = 0; n + 1 < int(xs.size()); ++n) {
            cells.push_back({n, 0, 1}), cells.push_back({n, 2, 3});
            if (n % 2 == 0) cells.push_back({n, 1, 2});
        }
        Mesh out;
        std::map<std::array<int, 3>, int> index; // of the vertex (x line, y line, end)
        auto vertex = [&](int x, int y, int end) {
            const auto found = index.find({x, y, end});
            if (found != index.end()) return found->second;
            const std::array<double, 3> p = toLattice({xs[x], ys[y], end ? length / 2 : -length / 2});
            out.points.push_back({float(p[0]), float(p[1]), float(p[2])});
            return index[{x, y, end}] = int(out.points.size()) - 1;
        };
        using CornerT = std::array<int, 2>;
        std::map<std::pair<CornerT, CornerT>, std::pair<int, std::pair<CornerT, CornerT>>> edges; // unordered edge -> uses, and its direction
        for (const Cell& cell : cells) {
            const CornerT corners[4] = {{cell.x, cell.y0}, {cell.x + 1, cell.y0}, {cell.x + 1, cell.y1}, {cell.x, cell.y1}}; // counter-clockwise seen from +z
            int near[4], far[4];
            for (int i = 0; i < 4; ++i) far[i] = vertex(corners[i][0], corners[i][1], 1), near[i] = vertex(corners[i][0], corners[i][1], 0);
            out.triangles.push_back({far[0], far[1], far[2]}), out.triangles.push_back({far[0], far[2], far[3]});
            out.triangles.push_back({near[0], near[2], near[1]}), out.triangles.push_back({near[0], near[3], near[2]});
            for (int i = 0; i < 4; ++i) {
                const CornerT a = corners[i], b = corners[(i + 1) % 4];
                auto& edge = edges[{std::min(a, b), std::max(a, b)}];
                ++edge.first, edge.second = {a, b};
            }
        }
        for (const auto& edge : edges) { // an edge of one rectangle only is on the outline: a wall along z
            if (edge.second.first != 1) continue;
            const CornerT a = edge.second.second.first, b = edge.second.second.second;
            const int q[4] = {vertex(a[0], a[1], 0), vertex(b[0], b[1], 0), vertex(b[0], b[1], 1), vertex(a[0], a[1], 1)};
            out.triangles.push_back({q[0], q[1], q[2]}), out.triangles.push_back({q[0], q[2], q[3]});
        }
        return out;
    }
};

/// @brief The lattice points of a box, one byte each.
struct Box
{
    int                  low[3], size[3];
    std::vector<uint8_t> bytes;

    size_t at(int i, int j, int k) const { return (size_t(k - low[2]) * size[1] + size_t(j - low[1])) * size[0] + size_t(i - low[0]); }
};

/// @brief The points of @a outside (1: signed outside) that a walk from the faces of the box reaches through face
///        neighbours that are signed outside.
std::vector<uint8_t> reachedFromOutside(const Box& outside)
{
    const int* n = outside.size;
    std::vector<uint8_t> reached(outside.bytes.size(), 0);
    std::vector<size_t>  front;
    auto visit = [&](size_t p) { if (outside.bytes[p] && !reached[p]) reached[p] = 1, front.push_back(p); };
    for (int k = 0; k < n[2]; ++k)
        for (int j = 0; j < n[1]; ++j)
            for (int i = 0; i < n[0]; ++i)
                if (i == 0 || j == 0 || k == 0 || i == n[0] - 1 || j == n[1] - 1 || k == n[2] - 1) visit((size_t(k) * n[1] + j) * n[0] + i);
    const size_t stepJ = n[0], stepK = size_t(n[0]) * n[1];
    while (!front.empty()) {
        const size_t p = front.back();
        front.pop_back();
        const int i = int(p % stepJ), j = int(p / stepJ % n[1]), k = int(p / stepK);
        if (i > 0) visit(p - 1);
        if (i < n[0] - 1) visit(p + 1);
        if (j > 0) visit(p - stepJ);
        if (j < n[1] - 1) visit(p + stepJ);
        if (k > 0) visit(p - stepK);
        if (k < n[2] - 1) visit(p + stepK);
    }
    return reached;
}

} // namespace

int main(int argc, char** argv)
{
    return runProgram([&] {
    const Args args(argc, argv);
    if (args.get("gap", "").empty()) {
        std::printf("usage: narrow_gaps --gap <voxels> [--thickness 1.25] [--plates 60] [--base 12] [--height 172] [--cover 8] [--length 192] "
                    "[--turn-z 0] [--turn-x 0] [--turn-y 0] [--offset-x 0.37] [--offset-y 0.61] [--offset-z 0.83] [--band 3] "
                    "[--rotation name] [--write-mesh file.obj]\n");
        return 1;
    }
    Block block;
    block.plates = int(args.number("plates", 60)), block.thickness = args.number("thickness", 1.25), block.gap = args.number("gap", 2);
    block.base = args.number("base", 12), block.height = args.number("height", 172), block.cover = args.number("cover", 8);
    block.length = args.number("length", 192);
    const double turnZ = args.number("turn-z", 0), turnX = args.number("turn-x", 0), turnY = args.number("turn-y", 0);
    block.setTurn(turnZ, turnX, turnY);
    block.offset[0] = args.number("offset-x", 0.37), block.offset[1] = args.number("offset-y", 0.61), block.offset[2] = args.number("offset-z", 0.83);
    const float band = float(args.number("band", 3));

    const Mesh mesh = block.mesh();
    if (!args.get("write-mesh", "").empty()) {
        std::FILE* file = std::fopen(args.get("write-mesh", "").c_str(), "w");
        if (!file) throw std::runtime_error("cannot write " + args.get("write-mesh", ""));
        for (const auto& p : mesh.points) std::fprintf(file, "v %.9g %.9g %.9g\n", p[0], p[1], p[2]);
        for (const auto& t : mesh.triangles) std::fprintf(file, "f %d %d %d\n", t[0] + 1, t[1] + 1, t[2] + 1);
        std::fclose(file);
    }
    std::printf("# gpu=\"%s\" block: %d plates of %g voxels, gaps of %g voxels, %zu triangles\n", gpuDescription().c_str(), block.plates,
                block.thickness, block.gap, mesh.triangles.size());

    // The two conversions, with a voxel of size 1.
    const Band              ours = convertToBand(mesh, 1.0, band);
    const PropagateSignRuns sign = runPropagateSign(ours, 0); // not timed: the side of the inactive space
    const nanovdb::HostBuffer buffer = alignedCopy(ours.grid);
    const IndexGridT&         grid = *asGrid(buffer);

    openvdb::initialize();
    std::vector<openvdb::Vec3s> points(mesh.points.size());
    std::vector<openvdb::Vec3I> triangles(mesh.triangles.size());
    for (size_t i = 0; i < points.size(); ++i) points[i] = openvdb::Vec3s(mesh.points[i][0], mesh.points[i][1], mesh.points[i][2]);
    for (size_t i = 0; i < triangles.size(); ++i) triangles[i] = openvdb::Vec3I(mesh.triangles[i][0], mesh.triangles[i][1], mesh.triangles[i][2]);
    const openvdb::math::Transform::Ptr transform = openvdb::math::Transform::createLinearTransform(1.0);
    openvdb::tools::QuadAndTriangleDataAdapter<openvdb::Vec3s, openvdb::Vec3I> adapter(points.data(), points.size(), triangles.data(), triangles.size());
    const openvdb::FloatGrid::Ptr theirs = openvdb::tools::meshToVolume<openvdb::FloatGrid>(
        adapter, *transform, band, band, openvdb::tools::DISABLE_RENORMALIZATION | openvdb::tools::DISABLE_INTERSECTING_VOXEL_REMOVAL);

    // The lattice points of the mesh's bounding box and a margin beyond the band: each one's place by the formulas and
    // the side each method gives it.
    Box places;
    for (int a = 0; a < 3; ++a) {
        float low = 1e30f, high = -1e30f;
        for (const auto& p : mesh.points) low = std::min(low, p[a]), high = std::max(high, p[a]);
        places.low[a] = int(std::floor(low)) - int(band) - 2, places.size[a] = int(std::ceil(high)) + int(band) + 2 - places.low[a] + 1;
    }
    const size_t count = size_t(places.size[0]) * places.size[1] * places.size[2];
    places.bytes.assign(count, 0);
    std::vector<int32_t> gapOf(count, -1);
    Box outside[2] = {places, places}; // 0: MeshToSDF, 1: OpenVDB
    tbb::parallel_for(tbb::blocked_range<int>(0, places.size[2]), [&](const tbb::blocked_range<int>& slabs) {
        auto accessor = theirs->getConstAccessor();
        for (int k = places.low[2] + slabs.begin(); k != places.low[2] + slabs.end(); ++k)
            for (int j = places.low[1]; j < places.low[1] + places.size[1]; ++j)
                for (int i = places.low[0]; i < places.low[0] + places.size[0]; ++i) {
                    const size_t p = places.at(i, j, k);
                    int gapIndex = -1;
                    places.bytes[p] = uint8_t(block.place(block.toLocal({double(i), double(j), double(k)}), gapIndex));
                    gapOf[p] = gapIndex;
                    outside[0].bytes[p] = !isInside(grid, ours.sdf, sign.masks, nanovdb::Coord(i, j, k));
                    outside[1].bytes[p] = !(accessor.getValue(openvdb::Coord(i, j, k)) < 0);
                }
    });

    const char* methods[2] = {"MeshToSDF_ball", "openvdb_meshToVolume"};
    for (int m = 0; m < 2; ++m) {
        const std::vector<uint8_t> reached = reachedFromOutside(outside[m]);
        const int gaps = block.plates - 1;
        uint64_t  platePoints = 0, gapPoints = 0, onFace = 0, plateOutside = 0, gapInside = 0, gapReached = 0;
        std::vector<uint8_t> gapOpen(gaps, 0);
        for (size_t p = 0; p < count; ++p) {
            if (places.bytes[p] == Block::OnFace) ++onFace;
            if (places.bytes[p] == Block::Plate) ++platePoints, plateOutside += outside[m].bytes[p];
            if (places.bytes[p] == Block::Gap) {
                ++gapPoints, gapInside += !outside[m].bytes[p], gapReached += reached[p];
                if (reached[p] && gapOf[p] >= gaps) gapOpen[gapOf[p] - gaps] = 1; // a point in the middle of the tunnel
            }
        }
        uint64_t open = 0;
        for (uint8_t g : gapOpen) open += g;
        LogLine l;
        l.add("part", "narrow_gaps").add("method", methods[m]).add("gap_voxels", block.gap).add("thickness_voxels", block.thickness)
         .add("rotation", args.get("rotation", "unnamed")).add("turn_z_deg", turnZ).add("turn_x_deg", turnX).add("turn_y_deg", turnY)
         .add("plates", block.plates).add("band", band).add("active_voxels", m == 0 ? grid.activeVoxelCount() : theirs->activeVoxelCount())
         .add("plate_points", platePoints).add("plate_points_signed_outside", plateOutside)
         .add("gap_points", gapPoints).add("gap_points_signed_inside", gapInside).add("gap_points_reached_from_outside", gapReached)
         .add("gaps", gaps).add("gaps_open_to_their_middle", open).add("points_on_a_plate_face_left_out", onFace).print();
    }
    return 0;
    });
}
