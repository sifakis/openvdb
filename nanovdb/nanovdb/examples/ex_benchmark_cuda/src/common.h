// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

// common.h: what every program of the benchmark shares: a triangle mesh and the ways the sweeps make it larger, the
// command line, the timing helpers and the lines of the log. No CUDA or OpenVDB dependency.
//
// The log (BENCHMARK_DESIGN.md, section 3): one measurement per line as "name=value" fields separated by spaces, in
// the order the program gives them; lines that start with '#' are comments.
//
// Exit status of every program: 0 done; 1 an error (its message is a comment line); 2 a NanoVDB call did not fit in
// device memory; 3 an OpenVDB call had not finished after an hour and the process was stopped; 4 out of host memory.
//
// Environment, set by scripts/run.py:
//   BENCH_CPU_TEMP_FILE    a file with the temperature of the CPU package in thousandths of a degree Celsius
//   BENCH_CPU_TEMP_MAX_C   a timed CPU block starts only once that temperature is at or below this
//   BENCH_CALL_LIMIT_S     seconds after which an OpenVDB call is stopped (default 3600)
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bench {

struct Mesh
{
    std::vector<std::array<float, 3>> points;
    std::vector<std::array<int, 3>>   triangles; // zero-based
};

/// @brief Reads the "v x y z" and "f a b c ..." lines of an OBJ file. An index may be negative or carry /vt/vn
///        suffixes; a polygon is fanned into triangles.
inline Mesh readObj(const std::string& path)
{
    Mesh          mesh;
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.size() < 2 || line[1] != ' ') continue;
        if (line[0] == 'v') {
            float x, y, z;
            if (std::sscanf(line.c_str() + 2, "%f %f %f", &x, &y, &z) == 3) mesh.points.push_back({x, y, z});
        } else if (line[0] == 'f') {
            std::istringstream tokens(line.substr(2));
            std::string        token;
            std::vector<int>   corners;
            while (tokens >> token) {
                const int i = std::stoi(token.substr(0, token.find('/')));
                corners.push_back(i > 0 ? i - 1 : int(mesh.points.size()) + i);
            }
            for (size_t k = 2; k < corners.size(); ++k) mesh.triangles.push_back({corners[0], corners[k - 1], corners[k]});
        }
    }
    return mesh;
}

/// @brief Reads a mesh: an OBJ file (a name that ends in ".obj"), or a binary triangle soup as the mesh pile example
///        writes it: a 64-bit point count, a 64-bit triangle count, three 32-bit floats per point, three 32-bit
///        zero-based indices per triangle.
inline Mesh readMesh(const std::string& path)
{
    if (path.size() > 4 && path.compare(path.size() - 4, 4, ".obj") == 0) return readObj(path);
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("cannot open " + path);
    uint64_t counts[2] = {0, 0};
    if (std::fread(counts, sizeof(uint64_t), 2, file) != 2) throw std::runtime_error("cannot read " + path);
    Mesh mesh;
    mesh.points.resize(counts[0]), mesh.triangles.resize(counts[1]);
    if (std::fread(mesh.points.data(), sizeof(mesh.points[0]), counts[0], file) != counts[0] ||
        std::fread(mesh.triangles.data(), sizeof(mesh.triangles[0]), counts[1], file) != counts[1])
        throw std::runtime_error(path + " ends before its last triangle");
    std::fclose(file);
    return mesh;
}

/// @brief The sweep "more triangles": every triangle split into four at the midpoints of its edges. An edge shared
///        by two triangles gets one midpoint. The surface is the same set of points, up to the rounding of a midpoint.
inline Mesh splitInFour(const Mesh& mesh)
{
    Mesh out;
    out.points = mesh.points;
    out.triangles.reserve(4 * mesh.triangles.size());
    std::unordered_map<uint64_t, int> midpoints; // of the edge (smaller index, larger index)
    auto midpoint = [&](int a, int b) {
        const uint64_t key = (uint64_t(std::min(a, b)) << 32) | uint64_t(std::max(a, b));
        const auto     found = midpoints.find(key);
        if (found != midpoints.end()) return found->second;
        const auto& p = mesh.points[a];
        const auto& q = mesh.points[b];
        out.points.push_back({0.5f * (p[0] + q[0]), 0.5f * (p[1] + q[1]), 0.5f * (p[2] + q[2])});
        return midpoints[key] = int(out.points.size()) - 1;
    };
    for (const auto& t : mesh.triangles) {
        const int ab = midpoint(t[0], t[1]), bc = midpoint(t[1], t[2]), ca = midpoint(t[2], t[0]);
        out.triangles.push_back({t[0], ab, ca});
        out.triangles.push_back({t[1], bc, ab});
        out.triangles.push_back({t[2], ca, bc});
        out.triangles.push_back({ab, bc, ca});
    }
    return out;
}

/// @brief The sweep "more copies": @a count copies of the mesh on a lattice, filled along x, then y, then z, the
///        copies' bounding boxes @a gap apart (world units), so that their narrow bands do not touch.
inline Mesh copiesOnLattice(const Mesh& mesh, int count, float gap)
{
    float low[3] = {1e30f, 1e30f, 1e30f}, high[3] = {-1e30f, -1e30f, -1e30f};
    for (const auto& p : mesh.points)
        for (int a = 0; a < 3; ++a) low[a] = std::min(low[a], p[a]), high[a] = std::max(high[a], p[a]);
    const int side = int(std::ceil(std::cbrt(double(count)) - 1e-9));
    Mesh      out;
    out.points.reserve(size_t(count) * mesh.points.size());
    out.triangles.reserve(size_t(count) * mesh.triangles.size());
    for (int c = 0; c < count; ++c) {
        const int   cell[3] = {c % side, c / side % side, c / (side * side)};
        const int   first   = int(out.points.size());
        for (const auto& p : mesh.points)
            out.points.push_back({p[0] + cell[0] * (high[0] - low[0] + gap), p[1] + cell[1] * (high[1] - low[1] + gap),
                                  p[2] + cell[2] * (high[2] - low[2] + gap)});
        for (const auto& t : mesh.triangles) out.triangles.push_back({t[0] + first, t[1] + first, t[2] + first});
    }
    return out;
}

/// @brief The command line: positional arguments and "--name value" options.
struct Args
{
    std::vector<std::string>                         positional;
    std::vector<std::pair<std::string, std::string>> options;

    Args(int argc, char** argv)
    {
        for (int i = 1; i < argc; ++i) {
            if (std::strncmp(argv[i], "--", 2) == 0 && i + 1 < argc) options.emplace_back(argv[i] + 2, argv[i + 1]), ++i;
            else positional.emplace_back(argv[i]);
        }
    }

    std::string get(const std::string& name, const std::string& fallback) const
    {
        for (const auto& option : options)
            if (option.first == name) return option.second;
        return fallback;
    }
    double number(const std::string& name, double fallback) const { return std::atof(get(name, std::to_string(fallback)).c_str()); }
};

using Clock = std::chrono::steady_clock;

inline double msSince(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

/// @brief One line of the log: the fields in the order they are added.
class LogLine
{
public:
    template <typename T>
    LogLine& add(const std::string& name, const T& value)
    {
        std::ostringstream text;
        text << value;
        mText += (mText.empty() ? "" : " ") + name + "=" + text.str();
        return *this;
    }
    /// @brief A time or a size, with a fixed number of decimals.
    LogLine& add(const std::string& name, double value, int decimals)
    {
        char text[64];
        std::snprintf(text, sizeof(text), "%.*f", decimals, value);
        mText += (mText.empty() ? "" : " ") + name + "=" + text;
        return *this;
    }
    void print() const { std::printf("%s\n", mText.c_str()), std::fflush(stdout); }
    const std::string& text() const { return mText; }

private:
    std::string mText;
};

/// @brief The temperature of the CPU package in degrees Celsius, or -1 where BENCH_CPU_TEMP_FILE does not name it.
inline double cpuTemperatureC()
{
    const char* path = std::getenv("BENCH_CPU_TEMP_FILE");
    std::ifstream file(path ? path : "");
    double thousandths = 0;
    return file >> thousandths ? thousandths / 1000.0 : -1.0;
}

namespace detail {

/// @brief Stops the process when an OpenVDB call has run for longer than the limit: the line that names the call is
///        written with "not_finished=1" and the process ends with status 3.
struct CallLimit
{
    std::atomic<int64_t> startedAtMs{-1}; // of the call that is running, on the steady clock; -1 between calls
    std::string          name;            // set before startedAtMs
    double               limitS = 3600.0;

    static CallLimit& instance()
    {
        static CallLimit limit;
        return limit;
    }
    static int64_t nowMs() { return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count(); }

private:
    CallLimit()
    {
        if (const char* text = std::getenv("BENCH_CALL_LIMIT_S")) limitS = std::atof(text);
        std::thread([this] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                const int64_t started = startedAtMs.load();
                if (started < 0 || double(nowMs() - started) < limitS * 1e3) continue;
                std::printf("%s not_finished=1 stopped_after_s=%g\n", name.c_str(), limitS);
                std::fflush(stdout);
                std::_Exit(3);
            }
        }).detach();
    }
};

} // namespace detail

/// @brief The times of the OpenVDB side: @a call, which returns the milliseconds it measured, is called once without
///        being counted and then @a runs times. A first call that takes more than 10 minutes is the only measurement
///        (BENCHMARK_DESIGN.md, section 3): the returned vector then has that one time. A call that has not finished
///        after an hour ends the process (see detail::CallLimit).
/// @param name the fields that name what is timed. Before the first call the block waits for the CPU to cool to
///        BENCH_CPU_TEMP_MAX_C (at most 10 minutes); comment lines record the temperature before and after the block.
template <typename CallT>
std::vector<double> timedCalls(int runs, CallT call, const LogLine& name)
{
    const double maxC = std::getenv("BENCH_CPU_TEMP_MAX_C") ? std::atof(std::getenv("BENCH_CPU_TEMP_MAX_C")) : 1e9;
    const auto   waitStart = Clock::now();
    while (cpuTemperatureC() > maxC && msSince(waitStart) < 600e3) std::this_thread::sleep_for(std::chrono::milliseconds(500));
    std::printf("# cpu block starts: %s cpu_temp_C=%.1f waited_s=%.1f\n", name.text().c_str(), cpuTemperatureC(), msSince(waitStart) / 1e3);
    std::fflush(stdout);

    detail::CallLimit& limit = detail::CallLimit::instance();
    limit.name = name.text();
    auto limited = [&] {
        limit.startedAtMs = detail::CallLimit::nowMs();
        const double ms = call();
        limit.startedAtMs = -1;
        return ms;
    };
    std::vector<double> ms;
    const double first = limited();
    if (first > 600e3) ms = {first};
    else
        for (int run = 0; run < runs; ++run) ms.push_back(limited());
    std::printf("# cpu block ends: %s cpu_temp_C=%.1f\n", name.text().c_str(), cpuTemperatureC());
    std::fflush(stdout);
    return ms;
}

/// @brief The body of a program's main: runs @a program and turns what it throws into the exit status (see the top
///        of this file).
template <typename ProgramT>
int runProgram(ProgramT program)
{
    try {
        return program();
    } catch (const std::bad_alloc& e) {
        // Thrust reports a failed device allocation as a bad_alloc that names the CUDA error.
        const bool device = std::strstr(e.what(), "cudaErrorMemoryAllocation") != nullptr;
        std::printf("# out of %s memory: %s\n", device ? "device" : "host", e.what());
        std::fflush(stdout);
        return device ? 2 : 4;
    } catch (const std::exception& e) {
        std::printf("# error: %s\n", e.what());
        std::fflush(stdout);
        return 1;
    }
}

} // namespace bench
