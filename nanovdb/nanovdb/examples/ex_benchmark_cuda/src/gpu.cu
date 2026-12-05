// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

// gpu.cu: the NanoVDB side of the benchmark (see gpu.h). Every timed region starts after cudaDeviceSynchronize() and
// ends after the operator has synchronized, so it is the wall-clock time of complete GPU work. All allocations use the
// operators' default resource (cudaMallocAsync on the device's default memory pool), as a caller gets by default.
// A CUDA call that fails ends the process with the CUDA error code as its exit status (NanoVDB's cudaCheck): 2 when
// an allocation does not fit in device memory. The run script reads that status; nothing here catches it.
#include "gpu.h"

#include <nanovdb/NanoVDB.h>
#include <nanovdb/cuda/Buffer.h>
#include <nanovdb/tools/cuda/CSG.cuh>
#include <nanovdb/tools/cuda/ConnectedComponents.cuh>
#include <nanovdb/tools/cuda/LevelSetTracker.cuh>
#include <nanovdb/tools/cuda/MeshToSDF.cuh>
#include <nanovdb/tools/cuda/PartitionGrid.cuh>
#include <nanovdb/tools/cuda/PointsToGrid.cuh>
#include <nanovdb/tools/cuda/PropagateSign.cuh>
#include <nanovdb/tools/cuda/PruneGrid.cuh>

#include "../../ex_mean_curvature_flow_cuda/MeanCurvature.cuh"

#include <iostream>
#include <sstream>
#include <nanovdb/util/cuda/DeviceGridTraits.cuh>

namespace bench {

using BuildT  = nanovdb::ValueOnIndex;
using GridT   = nanovdb::NanoGrid<BuildT>;
using TraitsT = nanovdb::util::cuda::DeviceGridTraits<BuildT>;
template <typename T>
using DeviceBufferT = nanovdb::cuda::Buffer<T>;

namespace {

__global__ void busyKernel(float* sink, int iterations)
{
    float a = float(threadIdx.x) * 1e-3f;
    for (int i = 0; i < iterations; ++i) a = fmaf(a, 1.0001f, 1e-7f);
    if (a == 12345.f) sink[0] = a; // never true; keeps the loop from being removed
}

cudaMemPool_t defaultPool()
{
    int           device = 0;
    cudaMemPool_t pool;
    cudaCheck(cudaGetDevice(&device));
    cudaCheck(cudaDeviceGetDefaultMemPool(&pool, device));
    return pool;
}

/// @brief Bytes in use in the default memory pool: the largest number since the last reset.
uint64_t poolPeakBytes()
{
    cuuint64_t bytes = 0;
    cudaCheck(cudaMemPoolGetAttribute(defaultPool(), cudaMemPoolAttrUsedMemHigh, &bytes));
    return uint64_t(bytes);
}

void resetPoolPeak()
{
    cuuint64_t zero = 0; // setting the high-water mark to 0 resets it to the bytes in use now
    cudaCheck(cudaMemPoolSetAttribute(defaultPool(), cudaMemPoolAttrUsedMemHigh, &zero));
}

template <typename T>
std::vector<T> download(const void* device, size_t count)
{
    std::vector<T> host(count);
    if (count) cudaCheck(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

/// @brief A band on the device: the grid and its distances.
struct DeviceBand
{
    DeviceBufferT<std::byte> gridBytes;
    DeviceBufferT<float>     sdf;
    const GridT*             grid;

    explicit DeviceBand(const Band& band)
        : gridBytes(cudaStream_t(0), band.grid.size(), nanovdb::cuda::noInit), sdf(cudaStream_t(0), band.sdf.size(), nanovdb::cuda::noInit)
    {
        cudaCheck(cudaMemcpy(gridBytes.data(), band.grid.data(), band.grid.size(), cudaMemcpyHostToDevice));
        cudaCheck(cudaMemcpy(sdf.data(), band.sdf.data(), band.sdf.size() * sizeof(float), cudaMemcpyHostToDevice));
        grid = reinterpret_cast<const GridT*>(gridBytes.data());
    }
};

/// @brief One call of @a work that is not timed, then @a runs timed ones, after 2 s of load on the GPU. Returns the
///        milliseconds of every timed call and raises @a peakBytes to the most device memory a call had in use.
template <typename WorkT>
std::vector<double> timedRuns(int runs, uint64_t& peakBytes, WorkT work)
{
    std::vector<double> ms;
    gpuBusy(2000.0);
    for (int run = -1; run < runs; ++run) {
        cudaCheck(cudaDeviceSynchronize());
        resetPoolPeak();
        const auto start = Clock::now();
        work();
        cudaCheck(cudaDeviceSynchronize());
        if (run >= 0) ms.push_back(msSince(start));
        peakBytes = std::max(peakBytes, poolPeakBytes());
    }
    return ms;
}

/// @brief The mask, per leaf, of the voxels with the label @a label: 32 threads per leaf.
__global__ void labelMaskKernel(const GridT* grid, const uint32_t* labels, uint32_t label, nanovdb::Mask<3>* masks, uint32_t leafCount)
{
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= size_t(leafCount) * 32) return;
    const uint32_t leafID = uint32_t(tid / 32), lane = uint32_t(tid % 32);
    const auto&    leaf = grid->tree().template getFirstNode<0>()[leafID];
    auto hasLabel = [&](uint32_t n) { return leaf.isActive(n) && labels[leaf.getValue(n)] == label; };
    for (uint32_t w = 0; w < nanovdb::Mask<3>::WORD_COUNT; ++w) {
        const uint64_t low  = __ballot_sync(0xFFFFFFFFu, hasLabel(w * 64 + lane));
        const uint64_t high = __ballot_sync(0xFFFFFFFFu, hasLabel(w * 64 + 32 + lane));
        if (lane == 0) masks[leafID].words()[w] = low | high << 32;
    }
}

template <typename HandleT>
std::vector<char> downloadGrid(const HandleT& handle) { return download<char>(handle.buffer().data(), handle.buffer().size()); }

std::vector<uint64_t> largestFirst(std::vector<uint64_t> counts)
{
    std::sort(counts.rbegin(), counts.rend());
    return counts;
}

// The level-set operators work on a LevelSetTracker::State: the grid, its values and the invert masks of PropagateSign.
using ResourceT = nanovdb::cuda::DeviceResource;
using TrackerT  = nanovdb::tools::cuda::LevelSetTracker<BuildT, float, ResourceT>;
using StateT    = TrackerT::State;

/// @brief Item i: the value of voxel i of a list, written at that voxel's index in the grid.
struct FillFromListFunctor
{
    __device__ void operator()(size_t i, const GridT* grid, const nanovdb::Coord* coords, const float* values, float* phi) const
    {
        const auto* leaf = grid->tree().root().probeLeaf(coords[i]);
        phi[leaf->getValue(nanovdb::NanoLeaf<BuildT>::CoordToOffset(coords[i]))] = values[i];
    }
};

/// @brief The grid and the values of a voxel list on the device: what a LevelSetTracker is constructed from.
std::pair<TrackerT::HandleT, TrackerT::BufferT<float>> gridAndValues(const VoxelList& list)
{
    static_assert(sizeof(nanovdb::Coord) == sizeof(list.coords[0]));
    const nanovdb::cuda::ResourceRef<ResourceT> ref(nanovdb::cuda::default_resource<ResourceT>());
    const size_t count = list.coords.size();
    TrackerT::BufferT<nanovdb::Coord> coords(cudaStream_t(0), ref, count, nanovdb::cuda::noInit);
    TrackerT::BufferT<float>          values(cudaStream_t(0), ref, count, nanovdb::cuda::noInit);
    cudaCheck(cudaMemcpy(coords.data(), list.coords.data(), count * sizeof(nanovdb::Coord), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(values.data(), list.values.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    auto handle = nanovdb::tools::cuda::voxelsToGrid<BuildT, nanovdb::Coord*, nanovdb::cuda::ResourceRef<ResourceT>>(
        coords.data(), count, list.voxelSize, cudaStream_t(0), ref);
    const GridT* grid = handle.template deviceGrid<BuildT>();
    if (TraitsT::getTreeData(grid).mVoxelCount != count) throw std::runtime_error("a voxel list names a voxel twice");
    TrackerT::BufferT<float> phi(cudaStream_t(0), ref, count + 1, nanovdb::cuda::noInit);
    nanovdb::util::cuda::lambdaKernel<<<nanovdb::util::cuda::blocksPerGrid(count, 128), 128>>>(
        count, FillFromListFunctor(), grid, coords.data(), values.data(), phi.data());
    cudaCheckError();
    cudaCheck(cudaDeviceSynchronize());
    return {std::move(handle), std::move(phi)};
}

/// @brief The level set of a voxel list, with its invert masks (the constructor of the tracker runs PropagateSign).
StateT makeState(const VoxelList& list)
{
    auto [handle, phi] = gridAndValues(list);
    TrackerT tracker(std::move(handle), std::move(phi), list.background);
    return tracker.release();
}

Band downloadBand(const StateT& state)
{
    return Band{download<char>(state.grid.buffer().data(), state.grid.buffer().size()), download<float>(state.phi.data(), state.phi.size())};
}

template <typename BufferT>
bool sameBytes(const BufferT& a, const BufferT& b)
{
    return a.size() == b.size() && download<char>(a.data(), a.size_bytes()) == download<char>(b.data(), b.size_bytes());
}

} // namespace

std::string gpuDescription()
{
    int            device = 0;
    cudaDeviceProp properties;
    cudaCheck(cudaGetDevice(&device));
    cudaCheck(cudaGetDeviceProperties(&properties, device));
    return std::string(properties.name) + ", " + std::to_string(properties.totalGlobalMem >> 20) + " MiB";
}

void gpuBusy(double ms)
{
    static DeviceBufferT<float> sink(cudaStream_t(0), 1, nanovdb::cuda::noInit);
    int device = 0, multiprocessors = 0;
    cudaCheck(cudaGetDevice(&device));
    cudaCheck(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
    const auto start = Clock::now();
    while (msSince(start) < ms) {
        busyKernel<<<multiprocessors * 8, 256>>>(sink.data(), 1 << 16);
        cudaCheck(cudaDeviceSynchronize());
    }
}

MeshToSdfRuns runMeshToSdf(const Mesh& mesh, double voxelSize, float band, bool ballCertification, bool solidNesting, int runs, bool keepOutput)
{
    using ConverterT = nanovdb::tools::cuda::MeshToSDF<BuildT>;
    static_assert(sizeof(nanovdb::Vec3f) == sizeof(mesh.points[0]) && sizeof(nanovdb::Vec3i) == sizeof(mesh.triangles[0]));
    MeshToSdfRuns result;
    gpuBusy(2000.0);
    {
        // The mesh on the device: the input, uploaded outside the timed runs.
        DeviceBufferT<nanovdb::Vec3f> points(cudaStream_t(0), mesh.points.size(), nanovdb::cuda::noInit);
        DeviceBufferT<nanovdb::Vec3i> triangles(cudaStream_t(0), mesh.triangles.size(), nanovdb::cuda::noInit);
        cudaCheck(cudaDeviceSynchronize());
        const auto uploadStart = Clock::now();
        cudaCheck(cudaMemcpy(points.data(), mesh.points.data(), points.size_bytes(), cudaMemcpyHostToDevice));
        cudaCheck(cudaMemcpy(triangles.data(), mesh.triangles.data(), triangles.size_bytes(), cudaMemcpyHostToDevice));
        result.uploadMs  = msSince(uploadStart);
        result.meshBytes = points.size_bytes() + triangles.size_bytes();

        nanovdb::Map map;
        map.set(voxelSize, nanovdb::Vec3d(0.0), 1.0);
        for (int run = -1; run < runs; ++run) { // run -1 is the warm-up
            cudaCheck(cudaDeviceSynchronize());
            resetPoolPeak();
            const auto start = Clock::now();
            ConverterT converter(points.data(), uint32_t(mesh.points.size()), triangles.data(), uint32_t(mesh.triangles.size()), map);
            converter.setNarrowBandWidth(band);
            converter.setBarrierSigning(ballCertification ? ConverterT::BarrierSigning::Ball : ConverterT::BarrierSigning::Heuristic);
            if (solidNesting) converter.setNestingRule(ConverterT::NestingRule::Solid);
            auto [handle, sdf] = converter.getHandleAndSDF(); // synchronizes before it returns
            const double sdfMs = msSince(start);

            const auto* grid = handle.template deviceGrid<BuildT>();
            const auto  tree = TraitsT::getTreeData(grid);
            DeviceBufferT<nanovdb::Mask<3>> leafMasks(cudaStream_t(0), tree.mNodeCount[0], nanovdb::cuda::noInit);
            DeviceBufferT<nanovdb::Mask<4>> lowerMasks(cudaStream_t(0), tree.mNodeCount[1], nanovdb::cuda::noInit);
            DeviceBufferT<nanovdb::Mask<5>> upperMasks(cudaStream_t(0), tree.mNodeCount[2], nanovdb::cuda::noInit);
            auto rootOrigins = nanovdb::tools::cuda::PropagateSign<BuildT>(grid, reinterpret_cast<const float*>(sdf.data()))
                                   .propagate(leafMasks.data(), lowerMasks.data(), upperMasks.data()).first;
            cudaCheck(cudaDeviceSynchronize());
            const double totalMs = msSince(start);

            if (run >= 0) result.sdfMs.push_back(sdfMs), result.totalMs.push_back(totalMs);
            result.peakBytes    = std::max(result.peakBytes, poolPeakBytes());
            result.activeVoxels = tree.mVoxelCount;
            result.leaves       = tree.mNodeCount[0];
            if (result.activeVoxels > 1000000000ull) runs = std::min(runs, 3);
            if (keepOutput && run == runs - 1) {
                result.grid = download<char>(handle.buffer().data(), handle.buffer().size());
                result.sdf  = download<float>(sdf.data(), sdf.size_bytes() / sizeof(float));
            }
        }
    }
    return result;
}

std::vector<std::pair<std::string, double>> meshToSdfStages(const Mesh& mesh, double voxelSize, float band, bool ballCertification, bool solidNesting)
{
    using ConverterT = nanovdb::tools::cuda::MeshToSDF<BuildT>;
    DeviceBufferT<nanovdb::Vec3f> points(cudaStream_t(0), mesh.points.size(), nanovdb::cuda::noInit);
    DeviceBufferT<nanovdb::Vec3i> triangles(cudaStream_t(0), mesh.triangles.size(), nanovdb::cuda::noInit);
    cudaCheck(cudaMemcpy(points.data(), mesh.points.data(), points.size_bytes(), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(triangles.data(), mesh.triangles.data(), triangles.size_bytes(), cudaMemcpyHostToDevice));
    nanovdb::Map map;
    map.set(voxelSize, nanovdb::Vec3d(0.0), 1.0);

    // The converter writes "<stage> ... completed in <t> milliseconds" per stage to std::cerr: collected here.
    std::ostringstream text;
    std::streambuf*    cerrBuffer = std::cerr.rdbuf(text.rdbuf());
    gpuBusy(2000.0);
    {
        ConverterT converter(points.data(), uint32_t(mesh.points.size()), triangles.data(), uint32_t(mesh.triangles.size()), map);
        converter.setNarrowBandWidth(band);
        converter.setBarrierSigning(ballCertification ? ConverterT::BarrierSigning::Ball : ConverterT::BarrierSigning::Heuristic);
        if (solidNesting) converter.setNestingRule(ConverterT::NestingRule::Solid);
        converter.setVerbose(1);
        auto output = converter.getHandleAndSDF();
    }
    std::cerr.rdbuf(cerrBuffer);

    std::vector<std::pair<std::string, double>> stages;
    std::istringstream lines(text.str());
    for (std::string line; std::getline(lines, line);) {
        const size_t dots = line.find(" ... completed in ");
        if (dots == std::string::npos) continue;
        stages.emplace_back(line.substr(0, dots), std::atof(line.c_str() + dots + 18));
    }
    return stages;
}

Band convertToBand(const Mesh& mesh, double voxelSize, float band)
{
    const MeshToSdfRuns runs = runMeshToSdf(mesh, voxelSize, band, true, false, 0, true);
    return Band{runs.grid, runs.sdf};
}

ConnectedComponentsRuns runConnectedComponents(const Band& band, int runs)
{
    using nanovdb::tools::cuda::ConnectedComponents;
    ConnectedComponentsRuns result;
    const DeviceBand input(band);
    result.ms = timedRuns(runs, result.peakBytes, [&] { auto labels = ConnectedComponents<BuildT>(input.grid).getVoxelLabelsAndCount(); });

    // The voxels of every component, counted on the host.
    auto [labels, count] = ConnectedComponents<BuildT>(input.grid).getVoxelLabelsAndCount();
    const std::vector<uint32_t> hostLabels = download<uint32_t>(labels.data(), labels.size());
    std::vector<uint64_t> voxels(count, 0);
    for (size_t k = 1; k < hostLabels.size(); ++k) ++voxels[hostLabels[k]]; // slot 0 is the background
    result.componentVoxels = largestFirst(voxels);
    return result;
}

PartitionRuns runPartition(const Band& band, int runs)
{
    using nanovdb::tools::cuda::ConnectedComponents;
    using nanovdb::tools::cuda::PartitionGrid;
    using nanovdb::tools::cuda::PruneGrid;
    PartitionRuns result;
    const DeviceBand input(band);
    const uint32_t   leafCount = TraitsT::getTreeData(input.grid).mNodeCount[0];

    result.labelAndPartitionMs = timedRuns(runs, result.peakBytes, [&] {
        auto [labels, count] = ConnectedComponents<BuildT>(input.grid).getVoxelLabelsAndCount();
        auto grids = PartitionGrid<BuildT>(input.grid).build(labels.data(), count);
    });

    // The same labels for PartitionGrid alone and for one PruneGrid per label. (A lambda cannot capture a structured
    // binding, hence the two names.)
    auto labelsAndCount = ConnectedComponents<BuildT>(input.grid).getVoxelLabelsAndCount();
    const auto&    labels = labelsAndCount.first;
    const uint32_t count  = labelsAndCount.second;
    uint64_t unusedPeak = 0;
    result.partitionMs = timedRuns(runs, unusedPeak, [&] { auto grids = PartitionGrid<BuildT>(input.grid).build(labels.data(), count); });

    DeviceBufferT<nanovdb::Mask<3>> mask(cudaStream_t(0), leafCount, nanovdb::cuda::noInit);
    const uint32_t blocks = uint32_t((uint64_t(leafCount) * 32 + 127) / 128);
    auto pruneEach = [&] {
        std::vector<decltype(PruneGrid<BuildT>(input.grid, mask.data()).build())> grids;
        for (uint32_t label = 0; label < count; ++label) {
            labelMaskKernel<<<blocks, 128>>>(input.grid, labels.data(), label, mask.data(), leafCount);
            cudaCheckError();
            grids.push_back(PruneGrid<BuildT>(input.grid, mask.data()).build());
        }
        return grids;
    };
    result.pruneEachMs = timedRuns(runs, unusedPeak, [&] { auto grids = pruneEach(); });

    auto partitioned = PartitionGrid<BuildT>(input.grid).build(labels.data(), count);
    auto pruned      = pruneEach();
    std::vector<uint64_t> voxels;
    result.pruneMatchesPartition = pruned.size() == partitioned.size();
    for (size_t l = 0; l < partitioned.size(); ++l) {
        voxels.push_back(TraitsT::getTreeData(partitioned[l].template deviceGrid<BuildT>()).mVoxelCount);
        if (result.pruneMatchesPartition) result.pruneMatchesPartition = downloadGrid(pruned[l]) == downloadGrid(partitioned[l]);
    }
    result.gridVoxels = largestFirst(voxels);
    return result;
}

PropagateSignRuns runPropagateSign(const Band& band, int runs)
{
    PropagateSignRuns result;
    const DeviceBand input(band);
    const auto       tree = TraitsT::getTreeData(input.grid);
    DeviceBufferT<nanovdb::Mask<3>> leafMasks(cudaStream_t(0), tree.mNodeCount[0], nanovdb::cuda::noInit);
    DeviceBufferT<nanovdb::Mask<4>> lowerMasks(cudaStream_t(0), tree.mNodeCount[1], nanovdb::cuda::noInit);
    DeviceBufferT<nanovdb::Mask<5>> upperMasks(cudaStream_t(0), tree.mNodeCount[2], nanovdb::cuda::noInit);
    auto propagate = [&] {
        return nanovdb::tools::cuda::PropagateSign<BuildT>(input.grid, input.sdf.data()).propagate(leafMasks.data(), lowerMasks.data(), upperMasks.data()).first;
    };
    result.ms = timedRuns(runs, result.peakBytes, [&] { auto rootOrigins = propagate(); });

    result.masks.rootOrigins = propagate().size();
    result.masks.leaf  = download<uint64_t>(leafMasks.data(), leafMasks.size() * 8);
    result.masks.lower = download<uint64_t>(lowerMasks.data(), lowerMasks.size() * 64);
    result.masks.upper = download<uint64_t>(upperMasks.data(), upperMasks.size() * 512);
    return result;
}

std::array<CsgOperationRuns, 3> runCsg(const VoxelList& a, const VoxelList& b, int runs)
{
    using namespace nanovdb::tools::cuda;
    const StateT stateA = makeState(a), stateB = makeState(b);
    const float  background = a.background;
    auto bitwise = [&](int operation) {
        return operation == 0 ? csgUnion<BuildT, float, ResourceT>(stateA, stateB)
             : operation == 1 ? csgIntersection<BuildT, float, ResourceT>(stateA, stateB)
                              : csgDifference<BuildT, float, ResourceT>(stateA, stateB);
    };
    auto baseline = [&](int operation) {
        return operation == 0 ? csgUnionPropagateSign<BuildT, float, ResourceT>(stateA, stateB, background)
             : operation == 1 ? csgIntersectionPropagateSign<BuildT, float, ResourceT>(stateA, stateB, background)
                              : csgDifferencePropagateSign<BuildT, float, ResourceT>(stateA, stateB, background);
    };
    std::array<CsgOperationRuns, 3> result;
    for (int operation = 0; operation < 3; ++operation) {
        CsgOperationRuns& r = result[operation];
        r.bitwiseMs  = timedRuns(runs, r.bitwisePeakBytes, [&] { auto out = bitwise(operation); });
        r.baselineMs = timedRuns(runs, r.baselinePeakBytes, [&] { auto out = baseline(operation); });
        const StateT x = bitwise(operation), y = baseline(operation);
        r.baselineIdentical = download<char>(x.grid.buffer().data(), x.grid.buffer().size()) == download<char>(y.grid.buffer().data(), y.grid.buffer().size()) &&
                              sameBytes(x.phi, y.phi) && sameBytes(x.leafMasks, y.leafMasks) && sameBytes(x.lowerMasks, y.lowerMasks) &&
                              sameBytes(x.upperMasks, y.upperMasks);
        r.result = downloadBand(x);
        r.resultMasks.leaf  = download<uint64_t>(x.leafMasks.data(), x.leafMasks.size() * 8);
        r.resultMasks.lower = download<uint64_t>(x.lowerMasks.data(), x.lowerMasks.size() * 64);
        r.resultMasks.upper = download<uint64_t>(x.upperMasks.data(), x.upperMasks.size() * 512);
        r.resultMasks.rootOrigins = x.rootOrigins.size();
    }
    return result;
}

std::array<CsgStages, 3> csgStages(const VoxelList& a, const VoxelList& b)
{
    using namespace nanovdb::tools::cuda;
    const StateT stateA = makeState(a), stateB = makeState(b);
    const float  background = a.background;
    ResourceT&   resource = nanovdb::cuda::default_resource<ResourceT>();
    // An operation writes "<stage> ... completed in <t> milliseconds" per stage to std::cerr: collected here.
    auto stagesOf = [](auto operation) {
        std::ostringstream text;
        std::streambuf*    cerrBuffer = std::cerr.rdbuf(text.rdbuf());
        { auto out = operation(); }
        std::cerr.rdbuf(cerrBuffer);
        std::vector<std::pair<std::string, double>> stages;
        std::istringstream lines(text.str());
        for (std::string line; std::getline(lines, line);) {
            const size_t dots = line.find(" ... completed in ");
            if (dots != std::string::npos) stages.emplace_back(line.substr(0, dots), std::atof(line.c_str() + dots + 18));
        }
        return stages;
    };
    std::array<CsgStages, 3> result;
    gpuBusy(2000.0);
    for (int op = 0; op < 3; ++op) {
        result[op].bitwise = stagesOf([&] {
            return op == 0 ? csgUnion<BuildT, float, ResourceT>(stateA, stateB, 0, resource, 1)
                 : op == 1 ? csgIntersection<BuildT, float, ResourceT>(stateA, stateB, 0, resource, 1)
                           : csgDifference<BuildT, float, ResourceT>(stateA, stateB, 0, resource, false, 1);
        });
        result[op].baseline = stagesOf([&] {
            return op == 0 ? csgUnionPropagateSign<BuildT, float, ResourceT>(stateA, stateB, background, 0, resource, 1)
                 : op == 1 ? csgIntersectionPropagateSign<BuildT, float, ResourceT>(stateA, stateB, background, 0, resource, 1)
                           : csgDifferencePropagateSign<BuildT, float, ResourceT>(stateA, stateB, background, 0, resource, 1);
        });
    }
    return result;
}

TrackRuns runTrack(const VoxelList& input, float normStep, int normCount, int runs)
{
    // track() changes its level set, so every call gets a tracker of its own, made outside the timed region.
    auto makeTracker = [&] {
        auto [handle, phi] = gridAndValues(input);
        TrackerT tracker(std::move(handle), std::move(phi), input.background);
        tracker.setNormStep(normStep), tracker.setNormCount(normCount);
        return tracker;
    };
    TrackRuns result;
    gpuBusy(2000.0);
    for (int run = -1; run < runs; ++run) {
        TrackerT tracker = makeTracker();
        cudaCheck(cudaDeviceSynchronize());
        resetPoolPeak();
        const auto start = Clock::now();
        tracker.track();
        cudaCheck(cudaDeviceSynchronize());
        if (run >= 0) result.trackMs.push_back(msSince(start));
        result.peakBytes = std::max(result.peakBytes, poolPeakBytes());
        if (run == runs - 1) result.result = downloadBand(tracker.release());
    }
    for (int run = -1; run < runs; ++run) {
        TrackerT tracker = makeTracker();
        cudaCheck(cudaDeviceSynchronize());
        const auto start = Clock::now();
        tracker.dilate();
        cudaCheck(cudaDeviceSynchronize());
        const double dilated = msSince(start);
        tracker.normalize();
        cudaCheck(cudaDeviceSynchronize());
        const double normalized = msSince(start);
        tracker.prune(input.background);
        cudaCheck(cudaDeviceSynchronize());
        const double pruned = msSince(start);
        if (run >= 0) result.dilateMs.push_back(dilated), result.normalizeMs.push_back(normalized - dilated), result.pruneMs.push_back(pruned - normalized);
    }
    return result;
}

CurvatureRuns runMeanCurvatureStep(const VoxelList& input, float normStep, int normCount, int runs)
{
    CurvatureRuns result;
    gpuBusy(2000.0);
    for (int run = -1; run < runs; ++run) {
        StateT state = makeState(input); // the step consumes its level set: a new one per call, outside the time
        cudaCheck(cudaDeviceSynchronize());
        resetPoolPeak();
        const auto start = Clock::now();
        TrackerT::BufferT<float> moved = curvature::meanCurvatureStep<TrackerT>(state, input.background, float(input.voxelSize), 1.f / 3.f, false);
        TrackerT tracker(std::move(state.grid), std::move(moved), input.background);
        tracker.setNormStep(normStep), tracker.setNormCount(normCount);
        tracker.track();
        cudaCheck(cudaDeviceSynchronize());
        if (run >= 0) result.ms.push_back(msSince(start));
        result.peakBytes = std::max(result.peakBytes, poolPeakBytes());
        if (run == runs - 1) result.result = downloadBand(tracker.release());
    }
    return result;
}

} // namespace bench
