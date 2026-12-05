// Copyright Contributors to the OpenVDB Project
// SPDX-License-Identifier: Apache-2.0

// gpu.h: the NanoVDB side of the benchmark (gpu.cu, compiled by nvcc), called by the drivers, which are compiled by
// the host compiler with OpenVDB. Plain C++ in and out: host vectors and times.
#pragma once

#include "common.h"

#include <cstdint>
#include <string>
#include <vector>

namespace bench {

/// @brief The name of the GPU and its memory in MiB, for the log.
std::string gpuDescription();

/// @brief Keeps every multiprocessor of the GPU busy for about @a ms milliseconds, so that the timed block that
///        follows does not start from the idle state.
void gpuBusy(double ms);

/// @brief Timed runs of MeshToSDF followed by PropagateSign on one mesh.
struct MeshToSdfRuns
{
    std::vector<double> sdfMs;            // per timed run: MeshToSDF, constructor and getHandleAndSDF()
    std::vector<double> totalMs;          // per timed run: the same, then PropagateSign (its masks allocated inside)
    double              uploadMs = 0;     // one host-to-device copy of the mesh; not part of the times above
    uint64_t            activeVoxels = 0, leaves = 0;
    uint64_t            peakBytes = 0;    // largest number of bytes in use in the CUDA memory pool during a run, the mesh included
    uint64_t            meshBytes = 0;    // the mesh's share of it
    std::vector<char>   grid;             // the last run's grid buffer and distances, if asked for
    std::vector<float>  sdf;
};

/// @note A conversion that does not fit in device memory ends the process with exit status 2 (see gpu.cu).
/// @param voxelSize world size of a voxel   @param band half-width of the narrow band, in voxels
/// @param ballCertification the signing mode: ball certification, or the heuristic
/// @param solidNesting the nesting rule: NestingRule::Solid, or the converter's default (EvenOdd)
/// @param runs timed runs, after one that is not timed; at most 3 of them if the band has more than a billion voxels
/// @param keepOutput copy the last output to the host
MeshToSdfRuns runMeshToSdf(const Mesh& mesh, double voxelSize, float band, bool ballCertification, bool solidNesting, int runs, bool keepOutput);

/// @brief The stages of one MeshToSDF conversion with the milliseconds of each, as the converter's own timers give
///        them (setVerbose): the device is synchronized after every stage, so these times are not part of a total.
std::vector<std::pair<std::string, double>> meshToSdfStages(const Mesh& mesh, double voxelSize, float band, bool ballCertification, bool solidNesting);

/// @brief The narrow band a mesh converts to, on the host: the input of the operators that start from voxels.
struct Band
{
    std::vector<char>  grid; // the bytes of a NanoVDB ValueOnIndex grid
    std::vector<float> sdf;  // slot 0 the background, slot k the signed distance of the active voxel with index k
};

/// @brief MeshToSDF with ball certification, not timed.
Band convertToBand(const Mesh& mesh, double voxelSize, float band);

/// @brief Timed runs of ConnectedComponents on the active voxels of a band.
struct ConnectedComponentsRuns
{
    std::vector<double>   ms;              // per timed run: constructor and getVoxelLabelsAndCount()
    uint64_t              peakBytes = 0;   // device memory in use at most during a run, the grid included
    std::vector<uint64_t> componentVoxels; // the voxel count of every component, largest first
};
ConnectedComponentsRuns runConnectedComponents(const Band& band, int runs);

/// @brief Timed runs of the partition of a band into one grid per connected component.
struct PartitionRuns
{
    std::vector<double>   labelAndPartitionMs; // per timed run: ConnectedComponents, then PartitionGrid
    std::vector<double>   partitionMs;         // per timed run: PartitionGrid on labels computed before
    std::vector<double>   pruneEachMs;         // per timed run: for every label, its mask and one PruneGrid, on the same labels
    uint64_t              peakBytes = 0;       // of a run of ConnectedComponents, then PartitionGrid
    std::vector<uint64_t> gridVoxels;          // the voxel count of every grid of PartitionGrid, largest first
    bool                  pruneMatchesPartition = false; // every PruneGrid output byte-identical to PartitionGrid's
};
PartitionRuns runPartition(const Band& band, int runs);

/// @brief The invert masks of PropagateSign as 64-bit words: a bit that is on marks an inactive voxel of a leaf, or
///        a slot without a child of a lower or an upper node, as inside.
struct InvertMasks
{
    std::vector<uint64_t> leaf, lower, upper; // 8, 64 and 512 words per node
    uint64_t              rootOrigins = 0;    // the number of root-level regions marked as inside
};

/// @brief Timed runs of PropagateSign on a band, and its invert masks.
struct PropagateSignRuns
{
    std::vector<double> ms;            // per timed run: constructor and propagate(), the masks allocated before
    uint64_t            peakBytes = 0;
    InvertMasks         masks;
};
PropagateSignRuns runPropagateSign(const Band& band, int runs);

/// @brief A narrow-band level set as the list of its voxels: the form in which the level-set operators get their input,
///        so that the same voxels can be handed to OpenVDB.
struct VoxelList
{
    std::vector<std::array<int32_t, 3>> coords;
    std::vector<float>                  values;     // signed distances, world units
    double                              voxelSize = 1.0;
    float                               background = 3.f; // the magnitude outside the band, world units
};

/// @brief Timed runs of one Boolean operation in its two NanoVDB forms.
struct CsgOperationRuns
{
    std::vector<double> bitwiseMs;       // per timed run: csgUnion, csgIntersection or csgDifference
    std::vector<double> baselineMs;      // per timed run: the same operation through MergeGrids, PruneGrid and PropagateSign
    uint64_t            bitwisePeakBytes = 0, baselinePeakBytes = 0; // device memory in use at most, the two inputs included
    bool                baselineIdentical = false; // grid, values and invert masks of the two results byte-identical
    Band                result;          // the result of the bitwise form
    InvertMasks         resultMasks;
};

/// @brief Union, intersection and difference (in this order) of the level sets @a a and @a b, which share the voxel
///        size and the background.
std::array<CsgOperationRuns, 3> runCsg(const VoxelList& a, const VoxelList& b, int runs);

/// @brief The stages of one more call of each Boolean operation (union, intersection, difference, in this order) in
///        its two NanoVDB forms, with the milliseconds of each stage as the operation's own timers give them (its
///        argument verbose): the device is waited for after every stage, so these times are not parts of a total.
struct CsgStages
{
    std::vector<std::pair<std::string, double>> bitwise, baseline;
};
std::array<CsgStages, 3> csgStages(const VoxelList& a, const VoxelList& b);

/// @brief Timed runs of LevelSetTracker on a level set.
struct TrackRuns
{
    std::vector<double> trackMs;                        // per timed run: track()
    std::vector<double> dilateMs, normalizeMs, pruneMs; // per timed run: its three parts, called one after the other on a level set of their own
    uint64_t            peakBytes = 0;                  // of a run of track(), the level set included
    Band                result;                         // the level set after track()
};

/// @param normStep pseudo-time step of normalize() in voxels   @param normCount steps per normalize()
TrackRuns runTrack(const VoxelList& input, float normStep, int normCount, int runs);

/// @brief Timed runs of one step of motion by mean curvature without volume preservation, followed by track(), as
///        the mean curvature flow example does a step: curvature::meanCurvatureStep, a LevelSetTracker constructed
///        on the moved values, track().
struct CurvatureRuns
{
    std::vector<double> ms;
    uint64_t            peakBytes = 0;
    Band                result; // the level set after the step
};
CurvatureRuns runMeanCurvatureStep(const VoxelList& input, float normStep, int normCount, int runs);

} // namespace bench
