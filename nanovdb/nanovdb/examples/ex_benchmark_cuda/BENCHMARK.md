# Benchmark

Written by `scripts/report.py` from `2026-12-03_rtx5090.log`; do not edit. The plan and the rules of the comparison are in `BENCHMARK_DESIGN.md`. Times are medians of the timed runs, with the smallest and the largest in brackets. NanoVDB runs on the GPU and OpenVDB on the CPU of the same machine, with all its cores; a ratio of two times is a statement about these two devices.

## Machine and build

```
2026-12-02T22:00:29-06:00 host=esifakis-fct2250 os="Ubuntu 24.04.5 LTS" kernel=6.17.0-1033-oem
gpu="NVIDIA GeForce RTX 5090" gpu_memory_MiB=32607 driver=595.112.07 gpu_power_limit_W=575.00
cpu="Intel(R) Core(TM) Ultra 9 285K" cpu_threads=24 ram_GB=125
commit=a999efe5e6ec9aa2eeafc09fe7769d4a3dd37758-with-uncommitted-changes-of-2026-12-03
build: nvcc="Cuda compilation tools, release 12.9, V12.9.86"
build: host_compiler="g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0"
build: nvcc_flags="-std=c++17 --extended-lambda -O3 -DNDEBUG -arch=sm_120 "
build: host_flags="-std=c++17 -O3 -DNDEBUG"
build: openvdb_root="/home/jaehyunlee/bench_pkg/openvdb_install"
build: memory_allocator="none linked: the C library's malloc on both sides"
build: examples_nvcc="Cuda compilation tools, release 12.9, V12.9.86"
build: examples_nvcc_flags="-std=c++17 --extended-lambda -O3 -DNDEBUG -arch=sm_120 "
command: /home/jaehyunlee/holistic_pkg/nanovdb/nanovdb/examples/ex_benchmark_cuda/scripts/run.py --hydra /home/jaehyunlee/bench_pkg/inputs/hydra_220.obj --pile /home/jaehyunlee/bin_pkg/scenes/big.soup.bin --hydra-scene /home/jaehyunlee/hydra_pkg/plan/scene.txt --city-scene /home/jaehyunlee/city_ball_pkg/nanovdb/nanovdb/examples/ex_fluid_city_flood_cuda/output/flood --work /home/jaehyunlee/holistic_pkg/work --out /home/jaehyunlee/holistic_pkg/results/raw.log
cpu_temp_file=/sys/class/hwmon/hwmon5/temp1_input cpu_temp_C_at_start=37 cpu_temp_max_C=47 (the temperature at the start plus 10)
gpu_throttle_counters=available cpu_package_throttle_time=available
```

## Examples

Each example run again for this table. The time is that of the computation alone: no file is read or written and nothing is copied to the host inside it. A simulation runs once and has its total and its time per step; a construction has the median of its timed runs, with the smallest and the largest in brackets. Memory is the most device memory in use during the time.

| Example | What the time covers | Input | Active voxels of the result | Steps or runs | Time | Per step | Peak device memory, MiB |
|---|---|---|---|---|---|---|---|
| Mesh pile | `MeshToSDF` + `PropagateSign` of the assembled scene | 104,428,862 triangles | 1,416,920,079 | 3 runs | 6,456 (6,452 to 6,498) ms |  | 30524.6 |
| Hydra | the assembly: 17 conversions, 17 sign propagations, 8 intersections, 8 unions | 23,366,288 triangles, 1024 voxels along the body | 41,281,855 | 5 runs | 1,147.6 (1,145.3 to 1,149.7) ms |  | 1726 |
| Mean curvature flow of the hydra | the steps: curvature motion with volume preservation, `track()` | 45,809,720 active voxels | 12,264,447 at the end, 45,809,720 at most | 248,000 steps | 1.30 h | 18.857 ms | 847 |
| City flood | the steps: advection, band update, domain rebuild, pressure, extrapolation, end-of-step rule | 9,327,260 voxels of the water's band, 57,635,860 of the domain | band 70,303,715 at the end, 70,303,715 at most; domain 136,751,545, 136,751,545 | 13,788 steps | 4.52 h | 1181.4 ms | 17196 (the solids' level set not counted) |

| Example | Time per stage |
|---|---|
| Hydra | mesh to sdf models 1,078.377, mesh to sdf cutters 36.593, sign propagation 1.305, intersections 11.499, unions 19.772 (ms per assembly, medians) |
| Mean curvature flow of the hydra | curvature 4.106, sign propagation 0.137, track 14.560 (ms per step, from a second run with timers between the stages, which took 1.30 h) |
| City flood | advection 400.848, band update 123.589, domain rebuild 9.439, pressure 579.486, extrapolation 47.400, end of step rule 20.664 (ms per step) |


## Ball certification: narrow gaps

A block of 60 plates; every lattice point between the plates is judged against the block's formulas. "Plate points signed outside" and "gap points signed inside" are the points with the wrong sign; a gap is open when a walk from outside the block, through points signed outside, reaches the middle of its length.

**Rotation "none"** (0, 0 and 0 degrees about z, x and y), plates 1.25 voxels thick.

| Gap, voxels | MeshToSDF, ball certification: plate points signed outside | MeshToSDF, ball certification: gap points signed inside | MeshToSDF, ball certification: gaps open | OpenVDB meshToVolume: plate points signed outside | OpenVDB meshToVolume: gap points signed inside | OpenVDB meshToVolume: gaps open |
|---|---|---|---|---|---|---|
| 4 | 0 of 2,476,800 (0.00%) | 11,136 of 7,793,664 (0.14%) | 59 of 59 | 236 of 2,476,800 (0.01%) | 0 of 7,793,664 (0.00%) | 59 of 59 |
| 3.5 | 0 of 2,476,800 (0.00%) | 11,520 of 6,835,968 (0.17%) | 59 of 59 | 232 of 2,476,800 (0.01%) | 0 of 6,835,968 (0.00%) | 59 of 59 |
| 3 | 0 of 2,476,800 (0.00%) | 11,520 of 5,845,248 (0.20%) | 59 of 59 | 236 of 2,476,800 (0.01%) | 0 of 5,845,248 (0.00%) | 59 of 59 |
| 2.5 | 0 of 2,476,800 (0.00%) | 11,136 of 4,854,528 (0.23%) | 59 of 59 | 240 of 2,476,800 (0.01%) | 0 of 4,854,528 (0.00%) | 59 of 59 |
| 2 | 0 of 2,476,800 (0.00%) | 1,943,256 of 3,896,832 (49.87%) | 59 of 59 | 236 of 2,476,800 (0.01%) | 1,971,120 of 3,896,832 (50.58%) | 29 of 59 |
| 1.75 | 0 of 1,981,440 (0.00%) | 1,949,537 of 3,896,832 (50.03%) | 59 of 59 | 118 of 1,981,440 (0.01%) | 3,876,536 of 3,896,832 (99.48%) | 0 of 59 |
| 1.5 | 0 of 2,476,800 (0.00%) | 1,976,280 of 2,939,136 (67.24%) | 29 of 59 | 5,104 of 2,476,800 (0.21%) | 2,926,408 of 2,939,136 (99.57%) | 0 of 59 |
| 1.25 | 0 of 2,972,160 (0.00%) | 1,933,138 of 1,948,416 (99.22%) | 0 of 59 | 10,208 of 2,972,160 (0.34%) | 1,943,256 of 1,948,416 (99.74%) | 0 of 59 |
| 1 | 0 of 2,476,800 (0.00%) | 1,943,428 of 1,948,416 (99.74%) | 0 of 59 | 4,988 of 2,476,800 (0.20%) | 1,945,836 of 1,948,416 (99.87%) | 0 of 59 |

**Rotation "cooler"** (17, 3 and 6 degrees about z, x and y), plates 1.25 voxels thick.

| Gap, voxels | MeshToSDF, ball certification: plate points signed outside | MeshToSDF, ball certification: gap points signed inside | MeshToSDF, ball certification: gaps open | OpenVDB meshToVolume: plate points signed outside | OpenVDB meshToVolume: gap points signed inside | OpenVDB meshToVolume: gaps open |
|---|---|---|---|---|---|---|
| 4 | 0 of 2,476,734 (0.00%) | 108,361 of 7,793,704 (1.39%) | 59 of 59 | 6,677 of 2,476,734 (0.27%) | 2,644 of 7,793,704 (0.03%) | 59 of 59 |
| 3.5 | 0 of 2,476,799 (0.00%) | 108,064 of 6,819,417 (1.58%) | 59 of 59 | 6,831 of 2,476,799 (0.28%) | 2,639 of 6,819,417 (0.04%) | 59 of 59 |
| 3 | 0 of 2,476,780 (0.00%) | 108,108 of 5,845,169 (1.85%) | 59 of 59 | 6,604 of 2,476,780 (0.27%) | 2,634 of 5,845,169 (0.05%) | 59 of 59 |
| 2.5 | 0 of 2,476,748 (0.00%) | 113,363 of 4,870,911 (2.33%) | 59 of 59 | 311,056 of 2,476,748 (12.56%) | 3,254 of 4,870,911 (0.07%) | 59 of 59 |
| 2 | 0 of 2,476,685 (0.00%) | 113,843 of 3,896,667 (2.92%) | 59 of 59 | 25,930 of 2,476,685 (1.05%) | 3,800,241 of 3,896,667 (97.53%) | 0 of 59 |
| 1.75 | 0 of 2,476,718 (0.00%) | 1,389,328 of 3,409,543 (40.75%) | 59 of 59 | 8,966 of 2,476,718 (0.36%) | 3,385,236 of 3,409,543 (99.29%) | 0 of 59 |
| 1.5 | 0 of 2,476,686 (0.00%) | 1,388,481 of 2,922,503 (47.51%) | 59 of 59 | 7,451 of 2,476,686 (0.30%) | 2,909,790 of 2,922,503 (99.56%) | 0 of 59 |
| 1.25 | 0 of 2,476,673 (0.00%) | 2,415,505 of 2,435,404 (99.18%) | 0 of 59 | 6,610 of 2,476,673 (0.27%) | 2,427,696 of 2,435,404 (99.68%) | 0 of 59 |
| 1 | 0 of 2,476,644 (0.00%) | 1,941,996 of 1,948,354 (99.67%) | 0 of 59 | 4,933 of 2,476,644 (0.20%) | 1,943,947 of 1,948,354 (99.77%) | 0 of 59 |

**Rotation "oblique"** (17, 11 and 23 degrees about z, x and y), plates 1.25 voxels thick.

| Gap, voxels | MeshToSDF, ball certification: plate points signed outside | MeshToSDF, ball certification: gap points signed inside | MeshToSDF, ball certification: gaps open | OpenVDB meshToVolume: plate points signed outside | OpenVDB meshToVolume: gap points signed inside | OpenVDB meshToVolume: gaps open |
|---|---|---|---|---|---|---|
| 4 | 0 of 2,476,797 (0.00%) | 207,329 of 7,793,671 (2.66%) | 59 of 59 | 13,595 of 2,476,797 (0.55%) | 13 of 7,793,671 (0.00%) | 59 of 59 |
| 3.5 | 0 of 2,476,859 (0.00%) | 207,333 of 6,819,401 (3.04%) | 59 of 59 | 14,667 of 2,476,859 (0.59%) | 11 of 6,819,401 (0.00%) | 59 of 59 |
| 3 | 0 of 2,476,809 (0.00%) | 206,613 of 5,845,242 (3.53%) | 59 of 59 | 57,096 of 2,476,809 (2.31%) | 10 of 5,845,242 (0.00%) | 59 of 59 |
| 2.5 | 0 of 2,476,794 (0.00%) | 210,797 of 4,871,049 (4.33%) | 59 of 59 | 470,449 of 2,476,794 (18.99%) | 2,580,022 of 4,871,049 (52.97%) | 0 of 59 |
| 2 | 0 of 2,476,800 (0.00%) | 211,217 of 3,896,828 (5.42%) | 59 of 59 | 8,374 of 2,476,800 (0.34%) | 3,848,493 of 3,896,828 (98.76%) | 0 of 59 |
| 1.75 | 0 of 2,476,806 (0.00%) | 2,421,783 of 3,409,713 (71.03%) | 0 of 59 | 2,989 of 2,476,806 (0.12%) | 3,385,293 of 3,409,713 (99.28%) | 0 of 59 |
| 1.5 | 0 of 2,476,809 (0.00%) | 2,172,838 of 2,922,614 (74.35%) | 0 of 59 | 2,029 of 2,476,809 (0.08%) | 2,908,121 of 2,922,614 (99.50%) | 0 of 59 |
| 1.25 | 0 of 2,476,781 (0.00%) | 2,425,800 of 2,435,533 (99.60%) | 0 of 59 | 2,080 of 2,476,781 (0.08%) | 2,426,398 of 2,435,533 (99.62%) | 0 of 59 |
| 1 | 0 of 2,476,799 (0.00%) | 1,943,331 of 1,948,415 (99.74%) | 0 of 59 | 3,479 of 2,476,799 (0.14%) | 1,944,275 of 1,948,415 (99.79%) | 0 of 59 |

![Wrongly signed points against the gap width](results/plots/narrow_gaps.png)

## Mesh to SDF

NanoVDB: `MeshToSDF` followed by `PropagateSign`, with each of the two signing modes. OpenVDB: `meshToVolume` without renormalization and without the removal of intersecting voxels (the matching work), and the default `meshToLevelSet`.

### Mesh to SDF: the hydra, finer voxels

| active voxels | MeshToSDF + PropagateSign, ball certification, ms | MeshToSDF + PropagateSign, heuristic, ms | OpenVDB meshToVolume, matching flags, ms | OpenVDB meshToLevelSet, default, ms |
|---|---|---|---|---|
| 1,622,471 | 38.20 (38.12 to 38.27) | 37.46 (37.38 to 37.83) | 230.8 (221.1 to 238.6) | 233.0 (232.4 to 238.1) |
| 3,280,278 | 39.51 (39.46 to 39.60) | 38.20 (38.11 to 38.36) | 299.0 (295.3 to 312.1) | 309.6 (304.9 to 315.5) |
| 6,627,383 | 43.49 (43.44 to 43.53) | 41.17 (40.98 to 41.22) | 403.7 (396.5 to 413.5) | 431.4 (424.3 to 435.1) |
| 13,267,051 | 54.36 (54.03 to 54.55) | 53.70 (49.89 to 53.82) | 564.3 (553.4 to 576.6) | 620.2 (617.9 to 656.5) |
| 26,581,506 | 101.2 (95.3 to 102.1) | 89.06 (85.61 to 90.28) | 876.7 (857.3 to 890.6) | 954.4 (940.2 to 969.5) |
| 53,191,782 | 150.0 (143.6 to 150.7) | 130.7 (125.2 to 131.0) | 1,340 (1,320 to 1,357) | 1,527 (1,521 to 1,552) |
| 106,452,227 | 299.2 (298.0 to 300.0) | 270.7 (270.6 to 271.1) | 2,212 (2,150 to 2,228) | 2,572 (2,545 to 2,592) |
| 213,024,381 | 498.3 (498.0 to 499.3) | 466.0 (464.4 to 467.6) | 3,838 (3,786 to 3,909) | 4,544 (4,494 to 4,598) |
| 426,231,404 | 798.6 (794.5 to 799.4) | 771.6 (771.6 to 772.4) | 6,829 (6,799 to 6,970) | 8,368 (8,355 to 8,488) |
| 852,721,152 | 1,326 (1,298 to 1,335) | 1,297 (1,296 to 1,299) | 12,781 (12,458 to 12,957) | 15,791 (15,638 to 15,930) |

![Mesh to SDF: the hydra, finer voxels](results/plots/mesh_to_sdf_finer_voxels.png)

| Voxel size | Splits | Copies | Triangles | Active voxels | Peak device memory, MiB: ball certification | heuristic |
|---|---|---|---|---|---|---|
| 1 | 0 | 1 | 856,596 | 1,622,471 | 271.7 | 271.7 |
| 0.707107 | 0 | 1 | 856,596 | 3,280,278 | 276.2 | 276.2 |
| 0.5 | 0 | 1 | 856,596 | 6,627,383 | 289.4 | 289.4 |
| 0.353553 | 0 | 1 | 856,596 | 13,267,051 | 405.7 | 456.3 |
| 0.25 | 0 | 1 | 856,596 | 26,581,506 | 540.8 | 735.2 |
| 0.176777 | 0 | 1 | 856,596 | 53,191,782 | 990.9 | 1383.0 |
| 0.125 | 0 | 1 | 856,596 | 106,452,227 | 1980.0 | 2765.2 |
| 0.0883883 | 0 | 1 | 856,596 | 213,024,381 | 3940.1 | 5510.0 |
| 0.0625 | 0 | 1 | 856,596 | 426,231,404 | 7862.8 | 11004.2 |
| 0.0441942 | 0 | 1 | 856,596 | 852,721,152 | 15711.7 | 21995.2 |

- MeshToSDF+PropagateSign, voxel_size=0.03125 splits=0 copies=1: the NanoVDB side does not fit in device memory; the sweep ends here.

### Mesh to SDF: the hydra, more triangles at voxel size 1

| triangles | MeshToSDF + PropagateSign, ball certification, ms | MeshToSDF + PropagateSign, heuristic, ms | OpenVDB meshToVolume, matching flags, ms | OpenVDB meshToLevelSet, default, ms |
|---|---|---|---|---|
| 856,596 | 37.97 (37.87 to 38.08) | 37.31 (37.27 to 37.42) | 222.7 (219.3 to 230.8) | 228.6 (227.8 to 240.6) |
| 3,426,384 | 136.8 (136.8 to 136.9) | 136.2 (136.1 to 136.4) | 499.0 (489.2 to 514.0) | 499.2 (482.7 to 515.0) |
| 13,705,536 | 516.9 (516.1 to 517.3) | 516.6 (516.3 to 516.9) | 1,349 (1,344 to 1,385) | 1,356 (1,296 to 1,396) |
| 54,822,144 | 2,038 (2,036 to 2,040) | 2,039 (2,037 to 2,041) | 3,957 (3,953 to 3,976) | 3,870 (3,809 to 3,931) |

![Mesh to SDF: the hydra, more triangles at voxel size 1](results/plots/mesh_to_sdf_more_triangles.png)

| Voxel size | Splits | Copies | Triangles | Active voxels | Peak device memory, MiB: ball certification | heuristic |
|---|---|---|---|---|---|---|
| 1 | 0 | 1 | 856,596 | 1,622,471 | 271.7 | 271.7 |
| 1 | 1 | 1 | 3,426,384 | 1,622,470 | 918.1 | 918.1 |
| 1 | 2 | 1 | 13,705,536 | 1,622,470 | 3606.6 | 3606.6 |
| 1 | 3 | 1 | 54,822,144 | 1,622,470 | 14304.0 | 14304.0 |

- MeshToSDF+PropagateSign, voxel_size=1 splits=4 copies=1: the NanoVDB side does not fit in device memory; the sweep ends here.

### Mesh to SDF: copies of the hydra at voxel size 1

| copies of the hydra | MeshToSDF + PropagateSign, ball certification, ms | MeshToSDF + PropagateSign, heuristic, ms | OpenVDB meshToVolume, matching flags, ms | OpenVDB meshToLevelSet, default, ms |
|---|---|---|---|---|
| 1 | 37.95 (37.91 to 38.02) | 37.28 (37.13 to 37.41) | 229.6 (225.9 to 236.8) | 236.0 (223.6 to 248.8) |
| 2 | 78.22 (78.18 to 78.25) | 76.88 (76.80 to 76.99) | 418.3 (406.3 to 438.2) | 420.5 (410.0 to 433.1) |
| 4 | 157.3 (157.2 to 157.9) | 154.7 (154.7 to 156.1) | 778.0 (747.9 to 802.5) | 787.0 (772.5 to 794.6) |
| 8 | 313.7 (313.4 to 314.9) | 308.6 (308.5 to 309.0) | 1,489 (1,484 to 1,519) | 1,557 (1,543 to 1,576) |
| 16 | 641.7 (634.5 to 642.2) | 629.0 (622.7 to 630.8) | 3,014 (2,925 to 3,048) | 3,062 (3,052 to 3,158) |
| 32 | 1,287 (1,285 to 1,294) | 1,265 (1,263 to 1,271) | 5,856 (5,851 to 5,892) | 6,030 (5,995 to 6,065) |
| 64 | 2,566 (2,559 to 2,569) | 2,539 (2,536 to 2,541) | 11,539 (11,462 to 11,833) | 11,991 (11,894 to 12,046) |
| 128 | 5,157 (5,141 to 5,162) | 5,161 (5,153 to 5,170) | 22,992 (22,831 to 23,189) | 23,620 (23,429 to 23,725) |

![Mesh to SDF: copies of the hydra at voxel size 1](results/plots/mesh_to_sdf_more_copies.png)

| Voxel size | Splits | Copies | Triangles | Active voxels | Peak device memory, MiB: ball certification | heuristic |
|---|---|---|---|---|---|---|
| 1 | 0 | 1 | 856,596 | 1,622,471 | 271.7 | 271.7 |
| 1 | 0 | 2 | 1,713,192 | 3,238,944 | 474.5 | 474.5 |
| 1 | 0 | 4 | 3,426,384 | 6,468,140 | 948.7 | 948.7 |
| 1 | 0 | 8 | 6,852,768 | 12,945,686 | 1894.3 | 1894.3 |
| 1 | 0 | 16 | 13,705,536 | 25,895,357 | 3783.4 | 3783.4 |
| 1 | 0 | 32 | 27,411,072 | 51,782,189 | 7555.3 | 7555.3 |
| 1 | 0 | 64 | 54,822,144 | 103,565,159 | 15099.1 | 15099.1 |
| 1 | 0 | 128 | 109,644,288 | 207,140,532 | 30178.7 | 30178.7 |

- MeshToSDF+PropagateSign, voxel_size=1 splits=0 copies=256: the NanoVDB side does not fit in device memory; the sweep ends here.

### Mesh to SDF: the mesh pile

104,428,862 triangles, 1,416,920,079 active voxels, voxel size 0.000488281, nesting rule solid; peak device memory with ball certification 30524.6 MiB.

| Method | Time, ms |
|---|---|
| MeshToSDF + PropagateSign, ball certification | 6,456 (6,452 to 6,498) |
| MeshToSDF + PropagateSign, heuristic | 6,468 (6,466 to 6,481) |
| OpenVDB meshToVolume, matching flags | 48,492 (47,665 to 49,003) |
| OpenVDB meshToLevelSet, default | 52,801 (51,656 to 52,986) |


### Mesh to SDF: time per stage

One more conversion per mode, timed by the converter's own timers, which wait for the device after every stage; these times are not parts of the totals above.

| Active voxels | Mode | rasterizing mesh, ms | partitioning components, ms | signing components, ms | applying the nesting rule, ms |
|---|---|---|---|---|---|
| 1,622,471 | ball | 35.874 | 0.154 | 2.253 | 0.000 |
| 1,622,471 | heuristic | 35.951 | 0.168 | 1.604 | 0.000 |
| 3,280,278 | ball | 36.399 | 0.202 | 3.059 | 0.000 |
| 3,280,278 | heuristic | 36.010 | 0.198 | 1.772 | 0.000 |
| 6,627,383 | ball | 38.859 | 0.293 | 4.691 | 0.000 |
| 6,627,383 | heuristic | 38.687 | 0.294 | 2.325 | 0.000 |
| 13,267,051 | ball | 42.080 | 2.274 | 10.037 | 0.081 |
| 13,267,051 | heuristic | 41.994 | 2.279 | 5.284 | 0.081 |
| 26,581,506 | ball | 51.161 | 13.525 | 29.548 | 0.196 |
| 26,581,506 | heuristic | 51.062 | 13.799 | 20.177 | 0.193 |
| 53,191,782 | ball | 55.414 | 26.101 | 61.862 | 0.391 |
| 53,191,782 | heuristic | 54.905 | 26.051 | 43.705 | 0.389 |
| 106,452,227 | ball | 57.050 | 68.075 | 159.914 | 0.801 |
| 106,452,227 | heuristic | 56.022 | 68.617 | 136.214 | 0.783 |
| 213,024,381 | ball | 88.762 | 86.006 | 300.297 | 1.592 |
| 213,024,381 | heuristic | 86.692 | 86.611 | 277.291 | 1.588 |
| 426,231,404 | ball | 127.567 | 111.373 | 541.630 | 3.210 |
| 426,231,404 | heuristic | 123.909 | 109.198 | 506.426 | 3.223 |
| 852,721,152 | ball | 183.888 | 134.671 | 946.035 | 6.453 |
| 852,721,152 | heuristic | 175.874 | 135.557 | 936.968 | 6.451 |

### Mesh to SDF: agreement with `meshToVolume`

| Input | Sweep | Voxel size | Splits | Copies | Mode | Active in both | In NanoVDB only | In OpenVDB only | Sign differs within 0.55 voxel of the mesh | 0.55 to 1 voxel | beyond 1 voxel | Largest difference where the signs agree, voxels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hydra | finer_voxels | 1 | 0 | 1 | ball | 1,621,257 | 1,214 | 0 | 36,594 | 95 | 12 | 2.9892 |
| hydra | finer_voxels | 1 | 0 | 1 | heuristic | 1,621,257 | 1,214 | 0 | 325 | 93 | 12 | 0.9979 |
| hydra | finer_voxels | 0.707107 | 0 | 1 | ball | 3,277,417 | 2,861 | 1 | 63,164 | 152 | 5 | 2.9815 |
| hydra | finer_voxels | 0.707107 | 0 | 1 | heuristic | 3,277,417 | 2,861 | 1 | 181 | 143 | 5 | 0.8927 |
| hydra | finer_voxels | 0.5 | 0 | 1 | ball | 6,624,936 | 2,447 | 5 | 104,070 | 168 | 4 | 2.9736 |
| hydra | finer_voxels | 0.5 | 0 | 1 | heuristic | 6,624,936 | 2,447 | 5 | 271 | 165 | 4 | 0.9260 |
| hydra | finer_voxels | 0.353553 | 0 | 1 | ball | 13,261,421 | 5,630 | 7 | 179,712 | 206 | 1 | 2.9946 |
| hydra | finer_voxels | 0.353553 | 0 | 1 | heuristic | 13,261,421 | 5,630 | 7 | 293 | 207 | 1 | 0.9266 |
| hydra | finer_voxels | 0.25 | 0 | 1 | ball | 26,575,997 | 5,509 | 27 | 287,213 | 389 | 0 | 2.9932 |
| hydra | finer_voxels | 0.25 | 0 | 1 | heuristic | 26,575,997 | 5,509 | 27 | 517 | 386 | 0 | 0.9592 |
| hydra | finer_voxels | 0.176777 | 0 | 1 | ball | 53,180,650 | 11,132 | 64 | 477,942 | 454 | 0 | 2.9992 |
| hydra | finer_voxels | 0.176777 | 0 | 1 | heuristic | 53,180,650 | 11,132 | 64 | 695 | 454 | 0 | 0.9833 |
| hydra | finer_voxels | 0.125 | 0 | 1 | ball | 106,439,061 | 13,166 | 228 | 751,535 | 977 | 115 | 2.9944 |
| hydra | finer_voxels | 0.125 | 0 | 1 | heuristic | 106,439,061 | 13,166 | 228 | 1,870 | 977 | 115 | 0.9237 |
| hydra | finer_voxels | 0.0883883 | 0 | 1 | ball | 212,999,371 | 25,010 | 640 | 1,247,943 | 1,229 | 502 | 2.9911 |
| hydra | finer_voxels | 0.0883883 | 0 | 1 | heuristic | 212,999,371 | 25,010 | 640 | 3,454 | 1,229 | 502 | 0.9910 |
| hydra | finer_voxels | 0.0625 | 0 | 1 | ball | 426,195,234 | 36,170 | 1,755 | 2,052,478 | 2,403 | 1,741 | 2.9389 |
| hydra | finer_voxels | 0.0625 | 0 | 1 | heuristic | 426,195,234 | 36,170 | 1,755 | 8,118 | 2,403 | 1,741 | 1.0024 |
| hydra | finer_voxels | 0.0441942 | 0 | 1 | ball | 852,656,437 | 64,715 | 5,285 | 3,489,127 | 3,457 | 4,911 | 2.5344 |
| hydra | finer_voxels | 0.0441942 | 0 | 1 | heuristic | 852,656,437 | 64,715 | 5,285 | 18,745 | 3,457 | 4,911 | 1.0408 |
| hydra | more_triangles | 1 | 0 | 1 | ball | 1,621,257 | 1,214 | 0 | 36,594 | 95 | 12 | 2.9892 |
| hydra | more_triangles | 1 | 0 | 1 | heuristic | 1,621,257 | 1,214 | 0 | 325 | 93 | 12 | 0.9979 |
| hydra | more_triangles | 1 | 1 | 1 | ball | 1,617,139 | 5,331 | 0 | 36,594 | 95 | 12 | 2.9892 |
| hydra | more_triangles | 1 | 1 | 1 | heuristic | 1,617,139 | 5,331 | 0 | 326 | 93 | 12 | 1.0156 |
| hydra | more_triangles | 1 | 2 | 1 | ball | 1,616,175 | 6,295 | 0 | 36,594 | 95 | 12 | 2.9892 |
| hydra | more_triangles | 1 | 2 | 1 | heuristic | 1,616,175 | 6,295 | 0 | 327 | 93 | 12 | 1.0156 |
| hydra | more_triangles | 1 | 3 | 1 | ball | 1,615,260 | 7,210 | 0 | 36,594 | 95 | 12 | 2.9892 |
| hydra | more_triangles | 1 | 3 | 1 | heuristic | 1,615,260 | 7,210 | 0 | 335 | 93 | 12 | 1.0156 |
| hydra | more_copies | 1 | 0 | 1 | ball | 1,621,257 | 1,214 | 0 | 36,594 | 95 | 12 | 2.9892 |
| hydra | more_copies | 1 | 0 | 1 | heuristic | 1,621,257 | 1,214 | 0 | 325 | 93 | 12 | 0.9979 |
| hydra | more_copies | 1 | 0 | 2 | ball | 3,235,523 | 3,421 | 0 | 73,731 | 296 | 35 | 2.9892 |
| hydra | more_copies | 1 | 0 | 2 | heuristic | 3,235,523 | 3,421 | 0 | 727 | 292 | 35 | 0.9979 |
| hydra | more_copies | 1 | 0 | 4 | ball | 6,461,276 | 6,864 | 1 | 148,856 | 701 | 65 | 2.9892 |
| hydra | more_copies | 1 | 0 | 4 | heuristic | 6,461,276 | 6,864 | 1 | 1,411 | 694 | 65 | 0.9979 |
| hydra | more_copies | 1 | 0 | 8 | ball | 12,930,862 | 14,824 | 4 | 303,206 | 1,427 | 134 | 2.9892 |
| hydra | more_copies | 1 | 0 | 8 | heuristic | 12,930,862 | 14,824 | 4 | 2,833 | 1,426 | 134 | 1.0051 |
| hydra | more_copies | 1 | 0 | 16 | ball | 25,862,576 | 32,781 | 21 | 604,138 | 2,815 | 241 | 2.9968 |
| hydra | more_copies | 1 | 0 | 16 | heuristic | 25,862,576 | 32,781 | 21 | 5,593 | 2,810 | 241 | 1.0977 |
| hydra | more_copies | 1 | 0 | 32 | ball | 51,716,869 | 65,320 | 48 | 1,212,223 | 5,868 | 532 | 2.9985 |
| hydra | more_copies | 1 | 0 | 32 | heuristic | 51,716,869 | 65,320 | 48 | 11,578 | 5,868 | 532 | 1.0977 |
| hydra | more_copies | 1 | 0 | 64 | ball | 103,433,467 | 131,692 | 114 | 2,419,947 | 11,958 | 1,067 | 2.9999 |
| hydra | more_copies | 1 | 0 | 64 | heuristic | 103,433,467 | 131,692 | 114 | 23,577 | 11,937 | 1,067 | 1.0977 |
| hydra | more_copies | 1 | 0 | 128 | ball | 206,877,466 | 263,066 | 277 | 4,856,235 | 24,159 | 1,967 | 2.9999 |
| hydra | more_copies | 1 | 0 | 128 | heuristic | 206,877,466 | 263,066 | 277 | 47,964 | 24,119 | 1,967 | 1.0977 |
| pile | point | 0.000488281 | 0 | 1 | ball | 1,414,667,619 | 2,252,460 | 8,388 | 5,232,765 | 42,010 | 5,844 | 3.0000 |
| pile | point | 0.000488281 | 0 | 1 | heuristic | 1,414,667,619 | 2,252,460 | 8,388 | 718,351 | 41,802 | 5,819 | 1.0994 |

## Connected components

| active voxels | ConnectedComponents, ms | OpenVDB extractActiveVoxelSegmentMasks, ms |
|---|---|---|
| 1,622,471 | 0.148 (0.147 to 0.157) | 7.338 (6.933 to 7.860) |
| 3,280,278 | 0.191 (0.182 to 0.200) | 8.767 (7.966 to 9.452) |
| 6,627,383 | 0.276 (0.272 to 0.282) | 13.29 (12.17 to 14.09) |
| 13,267,051 | 0.505 (0.498 to 0.515) | 25.05 (23.77 to 31.08) |
| 26,581,506 | 1.084 (1.082 to 1.089) | 54.85 (53.66 to 64.62) |
| 53,191,782 | 2.226 (2.223 to 2.235) | 143.1 (142.0 to 152.5) |
| 106,452,227 | 4.434 (4.433 to 4.446) | 541.8 (536.1 to 556.3) |
| 213,024,381 | 9.142 (9.138 to 9.160) | 1,326 (1,316 to 1,374) |
| 426,231,404 | 18.24 (18.22 to 18.38) | 2,905 (2,897 to 2,974) |
| 852,721,152 | 36.67 (36.64 to 36.76) | 5,949 (5,879 to 6,207) |

![Connected components: the hydra](results/plots/connected_components.png)


- cc, voxel_size=0.03125: the NanoVDB side does not fit in device memory; the sweep ends here.


## Sign propagation

| active voxels | PropagateSign, ms | OpenVDB signedFloodFill, ms |
|---|---|---|
| 1,622,471 | 0.041 (0.041 to 0.042) | 0.318 (0.312 to 0.385) |
| 3,280,278 | 0.050 (0.050 to 0.052) | 0.704 (0.639 to 0.731) |
| 6,627,383 | 0.063 (0.063 to 0.065) | 1.778 (1.691 to 1.796) |
| 13,267,051 | 0.099 (0.098 to 0.099) | 4.203 (4.189 to 4.910) |
| 26,581,506 | 0.186 (0.185 to 0.187) | 9.634 (9.409 to 9.726) |
| 53,191,782 | 0.336 (0.334 to 0.346) | 20.17 (20.09 to 20.30) |
| 106,452,227 | 0.632 (0.632 to 0.641) | 40.84 (40.61 to 41.29) |
| 213,024,381 | 1.246 (1.245 to 1.247) | 82.94 (82.87 to 83.03) |
| 426,231,404 | 2.448 (2.446 to 2.449) | 166.5 (165.8 to 166.6) |
| 852,721,152 | 4.855 (4.854 to 4.860) | 334.2 (332.8 to 335.4) |

![Sign propagation: the hydra](results/plots/sign_propagation.png)


- sign, voxel_size=0.03125: the NanoVDB side does not fit in device memory; the sweep ends here.


## Partitioning

| copies of the hydra (components) | ConnectedComponents + PartitionGrid, ms | PartitionGrid alone, ms | NanoVDB PruneGrid once per label, ms | OpenVDB segmentActiveVoxels, ms |
|---|---|---|---|---|
| 1 | 1.716 (1.663 to 1.818) | 1.568 (1.520 to 1.581) | 1.100 (1.089 to 1.239) | 7.798 (7.172 to 7.941) |
| 2 | 1.864 (1.818 to 2.021) | 1.657 (1.622 to 1.682) | 2.157 (2.155 to 2.166) | 14.69 (12.95 to 14.82) |
| 4 | 4.803 (4.755 to 4.947) | 4.434 (4.408 to 4.444) | 4.163 (4.140 to 4.178) | 22.05 (21.64 to 25.11) |
| 8 | 9.954 (9.889 to 10.026) | 9.248 (9.228 to 9.280) | 8.198 (8.185 to 8.326) | 36.21 (34.73 to 37.29) |
| 16 | 18.75 (18.71 to 18.76) | 17.64 (17.56 to 17.79) | 17.95 (17.91 to 18.05) | 74.24 (72.55 to 77.25) |
| 32 | 36.47 (36.40 to 36.87) | 34.48 (34.32 to 34.93) | 40.08 (39.92 to 40.65) | 196.0 (185.4 to 201.6) |
| 64 | 74.03 (73.50 to 74.06) | 69.24 (68.89 to 69.50) | 98.42 (97.41 to 98.98) | 548.2 (542.7 to 554.6) |
| 128 | 144.4 (144.2 to 144.5) | 134.8 (134.3 to 135.2) | 261.7 (261.5 to 261.7) | 1,755 (1,747 to 1,777) |

![Partitioning: the hydra](results/plots/partitioning.png)




- partition, voxel_size=1 copies=256: the NanoVDB side does not fit in device memory; the sweep ends here.


## Mean curvature step

| active voxels (band of 5 voxels) | mean curvature step + track(), ms | OpenVDB LevelSetFilter::meanCurvature, ms |
|---|---|---|
| 2,619,599 | 5.328 (5.282 to 5.485) | 128.4 (122.5 to 131.2) |
| 5,347,617 | 7.938 (7.906 to 7.997) | 242.2 (224.5 to 259.3) |
| 10,888,936 | 14.11 (14.04 to 15.26) | 486.7 (471.1 to 526.2) |
| 21,975,138 | 26.21 (26.12 to 28.62) | 965.5 (947.4 to 1,014.2) |
| 44,191,140 | 55.24 (53.91 to 55.38) | 1,897 (1,875 to 1,923) |
| 88,524,659 | 108.1 (105.2 to 108.3) | 3,784 (3,755 to 3,850) |
| 177,239,540 | 212.8 (212.6 to 213.2) † | 7,346 (7,305 to 7,650) † |
| 354,749,159 | 422.3 (407.7 to 424.4) | 14,823 (14,748 to 15,231) |

![Mean curvature step: the hydra](results/plots/mean_curvature_step.png)

- curvature, voxel_size=0.0625 band=5: the NanoVDB side does not fit in device memory; the sweep ends here.


## CSG

Two copies of the hydra, the second moved by a quarter of its longest side. "Bitwise" is the operation of this branch; the baseline merges the two bands, prunes and reruns `PropagateSign`. OpenVDB "copy" leaves its inputs intact, as the NanoVDB operations do; "in place" consumes them.

### CSG: union

| active voxels of one operand | NanoVDB, bitwise, ms | NanoVDB, PropagateSign baseline, ms | OpenVDB, copy, ms | OpenVDB, in place, ms |
|---|---|---|---|---|
| 1,622,471 | 1.319 (1.261 to 1.429) | 1.875 (1.828 to 1.974) | 3.476 (3.078 to 4.196) | 0.616 (0.577 to 0.849) |
| 3,280,278 | 1.464 (1.419 to 1.566) | 2.142 (2.104 to 2.160) | 5.924 (4.462 to 6.829) | 0.968 (0.952 to 1.203) |
| 6,627,383 | 1.621 (1.567 to 1.726) | 2.553 (2.490 to 2.563) | 9.239 (8.525 to 16.161) | 1.566 (1.502 to 1.970) |
| 13,267,051 | 2.212 (2.153 to 2.311) | 3.618 (3.544 to 3.641) | 15.77 (15.60 to 37.12) | 2.937 (2.649 to 5.109) |
| 26,581,506 | 3.299 (3.248 to 3.399) | 5.654 (5.585 to 5.692) | 29.82 (29.55 to 73.22) | 5.239 (4.760 to 9.316) |
| 53,191,782 | 5.505 (5.439 to 5.588) | 10.60 (10.58 to 10.74) | 61.25 (58.67 to 164.90) | 8.713 (8.200 to 24.025) |
| 106,452,227 | 10.09 (10.03 to 10.21) | 21.17 (21.11 to 21.38) | 122.1 (111.0 to 312.5) | 15.25 (14.93 to 47.11) |
| 213,024,381 | 19.33 (19.24 to 19.46) | 43.22 (41.68 to 43.26) | 244.4 (220.5 to 637.4) | 31.11 (26.94 to 80.08) |
| 426,231,404 | 37.15 (37.09 to 37.33) | 81.17 (81.15 to 81.35) | 500.7 (435.7 to 1,297.2) | 56.76 (50.69 to 148.72) |

![CSG union: two hydras](results/plots/csg_union.png)

### CSG: intersection

| active voxels of one operand | NanoVDB, bitwise, ms | NanoVDB, PropagateSign baseline, ms | OpenVDB, copy, ms | OpenVDB, in place, ms |
|---|---|---|---|---|
| 1,622,471 | 1.267 (1.214 to 1.286) | 1.804 (1.746 to 1.860) | 2.248 (1.866 to 2.465) | 0.642 (0.586 to 0.880) |
| 3,280,278 | 1.306 (1.253 to 1.333) | 2.009 (1.944 to 2.013) | 3.041 (2.618 to 3.386) | 1.209 (1.140 to 1.337) |
| 6,627,383 | 1.402 (1.352 to 1.431) | 2.243 (2.191 to 2.382) | 4.395 (4.251 to 5.865) | 3.033 (2.323 to 4.094) |
| 13,267,051 | 1.531 (1.483 to 1.573) | 2.833 (2.808 to 2.868) | 5.624 (5.271 to 5.932) | 6.494 (5.646 to 6.989) |
| 26,581,506 | 1.842 (1.811 to 1.909) | 3.782 (3.763 to 3.799) | 9.788 (9.578 to 10.329) | 10.43 (10.00 to 11.67) |
| 53,191,782 | 2.464 (2.451 to 2.661) | 7.145 (7.127 to 7.186) | 18.89 (18.30 to 21.08) | 22.23 (20.18 to 24.78) |
| 106,452,227 | 3.898 (3.872 to 3.985) | 14.18 (14.07 to 14.22) | 34.69 (34.51 to 35.03) | 37.76 (36.65 to 39.58) |
| 213,024,381 | 6.710 (6.628 to 6.802) | 26.74 (26.66 to 26.84) | 65.60 (65.19 to 65.96) | 65.16 (63.21 to 71.54) |
| 426,231,404 | 11.94 (11.87 to 12.09) | 51.72 (51.63 to 51.79) | 124.3 (123.4 to 125.4) | 121.3 (116.1 to 126.9) |

![CSG intersection: two hydras](results/plots/csg_intersection.png)

### CSG: difference

| active voxels of one operand | NanoVDB, bitwise, ms | NanoVDB, PropagateSign baseline, ms | OpenVDB, copy, ms | OpenVDB, in place, ms |
|---|---|---|---|---|
| 1,622,471 | 1.298 (1.272 to 1.368) | 1.827 (1.806 to 1.844) | 3.205 (2.878 to 3.376) | 0.471 (0.454 to 0.487) |
| 3,280,278 | 1.400 (1.339 to 1.481) | 2.061 (2.002 to 2.168) | 4.342 (3.927 to 4.550) | 0.877 (0.850 to 0.914) |
| 6,627,383 | 1.503 (1.438 to 1.510) | 2.354 (2.292 to 2.369) | 7.222 (6.314 to 7.762) | 1.453 (1.427 to 1.560) |
| 13,267,051 | 1.958 (1.920 to 2.002) | 3.113 (3.055 to 3.152) | 10.76 (10.61 to 12.91) | 3.065 (2.853 to 3.152) |
| 26,581,506 | 2.678 (2.629 to 2.705) | 4.650 (4.591 to 4.680) | 19.94 (19.76 to 20.61) | 5.022 (4.903 to 5.491) |
| 53,191,782 | 4.004 (3.938 to 4.078) | 8.645 (8.606 to 8.770) | 39.06 (38.86 to 39.80) | 9.089 (8.833 to 9.467) |
| 106,452,227 | 6.936 (6.877 to 6.988) | 17.21 (17.10 to 17.31) | 74.79 (74.03 to 75.40) | 17.20 (16.92 to 18.68) |
| 213,024,381 | 13.00 (12.96 to 13.10) | 33.18 (33.05 to 33.23) | 147.3 (147.2 to 147.7) | 34.32 (32.06 to 35.95) |
| 426,231,404 | 24.52 (24.48 to 24.63) | 64.58 (64.55 to 64.65) | 287.0 (286.5 to 287.9) | 67.34 (64.14 to 69.19) |

![CSG difference: two hydras](results/plots/csg_difference.png)

### CSG: time per stage of the two NanoVDB forms

One more call of each operation in each form, timed by the operation's own timers, which wait for the device after every stage; these times are not parts of the totals above. Milliseconds.

Bitwise:

| Active voxels of one operand | Operation | selecting the retained voxels | building the topology | computing the values | combining the invert masks |
|---|---|---|---|---|---|
| 1,622,471 | csgDifference | 0.017 | 1.082 | 0.051 | 0.115 |
| 1,622,471 | csgIntersection | 0.017 | 1.080 | 0.033 | 0.115 |
| 1,622,471 | csgUnion | 0.018 | 1.279 | 0.070 | 0.119 |
| 3,280,278 | csgDifference | 0.018 | 1.072 | 0.086 | 0.118 |
| 3,280,278 | csgIntersection | 0.017 | 1.074 | 0.048 | 0.119 |
| 3,280,278 | csgUnion | 0.019 | 1.279 | 0.130 | 0.121 |
| 6,627,383 | csgDifference | 0.022 | 1.099 | 0.185 | 0.121 |
| 6,627,383 | csgIntersection | 0.022 | 1.081 | 0.106 | 0.120 |
| 6,627,383 | csgUnion | 0.022 | 1.333 | 0.285 | 0.129 |
| 13,267,051 | csgDifference | 0.073 | 1.145 | 0.370 | 0.137 |
| 13,267,051 | csgIntersection | 0.074 | 1.110 | 0.150 | 0.125 |
| 13,267,051 | csgUnion | 0.058 | 1.474 | 0.590 | 0.145 |
| 26,581,506 | csgDifference | 0.088 | 1.230 | 0.747 | 0.176 |
| 26,581,506 | csgIntersection | 0.091 | 1.169 | 0.320 | 0.136 |
| 26,581,506 | csgUnion | 0.077 | 1.662 | 1.198 | 0.175 |
| 53,191,782 | csgDifference | 0.128 | 1.500 | 1.506 | 0.217 |
| 53,191,782 | csgIntersection | 0.127 | 1.272 | 0.641 | 0.153 |
| 53,191,782 | csgUnion | 0.118 | 2.001 | 2.428 | 0.254 |
| 106,452,227 | csgDifference | 0.210 | 1.975 | 2.971 | 0.281 |
| 106,452,227 | csgIntersection | 0.209 | 1.469 | 1.307 | 0.188 |
| 106,452,227 | csgUnion | 0.234 | 3.130 | 4.791 | 0.376 |
| 213,024,381 | csgDifference | 0.393 | 3.182 | 5.938 | 0.432 |
| 213,024,381 | csgIntersection | 0.392 | 2.072 | 2.607 | 0.241 |
| 213,024,381 | csgUnion | 0.397 | 4.597 | 9.663 | 0.601 |
| 426,231,404 | csgDifference | 0.703 | 5.436 | 11.720 | 0.739 |
| 426,231,404 | csgIntersection | 0.700 | 3.102 | 5.064 | 0.369 |
| 426,231,404 | csgUnion | 0.715 | 7.883 | 19.137 | 1.065 |

PropagateSign baseline:

| Active voxels of one operand | Operation | merging the bands | selecting the retained voxels | building the topology | computing the values | propagating the sign |
|---|---|---|---|---|---|---|
| 1,622,471 | csgDifference | 0.992 | 0.087 | 0.549 | 0.053 | 0.045 |
| 1,622,471 | csgIntersection | 0.988 | 0.086 | 0.539 | 0.035 | 0.043 |
| 1,622,471 | csgUnion | 1.026 | 0.103 | 0.562 | 0.074 | 0.054 |
| 3,280,278 | csgDifference | 1.014 | 0.168 | 0.570 | 0.091 | 0.053 |
| 3,280,278 | csgIntersection | 1.009 | 0.167 | 0.556 | 0.054 | 0.044 |
| 3,280,278 | csgUnion | 1.071 | 0.202 | 0.583 | 0.138 | 0.066 |
| 6,627,383 | csgDifference | 1.043 | 0.331 | 0.581 | 0.198 | 0.066 |
| 6,627,383 | csgIntersection | 1.034 | 0.330 | 0.569 | 0.113 | 0.055 |
| 6,627,383 | csgUnion | 1.105 | 0.394 | 0.633 | 0.271 | 0.091 |
| 13,267,051 | csgDifference | 1.286 | 0.657 | 0.563 | 0.365 | 0.105 |
| 13,267,051 | csgIntersection | 1.121 | 0.654 | 0.614 | 0.184 | 0.066 |
| 13,267,051 | csgUnion | 1.357 | 0.781 | 0.602 | 0.591 | 0.166 |
| 26,581,506 | csgDifference | 1.539 | 1.301 | 0.656 | 0.733 | 0.203 |
| 26,581,506 | csgIntersection | 1.263 | 1.289 | 0.567 | 0.327 | 0.091 |
| 26,581,506 | csgUnion | 1.718 | 1.549 | 0.736 | 1.201 | 0.291 |
| 53,191,782 | csgDifference | 2.512 | 3.131 | 0.881 | 1.485 | 0.370 |
| 53,191,782 | csgIntersection | 2.025 | 3.177 | 0.765 | 0.648 | 0.169 |
| 53,191,782 | csgUnion | 2.931 | 3.540 | 1.043 | 2.420 | 0.556 |
| 106,452,227 | csgDifference | 5.226 | 6.512 | 1.173 | 2.950 | 0.657 |
| 106,452,227 | csgIntersection | 4.478 | 6.622 | 0.924 | 1.310 | 0.291 |
| 106,452,227 | csgUnion | 6.035 | 7.370 | 1.578 | 4.803 | 1.028 |
| 213,024,381 | csgDifference | 10.021 | 12.983 | 2.102 | 5.925 | 1.274 |
| 213,024,381 | csgIntersection | 8.346 | 13.195 | 1.152 | 2.583 | 0.537 |
| 213,024,381 | csgUnion | 11.555 | 14.741 | 3.053 | 9.605 | 1.985 |
| 426,231,404 | csgDifference | 18.995 | 25.563 | 3.928 | 11.731 | 2.461 |
| 426,231,404 | csgIntersection | 15.713 | 25.944 | 1.972 | 5.058 | 1.024 |
| 426,231,404 | csgUnion | 22.104 | 28.987 | 5.737 | 18.958 | 3.865 |

- csg, voxel_size=0.0441942 band=3: the NanoVDB side does not fit in device memory; the sweep ends here.

## Level-set tracking

Input "water": 40,236,073 active voxels, background 3 voxels. Fifth-order WENO, second-order TVD Runge-Kutta, the same pseudo-time step and step count on both sides. The three parts are timed in a pass of their own.

| Part | NanoVDB, ms | OpenVDB, ms |
|---|---|---|
| track | 37.76 (34.85 to 37.76) | 1,753 (1,672 to 1,780) |
| dilate | 3.203 (3.191 to 3.223) | 14.67 (14.43 to 15.48) |
| normalize | 31.64 (31.63 to 31.64) | 1,714 (1,705 to 1,732) |
| prune | 2.929 (2.927 to 2.952) | 12.72 (12.12 to 13.60) |


## Agreement checks of the operators

One line per check of the log; the fields are the log's.

| Operator | Check | Voxel size | Copies | Result |
|---|---|---|---|---|
| ConnectedComponents | against extractActiveVoxelSegmentMasks | 1 | 1 | components nanovdb 1, components openvdb 1, same voxels per component 1 |
| ConnectedComponents | against extractActiveVoxelSegmentMasks | 0.707107 | 1 | components nanovdb 1, components openvdb 1, same voxels per component 1 |
| ConnectedComponents | against extractActiveVoxelSegmentMasks | 0.5 | 1 | components nanovdb 1, components openvdb 1, same voxels per component 1 |
| ConnectedComponents | against extractActiveVoxelSegmentMasks | 0.353553 | 1 | components nanovdb 2, components openvdb 2, same voxels per component 1 |
| ConnectedComponents | against extractActiveVoxelSegmentMasks | 0.25 | 1 | components nanovdb 14, components openvdb 14, same voxels per component 1 |
| ConnectedComponents | against extractActiveVoxelSegmentMasks | 0.176777 | 1 | components nanovdb 28, components openvdb 28, same voxels per component 1 |
| ConnectedComponents | against extractActiveVoxelSegmentMasks | 0.125 | 1 | components nanovdb 81, components openvdb 81, same voxels per component 1 |
| ConnectedComponents | against extractActiveVoxelSegmentMasks | 0.0883883 | 1 | components nanovdb 100, components openvdb 100, same voxels per component 1 |
| ConnectedComponents | against extractActiveVoxelSegmentMasks | 0.0625 | 1 | components nanovdb 110, components openvdb 110, same voxels per component 1 |
| ConnectedComponents | against extractActiveVoxelSegmentMasks | 0.0441942 | 1 | components nanovdb 110, components openvdb 110, same voxels per component 1 |
| PropagateSign | against signedFloodFill | 1 | 1 | inactive leaf voxels 2397241, differ 0, childless lower slots 65877, differ lower 0, childless upper slots 262126, differ upper 0, root origins 0 |
| PropagateSign | against signedFloodFill | 0.707107 | 1 | inactive leaf voxels 5087338, differ 0, childless lower slots 127017, differ lower 0, childless upper slots 262109, differ upper 0, root origins 0 |
| PropagateSign | against signedFloodFill | 0.5 | 1 | inactive leaf voxels 10523593, differ 0, childless lower slots 224550, differ lower 0, childless upper slots 262081, differ upper 0, root origins 0 |
| PropagateSign | against signedFloodFill | 0.353553 | 1 | inactive leaf voxels 21814677, differ 0, childless lower slots 455769, differ lower 0, childless upper slots 262016, differ upper 0, root origins 0 |
| PropagateSign | against signedFloodFill | 0.25 | 1 | inactive leaf voxels 43683326, differ 0, childless lower slots 1001452, differ lower 0, childless upper slots 261866, differ upper 0, root origins 0 |
| PropagateSign | against signedFloodFill | 0.176777 | 1 | inactive leaf voxels 90380698, differ 0, childless lower slots 2218145, differ lower 0, childless upper slots 261534, differ upper 0, root origins 0 |
| PropagateSign | against signedFloodFill | 0.125 | 1 | inactive leaf voxels 177148157, differ 0, childless lower slots 5016653, differ lower 0, childless upper slots 260784, differ upper 0, root origins 0 |
| PropagateSign | against signedFloodFill | 0.0883883 | 1 | inactive leaf voxels 364707203, differ 0, childless lower slots 10426434, differ lower 0, childless upper slots 259323, differ upper 0, root origins 0 |
| PropagateSign | against signedFloodFill | 0.0625 | 1 | inactive leaf voxels 727243156, differ 0, childless lower slots 22044592, differ lower 0, childless upper slots 256212, differ upper 0, root origins 0 |
| PropagateSign | against signedFloodFill | 0.0441942 | 1 | inactive leaf voxels 1464645120, differ 0, childless lower slots 45309926, differ lower 0, childless upper slots 249977, differ upper 0, root origins 0 |
| PartitionGrid | against PruneGrid per label | 1 | 1 | labels 1, byte identical 1 |
| ConnectedComponents+PartitionGrid | against segmentActiveVoxels | 1 | 1 | grids nanovdb 1, grids openvdb 1, same voxels per grid 1 |
| PartitionGrid | against PruneGrid per label | 1 | 2 | labels 2, byte identical 1 |
| ConnectedComponents+PartitionGrid | against segmentActiveVoxels | 1 | 2 | grids nanovdb 2, grids openvdb 2, same voxels per grid 1 |
| PartitionGrid | against PruneGrid per label | 1 | 4 | labels 4, byte identical 1 |
| ConnectedComponents+PartitionGrid | against segmentActiveVoxels | 1 | 4 | grids nanovdb 4, grids openvdb 4, same voxels per grid 1 |
| PartitionGrid | against PruneGrid per label | 1 | 8 | labels 8, byte identical 1 |
| ConnectedComponents+PartitionGrid | against segmentActiveVoxels | 1 | 8 | grids nanovdb 8, grids openvdb 8, same voxels per grid 1 |
| PartitionGrid | against PruneGrid per label | 1 | 16 | labels 16, byte identical 1 |
| ConnectedComponents+PartitionGrid | against segmentActiveVoxels | 1 | 16 | grids nanovdb 16, grids openvdb 16, same voxels per grid 1 |
| PartitionGrid | against PruneGrid per label | 1 | 32 | labels 32, byte identical 1 |
| ConnectedComponents+PartitionGrid | against segmentActiveVoxels | 1 | 32 | grids nanovdb 32, grids openvdb 32, same voxels per grid 1 |
| PartitionGrid | against PruneGrid per label | 1 | 64 | labels 64, byte identical 1 |
| ConnectedComponents+PartitionGrid | against segmentActiveVoxels | 1 | 64 | grids nanovdb 64, grids openvdb 64, same voxels per grid 1 |
| PartitionGrid | against PruneGrid per label | 1 | 128 | labels 128, byte identical 1 |
| ConnectedComponents+PartitionGrid | against segmentActiveVoxels | 1 | 128 | grids nanovdb 128, grids openvdb 128, same voxels per grid 1 |
| csgUnion | bitwise against propagate sign baseline | 1 |  | byte identical 1 |
| csgIntersection | bitwise against propagate sign baseline | 1 |  | byte identical 1 |
| csgDifference | bitwise against propagate sign baseline | 1 |  | byte identical 1 |
| csgUnion | bitwise against openvdb copy | 1 |  | active voxels nanovdb 2569161, active voxels openvdb 2571231, active in both 2569159, active in nanovdb only 2, nanovdb only closer than background 0, active in openvdb only 2072, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 3542417, differ 0, childless lower slots 74076, differ lower 0, childless upper slots 262123, differ upper 0 |
| csgUnion | bitwise against openvdb in place | 1 |  | active voxels nanovdb 2569161, active voxels openvdb 2571231, active in both 2569159, active in nanovdb only 2, nanovdb only closer than background 0, active in openvdb only 2072, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 3542417, differ 0, childless lower slots 74076, differ lower 0, childless upper slots 262123, differ upper 0 |
| csgIntersection | bitwise against openvdb copy | 1 |  | active voxels nanovdb 675781, active voxels openvdb 673633, active in both 673632, active in nanovdb only 2149, nanovdb only closer than background 0, active in openvdb only 1, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 1096763, differ 0, childless lower slots 49786, differ lower 0, childless upper slots 262131, differ upper 0 |
| csgIntersection | bitwise against openvdb in place | 1 |  | active voxels nanovdb 675781, active voxels openvdb 673633, active in both 673632, active in nanovdb only 2149, nanovdb only closer than background 0, active in openvdb only 1, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 1096763, differ 0, childless lower slots 49786, differ lower 0, childless upper slots 262131, differ upper 0 |
| csgDifference | bitwise against openvdb copy | 1 |  | active voxels nanovdb 1641055, active voxels openvdb 1641055, active in both 1641055, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 2340257, differ 0, childless lower slots 65952, differ lower 0, childless upper slots 262126, differ upper 0 |
| csgDifference | bitwise against openvdb in place | 1 |  | active voxels nanovdb 1641055, active voxels openvdb 1641055, active in both 1641055, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 2340257, differ 0, childless lower slots 65952, differ lower 0, childless upper slots 262126, differ upper 0 |
| csgUnion | bitwise against propagate sign baseline | 0.707107 |  | byte identical 1 |
| csgIntersection | bitwise against propagate sign baseline | 0.707107 |  | byte identical 1 |
| csgDifference | bitwise against propagate sign baseline | 0.707107 |  | byte identical 1 |
| csgUnion | bitwise against openvdb copy | 0.707107 |  | active voxels nanovdb 5209730, active voxels openvdb 5212153, active in both 5209730, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 2423, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 7724583, differ 0, childless lower slots 154958, differ lower 0, childless upper slots 262100, differ upper 0 |
| csgUnion | bitwise against openvdb in place | 0.707107 |  | active voxels nanovdb 5209730, active voxels openvdb 5212153, active in both 5209730, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 2423, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 7724583, differ 0, childless lower slots 154958, differ lower 0, childless upper slots 262100, differ upper 0 |
| csgIntersection | bitwise against openvdb copy | 0.707107 |  | active voxels nanovdb 1350826, active voxels openvdb 1348157, active in both 1348157, active in nanovdb only 2669, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 2234710, differ 0, childless lower slots 91301, differ lower 0, childless upper slots 262120, differ upper 0 |
| csgIntersection | bitwise against openvdb in place | 0.707107 |  | active voxels nanovdb 1350826, active voxels openvdb 1348157, active in both 1348157, active in nanovdb only 2669, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 2234710, differ 0, childless lower slots 91301, differ lower 0, childless upper slots 262120, differ upper 0 |
| csgDifference | bitwise against openvdb copy | 0.707107 |  | active voxels nanovdb 3323776, active voxels openvdb 3323776, active in both 3323776, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 5004928, differ 0, childless lower slots 127093, differ lower 0, childless upper slots 262109, differ upper 0 |
| csgDifference | bitwise against openvdb in place | 0.707107 |  | active voxels nanovdb 3323776, active voxels openvdb 3323776, active in both 3323776, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 5004928, differ 0, childless lower slots 127093, differ lower 0, childless upper slots 262109, differ upper 0 |
| csgUnion | bitwise against propagate sign baseline | 0.5 |  | byte identical 1 |
| csgIntersection | bitwise against propagate sign baseline | 0.5 |  | byte identical 1 |
| csgDifference | bitwise against propagate sign baseline | 0.5 |  | byte identical 1 |
| csgUnion | bitwise against openvdb copy | 0.5 |  | active voxels nanovdb 10559174, active voxels openvdb 10561516, active in both 10559174, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 2342, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 16335825, differ 0, childless lower slots 291531, differ lower 0, childless upper slots 262060, differ upper 0 |
| csgUnion | bitwise against openvdb in place | 0.5 |  | active voxels nanovdb 10559174, active voxels openvdb 10561516, active in both 10559174, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 2342, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 16335825, differ 0, childless lower slots 291531, differ lower 0, childless upper slots 262060, differ upper 0 |
| csgIntersection | bitwise against openvdb copy | 0.5 |  | active voxels nanovdb 2695592, active voxels openvdb 2692510, active in both 2692509, active in nanovdb only 3083, nanovdb only closer than background 0, active in openvdb only 1, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 4406359, differ 0, childless lower slots 149969, differ lower 0, childless upper slots 262104, differ upper 0 |
| csgIntersection | bitwise against openvdb in place | 0.5 |  | active voxels nanovdb 2695592, active voxels openvdb 2692510, active in both 2692509, active in nanovdb only 3083, nanovdb only closer than background 0, active in openvdb only 1, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 4406359, differ 0, childless lower slots 149969, differ lower 0, childless upper slots 262104, differ upper 0 |
| csgDifference | bitwise against openvdb copy | 0.5 |  | active voxels nanovdb 6723248, active voxels openvdb 6723248, active in both 6723248, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 10454352, differ 0, childless lower slots 224498, differ lower 0, childless upper slots 262081, differ upper 0 |
| csgDifference | bitwise against openvdb in place | 0.5 |  | active voxels nanovdb 6723248, active voxels openvdb 6723248, active in both 6723248, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 10454352, differ 0, childless lower slots 224498, differ lower 0, childless upper slots 262081, differ upper 0 |
| csgUnion | bitwise against propagate sign baseline | 0.353553 |  | byte identical 1 |
| csgIntersection | bitwise against propagate sign baseline | 0.353553 |  | byte identical 1 |
| csgDifference | bitwise against propagate sign baseline | 0.353553 |  | byte identical 1 |
| csgUnion | bitwise against openvdb copy | 0.353553 |  | active voxels nanovdb 21173299, active voxels openvdb 21176040, active in both 21173299, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 2741, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 34224408, differ 0, childless lower slots 633173, differ lower 0, childless upper slots 261963, differ upper 0 |
| csgUnion | bitwise against openvdb in place | 0.353553 |  | active voxels nanovdb 21173299, active voxels openvdb 21176040, active in both 21173299, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 2741, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 34224408, differ 0, childless lower slots 633173, differ lower 0, childless upper slots 261963, differ upper 0 |
| csgIntersection | bitwise against openvdb copy | 0.353553 |  | active voxels nanovdb 5360803, active voxels openvdb 5356927, active in both 5356927, active in nanovdb only 3876, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 8872285, differ 0, childless lower slots 275305, differ lower 0, childless upper slots 262070, differ upper 0 |
| csgIntersection | bitwise against openvdb in place | 0.353553 |  | active voxels nanovdb 5360803, active voxels openvdb 5356927, active in both 5356927, active in nanovdb only 3876, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 8872285, differ 0, childless lower slots 275305, differ lower 0, childless upper slots 262070, differ upper 0 |
| csgDifference | bitwise against openvdb copy | 0.353553 |  | active voxels nanovdb 13465832, active voxels openvdb 13465832, active in both 13465832, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 21767448, differ 0, childless lower slots 451377, differ lower 0, childless upper slots 262017, differ upper 0 |
| csgDifference | bitwise against openvdb in place | 0.353553 |  | active voxels nanovdb 13465832, active voxels openvdb 13465832, active in both 13465832, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 21767448, differ 0, childless lower slots 451377, differ lower 0, childless upper slots 262017, differ upper 0 |
| csgUnion | bitwise against propagate sign baseline | 0.25 |  | byte identical 1 |
| csgIntersection | bitwise against propagate sign baseline | 0.25 |  | byte identical 1 |
| csgDifference | bitwise against propagate sign baseline | 0.25 |  | byte identical 1 |
| csgUnion | bitwise against openvdb copy | 0.25 |  | active voxels nanovdb 42434126, active voxels openvdb 42437026, active in both 42434126, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 2900, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 68921828, differ 0, childless lower slots 1400423, differ lower 0, childless upper slots 261749, differ upper 0 |
| csgUnion | bitwise against openvdb in place | 0.25 |  | active voxels nanovdb 42434126, active voxels openvdb 42437026, active in both 42434126, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 2900, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 68921828, differ 0, childless lower slots 1400423, differ lower 0, childless upper slots 261749, differ upper 0 |
| csgIntersection | bitwise against openvdb copy | 0.25 |  | active voxels nanovdb 10728886, active voxels openvdb 10724428, active in both 10724427, active in nanovdb only 4459, nanovdb only closer than background 0, active in openvdb only 1, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 17839177, differ 0, childless lower slots 513547, differ lower 0, childless upper slots 262005, differ upper 0 |
| csgIntersection | bitwise against openvdb in place | 0.25 |  | active voxels nanovdb 10728886, active voxels openvdb 10724428, active in both 10724427, active in nanovdb only 4459, nanovdb only closer than background 0, active in openvdb only 1, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 17839177, differ 0, childless lower slots 513547, differ lower 0, childless upper slots 262005, differ upper 0 |
| csgDifference | bitwise against openvdb copy | 0.25 |  | active voxels nanovdb 26984903, active voxels openvdb 26984903, active in both 26984903, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 43870777, differ 0, childless lower slots 992106, differ lower 0, childless upper slots 261868, differ upper 0 |
| csgDifference | bitwise against openvdb in place | 0.25 |  | active voxels nanovdb 26984903, active voxels openvdb 26984903, active in both 26984903, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 43870777, differ 0, childless lower slots 992106, differ lower 0, childless upper slots 261868, differ upper 0 |
| csgUnion | bitwise against propagate sign baseline | 0.176777 |  | byte identical 1 |
| csgIntersection | bitwise against propagate sign baseline | 0.176777 |  | byte identical 1 |
| csgDifference | bitwise against propagate sign baseline | 0.176777 |  | byte identical 1 |
| csgUnion | bitwise against openvdb copy | 0.176777 |  | active voxels nanovdb 84924097, active voxels openvdb 84927920, active in both 84924097, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 3823, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 143312196, differ 0, childless lower slots 3142316, differ lower 0, childless upper slots 261268, differ upper 0 |
| csgUnion | bitwise against openvdb in place | 0.176777 |  | active voxels nanovdb 84924097, active voxels openvdb 84927920, active in both 84924097, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 3823, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 143312196, differ 0, childless lower slots 3142316, differ lower 0, childless upper slots 261268, differ upper 0 |
| csgIntersection | bitwise against openvdb copy | 0.176777 |  | active voxels nanovdb 21459467, active voxels openvdb 21454029, active in both 21454029, active in nanovdb only 5438, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 36424181, differ 0, childless lower slots 1111650, differ lower 0, childless upper slots 261845, differ upper 0 |
| csgIntersection | bitwise against openvdb in place | 0.176777 |  | active voxels nanovdb 21459467, active voxels openvdb 21454029, active in both 21454029, active in nanovdb only 5438, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 36424181, differ 0, childless lower slots 1111650, differ lower 0, childless upper slots 261845, differ upper 0 |
| csgDifference | bitwise against openvdb copy | 0.176777 |  | active voxels nanovdb 54002216, active voxels openvdb 54002216, active in both 54002216, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 91003864, differ 0, childless lower slots 2162097, differ lower 0, childless upper slots 261547, differ upper 0 |
| csgDifference | bitwise against openvdb in place | 0.176777 |  | active voxels nanovdb 54002216, active voxels openvdb 54002216, active in both 54002216, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 91003864, differ 0, childless lower slots 2162097, differ lower 0, childless upper slots 261547, differ upper 0 |
| csgUnion | bitwise against propagate sign baseline | 0.125 |  | byte identical 1 |
| csgIntersection | bitwise against propagate sign baseline | 0.125 |  | byte identical 1 |
| csgDifference | bitwise against propagate sign baseline | 0.125 |  | byte identical 1 |
| csgUnion | bitwise against openvdb copy | 0.125 |  | active voxels nanovdb 169949734, active voxels openvdb 169954005, active in both 169949734, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 4271, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 281445075, differ 0, childless lower slots 7257115, differ lower 0, childless upper slots 260157, differ upper 0 |
| csgUnion | bitwise against openvdb in place | 0.125 |  | active voxels nanovdb 169949734, active voxels openvdb 169954005, active in both 169949734, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 4271, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 281445075, differ 0, childless lower slots 7257115, differ lower 0, childless upper slots 260157, differ upper 0 |
| csgIntersection | bitwise against openvdb copy | 0.125 |  | active voxels nanovdb 42954720, active voxels openvdb 42950001, active in both 42950001, active in nanovdb only 4719, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 71499808, differ 0, childless lower slots 2135752, differ lower 0, childless upper slots 261568, differ upper 0 |
| csgIntersection | bitwise against openvdb in place | 0.125 |  | active voxels nanovdb 42954720, active voxels openvdb 42950001, active in both 42950001, active in nanovdb only 4719, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 71499808, differ 0, childless lower slots 2135752, differ lower 0, childless upper slots 261568, differ upper 0 |
| csgDifference | bitwise against openvdb copy | 0.125 |  | active voxels nanovdb 108069968, active voxels openvdb 108069968, active in both 108069968, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 178995120, differ 0, childless lower slots 4841950, differ lower 0, childless upper slots 260825, differ upper 0 |
| csgDifference | bitwise against openvdb in place | 0.125 |  | active voxels nanovdb 108069968, active voxels openvdb 108069968, active in both 108069968, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 178995120, differ 0, childless lower slots 4841950, differ lower 0, childless upper slots 260825, differ upper 0 |
| csgUnion | bitwise against propagate sign baseline | 0.0883883 |  | byte identical 1 |
| csgIntersection | bitwise against propagate sign baseline | 0.0883883 |  | byte identical 1 |
| csgDifference | bitwise against propagate sign baseline | 0.0883883 |  | byte identical 1 |
| csgUnion | bitwise against openvdb copy | 0.0883883 |  | active voxels nanovdb 340204272, active voxels openvdb 340210141, active in both 340204272, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 5869, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 580711124, differ 0, childless lower slots 15748592, differ lower 0, childless upper slots 257860, differ upper 0 |
| csgUnion | bitwise against openvdb in place | 0.0883883 |  | active voxels nanovdb 340204272, active voxels openvdb 340210141, active in both 340204272, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 5869, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 580711124, differ 0, childless lower slots 15748592, differ lower 0, childless upper slots 257860, differ upper 0 |
| csgIntersection | bitwise against openvdb copy | 0.0883883 |  | active voxels nanovdb 85844490, active voxels openvdb 85838626, active in both 85838626, active in nanovdb only 5864, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 146793974, differ 0, childless lower slots 4231452, differ lower 0, childless upper slots 261000, differ upper 0 |
| csgIntersection | bitwise against openvdb in place | 0.0883883 |  | active voxels nanovdb 85844490, active voxels openvdb 85838626, active in both 85838626, active in nanovdb only 5864, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 146793974, differ 0, childless lower slots 4231452, differ lower 0, childless upper slots 261000, differ upper 0 |
| csgDifference | bitwise against openvdb copy | 0.0883883 |  | active voxels nanovdb 216246656, active voxels openvdb 216246657, active in both 216246656, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 1, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 369090687, differ 0, childless lower slots 10055227, differ lower 0, childless upper slots 259410, differ upper 0 |
| csgDifference | bitwise against openvdb in place | 0.0883883 |  | active voxels nanovdb 216246656, active voxels openvdb 216246657, active in both 216246656, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 1, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 369090687, differ 0, childless lower slots 10055227, differ lower 0, childless upper slots 259410, differ upper 0 |
| csgUnion | bitwise against propagate sign baseline | 0.0625 |  | byte identical 1 |
| csgIntersection | bitwise against propagate sign baseline | 0.0625 |  | byte identical 1 |
| csgDifference | bitwise against propagate sign baseline | 0.0625 |  | byte identical 1 |
| csgUnion | bitwise against openvdb copy | 0.0625 |  | active voxels nanovdb 680729235, active voxels openvdb 680736163, active in both 680729233, active in nanovdb only 2, nanovdb only closer than background 0, active in openvdb only 6930, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 1158716374, differ 0, childless lower slots 33545754, differ lower 0, childless upper slots 253077, differ upper 0 |
| csgUnion | bitwise against openvdb in place | 0.0625 |  | active voxels nanovdb 680729235, active voxels openvdb 680736163, active in both 680729233, active in nanovdb only 2, nanovdb only closer than background 0, active in openvdb only 6930, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 1158716374, differ 0, childless lower slots 33545754, differ lower 0, childless upper slots 253077, differ upper 0 |
| csgIntersection | bitwise against openvdb copy | 0.0625 |  | active voxels nanovdb 171733573, active voxels openvdb 171726488, active in both 171726487, active in nanovdb only 7086, nanovdb only closer than background 0, active in openvdb only 1, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 292793787, differ 0, childless lower slots 8882160, differ lower 0, childless upper slots 259754, differ upper 0 |
| csgIntersection | bitwise against openvdb in place | 0.0625 |  | active voxels nanovdb 171733573, active voxels openvdb 171726488, active in both 171726487, active in nanovdb only 7086, nanovdb only closer than background 0, active in openvdb only 1, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 292793787, differ 0, childless lower slots 8882160, differ lower 0, childless upper slots 259754, differ upper 0 |
| csgDifference | bitwise against openvdb copy | 0.0625 |  | active voxels nanovdb 432665221, active voxels openvdb 432665221, active in both 432665221, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 736555899, differ 0, childless lower slots 21555085, differ lower 0, childless upper slots 256324, differ upper 0 |
| csgDifference | bitwise against openvdb in place | 0.0625 |  | active voxels nanovdb 432665221, active voxels openvdb 432665221, active in both 432665221, active in nanovdb only 0, nanovdb only closer than background 0, active in openvdb only 0, openvdb only closer than background 0, values differ 0, largest difference voxels 0.000000, signs differ 0, inactive leaf voxels 736555899, differ 0, childless lower slots 21555085, differ lower 0, childless upper slots 256324, differ upper 0 |
| meanCurvatureStep | against openvdb meanCurvature | 1 |  | active voxels nanovdb 2605518, active voxels openvdb 2605520, active in both 2605504, active in nanovdb only 14, nanovdb only closer than background 14, active in openvdb only 16, openvdb only closer than background 16, values differ 2521650, largest difference voxels 0.003716, signs differ 0 |
| meanCurvatureStep | against openvdb meanCurvature | 0.707107 |  | active voxels nanovdb 5348491, active voxels openvdb 5348513, active in both 5348471, active in nanovdb only 20, nanovdb only closer than background 20, active in openvdb only 42, openvdb only closer than background 42, values differ 5205712, largest difference voxels 0.005121, signs differ 0 |
| meanCurvatureStep | against openvdb meanCurvature | 0.5 |  | active voxels nanovdb 10925858, active voxels openvdb 10925876, active in both 10925779, active in nanovdb only 79, nanovdb only closer than background 79, active in openvdb only 97, openvdb only closer than background 97, values differ 10692214, largest difference voxels 0.007128, signs differ 0 |
| meanCurvatureStep | against openvdb meanCurvature | 0.353553 |  | active voxels nanovdb 22152013, active voxels openvdb 22152132, active in both 22151827, active in nanovdb only 186, nanovdb only closer than background 186, active in openvdb only 305, openvdb only closer than background 305, values differ 21781049, largest difference voxels 0.008959, signs differ 0 |
| meanCurvatureStep | against openvdb meanCurvature | 0.25 |  | active voxels nanovdb 44702706, active voxels openvdb 44702858, active in both 44702206, active in nanovdb only 500, nanovdb only closer than background 500, active in openvdb only 652, openvdb only closer than background 652, values differ 44029642, largest difference voxels 0.007056, signs differ 0 |
| meanCurvatureStep | against openvdb meanCurvature | 0.176777 |  | active voxels nanovdb 89812314, active voxels openvdb 89812538, active in both 89811282, active in nanovdb only 1032, nanovdb only closer than background 1032, active in openvdb only 1256, openvdb only closer than background 1256, values differ 88558744, largest difference voxels 0.007609, signs differ 0 |
| meanCurvatureStep | against openvdb meanCurvature | 0.125 |  | active voxels nanovdb 180218896, active voxels openvdb 180218860, active in both 180217324, active in nanovdb only 1572, nanovdb only closer than background 1572, active in openvdb only 1536, openvdb only closer than background 1536, values differ 176922436, largest difference voxels 0.005491, signs differ 0 |
| meanCurvatureStep | against openvdb meanCurvature | 0.0883883 |  | active voxels nanovdb 361341536, active voxels openvdb 361341956, active in both 361338629, active in nanovdb only 2907, nanovdb only closer than background 2907, active in openvdb only 3327, openvdb only closer than background 3327, values differ 355367012, largest difference voxels 0.005749, signs differ 0 |
| track | against openvdb track | 1 |  | active voxels nanovdb 38771351, active voxels openvdb 38771926, active in both 38771098, active in nanovdb only 253, nanovdb only closer than background 253, active in openvdb only 828, openvdb only closer than background 828, values differ 34690025, largest difference voxels 0.002591, signs differ 0 |

## Conditions of the run

|  | Cases |
|---|---|
| run | 108 |
| repeated because the first attempt ran throttled | 5 |
| throttled in the attempt that counts | 1 |
| started on a machine that was not idle | 0 |
| ended with a status other than 0 | 8 |

A time with "†" after it is of a case that ran throttled in the attempt that counts, after one repeat: the machine reaches its thermal limit under this load by itself, so the time stands as the machine's own and is marked, not dropped. Time under the CPU's package throttle, per such case: 14 ms of 59.1 s.

Largest values sampled over all cases: GPU power 585.36 W, GPU temperature 80 C, CPU temperature 104 C.

## Reproducing

Build with `scripts/build.sh` (its header names the environment variables), then run the command of the log's header (the line "command:" above) with the inputs of `BENCHMARK_DESIGN.md`, section 6.1, and `scripts/report.py <log>`.
