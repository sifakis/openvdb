#!/usr/bin/env python3
# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""report.py: the tables and plots of the benchmark, from the raw log that scripts/run.py wrote.

    scripts/report.py <raw log> [--out BENCHMARK.md] [--plots results/plots]

Every number of the report is read from the log (BENCHMARK_DESIGN.md, rule 10): a time is the median of the timed
runs of a case, with the smallest and the largest in brackets; a ratio is the ratio of two such medians. Lines of
the log behind "#throttled" (a case that was repeated) are not read; a time of a case whose counted attempt ran
throttled as well has the mark of THROTTLED after it. Needs matplotlib.
"""
import argparse
import shlex
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Colors that stay apart for colorblind readers (Okabe and Ito); a method also has its own marker and line style.
BLUE, GREEN, VERMILLION, ORANGE, PURPLE, BLACK = "#0072B2", "#009E73", "#D55E00", "#E69F00", "#CC79A7", "#000000"

# The mark after a time of a case whose counted attempt ran throttled; "Conditions of the run" explains it.
THROTTLED = " †"


def parse(path):
    """The log as (header comment lines, records, comment lines after the header). A record is a dict of its fields;
    the records of a case whose counted attempt ran throttled also have "_throttled"."""
    header, records, comments = [], [], []
    in_header = True
    first_of_case = 0
    for line in Path(path).read_text().splitlines():
        if line.startswith("# part:"):
            in_header = False
        if line.startswith("# case:"):
            first_of_case = len(records)
        if line.startswith("# case ends:") and " throttled=1 " in line:
            for record in records[first_of_case:]:
                record["_throttled"] = "1"
        if line.startswith("#"):
            (header if in_header else comments).append(line)
            continue
        if not line.strip():
            continue
        record = {}
        for token in shlex.split(line):
            name, _, value = token.partition("=")
            record[name] = value
        records.append(record)
    return header, records, comments


def matches(record, where):
    return all(record.get(name) == value for name, value in where.items())


def number(text):
    return float(text) if "." in text or "e" in text else int(text)


def summary(times):
    """Median, smallest and largest of a list of times, as text; '' for none."""
    if not times:
        return ""
    med = statistics.median(times)
    digits = 3 if med < 10 else 2 if med < 100 else 1 if med < 1000 else 0
    text = f"{med:,.{digits}f}"
    if len(times) > 1:
        text += f" ({min(times):,.{digits}f} to {max(times):,.{digits}f})"
    return text


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


class Report:
    def __init__(self, records, plots, plots_relative):
        self.records, self.plots, self.plots_relative = records, Path(plots), plots_relative
        self.plots.mkdir(parents=True, exist_ok=True)
        self.text = []

    def add(self, text=""):
        self.text.append(text)

    def times(self, **where):
        return [float(r["time_ms"]) for r in self.records if "time_ms" in r and "run" in r and matches(r, where)]

    def cell(self, **where):
        """The times that match as the text of a table cell: their summary, with the mark of a throttled case; '' for none."""
        picked = [r for r in self.records if "time_ms" in r and "run" in r and matches(r, where)]
        text = summary([float(r["time_ms"]) for r in picked])
        return text + THROTTLED if text and any("_throttled" in r for r in picked) else text

    def plot(self, name, title, x_label, y_label, curves):
        """curves: (label, color, marker, line style, [(x, median, smallest, largest)]). Logarithmic axes."""
        figure, axes = plt.subplots(figsize=(6.2, 4.2))
        for label, color, marker, style, points in curves:
            if not points:
                continue
            points = sorted(points)
            x = [p[0] for p in points]
            axes.plot(x, [p[1] for p in points], color=color, marker=marker, linestyle=style, linewidth=2, markersize=6, label=label)
            axes.vlines(x, [p[2] for p in points], [p[3] for p in points], color=color, linewidth=1)
        axes.set_xscale("log"), axes.set_yscale("log")
        axes.set_xlabel(x_label), axes.set_ylabel(y_label), axes.set_title(title, fontsize=11)
        axes.grid(True, which="major", color="#DDDDDD", linewidth=0.6)
        axes.legend(frameon=False, fontsize=9)
        figure.tight_layout()
        for extension in ("png", "pdf"):
            figure.savefig(self.plots / f"{name}.{extension}", dpi=160)
        plt.close(figure)
        self.add(f"![{title}]({self.plots_relative}/{name}.png)\n")

    def comparison(self, name, title, sweep, x_field, x_label, methods, per_x=False, where=None):
        """One paragraph over one sweep: a table and a plot. methods: (label, color, marker, style, fields that pick the lines).
        per_x: the times are divided by x (the time per copy)."""
        where = dict(where or {}, sweep=sweep)
        xs = sorted({number(r[x_field]) for r in self.records if matches(r, where) and x_field in r and "time_ms" in r
                     and any(matches(r, m[4]) for m in methods)})
        if not xs:
            return False
        curves, rows = [], []
        for label, color, marker, style, pick in methods:
            points = []
            for x in xs:
                t = [float(r["time_ms"]) for r in self.records if matches(r, where) and matches(r, pick) and "run" in r
                     and x_field in r and number(r[x_field]) == x]
                if t:
                    scale = 1.0 / x if per_x else 1.0
                    points.append((x, statistics.median(t) * scale, min(t) * scale, max(t) * scale))
            curves.append((label, color, marker, style, points))
        for x in xs:
            row = [f"{x:,}"]
            for label, color, marker, style, pick in methods:
                picked = [r for r in self.records if matches(r, where) and matches(r, pick) and "run" in r and x_field in r and number(r[x_field]) == x]
                text = summary([float(r["time_ms"]) for r in picked]) or "none"
                row.append(text + THROTTLED if any("_throttled" in r for r in picked) else text)
            rows.append(row)
        self.add(table([x_label] + [m[0] + ", ms" for m in methods], rows))
        self.plot(name, title, x_label, "time per copy, ms" if per_x else "time, ms", curves)
        return True

    def notes(self, **where):
        """The lines the run script added for steps that did not fit, failed or were not run."""
        for r in self.records:
            if not matches(r, where):
                continue
            step = " ".join(f"{k}={v}" for k, v in r.items() if k in ("voxel_size", "splits", "copies", "band"))
            if r.get("does_not_fit") == "1":
                self.add(f"- {r.get('op')}, {step}: the NanoVDB side does not fit in device memory; the sweep ends here.")
            elif r.get("failed") == "1":
                self.add(f"- {r.get('op')}, {step}: {r.get('side', 'the case')} failed ({r.get('reason', 'exit ' + r.get('exit', '?'))}).")
            elif r.get("not_run") == "1":
                self.add(f"- {r.get('op')}, {step}: OpenVDB not run ({r.get('reason')}).")
            elif r.get("not_finished") == "1":
                self.add(f"- {r.get('op')}, {step}: the OpenVDB call was stopped after {r.get('stopped_after_s')} s.")
        self.add()


NANO = ("nanovdb", BLUE, "o", "-")
OPEN = ("openvdb", VERMILLION, "^", "--")


def examples(report):
    """The examples' table (BENCHMARK_DESIGN.md, section 4), from the line that ends each example's run."""
    records = [r for r in report.records if r.get("part") == "examples"]
    pile = [r for r in report.records if r.get("op") == "MeshToSDF+PropagateSign" and r.get("input") == "pile" and r.get("mode") == "ball" and "run" in r]
    if not records and not pile:
        return

    def mark(record):
        return THROTTLED if "_throttled" in record else ""

    def count(text):
        return f"{int(text):,}"

    def seconds(ms):
        return f"{ms / 1000:,.1f} s" if ms < 600e3 else f"{ms / 3600e3:,.2f} h"

    def stages(record, per):
        return ", ".join(f"{name.replace('_', ' ')} {float(value):,.3f}" for name, value in
                         (token.split("=") for token in record.get("stage_ms", "").split())) + (f" (ms {per})" if record.get("stage_ms") else "")

    report.add("## Examples\n")
    report.add("Each example run again for this table. The time is that of the computation alone: no file is read or written and nothing is "
               "copied to the host inside it. A simulation runs once and has its total and its time per step; a construction has the median "
               "of its timed runs, with the smallest and the largest in brackets. Memory is the most device memory in use during the time.\n")
    rows, breakdown, failed = [], [], []
    for r in pile[:1]:
        text = report.cell(op="MeshToSDF+PropagateSign", input="pile", mode="ball")
        rows.append(["Mesh pile", "`MeshToSDF` + `PropagateSign` of the assembled scene", f"{count(r['triangles'])} triangles", count(r["active_voxels"]),
                     f"{r['runs']} runs", text + " ms", "", r["peak_MiB"]])
    for r in records:
        example = r.get("example")
        if r.get("failed") == "1":
            failed.append(f"- {example}: the run failed (exit status {r.get('exit', '?')}).")
        elif example == "hydra":
            rows.append(["Hydra", "the assembly: 17 conversions, 17 sign propagations, 8 intersections, 8 unions",
                         f"{count(r['triangles'])} triangles, {r['extent_voxels']} voxels along the body", count(r["active_voxels"]), f"{r['runs']} runs",
                         f"{float(r['time_ms']):,.1f} ({float(r['time_min_ms']):,.1f} to {float(r['time_max_ms']):,.1f}) ms" + mark(r), "", r["peak_MiB"]])
            breakdown.append(["Hydra", stages(r, "per assembly, medians")])
        elif example == "mean_curvature_flow" and r.get("stage_times") == "0":
            rows.append(["Mean curvature flow of the hydra", "the steps: curvature motion with volume preservation, `track()`", f"{count(r['active_voxels_start'])} active voxels",
                         f"{count(r['active_voxels_end'])} at the end, {count(r['active_voxels_max'])} at most", f"{count(r['steps'])} steps",
                         seconds(1000 * float(r["sim_time_s"])) + mark(r), f"{float(r['per_step_ms']):.3f} ms", r["peak_MiB"]])
        elif example == "mean_curvature_flow":
            breakdown.append(["Mean curvature flow of the hydra",
                              stages(r, f"per step, from a second run with timers between the stages, which took {seconds(1000 * float(r['sim_time_s']))}") + mark(r)])
        elif example == "city_flood":
            note = "" if r.get("first_step") == "1" else f" (the process continued from step {r['first_step']}: not the whole run)"
            rows.append(["City flood", "the steps: advection, band update, domain rebuild, pressure, extrapolation, end-of-step rule" + note,
                         f"{count(r['band_voxels_start'])} voxels of the water's band, {count(r['active_voxels_start'])} of the domain",
                         f"band {count(r['band_voxels_end'])} at the end, {count(r['band_voxels_max'])} at most; domain {count(r['active_voxels_end'])}, {count(r['active_voxels_max'])}",
                         f"{count(r['steps'])} steps", seconds(1000 * float(r["sim_time_s"])) + mark(r), f"{float(r['per_step_ms']):.1f} ms", r["peak_MiB"] + " (the solids' level set not counted)"])
            breakdown.append(["City flood", stages(r, "per step")])
    report.add(table(["Example", "What the time covers", "Input", "Active voxels of the result", "Steps or runs", "Time", "Per step", "Peak device memory, MiB"], rows))
    if breakdown:
        report.add(table(["Example", "Time per stage"], breakdown))
    for line in failed:
        report.add(line)
    report.add()


def narrow_gaps(report):
    records = [r for r in report.records if r.get("part") == "narrow_gaps"]
    if not records:
        return
    report.add("## Ball certification: narrow gaps\n")
    report.add("A block of 60 plates; every lattice point between the plates is judged against the block's formulas. "
               "\"Plate points signed outside\" and \"gap points signed inside\" are the points with the wrong sign; a gap is "
               "open when a walk from outside the block, through points signed outside, reaches the middle of its length.\n")
    names = {"MeshToSDF_ball": "MeshToSDF, ball certification", "openvdb_meshToVolume": "OpenVDB meshToVolume"}
    rotations = list(dict.fromkeys(r["rotation"] for r in records))
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True)
    styles = {"MeshToSDF_ball": (BLUE, "-"), "openvdb_meshToVolume": (VERMILLION, "--")}
    markers = ["o", "s", "^", "D", "v"]
    for rotation in rotations:
        turn = next(r for r in records if r["rotation"] == rotation)
        report.add(f"**Rotation \"{rotation}\"** ({turn['turn_z_deg']}, {turn['turn_x_deg']} and {turn['turn_y_deg']} degrees about z, x and y), "
                   f"plates {turn['thickness_voxels']} voxels thick.\n")
        rows = []
        for gap in sorted({float(r["gap_voxels"]) for r in records if r["rotation"] == rotation}, reverse=True):
            row = [f"{gap:g}"]
            for method in names:
                r = next((r for r in records if r["rotation"] == rotation and float(r["gap_voxels"]) == gap and r["method"] == method), None)
                if not r:
                    row += ["none"] * 3
                    continue
                plate, plate_wrong = int(r["plate_points"]), int(r["plate_points_signed_outside"])
                gap_points, gap_wrong = int(r["gap_points"]), int(r["gap_points_signed_inside"])
                row += [f"{plate_wrong:,} of {plate:,} ({100 * plate_wrong / plate:.2f}%)", f"{gap_wrong:,} of {gap_points:,} ({100 * gap_wrong / gap_points:.2f}%)",
                        f"{r['gaps_open_to_their_middle']} of {r['gaps']}"]
            rows.append(row)
        report.add(table(["Gap, voxels"] + [f"{names[m]}: {what}" for m in names for what in ("plate points signed outside", "gap points signed inside", "gaps open")], rows))
        for method, (color, style) in styles.items():
            points = sorted((float(r["gap_voxels"]), 100 * int(r["plate_points_signed_outside"]) / int(r["plate_points"]),
                             100 * int(r["gap_points_signed_inside"]) / int(r["gap_points"]))
                            for r in records if r["rotation"] == rotation and r["method"] == method)
            marker = markers[rotations.index(rotation) % len(markers)]
            label = f"{names[method]}, {rotation}"
            axes[0].plot([p[0] for p in points], [p[1] for p in points], color=color, linestyle=style, marker=marker, linewidth=2, markersize=6, label=label)
            axes[1].plot([p[0] for p in points], [p[2] for p in points], color=color, linestyle=style, marker=marker, linewidth=2, markersize=6, label=label)
    axes[0].set_title("Plate points signed outside", fontsize=11), axes[1].set_title("Gap points signed inside", fontsize=11)
    for a in axes:
        a.set_xlabel("gap width, voxels"), a.set_ylabel("share of the points, %"), a.grid(True, color="#DDDDDD", linewidth=0.6), a.set_ylim(-3, 103)
    axes[1].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    for extension in ("png", "pdf"):
        figure.savefig(report.plots / f"narrow_gaps.{extension}", dpi=160)
    plt.close(figure)
    report.add(f"![Wrongly signed points against the gap width]({report.plots_relative}/narrow_gaps.png)\n")


def mesh_to_sdf(report):
    records = report.records
    conversions = [r for r in records if r.get("op") == "MeshToSDF+PropagateSign" and r.get("mode") == "ball" and "run" in r]
    if not conversions:
        return
    # The size of a step is its active voxels with ball certification; the OpenVDB lines of the step get the same.
    size = {(r["input"], r["sweep"], r["voxel_size"], r["splits"], r["copies"]): r["active_voxels"] for r in conversions}
    for r in records:
        key = (r.get("input"), r.get("sweep"), r.get("voxel_size"), r.get("splits"), r.get("copies"))
        if key in size and r.get("op") in ("MeshToSDF+PropagateSign", "meshToVolume", "meshToLevelSet", "MeshToSDF"):
            r["size_voxels"] = size[key]
    methods = [("MeshToSDF + PropagateSign, ball certification", BLUE, "o", "-", {"op": "MeshToSDF+PropagateSign", "mode": "ball"}),
               ("MeshToSDF + PropagateSign, heuristic", GREEN, "s", "-", {"op": "MeshToSDF+PropagateSign", "mode": "heuristic"}),
               ("OpenVDB meshToVolume, matching flags", VERMILLION, "^", "--", {"op": "meshToVolume"}),
               ("OpenVDB meshToLevelSet, default", ORANGE, "v", "--", {"op": "meshToLevelSet"})]
    report.add("## Mesh to SDF\n")
    report.add("NanoVDB: `MeshToSDF` followed by `PropagateSign`, with each of the two signing modes. OpenVDB: `meshToVolume` without "
               "renormalization and without the removal of intersecting voxels (the matching work), and the default `meshToLevelSet`.\n")
    for sweep, x_field, x_label, per_x, title in (("finer_voxels", "size_voxels", "active voxels", False, "the hydra, finer voxels"),
                                                   ("more_triangles", "triangles", "triangles", False, "the hydra, more triangles at voxel size 1"),
                                                   ("more_copies", "copies", "copies of the hydra", True, "copies of the hydra at voxel size 1")):
        if not any(r["sweep"] == sweep and r["input"] == "hydra" for r in conversions):
            continue
        report.add(f"### Mesh to SDF: {title}\n")
        if report.comparison(f"mesh_to_sdf_{sweep}", f"Mesh to SDF: {title}", sweep, x_field, x_label, methods, per_x, {"input": "hydra"}):
            rows = []
            for r in sorted((r for r in conversions if r["sweep"] == sweep and r["input"] == "hydra" and r["run"] == "1"), key=lambda r: number(r.get(x_field, r["active_voxels"]))):
                heuristic = next((h for h in records if h.get("op") == "MeshToSDF+PropagateSign" and h.get("mode") == "heuristic" and h.get("run") == "1"
                                  and all(h[k] == r[k] for k in ("input", "sweep", "voxel_size", "splits", "copies"))), {})
                rows.append([r["voxel_size"], r["splits"], r["copies"], f"{int(r['triangles']):,}", f"{int(r['active_voxels']):,}", r["peak_MiB"], heuristic.get("peak_MiB", "none")])
            report.add(table(["Voxel size", "Splits", "Copies", "Triangles", "Active voxels", "Peak device memory, MiB: ball certification", "heuristic"], rows))
        report.notes(op="MeshToSDF+PropagateSign", input="hydra", sweep=sweep)

    pile = [r for r in conversions if r["input"] == "pile"]
    if pile:
        report.add("### Mesh to SDF: the mesh pile\n")
        r = pile[0]
        rows = [[label, report.cell(input="pile", **pick) or "none"] for label, _, _, _, pick in methods]
        report.add(f"{int(r['triangles']):,} triangles, {int(r['active_voxels']):,} active voxels, voxel size {r['voxel_size']}, nesting rule {r['nesting']}; "
                   f"peak device memory with ball certification {r['peak_MiB']} MiB.\n")
        report.add(table(["Method", "Time, ms"], rows))
        report.notes(op="MeshToSDF+PropagateSign", input="pile")

    stages = [r for r in records if r.get("op") == "MeshToSDF" and "stage" in r and r.get("sweep") == "finer_voxels"]
    if stages:
        report.add("### Mesh to SDF: time per stage\n")
        report.add("One more conversion per mode, timed by the converter's own timers, which wait for the device after every stage; "
                   "these times are not parts of the totals above.\n")
        names = list(dict.fromkeys(r["stage"] for r in stages))
        rows = []
        for key in sorted({(number(r["size_voxels"]), r["mode"]) for r in stages}):
            row = [f"{key[0]:,}", key[1]]
            for name in names:
                found = [r["time_ms"] for r in stages if number(r["size_voxels"]) == key[0] and r["mode"] == key[1] and r["stage"] == name]
                row.append(found[0] if found else "")
            rows.append(row)
        report.add(table(["Active voxels", "Mode"] + [n.replace("_", " ") + ", ms" for n in names], rows))

    checks = [r for r in records if r.get("check") == "against_meshToVolume"]
    if checks:
        report.add("### Mesh to SDF: agreement with `meshToVolume`\n")
        rows = [[r["input"], r["sweep"], r["voxel_size"], r["splits"], r["copies"], r["mode"], f"{int(r['active_in_both']):,}", f"{int(r['active_in_nanovdb_only']):,}",
                 f"{int(r['active_in_openvdb_only']):,}", f"{int(r['sign_differs_within_0.55_voxel']):,}", f"{int(r['sign_differs_0.55_to_1_voxel']):,}",
                 f"{int(r['sign_differs_beyond_1_voxel']):,}", r["largest_difference_voxels"]] for r in checks]
        report.add(table(["Input", "Sweep", "Voxel size", "Splits", "Copies", "Mode", "Active in both", "In NanoVDB only", "In OpenVDB only",
                          "Sign differs within 0.55 voxel of the mesh", "0.55 to 1 voxel", "beyond 1 voxel", "Largest difference where the signs agree, voxels"], rows))


def operators(report):
    records = report.records

    def nano(label, **pick):
        return (label,) + NANO[1:] + (dict(pick, side="nanovdb"),)

    def openvdb(label, **pick):
        return (label,) + OPEN[1:] + (dict(pick, side="openvdb"),)

    # The last entry of a paragraph is the name the run script gives its cases in the lines it adds for a step that did not fit, failed or was not run.
    paragraphs = [
        ("Connected components", "connected_components", "finer_voxels", "active_voxels", "active voxels", False,
         [nano("ConnectedComponents", op="ConnectedComponents"), openvdb("OpenVDB extractActiveVoxelSegmentMasks", op="extractActiveVoxelSegmentMasks")], "cc"),
        ("Sign propagation", "sign_propagation", "finer_voxels", "active_voxels", "active voxels", False,
         [nano("PropagateSign", op="PropagateSign"), openvdb("OpenVDB signedFloodFill", op="signedFloodFill")], "sign"),
        ("Partitioning", "partitioning", "more_copies", "copies", "copies of the hydra (components)", True,
         [nano("ConnectedComponents + PartitionGrid", op="ConnectedComponents+PartitionGrid"),
          ("PartitionGrid alone", GREEN, "s", "-", {"op": "PartitionGrid", "side": "nanovdb"}),
          ("NanoVDB PruneGrid once per label", PURPLE, "D", ":", {"op": "PruneGrid_per_label", "side": "nanovdb"}),
          openvdb("OpenVDB segmentActiveVoxels", op="segmentActiveVoxels")], "partition"),
        ("Mean curvature step", "mean_curvature_step", "finer_voxels", "active_voxels", "active voxels (band of 5 voxels)", False,
         [nano("mean curvature step + track()", op="meanCurvatureStep"), openvdb("OpenVDB LevelSetFilter::meanCurvature", op="meanCurvatureStep")], "curvature"),
    ]
    for title, name, sweep, x_field, x_label, per_x, methods, case in paragraphs:
        if not any(matches(r, methods[0][4]) for r in records):
            continue
        report.add(f"## {title}\n")
        report.comparison(name, f"{title}: the hydra", sweep, x_field, x_label, methods, per_x)
        for op in sorted({m[4]["op"] for m in methods} | {case}):
            report.notes(op=op, sweep=sweep)

    if any(r.get("op") == "csgUnion" for r in records):
        report.add("## CSG\n")
        report.add("Two copies of the hydra, the second moved by a quarter of its longest side. \"Bitwise\" is the operation of this branch; the baseline "
                   "merges the two bands, prunes and reruns `PropagateSign`. OpenVDB \"copy\" leaves its inputs intact, as the NanoVDB operations do; "
                   "\"in place\" consumes them.\n")
        for op, word in (("csgUnion", "union"), ("csgIntersection", "intersection"), ("csgDifference", "difference")):
            report.add(f"### CSG: {word}\n")
            report.comparison(f"csg_{word}", f"CSG {word}: two hydras", "finer_voxels", "active_voxels", "active voxels of one operand",
                              [("NanoVDB, bitwise", BLUE, "o", "-", {"op": op, "method": "bitwise"}),
                               ("NanoVDB, PropagateSign baseline", GREEN, "s", "-", {"op": op, "method": "propagate_sign_baseline"}),
                               ("OpenVDB, copy", VERMILLION, "^", "--", {"op": op, "method": "copy"}),
                               ("OpenVDB, in place", ORANGE, "v", "--", {"op": op, "method": "in_place"})])
        stages = [r for r in records if r.get("op", "").startswith("csg") and "stage" in r]
        if stages:
            report.add("### CSG: time per stage of the two NanoVDB forms\n")
            report.add("One more call of each operation in each form, timed by the operation's own timers, which wait for the device after "
                       "every stage; these times are not parts of the totals above. Milliseconds.\n")
            for method, title in (("bitwise", "Bitwise"), ("propagate_sign_baseline", "PropagateSign baseline")):
                names = list(dict.fromkeys(r["stage"] for r in stages if r["method"] == method))
                rows = []
                for key in sorted({(number(r["active_voxels"]), r["op"]) for r in stages if r["method"] == method}):
                    found = {r["stage"]: r["time_ms"] for r in stages if r["method"] == method and number(r["active_voxels"]) == key[0] and r["op"] == key[1]}
                    rows.append([f"{key[0]:,}", key[1]] + [found.get(name, "") for name in names])
                report.add(f"{title}:\n")
                report.add(table(["Active voxels of one operand", "Operation"] + [n.replace("_", " ") for n in names], rows))
        report.notes(op="csg")

    track = [r for r in records if r.get("op") == "track" and "run" in r]
    if track:
        report.add("## Level-set tracking\n")
        r = track[0]
        report.add(f"Input \"{r['input']}\": {int(r['active_voxels']):,} active voxels, background {r['band']} voxels. Fifth-order WENO, second-order TVD "
                   "Runge-Kutta, the same pseudo-time step and step count on both sides. The three parts are timed in a pass of their own.\n")
        rows = [[part, report.cell(op="track", side="nanovdb", method=part) or "none", report.cell(op="track", side="openvdb", method=part) or "none"]
                for part in ("track", "dilate", "normalize", "prune")]
        report.add(table(["Part", "NanoVDB, ms", "OpenVDB, ms"], rows))
        report.notes(op="track")

    checks = [r for r in records if "check" in r and r.get("check") != "against_meshToVolume" and r.get("part") == "comparison"]
    if checks:
        report.add("## Agreement checks of the operators\n")
        report.add("One line per check of the log; the fields are the log's.\n")
        rows = []
        for r in checks:
            skip = ("part", "op", "input", "sweep", "voxel_size", "copies", "band", "active_voxels", "check")
            rows.append([r["op"], r["check"].replace("_", " "), r.get("voxel_size", ""), r.get("copies", ""),
                         ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in r.items() if k not in skip and not k.startswith("_"))])
        report.add(table(["Operator", "Check", "Voxel size", "Copies", "Result"], rows))


def conditions(report, comments):
    ends = [c for c in comments if c.startswith("# case ends:")]
    repeated = sum(c.startswith("# case ran throttled") for c in comments)
    not_idle = sum("idle=0" in c for c in ends)
    still_throttled = sum("throttled=1" in c for c in ends)
    failed = [c for c in ends if " exit=0 " not in c]
    report.add("## Conditions of the run\n")
    report.add(table(["", "Cases"], [["run", len(ends)], ["repeated because the first attempt ran throttled", repeated],
                                      ["throttled in the attempt that counts", still_throttled], ["started on a machine that was not idle", not_idle],
                                      ["ended with a status other than 0", len(failed)]]))
    marked = [c for c in ends if " throttled=1 " in c]
    if marked:
        fields = [dict(f.split("=", 1) for f in c.split() if "=" in f) for c in marked]
        spans = ", ".join(f"{f.get('cpu_package_throttled_ms', '?')} ms of {f.get('wall_s', '?')} s" for f in fields)
        report.add(f"A time with \"{THROTTLED.strip()}\" after it is of a case that ran throttled in the attempt that counts, after one repeat: the "
                   "machine reaches its thermal limit under this load by itself, so the time stands as the machine's own and is marked, not "
                   f"dropped. Time under the CPU's package throttle, per such case: {spans}.\n")
    powers = [float(f.split("=")[1]) for c in ends for f in c.split() if f.startswith("gpu_power_W_max=")]
    gpu_temps = [float(f.split("=")[1]) for c in ends for f in c.split() if f.startswith("gpu_temp_C_max=")]
    cpu_temps = [float(f.split("=")[1]) for c in ends for f in c.split() if f.startswith("cpu_temp_C_max=")]
    if powers:
        report.add(f"Largest values sampled over all cases: GPU power {max(powers):g} W, GPU temperature {max(gpu_temps):g} C, CPU temperature {max(cpu_temps):g} C.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "BENCHMARK.md"))
    parser.add_argument("--plots", help="folder of the plots (default: results/plots next to the report)")
    args = parser.parse_args()
    out = Path(args.out)
    plots = Path(args.plots) if args.plots else out.parent / "results" / "plots"
    header, records, comments = parse(args.log)
    try:
        relative = plots.resolve().relative_to(out.parent.resolve()).as_posix()
    except ValueError:
        relative = plots.resolve().as_posix()
    report = Report(records, plots, relative)
    report.add("# Benchmark\n")
    report.add(f"Written by `scripts/report.py` from `{Path(args.log).name}`; do not edit. The plan and the rules of the comparison are in "
               "`BENCHMARK_DESIGN.md`. Times are medians of the timed runs, with the smallest and the largest in brackets. NanoVDB runs on the "
               "GPU and OpenVDB on the CPU of the same machine, with all its cores; a ratio of two times is a statement about these two devices.\n")
    report.add("## Machine and build\n")
    report.add("```\n" + "\n".join(line[2:] for line in header) + "\n```\n")
    examples(report)
    narrow_gaps(report)
    mesh_to_sdf(report)
    operators(report)
    conditions(report, comments)
    report.add("## Reproducing\n")
    report.add("Build with `scripts/build.sh` (its header names the environment variables), then run the command of the log's header "
               "(the line \"command:\" above) with the inputs of `BENCHMARK_DESIGN.md`, section 6.1, and `scripts/report.py <log>`.\n")
    out.write_text("\n".join(report.text))
    print("report:", out, "plots:", plots)


if __name__ == "__main__":
    sys.exit(main())
