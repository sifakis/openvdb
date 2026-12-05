#!/usr/bin/env python3
# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
"""run.py: runs the cases of the benchmark, each in its own process, and writes the raw log.

    scripts/run.py --hydra <hydra.obj> [--pile <soup.bin>] [--water <water.band>] [--parts <list>] [--out <log>]
                   [--hydra-scene <scene.txt>] [--city-scene <dir>] [--work <dir>]

The parts (BENCHMARK_DESIGN.md, sections 4 to 6), in the order they run; --parts takes a comma-separated choice:
    narrow_gaps   the plate block at every gap width and rotation                       (bin/narrow_gaps)
    mesh_to_sdf   the hydra over finer voxels, more triangles and more copies; the pile  (bin/mesh_to_sdf)
    cc, sign      connected components and sign propagation over finer voxels            (bin/band_operators)
    partition     partitioning over more copies                                          (bin/band_operators)
    csg           the three Boolean operations over finer voxels                         (bin/level_set_operators)
    curvature     the mean curvature step over finer voxels, band of 5 voxels            (bin/level_set_operators)
    ex_hydra      example: the assembly of the hydra                                     (../ex_csg_nanovdb_cuda/hydra)
    ex_flow       example: the mean curvature flow of that hydra, twice (total; stages)  (../ex_mean_curvature_flow_cuda)
    ex_flood      example: the city flood, and the water it hands to its tracker         (../ex_fluid_city_flood_cuda)
    track         level-set tracking on the water                                        (bin/level_set_operators)
A part whose input is not given is left out and the log says so.

The examples (scripts/build_examples.sh builds their programs) put what they make into --work: the level sets of
their inputs, their own output and, as <part>_<step>.log, everything a program printed; of that, the log gets the
lines of name=value fields ("part=examples ..."). An input is prepared before the case that is timed (a conversion
to a level set, the state of the flood at the time of its water); a preparation is not a case: it is not watched
and its time is in no table. An example that runs for hours (ex_flow, ex_flood) is not repeated when it ran
throttled; the log says that it did. The flood writes a state file every --city-state-every simulated seconds, as
its own run_city.sh does; if its process fails, a new one continues from the newest state file, and the log has a
line for the process that failed ("part=examples example=city_flood_attempt ..."). ex_flow takes the hydra that
ex_hydra made in --work, and track takes the water of ex_flood there unless --water names another.

Around every case the script
  - waits until no other process computes on the GPU and the GPU and the CPU are idle, and records what it saw;
  - records the GPU's power and temperature and the CPU's temperature during the case, and for how long the
    driver's counters say the GPU's clocks were held back;
  - repeats the case once if the GPU was slowed down for heat or by a power brake, or the CPU's package was
    throttled; the lines of the first attempt stay in the log behind "#throttled".
The programs themselves wait for the CPU to cool before each timed CPU block (common.h).

How a sweep ends: at the first step whose NanoVDB side does not fit in device memory (exit status 2). Where the
OpenVDB side does not finish within the hour or runs out of host memory, the log says so and the larger steps of that
sweep run without OpenVDB (--openvdb-after-failure try: with it).

Only the Python standard library is used.
"""
import argparse
import datetime
import glob
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
BIN = HERE / "bin"
EXAMPLES = HERE.parent  # the folder of all examples
HYDRA = EXAMPLES / "ex_csg_nanovdb_cuda" / "hydra" / "bin"
FLOW, FLOOD = EXAMPLES / "ex_mean_curvature_flow_cuda" / "bin", EXAMPLES / "ex_fluid_city_flood_cuda" / "bin"

GAPS = [4, 3.5, 3, 2.5, 2, 1.75, 1.5, 1.25, 1]                     # voxels
ROTATIONS = [("none", 0, 0, 0), ("cooler", 17, 3, 6), ("oblique", 17, 11, 23)]  # name, degrees about z, x, y
COUNTERS = ["sw_power_cap", "sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown"]
SLOWED = COUNTERS[1:]  # these make a case count as throttled; the power cap is the card at its power limit


def output_of(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def gpu_values(fields):
    """One nvidia-smi query; None if the driver does not know a field."""
    text = output_of(["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits", "-i", "0"])
    values = [v.strip() for v in text.split(",")]
    return values if text and len(values) == len(fields) and "not a valid field" not in text.lower() else None


def throttle_counters():
    """Microseconds the GPU's clocks were held back since the driver loaded, per reason; None if not available."""
    values = gpu_values(["clocks_event_reasons_counters." + name for name in COUNTERS])
    try:
        return [int(v) for v in values] if values else None
    except ValueError:
        return None


def cpu_temperature_file():
    for name_file in sorted(glob.glob("/sys/class/hwmon/hwmon*/name")):
        if Path(name_file).read_text().strip() in ("coretemp", "k10temp", "zenpower"):
            candidate = Path(name_file).parent / "temp1_input"
            if candidate.exists():
                return str(candidate)
    return ""


def cpu_temperature(path):
    try:
        return int(Path(path).read_text()) / 1000.0
    except (OSError, ValueError):
        return -1.0


def cpu_throttle_ms():
    """Milliseconds the CPU package was throttled for heat since boot (Intel only); None elsewhere."""
    try:
        return int(Path("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_total_time_ms").read_text())
    except (OSError, ValueError):
        return None


def cpu_busy(seconds=1.0):
    """The share of the CPU's time spent working over the next @a seconds."""
    def snapshot():
        fields = [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        return sum(fields), fields[3] + fields[4]  # all, idle + iowait
    all0, idle0 = snapshot()
    time.sleep(seconds)
    all1, idle1 = snapshot()
    return 1.0 - (idle1 - idle0) / max(all1 - all0, 1)


class Sampler(threading.Thread):
    """Reads the GPU's power, temperature and load twice a second from one nvidia-smi process, and the CPU's
    temperature with it."""

    def __init__(self, cpu_file):
        super().__init__(daemon=True)
        self.cpu_file = cpu_file
        self.power, self.gpu_temp, self.cpu_temp, self.samples = 0.0, 0.0, -1.0, 0
        self.process = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw,temperature.gpu", "--format=csv,noheader,nounits",
                                         "-i", "0", "-lms", "500"], stdout=subprocess.PIPE, text=True)

    def run(self):
        for line in self.process.stdout:
            try:
                power, temp = (float(v) for v in line.split(","))
            except ValueError:
                continue
            self.power, self.gpu_temp, self.samples = max(self.power, power), max(self.gpu_temp, temp), self.samples + 1
            if self.cpu_file:
                self.cpu_temp = max(self.cpu_temp, cpu_temperature(self.cpu_file))

    def stop(self):
        self.process.terminate()
        self.join(timeout=5)


class Runner:
    def __init__(self, args, log):
        self.args, self.log = args, log
        self.cpu_file = cpu_temperature_file()
        self.environment = dict(os.environ)
        if self.cpu_file:
            self.environment["BENCH_CPU_TEMP_FILE"] = self.cpu_file

    def write(self, line):
        print(line, flush=True)
        self.log.write(line + "\n")
        self.log.flush()

    def wait_idle(self):
        """Waits up to two minutes for an idle machine; returns what it saw last."""
        start = time.time()
        while True:
            others = output_of(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"])
            load = gpu_values(["utilization.gpu"])
            gpu_load = float(load[0]) if load else -1.0
            busy = cpu_busy()
            idle = not others and gpu_load <= 5 and busy <= 0.05
            if idle or time.time() - start > 120:
                others_text = "; ".join(others.splitlines()) if others else "none"
                return f'idle={int(idle)} gpu_load_percent={gpu_load:g} cpu_busy_percent={100 * busy:.1f} other_gpu_processes="{others_text}" waited_s={time.time() - start:.0f}'
            time.sleep(5)

    def attempt(self, command, environment=None, side_log=None):
        """One process. Returns (exit status, its lines, a summary of the conditions, whether it ran throttled).
        environment: variables added for this process. side_log: a file that gets every line the process prints;
        the lines returned are then only those of name=value fields."""
        idle = self.wait_idle()
        gpu_before, cpu_before = throttle_counters(), cpu_throttle_ms()
        sampler = Sampler(self.cpu_file)
        sampler.start()
        start = time.time()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   env={**self.environment, **(environment or {})})
        lines = []
        side = open(side_log, "w") if side_log else None
        for line in process.stdout:
            line = line.rstrip("\n")
            if side:
                side.write(line + "\n")
                side.flush()
            if not side or line.startswith("part="):
                lines.append(line)
                print("    " + line[:200], flush=True)
        if side:
            side.close()
        status = process.wait()
        wall = time.time() - start
        sampler.stop()
        gpu_after, cpu_after = throttle_counters(), cpu_throttle_ms()
        summary = f"exit={status} wall_s={wall:.1f} {idle} gpu_power_W_max={sampler.power:g} gpu_temp_C_max={sampler.gpu_temp:g} cpu_temp_C_max={sampler.cpu_temp:g}"
        throttled = False
        if gpu_before and gpu_after:
            held = [after - before for before, after in zip(gpu_before, gpu_after)]
            summary += " " + " ".join(f"gpu_{name}_us={value}" for name, value in zip(COUNTERS, held))
            throttled = any(value > 0 for name, value in zip(COUNTERS, held) if name in SLOWED)
        else:
            summary += " gpu_throttle_counters=not_available"
        if cpu_before is not None and cpu_after is not None:
            summary += f" cpu_package_throttled_ms={cpu_after - cpu_before}"
            throttled = throttled or cpu_after > cpu_before
        else:
            summary += " cpu_package_throttled_ms=not_available"
        return status, lines, summary, throttled

    def case(self, title, command, environment=None, side_log=None, repeat=True):
        """Runs a case, repeats it once if it ran throttled (unless repeat is False), writes its lines; returns the
        exit status. environment and side_log: see attempt()."""
        self.write(f"# case: {title}")
        added = " ".join(f"{name}={shlex.quote(value)}" for name, value in (environment or {}).items())
        self.write("# command: " + (added + " " if added else "") + " ".join(shlex.quote(str(c)) for c in command))
        if side_log:
            self.write(f"# everything the program printed: {side_log}")
        if self.args.dry_run:
            return 0
        status, lines, summary, throttled = self.attempt([str(c) for c in command], environment, side_log)
        if throttled and self.args.repeat_throttled and repeat:
            for line in lines:
                self.write("#throttled " + line)
            self.write(f"# case ran throttled and is repeated: {summary}")
            time.sleep(60)
            status, lines, summary, throttled = self.attempt([str(c) for c in command], environment, side_log)
        for line in lines:
            self.write(line)
        self.write(f"# case ends: throttled={int(throttled)} {summary}")
        return status

    def prepare(self, title, command, side_log, environment=None):
        """Runs a step that makes the input of a case: not watched, not timed. Returns whether it ended with status 0."""
        added = " ".join(f"{name}={shlex.quote(value)}" for name, value in (environment or {}).items())
        self.write(f"# prepare: {title}: " + (added + " " if added else "") + " ".join(shlex.quote(str(c)) for c in command) + f" > {side_log}")
        if self.args.dry_run:
            return True
        with open(side_log, "w") as out:
            status = subprocess.run([str(c) for c in command], stdout=out, stderr=subprocess.STDOUT, env={**self.environment, **(environment or {})}).returncode
        if status != 0:
            self.write(f"# prepare failed: {title}: exit={status}")
        return status == 0

    # ---- the sweeps

    def sweep(self, name, steps, command_of, fields_of):
        """Runs the steps of a sweep in order until the NanoVDB side does not fit.
        command_of(step, with_openvdb) is the command; fields_of(step) names the step in the lines this script adds."""
        openvdb = True
        for step in steps:
            status = self.case(f"{name} {fields_of(step)}", command_of(step, openvdb))
            if status == 2:
                self.write(f"{fields_of(step)} side=nanovdb does_not_fit=1")
                self.write(f"# sweep ends: {name}: this step does not fit in device memory")
                return
            if status in (3, 4) or status < 0:
                reason = {3: "not_finished_within_the_limit", 4: "out_of_host_memory"}.get(status, f"killed_by_signal_{-status}")
                self.write(f"{fields_of(step)} side=openvdb failed=1 reason={reason}")
                if self.args.openvdb_after_failure == "skip" and openvdb:
                    openvdb = False
                    self.write(f"# {name}: the larger steps run without OpenVDB")
            elif status != 0:
                self.write(f"{fields_of(step)} failed=1 exit={status}")
            elif not openvdb:
                self.write(f"{fields_of(step)} side=openvdb not_run=1 reason=failed_at_a_smaller_step")

    def voxel_sizes(self):
        return [2.0 ** (-k / 2) for k in range(self.args.max_voxel_steps)]

    def copies(self):
        return [2 ** k for k in range(self.args.max_copy_steps)]

    def narrow_gaps(self):
        for rotation, z, x, y in ROTATIONS:
            for gap in GAPS:
                self.case(f"narrow_gaps gap={gap:g} rotation={rotation}",
                          [BIN / "narrow_gaps", "--gap", gap, "--turn-z", z, "--turn-x", x, "--turn-y", y, "--rotation", rotation])

    def mesh_to_sdf(self):
        a, program = self.args, BIN / "mesh_to_sdf"
        common = ["--runs", a.runs, "--input", "hydra"]

        def named(sweep, voxel, splits, copies):
            return f"part=comparison op=MeshToSDF+PropagateSign input=hydra sweep={sweep} voxel_size={voxel:g} splits={splits} copies={copies}"
        self.sweep("mesh_to_sdf finer_voxels", self.voxel_sizes(),
                   lambda v, o: [program, a.hydra, "--voxel", repr(v), "--sweep", "finer_voxels", "--openvdb", int(o)] + common,
                   lambda v: named("finer_voxels", v, 0, 1))
        self.sweep("mesh_to_sdf more_triangles", range(a.max_splits + 1),
                   lambda s, o: [program, a.hydra, "--voxel", 1, "--splits", s, "--sweep", "more_triangles", "--openvdb", int(o)] + common,
                   lambda s: named("more_triangles", 1, s, 1))
        self.sweep("mesh_to_sdf more_copies", self.copies(),
                   lambda n, o: [program, a.hydra, "--voxel", 1, "--copies", n, "--sweep", "more_copies", "--openvdb", int(o)] + common,
                   lambda n: named("more_copies", 1, 0, n))
        if a.pile:
            voxel = 1.0 / a.pile_voxels_per_unit
            shift = a.pile_shift.split()
            self.sweep("mesh_to_sdf pile", [voxel],
                       lambda v, o: [program, a.pile, "--voxel", repr(v), "--nesting", "solid", "--shift-x", shift[0], "--shift-y", shift[1],
                                     "--shift-z", shift[2], "--runs", a.runs, "--input", "pile", "--sweep", "point", "--openvdb", int(o)],
                       lambda v: f"part=comparison op=MeshToSDF+PropagateSign input=pile sweep=point voxel_size={v:g}")
        else:
            self.write("# mesh_to_sdf: no --pile given, the mesh pile is left out")

    def band_operator(self, op, sweep_name):
        a, program = self.args, BIN / "band_operators"
        if sweep_name == "finer_voxels":
            self.sweep(f"{op} finer_voxels", self.voxel_sizes(),
                       lambda v, o: [program, a.hydra, "--voxel", repr(v), "--ops", op, "--runs", a.runs, "--input", "hydra",
                                     "--sweep", "finer_voxels", "--openvdb", int(o)],
                       lambda v: f"part=comparison op={op} input=hydra sweep=finer_voxels voxel_size={v:g}")
        else:
            self.sweep(f"{op} more_copies", self.copies(),
                       lambda n, o: [program, a.hydra, "--voxel", 1, "--copies", n, "--ops", op, "--runs", a.runs, "--input", "hydra",
                                     "--sweep", "more_copies", "--openvdb", int(o)],
                       lambda n: f"part=comparison op={op} input=hydra sweep=more_copies voxel_size=1 copies={n}")

    def level_set_operator(self, op, band):
        a, program = self.args, BIN / "level_set_operators"
        self.sweep(f"{op} finer_voxels", self.voxel_sizes(),
                   lambda v, o: [program, a.hydra, "--voxel", repr(v), "--ops", op, "--band", band, "--runs", a.runs, "--input", "hydra",
                                 "--sweep", "finer_voxels", "--openvdb", int(o)],
                   lambda v: f"part=comparison op={op} input=hydra sweep=finer_voxels voxel_size={v:g} band={band}")

    # ---- the examples (BENCHMARK_DESIGN.md, section 4)

    def work(self, name):
        folder = Path(self.args.work) / name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def example_failed(self, example, status):
        if status != 0 and not self.args.dry_run:
            self.write(f"part=examples example={example} failed=1 exit={status}")

    def ex_hydra(self):
        a = self.args
        if not a.hydra_scene:
            self.write("# ex_hydra: no --hydra-scene given, the example is left out")
            return
        work = self.work("hydra")
        self.example_failed("hydra", self.case(f"ex_hydra extent={a.hydra_extent}",
                                               [HYDRA / "hydra", a.hydra_scene, a.hydra_extent, work, "--runs", a.runs],
                                               side_log=work / "ex_hydra.log"))

    def ex_flow(self):
        a = self.args
        hydra, work = Path(a.work) / "hydra" / "hydra.band", self.work("flow")
        if not hydra.exists() and not a.dry_run:
            self.write(f"# ex_flow: {hydra} is missing (ex_hydra makes it), the example is left out")
            return
        mesh, level_set = work / "hydra.obj", work / "level_set.sdf"
        if not (self.prepare("the hydra's surface as a mesh", [HYDRA / "band_to_mesh", hydra, mesh], work / "ex_flow_band_to_mesh.log") and
                self.prepare("its level set, ball certification",
                             [FLOW / "mesh_to_sdf_file", mesh, a.flow_resolution, a.flow_band, level_set, "ball"], work / "ex_flow_mesh_to_sdf.log")):
            return self.example_failed("mean_curvature_flow", 1)
        # One frame: files are written before the first step and after the last only. The time step is the driver's
        # default, dx^2 / 3, spelled out because the stage switch comes after it on the command line.
        for stages in (0, 1):
            frames = self.work(f"flow/frames_stage_times_{stages}")
            status = self.case(f"ex_flow steps={a.flow_steps} stage_times={stages}",
                               [FLOW / "mean_curvature_flow", level_set, frames, a.flow_steps, 1, 1, 3, "0.3333333333333333", stages],
                               side_log=work / f"ex_flow_stage_times_{stages}.log", repeat=False)
            self.example_failed("mean_curvature_flow", status)

    def flood_settings(self, scene):
        """The solver's command and settings as ../ex_fluid_city_flood_cuda/run_city.sh gives them, without frames."""
        a = self.args
        build = (Path(a.city_scene) / "build.txt").read_text().splitlines()
        tank = next(line.split()[1:4] for line in build if line.startswith("tank"))
        box = next(line.split("=", 1)[1] for line in build if line.startswith("BOX="))
        environment = {"PIPE": "2", "U_SCHEME": "2", "VOLCTL": "0", "PHI_SCHEME": "0", "PLS": "16", "PLS_WIDTH": "2", "SPRAY": "1", "VMAX": "20",
                       "TIMES": "1", "STATS": "200", "REPORT": "0.125", "VOXEL": f"{a.city_voxel:g}", "BOX": box,
                       "OBSTACLE": str(scene), "OBS_AT": "mesh", "OBS_AXES": "xyz", "OBS_OFFSET": "0.6"}
        # with this column width the solver's time unit is the second
        # stdbuf: the solver's lines reach the side log as they are printed, so the log of a process that fails is whole
        return ["stdbuf", "-oL", FLOOD / "eulerian", "dam", *tank, f"{2 * 9.81 / a.city_voxel:.10g}", 1, f"{a.city_seconds:g}"], environment

    @staticmethod
    def states(work):
        """The flood's state files in @a work as (simulated seconds, path), oldest first."""
        return sorted((float(path.stem[len("ck_"):]), path) for path in work.glob("ck_*.ckpt"))

    def keep_newest_states(self, work, kept, stop):
        """Until @a stop is set: once a minute, removes the flood's state files but the two newest and @a kept."""
        while not stop.wait(60):
            for _, path in self.states(work)[:-2]:
                if path != kept:
                    path.unlink(missing_ok=True)

    def ex_flood(self):
        a = self.args
        if not a.city_scene:
            self.write("# ex_flood: no --city-scene given, the example is left out")
            return
        work = self.work("flood")
        scene, state = work / "scene.sdf", work / "ck"
        build = (Path(a.city_scene) / "build.txt").read_text()
        resolution = round(float(build.split("resolution for this voxel:")[1].split()[0]))
        if not self.prepare("the city's level set, ball certification",
                            [FLOOD / "gen_sdf", Path(a.city_scene) / "scene.obj", resolution, 6, scene, "ball"], work / "ex_flood_gen_sdf.log"):
            return self.example_failed("city_flood", 1)
        command, environment = self.flood_settings(scene)
        # The rule of the example's own run_city.sh: the solver writes no frames, and between two steps a state file
        # every --city-state-every simulated seconds. A process that fails (now and then the GPU's driver ends one of
        # the solver's kernels: CUDA error 702) is continued from the newest state file, in a new process whose lines
        # say at which step it started; the lines and the side log of every process stay.
        kept = Path(f"{state}_{a.city_water_at:.2f}.ckpt")  # the state the water of section 6.1 is made from
        times = {a.city_water_at}
        if a.city_state_every > 0:
            times.update(k * a.city_state_every for k in range(1, int(a.city_seconds / a.city_state_every) + 1))
        times = sorted(t for t in times if t < a.city_seconds - 0.01)
        load, start, same, attempt = None, 0.0, 0, 1
        while True:
            added = {"CKPT_SAVE": str(state), "CKPT_AT": ",".join(f"{t:g}" for t in times if t > start + 0.01)}
            if load:
                added["CKPT_LOAD"] = str(load)
            stop = threading.Event()
            if not a.dry_run:
                threading.Thread(target=self.keep_newest_states, args=(work, kept, stop), daemon=True).start()
            status = self.case(f"ex_flood voxel={a.city_voxel:g} seconds={a.city_seconds:g} attempt={attempt}", command,
                               environment={**environment, **added}, side_log=work / f"ex_flood_attempt_{attempt}.log", repeat=False)
            stop.set()
            if status == 0 or a.dry_run:
                break
            states = self.states(work)
            newest = states[-1] if states else None
            same = same + 1 if newest and newest[1] == load else 0
            if newest is None or attempt >= a.city_max_attempts or same >= 2:
                break
            self.write(f"part=examples example=city_flood_attempt attempt={attempt} exit={status} continued_from_s={newest[0]:g}")
            start, load = newest
            attempt += 1
        self.example_failed("city_flood", status)
        # The water of section 6.1: one more step from the state, which writes the level set it hands to its tracker.
        if kept.exists() or a.dry_run:
            self.prepare(f"the water at {a.city_water_at:g} s as the solver hands it to its tracker", command, work / "ex_flood_water.log",
                         environment={**environment, "CKPT_LOAD": str(kept), "WATER": str(work / "water.band")})
        else:
            self.write(f"# ex_flood: {kept} is missing, the water is not written")

    def track(self):
        a = self.args
        made = Path(a.work) / "flood" / "water.band"
        if not a.water and made.exists():
            a.water = str(made)
            self.write(f"# track: the water of ex_flood, {made}")
        if not a.water:
            self.write("# track: no --water given and none made by ex_flood, level-set tracking is left out")
            return
        self.sweep("track water", [a.water_voxel],
                   lambda v, o: [BIN / "level_set_operators", a.water, "--voxel", repr(v), "--ops", "track", "--band", a.water_band,
                                 "--runs", a.runs, "--input", "water", "--sweep", "point", "--openvdb", int(o)],
                   lambda v: f"part=comparison op=track input=water sweep=point voxel_size={v:g} band={a.water_band:g}")


def header(runner, args):
    """Comment lines with the machine, the versions and the commit."""
    write = runner.write
    gpu = gpu_values(["name", "memory.total", "driver_version", "power.limit"]) or ["unknown"] * 4
    model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), "unknown")
    ram_kb = next((int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal")), 0)
    os_name = next((line.split("=", 1)[1].strip('"') for line in Path("/etc/os-release").read_text().splitlines() if line.startswith("PRETTY_NAME")), "unknown")
    commit = output_of(["git", "-C", str(HERE), "rev-parse", "HEAD"])
    if commit:
        if output_of(["git", "-C", str(HERE), "status", "--porcelain", "--", str(HERE / "src"), str(HERE / "scripts"), str(HERE.parent.parent / "tools")]):
            commit += "-with-uncommitted-changes"
    else:
        commit_file = HERE / "COMMIT"
        commit = commit_file.read_text().strip() if commit_file.exists() else "unknown"
    write(f"# {datetime.datetime.now().astimezone().isoformat(timespec='seconds')} host={socket.gethostname()} os=\"{os_name}\" kernel={os.uname().release}")
    write(f"# gpu=\"{gpu[0]}\" gpu_memory_MiB={gpu[1]} driver={gpu[2]} gpu_power_limit_W={gpu[3]}")
    write(f"# cpu=\"{model}\" cpu_threads={os.cpu_count()} ram_GB={ram_kb / 1048576:.0f}")
    write(f"# commit={commit}")
    for info in (HERE / "build" / "build_info.txt", HERE / "build" / "build_info_examples.txt"):
        for line in info.read_text().splitlines() if info.exists() else [f"{info.stem}=missing"]:
            write("# build: " + line)
    write("# command: " + " ".join(shlex.quote(a) for a in sys.argv))
    start = cpu_temperature(runner.cpu_file) if runner.cpu_file else -1.0
    if runner.cpu_file:
        limit = args.cpu_temp_max if args.cpu_temp_max is not None else start + 10.0
        runner.environment["BENCH_CPU_TEMP_MAX_C"] = f"{limit:g}"
        write(f"# cpu_temp_file={runner.cpu_file} cpu_temp_C_at_start={start:g} cpu_temp_max_C={limit:g}"
              + ("" if args.cpu_temp_max is not None else " (the temperature at the start plus 10)"))
    else:
        write("# cpu_temp_file=none: no CPU temperature sensor was found; timed CPU blocks do not wait")
    write(f"# gpu_throttle_counters={'available' if throttle_counters() else 'not_available'} cpu_package_throttle_time={'available' if cpu_throttle_ms() is not None else 'not_available'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hydra", help="the surface of the hydra as extracted at 220 voxels across its body (OBJ)")
    parser.add_argument("--pile", help="the mesh pile's triangle soup (soup.bin of ex_mesh_to_sdf_pile_cuda)")
    parser.add_argument("--pile-voxels-per-unit", type=float, default=2048)
    parser.add_argument("--pile-shift", default="-7905 0 0", help="voxels the pile is moved by for the conversion, as in its example")
    parser.add_argument("--water", help="the water's level set as a band file (level_set_operators.cpp)")
    parser.add_argument("--water-voxel", type=float, default=1.0)
    parser.add_argument("--water-band", type=float, default=3.0, help="the background of the water's level set, in voxels")
    parser.add_argument("--hydra-scene", help="ex_hydra: the plan of plan_hydra.py (scene.txt, next to its meshes)")
    parser.add_argument("--hydra-extent", type=int, default=1024, help="ex_hydra: voxels along the body's longest extent")
    parser.add_argument("--flow-steps", type=int, default=248000, help="ex_flow: steps of the flow")
    parser.add_argument("--flow-resolution", type=int, default=1024, help="ex_flow: voxels along the longest side of the hydra's surface")
    parser.add_argument("--flow-band", type=float, default=5.0, help="ex_flow: half-width of the band in voxels")
    parser.add_argument("--city-scene", help="ex_flood: a folder with scene.obj and build.txt of build_city.py")
    parser.add_argument("--city-voxel", type=float, default=0.25, help="ex_flood: the voxel size build_city.py was given, in meters")
    parser.add_argument("--city-seconds", type=float, default=80.0, help="ex_flood: simulated seconds")
    parser.add_argument("--city-water-at", type=float, default=50.0, help="ex_flood: the time of the water that level-set tracking takes")
    parser.add_argument("--city-state-every", type=float, default=5.0, help="ex_flood: simulated seconds between two state files (0: only the one of --city-water-at)")
    parser.add_argument("--city-max-attempts", type=int, default=6, help="ex_flood: processes at most, each continuing from the newest state file")
    parser.add_argument("--work", default=str(HERE / "results" / "examples_work"), help="where the examples put their files")
    parser.add_argument("--parts", default="narrow_gaps,mesh_to_sdf,cc,sign,partition,csg,curvature,ex_hydra,ex_flow,ex_flood,track")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--max-voxel-steps", type=int, default=16, help="steps of the sweep of finer voxels at most")
    parser.add_argument("--max-copy-steps", type=int, default=12, help="steps of the sweep of more copies at most")
    parser.add_argument("--max-splits", type=int, default=4, help="the sweep of more triangles splits every triangle in four up to this many times")
    parser.add_argument("--openvdb-after-failure", choices=["skip", "try"], default="skip")
    parser.add_argument("--cpu-temp-max", type=float, help="degrees Celsius a timed CPU block waits for")
    parser.add_argument("--repeat-throttled", type=int, default=1, help="0: a case that ran throttled is not repeated (for trials)")
    parser.add_argument("--out", help="the log (default: results/raw_<date>_<gpu>.log)")
    parser.add_argument("--dry-run", action="store_true", help="write the commands only")
    args = parser.parse_args()

    parts = args.parts.split(",")
    needs_hydra = [p for p in parts if p not in ("narrow_gaps", "track") and not p.startswith("ex_")]
    if needs_hydra and not args.hydra:
        parser.error("--hydra is needed for: " + ", ".join(needs_hydra))
    out = args.out
    if not out:
        gpu = (gpu_values(["name"]) or ["gpu"])[0].replace("NVIDIA ", "").replace("GeForce ", "").replace(" ", "_")
        out = str(HERE / "results" / f"raw_{datetime.date.today().isoformat()}_{gpu}.log")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as log:
        runner = Runner(args, log)
        header(runner, args)
        for part in parts:
            runner.write(f"# part: {part}")
            if part == "narrow_gaps":
                runner.narrow_gaps()
            elif part == "mesh_to_sdf":
                runner.mesh_to_sdf()
            elif part in ("cc", "sign"):
                runner.band_operator(part, "finer_voxels")
            elif part == "partition":
                runner.band_operator(part, "more_copies")
            elif part == "csg":
                runner.level_set_operator(part, 3)
            elif part == "curvature":
                runner.level_set_operator(part, 5)
            elif part in ("ex_hydra", "ex_flow", "ex_flood"):
                getattr(runner, part)()
            elif part == "track":
                runner.track()
            else:
                runner.write(f"# unknown part: {part}")
        runner.write(f"# done {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}")
    print("log:", out)


if __name__ == "__main__":
    main()
