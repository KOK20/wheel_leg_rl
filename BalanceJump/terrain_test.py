"""Paired, deterministic LQR / PPO + PD drives. No terrain input to either controller."""
import argparse
import csv
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from controllers import MODES, NAMES
from summit_policy import DualRobot
from terrain import Course, DEFAULT_SEED, LANE, TERRAINS

SETTLE = 1.
HOLD = .30
SPEED = 1.
STATUS = {"pass": "Pass", "tilt": "Fall", "lane": "Out of Bounds", "stuck": "Stuck",
          "timeout": "Timeout", "halt": "Control Halt", "unstable": "Finish Unstable", "warning": "Sim Warning"}


class Trial:
    """Run one physics/control tick at a time, in the window or without a viewer."""
    def __init__(self, robot, mode, speed=SPEED):
        if robot.course is None or not .3 <= speed <= SPEED:
            raise ValueError("Select a course and a common speed between 0.3 and 1 m/s")
        self.r, self.speed = robot, speed
        robot.pending = mode
        robot.ppo_speed = SPEED
        robot.reset()
        self.limit = SETTLE + robot.course.finish/speed*1.8 + 5.
        self.progress = self.best = self.progress_time = self.stable = 0.
        self.pitch = self.roll = self.lateral = self.yaw = self.farthest = 0.
        self.result = None

    def step(self):
        r = self.r
        d = r.d
        # The only command source is the simulation clock, including during impacts.
        r.target_v = self.speed if d.time >= SETTLE - 1e-9 else r.drive_command(0)
        r.target_turn = 0.
        r.step()
        # These measurements are read by the independent judge after stepping.
        left, right = (d.geom_xpos[g] for g in r.wheel_ids)
        self.progress = min(left[0], right[0])
        self.farthest = max(self.farthest, self.progress)
        y = max(abs(left[1]), abs(right[1]))
        self.lateral = max(self.lateral, y)
        self.pitch = max(self.pitch, abs(math.degrees(r.pitch)))
        self.roll = max(self.roll, abs(math.degrees(r.roll)))
        self.yaw = max(self.yaw, abs(math.degrees(r.yaw)))
        if self.progress > self.best + .025:
            self.best, self.progress_time = self.progress, d.time
        tilt = max(abs(r.roll), abs(r.pitch))
        if d.warning.number.any() or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            self.result = "warning"
        elif tilt >= math.radians(65):
            self.result = "tilt"
        elif y > LANE or self.progress < -1.5:
            self.result = "lane"
        elif r.state == "halt":
            self.result = "halt"
        elif self.progress >= r.course.finish:
            self.stable = self.stable + r.dt if min(r.loads) > 1. and tilt <= math.radians(10) else 0.
            if self.stable >= HOLD - 1e-9:
                self.result = "pass"
            elif self.progress > r.course.finish + 2. or d.time >= self.limit:
                self.result = "unstable"
        else:
            self.stable = 0.
            if d.time - self.progress_time > 4.:
                self.result = "stuck"
            elif d.time >= self.limit:
                self.result = "timeout"
        return self.result

    def row(self):
        c = self.r.course
        return dict(terrain=c.kind, name=TERRAINS[c.kind], seed=c.seed, profile=c.description,
                    controller=self.r.controller, speed_m_s=self.speed, result=self.result,
                    status=STATUS[self.result], finish_m=round(c.finish, 4),
                    stop_x_m=round(self.progress, 4), elapsed_s=round(self.r.d.time, 4),
                    max_pitch_deg=round(self.pitch, 2), max_roll_deg=round(self.roll, 2),
                    max_abs_yaw_deg=round(self.yaw, 2), farthest_x_m=round(self.farthest, 4),
                    max_wheel_abs_y_m=round(self.lateral, 4))


def compare(args):
    kind, seed, speed = args
    r = DualRobot(course=Course(kind, seed))
    rows = []
    for mode in MODES:
        run = Trial(r, mode, speed)
        while not run.step():
            pass
        rows.append(run.row())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain", choices=TERRAINS, nargs="+", default=list(TERRAINS))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--speed", type=float, nargs="+", default=[SPEED])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--csv", type=Path, default=Path("terrain_results.csv"))
    args = parser.parse_args()
    if args.count < 1 or args.jobs < 1 or not all(.3 <= speed <= SPEED for speed in args.speed):
        parser.error("count and jobs must be positive, speed must be 0.3 to 1.0")
    tasks = [(k, args.seed+i, speed) for speed in args.speed
             for i in range(args.count) for k in args.terrain]
    print(f"MuJoCo {mj.__version__}   {len(tasks)} pairs   {2*len(tasks)} runs total", flush=True)

    def collect(iterator):
        results = []
        for index, pair in enumerate(iterator, 1):
            results.append(pair)
            if index % 10 == 0 or index == len(tasks):
                print(f"Completed {index}/{len(tasks)} pairs", flush=True)
        return results

    if args.jobs == 1:
        pairs = collect(map(compare, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks))) as pool:
            pairs = collect(pool.map(compare, tasks))
    rows = [row for pair in pairs for row in pair]
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for speed in args.speed:
        print(f"\nForward command {speed:.2f} m/s")
        for k in args.terrain:
            for mode in MODES:
                counts = Counter(row["result"] for row in rows if row["terrain"] == k
                                 and row["controller"] == mode and row["speed_m_s"] == speed)
                failures = "  ".join(f"{STATUS[s]} {n}" for s, n in counts.items() if s != "pass")
                print(TERRAINS[k], f"{NAMES[mode]:9s}", f"Pass {counts['pass']}/{sum(counts.values())}", failures)
    print(args.csv.resolve())
    if any(row["result"] == "warning" for row in rows):
        raise SystemExit("MuJoCo reported numerical warnings")


if __name__ == "__main__":
    main()
