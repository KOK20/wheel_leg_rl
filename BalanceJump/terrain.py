"""Seeded physical courses. Geometry is private to the simulator and evaluation UI."""
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

TERRAINS = {"rough": "Rough Road", "uphill": "Uphill", "downhill": "Downhill",
            "curbs": "Steps", "mixed": "Mixed"}
DEFAULT_SEED = 20261216
HALF_WIDTH = 1.0
LANE = .85
DOWN = np.array([0., 0., -1.])
SURFACE = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)


def vec(*values):
    return " ".join(f"{v:.12g}" for v in values)


class Course:
    """A reusable MJCF snapshot. All dimensions are metres, slopes in degrees."""
    def __init__(self, kind, seed):
        if kind not in TERRAINS:
            raise ValueError(kind)
        self.kind, self.seed = kind, int(seed)
        rng = random.Random(f"course-v1/{kind}/{self.seed}")
        root = ET.parse(Path(__file__).with_name("scene.xml")).getroot()
        assets = root.find("asset")
        world = root.find("worldbody")
        floor = world.find("geom[@name='floor']")
        step = world.find("body[@name='platform']/geom[@name='step']")
        base = {k: floor.get(k) for k in ("group", "contype", "conaffinity", "friction", "solref", "solimp")}
        deck = {k: step.get(k) for k in (*base, "priority")}
        floor.set("pos", "0 0 -.8")
        root.find("visual/map").attrib.update(fogstart="5", fogend="12", shadowclip="9")
        for name, a, b in (("grade", ".19 .40 .42", ".21 .44 .45"),
                           ("stone", ".44 .44 .42", ".48 .48 .46")):
            ET.SubElement(assets, "texture", name=name, type="2d", builtin="checker",
                          width="128", height="128", rgb1=a, rgb2=b)
            ET.SubElement(assets, "material", name=name, texture=name, texuniform="true",
                          texrepeat="5 5", specular="0")
        self.sections = []
        x, z = -2., 0.

        def slab(length, angle=0., rise=0., material="surface"):
            nonlocal x, z
            z += rise
            theta = math.radians(angle)
            dz, t = length * math.tan(theta), .075
            # Translate the centre along the normal so the two top edges meet
            # the requested endpoints even on a sloping slab.
            ET.SubElement(world, "geom", deck if rise else base, name=f"road{len(self.sections)}",
                          type="box", material=material, euler=vec(0, -theta, 0),
                          pos=vec(x + length/2 + t*math.sin(theta), 0, z + dz/2 - t*math.cos(theta)),
                          size=vec(length/(2*math.cos(theta)), HALF_WIDTH, t))
            self.sections.append((x, x+length, z, z+dz))
            x += length
            z += dz

        def stripe(at, level, color):
            ET.SubElement(world, "geom", type="box", rgba=color, pos=vec(at, 0, level+.0003),
                          size=vec(.009, HALF_WIDTH, .0003), contype="0", conaffinity="0")

        labels = []

        def rough(length, amplitude):
            nonlocal x
            # Explicit 2-D heights, including different left and right tracks.
            # Flat end rows/columns keep the boundaries flush with adjacent slabs.
            rows, cols = 41, 1 + round(length/.05)
            heights = np.array([rng.uniform(-1, 1) for _ in range(rows*cols)]).reshape(rows, cols)
            heights[:, :2] = heights[:, -2:] = 0
            heights[0, :] = heights[-1, :] = 0
            heights = np.where(heights > 0, heights/heights.max(), heights/abs(heights.min()))
            ET.SubElement(assets, "hfield", name="gravel", nrow=str(rows), ncol=str(cols),
                          size=vec(length/2, HALF_WIDTH, 2*amplitude, .06),
                          elevation=vec(*((heights+1)/2).ravel()))
            ET.SubElement(world, "geom", base, name=f"road{len(self.sections)}", type="hfield",
                          hfield="gravel", material="stone", pos=vec(x+length/2, 0, z-amplitude))
            self.sections.append((x, x+length, z, z))
            labels.append(f"Bump ±{amplitude*1000:.1f} mm")
            x += length

        def grade(degrees, length):
            slab(length, angle=degrees, material="grade")
            labels.append(f"{degrees:+.1f}°")

        def curb(up, down):
            nonlocal z
            slab(rng.uniform(1.65, 2.05), rise=up*.001, material="step_mat")
            stripe(x-.016, z, "1 .77 .35 1")
            labels.append(f"Up {up} / Down {down} mm")
            z -= down*.001

        self.start = rng.uniform(.68, 1.04)
        slab(2+self.start)
        stripe(self.start-.07, z, ".95 .72 .34 1")
        if kind == "rough":
            rough(rng.uniform(2.1, 2.8), rng.randint(25, 70)*.0001)
        elif kind in ("uphill", "downhill"):
            sign = 1 if kind == "uphill" else -1
            grade(sign*rng.randint(35, 85)*.1, rng.uniform(.85, 1.2))
            grade(sign*rng.randint(90, 145)*.1, rng.uniform(.85, 1.2))
        elif kind == "curbs":
            curb(rng.randint(25, 60), rng.randint(25, 60))
        else:
            rough(rng.uniform(.85, 1.12), rng.randint(15, 40)*.0001)
            slab(.35)
            grade(rng.randint(40, 90)*.1, rng.uniform(.65, .85))
            slab(.33)
            grade(-rng.randint(40, 90)*.1, rng.uniform(.65, .85))
            slab(.77)
            curb(rng.randint(25, 60), rng.randint(25, 60))
        self.description = "  ·  ".join(labels)
        self.finish = x + (1.32 if kind in ("curbs", "mixed") else .8)
        slab(4.)
        stripe(self.finish, z, ".22 .95 .75 1")
        self.xml = ET.tostring(root, encoding="unicode")

    def model(self):
        return mj.MjModel.from_xml_string(self.xml)

    @staticmethod
    def surface_z(m, d, x, y):
        # Diagnostic only. Ray group 0 excludes the robot and painted markings.
        return 2.0 - mj.mj_ray(m, d, np.array([x, y, 2.]), DOWN, SURFACE, True, -1, None)
