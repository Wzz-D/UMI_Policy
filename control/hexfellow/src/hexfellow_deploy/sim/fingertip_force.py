"""Ideal single-axis load cells for the four inner faces of the actuated grippers."""
import xml.etree.ElementTree as ET

import numpy as np


CHANNELS = tuple(f"{hand}_finger{finger}" for hand in ("left", "right") for finger in (1, 2))
# Centers in meters at the inner STL surface, and outward face normals in link coordinates.
FACES = {
    1: ((.015121, -.112, -.007995), (-.9624, -.2718, 0.)),
    2: ((-.031401, -.108, -.007995), (.9112, -.4119, 0.)),
}


def _numbers(vector):
    return " ".join(f"{v:.10g}" for v in vector)


def add_force_pads(scene):
    """Attach a massless sensing plate rigidly to each finger; preserve all joint coordinates."""
    sensors = scene.find("sensor")
    if sensors is None:
        sensors = ET.SubElement(scene, "sensor")
    for hand in ("left", "right"):
        for finger, (origin, normal) in FACES.items():
            channel = f"{hand}_finger{finger}"
            link = scene.find(f".//body[@name='{channel}_link']")
            normal = np.asarray(normal) / np.linalg.norm(normal)
            cross_finger = np.array([0., 0., 1.])
            xyaxes = _numbers(np.r_[cross_finger, np.cross(normal, cross_finger)])
            # The backing belongs to the original finger, outside the sensing load path.
            ET.SubElement(link, "geom", name=channel+"_backing", type="box", size=".0075 .009 .0005",
                          xyaxes=xyaxes, pos=_numbers(origin-.0005*normal), mass="0",
                          rgba="0 0 0 0", group="3", contype="1", conaffinity="1")
            pad = ET.SubElement(link, "body", name=channel+"_loadcell", pos=_numbers(origin), xyaxes=xyaxes)
            ET.SubElement(pad, "geom", name=channel+"_pad", type="box", pos="0 0 .0004",
                          size=".005 .005 .0004", mass="0", friction=".8 .005 .0001",
                          priority="1", solref=".006 1", solimp=".95 .99 .0004 .5 2",
                          rgba=".83 .87 .88 1", group="1", contype="1", conaffinity="1")
            site = channel+"_face"
            ET.SubElement(pad, "site", name=site, pos="0 0 .0008", size=".0004", rgba="0 0 0 0")
            ET.SubElement(sensors, "force", name=channel+"_reaction", site=site)


def read_normal_forces(data):
    """Four compression-positive scalar loads in N: left finger 1/2, then right finger 1/2."""
    # MuJoCo expresses the support reaction in the site's moving frame. +Z points
    # into the grasp gap, so compression produces a positive Z reaction. The pad
    # is massless; acceleration and gravity of the hand do not add a force offset.
    return {channel: max(0., float(data.sensor(channel+"_reaction").data[2])) for channel in CHANNELS}
