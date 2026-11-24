"""Rebuild one collision asset from a Hexfellow STL (CoACD 1.0.14)."""
import argparse
from hashlib import sha256
from pathlib import Path

import coacd
import numpy as np
import trimesh


def build(stl):
    mesh = trimesh.load_mesh(stl)
    hulls = coacd.run_coacd(
        coacd.Mesh(mesh.vertices, mesh.faces), threshold=.016, preprocess_mode="on",
        preprocess_resolution=85, resolution=2000, mcts_iterations=45, mcts_nodes=12, seed=42,
    )
    vertices = {f"hull{i}": points.astype("float32") for i, (points, _) in enumerate(hulls)}
    np.savez_compressed(Path(__file__).with_name(stl.stem + ".npz"),
                        source_sha256=sha256(stl.read_bytes()).hexdigest(), **vertices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stl", type=Path)
    build(parser.parse_args().stl)
