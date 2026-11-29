"""Read every ZIP member through its CRC and RGB decoder, then compare to the numeric frame index."""

import hashlib
import io
import json
import zipfile

import numpy as np
from PIL import Image

from .settings import OUT


def verify(stem):
    with np.load(OUT / "numeric" / (stem + ".npz"), allow_pickle=False) as z:
        refs = z["rgb_ns"]
    wanted = {
        f"{hand}/{t}.jpg" for h, hand in enumerate(("left", "right")) for t in np.unique(refs[:, :, h])
    }
    evidence = json.loads((OUT / "image_receipts" / (stem + ".json")).read_bytes())
    assert sum(r["stored"] for r in evidence.values()) == len(wanted)
    with zipfile.ZipFile(OUT / "rgb" / (stem + ".zip")) as archive:
        assert len(archive.infolist()) == len(wanted) and set(archive.namelist()) == wanted
        digest = hashlib.sha256()
        for info in archive.infolist():
            data = archive.read(info)
            digest.update(info.filename.encode() + b"\0" + hashlib.sha256(data).digest())
            with Image.open(io.BytesIO(data)) as img:
                assert img.size == (224, 224) and img.mode == "RGB" and img.format == "JPEG"
                img.load()
        ret = {"frames": len(wanted), "sha256_names_and_payloads": digest.hexdigest()}
    dest = OUT / "verified_rgb" / (stem + ".json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(ret))
    tmp.replace(dest)
