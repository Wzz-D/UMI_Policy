"""Decode both native HEVC streams once and retain clean, timestamp-addressed JPEGs."""

import bisect
import json
import os
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from .recording import SIDES, VIDEO
from .settings import NEW, OLD, OUT

FRAME = re.compile(rb"Parsed_showinfo[^\n]*?\bn:\s*(\d+)\s+pts:[^\n]*?\bpos:\s*(-?\d+)")


def extract(session):
    stem = session.replace("/", "_")
    request = json.loads((OUT / "requests" / f"{stem}.json").read_bytes())
    record = json.loads((OUT / "receipts" / f"{stem}.json").read_bytes())
    ap = OLD if record["batch"] == "nov22" else NEW

    from .mcap import mcap, protobuf

    files = sorted((ap.parent / "raw" / session).glob("*/data.mcap"))
    dest = OUT / "rgb" / f"{stem}.zip"
    check = OUT / "image_receipts" / f"{stem}.json"
    if check.exists() and dest.is_file():
        return
    with tempfile.TemporaryDirectory(dir=OUT / "scratch") as root:
        folder = Path(root)
        streams = [(folder / (side + ".hevc")).open("wb") for side in SIDES]
        stamps = [[], []]
        offsets = [[], []]
        try:
            for f in files:
                for topic, _, t, _, payload in mcap(f):
                    if topic in VIDEO:
                        h = VIDEO.index(topic)
                        stamps[h].append(t)
                        offsets[h].append(streams[h].tell())
                        streams[h].write(protobuf(payload)[3][0])
        finally:
            for s in streams:
                s.close()
        totals = {}
        tmp_zip = dest.with_suffix(f".{os.getpid()}.part")
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as archive:
            for h, side in enumerate(SIDES):
                need = set(request[side])
                saved = set()
                log = folder / (side + ".log")
                mjpg = folder / (side + ".mjpg")
                vf = "showinfo=checksum=0,scale=224:224:force_original_aspect_ratio=decrease:flags=bilinear,pad=224:224:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
                with log.open("wb") as err:
                    proc = subprocess.run(
                        [
                            "ffmpeg",
                            "-nostdin",
                            "-hide_banner",
                            "-nostats",
                            "-xerror",
                            "-threads",
                            "2",
                            "-f",
                            "hevc",
                            "-i",
                            str(folder / (side + ".hevc")),
                            "-filter_threads",
                            "1",
                            "-vf",
                            vf,
                            "-vsync",
                            "0",
                            "-threads",
                            "1",
                            "-pix_fmt",
                            "yuvj420p",
                            "-q:v",
                            "3",
                            "-c:v",
                            "mjpeg",
                            "-f",
                            "mjpeg",
                            str(mjpg),
                        ],
                        stderr=err,
                        check=False,
                    )
                if proc.returncode:
                    raise ValueError(log.read_text(errors="replace")[-1600:])
                info = FRAME.findall(log.read_bytes())
                assert len(info) == len(stamps[h]), (session, side, len(info), len(stamps[h]))
                ids = [bisect.bisect_right(offsets[h], int(pos)) - 1 for n, pos in info]
                assert sorted(ids) == list(range(len(stamps[h]))) and all(
                    int(n) == i for i, (n, p) in enumerate(info)
                )
                raw = mjpg.read_bytes()
                at = 0
                for packet in ids:
                    end = raw.index(b"\xff\xd9", at) + 2
                    assert raw[at : at + 2] == b"\xff\xd8"
                    t = stamps[h][packet]
                    if t in need:
                        assert t not in saved
                        archive.writestr(side + "/" + str(t) + ".jpg", raw[at:end])
                        saved.add(t)
                    at = end
                assert len(raw) == at and saved == need
                totals[side] = {"source": len(stamps[h]), "stored": len(saved)}
        tmp_zip.replace(dest)
    tmp = check.with_suffix(f".{os.getpid()}.part")
    tmp.write_text(json.dumps(totals))
    tmp.replace(check)
