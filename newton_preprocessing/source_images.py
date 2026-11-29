"""Map selected frames independently with ffprobe and compare decoded pixels to the published ZIPs."""

import bisect
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

from .recording import SIDES, VIDEO
from .settings import NEW, OLD, OUT


def decode(jpg):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-filter_threads",
            "1",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        input=jpg,
    )


def check(case):
    k = case["session"]
    stem = k.replace("/", "_")
    meta = json.loads((OUT / "receipts" / (stem + ".json")).read_bytes())
    audit = OLD if meta["batch"] == "nov22" else NEW

    from .mcap import mcap, protobuf

    files = sorted((audit.parent / "raw" / k).glob("*/data.mcap"))
    results = []
    with (
        tempfile.TemporaryDirectory(dir=OUT / "scratch") as tmp,
        zipfile.ZipFile(OUT / "rgb" / (stem + ".zip")) as z,
    ):
        for h, hand in enumerate(SIDES):
            media = Path(tmp) / (hand + ".hevc")
            offsets = []
            timestamps = []
            with media.open("wb") as f:
                for part in files:
                    for topic, _, t, _, payload in mcap(part):
                        if topic == VIDEO[h]:
                            offsets.append(f.tell())
                            timestamps.append(t)
                            f.write(protobuf(payload)[3][0])
            infos = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-threads",
                        "2",
                        "-f",
                        "hevc",
                        "-show_frames",
                        "-show_entries",
                        "frame=pkt_pos",
                        "-of",
                        "json",
                        str(media),
                    ]
                )
            )["frames"]
            ticks = [timestamps[bisect.bisect_right(offsets, int(f["pkt_pos"])) - 1] for f in infos]
            for times in case["rgb_ns"]:
                t = times[h]
                i = ticks.index(t)
                filt = f"select=eq(n\\,{i}),scale=224:224:force_original_aspect_ratio=decrease:flags=bilinear,pad=224:224:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
                ref = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-loglevel",
                        "error",
                        "-threads",
                        "2",
                        "-f",
                        "hevc",
                        "-i",
                        str(media),
                        "-filter_threads",
                        "1",
                        "-vf",
                        filt,
                        "-frames:v",
                        "1",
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
                        "image2pipe",
                        "pipe:1",
                    ]
                )
                saved = z.read(f"{hand}/{t}.jpg")
                if ref == saved:
                    error = 0.0
                else:
                    a, b = decode(ref), decode(saved)
                    assert len(a) == len(b) == 224 * 224 * 3
                    error = sum(abs(x - y) for x, y in zip(a, b)) / len(a)
                if error > 1.0:
                    raise ValueError((k, hand, t, error))
                results.append({"hand": hand, "ns": str(t), "decode_frame": i, "mean_pixel_error": error})
    return {"task": case["task"], "split": case["split"], "session": k, "frames": results}
