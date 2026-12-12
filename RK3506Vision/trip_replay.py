"""Build a file:// replay with inline telemetry and a sibling camera.mp4."""
import csv
import json
from pathlib import Path
import tempfile

from trip_recorder import checked as _checked, epoch_ms


def _rows(directory, name):
    path = _checked(directory / name)
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def _timeline(directory):
    trip = json.loads(_checked(directory / "trip.json").read_text(encoding="utf-8-sig"))
    start = trip["start_ms"]
    frames = []
    path = _checked(directory / "frames.jsonl")
    if path.is_file():
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    frame = json.loads(line)
                    frame["t"] = frame["video_ms"]
                    frames.append(frame)

    # Video timestamps are quantized by the encoder. Join the image to its
    # own inference by capture identity, never by closest arrival time.
    vision = []
    by_frame = {(str(frame["seq"]), str(frame.get("frame_ms"))): frame for frame in frames}
    by_packet = {}
    for row in _rows(directory, "vision.csv"):
        event = dict(t=int(row["pc_ms"]) - start, mode=row["mode"], reason=row["reason"],
                     cost=row["cost_us"], id=row["frame_id"], seq=int(row["uart_seq"] or -1))
        vision.append(event)
        frame = by_frame.get((row["frame_id"], row["frame_ms"]))
        if frame is not None and (row["mode"] != "WAIT" or "diag" not in frame):
            frame["diag"] = event
            # A full-image search may finish after the WAIT image was relayed.
            if row["mode"] == "SEARCH":
                frame["cards"] = json.loads(row["cards"] or "[]")
                frame["divider"] = json.loads(row["divider"] or "null")
        if event["seq"] >= 0:
            by_packet[(row["boot"], row["frame_ms"], row["uart_seq"])] = event
    packets = []
    for row in _rows(directory, "uart.csv"):
        observation = by_packet.get((row["boot"], row["frame_ms"], row["uart_seq"]))
        packets.append(dict(t=int(row["pc_ms"]) - start, seq=row["uart_seq"],
                            status=row["status"], data=json.loads(row["data"] or "[]"),
                            valid=row["valid"].lower() in ("true", "1"), diag=observation))

    phases = []
    for row in _rows(directory, "route.csv"):
        if not phases or row["phase"] != phases[-1]["phase"]:
            phases.append(dict(t=epoch_ms(row["pcTime"]) - start, phase=row["phase"]))
    mcu = [dict(t=epoch_ms(row["pcTime"]) - start, seq=row["seq"], direction=row["direction"])
           for row in _rows(directory, "mcu.csv")]
    for series in (frames, vision, packets, phases, mcu):
        series.sort(key=lambda event: event["t"])
    video = _checked(directory / "camera.mp4")
    return dict(trip=trip, frames=frames, vision=vision, packets=packets, phases=phases,
                mcu=mcu, video=video.is_file() and video.stat().st_size > 0)


def build_replay(directory: Path) -> Path:
    directory = _checked(directory)
    output = _checked(directory / "replay.html")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(_timeline(directory), separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).replace("<", r"\u003c")
    page = template.replace("<!--TRIP_DATA-->", payload)
    stream = tempfile.NamedTemporaryFile(dir=directory, prefix=".replay-", mode="w",
                                         encoding="utf-8", delete=False)
    pending = Path(stream.name)
    try:
        with stream:
            stream.write(page)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    return output
