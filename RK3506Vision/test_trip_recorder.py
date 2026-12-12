"""Exercise trip recording with synthetic route and UART records, without a board."""
import csv
import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from trip_recorder import FFMPEG, PROJECT, Tail, TripRecorder, checked, epoch_ms, middle_report


class RecorderTests(unittest.TestCase):
    def setUp(self):
        checked(PROJECT / ".tmp").mkdir(exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=checked(PROJECT / ".tmp"))
        self.addCleanup(scratch.cleanup)
        self.root = checked(Path(scratch.name))
        self.source = checked(self.root / ".tmp/route-20250101-120000-00000000")
        self.source.mkdir(parents=True)

    def test_partial_line(self):
        path = checked(self.source / "route.csv")
        path.write_bytes(b"phase,room\n3,")
        tail = Tail(path)
        self.assertEqual(list(tail.rows()), [])
        with path.open("ab") as stream:
            stream.write(b"4\n")
        self.assertEqual(list(tail.rows()), [{"phase": "3", "room": "4"}])
        self.assertEqual(list(tail.rows()), [])

    def test_middle_wrap_and_missing(self):
        data = {
            "mcu.csv": "seq,version,count\n65534,3,0\n0,3,0\n1,3,2\n2,3,0\n",
            "vision.csv": ("boot,uart_seq,mode,reason,cards\n"
                           "a,65534,SEARCH,NO_CARD,[]\na,65535,TRACK,UNSTABLE,[1]\n"
                           "a,0,TRACK,RED_LOST,[1]\na,1,TRACK,OK,[1]\n"),
            "uart.csv": "boot,uart_seq,status\na,65534,SENT\na,65535,REPLACED\na,0,SENT\na,1,SENT\n",
        }
        for name, text in data.items():
            checked(self.source / name).write_text(text, encoding="utf-8")
        report = middle_report(self.source)
        empty = next(line for line in report if "实收空包" in line)
        self.assertIn("空包 3 条", empty)
        self.assertIn("RED_LOST 1", empty)
        self.assertIn("缺少板端记录 1", empty)
        self.assertNotIn("UNSTABLE", empty)
        self.assertIn("  65535  REPLACED", report)
        self.assertTrue(any("首末检出框之间 seq 65535～1" in line for line in report))

    @unittest.skipUnless(FFMPEG.is_file(), "FFmpeg with libx264 required for video export")
    def test_round_trip(self):
        # Drive the real polling loop with a simulated PC clock. No COM port.
        with patch("threading.Thread.start"):
            recorder = TripRecorder(self.root, FFMPEG)
        buf = BytesIO()
        Image.new("RGB", (320, 240), "white").save(buf, format="JPEG")
        self.addCleanup(recorder.exports.shutdown)
        for room, count in [(3, 37), (4, 46)]:
            start = datetime(2025, 1, 1, 12, room, tzinfo=timezone.utc)
            def stamp(ms):
                return (start + timedelta(milliseconds=ms)).isoformat()
            rows = [dict(pcTime=stamp(ms), ms=ms, room=room, phase=phase)
                    for ms, phase in [(0, "3"), (4000, "4"), (6000, "5"), (10000, "7")]]
            # Deliberately omit two observations to verify gap accounting.
            mcu = [dict(pcTime=stamp(i * 200), version=3, count=0, direction=0,
                        seq=35500 + i + (2 if i >= 8 else 0)) for i in range(count)]
            depart = epoch_ms(next(row["pcTime"] for row in rows if row["phase"] == "3"))
            end = epoch_ms(next(row["pcTime"] for row in rows if row["phase"] == "7"))
            for group, name in [(rows, "route.csv"), (mcu, "vision.csv")]:
                path = checked(self.source / name)
                if not path.exists():
                    path.write_text(",".join(group[0])+"\n", encoding="ascii")
            for now in range(depart-4000, end+10000, 500):
                for group, name in [(rows, "route.csv"), (mcu, "vision.csv")]:
                    with checked(self.source / name).open("a", newline="", encoding="ascii") as file:
                        while group and epoch_ms(group[0]["pcTime"]) <= now:
                            csv.writer(file).writerow(group.pop(0).values())
                if room == 4 and now != depart+1000:
                    recorder.frame(dict(received_ms=now+40, pc_ms=now, seq=now, cards=[]), buf.getvalue())
                    recorder._add(*recorder.events.get_nowait())
                if room == 4 and now == depart+5000:
                    event = dict(pc_ms=now, time_ms=1234, boot="test", uart_seq=35508,
                                 frame_ms=1200, valid=False, data=[0]*6)
                    recorder.diagnostics([
                        dict(event, kind="frame", mode="TRACK", reason="RED_LOST", frame_id=110),
                        dict(event, kind="frame", mode="TRACK", reason="NOT_DUE", frame_id=111, uart_seq=-1),
                        dict(event, kind="tx", status="REPLACED"),
                    ], now+40)
                    while not recorder.events.empty():
                        recorder._add(*recorder.events.get_nowait())
                recorder._poll(now)
                recorder._flush(now)
            self.assertIsNone(recorder.active)
            self.assertEqual(len(recorder.trips), 0)
            directory = next((self.root / "outputs").glob(f"Room{room}_*"))
            with (directory / "mcu.csv").open(encoding="utf-8") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), count)
        recorder.exports.shutdown(wait=True)
        for directory in sorted((self.root / "outputs").iterdir()):
            info = json.loads((directory / "trip.json").read_text(encoding="utf-8"))
            self.assertTrue((directory / "replay.html").is_file())
            self.assertEqual(info["phase"], 7)
            self.assertEqual(info["duration_ms"], info["return_ms"]-info["depart_ms"]+6000)
            if info["room"] == 4:
                self.assertEqual(info["gap_count"], 1)
                self.assertEqual(info["gap_ms"], 500)
                self.assertTrue((directory / "camera.mp4").is_file())
                # The simulated camera is all-white. The 1 s dropout must
                # go black midway, then return to white on the next image.
                pixels = subprocess.check_output([
                    str(recorder.ffmpeg), "-loglevel", "error", "-i", str(directory / "camera.mp4"),
                    "-vf", "scale=1:1", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1",
                ])
                self.assertLessEqual(abs(len(pixels) - info["duration_ms"] * 30 / 1000), 1)
                self.assertGreater(pixels[3*30], 230)
                self.assertLess(pixels[4*30 + 6], 20)
                self.assertGreater(pixels[5*30], 230)
                self.assertEqual(info["reason"], {"RED_LOST": 1})
                report = (directory / "summary.txt").read_text(encoding="utf-8")
                self.assertIn("35508  REPLACED", report)
                self.assertIn("35509  缺少对应发送记录", report)
            else:
                self.assertEqual(info["gap_ms"], info["duration_ms"])
                self.assertFalse((directory / "camera.mp4").exists())


if __name__ == "__main__":
    unittest.main()
