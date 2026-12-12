"""Archive trips from the existing route logger without opening a serial port."""
import csv
import json
import logging
import os
import queue
import re
import shutil
import stat
import subprocess
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from io import BytesIO
from pathlib import Path

from PIL import Image


PROJECT = Path(__file__).absolute().parents[1]
FFMPEG = Path(os.environ.get("RK3506_FFMPEG") or shutil.which("ffmpeg") or
              PROJECT / "RK3506Vision/build/ffmpeg.exe")
ROLL_MS = 3000
GAP_MS = 500
FPS = 30
SESSION = re.compile(r"route-\d{8}-\d{6}-[0-9a-f]{8}")
FIELDS = {
    "frame": "boot,time_ms,pc_ms,received_ms,frame_id,frame_ms,mode,stable,reason,cards,divider,cost_us,uart_seq,data,valid",
    "tx": "boot,time_ms,pc_ms,received_ms,frame_ms,uart_seq,valid,data,status",
    "stats": "boot,time_ms,pc_ms,received_ms,line",
}
FILES = {"frame": "vision.csv", "tx": "uart.csv", "stats": "stats.csv"}


def checked(path):
    path = Path(path).absolute()
    if ".." in path.parts or not path.is_relative_to(PROJECT):
        raise ValueError(f"Path outside project: {path}")
    for component in (*reversed(path.parents), path):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Linked path: {component}")
        if stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
            raise ValueError(f"Shared file: {component}")
    return path


def epoch_ms(value):
    return int(datetime.fromisoformat(value).timestamp() * 1000)


class Tail:
    """PowerShell writes simple numeric CSVs. Only consume complete lines."""
    def __init__(self, path):
        self.path = checked(path)
        self.offset = 0
        self.header = []

    def rows(self):
        if not self.path.exists():
            return
        with checked(self.path).open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if size < self.offset:
                self.offset = 0
            if not self.offset:
                header = stream.readline()
                if not header.endswith(b"\n"):
                    return
                self.header = header.decode("utf-8-sig").strip().split(",")
                # A route session may already contain hours of previous trips.
                if size > 128 * 1024:
                    stream.seek(size - 128 * 1024)
                    stream.readline()
                self.offset = stream.tell()
            stream.seek(self.offset)
            while stream.tell() < size:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                self.offset = stream.tell()
                values = line.decode("ascii", "replace").strip().split(",")
                if len(values) == len(self.header):
                    yield dict(zip(self.header, values))


def write_video(directory, ffmpeg, duration):
    """Encode once off the receive path. Never freeze a stale image across a gap."""
    raw = checked(directory / "pending.mjpg")
    temp = checked(directory / "camera.pending.mp4")
    black = BytesIO()
    Image.new("RGB", (320, 240)).save(black, "JPEG")
    blank = black.getvalue()
    args = [str(ffmpeg), "-n", "-hide_banner", "-loglevel", "error", "-f", "image2pipe",
            "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "pipe:0", "-an",
            "-vf", "scale=320:240,setsar=1", "-c:v", "libx264", "-threads", "2",
            "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-g", str(FPS),
            "-movflags", "+faststart", str(temp)]
    with raw.open("rb") as images, checked(directory / "frames.jsonl").open(encoding="utf-8") as index:
        with subprocess.Popen(args, stdin=subprocess.PIPE, cwd=directory,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as encoder:
            last, image = -FPS, blank
            position = 0
            for line in index:
                item = json.loads(line)
                while position < item["video_index"]:
                    encoder.stdin.write(image if position-last < FPS*GAP_MS//1000 else blank)
                    position += 1
                image = images.read(item["jpeg_size"])
                if len(image) != item["jpeg_size"]:
                    raise OSError("Incomplete camera spool")
                last = position
            while position < max(last+1, (duration*FPS+999)//1000):
                encoder.stdin.write(image if position-last < FPS*GAP_MS//1000 else blank)
                position += 1
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise OSError("H.264 encoder failed")
    temp.rename(checked(directory / "camera.mp4"))
    checked(raw).unlink()


def shares(counts):
    total = sum(counts.values())
    return "，".join(f"{key} {count} ({count/total:.1%})" for key, count in counts.most_common()) or "缺少记录"


def middle_report(directory):
    """Join the observed V3 window by packet number, including wrap-around."""
    path = checked(directory / "mcu.csv")
    if not path.exists():
        return ["中段缺少主控观测记录。"]
    with path.open(encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("version") == "3"]
    if not rows:
        return ["中段缺少 V3 观测记录。"]
    seqs = [int(row["seq"]) for row in rows]
    missing = []
    for previous, current in zip(seqs, seqs[1:]):
        delta = (current - previous) & 0xffff
        if delta == 0 or delta > 1024:
            return ["中段序号重复或跨度过大，无法可靠比对。"]
        missing.extend((previous + offset) & 0xffff for offset in range(1, delta))
    expected = set(seqs).union(missing)
    messages = [f"主控中段 seq {seqs[0]}～{seqs[-1]}，实收 {len(seqs)} 条，缺 {len(missing)} 个序号。"]
    sent, decisions = {}, {}
    boots = set()
    for filename in ("vision.csv", "uart.csv"):
        with checked(directory / filename).open(encoding="utf-8") as stream:
            for event in csv.DictReader(stream):
                seq = int(event["uart_seq"] or -1)
                if seq not in expected:
                    continue
                boots.add(event["boot"])
                if "status" in event:
                    if seq in sent:
                        return messages + ["板端发送序号重复，无法唯一对应主控观测。"]
                    sent[seq] = event["status"]
                else:
                    if seq in decisions:
                        return messages + ["板端组包序号重复，无法唯一对应主控观测。"]
                    decisions[seq] = event
    if len(boots) > 1:
        return messages + ["诊断涉及多个视觉服务会话，序号可能重用。"]
    modes = Counter(event["mode"] for event in decisions.values())
    reasons = Counter(event["reason"] for event in decisions.values())
    empty = [seq for row, seq in zip(rows, seqs) if int(row["count"]) == 0]
    # Never infer the reason for a received empty result from a skipped packet.
    rejected = Counter()
    for seq in empty:
        event = decisions.get(seq)
        if not event or seq not in sent:
            rejected["缺少板端记录"] += 1
        elif sent[seq] != "SENT" or event["reason"] == "OK":
            rejected["两端记录不符"] += 1
        else:
            rejected[event["reason"]] += 1
    messages.extend([f"主控收到带数字 {len(rows)-len(empty)}/{len(rows)} 条，"
                     f"其中双牌 {sum(int(row['count']) == 2 for row in rows)} 条。",
                     f"主控实收空包 {len(empty)} 条" + (f"，对应原因  {shares(rejected)}" if empty else "。"),
                     f"中段组包模式（已匹配 {len(decisions)}/{len(expected)} 条，含跳号）  {shares(modes)}",
                     f"中段组包原因  {shares(reasons)}"])
    # A card-free approach or exit can dominate the overall NO_CARD count.
    # Only describe the interval between measured boxes, never assume visibility.
    ordered = sorted(decisions, key=lambda seq: (seq - seqs[0]) & 0xffff)
    boxed = [i for i, seq in enumerate(ordered) if json.loads(decisions[seq]["cards"] or "[]")]
    if boxed:
        interval = ordered[boxed[0]:boxed[-1]+1]
        window = Counter(decisions[seq]["reason"] for seq in interval)
        messages.append(f"首末检出框之间 seq {interval[0]}～{interval[-1]}，"
                        f"共匹配 {len(interval)} 条组包  {shares(window)}")
    if missing:
        messages.append("缺口对照，SENT 仅表示板端完成写入，主控实际接收状态需另行确认。")
        messages.extend(f"  {seq}  {sent.get(seq, '缺少对应发送记录')}" for seq in missing)
    return messages


def finish(directory, info, ffmpeg):
    if info["frames"]:
        try:
            write_video(directory, ffmpeg, info["duration_ms"])
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            logging.exception("Video export failed for %s", directory)
            info["video_error"] = str(exc)
    checked(directory / "trip.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"{info['room']} 号房 · {info['status']}",
             f"发车到结束 {(info['return_ms']-info['depart_ms'])/1000:.3f} 秒",
             f"录像窗口 {info['duration_ms']/1000:.3f} 秒，实收 {info['frames']} 帧",
             f"图传中断或缺图 {info['gap_count']} 段，累计 {info['gap_ms']/1000:.3f} 秒（间隔超过 500 ms 后计入）",
             f"电脑接收队列溢出 {info['drops']} 次，主控观测 {info['mcu_rows']} 条",
             f"视觉诊断 {info['diagnostics']} 条，串口事件 {info['uart_events']} 条"]
    if not info["frames"]:
        lines.append("录像窗口内没有收到画面。")
    if info.get("video_error"):
        lines.append("视频导出失败，已保留原始帧 pending.mjpg。")
    if not info["diagnostics"]:
        lines.append("本趟缺少板端诊断数据。")
    lines.extend(["全程诊断模式  " + shares(info["mode"]), "全程组包原因  " + shares(info["reason"]),
                  "全程串口事件  " + shares(info["status_tx"]), ""])
    lines.extend(middle_report(directory))
    checked(directory / "summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    from trip_replay import build_replay
    build_replay(directory)


class Trip:
    def __init__(self, output, source, room, depart, drops):
        self.source = source
        self.room = room
        self.depart = depart
        self.start = depart - ROLL_MS
        self.end = None
        self.last_route = depart
        self.initial_drops = drops
        stamp = datetime.fromtimestamp(depart / 1000).strftime("%Y%m%d_%H%M%S_%f")[:-3]
        self.directory = checked(output / f"Room{room}_{stamp}")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.files = ExitStack()
        self.writers = {}
        self.stats = {"mode": Counter(), "reason": Counter(), "status_tx": Counter()}
        self.frames = self.mcu_rows = self.gaps = self.gap_ms = 0
        self.last_index = -1
        self.last_time = None
        self.index = self.open("frames.jsonl")
        self.spool = None
        for kind, fields in FIELDS.items():
            self.new_csv(kind, FILES[kind], fields.split(","))

    def open(self, name):
        return self.files.enter_context(checked(self.directory / name).open("x", encoding="utf-8", newline=""))

    def new_csv(self, kind, name, fields):
        writer = csv.DictWriter(self.open(name), fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        self.writers[kind] = writer

    def gap(self, stamp):
        missing = stamp - (self.start if self.last_time is None else self.last_time + GAP_MS)
        if missing > 0:
            self.gaps += 1
            self.gap_ms += missing

    def append(self, kind, stamp, value):
        if stamp < self.start or (self.end is not None and stamp > self.end):
            return
        if kind == "video":
            meta, jpeg = value
            if not self.spool:
                self.spool = self.files.enter_context(checked(self.directory / "pending.mjpg").open("xb"))
            self.gap(stamp)
            self.last_time = stamp
            self.last_index = max(self.last_index + 1, round((stamp - self.start) * FPS / 1000))
            self.spool.write(jpeg)
            item = dict(meta, video_ms=round(self.last_index*1000/FPS), video_index=self.last_index,
                        jpeg_size=len(jpeg))
            self.index.write(json.dumps(item, separators=(",", ":"))+"\n")
            self.frames += 1
            return
        if kind in ("route", "mcu"):
            if kind not in self.writers:
                self.new_csv(kind, kind+".csv", list(value))
            self.mcu_rows += kind == "mcu"
        else:
            # TraceReceiver already suppresses retransmissions by journal
            # cursor; no ever-growing packet history during the unloading stop.
            if kind == "frame":
                self.stats["mode"][value.get("mode", "?")] += 1
                if value.get("uart_seq", -1) >= 0 and value.get("reason") not in ("WAIT", "NOT_DUE"):
                    self.stats["reason"][value.get("reason", "?")] += 1
            if kind == "tx":
                self.stats["status_tx"][value.get("status", "?")] += 1
            value = {k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v
                     for k, v in value.items()}
        self.writers[kind].writerow(value)

    def stop(self, stamp, phase, status):
        self.end = stamp + ROLL_MS
        self.phase = phase
        self.status = status

    def close(self, drops):
        self.files.close()
        self.gap(self.end)
        return dict(room=self.room, source=self.source.name, start_ms=self.start, end_ms=self.end,
                    depart_ms=self.depart, return_ms=self.end - ROLL_MS, duration_ms=self.end - self.start,
                    phase=self.phase, status=self.status, video_fps=FPS, frames=self.frames,
                    gap_count=self.gaps, gap_ms=self.gap_ms, mcu_rows=self.mcu_rows,
                    diagnostics=sum(self.stats["mode"].values()), uart_events=sum(self.stats["status_tx"].values()),
                    drops=drops - self.initial_drops, **self.stats)


class TripRecorder:
    def __init__(self, root: Path, ffmpeg: Path):
        self.tmp = checked(root / ".tmp")
        self.output = checked(root / "outputs")
        self.ffmpeg = Path(ffmpeg).absolute()
        self.events = queue.Queue(maxsize=1024)
        self.drops = 0
        self.history = deque(maxlen=4096)
        self.trips = []
        self.source = self.active = None
        self.last_ms = None
        self.find_at = 0
        self.finished = threading.Event()
        self.exports = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trip-export")
        self.worker = threading.Thread(target=self._run, name="trip-recorder", daemon=True)
        self.worker.start()

    def _enqueue(self, event):
        try:
            self.events.put_nowait(event)
        except queue.Full:
            self.drops += 1

    def frame(self, meta: dict, jpeg: bytes):
        self._enqueue(("video", meta.get("pc_ms", meta["received_ms"]), (meta, jpeg)))

    def diagnostics(self, records: list[dict], received_ms: int):
        for record in records:
            if record.get("kind") in FIELDS:
                stamp = record.get("pc_ms", received_ms)
                self._enqueue((record["kind"], stamp, dict(record, received_ms=received_ms, pc_ms=stamp)))

    def close(self):
        self.finished.set()
        self.worker.join()
        self.exports.shutdown(wait=True)

    def _add(self, kind, stamp, value):
        self.history.append((kind, stamp, value))
        for trip in self.trips:
            if kind in ("route", "mcu") and trip.source != self.source:
                continue
            trip.append(kind, stamp, value)

    def _route(self, stamp, row):
        phase, room, ms = int(row["phase"]), int(row["room"]), int(row["ms"])
        # Phase 4 is the patient unloading stop. Keep recording through
        # that stop and phase 5, until the return journey is complete.
        if self.active:
            if ms < self.last_ms or phase < 3 or room != self.active.room:
                self.active.stop(self.active.last_route, phase, "主控复位或切换任务")
                self.active = None
            elif phase in (7, 8, 9):
                self.active.stop(stamp, phase, {7: "返回药房", 8: "故障", 9: "取消"}[phase])
                self.active = None
        if self.active is None and 3 <= phase <= 6 and 1 <= room <= 9:
            trip = Trip(self.output, self.source, room, stamp, self.drops)
            self.trips.append(trip)
            self.active = trip
            if self.mcu.header:
                trip.new_csv("mcu", "mcu.csv", self.mcu.header)
            for event in self.history:
                trip.append(*event)
        if self.active:
            self.active.last_route = stamp
        self.last_ms = ms
        self._add("route", stamp, row)

    def _poll(self, now):
        if now >= self.find_at:
            self.find_at = now + 1000
            candidates = [p for p in self.tmp.glob("route-*/route.csv") if SESSION.fullmatch(p.parent.name)]
            path = max(candidates, key=lambda p: p.stat().st_mtime_ns, default=None)
            if path and path.parent != self.source:
                if self.active:
                    self.active.stop(self.active.last_route, -1, "主控记录会话切换")
                    self.active = None
                self.history = deque((e for e in self.history if e[0] not in ("route", "mcu")), maxlen=4096)
                self.source = path.parent
                self.route = Tail(path)
                self.mcu = Tail(self.source / "vision.csv")
        if self.source:
            for row in self.route.rows():
                stamp = epoch_ms(row["pcTime"])
                if stamp >= now - 6000:
                    self._route(stamp, row)
            for row in self.mcu.rows():
                stamp = epoch_ms(row["pcTime"])
                if stamp >= now - 6000:
                    self._add("mcu", stamp, row)
        if self.active and now - self.active.last_route > 10000:
            # No trusted finish time. Include the footage recorded while
            # waiting for the serial logger to come back.
            self.active.stop(now, -1, "主控遥测中断")
            self.active = None

    def _flush(self, now, force=False):
        if self.active and force:
            self.active.stop(now, -1, "接收器退出")
            self.active = None
        for trip in self.trips.copy():
            if trip.end is not None and (force or now >= trip.end + 5000):
                self.trips.remove(trip)
                info = trip.close(self.drops)
                self.exports.submit(self._export, trip.directory, info)

    def _export(self, directory, info):
        try:
            finish(directory, info, self.ffmpeg)
        except Exception:
            logging.exception("Could not finish trip %s", directory)

    def _run(self):
        while True:
            try:
                now = time.time_ns() // 1_000_000
                self._poll(now)
                for _ in range(self.events.maxsize):
                    try:
                        event = self.events.get_nowait()
                    except queue.Empty:
                        break
                    self._add(*event)
                while self.history and self.history[0][1] < now - 6000:
                    self.history.popleft()
                self._flush(now, self.finished.is_set())
                if self.finished.is_set():
                    return
            except Exception:
                logging.exception("Trip recording error")
                if self.finished.is_set():
                    return
            self.finished.wait(.15)
