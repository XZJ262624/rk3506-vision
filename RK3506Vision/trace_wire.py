"""Read the RK tmpfs journal and carry bounded compressed batches over the preview TCP stream."""
import json
from pathlib import Path
import struct
import time
import zlib


HEADER = struct.Struct("<4sQI")
PACKET = struct.Struct("!4sQII")
SLOT = 512
CAPACITY = 16384
BATCH = 48
MAGIC = b"ZFD1"


class TraceReader:
    def __init__(self, path="/run/digit-vision.trace"):
        self.path = Path(path)
        self.boot = None
        self.cursor = 0
        self.acknowledged = 0

    def reconnect(self):
        self.cursor = self.acknowledged

    def acknowledge(self, index):
        if self.acknowledged < index <= self.cursor:
            self.acknowledged = index

    def read(self):
        try:
            with self.path.open("rb", buffering=0) as stream:
                header = stream.read(HEADER.size)
                if len(header) != HEADER.size:
                    return None
                signature, boot, total = HEADER.unpack(header)
                if signature != b"ZFT1":
                    return None
                if boot != self.boot:
                    self.boot = boot
                    self.cursor = self.acknowledged = max(0, total - 512)
                start = max(self.cursor, total - CAPACITY)
                count = min(BATCH, total-start, CAPACITY-start%CAPACITY)
                if count <= 0:
                    return None
                stream.seek(HEADER.size + (start % CAPACITY)*SLOT)
                block = stream.read(count*SLOT)
        except OSError:
            return None
        rows = []
        for i in range(count):
            slot = block[i*SLOT:(i+1)*SLOT]
            if len(slot)<6 or int.from_bytes(slot[:4],"little") != start+i+1:
                return None
            record, end, _ = slot[4:].partition(b"\0")
            if not end:
                return None
            rows.append(record)
        self.cursor = start+count
        payload = zlib.compress(b"\n".join(rows), 1)
        sent = (time.monotonic_ns()//1000000) & 0xffffffff
        return PACKET.pack(MAGIC, boot, self.cursor, sent) + payload


class TraceReceiver:
    def __init__(self):
        self.boot = None
        self.cursor = 0
        self.offset = None
        self.missing = 0

    def receive(self, packet, arrival):
        if len(packet)<=PACKET.size:
            raise ValueError("short journal header")
        magic, boot, last, sent = PACKET.unpack_from(packet)
        if magic != MAGIC:
            raise ValueError("unknown journal format")
        decoder = zlib.decompressobj()
        try:
            uncompressed = decoder.decompress(packet[PACKET.size:], SLOT*BATCH)
        except zlib.error as exc:
            raise ValueError("damaged journal") from exc
        if not decoder.eof or decoder.unused_data:
            raise ValueError("oversize or trailing journal")
        lines = uncompressed.splitlines()
        if not 1<=len(lines)<=min(last,BATCH):
            raise ValueError("invalid journal count")
        if boot != self.boot:
            self.boot = boot
            self.cursor = last-len(lines)
            self.offset = None
        # Estimate PC minus board clock using the shortest observed transfer.
        # Rebase after a clock step, reboot or counter wrap.
        offset = arrival-sent
        if self.offset is None or abs(offset-self.offset)>5000:
            self.offset=offset
        else:
            self.offset=min(self.offset,offset)
        start = last-len(lines)
        self.missing += max(0,start-self.cursor)
        result = []
        for index,line in enumerate(lines,start+1):
            if index<=self.cursor:
                continue
            item = json.loads(line)
            if not isinstance(item,dict) or item.get("kind") not in ("frame","tx","stats"):
                raise ValueError("invalid journal entry")
            when = item["time_ms"]
            if type(when) is not int or not 0<=when<=0xffffffff:
                raise ValueError("invalid time")
            item.update(boot=f"{boot:016x}",pc_ms=sent+self.offset-((sent-when)&0xffffffff))
            result.append(item)
        self.cursor=max(self.cursor,last)
        return result
