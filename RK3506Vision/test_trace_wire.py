"""Exercise the same on-board journal framing and WiFi receiver on a PC."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from trace_wire import BATCH, CAPACITY, HEADER, SLOT, TraceReader, TraceReceiver
from trip_recorder import PROJECT, checked


class JournalTest(unittest.TestCase):
    def setUp(self):
        checked(PROJECT / ".tmp").mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=checked(PROJECT/".tmp"))
        self.addCleanup(temp.cleanup)
        self.path = checked(Path(temp.name)/"ring")
        self.reader = TraceReader(self.path)
        self.receiver = TraceReceiver()

    def publish(self, first, last, boot=1):
        with self.path.open("r+b" if self.path.exists() else "w+b") as f:
            for i in range(first, last+1):
                f.seek(HEADER.size+(i-1)%CAPACITY*SLOT)
                record = dict(kind="tx", uart_seq=i & 65535, time_ms=i, frame_ms=i-1,
                              valid=0, status="SENT", data=[0]*6)
                f.write(struct.pack("<I",i)+json.dumps(record).encode()+b"\0")
            f.seek(0)
            f.write(HEADER.pack(b"ZFT1",boot,last))

    def test_backfill_and_restart(self):
        self.assertIsNone(self.reader.read())
        self.publish(1,BATCH+4)
        with patch("trace_wire.time.monotonic_ns",return_value=100000000):
            packet=self.reader.read()
        result=self.receiver.receive(packet,10100)
        self.assertEqual(result[0]["pc_ms"],10001)
        self.assertEqual(len(result),BATCH)
        self.reader.reconnect()
        self.assertEqual(self.receiver.receive(self.reader.read(),10101),[])
        self.reader.acknowledge(BATCH)
        self.reader.read()  # dropped before ACK
        self.reader.reconnect()
        self.assertEqual(len(self.receiver.receive(self.reader.read(),10102)),4)
        self.publish(1,3,boot=2)
        self.assertEqual(len(self.receiver.receive(self.reader.read(),10103)),3)

    def test_ring_wrap_and_gap(self):
        self.publish(1,1)
        self.receiver.receive(self.reader.read(),1000)
        self.publish(2,CAPACITY+4)
        self.receiver.receive(self.reader.read(),1100)
        self.assertEqual(self.receiver.missing,3)
        self.reader.cursor=CAPACITY-1
        self.assertEqual(len(self.receiver.receive(self.reader.read(),1200)),1)
        self.assertEqual(len(self.receiver.receive(self.reader.read(),1201)),4)

    def test_truncated_batch(self):
        self.publish(1,2)
        with self.assertRaises(ValueError):
            self.receiver.receive(self.reader.read()[:-2],1000)


if __name__=="__main__":
    unittest.main()
