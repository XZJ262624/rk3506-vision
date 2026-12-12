"""Run the ARM service against JPEG fixtures and a private PTY, never the MCU."""
import binascii
import os
import pty
import select
import struct
import subprocess
import sys
import time


def run(app, name, expected):
    master, slave = pty.openpty()
    child = subprocess.Popen([app, "/dev/video0", os.ttyname(slave),
                              "--test-jpeg", "row-tests/" + name + ".jpg"])
    try:
        data = bytearray()
        deadline = time.monotonic() + 12
        hits = 0
        for i in range(12):
            while len(data) < 24:
                if time.monotonic() >= deadline or child.poll() is not None:
                    raise RuntimeError(name + " timeout")
                if select.select([master], [], [], 0.3)[0]:
                    data.extend(os.read(master, 4096))
            p = bytes(data[:24])
            del data[:24]
            sync, ver, valid, seq, stamp, *tail = struct.unpack("<HBBHI6hH", p)
            assert sync == 0x5aa5 and ver == 3 and valid in (0, 1) and seq == i
            assert binascii.crc_hqx(p[2:22], 0xffff) == tail[-1]
            if valid:
                assert i and tuple(tail[:6]) == expected, (name, tail)
                hits += 1
            else:
                assert tail[:6] == [0]*6
            if hits >= 2 or (expected is None and i >= 3):
                print(name, i+1, "frames", p.hex(" "), flush=True)
                return
        raise AssertionError(name + " no stable result")
    finally:
        child.terminate()
        try:
            child.wait(timeout=4)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        os.close(master)
        os.close(slave)


if __name__ == "__main__":
    for name, expected in [
        ("single-2", (0, 2, 0, 0, 244, 1)),
        ("middle-34", (0, 3, 4, 0, 244, 2)),
        ("three-687", None),  # middle card straddles the divider
        ("divider-left", (0, 0, 2, 0, 244, 1)),
        ("divider-right", (0, 2, 0, 0, 244, 1)),
        ("divider-missing", None),
        ("far-7568", (7, 5, 6, 8, 244, 4)),
        ("repeated-3558", (3, 5, 5, 8, 244, 4)),
        ("empty-white", None), ("middle-card-covered", None), ("five-cards", None)
    ]:
        run(sys.argv[1], name, expected)
