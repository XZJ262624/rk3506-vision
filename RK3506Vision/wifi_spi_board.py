"""RK3506 Linux sender for the SeekFree WIFI6B21-SPI V2.0."""
import argparse
import ctypes
import fcntl
import getpass
import hmac
import ipaddress
import json
import mmap
import os
import select
import socket
import struct
import time
from contextlib import ExitStack
from pathlib import Path
from trace_wire import TraceReader


def gpio(stack, chip, offset, output, high=True):
    # linux/gpio.h GPIO_GET_LINEHANDLE_IOCTL, single line, chip-relative offset
    request = bytearray(364)
    struct.pack_into("=I", request, 0, offset)
    struct.pack_into("=I", request, 256, 2 if output else 1)
    request[260] = int(output and high)
    request[324:331] = b"zf-wifi"
    struct.pack_into("=I", request, 356, 1)
    fcntl.ioctl(chip, 0xc16cb403, request)
    fd, = struct.unpack_from("=i", request, 360)
    stack.callback(os.close, fd)
    return fd


class Module:
    def __init__(self, spi, ready, reset):
        self.spi = spi
        self.ready = ready
        self.reset = reset
        if not isinstance(spi, JP4):
            fcntl.ioctl(spi, 0x40016b01, bytes([0]))  # SPI mode 0
            fcntl.ioctl(spi, 0x40016b03, bytes([8]))
            fcntl.ioctl(spi, 0x40046b04, struct.pack("=I", 10000000))

    def exchange(self, command, payload=b"", clocks=0):
        deadline = time.monotonic() + 15
        level = bytearray(64)
        while True:
            fcntl.ioctl(self.ready, 0xc040b408, level)
            if level[0]:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("module INT stayed low")
            time.sleep(0.0001)
        packet = struct.pack("<BBH", command, 0, len(payload)) + payload
        packet = packet.ljust(max(len(packet), clocks), b"\0")
        if isinstance(self.spi, JP4):
            return self.spi.transfer(packet)
        tx = ctypes.create_string_buffer(packet)
        rx = ctypes.create_string_buffer(len(packet))
        transfer = struct.pack("=QQIIHBBBBBB", ctypes.addressof(tx), ctypes.addressof(rx),
                               len(packet), 0, 0, 8, 0, 0, 0, 0, 0)
        fcntl.ioctl(self.spi, 0x40206b00, transfer)
        return rx.raw

    def version(self):
        for value, delay in ((0, 0.010), (1, 0.100)):
            fcntl.ioctl(self.reset, 0xc040b409, bytes([value]) + bytes(63))
            time.sleep(delay)
        self.exchange(0x20, clocks=32)
        response = self.exchange(2, clocks=36)
        if response[0] != 0xa0:
            raise OSError(f"unexpected module firmware response {response[:4].hex()}")
        return response[4:].split(b"\0", 1)[0].decode("ascii", "replace")

    def configure(self, command, argument):
        self.exchange(command, argument.encode())
        time.sleep(0.001)
        if self.exchange(2)[0] != 0x80:
            raise OSError(f"module rejected command {command:#x}")
        time.sleep(0.001)

    def connect(self, ssid, password, host, port, key):
        self.ack_bytes=b""
        self.version()
        network = ssid + "\r\n" + (password + "\r\n" if password else "")
        self.configure(0x10, network)
        if key:
            self.configure(0x11, "UDP\r\n172.20.10.15\r\n8090\r\n6080\r\n")
            deadline = time.monotonic() + 18
            while time.monotonic() < deadline:
                reply = self.exchange(2, clocks=36)
                if reply[0] in (0x90, 0x91) and int.from_bytes(reply[2:4], "little") == 24:
                    data = reply[4:28]
                    if data[:4] == b"ZFP1" and hmac.compare_digest(
                            data[8:], hmac.digest(key, data[:8], "sha256")[:16]):
                        host = ipaddress.IPv4Address(bytes(data[4:8]))
                        break
                time.sleep(0.1)
            else:
                raise TimeoutError("waiting for iPhone USB receiver")
        self.configure(0x11, f"TCP\r\n{host}\r\n{port}\r\n6060\r\n")
        self.last_ack = time.monotonic()

    def send(self, frame):
        packet = struct.pack("!I", len(frame)) + frame
        for i in range(0, len(packet), 4088):
            reply = self.exchange(2, packet[i:i+4088], clocks=36)
            if reply[0] == 0x81:
                raise OSError("module rejected frame data")
            count = min(32, int.from_bytes(reply[2:4], "little"))
            if reply[0] in (0x90, 0x91) and count:
                self.ack_bytes=(self.ack_bytes+reply[4:4+count])[-128:]
            while b"\n" in self.ack_bytes:
                token,self.ack_bytes=self.ack_bytes.split(b"\n",1)
                if len(token)!=9 or not token.startswith(b"+"):
                    continue
                try:
                    self.trace.acknowledge(int(token[1:],16))
                except ValueError:
                    continue
                self.last_ack = time.monotonic()


class JP4:
    """Mode 0 on the four dedicated EVB header pads using Linux GPIO handles."""
    def __init__(self, stack):
        chip = stack.enter_context(open("/dev/gpiochip0", "rb", buffering=0))
        self.cs = gpio(stack, chip, 7, True)
        self.clk = gpio(stack, chip, 1, True, False)
        self.mosi = gpio(stack, chip, 3, True, False)
        self.miso = gpio(stack, chip, 6, False)
        self.fast = None
        library = Path(__file__).with_name("wifi_jp4.so")
        if library.is_file():
            node = Path("/sys/bus/platform/devices/ff940000.gpio/of_node/reg")
            if node.read_bytes() != struct.pack(">II", 0xff940000, 0x200):
                raise RuntimeError("unexpected GPIO0 register mapping")
            with open("/dev/mem", "r+b", buffering=0, opener=lambda p,f: os.open(p,f|os.O_SYNC)) as mem:
                page = stack.enter_context(mmap.mmap(mem.fileno(), 4096, offset=0xff940000))
            if struct.unpack_from("<I", page, 0x78)[0] != 0x010219c8:
                raise RuntimeError("unexpected GPIO0 version")
            self.address = ctypes.addressof(ctypes.c_char.from_buffer(page))
            self.fast = ctypes.CDLL(str(library.resolve())).jp4_exchange
            self.fast.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint)
            self.fast.restype = None

    def transfer(self, packet):
        if self.fast:
            rx = ctypes.create_string_buffer(len(packet))
            self.fast(self.address, packet, rx, len(packet))
            return rx.raw
        low, high = bytes(64), bytes([1]) + bytes(63)
        rx, level = bytearray(len(packet)), bytearray(64)
        fcntl.ioctl(self.cs, 0xc040b409, low)
        try:
            for i, value in enumerate(packet):
                for mask in (128,64,32,16,8,4,2,1):
                    fcntl.ioctl(self.mosi, 0xc040b409, high if value & mask else low)
                    fcntl.ioctl(self.clk, 0xc040b409, high)
                    if i < 36:
                        fcntl.ioctl(self.miso, 0xc040b408, level)
                        if level[0]:
                            rx[i] |= mask
                    fcntl.ioctl(self.clk, 0xc040b409, low)
        finally:
            fcntl.ioctl(self.cs, 0xc040b409, high)
        return rx


class PreviewJPEG:
    """Downsample during JPEG decoding before encoding the wireless image."""
    def __init__(self, stack, width):
        self.width = width
        self.lib = lib = ctypes.CDLL("libturbojpeg.so.0")
        ptr, integer, size = ctypes.c_void_p, ctypes.c_int, ctypes.c_ulong
        ref = ctypes.POINTER
        lib.tjInitDecompress.restype = lib.tjInitCompress.restype = ptr
        lib.tjDestroy.argtypes = [ptr]
        lib.tjFree.argtypes = [ptr]
        lib.tjDecompressHeader3.argtypes = [ptr, ptr, size] + [ref(integer)] * 4
        lib.tjDecompress2.argtypes = [ptr, ptr, size, ptr] + [integer] * 5
        lib.tjCompress2.argtypes = [ptr, ptr] + [integer] * 4 + [ref(ptr), ref(size)] + [integer] * 3
        self.decoder = lib.tjInitDecompress()
        if not self.decoder:
            raise RuntimeError("JPEG decoder unavailable")
        stack.callback(lib.tjDestroy, self.decoder)
        self.encoder = lib.tjInitCompress()
        if not self.encoder:
            raise RuntimeError("JPEG encoder unavailable")
        stack.callback(lib.tjDestroy, self.encoder)
        self.rgb = ctypes.create_string_buffer(width * (width * 3 // 4) * 3)

    def shrink(self, frame):
        length, = struct.unpack_from("!I", frame)
        start = 4 + length
        if not 2 <= length <= 4096 or start >= len(frame):
            return None
        jpeg = frame[start:]
        width, height, subsampling, colorspace = (ctypes.c_int() for _ in range(4))
        byref = ctypes.byref
        if self.lib.tjDecompressHeader3(self.decoder, jpeg, len(jpeg), byref(width),
                                        byref(height), byref(subsampling), byref(colorspace)):
            return None
        if width.value != 640 or not 8 <= height.value <= 480:
            return None
        divisor = 640 // self.width
        rows = (height.value + divisor - 1) // divisor
        if self.lib.tjDecompress2(self.decoder, jpeg, len(jpeg), self.rgb, self.width, 0, rows, 0, 0):
            return None
        output, count = ctypes.c_void_p(), ctypes.c_ulong()
        try:
            # RGB input, 4:2:0 sampling, JPEG quality 45.
            if self.lib.tjCompress2(self.encoder, self.rgb, self.width, 0, rows, 0, byref(output),
                                    byref(count), 2, 45, 0):
                return None
            return frame[:start] + ctypes.string_at(output, count.value)
        finally:
            if output:
                self.lib.tjFree(output)


def stream(source, module, preview, require_ack):
    next_frame = 0
    next_batch = 0
    module.trace.reconnect()
    while True:
        if require_ack and time.monotonic() - module.last_ack > 10:
            raise TimeoutError("preview receiver stopped acknowledging frames")
        if require_ack and time.monotonic()>=next_batch:
            packet=module.trace.read()
            if packet:
                module.send(packet)
            next_batch=time.monotonic()+0.12
        if not select.select([source], [], [], 0.12)[0]:
            continue
        frame = source.recv(266245)
        for _ in range(64):
            try:
                frame=source.recv(266245,socket.MSG_DONTWAIT)
            except BlockingIOError:
                break
        now = time.monotonic()
        if 8 <= len(frame) <= 266244 and now >= next_frame:
            wire = preview.shrink(frame) if preview else frame
            if wire is None:
                continue
            module.send(wire)
            next_frame = now + 1 / 30


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spi", default="jp4", choices=["jp4", "/dev/spidev0.0"])
    parser.add_argument("--gpiochip", default="/dev/gpiochip1")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--full-preview", action="store_true", help="send original JPEG")
    parser.add_argument("--preview-width", type=int, choices=(160, 320), default=320)
    parser.add_argument("--ssid")
    parser.add_argument("--config", type=Path, help="root-only unattended iPhone settings")
    parser.add_argument("--host", type=ipaddress.IPv4Address)
    parser.add_argument("--port", type=int, default=8086)
    args = parser.parse_args()
    key = None
    if not args.probe:
        if args.config:
            if args.config.stat().st_mode & 0o077:
                parser.error("config must only be accessible by its owner")
            config = json.loads(args.config.read_text())
            args.ssid, password = config["ssid"], config["password"]
            key = bytes.fromhex(config["receiver_key"])
            if len(key) != 32:
                parser.error("invalid receiver key")
        else:
            if not (args.ssid and args.host):
                parser.error("--ssid and --host are required for streaming")
            password = getpass.getpass("Wi-Fi password (empty for open network): ")
        if any(c in args.ssid + password for c in "\r\n\0") or not 1 <= args.port <= 65535:
            parser.error("invalid Wi-Fi settings")
    with ExitStack() as stack:
        spi = JP4(stack) if args.spi == "jp4" else stack.enter_context(open(args.spi, "r+b", buffering=0))
        chip = stack.enter_context(open(args.gpiochip, "rb", buffering=0))
        module = Module(spi, gpio(stack, chip, 16, False), gpio(stack, chip, 17, True))
        module.trace = TraceReader()
        if args.probe:
            print("Module firmware:", module.version())
            raise SystemExit
        source = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
        preview = None if args.full_preview else PreviewJPEG(stack, args.preview_width)
        source.bind("\0medicinecar-digit-row-v1")
        while True:
            try:
                module.connect(args.ssid, password, args.host, args.port, key)
                stream(source, module, preview, bool(key))
            except OSError as error:
                print(error, flush=True)
                time.sleep(2)
