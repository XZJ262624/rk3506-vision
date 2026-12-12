"""Serve the existing viewer from SeekFree TCP frames on a private WLAN."""
import argparse
import hmac
import ipaddress
import json
from pathlib import Path
import socket
import struct
import subprocess
import threading
import time
from http.server import ThreadingHTTPServer

from preview import ROOT, LIMIT, META_LIMIT, Relay, Viewer, exact, parse_row, render_row
from trace_wire import MAGIC, TraceReceiver


def publish(relay, frame, jpeg, received_ms):
    with relay.ready:
        relay.frame = frame
        relay.stamp = time.monotonic()
        relay.times.append(relay.stamp)
        relay.archived = received_ms, jpeg
        relay.seq += 1
        relay.ready.notify_all()


def receive(pipe, raw, row, client=None):
    next_ack = 0
    while True:
        size, = struct.unpack("!I", exact(pipe, 4))
        if not 8 <= size <= 4 + META_LIMIT + LIMIT:
            raise ValueError("invalid row frame length")
        packet=exact(pipe,size)
        stamp = time.time_ns() // 1000000
        if packet.startswith(MAGIC):
            records=row.trace.receive(packet,stamp)
            if row.recorder:
                row.recorder.diagnostics(records,stamp)
        else:
            meta, jpeg = parse_row(packet)
            annotated = render_row(meta, jpeg, wireless=True)
            meta["received_ms"] = stamp
            if row.trace.offset is not None and "frame_ms" in meta:
                estimated=row.trace.offset+meta["frame_ms"]
                if 0<=stamp-estimated<5000:
                    meta["pc_ms"]=estimated
            if row.recorder:
                row.recorder.frame(meta,jpeg)
            publish(raw, jpeg, jpeg, stamp)
            publish(row, (meta, annotated), annotated, stamp)
        if client and time.monotonic() >= next_ack:
            client.sendall(f"+{row.trace.cursor:08x}\n".encode("ascii"))
            next_ack = time.monotonic() + 0.5


def serve_client(client, raw, row, acknowledge):
    with client:
        client.settimeout(4)
        try:
            with client.makefile("rb") as pipe:
                receive(pipe, raw, row, client if acknowledge else None)
        except (EOFError, ValueError, OSError, KeyError, TypeError, OverflowError):
            pass
        finally:
            for relay in (raw, row):
                with relay.ready:
                    relay.frame = None
                    relay.times.clear()
                    relay.ready.notify_all()

def listen(listener, raw, row):
    while True:
        try:
            client, _ = listener.accept()
        except OSError:
            if listener.fileno() < 0:
                return
            raise
        serve_client(client, raw, row, False)


def iphone_address():
    command = ("$a=Get-NetAdapter | Where-Object { $_.InterfaceDescription -like "
               "'Apple Mobile Device Ethernet*' -and $_.Status -eq 'Up' }; "
               "$a | Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | "
               "Where-Object AddressState -eq Preferred | Select-Object IPAddress,PrefixLength | "
               "ConvertTo-Json -Compress")
    data = subprocess.check_output(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                                   creationflags=subprocess.CREATE_NO_WINDOW, timeout=10)
    addresses = json.loads(data) if data.strip() else []
    for entry in addresses if isinstance(addresses, list) else [addresses]:
        address = ipaddress.IPv4Interface(f"{entry['IPAddress']}/{entry['PrefixLength']}")
        if address.network == ipaddress.IPv4Network("172.20.10.0/28"):
            return address
    return None


def iphone_listen(port, key, raw, row, wired_first=False):
    if wired_first:
        import wired_stream
        row.transport = "ethernet"
        try:
            wired_stream.run(receive, raw, row)
        except (EOFError, OSError, ValueError, subprocess.SubprocessError) as exc:
            print("Wired session ended, returning to wireless", exc, flush=True)
        finally:
            for relay in (raw, row):
                with relay.ready:
                    relay.frame = None
                    relay.times.clear()
                    relay.ready.notify_all()
    row.transport = "wifi"
    while True:
        try:
            address = iphone_address()
            if address:
                host = str(address.ip)
                body = b"ZFP1" + address.ip.packed
                beacon = body + hmac.digest(key, body, "sha256")[:16]
                with socket.socket() as listener, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
                    listener.bind((host, port))
                    listener.listen(1)
                    listener.settimeout(0.6)
                    udp.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                    udp.bind((host, 8090))
                    check_at = time.monotonic() + 15
                    while True:
                        if time.monotonic() >= check_at:
                            if iphone_address() != address:
                                break
                            check_at = time.monotonic() + 15
                        udp.sendto(beacon, (str(address.network.broadcast_address), 6080))
                        try:
                            client, _ = listener.accept()
                        except socket.timeout:
                            continue
                        serve_client(client, raw, row, True)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bind", help="PC WLAN IPv4 address")
    mode.add_argument("--iphone-key", type=Path, help="discover the Apple USB interface and advertise the receiver")
    parser.add_argument("--wired-first", action="store_true",
                        help="use Ethernet until SSH disconnects, then resume iPhone discovery")
    parser.add_argument("--tcp-port", type=int, default=8086)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.wired_first and not args.iphone_key:
        parser.error("--wired-first requires --iphone-key for fallback")
    with socket.socket() as listener, ThreadingHTTPServer(("127.0.0.1", args.port), Viewer) as server:
        server.relay = Relay(None)
        server.row = Relay(None, row=True)
        server.row.trace=TraceReceiver()
        server.row.recorder=None
        if args.iphone_key:
            key = args.iphone_key.read_bytes()
            if len(key) != 32:
                parser.error("invalid receiver key")
            from trip_recorder import FFMPEG, TripRecorder
            server.row.recorder=TripRecorder(ROOT, FFMPEG)
            worker = threading.Thread(target=iphone_listen,
                                      args=(args.tcp_port, key, server.relay, server.row, args.wired_first), daemon=True)
        else:
            listener.bind((args.bind, args.tcp_port))
            listener.listen(1)
            worker = threading.Thread(target=listen, args=(listener, server.relay, server.row), daemon=True)
        worker.start()
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        try:
            server.serve_forever()
        finally:
            if server.row.recorder:
                server.row.recorder.close()
