"""One temporary Ethernet session using the existing row and trace wire formats."""
import shlex
import subprocess
import threading

from preview import ssh_command


# Only one consumer can bind the annotated datagram socket. The board shell
# restores the normal sender even if the PC vanishes without an SSH close.
REMOTE = r"""
import os,select,signal,socket,struct,sys,time
from trace_wire import TraceReader

def send(packet):
    sys.stdout.buffer.write(struct.pack("!I",len(packet))+packet)
    sys.stdout.buffer.flush()

def expired(*args):
    os._exit(0)

signal.signal(signal.SIGALRM,expired)
signal.alarm(8)
trace=TraceReader()
source=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
source.bind("\0medicinecar-digit-row-v1")
next_batch=0
while True:
    ready=select.select([source,0],[],[],0.08)[0]
    if 0 in ready:
        if not os.read(0,128): break
        signal.alarm(8)
    if time.monotonic()>=next_batch:
        packet=trace.read()
        if packet: send(packet)
        next_batch=time.monotonic()+0.08
    if source in ready:
        frame=source.recv(266245)
        for _ in range(32):
            try: frame=source.recv(266245,socket.MSG_DONTWAIT)
            except BlockingIOError: break
        if 8<=len(frame)<=266244: send(frame)
"""


def command():
    cmd = ssh_command(row=True)
    cmd[-1] = (
        'set -e; cd /userdata/digit-vision/wifi-jp4-v1; '
        'svc=/etc/init.d/S99wifi-preview; '
        'trap "$svc start" EXIT; trap "exit 1" HUP INT TERM; '
        '"$svc" stop; python3 -B -u -c ' + shlex.quote(REMOTE)
    )
    return cmd


def run(receive, raw, row):
    stop = threading.Event()
    with subprocess.Popen(command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
        def heartbeat():
            try:
                while not stop.wait(1):
                    child.stdin.write(b".")
                    child.stdin.flush()
            except (OSError, ValueError):
                pass

        sender = threading.Thread(target=heartbeat, daemon=True)
        sender.start()
        try:
            receive(child.stdout, raw, row)
        finally:
            stop.set()
            sender.join(timeout=2)
            if child.poll() is None:
                child.terminate()
