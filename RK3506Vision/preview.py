"""Localhost raw camera previews and an annotated stream paired on the RK3506."""
import argparse
import json
import os
import re
import shlex
import socket
import stat
import struct
import subprocess
import threading
import time
from collections import deque
from functools import lru_cache
from io import BytesIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).absolute().parents[1]
LIMIT = 256 * 1024
STALE = 3.0
LEASE = 6.0
META_LIMIT = 4096

# Only stdout carries data. The abstract address leaves no files behind on the board.
REMOTE = r"""
import socket, struct, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024*1024)
s.bind('\0medicinecar-digit-preview-v1')
s.settimeout(8)
out = sys.stdout.buffer
while True:
    data = s.recv(256*1024+1)
    if len(data) > 256*1024:
        continue
    # The RC19 pads camera buffers with NULs after JPEG EOI.
    data = data.rstrip(b'\x00')
    if 4 <= len(data) <= 256*1024 and data.startswith(b'\xff\xd8') and data.endswith(b'\xff\xd9'):
        out.write(struct.pack('!I', len(data)) + data)
        out.flush()
"""


ROW_REMOTE = r"""
import socket, struct, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024*1024)
s.bind('\0medicinecar-digit-row-v1')
s.settimeout(8)
out = sys.stdout.buffer
limit = 256*1024 + 4096 + 4
while True:
    data = s.recv(limit+1)
    if 8 <= len(data) <= limit:
        out.write(struct.pack('!I', len(data)) + data)
        out.flush()
"""


def ssh_command(fast=False, row=False):
    host = os.environ.get("RK3506_HOST", "rk3506.local")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", host):
        raise ValueError("RK3506_HOST must be a hostname or IPv4 address")
    pin = Path(os.environ.get("RK3506_KNOWN_HOSTS", ROOT / ".tmp/known_hosts")).absolute()
    key = Path(os.environ.get("RK3506_SSH_KEY", ROOT / ".tmp/rk3506-vision-ssh/id_ed25519")).absolute()
    for p in (pin, key):
        for step in (p, *p.parents):
            st = step.lstat()
            if step.is_symlink() or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError(f"unexpected linked path: {step}")
        if not p.is_file() or p.stat().st_nlink != 1:
            raise ValueError(f"expected independent regular file: {p}")
    null = "NUL" if os.name == "nt" else "/dev/null"
    return ["ssh", "-F", null, "-T", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
            "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no",
            "-o", f"GlobalKnownHostsFile={null}", "-o", f"UserKnownHostsFile={pin}",
            "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=3",
            "-o", "ServerAliveCountMax=2", "-i", str(key), f"root@{host}",
            "python3 -B -u -c " + shlex.quote(
                ROW_REMOTE if row else REMOTE.replace("digit-preview-v1", "digit-preview-fast-v1") if fast else REMOTE)]


def exact(pipe, size):
    chunks = bytearray()
    while len(chunks) < size:
        data = pipe.read(size - len(chunks))
        if not data:
            raise EOFError("SSH stream closed")
        chunks.extend(data)
    return bytes(chunks)


def get_frame(pipe):
    size, = struct.unpack("!I", exact(pipe, 4))
    if not 4 <= size <= LIMIT:
        raise ValueError("invalid JPEG frame size")
    jpeg = exact(pipe, size)
    if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
        raise ValueError("invalid JPEG frame")
    return jpeg


def parse_row(packet):
    if len(packet) < 8:
        raise ValueError("truncated row packet")
    length, = struct.unpack_from('!I', packet)
    if not 2 <= length <= META_LIMIT or len(packet) < 4 + length + 4:
        raise ValueError("invalid metadata size")
    meta = json.loads(packet[4:4+length].decode('utf-8'))
    jpeg = packet[4+length:]
    if not (4 <= len(jpeg) <= LIMIT and jpeg.startswith(b'\xff\xd8') and jpeg.endswith(b'\xff\xd9')):
        raise ValueError("invalid row JPEG")
    if (type(meta) is not dict or type(meta.get('seq')) is not int or not 0<=meta['seq']<=0xffffffff
            or any(type(meta.get(k)) is not bool for k in ('stable','overflow','ambiguous'))
            or type(meta.get('cards')) is not list or len(meta['cards'])>4):
        raise ValueError("invalid row metadata")
    valid_height=meta.get('valid_height',480)
    if type(valid_height) is not int or not 8<=valid_height<=480:
        raise ValueError("invalid number of verified image rows")
    prev = -1
    for card in meta['cards']:
        if type(card) is not list or len(card)!=5 or any(type(v) is not int for v in card):
            raise ValueError("invalid card")
        x,y,w,h,d = card
        if (not (w>0 and h>0 and x>=0 and y>=0 and x+w<=640 and y+h<=valid_height and -1<=d<=9)
                or 2*x+w < prev):
            raise ValueError("invalid card bounds or order")
        prev=2*x+w
    clean = {k:meta[k] for k in ('seq','stable','overflow','ambiguous','cards')}
    if 'valid_height' in meta:
        clean['valid_height']=valid_height
    if 'frame_ms' in meta:
        if type(meta['frame_ms']) is not int or not 0<=meta['frame_ms']<=0xffffffff:
            raise ValueError("invalid capture time")
        clean['frame_ms']=meta['frame_ms']
    if 'divider' in meta:
        line=meta['divider']
        if line is not None and (type(line) is not list or len(line)!=4 or
                any(type(x) not in (int,float) or not -4096<=x<=4096 for x in line)):
            raise ValueError("invalid red divider")
        clean['divider']=line
    return clean,jpeg


@lru_cache(maxsize=3)
def font(size):
    from PIL import ImageFont
    font_file = Path(os.environ.get("WINDIR","C:/Windows")) / "Fonts/msyh.ttc"
    if font_file.is_file():
        return ImageFont.truetype(str(font_file),size), True
    return ImageFont.load_default(size=size), False


def render_row(meta, jpeg, *, wireless=False):
    from PIL import Image, ImageDraw
    height=meta.get('valid_height',480)
    # Detection coordinates stay in the original image, including partial frames.
    try:
        with Image.open(BytesIO(jpeg)) as src:
            reduced = wireless and src.size in ((320, (height+1)//2), (160, (height+3)//4))
            if src.format != "JPEG" or (src.size != (640,height) and not reduced):
                raise ValueError("JPEG dimensions disagree with the verified area")
            im = src.convert("RGB")
            if reduced:
                im = im.resize((640,height), Image.Resampling.BILINEAR)
    except Image.DecompressionBombError as exc:
        raise ValueError("invalid row JPEG dimensions") from exc
    out = im
    draw = ImageDraw.Draw(out)
    label, _ = font(17)
    cards=meta['cards']
    if meta.get('divider'):
        slope,intercept,start,end=meta['divider']
        for y in range(max(0,int(start)), min(height,int(end)),12):
            bottom=min(y+7,height-1,int(end))
            draw.line((round(slope*y+intercept),y,round(slope*bottom+intercept),bottom),
                      fill=(255,240,114),width=2)
    for i,(x,y,w,h,d) in enumerate(cards,1):
        color=(70,225,160) if d>=0 else (255,190,62)
        draw.rectangle((x,y,x+w-1,y+h-1),outline=color,width=min(3,w,h))
        txt=f"#{i}  {d if d>=0 else '?'}"
        tw=int(draw.textlength(txt,font=label))+12
        left=min(x,640-tw)
        top=y-24 if y>=24 else y
        draw.rectangle((left,top,left+tw,top+23),fill=(10,24,30),outline=color)
        draw.text((left+6,top+11),txt,font=label,fill=color,anchor="lm")
    if height<480:
        # Drawing labels on the source first clips them to the available
        # pixels even when a card touches the boundary. Never create pixels
        # resembling an extrapolation of the missing scene.
        gap=480-height
        out=Image.new('RGB',(640,480))
        out.paste(im,(0,0))
        absent=Image.new('RGB',(640,gap),(30,40,51))
        hatch=ImageDraw.Draw(absent)
        for x in range(-gap,641,18):
            hatch.line((x,gap-1,x+gap-1,0),fill=(89,76,62),width=2)
        out.paste(absent,(0,height))
        draw=ImageDraw.Draw(out)
        draw.rectangle((0,height,639,min(479,height+2)),fill=(252,185,84))
    sink=BytesIO()
    out.save(sink,format="JPEG",quality=88)
    return sink.getvalue()


def get_row(pipe):
    size,=struct.unpack('!I',exact(pipe,4))
    if not 8<=size<=4 + META_LIMIT + LIMIT:
        raise ValueError("invalid row size")
    meta,jpeg=parse_row(exact(pipe,size))
    return meta,render_row(meta,jpeg)


class Relay:
    def __init__(self, command, fast=False, row=False):
        self.command = command
        self.fast = fast
        self.row = row
        self.lease = 0
        self.times = deque(maxlen=4096)
        self.ready = threading.Condition()
        self.done = threading.Event()
        self.seq = 0
        self.stamp = 0
        self.frame = None
        # One in-memory reference survives a disconnect. Never use it to
        # answer live endpoints or to compute recognition valid/stable.
        self.archived = None
        self.proc = None

    def demand(self):
        if self.fast or self.row:
            with self.ready:
                self.lease = time.monotonic() + LEASE
                self.ready.notify_all()

    def wanted(self):
        return not (self.fast or self.row) or time.monotonic() < self.lease

    def fps(self):
        # The caller owns the condition lock. Measure what arrived at this host.
        now = time.monotonic()
        while self.times and now-self.times[0] > STALE:
            self.times.popleft()
        if len(self.times) < 2 or not self.live():
            return 0.0
        return round((len(self.times)-1) / max(now-self.times[0],0.001), 1)

    def receive(self, pipe):
        return get_row(pipe) if self.row else get_frame(pipe)

    def run(self):
        while not self.done.is_set():
            proc = None
            try:
                with self.ready:
                    self.ready.wait_for(lambda: self.done.is_set() or self.wanted())
                    if self.done.is_set():
                        return
                    proc = self.proc = subprocess.Popen(
                        self.command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL, cwd=ROOT)
                while not self.done.is_set():
                    frame = self.receive(proc.stdout)
                    with self.ready:
                        if not self.wanted():
                            break
                        self.frame, self.stamp = frame, time.monotonic()
                        received_ms=time.time_ns()//1000000
                        if self.row:
                            frame[0]['received_ms']=received_ms
                        self.archived=(received_ms,frame[1] if self.row else frame)
                        self.times.append(self.stamp)
                        self.seq += 1
                        self.ready.notify_all()
            except (EOFError, OSError, ValueError):
                pass
            finally:
                with self.ready:
                    self.proc, self.frame = None, None
                    self.times.clear()
                    self.ready.notify_all()
                if proc:
                    if proc.poll() is None:
                        proc.kill()
                    proc.stdout.close()
                    proc.wait()
            self.done.wait(1.5)

    def stop(self):
        with self.ready:
            self.done.set()
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
            self.ready.notify_all()

    def live(self):
        return self.frame is not None and time.monotonic()-self.stamp <= STALE

    def wait_frame(self, previous, timeout):
        with self.ready:
            self.ready.wait_for(lambda: self.done.is_set() or (self.live() and self.seq != previous),
                                timeout=timeout)
            if self.live() and self.seq != previous and not self.done.is_set():
                return self.seq, self.frame
            return None


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RK3506 相机预览</title><style>
body{font:16px system-ui;color:#e3edf4;background:#172029;max-width:800px;margin:5vh auto;padding:0 1em}
img{display:block;width:100%;min-height:8em;background:#111820;object-fit:contain}
a{color:#8be0ef}button{font:inherit} [hidden]{display:none}
</style><h1>RK3506 MODE 预览</h1><p id="state" role="status">正在连接相机…</p>
<img id="cam" hidden alt="RK3506 摄像头实时画面"><p>画面来自运行中的识别服务。<a href="/snapshot.jpg" target="_blank" rel="noopener">打开当前帧</a></p>
<p><a href="http://127.0.0.1:8765/">打开整排识别与标注</a> · <a href="OTHER_URL">打开 OTHER_MODE 原图</a> · <a href="/last.jpg" target="_blank" rel="noopener">查看最近接收的原图</a></p>
<script>
const cam=document.querySelector('#cam'), state=document.querySelector('#state');
cam.onerror=()=>{cam.hidden=true; cam.removeAttribute('src')};
async function poll(){
 try{
  const s=await (await fetch('/status.json',{cache:'no-store'})).json();
  if(s.live){if(!cam.getAttribute('src')?.startsWith('/stream.mjpg'))cam.src='/stream.mjpg?t='+Date.now();
   cam.hidden=false;state.textContent='本机接收 '+s.fps.toFixed(1)+' 帧/秒 · 累计 '+s.frames+' 帧';}
  else if(s.last_received_ms){const src='/last.jpg?t='+s.last_received_ms;if(cam.getAttribute('src')!==src)cam.src=src;
   cam.hidden=false;state.textContent='已断流 · 最近接收的原图（非实时） · '+new Date(s.last_received_ms).toLocaleString();}
  else{cam.hidden=true;cam.removeAttribute('src');state.textContent='还没有收到相机画面，正在自动重连…';}
 }catch{cam.hidden=true;cam.removeAttribute('src');state.textContent='本机预览服务已断开';}
 setTimeout(poll,1000);
}
poll();
</script></html>"""


def home(fast):
    return (PAGE.replace("OTHER_URL", "http://127.0.0.1:8765/raw" if fast else "http://127.0.0.1:8766/")
            .replace("OTHER_MODE", "标准" if fast else "高速")
            .replace("MODE", "高速" if fast else "标准")).encode("utf-8")

ROW_PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>实时画面</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0a1014;display:grid;place-items:center;min-height:100vh;min-height:100dvh;font:15px system-ui,"Microsoft YaHei",sans-serif;color:white}
main{position:relative;width:min(100%,133.333vh);width:min(100%,133.333dvh);aspect-ratio:4/3}
canvas{width:100%;height:100%;display:block}aside{position:absolute;bottom:2%;left:1.5%;max-width:97%;padding:.35em .65em;background:transparent;color:#6a9955;font-size:clamp(13.2px,1.92vmin,20.4px);line-height:1.4;font-variant-numeric:tabular-nums;text-shadow:0 1px 2px #101820,0 0 3px #101820}
aside span{display:block}aside span:empty{display:none}
</style>
<main><canvas id="view" width="640" height="480" aria-label="带数字框的实时画面"></canvas>
<aside><span id="status">正在连接</span><span id="measure"></span></aside></main>
<script>
const el=id=>document.getElementById(id), ctx=el('view').getContext('2d');
let last=-1,lastAt=0,fetchedArchive=false;
async function offline(){
 last=-1;
 if(!fetchedArchive){
   try{
     const r=await fetch('/last-row.jpg',{cache:'no-store',signal:AbortSignal.timeout(1800)});
     if(r.ok){const bmp=await createImageBitmap(await r.blob());ctx.drawImage(bmp,0,0);bmp.close();
       lastAt=Number(r.headers.get('X-Last-Received-Ms'));fetchedArchive=true;}
   }catch{}
 }
 el('status').textContent=lastAt?'断流 · 最后一帧':'等待画面';
 el('measure').textContent=lastAt?new Date(lastAt).toLocaleTimeString():'';
}
async function poll(){
 try{
   const r=await fetch('/row.jpg?after='+last,{cache:'no-store',signal:AbortSignal.timeout(4500)});
   if(!r.ok)throw Error();
   const m=JSON.parse(r.headers.get('X-Row-Meta'));
   const bmp=await createImageBitmap(await r.blob());ctx.drawImage(bmp,0,0);bmp.close();
   last=Number(r.headers.get('X-Row-Index'));lastAt=m.received_ms||Date.now();fetchedArchive=false;
   el('status').textContent=m.overflow?'超过四张':m.ambiguous?'行不明确':m.cards.length?'':'未见数字牌';
   let info='帧 '+m.seq+' · '+r.headers.get('X-Row-Fps')+' fps';
   if(m.valid_height<480)info+=' · 有效 '+m.valid_height+'/480 行 · 未发主控';
   el('measure').textContent=info;
 }catch{await offline();await new Promise(done=>setTimeout(done,350));}
 setTimeout(poll,0);
}
poll();
</script></html>""".encode("utf-8")


class Viewer(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def last_request(self,relay):
        from PIL import Image,ImageDraw
        with relay.ready:
            archived=relay.archived
        if archived is None:
            self.send_bytes(404,"text/plain; charset=utf-8","本次启动后尚未接收此通道的画面".encode())
            return
        stamp,jpeg=archived
        # Put the timestamp on the JPEG itself so saving/sharing it retains
        # the distinction between historical evidence and a current reading.
        with Image.open(BytesIO(jpeg)) as im:
            image=im.convert("RGB")
        draw=ImageDraw.Draw(image); label,zh=font(17)
        when=time.strftime("%Y-%m-%d %H:%M:%S %Z",time.localtime(stamp/1000))
        text=("最近接收的画面（非实时）  " if zh else "Last received frame (not live)  ")+when
        draw.rectangle((0,0,min(image.width,int(draw.textlength(text,font=label))+14),28),fill=(112,48,8))
        draw.text((6,14),text,font=label,fill="white",anchor="lm")
        out=BytesIO();image.save(out,format="JPEG",quality=88); data=out.getvalue()
        self.headers_for(200,"image/jpeg",len(data),(("X-Last-Received-Ms",str(stamp)),("X-Preview-Archive","1")))
        self.wfile.write(data)

    def headers_for(self, code, kind, size=None, extra=()):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        if size is not None:
            self.send_header("Content-Length", str(size))
        for key,val in extra:
            self.send_header(key,val)
        self.end_headers()

    def row_request(self, path, query):
        row = self.server.row
        row.demand()
        if path=="/row.json":
            with row.ready:
                live=row.live()
                meta=dict(row.frame[0]) if live else {"seq":None,"cards":[],"stable":False,"overflow":False,"ambiguous":False}
                meta.update(live=live,frames=row.seq,fps=row.fps())
            self.send_bytes(200,"application/json",json.dumps(meta).encode())
            return
        try:
            previous=int(parse_qs(query).get("after",["-1"])[0])
        except ValueError:
            self.send_error(400)
            return
        nxt=row.wait_frame(previous,STALE)
        if not nxt:
            self.send_bytes(503,"text/plain; charset=utf-8","等待板端识别画面".encode())
            return
        if path=="/row.jpg":
            index,(meta,jpeg)=nxt
            with row.ready: fps=row.fps()
            self.headers_for(200,"image/jpeg",len(jpeg),(
                ("X-Row-Meta",json.dumps(meta,separators=(",",":"))),("X-Row-Index",str(index)),("X-Row-Fps",str(fps))))
            self.wfile.write(jpeg)
            return
        self.headers_for(200,"multipart/x-mixed-replace; boundary=frame")
        while nxt:
            index,(meta,jpeg)=nxt
            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "+
                str(len(jpeg)).encode()+b"\r\nX-Row-Seq: "+str(meta['seq']).encode()+
                b"\r\nX-Valid-Height: "+str(meta.get('valid_height',480)).encode()+b"\r\n\r\n"+jpeg+b"\r\n")
            self.wfile.flush()
            row.demand()
            nxt=row.wait_frame(index,STALE)
        self.wfile.write(b"--frame--\r\n")

    def send_bytes(self, code, kind, body):
        self.headers_for(code, kind, len(body))
        self.wfile.write(body)

    def do_GET(self):
        port = self.server.server_port
        hosts = (f"localhost:{port}", f"127.0.0.1:{port}")
        if self.headers.get("Host","").lower() not in hosts + (("localhost","127.0.0.1") if port == 80 else ()):
            self.send_error(403)
            return
        self.connection.settimeout(5)
        url = urlsplit(self.path)
        path = url.path
        relay = self.server.relay
        try:
            if path in ("/","/status.json","/snapshot.jpg","/stream.mjpg"):
                relay.demand()
            if not relay.fast and path in ("/","/row"):
                self.server.row.demand()
                self.send_bytes(200,"text/html; charset=utf-8",ROW_PAGE)
            elif path=="/last.jpg" or (not relay.fast and path=="/last-row.jpg"):
                self.last_request(relay if path=="/last.jpg" else self.server.row)
            elif not relay.fast and path in ("/row.json","/row.jpg","/row.mjpg"):
                self.row_request(path,url.query)
            elif path == "/" or path=="/raw":
                self.send_bytes(200, "text/html; charset=utf-8", home(relay.fast))
            elif path in ("/status.json","/health.json"):
                with relay.ready:
                    status = dict(live=relay.live(), frames=relay.seq, fps=relay.fps(), fast=relay.fast, preview_version=2,
                                  last_received_ms=relay.archived[0] if relay.archived else None)
                if hasattr(self.server.row,"trace"):
                    row=self.server.row
                    status.update(transport=getattr(row,"transport","wifi"),
                                  trace_index=row.trace.cursor,trace_missing=row.trace.missing,
                                  recording=bool(row.recorder and row.recorder.active),
                                  recorder_drops=row.recorder.drops if row.recorder else 0)
                self.send_bytes(200, "application/json", json.dumps(status).encode())
            elif path == "/snapshot.jpg" or path == "/stream.mjpg":
                first = relay.wait_frame(-1, 3)
                if not first:
                    self.send_bytes(503, "text/plain; charset=utf-8", "等待新的摄像头画面".encode())
                    return
                seq, jpeg = first
                if path == "/snapshot.jpg":
                    self.send_bytes(200, "image/jpeg", jpeg)
                    return
                self.headers_for(200, "multipart/x-mixed-replace; boundary=frame")
                while True:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                     str(len(jpeg)).encode()+b"\r\n\r\n"+jpeg+b"\r\n")
                    self.wfile.flush()
                    relay.demand()
                    nxt = relay.wait_frame(seq, STALE)
                    if not nxt:
                        self.wfile.write(b"--frame--\r\n")
                        break
                    seq, jpeg = nxt
            else:
                self.send_error(404)
        except (OSError, socket.timeout):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int)
    parser.add_argument("--fast", action="store_true", help="activate high-rate relay on viewer demand")
    args = parser.parse_args()
    if args.port is None:
        args.port = 8766 if args.fast else 8765
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    if Path.cwd() != ROOT:
        parser.error(f"start from {ROOT}")
    relay = Relay(ssh_command(args.fast), args.fast)
    row = None if args.fast else Relay(ssh_command(row=True), row=True)
    if row: font(17)  # Diagnose missing host-side Pillow before starting SSH.
    with ThreadingHTTPServer(("127.0.0.1", args.port), Viewer) as server:
        server.relay,server.row = relay,row
        workers=[(r,threading.Thread(target=r.run,daemon=True)) for r in (relay,row) if r]
        for _,worker in workers: worker.start()
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            for r,_ in workers: r.stop()
            for _,worker in workers: worker.join(timeout=5)


if __name__ == "__main__":
    main()
