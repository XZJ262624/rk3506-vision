"""Extract actual wireless frames in capture order, without interpolating missing frames."""
import argparse
import csv
import json
import struct
from pathlib import Path

import cv2
from trip_recorder import checked


def extract(folder, start, end, target, by_camera=False):
    folder = checked(folder)
    with (folder / 'vision.csv').open(encoding='utf8') as stream:
        events = {int(r['uart_seq']): r for r in csv.DictReader(stream)
                  if start <= int(r['uart_seq']) <= end}
    wanted = {(int(r['frame_id']), int(r['frame_ms'])): seq for seq, r in events.items()}
    with (folder / 'frames.jsonl').open(encoding='utf8') as stream:
        index = {r['video_index']: (r['seq'], r['frame_ms']) for r in map(json.loads, stream)}
    if by_camera:
        wanted = {key: key[0] for key in index.values() if start <= key[0] <= end}
    clip = cv2.VideoCapture(str(folder / 'camera.mp4'))
    rows = []
    for i in range(max(index)+1):
        ok, bgr = clip.read()
        if not ok:
            raise ValueError('short or invalid clip')
        if i in index and index[i] in wanted:
            seq = wanted[index[i]]
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            if gray.shape != (240, 320):
                raise ValueError('expected 320x240 wireless recording')
            rows.append((index[i][1], seq, gray))
    clip.release()
    if not rows or len(rows) != (len(wanted) if by_camera else end-start+1):
        raise ValueError('missing aligned frames')
    with checked(target).open('xb') as out:
        for stamp, seq, image in sorted(rows):
            out.write(struct.pack('<II', seq, stamp))
            out.write(image.tobytes())
    print(len(rows), 'images')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('first', type=int)
    p.add_argument('last', type=int)
    p.add_argument('output', type=Path)
    p.add_argument('--camera', action='store_true', help='select available camera frame IDs, allowing gaps')
    a = p.parse_args()
    extract(a.folder, a.first, a.last, a.output, a.camera)
