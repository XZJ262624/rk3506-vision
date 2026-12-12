"""Offline tests for matching labels to images. No SSH, camera or network."""
import io
import json
import struct
import time
import unittest
from types import SimpleNamespace
from PIL import Image
import preview as p


def make_packet(seq=9,cards=None,*,size=(640,480),extra=None):
    m={"seq":seq,"cards":[[40,100,50,70,7],[130,104,50,68,-1],[210,100,49,65,7]] if cards is None else cards,
       "stable":False,"ambiguous":False,"overflow":False}
    if extra:m.update(extra)
    js=json.dumps(m).encode()
    sink=io.BytesIO()
    Image.new("RGB",size,(50,40,35)).save(sink,"JPEG")
    dat=struct.pack("!I",len(js))+js+sink.getvalue()
    return m,struct.pack("!I",len(dat))+dat


def viewer(row):
    v=object.__new__(p.Viewer)
    v.server=SimpleNamespace(row=row)
    v.wfile=io.BytesIO()
    def headers(code,kind,size=None,extra=()):
        v.last=(code,kind,size,dict(extra))
    v.headers_for=headers
    return v


class RowPreviewTest(unittest.TestCase):
    def test_verified_crop_keeps_coordinates_and_marks_only_missing_area(self):
        m,wire=make_packet(size=(640,248),extra={"valid_height":248})
        actual,jpeg=p.get_row(io.BytesIO(wire))
        self.assertEqual(actual,m)
        with Image.open(io.BytesIO(jpeg)) as image:
            self.assertEqual(image.size,(640,480))
            # Camera background has the same position/color even directly
            # above the boundary, apart from normal JPEG color rounding.
            for pos in ((5,10),(200,229),(300,246)):
                self.assertLess(max(abs(a-b) for a,b in zip(image.getpixel(pos),(50,40,35))),18)
            r,g,_=image.getpixel((41,132));self.assertGreater(g,r+65)
            r,g,b=image.getpixel((400,249));self.assertGreater(r,b+60)
            # A horizontal scan wholly below the valid area crosses hatching.
            scan=[image.getpixel((x,355))[0] for x in range(300,400)]
            self.assertGreater(max(scan)-min(scan),35)
        row=p.Relay([],row=True);row.frame=actual,jpeg;row.stamp=time.monotonic();row.seq=1
        v=viewer(row);v.row_request('/row.json','')
        self.assertEqual(json.loads(v.wfile.getvalue())['valid_height'],248)
        v=viewer(row);v.row_request('/row.jpg','')
        self.assertEqual(json.loads(v.last[3]['X-Row-Meta'])['valid_height'],248)
        self.assertIn('未发主控'.encode(),p.ROW_PAGE)

    def test_verified_height_limits_mismatch_and_boxes(self):
        for height in (8,31,440,479,480):
            m,wire=make_packet(cards=[[600,height-8,40,8,8]],size=(640,height),extra={"valid_height":height})
            self.assertEqual(p.get_row(io.BytesIO(wire))[0],m)
        for height,size,cards in ((0,(640,480),[]),(7,(640,7),[]),(481,(640,481),[]),
                                   (True,(640,480),[]),("240",(640,240),[]),
                                   (None,(640,480),[]),(248,(640,480),[]),(248,(639,248),[]),
                                   (248,(640,247),[]),(480,(640,248),[]),
                                   (248,(640,248),[[40,245,30,4,7]])):
            with self.subTest(height=height,size=size,cards=cards):
                _,wire=make_packet(cards=cards,size=size,extra={"valid_height":height})
                with self.assertRaises(ValueError):p.get_row(io.BytesIO(wire))
        # A smaller JPEG sent with the legacy metadata is never stretched.
        _,wire=make_packet(size=(640,248),cards=[])
        with self.assertRaises(ValueError):p.get_row(io.BytesIO(wire))

    def test_pair_and_box(self):
        meta,wire=make_packet()
        actual,jpeg=p.get_row(io.BytesIO(wire))
        self.assertEqual(actual,meta)
        with Image.open(io.BytesIO(jpeg)) as image:
            self.assertEqual(image.size,(640,480))
            # The left and right cards retain their repeated 7, and the middle
            # card has a visibly different border on the same source JPEG.
            r,g,_=image.getpixel((41,132))
            self.assertGreater(g,r+65)
            r,g,b=image.getpixel((130,132))
            self.assertGreater(r,b+70)

    def test_rejects_malformed(self):
        for cards in ([[20,5,0,10,1]], [[620,10,30,10,1]], [[0,0,20,30,12]],
                      [[120,2,20,30,2],[20,2,20,30,2]],
                      [[10*k,20,9,15,0] for k in range(5)]):
            with self.subTest(cards=cards):
                _,wire=make_packet(cards=cards)
                with self.assertRaises(ValueError): p.get_row(io.BytesIO(wire))
        _,wire=make_packet()
        with self.assertRaises(EOFError): p.get_row(io.BytesIO(wire[:-1]))
        with self.assertRaises(ValueError): p.get_row(io.BytesIO(struct.pack('!I',2**30)))

    def test_snapshot_metadata_and_stale_clear(self):
        m,wire=make_packet(seq=123)
        row=p.Relay([],row=True)
        row.frame=p.get_row(io.BytesIO(wire));row.stamp=time.monotonic();row.seq=4
        v=viewer(row);v.row_request('/row.jpg','after=3')
        self.assertEqual(v.last[0],200)
        self.assertEqual(json.loads(v.last[3]['X-Row-Meta']),m)
        self.assertEqual(v.wfile.getvalue(),row.frame[1])
        row.stamp-=p.STALE+1
        v=viewer(row);v.row_request('/row.json','')
        state=json.loads(v.wfile.getvalue())
        self.assertFalse(state['live']);self.assertIsNone(state['seq']);self.assertEqual(state['cards'],[])
        self.assertFalse(state['stable']);self.assertTrue(row.wanted())

    def test_last_received_is_separate_and_timestamped(self):
        row=p.Relay([],row=True)
        v=viewer(row);v.last_request(row)
        self.assertEqual(v.last[0],404)
        _,packet=make_packet()
        _,jpeg=p.get_row(io.BytesIO(packet))
        row.archived=(1777777777000,jpeg)
        self.assertFalse(row.live())
        v=viewer(row);v.last_request(row)
        self.assertEqual(v.last[0],200)
        self.assertEqual(v.last[3]["X-Last-Received-Ms"],"1777777777000")
        self.assertEqual(v.last[3]["X-Preview-Archive"],"1")
        self.assertNotIn("X-Row-Meta",v.last[3])
        with Image.open(io.BytesIO(v.wfile.getvalue())) as im:
            self.assertEqual(im.size,(640,480))
        v=viewer(row);v.row_request('/row.json','')
        state=json.loads(v.wfile.getvalue())
        self.assertFalse(state["live"]);self.assertEqual(state["cards"],[])
        self.assertIsNone(state["seq"])


if __name__=="__main__":
    unittest.main()
