"""tools/skate3/prepare-park-pieces.py helpers on synthetic data (no disc, no game): stdlib unittest."""
import importlib.util
import os
import struct
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ppp', HERE.parent / 'tools' / 'skate3' / 'prepare-park-pieces.py')
ppp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ppp)


def segment(a, b, c, d):
    """A 120-byte native segment: big-endian f32 words, A/B/C/D at words 0/4/8/12."""
    w = [0.0] * 30
    for o, v in zip((0, 4, 8, 12), (a, b, c, d)):
        w[o:o + 3] = v
    return struct.pack('>30f', *w).hex()


class ParkPieces(unittest.TestCase):
    def test_frame_is_a_rotation(self):
        # Skate 3 up (y) -> GTA up (z); its -Z (the way a piece extends) -> GTA +y; x kept: det +1, no mirroring
        self.assertEqual(ppp.to_gta((0, 1, 0)), (0, 0, 1))
        self.assertEqual(ppp.to_gta((0, 0, -1)), (0, 1, 0))
        m = [ppp.to_gta(e) for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
        det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
               + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
        self.assertEqual(det, 1)

    def test_spline_segments(self):
        # the steep kicker's first segment [static]: (0,0,-3) curving up to (0,1.5,-6)
        p = ppp.spline_points(segment((0, -3, 6), (0, 4.5, -9), (0, 0, 0), (0, 0, -3)))
        self.assertEqual(len(p), ppp.SAMPLES + 1)
        self.assertEqual(p[0], (0, 0, -3))
        self.assertTrue(all(abs(x - y) < 1e-6 for x, y in zip(p[-1], (0, 1.5, -6))))
        # a straight segment keeps its two ends
        q = ppp.spline_points(segment((0, 0, 0), (0, 0, 0), (6, 0, 0), (0, 1.5, -6)))
        self.assertEqual(q, [(0, 1.5, -6), (6, 1.5, -6)])

    def test_tri_dist(self):
        t = ((0, 0, 0), (1, 0, 0), (0, 1, 0))
        self.assertAlmostEqual(ppp.tri_dist((0.2, 0.2, 0.5), t), 0.5)
        self.assertAlmostEqual(ppp.tri_dist((2, 0, 0), t), 1.0)

    def test_strip_bound(self):
        sys_size = 0x200
        f = bytearray(struct.pack('<4I', 0x38435352, 0x1FB1, sys_size | 0xB, 0x1) + bytes(sys_size))
        struct.pack_into('<QQ', f, 16 + 0xC8, 0x50000100, 0x50000180)
        f[16 + 0x110] = 6  # a composite bound at 0x100
        out = ppp.strip_bound(bytes(f))
        self.assertEqual(struct.unpack_from('<QQ', out, 16 + 0xC8), (0, 0))
        self.assertEqual(out[:16 + 0xC8], bytes(f[:16 + 0xC8]))
        f[16 + 0x110] = 5  # not a composite: refused, never a blind write
        with self.assertRaises(SystemExit):
            ppp.strip_bound(bytes(f))

    def test_rail_profile(self):
        # a 1 m box (deck at z 1): an edge along its top is a lip, open on the side away from the deck; a bar alone
        # in the air is a rail
        box = [((0, 0, 1), (1, 0, 1), (1, 1, 1)), ((0, 0, 1), (1, 1, 1), (0, 1, 1))]
        self.assertEqual(ppp.rail_profile([(0, 0, 1), (1, 0, 1)], box), (1, 2))  # deck on the left (+y): right drops
        self.assertEqual(ppp.rail_profile([(1, 0, 1), (0, 0, 1)], box), (1, 1))  # travel reversed: left drops
        self.assertEqual(ppp.rail_profile([(0, 3, 1), (1, 3, 1)], box), (0, 3))
        self.assertEqual(ppp.rail_profile([(0, 0.5, 1), (1, 0.5, 1)], box), (1, 3))  # inside a surface

    def test_box_uv_and_looks(self):
        self.assertEqual(ppp.box_uv((2, 4, 6), (0, 0, 1), 2.0), (1, 2))  # a top: x, y
        self.assertEqual(ppp.box_uv((2, 4, 6), (1, 0, 0), 2.0), (2, 3))  # a side facing x: y, z
        self.assertEqual(ppp.look_of('obj_rail_fence_metalredscraped_01_dt_d_0x1'), 'metal')
        self.assertEqual(ppp.look_of('sur_Wood_SP_SKMasonite_01_d'), 'wood')
        self.assertEqual(ppp.look_of('sur_concrete_sp_dt_rawconcrete_01_d'), 'concrete')
        self.assertEqual(ppp.look_of(None), 'concrete')
        self.assertTrue(set(ppp.LOOKS) >= {l for _, l in ppp.MATERIAL_LOOK} | {'concrete'})

    def test_donor_covers(self):
        # the kicker's corners in the launch frame's sphere [static: 2026-12-15]: farthest 7.38 m of r 8.155
        corners = [(x, y, z) for x in (-3, 3) for y in (-1.5, 1.5) for z in (0, 1.5)]
        m = ppp.covered(corners, (0.100, 0.028, 6.530, 8.155))
        self.assertAlmostEqual(m, 8.155 - ((3.1 ** 2 + 1.528 ** 2 + 6.53 ** 2) ** 0.5), places=6)
        self.assertLess(ppp.covered([(-12, -6, 0), (12, 6, 6)], (0, 0, 0, 8)), 0)

    def test_pieces_table(self):
        ids = [p[0] for p in ppp.PIECES]
        self.assertEqual(len(ids), len(set(ids)))
        donors = [p[7] for p in ppp.PIECES if p[7]]
        self.assertEqual(len(donors), len(set(donors)), 'one piece per donor')
        self.assertLessEqual(set(ppp.DONORS), set(ids))
        for p in ppp.PIECES:
            self.assertIn(p[5], ppp.CATEGORIES)
            self.assertIn(p[3], ('ramp', 'ledge', 'rail'))
            self.assertTrue(p[6].startswith('vise_s3_') and p[0].startswith('s3_'))
            self.assertTrue(p[7] is None or (p[8].endswith('/' + p[7] + '.zdr') and len(p[9]) == 4), p[0])
        for c in ppp.CATEGORIES:  # src/skate_data.hpp kMaxPerCategory, with the 9 ss_24 pieces (6 park, 3 rails)
            self.assertLessEqual(sum(p[5] == c for p in ppp.PIECES) + {'park': 6, 'rails': 3}.get(c, 0), 12, c)


@unittest.skipUnless(os.environ.get('VISE_SKATE_PARKASSETS') and os.environ.get('VISE_SKATE_DONOR'),
                     'needs the disc (VISE_SKATE_PARKASSETS), the donor tree (VISE_SKATE_DONOR), VICERPF and GAME')
class EveryPieceBuilds(unittest.TestCase):
    """Runs prepare-park-pieces.py on the user's own disc and game, into a temporary folder: route donor builds every
    piece that has a donor (and skips only the ones that have none), route addon builds every shortlisted piece; each
    with collision, its drawable written and the donor's bound cleared."""

    def run_route(self, route):
        import json
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as out:
            r = subprocess.run([sys.executable, '-I', '-B', str(HERE.parent / 'tools/skate3/prepare-park-pieces.py'),
                                '--parkassets', os.environ['VISE_SKATE_PARKASSETS'], '--vicerpf', os.environ['VICERPF'],
                                '--game', os.environ['GAME'], '--out', out, '--donor-tree', os.environ['VISE_SKATE_DONOR'],
                                '--route', route], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
            js = json.loads((Path(out) / 'park_pieces.json').read_text(encoding='utf-8'))
            for p in js['pieces']:
                self.assertTrue(p['tris'] and p['render']['triangles'], p['id'])
                data = (Path(out) / p['files'][0]).read_bytes()
                self.assertEqual(data[:4], b'RSC8', p['id'])
                self.assertEqual(struct.unpack_from('<Q', data, 16 + 0xC8)[0], 0, f'{p["id"]}: donor bound left in')
            return js, r.stdout

    def test_donor_route(self):
        js, log = self.run_route('donor')
        self.assertEqual([p['id'] for p in js['pieces']], [p[0] for p in ppp.PIECES if p[7]], log[-3000:])
        self.assertEqual([s['id'] for s in js['skipped']], [p[0] for p in ppp.PIECES if not p[7]])
        self.assertTrue(all('no zero-placement donor' in s['why'] for s in js['skipped']), js['skipped'])
        self.assertGreaterEqual(log.count('texture slots from'), len(js['pieces']), log[-2000:])

    def test_addon_route(self):
        js, log = self.run_route('addon')
        self.assertEqual(js['skipped'], [], log[-3000:])
        self.assertEqual([p['id'] for p in js['pieces']], [p[0] for p in ppp.PIECES])

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    unittest.main()
