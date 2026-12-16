"""tools/skate3/prepare-park-pieces.py helpers on synthetic data (no disc, no game): stdlib unittest."""
import importlib.util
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


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    unittest.main()
