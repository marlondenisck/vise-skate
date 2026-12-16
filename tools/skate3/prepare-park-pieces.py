# vise-skate, 2026-12-15 (tools/skate3/: Apache-2.0, runtime/LICENSE): Skate 3 Create-a-Park pieces -> GTA VI models +
# park editor rows.
"""Ports Skate 3 park pieces from the user's own disc (data/content/parkassets.big) for vise-skate's park editor.

    python -I tools/skate3/prepare-park-pieces.py --parkassets <disc>/data/content/parkassets.big
        --vicerpf <vicerpf.exe> --game <GTA VI dump> --out <generated>/skate3 [--donor-tree <donor>]

Per piece (PIECES): the model .rx2 is read from the BIG (donor tools/owned_game/big.py), its render mesh (donor
tools/vendor/utt/mdl_parser), ClusteredMesh collision and grind splines (donor university retail_collision_mesh /
retail_grind_splines) decoded, all run in place from the pinned donor tree (upstreams.lock.json: never copied).
Frame: Skate 3 is metres, Y up, the piece extends along -Z from a corner; GTA is Z up. (x, y, z) -> (x, -z, y), a
proper rotation (no mirroring), then the origin moves to the collision footprint centre (x, y); z stays (Skate 3's
origin height is the piece's ground).
Writes to --out: park_pieces.json (rows for vise-skate-gen ramp-models: collision triangles, rail polylines from the
splines) and per piece, with VISE's stream-prop writers (vendored, MIT):
  --route donor (default; VISE_SKATE_PARK_ROUTE): donor/<prop>.zdr, the render mesh in a zero-placement prop's
      drawable that vise-vfs serves in its place (as the ss_24 pieces), one flat colour from a donor texture spot;
  --route addon: addon/<model>.zdr + .ztyp, a model of its own: the mesh in stream-prop's camera drawable (each Skate 3
      material one swatch of its colour chart) and that camera's archetype renamed, with the piece's own bounds.
Skate 3's own textures: later. Output is the user's own game data: never commit or share it.
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'vise_stream_prop'))
import drawable_write  # noqa: E402  (vendored, MIT: tools/skate3/vise_stream_prop/LICENSE)
import map_types  # noqa: E402
import stream_prop as sp  # noqa: E402
from mesh import Mesh  # noqa: E402

# id, menu text, Skate 3 piece (recipe name), kind, GTA material (1 concrete, 55 metal), add-on model name, donor prop
# (route donor) and its drawable entry. Donor: zero placements (vicerpf refs), txd 0, flags 0x01000000, its sphere
# covering the piece (2026-12-15-skate3-park-piece.md).
PIECES = [
    ('s3_steepramp_md', 'Steep kicker', 'ag_steepramp_md_Downtown', 'ramp', 1, 'vise_s3_steepramp_md',
     'prefab_am_vertical_launch_frame_01', 'levels.rpf/levels/americas/props/vehicles_static/am_boats.rpf/prefab_am_vertical_launch_frame_01.zdr'),
]
# route donor: one spot of a donor shader's textures for the whole piece: shader 4 of the launch frame, a flat
# 234 grey band (v 0.45-0.57) [static: textures/ in the 2026-12-15 analysis folder; not seen in game]
DONOR_SPOT = (4, (0.5, 0.51))
# route addon: stream_prop's default donor (seen in game by its author; its archetype file carried the 2026-12-15 add-on
# probe), each Skate 3 material one swatch of its colour chart
PROPS = 'levels.rpf/levels/americas/props/electronics'
DONOR_DR = f'{PROPS}/am_electronics.rpf/{sp.DEFAULT_MODEL}.zdr'
DONOR_TYP = f'{PROPS}/am_electronics_metadata.rpf/am_electronics'
SWATCH = {'painted': (1, 1), '': (0, 0)}  # material name part -> colour chart (column, row): mid grey, light grey
LOD_DIST = 150.0  # archetype lodDist (m) [guess: GTA's own ramp props sit around 100-150]
SAMPLES = 8  # points per curved spline segment (a straight one keeps its two ends)


def to_gta(p):
    return (p[0], -p[2], p[1])


def big_entries(path):
    from tools.owned_game.big import BigArchive
    big = BigArchive(path)
    return big, {e.path.replace('\\', '/').lower(): e for e in big.entries}


def piece_rx2(big, entries, name):
    """The piece's model .rx2: recipe <mod n=name> -> <lod arenaid> -> <arenaid>.rx2."""
    xml = next(e for p, e in entries.items() if p.startswith('data/content/recipe/static/static_db_') and p.endswith('.xml'))
    root = ET.fromstring(big.read(xml))
    mod = next((m for m in root.iter('mod') if m.get('n') == name), None)
    if mod is None or mod.find('lod') is None:
        raise SystemExit(f'{name}: not in the park recipe')
    arena = mod.find('lod').get('arenaid').lower()
    hit = [e for p, e in entries.items() if p.endswith('/' + arena + '.rx2')]
    if len(hit) != 1:
        raise SystemExit(f'{name}: model {arena}.rx2 found {len(hit)} times in parkassets.big')
    return big.read(hit[0]), hit[0].path


def spline_points(payload_hex):
    """One native segment (120 bytes): big-endian f32 words, cubic A t^3 + B t^2 + C t + D at words 0 / 4 / 8 / 12."""
    w = struct.unpack('>30f', bytes.fromhex(payload_hex))
    a, b, c, d = (w[o:o + 3] for o in (0, 4, 8, 12))
    n = 1 if all(abs(x) < 1e-6 for x in a + b) else SAMPLES  # straight: its two ends
    return [tuple(((a[k] * t + b[k]) * t + c[k]) * t + d[k] for k in range(3)) for t in (i / n for i in range(n + 1))]


def tri_dist(p, t):
    """Distance from p to triangle t (closest point by projection, else to the edges)."""
    a, b, c = t
    sub = lambda u, v: tuple(u[k] - v[k] for k in range(3))
    dot = lambda u, v: sum(u[k] * v[k] for k in range(3))
    crs = lambda u, v: (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    n = crs(sub(b, a), sub(c, a))
    nn = dot(n, n)
    if nn > 1e-12:
        d = dot(sub(p, a), n) / nn
        q = tuple(p[k] - d * n[k] for k in range(3))
        s = [dot(n, crs(sub(v1, v0), sub(q, v0))) for v0, v1 in ((a, b), (b, c), (c, a))]
        if all(x >= 0 for x in s) or all(x <= 0 for x in s):
            return abs(d) * math.sqrt(nn)

    def seg(u, v):
        uv = sub(v, u)
        t = max(0.0, min(1.0, dot(sub(p, u), uv) / (dot(uv, uv) or 1.0)))
        return math.dist(p, tuple(u[k] + t * uv[k] for k in range(3)))
    return min(seg(a, b), seg(b, c), seg(c, a))


def game_entry(vicerpf, game, entry):
    """An entry's decoded body and its virtual (system) size."""
    arch, name = entry.rsplit('/', 1)
    body = subprocess.run([vicerpf, 'cat', f'{game}/{entry}'], check=True, capture_output=True).stdout
    ls = subprocess.run([vicerpf, 'ls', '-l', '--json', f'{game}/{arch}'], check=True, capture_output=True, text=True).stdout
    row = next((r for r in map(json.loads, filter(str.strip, ls.splitlines())) if r.get('path', '').endswith('/' + name)), None)
    if row is None:
        raise SystemExit(f'{entry}: not in {arch}')
    if len(body) == row['size'] + 16 and not any(body[:16]):
        body = body[16:]
    if len(body) != row['size'] or row['virtual'] % 16:
        raise SystemExit(f'{entry}: {len(body)} bytes, expected {row["size"]}: a different build?')
    return body, row['virtual']


def strip_bound(f):
    """The donor prop's own GTA collision (a composite bound at drawable +0xC8, its companion list at +0xD0) would
    stand invisibly in the piece: clear both pointers, as GTA's map drawables (the ss_24 pieces, also the add-on probe's
    drawable) have them. [static: 2026-12-15-skate3-park-piece.md]"""
    f = bytearray(f)
    sys_size = struct.unpack_from('<I', f, 8)[0] & 0x7FFFFFF0
    bound = struct.unpack_from('<Q', f, 16 + 0xC8)[0]
    if bound:
        o = bound - 0x50000000
        if not (0 <= o < sys_size - 0x14) or f[16 + o + 0x10] != 6:  # zbn.rs T_COMPOSITE
            raise SystemExit(f'drawable +0xC8 = {bound:#x} is not a composite bound: unknown donor layout')
        struct.pack_into('<QQ', f, 16 + 0xC8, 0, 0)
    return bytes(f)


def archetype(typ, model, lo, hi):
    """The donor archetype renamed `model` (map_types.make) with the piece's own box, sphere and LOD distance."""
    m = map_types.Meta(map_types.make(typ, sp.DEFAULT_MODEL, model))
    _, ptrs = map_types._archetypes(m)
    at = m.where(ptrs[0])
    f = lambda n: at + m.field('CBaseArchetypeDef', n)
    centre = [(lo[k] + hi[k]) / 2 for k in range(3)]
    struct.pack_into('<3f', m.s, f('bbMin'), *lo)
    struct.pack_into('<3f', m.s, f('bbMax'), *hi)
    struct.pack_into('<3f', m.s, f('bsCentre'), *centre)
    struct.pack_into('<f', m.s, f('bsRadius'), math.dist(lo, hi) / 2)
    struct.pack_into('<f', m.s, f('lodDist'), LOD_DIST)
    return map_types.resource(bytes(m.s), *sp.DEFAULT_TYP_FLAGS)


def port(piece, big, entries, donor, a, log):
    pid, disp, name, kind, mat, model, dprop, dentry = piece
    import retail_collision_mesh as rcm
    import retail_grind_splines as rgs
    from mdl_parser import parse_rx2
    raw, src = piece_rx2(big, entries, name)
    coll = [t for m in rcm.decode_rx2_clustered_meshes(raw) for t in m.triangles]
    if not coll:
        raise SystemExit(f'{name}: no collision triangles')
    tris = [[to_gta(t.a), to_gta(t.b), to_gta(t.c)] for t in coll]
    lo = [min(v[k] for t in tris for v in t) for k in range(3)]
    hi = [max(v[k] for t in tris for v in t) for k in range(3)]
    off = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0)
    mv = lambda v: tuple(round(v[k] - off[k], 4) + 0.0 for k in range(3))
    tris = [[mv(v) for v in t] for t in tris]
    log(f'{pid}: {name} ({src}, {len(raw)} bytes): {len(tris)} collision triangles, GTA box '
        f'{[round(x - o, 3) for x, o in zip(lo, off)]}..{[round(x - o, 3) for x, o in zip(hi, off)]}')

    rails, worst = [], 0.0
    for s in rgs.decode_grind_splines(raw):
        pts = []
        for seg in s['native_segment_payloads']:
            q = [mv(to_gta(p)) for p in spline_points(seg)]
            pts += q[1:] if pts and math.dist(pts[-1], q[0]) < 1e-3 else q
        worst = max([worst] + [min(tri_dist(p, t) for t in tris) for p in pts])
        rails.append({'id': s['spline_id'], 'closed': bool(s['closed']), 'points': pts})
    log(f'    {len(rails)} grind splines -> polylines ({sum(len(r["points"]) for r in rails)} points); farthest point from '
        f'the collision {worst:.4f} m')

    parsed = parse_rx2(raw, source_path=Path(src), strict=False)
    mesh, looks = Mesh(), []
    for m in parsed.meshes:
        c, r = next(v for k, v in SWATCH.items() if k in (m.material_name or '').lower())
        uv = ((c + 0.5) / sp.PALETTE_SIDE, (r + 0.5) / sp.PALETTE_SIDE) if a.route == 'addon' else DONOR_SPOT[1]
        looks.append(f'{m.material_name} -> ' + (f'swatch {c},{r}' if a.route == 'addon' else f'spot {uv}'))
        base = len(mesh.pos)
        nrm = m.normals if m.normals is not None else [(0.0, 1.0, 0.0)] * len(m.vertices)
        for p, n in zip(m.vertices, nrm):
            mesh.vert(mv(to_gta([float(x) for x in p])), to_gta([float(x) for x in n]), uv)
        mesh.tris += [tuple(base + int(i) for i in f) for f in m.faces]  # the frame change is a rotation: winding kept
    mlo, mhi = mesh.bounds()
    log(f'    render: {len(parsed.meshes)} meshes ({"; ".join(looks)}), {len(mesh.pos)} vertices, {len(mesh.tris)} '
        f'triangles, box {[round(x, 3) for x in mlo]}..{[round(x, 3) for x in mhi]}')

    if a.route == 'donor':  # the piece's drawable stands in for a zero-placement prop (vise_skate/ss24, as ss_24's)
        dr, dr_virt = game_entry(a.vicerpf, a.game, dentry)
        zdr = strip_bound(drawable_write.transplant(dr, dr_virt | 0xB, (len(dr) - dr_virt) | 0x1, [[(DONOR_SPOT[0], mesh)]],
                                                    DONOR_SPOT[0], None))
        files, game_name = {f'{dprop}.zdr': zdr}, dprop
        log(f'    donor override {dprop}.zdr: {len(zdr)} bytes (from {len(dr)}; shader {DONOR_SPOT[0]})')
    else:  # an add-on model of its own: archetype with the piece's bounds (mods/stream/addon)
        (dr, dr_virt), typ = donor
        body = sp.body_shader(dr, dr_virt)
        zdr = drawable_write.transplant(dr, dr_virt | 0xB, (len(dr) - dr_virt) | 0x1, [[(body, mesh)]], body, None)
        zdr = strip_bound(drawable_write.share_textures(zdr, sp.PALETTE_SHADER, body,
                                                        [drawable_write.DIFFUSE_TEX, drawable_write.SPECULAR_TEX]))
        blo = [min(x, y) for x, y in zip(mlo, [min(v[k] for t in tris for v in t) for k in range(3)])]
        bhi = [max(x, y) for x, y in zip(mhi, [max(v[k] for t in tris for v in t) for k in range(3)])]
        ztyp = archetype(typ, model, blo, bhi)
        files, game_name = {f'{model}.zdr': zdr, f'{model}.ztyp': ztyp}, model
        log(f'    add-on model {model} (mm3_64 0x{map_types.mm3_64(model):016X}): {model}.zdr {len(zdr)} bytes (body shader '
            f'{body}, chart of shader {sp.PALETTE_SHADER}), {model}.ztyp {len(ztyp)} bytes (box {[round(x, 3) for x in blo]}'
            f'..{[round(x, 3) for x in bhi]}, r {math.dist(blo, bhi) / 2:.3f}, lodDist {LOD_DIST:g})')
    d = a.out / a.route
    d.mkdir(parents=True, exist_ok=True)
    for n, data in files.items():
        (d / n).write_bytes(data)
    return {'id': pid, 'display': disp, 'category': 'skate3', 'skate3_name': name, 'source': src, 'kind': kind,
            'material': mat, 'route': a.route, 'name': game_name, 'files': [f'{a.route}/{n}' for n in files],
            'tris': tris, 'rails': rails, 'render': {'vertices': len(mesh.pos), 'triangles': len(mesh.tris)}}


def main():
    sys.path.insert(0, str(HERE))
    from _common import DONOR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parkassets', type=Path, required=True)
    ap.add_argument('--vicerpf', required=True)
    ap.add_argument('--game', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--donor-tree', type=Path, default=DONOR)
    ap.add_argument('--route', choices=('donor', 'addon'), default=os.environ.get('VISE_SKATE_PARK_ROUTE') or 'donor',
                    help='donor: override a zero-placement prop (proven by ss_24); addon: a model of its own (unproven)')
    a = ap.parse_args()
    d = a.donor_tree.resolve()
    sys.path[:0] = [str(d), str(d / 'tools/vendor/utt'), str(d / 'tools/vendor/university/tools/vanilla_map_extraction/tools')]
    sys.dont_write_bytecode = True
    a.out.mkdir(parents=True, exist_ok=True)
    # nothing left from another run: a failure below leaves no park_pieces.json naming files that are gone
    for old in [a.out / 'park_pieces.json', *(a.out / 'addon').glob('*.*'), *(a.out / 'donor').glob('*.*')]:
        old.unlink(missing_ok=True)
    donor = (game_entry(a.vicerpf, a.game, DONOR_DR), game_entry(a.vicerpf, a.game, DONOR_TYP)[0]) if a.route == 'addon' else None
    big, entries = big_entries(a.parkassets)
    rows = [port(p, big, entries, donor, a, print) for p in PIECES]
    (a.out / 'park_pieces.json').write_text(json.dumps({'version': 1, 'pieces': rows}, indent=1), encoding='utf-8')
    print(f'park_pieces.json: {len(rows)} pieces -> {a.out}')


if __name__ == '__main__':
    main()
