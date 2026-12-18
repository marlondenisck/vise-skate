# vise-skate, 2026-12-15 (tools/skate3/: Apache-2.0, runtime/LICENSE): Skate 3 Create-a-Park pieces -> GTA VI models +
# park editor rows.
"""Ports Skate 3 park pieces from the user's own disc (data/content/parkassets.big) for vise-skate's park editor.

    python -I tools/skate3/prepare-park-pieces.py --parkassets <disc>/data/content/parkassets.big
        --vicerpf <vicerpf.exe> --game <GTA VI dump> --out <generated>/skate3 [--donor-tree <donor>] [--only id,...]

Per piece (PIECES): the model .rx2 is read from the BIG (donor tools/owned_game/big.py), its render mesh (donor
tools/vendor/utt/mdl_parser), ClusteredMesh collision and grind splines (donor university retail_collision_mesh /
retail_grind_splines) decoded, all run in place from the pinned donor tree (upstreams.lock.json: never copied).
Frame: Skate 3 is metres, Y up, the piece extends along -Z from a corner; GTA is Z up. (x, y, z) -> (x, -z, y), a
proper rotation (no mirroring), then the origin moves to the collision footprint centre (x, y); z stays (Skate 3's
origin height is the piece's ground: a ledge's skirt below it stays under the ground, z_lift 0).
Writes to --out: park_pieces.json (rows for vise-skate-gen ramp-models: collision triangles, grind rails from the
splines with their profile, rail or lip, and open side; pieces that failed under "skipped" with why) and per piece,
with VISE's stream-prop writers (vendored, MIT):
  --route donor (default; VISE_SKATE_PARK_ROUTE): donor/<prop>.zdr, the render mesh in a zero-placement prop's
      drawable that vise-vfs serves in its place (as the ss_24 pieces). Each Skate 3 material gets a GTA look (LOOKS:
      concrete, wood, metal): a donor shader whose texture slots are pointed at a GTA prop's textures (the texture
      stores are global, keyed by hash), the mesh box-mapped across them. The donor's sphere must cover the piece;
  --route addon: addon/<model>.zdr + .ztyp, a model of its own (route F/E probes; unproven in game): the mesh in
      stream-prop's camera drawable (each Skate 3 material one swatch of its colour chart) and that camera's archetype
      renamed, with the piece's own bounds.
Skate 3's own textures are not ported (GTA VI keeps textures in global hash stores; writing one is not supported).
Output is the user's own game data: never commit or share it.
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
import zdr  # noqa: E402
from mesh import Mesh  # noqa: E402

PROPS = 'levels.rpf/levels/americas/props'
# id, menu text, Skate 3 piece (recipe name), kind, GTA material (1 concrete, 53 wood, 55 metal), editor category,
# add-on model name, donor prop (route donor), its drawable entry and its archetype sphere (bsCentre x, y, z, bsRadius).
# Donors (2026-12-17 sweep, extracted/_analysis/engine-decomp/2026-12-17-skate3-park-pieces/): standalone props .zdr,
# archetype flags 0x01000000, txd 0, placed nowhere (vicerpf refs: nothing outside props/ and audio), no des_*, none of
# the ss_24 palette's, a shader with plain texture slots, and a sphere that holds the whole piece (short spheres cull it
# early at the screen edges, as ss_24 D / F showed). code/tools/re/skate3_park_assign.py matched them (maximum matching,
# each pair built); a piece missing here has no such donor: the donor route skips it, the addon route builds it.
DONORS = {
    's3_steepramp_md': ('prefab_am_vertical_launch_frame_01', f'{PROPS}/vehicles_static/am_boats.rpf/prefab_am_vertical_launch_frame_01.zdr', (0.100, 0.028, 6.530, 8.155)),
    's3_bank_lrg': ('mint_door_roller_02a_10mx6m5xm5', f'{PROPS}/doors/am_door_roller.rpf/mint_door_roller_02a_10mx6m5xm5.zdr', (0.005, -0.315, 3.548, 6.165)),
    's3_kicker_dmo': ('mint_machinery_paper_03e', f'{PROPS}/industrial/am_machinery.rpf/mint_machinery_paper_03e.zdr', (-0.244, 0.000, 3.417, 4.152)),
    's3_qp_vert': ('prefab_am_lifeboatcranes_01', f'{PROPS}/vehicles_static/am_boats.rpf/prefab_am_lifeboatcranes_01.zdr', (0.000, 0.000, 4.072, 6.122)),
    's3_hubba': ('prefab_am_subs_gantry_03a', f'{PROPS}/industrial/am_substation.rpf/prefab_am_subs_gantry_03a.zdr', (0.000, 0.000, 0.006, 4.824)),
    's3_rail_fat': ('prefab_am_wall_partition_04f', f'{PROPS}/building/am_walls.rpf/prefab_am_wall_partition_04f.zdr', (0.000, 0.000, 1.800, 3.499)),
    's3_rail_square': ('prefab_am_wall_partition_04e', f'{PROPS}/building/am_walls.rpf/prefab_am_wall_partition_04e.zdr', (0.000, 0.000, 1.794, 3.499)),
    's3_flatbar': ('prefab_am_bridge_crane_trolley_01', f'{PROPS}/industrial/am_crane.rpf/prefab_am_bridge_crane_trolley_01.zdr', (-0.001, 0.482, 1.500, 3.322)),
    's3_fullpipe': ('prefab_am_subs_frame_03a', f'{PROPS}/industrial/am_substation.rpf/prefab_am_subs_frame_03a.zdr', (0.000, 0.040, 5.586, 6.518)),
}
_D = (None, None, None)
PIECES = [
    ('s3_steepramp_md', 'Steep kicker', 'ag_steepramp_md_Downtown', 'ramp', 1, 'ramps', 'vise_s3_steepramp_md', *DONORS.get('s3_steepramp_md', _D)),
    ('s3_minikicker', 'Curved kicker', 'da_minirampkicker_Downtown', 'ramp', 1, 'ramps', 'vise_s3_minikicker', *DONORS.get('s3_minikicker', _D)),
    ('s3_bank_md', 'Bank ramp', 'ac_ramp_md_Downtown', 'ramp', 1, 'ramps', 'vise_s3_bank_md', *DONORS.get('s3_bank_md', _D)),
    ('s3_bank_lrg', 'Tall bank', 'ac_ramp_lrg_Downtown', 'ramp', 1, 'ramps', 'vise_s3_bank_lrg', *DONORS.get('s3_bank_lrg', _D)),
    ('s3_kicker_dmo', 'Portable kicker', 'bq_DMO_glbl_KickerRampMedium', 'ramp', 53, 'ramps', 'vise_s3_kicker_dmo', *DONORS.get('s3_kicker_dmo', _D)),
    ('s3_wedge', 'Wedge ramp', 'br_DMO_glbl_WedgeRamplarge', 'ramp', 53, 'ramps', 'vise_s3_wedge', *DONORS.get('s3_wedge', _D)),
    ('s3_qp_mini', 'Mini quarter', 'oi_quarterpipe_md_Downtown', 'ramp', 1, 'bowls', 'vise_s3_qp_mini', *DONORS.get('s3_qp_mini', _D)),
    ('s3_qp_vert', 'Vert quarter', 'ab_quarterpipe_med_Downtown', 'ramp', 1, 'bowls', 'vise_s3_qp_vert', *DONORS.get('s3_qp_vert', _D)),
    ('s3_qp_rollin', 'Roll-in quarter', 'cb_quarterpiperollin_md_Downtown', 'ramp', 1, 'bowls', 'vise_s3_qp_rollin', *DONORS.get('s3_qp_rollin', _D)),
    ('s3_qp_corner', 'Quarter corner', 'ba_quarterpipe90corner_md_Downtown', 'ramp', 1, 'bowls', 'vise_s3_qp_corner', *DONORS.get('s3_qp_corner', _D)),
    ('s3_qp_hip', 'Quarter hip', 'bc_quarterpipe90hip_med_Downtown', 'ramp', 1, 'bowls', 'vise_s3_qp_hip', *DONORS.get('s3_qp_hip', _D)),
    ('s3_bank_corner', 'Banked corner', 'ad_bankedcorner_md_Downtown', 'ramp', 1, 'bowls', 'vise_s3_bank_corner', *DONORS.get('s3_bank_corner', _D)),
    ('s3_funbox_a', 'Funbox', 'ab_funboxA_Downtown', 'ramp', 1, 'ledges', 'vise_s3_funbox_a', *DONORS.get('s3_funbox_a', _D)),
    ('s3_funbox_b', 'Tall funbox', 'ac_funboxB_Downtown', 'ramp', 1, 'ledges', 'vise_s3_funbox_b', *DONORS.get('s3_funbox_b', _D)),
    ('s3_pad', 'Street pad', 'aa_padStreet_md_Downtown', 'ledge', 1, 'ledges', 'vise_s3_pad', *DONORS.get('s3_pad', _D)),
    ('s3_manualpad', 'Manual pad', 'bt_DMO_glbl_ManualPad', 'ledge', 53, 'ledges', 'vise_s3_manualpad', *DONORS.get('s3_manualpad', _D)),
    ('s3_ledge_sm', 'Low ledge', 'ab_ledge_sml_Downtown', 'ledge', 1, 'ledges', 'vise_s3_ledge_sm', *DONORS.get('s3_ledge_sm', _D)),
    ('s3_hubba', 'Hubba ledge', 'fk_hubbaledge_med_Downtown', 'ledge', 1, 'ledges', 'vise_s3_hubba', *DONORS.get('s3_hubba', _D)),
    ('s3_planter', 'Planter ledge', 'ca_LedgePlanter', 'ledge', 1, 'ledges', 'vise_s3_planter', *DONORS.get('s3_planter', _D)),
    ('s3_rail_fat', 'Fat round rail', 'aa_fatroundrail_Downtown', 'rail', 55, 'rails', 'vise_s3_rail_fat', *DONORS.get('s3_rail_fat', _D)),
    ('s3_rail_square', 'Square rail', 'ca_squarerail_Downtown', 'rail', 55, 'rails', 'vise_s3_rail_square', *DONORS.get('s3_rail_square', _D)),
    ('s3_rail_down', 'Down rail', 'bb_RoundRailDown_md_Downtown', 'rail', 55, 'rails', 'vise_s3_rail_down', *DONORS.get('s3_rail_down', _D)),
    ('s3_rail_rainbow', 'Rainbow rail', 'qa_roundrailRainbowDown_Downtown', 'rail', 55, 'rails', 'vise_s3_rail_rainbow', *DONORS.get('s3_rail_rainbow', _D)),
    ('s3_rail_curve', 'Curved rail', 'qc_roundrailLongcornerbend_Downtown', 'rail', 55, 'rails', 'vise_s3_rail_curve', *DONORS.get('s3_rail_curve', _D)),
    ('s3_flatbar', 'Flat bar', 'cp_dmo_Ind_flatBar', 'rail', 55, 'rails', 'vise_s3_flatbar', *DONORS.get('s3_flatbar', _D)),
    ('s3_stairs', 'Stair set', 'ba_bigstairs_md_Downtown', 'ramp', 1, 'park', 'vise_s3_stairs', *DONORS.get('s3_stairs', _D)),
    ('s3_fullpipe', 'Full pipe', 'ba_FullPipeStraight', 'ramp', 1, 'park', 'vise_s3_fullpipe', *DONORS.get('s3_fullpipe', _D)),
    ('s3_mega_launch', 'Mega launch ramp', 'ae_MegaLaunchRampA', 'ramp', 53, 'park', 'vise_s3_mega_launch', *DONORS.get('s3_mega_launch', _D)),
    ('s3_mega_landing', 'Mega landing', 'ag_MegaLandingRamp', 'ramp', 53, 'park', 'vise_s3_mega_landing', *DONORS.get('s3_mega_landing', _D)),
]
CATEGORIES = ('ramps', 'rails', 'ledges', 'bowls', 'park', 'misc')  # vise-skate-gen ramps.rs CATEGORIES
# GTA looks for Skate 3 materials (substring of the material name -> look; else concrete) and the prop shader whose
# textures each look borrows [static: 2026-12-17 texture survey; opaque, tiling]. The donor shader drawing a look must
# be one of SHADERS (plain opaque shader types seen with these slots; the ss_24 decal types D41DDCC3 / EC8E6107 /
# E0B4C573 are left out).
LOOKS = {
    'concrete': (f'{PROPS}/roadside/am_construction.rpf/prop_am_cement_blocks_04b.zdr', 1),
    'wood': (f'{PROPS}/roadside/am_construction.rpf/prop_am_plywood_stack_01a.zdr', 0),
    'metal': ('levels.rpf/levels/americas/map/environment/island_01/city/suburbs_south/ss_merged.rpf/'
              'ss_24_ground_structure_01_railsa.zdr', 0),
}
MATERIAL_LOOK = (('metal', 'metal'), ('handrail', 'metal'), ('fattbar', 'metal'), ('masonite', 'wood'), ('wood', 'wood'),
                 ('fabric', 'wood'))
SHADERS = {0xFB0D7769, 0x512937B5, 0x15305BEC, 0xBCF03FC1, 0xB63AE058}
UV_TILE = 2.0  # metres per texture repeat (box mapping); more on a big piece so coordinates stay within +-3.5
# route addon: stream_prop's default donor (seen in game by its author; its archetype file carried the 2026-12-15 add-on
# probe), each Skate 3 material one swatch of its colour chart
DONOR_DR = f'{PROPS}/electronics/am_electronics.rpf/{sp.DEFAULT_MODEL}.zdr'
DONOR_TYP = f'{PROPS}/electronics/am_electronics_metadata.rpf/am_electronics'
SWATCH = {'painted': (1, 1), '': (0, 0)}  # material name part -> colour chart (column, row): mid grey, light grey
LOD_DIST = 150.0  # archetype lodDist (m) [guess: GTA's own ramp props sit around 100-150]
SAMPLES = 8  # points per curved spline segment (a straight one keeps its two ends)
# grind rail profile: a side is flush when the collision is within FLUSH m below the rail PROBE m out to that side
PROBE, FLUSH = 0.25, 0.06
RAIL_WIDTH = 0.05


class Skip(Exception):
    """This piece is left out (the reason goes to park_pieces.json "skipped")."""


def to_gta(p):
    return (p[0], -p[2], p[1])


def big_entries(path):
    from tools.owned_game.big import BigArchive
    big = BigArchive(path)
    return big, {e.path.replace('\\', '/').lower(): e for e in big.entries}


def piece_rx2(big, entries, name):
    """The piece's model .rx2: recipe <mod n=name> -> <lod arenaid> -> <arenaid>.rx2. Static pieces and the DMO
    (dynamic movable object) pieces each have a recipe database."""
    xmls = [e for p, e in entries.items() if p.startswith(('data/content/recipe/static/static_db_',
                                                            'data/content/recipe/dynamic/dynamic_db_')) and p.endswith('.xml')]
    mod = next((m for x in xmls for m in ET.fromstring(big.read(x)).iter('mod') if m.get('n') == name), None)
    if mod is None or mod.find('lod') is None:
        raise Skip(f'{name}: not in the park recipe')
    arena = mod.find('lod').get('arenaid').lower()
    hit = [e for p, e in entries.items() if p.endswith('/' + arena + '.rx2')]
    if len(hit) != 1:
        raise Skip(f'{name}: model {arena}.rx2 found {len(hit)} times in parkassets.big')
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


def top_below(tris, x, y, z):
    """Highest collision height under (x, y) at or below z (None: nothing there)."""
    best = None
    for a, b, c in tris:
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        l1 = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / d
        l2 = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / d
        if min(l1, l2, 1 - l1 - l2) < -1e-6:
            continue
        h = l1 * a[2] + l2 * b[2] + (1 - l1 - l2) * c[2]
        if h <= z + 1e-3 and (best is None or h > best):
            best = h
    return best


def rail_profile(pts, tris):
    """(profile, open): 0 rail (both sides drop) or 1 lip (one side flush: a deck, the ledge top), open bit 0 = the left
    of the travel drops, bit 1 = the right (world_rails.hpp ObjectRail). Majority over the segment midpoints."""
    votes = [0, 0]  # left, right flush
    n = 0
    for p, q in zip(pts, pts[1:]):
        dx, dy = q[0] - p[0], q[1] - p[1]
        l = math.hypot(dx, dy)
        if l < 1e-3:
            continue
        m = [(p[k] + q[k]) / 2 for k in range(3)]
        n += 1
        for side, s in ((0, 1), (1, -1)):
            x, y = m[0] - s * dy / l * PROBE, m[1] + s * dx / l * PROBE
            h = top_below(tris, x, y, m[2] + FLUSH)
            votes[side] += h is not None and m[2] - h <= FLUSH
    left, right = (v * 2 > n for v in votes) if n else (False, False)
    if left == right:  # both drop: a rail; both flush: an edge in a surface, kept as a lip open both ways
        return (0, 3) if not left else (1, 3)
    return 1, (2 if left else 1)


def look_of(material):
    m = (material or '').lower()
    return next((look for key, look in MATERIAL_LOOK if key in m), 'concrete')


def box_uv(p, n, tile):
    """Box mapping: the two axes across the face's main axis, in tiles."""
    ax = max(range(3), key=lambda k: abs(n[k]))
    u, v = [k for k in range(3) if k != ax]
    return (p[u] / tile, p[v] / tile)


def covered(points, sphere):
    """Margin (m) of the donor's archetype sphere (what the game culls the drawn model by) over the piece's render
    vertices: radius minus the farthest vertex from its centre."""
    return sphere[3] - max(math.dist(p, sphere[:3]) for p in points)


def game_entry(vicerpf, game, entry):
    """An entry's decoded body and its virtual (system) size."""
    arch, name = entry.rsplit('/', 1)
    body = subprocess.run([vicerpf, 'cat', f'{game}/{entry}'], check=True, capture_output=True).stdout
    ls = subprocess.run([vicerpf, 'ls', '-l', '--json', f'{game}/{arch}'], check=True, capture_output=True, text=True).stdout
    row = next((r for r in map(json.loads, filter(str.strip, ls.splitlines())) if r.get('path', '').endswith('/' + name)), None)
    if row is None:
        raise Skip(f'{entry}: not in {arch}')
    if len(body) == row['size'] + 16 and not any(body[:16]):
        body = body[16:]
    if len(body) != row['size'] or row['virtual'] % 16:
        raise Skip(f'{entry}: {len(body)} bytes, expected {row["size"]}: a different build?')
    return body, row['virtual']


def shader_slots(r, dr, shader):
    """{slot name: texture record offset} of one shader (filled slots only)."""
    recs = drawable_write.texture_records(r, r.sp(r.sp(dr.group + 16) + shader * 8))
    return {k: v for k, v in recs.items() if v is not None}


def look_textures(body, virt, shader):
    """A look's textures: {slot name: (record kind, check value, texture key)} of a prop's shader (read, not written)."""
    r = zdr.Resource(body, virt)
    dr = zdr.Drawable(r)
    if not 0 <= shader < dr.shader_count:
        raise Skip(f'look source has no shader {shader}')
    S = r.sys
    return dr.shader_names[shader], {k: (S[t - 16:t - 12], S[t - 8:t - 4], S[t + 8:t + 16]) for k, t in shader_slots(r, dr, shader).items()}


def retexture(data, shader, textures):
    """A written drawable whose shader `shader` draws with `textures` (look_textures): each slot both have, of the same
    record kind, gets the texture key (+8) and the check value before it (-8), as drawable_write.copy_texture_keys does
    between two shaders of one drawable. The texture stores are global (keyed by hash), so a key from another prop
    resolves the same way [static: 2026-12-14 ss24 texture stores]. Returns (data, slots set)."""
    _, _, sys_flags, gfx_flags = struct.unpack_from('<4I', data, 0)
    sys_size = sys_flags & 0x7FFFFFF0
    r = zdr.Resource(data[16:], sys_size)
    dr = zdr.Drawable(r)
    done = 0
    for name, t in shader_slots(r, dr, shader).items():
        src = textures.get(name)
        if src is None or bytes(r.sys[t - 16:t - 12]) != src[0]:
            continue
        r.sys[t - 8:t - 4] = src[1]
        r.sys[t + 8:t + 16] = src[2]
        done += 1
    return bytes(data[:16]) + bytes(r.sys) + bytes(r.gfx), done


def donor_shaders(body, virt, want):
    """Donor shaders that can draw a look, in order: [(shader index, name)] of shaders in SHADERS that a geometry of
    the nearest level of detail draws with; one whose name is `want` (the look source's type) first."""
    r = zdr.Resource(body, virt)
    dr = zdr.Drawable(r)
    lod0 = next((lod for lod in dr.lods if lod), None)
    used = sorted(set(lod0[0].shaders)) if lod0 else []
    ok = [(i, dr.shader_names[i]) for i in used if i < dr.shader_count and dr.shader_names[i] in SHADERS
          and drawable_write.DIFFUSE_TEX in shader_slots(r, dr, i)]
    return sorted(ok, key=lambda s: s[1] != want)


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


def port(piece, big, entries, donor, looks, a, log):
    pid, disp, name, kind, mat, cat, model, dprop, dentry, dsphere = piece
    import retail_collision_mesh as rcm
    import retail_grind_splines as rgs
    from mdl_parser import parse_rx2
    raw, src = piece_rx2(big, entries, name)
    coll = [t for m in rcm.decode_rx2_clustered_meshes(raw) for t in m.triangles]
    if not coll:
        raise Skip(f'{name}: no collision triangles')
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
        if len(pts) < 2:
            continue
        worst = max([worst] + [min(tri_dist(p, t) for t in tris) for p in pts])
        prof, opn = rail_profile(pts, tris)
        rails.append({'id': s['spline_id'], 'closed': bool(s['closed']), 'profile': prof, 'open': opn,
                      'width': RAIL_WIDTH, 'points': pts})
    log(f'    {len(rails)} grind splines -> polylines ({sum(len(r["points"]) for r in rails)} points; '
        f'{sum(r["profile"] == 0 for r in rails)} rails, {sum(r["profile"] == 1 for r in rails)} lips); farthest point '
        f'from the collision {worst:.4f} m')

    parsed = parse_rx2(raw, source_path=Path(src), strict=False)
    if not parsed.meshes:
        raise Skip(f'{name}: no render mesh')
    ext = max(abs(float(x)) for m in parsed.meshes for p in m.vertices for x in mv(to_gta([float(c) for c in p])))
    tile = max(UV_TILE, ext / 3.5)
    parts, notes = {}, []  # look (donor) or swatch (addon) -> Mesh
    for m in parsed.meshes:
        nrm = m.normals if m.normals is not None else [(0.0, 1.0, 0.0)] * len(m.vertices)
        P = [mv(to_gta([float(x) for x in p])) for p in m.vertices]
        N = [to_gta([float(x) for x in n]) for n in nrm]
        if a.route == 'addon':
            c, r = next(v for k, v in SWATCH.items() if k in (m.material_name or '').lower())
            key, uvf = (c, r), lambda p, n, c=c, r=r: ((c + 0.5) / sp.PALETTE_SIDE, (r + 0.5) / sp.PALETTE_SIDE)
        else:
            key, uvf = look_of(m.material_name), lambda p, n: box_uv(p, n, tile)
        notes.append(f'{(m.material_name or "?").rsplit("_0x", 1)[0]} -> {key}')
        mesh = parts.setdefault(key, Mesh())
        seen = {}
        for f in m.faces:  # the frame change is a rotation: winding kept; box mapping splits vertices by face axis
            fi = [int(i) for i in f]
            e1 = [P[fi[1]][k] - P[fi[0]][k] for k in range(3)]
            e2 = [P[fi[2]][k] - P[fi[0]][k] for k in range(3)]
            face_n = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
            ax = max(range(3), key=lambda k: abs(face_n[k]))
            tri = []
            for i in fi:
                if (i, ax) not in seen:
                    seen[(i, ax)] = mesh.vert(P[i], N[i], uvf(P[i], [1.0 if k == ax else 0.0 for k in range(3)]))
                tri.append(seen[(i, ax)])
            mesh.tris.append(tuple(tri))
    allpos = [p for m in parts.values() for p in m.pos]
    mlo = [min(p[k] for p in allpos) for k in range(3)]
    mhi = [max(p[k] for p in allpos) for k in range(3)]
    blo = [min(x, y - o) for x, y, o in zip(mlo, lo, off)]
    bhi = [max(x, y - o) for x, y, o in zip(mhi, hi, off)]
    log(f'    render: {len(parsed.meshes)} meshes ({"; ".join(notes)}), {len(allpos)} vertices, '
        f'{sum(len(m.tris) for m in parts.values())} triangles, box {[round(x, 3) for x in mlo]}..'
        f'{[round(x, 3) for x in mhi]}, uv tile {tile:.2f} m')

    if a.route == 'donor':  # the piece's drawable stands in for a zero-placement prop (vise_skate/ss24, as ss_24's)
        if dprop is None:
            raise Skip(f'{name}: no zero-placement donor prop covers it (route addon builds it)')
        margin = covered(allpos, dsphere)
        if margin < 0:
            raise Skip(f'{name}: donor {dprop} sphere r {dsphere[3]:.2f} m short of the piece by {-margin:.2f} m')
        dr, dr_virt = game_entry(a.vicerpf, a.game, dentry)
        order = sorted(parts, key=lambda k: -len(parts[k].tris))
        shaders, plan = [], {}
        for look in order:  # each look a donor shader of its own while there are any, else the first look's
            free = [s for s in donor_shaders(dr, dr_virt, looks[look][0]) if s[0] not in [x[0] for x in shaders]]
            if free:
                shaders.append(free[0])
                plan[look] = free[0][0]
            elif shaders:
                plan[look] = shaders[0][0]
            else:
                raise Skip(f'{name}: donor {dprop} has no plain textured shader in its nearest level of detail')
        merged = {}
        for look in order:
            merged.setdefault(plan[look], Mesh()).extend(parts[look])
        main = plan[order[0]]
        try:
            zdr_ = drawable_write.transplant(dr, dr_virt | 0xB, (len(dr) - dr_virt) | 0x1,
                                             [[(s, m) for s, m in merged.items()]], main, None)
        except SystemExit as e:
            raise Skip(f'{name}: donor {dprop}: {e}') from None
        sets = []
        for look in order:
            if plan[look] in [p for _, p in sets]:
                continue
            zdr_, n = retexture(zdr_, plan[look], looks[look][1])
            sets.append((look, plan[look]))
            log(f'    look {look}: donor shader {plan[look]} ({n} texture slots from {LOOKS[look][0].rsplit("/", 1)[1]} '
                f'shader {LOOKS[look][1]})')
        zdr_ = strip_bound(zdr_)
        files, game_name = {f'{dprop}.zdr': zdr_}, dprop
        log(f'    donor override {dprop}.zdr: {len(zdr_)} bytes (from {len(dr)}); sphere margin {margin:+.2f} m')
    else:  # an add-on model of its own: archetype with the piece's bounds (mods/stream/addon)
        (dr, dr_virt), typ = donor
        body = sp.body_shader(dr, dr_virt)
        mesh = Mesh()
        for m in parts.values():
            mesh.extend(m)
        zdr_ = drawable_write.transplant(dr, dr_virt | 0xB, (len(dr) - dr_virt) | 0x1, [[(body, mesh)]], body, None)
        zdr_ = strip_bound(drawable_write.share_textures(zdr_, sp.PALETTE_SHADER, body,
                                                         [drawable_write.DIFFUSE_TEX, drawable_write.SPECULAR_TEX]))
        ztyp = archetype(typ, model, blo, bhi)
        files, game_name = {f'{model}.zdr': zdr_, f'{model}.ztyp': ztyp}, model
        log(f'    add-on model {model} (mm3_64 0x{map_types.mm3_64(model):016X}): {model}.zdr {len(zdr_)} bytes (body shader '
            f'{body}, chart of shader {sp.PALETTE_SHADER}), {model}.ztyp {len(ztyp)} bytes (box {[round(x, 3) for x in blo]}'
            f'..{[round(x, 3) for x in bhi]}, r {math.dist(blo, bhi) / 2:.3f}, lodDist {LOD_DIST:g})')
    d = a.out / a.route
    d.mkdir(parents=True, exist_ok=True)
    for n, data in files.items():
        (d / n).write_bytes(data)
    return {'id': pid, 'display': disp, 'category': cat, 'skate3_name': name, 'source': src, 'kind': kind,
            'material': mat, 'route': a.route, 'name': game_name, 'files': [f'{a.route}/{n}' for n in files],
            'tris': tris, 'rails': rails,
            'render': {'vertices': len(allpos), 'triangles': sum(len(m.tris) for m in parts.values())}}


def main():
    sys.path.insert(0, str(HERE))
    from _common import DONOR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parkassets', type=Path, required=True)
    ap.add_argument('--vicerpf', required=True)
    ap.add_argument('--game', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--donor-tree', type=Path, default=DONOR)
    ap.add_argument('--only', default='', help='comma-separated piece ids (default: every piece)')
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
    only = {x for x in a.only.split(',') if x}
    pieces = [p for p in PIECES if not only or p[0] in only]
    donor = (game_entry(a.vicerpf, a.game, DONOR_DR), game_entry(a.vicerpf, a.game, DONOR_TYP)[0]) if a.route == 'addon' else None
    looks = {}
    if a.route == 'donor':
        for look, (entry, shader) in LOOKS.items():
            looks[look] = look_textures(*game_entry(a.vicerpf, a.game, entry), shader)
    big, entries = big_entries(a.parkassets)
    rows, skipped = [], []
    for p in pieces:
        try:
            rows.append(port(p, big, entries, donor, looks, a, print))
        except Skip as e:  # one piece failing leaves the others
            print(f'{p[0]}: SKIPPED: {e}')
            skipped.append({'id': p[0], 'skate3_name': p[2], 'why': str(e)})
    (a.out / 'park_pieces.json').write_text(json.dumps({'version': 2, 'pieces': rows, 'skipped': skipped}, indent=1),
                                            encoding='utf-8')
    print(f'park_pieces.json: {len(rows)} pieces, {len(skipped)} skipped -> {a.out}')


if __name__ == '__main__':
    main()
