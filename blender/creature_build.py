# Stylized creature builder for headless Blender (verified on 5.2): one continuous smooth skin from blended
# shapes, named region materials with clean borders, a rig whose bones export with identity rest rotations,
# computed skin weights, face parts (eyes, nose, mouth), review renders and a Draco GLB.
#   "<blender>" -b --factory-startup --python-exit-code 1 --python creature_build.py -- spec.json out_dir [ref.png]
# Writes out_dir/<file>.glb, <file>.blend, one PNG per review view and sheet.png (the reference first when
# given, then every view side by side, each framed on the creature's bounds so it lines up with a cropped
# reference). About 30 s per build. Spec (JSON) uses the kits/creature.js frame: +Y up, the creature faces +Z,
# its left is +X, coordinates in spec units times "scale" (metres). Bones and parts on bones with an L name
# segment (arm_L, ear_L_1, ear.L) are mirrored to R; other parts and paint mirror with "mirror": true.
#   bones:  [[name, parent|null, [x, y, z]], ...]      head joints; every bone points up with roll 0
#   parts:  {"ellipsoid": [x,y,z], "r": [rx,ry,rz], "rot": [x,y,z]?, "bone": b, "color": key, "group": "body"|"limb"}
#           {"chain": [[x,y,z,r], ...], "bones": [b0, b1, ...], "flat": [sx,sy,sz]?, "color": key | [[u, key], ...]}
#               a smooth tapering tube; bone i owns the chain from point i on; u = 0..n-1 along the points
#           {"prism": [[a,b], ...], "origin": [x,y,z], "u": [x,y,z], "v": [x,y,z], "thickness": t, "bone": b, "color": key,
#            "axis": [[a0,b0],[a1,b1]]?}   a flat slab from a 2D outline (lightning tails, fins, leaves, wings);
#               with "axis" and several "bones", u runs 0..1 along it for colour bands and weights
#   group:  "body" (default) parts are unioned with a strong fillet into one soft form (head, torso, ears, haunches);
#           "limb" parts join with a light fillet so arms, feet and tails keep their own shape
#   paint:  {"ellipsoid": [x,y,z] | "surface": {"from": [x,y,z], "dir": [x,y,z]}, "r": [rx,ry,rz], "color": key,
#            "only": key?, "mirror": bool}   recolours the skin inside the ellipsoid; "surface" centres it where a ray
#               coming back from far out along dir toward "from" meets the skin; "only" limits it to one region
#   face:   {"bone": "head", "center": [x,y,z],
#            "eyes": {"style": "button"|"iris", "at": [x, y], "r": [rx, ry], "depth": d?, "sink": 0.6, "front": 0.5,
#                     "toe_in": 4, "color": hex, "iris": hex, "sclera": hex, "glint": [gx, gy], "glint_size": 0.3, "glint2": true},
#            "nose": {"at": [x, y], "r": [rx, ry, rz], "color": hex},
#            "mouth": {"at": [x, y], "width": w, "shape": "cat"|"smile", "curve": c, "thickness": t, "color": hex}}
#           "at" is [x, y] on the face, cast straight back along -Z onto the skin; parts are parented to the head bone
#   palette {key: hex}, labels {key: material label}, name, file?, scale, voxel?, fillet {"body": 6, "limb_join": 3},
#   target_tris (40000), review: [{"name", "az", "el"}] (degrees; az > 0 orbits toward the creature's left)
import bpy, bmesh, sys, os, time, json, math
import numpy as np
from mathutils import Vector, Matrix, Euler
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index('--') + 1:]
SPEC = json.load(open(argv[0]))
OUT = argv[1]
REF = argv[2] if len(argv) > 2 else None
os.makedirs(OUT, exist_ok=True)
T0 = time.time(); timings = {}
def lap(k): timings[k] = round(time.time() - T0, 2)

for o in list(bpy.data.objects):  # factory startup ships a cube, a light and a camera
    bpy.data.objects.remove(o)

S = SPEC.get('scale', 1.0)
NAME = SPEC.get('name', 'Creature')
FILE = SPEC.get('file') or __import__('re').sub(r'[^a-z0-9]+', '_', NAME.lower()).strip('_') or 'creature'
C = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))  # spec axes -> Blender axes
def B(p): return Vector((p[0] * S, -p[2] * S, p[1] * S))
def Bdir(d): return Vector((d[0], -d[2], d[1])).normalized()
LEFT = __import__('re').compile(r'([._])L(?=$|[._0-9])')
def is_left(n): return isinstance(n, str) and bool(LEFT.search(n))
def mirror_name(n): return LEFT.sub(r'\1R', n) if is_left(n) else n
def flip(p): return [-p[0], *p[1:]]

# ------------------------------------------------------------------ spec expansion
BONES = []
for n, parent, at in SPEC['bones']:
    BONES.append((n, parent, at))
    if is_left(n):
        BONES.append((mirror_name(n), mirror_name(parent) if parent else None, flip(at)))
BONE_NAMES = [b[0] for b in BONES]

def catmull(pts, sub=10):
    n = len(pts) - 1
    at = lambda i: pts[max(0, min(n, i))]
    out = []
    for i in range(n):
        for s in range(sub):
            t = s / sub; p0, p1, p2, p3 = at(i - 1), at(i), at(i + 1), at(i + 2)
            q = [0.5 * (2 * p1[c] + (p2[c] - p0[c]) * t + (2 * p0[c] - 5 * p1[c] + 4 * p2[c] - p3[c]) * t * t + (3 * p1[c] - p0[c] - 3 * p2[c] + p3[c]) * t ** 3) for c in range(3)]
            out.append((q, p1[3] + (p2[3] - p1[3]) * t, i + t))
    out.append((pts[n][:3], pts[n][3], float(n)))
    return out

def mirror_part(p):
    q = dict(p)
    for k in ('ellipsoid',):
        if k in q: q[k] = flip(q[k])
    if 'chain' in q: q['chain'] = [flip(a) for a in q['chain']]
    if 'prism' in q:
        q['origin'] = flip(q['origin']); q['u'] = flip(q['u']); q['v'] = flip(q['v'])
    if 'rot' in q: q['rot'] = [q['rot'][0], -q['rot'][1], -q['rot'][2]]
    if 'bone' in q: q['bone'] = mirror_name(q['bone'])
    if 'bones' in q: q['bones'] = [mirror_name(b) for b in q['bones']]
    q['mirror'] = False
    return q

PARTS = []
for p in SPEC['parts']:
    PARTS.append(p)
    names = [p.get('bone')] + p.get('bones', [])
    if p.get('mirror') or any(is_left(n) for n in names if n):
        PARTS.append(mirror_part(p))

def spec_rot(rot):
    R = Euler(rot, 'XYZ').to_matrix() if rot else Matrix.Identity(3)
    return C @ R @ C.inverted()

# Each part becomes: a closed mesh (for the SDF), and a list of ellipsoids [(centre_B, radii_B, rotB, u)]
# used for fast distance queries (prisms use a BVH instead).
for p in PARTS:
    if 'ellipsoid' in p:
        p['ells'] = [(B(p['ellipsoid']), Vector(p['r']) * S, spec_rot(p.get('rot')), 0.0)]
    elif 'chain' in p:
        f = p.get('flat', [1, 1, 1])
        p['ells'] = [(B(c), Vector((r * f[0], r * f[1], r * f[2])) * S, Matrix.Identity(3), u) for c, r, u in catmull(p['chain'])]
    elif 'prism' in p:
        p['ells'] = []

def ell_mesh(bm, c, r, R):
    big = max(r) > 0.12 * H0  # coarse UV rings on big ellipsoids survive the SDF as visible terraces
    g = bmesh.ops.create_uvsphere(bm, u_segments=64 if big else 32, v_segments=32 if big else 16, radius=1.0)
    # radii are in spec axes (x, y up, z front): Blender x, -z, y
    Ssc = Matrix.Diagonal((r[0], r[2], r[1]))
    M = Matrix.Translation(c) @ (R @ Ssc).to_4x4()
    bmesh.ops.transform(bm, matrix=M, verts=g['verts'])

def prism_mesh(bm, p):
    """closed slab: the 2D outline (spec units, convex or not) on the plane origin + a*u + b*v, extruded by thickness"""
    o, u, v = B(p['origin']), Bdir(p['u']), Bdir(p['v'])
    v = (v - u * v.dot(u)).normalized(); n = u.cross(v)
    t = p.get('thickness', 0.05) * S
    lo = [bm.verts.new(o + u * (a * S) + v * (b * S) - n * t / 2) for a, b in p['prism']]
    hi = [bm.verts.new(x.co + n * t) for x in lo]
    bm.faces.new(lo[::-1]); bm.faces.new(hi)
    for i in range(len(lo)):
        j = (i + 1) % len(lo); bm.faces.new((lo[i], lo[j], hi[j], hi[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    p['_frame'] = (o, u, v, n)

def parts_object(group):
    bm = bmesh.new()
    for p in PARTS:
        if p.get('group', 'body') != group: continue
        if 'prism' in p:
            sub = bmesh.new(); prism_mesh(sub, p)
            tmp = bpy.data.meshes.new('tmp'); sub.to_mesh(tmp); sub.free()
            p['_bvh'] = BVHTree.FromPolygons([v.co[:] for v in tmp.vertices], [f.vertices[:] for f in tmp.polygons])
            bm.from_mesh(tmp); bpy.data.meshes.remove(tmp)
        else:
            for c, r, R, _u in p['ells']:
                ell_mesh(bm, c, r, R)
    me = bpy.data.meshes.new('parts_' + group); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new('parts_' + group, me); bpy.context.scene.collection.objects.link(ob)
    return ob

H0 = max(max(c.z + r[1] for c, r, _R, _u in p['ells']) if p['ells'] else 0 for p in PARTS)  # rough height
srcs = {g: parts_object(g) for g in ('body', 'limb')}
height = max(b.co.z for b in srcs['body'].data.vertices) if srcs['body'].data.vertices else S
VOXEL = SPEC.get('voxel', 0) * S or (height / 230)
FIL = SPEC.get('fillet', {})

# ------------------------------------------------------------------ SDF union + fillet -> one skin
me = bpy.data.meshes.new(NAME); body = bpy.data.objects.new(NAME, me); bpy.context.scene.collection.objects.link(body)
HAS_SDF = hasattr(bpy.types, 'GeometryNodeSDFGridFillet') and not os.environ.get('CREATURE_REMESH')
bpy.context.view_layer.objects.active = body; body.select_set(True)
if HAS_SDF:
    ng = bpy.data.node_groups.new('CreatureSDF', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N, L = ng.nodes, ng.links
    def sdf(src, fillet):
        oi = N.new('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = src; oi.transform_space = 'RELATIVE'
        m = N.new('GeometryNodeMeshToSDFGrid'); m.inputs['Voxel Size'].default_value = VOXEL; m.inputs['Band Width'].default_value = 3
        L.new(oi.outputs['Geometry'], m.inputs['Mesh']); out = m.outputs['SDF Grid']
        if fillet:
            f = N.new('GeometryNodeSDFGridFillet'); f.inputs['Iterations'].default_value = fillet; L.new(out, f.inputs['Grid']); out = f.outputs['Grid']
        return out
    grids = [sdf(srcs['body'], FIL.get('body', 6))]
    if srcs['limb'].data.vertices: grids.append(sdf(srcs['limb'], 0))
    out = grids[0]
    if len(grids) > 1:
        un = N.new('GeometryNodeSDFGridBoolean'); un.operation = 'UNION'
        for g in grids: L.new(g, un.inputs[1])  # union takes one multi-input socket
        out = un.outputs['Grid']
        if FIL.get('limb_join', 3):
            f = N.new('GeometryNodeSDFGridFillet'); f.inputs['Iterations'].default_value = FIL.get('limb_join', 3); L.new(out, f.inputs['Grid']); out = f.outputs['Grid']
    g2m = N.new('GeometryNodeGridToMesh'); g2m.inputs['Threshold'].default_value = 0.0
    L.new(out, g2m.inputs['Grid']); L.new(g2m.outputs['Mesh'], N.new('NodeGroupOutput').inputs['Geometry'])
    mod = body.modifiers.new('SDF', 'NODES'); mod.node_group = ng
    bpy.ops.object.modifier_apply(modifier='SDF')
    bpy.data.node_groups.remove(ng)
else:  # no SDF grid nodes (Blender < 5): voxel remesh unions the shapes; smoothing stands in for the fillet
    bm = bmesh.new()
    for o in srcs.values(): bm.from_mesh(o.data)
    bm.to_mesh(me); bm.free()
    rm = body.modifiers.new('Remesh', 'REMESH'); rm.mode = 'VOXEL'; rm.voxel_size = VOXEL
    bpy.ops.object.modifier_apply(modifier='Remesh')
for o in srcs.values(): bpy.data.objects.remove(o)
raw_tris = sum(len(p.vertices) - 2 for p in me.polygons)
sm = body.modifiers.new('Smooth', 'CORRECTIVE_SMOOTH'); sm.iterations = 6 if HAS_SDF else 20; sm.use_only_smooth = True; sm.smooth_type = 'LENGTH_WEIGHTED'
bpy.ops.object.modifier_apply(modifier='Smooth')
lap('skin')

# ------------------------------------------------------------------ distance fields of the parts
def part_dist(p, P):
    """distance from points P (n,3) to part p, and curve parameter u of the nearest piece"""
    if 'prism' in p:
        d = np.array([p['_bvh'].find_nearest(Vector(q))[3] for q in P])
        if 'axis' not in p: return d, np.zeros(len(P))
        o, u, v, n = p['_frame']  # t = 0..1 along "axis": [[a0, b0], [a1, b1]] in outline coordinates
        q = np.stack([(P - np.array(o)) @ np.array(u), (P - np.array(o)) @ np.array(v)], 1) / S
        a0, a1 = np.array(p['axis'][0]), np.array(p['axis'][1])
        return d, np.clip((q - a0) @ (a1 - a0) / ((a1 - a0) @ (a1 - a0)), 0, 1)
    best = np.full(len(P), 1e9); bu = np.zeros(len(P))
    for c, r, R, uu in p['ells']:
        rr = np.array([r[0], r[2], r[1]])
        l = (P - np.array(c)) @ np.array(R)  # into the ellipsoid's frame
        k0 = np.linalg.norm(l / rr, axis=1); k1 = np.linalg.norm(l / (rr * rr), axis=1)
        d = np.where(k1 < 1e-12, -rr.min(), k0 * (k0 - 1) / np.maximum(k1, 1e-12))
        sel = d < best; best[sel] = d[sel]; bu[sel] = uu
    return best, bu

def color_at(p, u):
    col = p.get('color', 'base')
    if isinstance(col, str): return np.full(len(u), col, dtype=object)
    out = np.full(len(u), col[0][1], dtype=object)
    for thr, k in col: out[u >= thr] = k
    return out

bvh_skin = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())
def surface(from_spec, dir_spec):
    o, d = B(from_spec), Bdir(dir_spec)
    loc, nor, _i, _d = bvh_skin.ray_cast(o + d * height * 2, -d)
    if loc is None: raise RuntimeError(f'ray from {from_spec} along {dir_spec} misses the body')
    return loc, nor

# ------------------------------------------------------------------ region materials
def srgb_to_lin(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in c)
def material(label, hexcol, rough=0.55, sheen=0.0, coat=0.0, emit=0.0):
    m = bpy.data.materials.new(f'{NAME} · {label}'); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']; col = srgb_to_lin(hexcol)
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough
    if sheen: b.inputs['Sheen Weight'].default_value = sheen; b.inputs['Sheen Tint'].default_value = (*col, 1)  # white sheen washes colours out
    if coat: b.inputs['Coat Weight'].default_value = coat
    if emit: b.inputs['Emission Color'].default_value = (*col, 1); b.inputs['Emission Strength'].default_value = emit
    m.diffuse_color = (*col, 1)
    return m
PALETTE = SPEC['palette']; LABELS = SPEC.get('labels', {})
keys = list(PALETTE)
mats = {k: material(LABELS.get(k, k), PALETTE[k], 0.55, 0.25) for k in keys}
me.materials.clear()  # Grid to Mesh output carries one empty slot
for k in keys: me.materials.append(mats[k])

TARGET = SPEC.get('target_tris', 40000)
if raw_tris > TARGET:  # decimate before painting: the cut below must survive, decimation would chew it
    dec = body.modifiers.new('Decimate', 'DECIMATE'); dec.ratio = TARGET / raw_tris
    bpy.ops.object.modifier_apply(modifier='Decimate')

paints = []
for q in SPEC.get('paint', []):
    paints.append(q)
    if q.get('mirror'): paints.append(dict(q, mirror=False, **({'ellipsoid': flip(q['ellipsoid'])} if 'ellipsoid' in q else {'surface': {'from': flip(q['surface']['from']), 'dir': flip(q['surface']['dir'])}})))
for q in paints:
    q['_c'] = np.array(surface(q['surface']['from'], q['surface']['dir'])[0] if 'surface' in q else B(q['ellipsoid']))
    q['_R'] = np.array(spec_rot(q.get('rot'))); q['_r'] = np.array([q['r'][0], q['r'][2], q['r'][1]]) * S
def label(P):
    """region key index at arbitrary points: nearest part's colour (by u along chains), then paint on top"""
    dists, us = zip(*[part_dist(p, P) for p in PARTS])
    best = np.stack(dists).argmin(0); col = np.empty(len(P), dtype=object)
    for i, p in enumerate(PARTS):
        sel = best == i
        if sel.any(): col[sel] = color_at(p, us[i][sel])
    for q in paints:
        sel = np.linalg.norm(((P - q['_c']) @ q['_R']) / q['_r'], axis=1) <= 1
        if q.get('only'): sel &= col == q['only']  # e.g. stripes only over fur, never over the tail
        col[sel] = q['color']
    return np.array([keys.index(c) for c in col], dtype=np.int32)

# Cut the surface along every region border (bisection on each crossing edge, then split the faces),
# so ear tips, cheeks and stripes get smooth borders instead of the voxel stair-step of per-face labels.
bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
Lv = label(np.array([v.co for v in bm.verts]))
cross = [e for e in bm.edges if Lv[e.verts[0].index] != Lv[e.verts[1].index]]
if cross:
    A = np.array([e.verts[0].co for e in cross]); Bp = np.array([e.verts[1].co for e in cross]); la = Lv[[e.verts[0].index for e in cross]]
    lo_t, hi_t = np.zeros(len(cross)), np.ones(len(cross))
    for _ in range(7):
        mid_t = (lo_t + hi_t) / 2; same = label(A + (Bp - A) * mid_t[:, None]) == la
        lo_t, hi_t = np.where(same, mid_t, lo_t), np.where(same, hi_t, mid_t)
    cut = set()
    for e, a, b, t in zip(cross, A, Bp, (lo_t + hi_t) / 2):
        _ne, nv = bmesh.utils.edge_split(e, e.verts[0], float(t)); nv.co = Vector(a + (b - a) * t); cut.add(nv)
    for f in list(bm.faces):
        on = [v for v in f.verts if v in cut]
        if len(on) == 2: bmesh.utils.face_split(f, on[0], on[1])
bm.to_mesh(me); bm.free()
me.polygons.foreach_set('material_index', label(np.array([p.center for p in me.polygons])))
for p in me.polygons: p.use_smooth = True
lap('regions')

# ------------------------------------------------------------------ rig: bones point +Z, roll 0
arm_data = bpy.data.armatures.new(NAME + ' Rig'); arm = bpy.data.objects.new(NAME + ' Rig', arm_data)
bpy.context.scene.collection.objects.link(arm); bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='EDIT')
for n, parent, at in BONES:
    eb = arm_data.edit_bones.new(n); eb.head = B(at); eb.tail = B(at) + Vector((0, 0, 0.12 * S)); eb.roll = 0
for n, parent, at in BONES:
    if parent: arm_data.edit_bones[n].parent = arm_data.edit_bones[parent]
bpy.ops.object.mode_set(mode='OBJECT')

V = np.array([v.co for v in me.vertices])
dists, us = zip(*[part_dist(p, V) for p in PARTS])
D = np.stack(dists); dmin = D.min(0)
W = np.zeros((len(BONE_NAMES), len(V)))
for i, p in enumerate(PARTS):
    minr = min(min(r) for _c, r, _R, _u in p['ells']) if p['ells'] else p.get('thickness', 0.05) * S
    c = np.clip(1 - (D[i] - dmin) / max(0.5 * minr, VOXEL * 3), 0, 1) ** 3
    bl = p.get('bones') or [p['bone']]
    if len(bl) == 1:
        W[BONE_NAMES.index(bl[0])] += c; continue
    n = len(bl); u = us[i] * (n if 'prism' in p else 1)
    flex = p.get('flex', 1.0 if 'prism' in p or 'tail' in bl[0] else 0.5)
    j = np.clip(np.round(u), 0, n - 1).astype(int); fr = u - j
    bl_ = np.clip((fr + flex / 2) / flex, 0, 1); bl_ = bl_ * bl_ * (3 - 2 * bl_)
    bl_ = np.where(j == 0, 1.0, bl_)
    for k in range(n):
        sel = np.where(j == k)[0]
        lo, hi = BONE_NAMES.index(bl[max(0, k - 1)]), BONE_NAMES.index(bl[k])
        np.add.at(W[lo], sel, (c * (1 - bl_))[sel]); np.add.at(W[hi], sel, (c * bl_)[sel])
W /= np.maximum(W.sum(0), 1e-9)
E = np.array([e.vertices[:] for e in me.edges]); deg = np.bincount(E.ravel(), minlength=len(V)).astype(float)
for _ in range(8):  # diffuse over the surface: smooth bends instead of distance-field noise
    acc = np.zeros_like(W); np.add.at(acc.T, E[:, 0], W.T[E[:, 1]]); np.add.at(acc.T, E[:, 1], W.T[E[:, 0]])
    W = 0.5 * W + 0.5 * acc / np.maximum(deg, 1)
order = np.argsort(-W, 0); mask = np.zeros_like(W, dtype=bool); np.put_along_axis(mask, order[:4], True, 0)
W = np.where(mask, W, 0); W /= np.maximum(W.sum(0), 1e-9)
for bi, n in enumerate(BONE_NAMES):
    vg = body.vertex_groups.new(name=n)
    for vi in np.where(W[bi] > 1e-3)[0]: vg.add([int(vi)], float(W[bi, vi]), 'REPLACE')
body.parent = arm; body.modifiers.new('Armature', 'ARMATURE').object = arm
lap('rig')

# ------------------------------------------------------------------ face
FACE = SPEC.get('face', {})
HEAD = FACE.get('bone', 'head')
face_objs = []
def to_head(ob):
    bpy.context.view_layer.update(); mw = ob.matrix_world.copy()
    ob.parent = arm; ob.parent_type = 'BONE'; ob.parent_bone = HEAD; ob.matrix_world = mw
    face_objs.append(ob)
def obj_from_bm(bm, name, mat_list):
    m = bpy.data.meshes.new(name); bm.to_mesh(m); bm.free()
    for x in mat_list: m.materials.append(x)
    for p in m.polygons: p.use_smooth = True
    ob = bpy.data.objects.new(name, m); bpy.context.scene.collection.objects.link(ob); return ob
def frame(loc, fwd):
    """local -Y looks along fwd, local Z stays up, local X = the creature's left"""
    y = -fwd.normalized(); x = y.cross(Vector((0, 0, 1))).normalized(); z = x.cross(y)
    M = Matrix((x, y, z)).transposed().to_4x4(); M.translation = loc; return M
def ell(bm, r, mat, at=(0, 0, 0), seg=40, ring=24):
    g = bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=ring, radius=1)
    bmesh.ops.transform(bm, matrix=Matrix.Translation(Vector(at)) @ Matrix.Diagonal((*r, 1)), verts=g['verts'])
    for f in {f for v in g['verts'] for f in v.link_faces}: f.material_index = mat
    return g['verts']

ctr = FACE.get('center', [0, 0, 0])
eyes_spec = FACE.get('eyes')
if eyes_spec:
    st = eyes_spec.get('style', 'button')
    rx, ry = [v * S for v in eyes_spec['r']]; dz = eyes_spec.get('depth', eyes_spec['r'][0] * 0.45) * S
    gx, gy = eyes_spec.get('glint', [-0.35, 0.38])  # same offset on both eyes = one consistent light
    if st == 'button':
        emats = [material('Eyes', eyes_spec.get('color', '#121010'), 0.25, coat=0.6), material('Eyes · glint', '#FFFFFF', 0.2, emit=1.5)]
    else:
        iris = eyes_spec.get('iris', '#6B3A1E'); ring = '#%02X%02X%02X' % tuple(int(int(iris[i:i + 2], 16) * 0.35) for i in (1, 3, 5))
        emats = [material('Eyes · white', eyes_spec.get('sclera', '#F4EFE6'), 0.25, coat=1.0), material('Eyes · iris ring', ring, 0.2, coat=1.0),
                 material('Eyes · iris', iris, 0.2, coat=1.0), material('Eyes · pupil', '#0E0B0A', 0.15, coat=1.0), material('Eyes · glint', '#FFFFFF', 0.2, emit=1.5)]
    for side in (1, -1):
        ax, ay = eyes_spec['at']
        loc, nor = surface([side * ax, ay, ctr[2]], [0, 0, 1])
        # Look mostly forward (a slight toe-in), not along the skin normal: normal-aligned eyes on a round
        # head bulge sideways and read as wall-eyed. "front" blends normal (0) -> straight ahead (1).
        toe = math.radians(eyes_spec.get('toe_in', 4)) * -side
        ahead = Vector((math.sin(toe), -math.cos(toe), 0))
        fwd = nor.lerp(ahead, eyes_spec.get('front', 0.5)).normalized()
        center = loc - fwd * dz * eyes_spec.get('sink', 0.6)  # sunk into the skin, not stuck on top
        bm = bmesh.new()
        if st == 'button':
            ell(bm, (rx, dz, ry), 0)
            gs = eyes_spec.get('glint_size', 0.3)
            ell(bm, (rx * gs, dz * 0.12, ry * gs * 0.92), 1, (gx * rx, -dz * 0.93, gy * ry), 16, 10)
            if eyes_spec.get('glint2', True):
                ell(bm, (rx * 0.11, dz * 0.08, ry * 0.1), 1, (-gx * rx * 0.55, -dz * 0.97, -gy * ry * 0.6), 12, 8)
        else:
            # big iris (~85% of the eye) with a dark limbal ring and a large pupil reads alive; a small
            # iris in a ring of white reads startled or blank
            ell(bm, (rx, dz, ry), 0)
            ell(bm, (rx * 0.86, dz * 0.25, ry * 0.88), 1, (0, -dz * 0.84, 0))
            ell(bm, (rx * 0.74, dz * 0.26, ry * 0.76), 2, (0, -dz * 0.86, 0))
            ell(bm, (rx * 0.44, dz * 0.24, ry * 0.48), 3, (0, -dz * 0.9, 0))
            ell(bm, (rx * 0.2, dz * 0.1, ry * 0.18), 4, (gx * rx * 0.5, -dz * 1.08, gy * ry * 0.5), 16, 10)
        ob = obj_from_bm(bm, f'Eye_{"L" if side > 0 else "R"}', emats)
        ob.matrix_world = frame(center, fwd); to_head(ob)
nose = FACE.get('nose')
if nose:
    loc, nor = surface([nose['at'][0], nose['at'][1], ctr[2]], [0, 0, 1])
    bm = bmesh.new(); ell(bm, tuple(v * S for v in (nose['r'][0], nose['r'][2], nose['r'][1])), 0, seg=24, ring=12)
    ob = obj_from_bm(bm, 'Nose', [material('Nose', nose.get('color', '#1E1716'), 0.3)])
    ob.matrix_world = frame(loc, Vector((0, -1, 0))); to_head(ob)
mouth = FACE.get('mouth')
if mouth:
    w = mouth['width'] * S; k = mouth.get('curve', 0.3); th = mouth.get('thickness', mouth['width'] * 0.07) * S
    mx, my = mouth['at']; pts = []
    for i in range(33):
        u = -1 + 2 * i / 32; x = mx * S + u * w / 2
        y = my * S + (-k * w / 2 * abs(math.sin(math.pi * u)) if mouth.get('shape', 'cat') == 'cat' else k * w / 2 * (u * u - 1))
        loc, nor = surface([x / S, y / S, ctr[2]], [0, 0, 1]); pts.append(loc + nor * th * 0.1)
    cd = bpy.data.curves.new('Mouth', 'CURVE'); cd.dimensions = '3D'; cd.bevel_depth = th / 2; cd.bevel_resolution = 3; cd.use_fill_caps = True
    sp = cd.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts): sp.points[i].co = (*p, 1)
    mo = bpy.data.objects.new('Mouth', cd); bpy.context.scene.collection.objects.link(mo); cd.materials.append(material('Mouth', mouth.get('color', '#3A2224'), 0.6))
    for o in bpy.context.selected_objects: o.select_set(False)
    bpy.context.view_layer.objects.active = mo; mo.select_set(True); bpy.ops.object.convert(target='MESH'); mo = bpy.context.active_object
    for p in mo.data.polygons: p.use_smooth = True
    to_head(mo)
lap('face')

# ------------------------------------------------------------------ save, review renders, export
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, FILE + '.blend'))
sc = bpy.context.scene; sc.render.engine = 'BLENDER_EEVEE'; sc.render.resolution_x = sc.render.resolution_y = 600
sc.render.film_transparent = True; sc.view_settings.view_transform = 'Standard'
wd = bpy.data.worlds.new('W'); sc.world = wd; wd.use_nodes = True
wd.node_tree.nodes['Background'].inputs['Color'].default_value = (0.8, 0.82, 0.86, 1); wd.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.9
sun = bpy.data.objects.new('Sun', bpy.data.lights.new('Sun', 'SUN')); sun.data.energy = 3.0; sun.data.angle = 0.3
sun.rotation_euler = (math.radians(40), 0, math.radians(-25)); sc.collection.objects.link(sun)
cam = bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.type = 'ORTHO'  # framed on the projected bounds, so a render lines up with a cropped reference
bpy.context.view_layer.update()
P = np.array([o.matrix_world @ v.co for o in [body] + face_objs for v in o.data.vertices])
lo, hi = Vector(P.min(0)), Vector(P.max(0)); mid = (lo + hi) / 2
def shot(name, az, el):
    a, e = math.radians(az), math.radians(el)
    back = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    rot = (-back).to_track_quat('-Z', 'Y'); right, up = rot @ Vector((1, 0, 0)), rot @ Vector((0, 1, 0))
    pr, pu = P @ np.array(right), P @ np.array(up)
    cx, cy = (pr.min() + pr.max()) / 2, (pu.min() + pu.max()) / 2
    cam.data.ortho_scale = max(pr.max() - pr.min(), pu.max() - pu.min()) / 0.8
    cam.location = right * cx + up * cy + back * (back.dot(mid) + 3 * (hi - lo).length)
    cam.rotation_euler = rot.to_euler(); cam.data.clip_end = 10 * (hi - lo).length + 10
    sc.render.filepath = os.path.join(OUT, name + '.png'); bpy.ops.render.render(write_still=True)
    return os.path.join(OUT, name + '.png')
review = SPEC.get('review', [{'name': 'front', 'az': 0, 'el': 5}, {'name': 'three_quarter', 'az': 35, 'el': 12}, {'name': 'side', 'az': 90, 'el': 5}, {'name': 'back', 'az': 160, 'el': 15}])
files = [shot(v['name'], v['az'], v['el']) for v in review]
# contact sheet (white background), with the reference first when given
def load_px(path, size):
    im = bpy.data.images.load(path); im.scale(size, size)
    a = np.array(im.pixels[:]).reshape(size, size, 4); bpy.data.images.remove(im)
    return a[:, :, :3] * a[:, :, 3:4] + (1 - a[:, :, 3:4])  # over white
tiles = ([load_px(REF, 400)] if REF else []) + [load_px(f, 400) for f in files]
sheet = np.concatenate(tiles, axis=1)
img = bpy.data.images.new('sheet', sheet.shape[1], sheet.shape[0])
img.pixels = np.concatenate([sheet, np.ones(sheet.shape[:2] + (1,))], axis=2).ravel()
img.filepath_raw = os.path.join(OUT, 'sheet.png'); img.file_format = 'PNG'; img.save()
lap('renders')

for o in bpy.context.selected_objects: o.select_set(False)
for o in [body, arm] + face_objs: o.select_set(True)
glb = os.path.join(OUT, FILE + '.glb')
bpy.ops.export_scene.gltf(filepath=glb, export_format='GLB', use_selection=True, export_yup=True, export_apply=False, export_skins=True,
                          export_animations=False, export_lights=False, export_cameras=False, export_draco_mesh_compression_enable=True)
lap('export')
print('REPORT ' + json.dumps({'raw_tris': raw_tris, 'tris': sum(len(p.vertices) - 2 for p in me.polygons), 'voxel_mm': round(VOXEL * 1000, 2),
      'size_m': [round(x, 3) for x in (hi - lo)], 'bones': len(BONES), 'glb_kb': round(os.path.getsize(glb) / 1024), 'timings': timings}))
