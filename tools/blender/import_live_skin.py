import bpy, json, os

BASE = r'D:/Project/tissue-sim-demo/.playwright-cli/skin-topology/live'
SPECS = [
    ('current_fat100_muscle100.json', 12.0),
    ('current_fat0_muscle0.json', 15.0),
    ('current_fat200_muscle200.json', 18.0),
]
coll = bpy.data.collections.get('SomaLive') or bpy.data.collections.new('SomaLive')
if coll.name not in bpy.context.scene.collection.children:
    bpy.context.scene.collection.children.link(coll)
mat = bpy.data.materials.get('LiveSkinMat') or bpy.data.materials.new('LiveSkinMat')
mat.diffuse_color = (0.75, 0.5, 0.45, 1)

for fn, x in SPECS:
    d = json.load(open(os.path.join(BASE, fn), encoding='utf8'))
    name = 'LIVE ' + fn[:-5]
    old = bpy.data.objects.get(name)
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    pos = d['positions']
    idx = d['indices']
    verts = [(pos[i * 3] + x, -pos[i * 3 + 2], pos[i * 3 + 1]) for i in range(len(pos) // 3)]
    faces = [(idx[i], idx[i + 1], idx[i + 2]) for i in range(0, len(idx), 3)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    for poly in me.polygons:
        poly.use_smooth = True
    me.materials.append(mat)
    print(name, len(verts), len(faces))
