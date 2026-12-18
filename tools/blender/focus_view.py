import bpy, json, math, os
from mathutils import Euler

PARAMS = r'D:/Project/tissue-sim-demo/.playwright-cli/blender/view_params.json'
ROTS = {
    'front': (math.radians(90), 0, 0),
    'back': (math.radians(90), 0, math.radians(180)),
    'left': (math.radians(90), 0, math.radians(-90)),
    'right': (math.radians(90), 0, math.radians(90)),
    'threeq': (math.radians(85), 0, math.radians(-35)),
    'top': (0, 0, 0),
}

p = json.load(open(PARAMS, encoding='utf8'))
targets = p.get('targets')
if targets is not None:
    for o in bpy.context.scene.objects:
        if o.type in ('MESH', 'ARMATURE'):
            o.hide_set(not (o.name in targets))
if p.get('only') is not None:
    for o in bpy.context.scene.objects:
        if o.type in ('MESH', 'ARMATURE'):
            o.hide_set(o.name != p['only'])

area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
sp = area.spaces.active
r = sp.region_3d
r.view_perspective = p.get('persp', 'ORTHO')
r.view_location = p.get('loc', [0, 0, 0.8])
r.view_distance = p.get('dist', 2.0)
r.view_rotation = Euler(ROTS[p.get('rot', 'front')], 'XYZ').to_quaternion()
sp.shading.type = 'SOLID'
sp.shading.light = p.get('light', 'STUDIO')
if 'studio_light' in p:
    try:
        sp.shading.studio_light = p['studio_light']
    except Exception as exc:
        print('BAD_STUDIO_LIGHT', p['studio_light'], exc)
if 'color_type' in p:
    sp.shading.color_type = p['color_type']
if 'matcolor' in p:
    if p.get('matcolor'):
        sp.shading.color_type = 'MATERIAL'
    elif 'color' in p:
        sp.shading.color_type = 'SINGLE'
        sp.shading.single_color = p['color']
elif 'color' in p:
    sp.shading.color_type = 'SINGLE'
    sp.shading.single_color = p['color']
# Optional solid-shading cues (cavity / shadows / specular / outline / xray / background)
_sh = sp.shading
for key, attr, cast in (
    ('cavity', 'show_cavity', bool),
    ('cavity_type', 'cavity_type', str),
    ('curvature_ridge', 'curvature_ridge_factor', float),
    ('curvature_valley', 'curvature_valley_factor', float),
    ('cavity_ridge', 'cavity_ridge_factor', float),
    ('cavity_valley', 'cavity_valley_factor', float),
    ('shadow', 'show_shadows', bool),
    ('specular', 'show_specular_highlight', bool),
    ('outline', 'show_object_outline', bool),
    ('xray', 'show_xray', bool),
    ('xray_alpha', 'xray_alpha', float),
    ('backface_culling', 'show_backface_culling', bool),
):
    if key in p:
        try:
            setattr(_sh, attr, cast(p[key]))
        except Exception as exc:
            print('shade skip', key, exc)
if 'background' in p:
    try:
        _sh.background_type = 'VIEWPORT'
        _sh.background_color = tuple(p['background'])
    except Exception as exc:
        print('shade skip background', exc)
sp.overlay.show_wireframes = bool(p.get('wire', False))
sp.overlay.wireframe_threshold = 1.0
sp.overlay.show_floor = False
sp.overlay.show_axis_x = False
sp.overlay.show_axis_y = False
try:
    r.update()
except Exception:
    pass
try:
    bpy.ops.wm.redraw_timer(type='DRAW', iterations=1)
except Exception:
    pass
print('view', r.view_location[:], r.view_distance)
