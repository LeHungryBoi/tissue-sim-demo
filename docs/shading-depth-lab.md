# Blender shading & depth-perception lab

Date: 2026-12-18 · Blender 5.3.1 live GUI (MCP addon port 9877) · subject `QUAD G4 1/1`, 3/4 perspective, same camera and material.

## Question

Which Blender solid-shading mode is easiest for an agent/human to read **depth and form** on the generated skin meshes, and does a per-pixel **distance-from-camera colour map** (with a legend strip above the image) help?

## Shading matrix

Captured the same view under every installed Workbench light:

- **6 Studio lights** (`Default`, `basic.sl`, `outdoor.sl`, `paint.sl`, `rim.sl`, `studio.sl`) + two `cavity (BOTH) + shadow` variants;
- **27 MatCaps** (`basic_*`, `ceramic_*`, `clay_*`, `pearl`, `resin`, `fullmetal`, `metal_*`, `hard_surface_*`, `check_*`, `toon_*`, `brush_thumbnail_preview`, `red_wax`);
- **Flat**.

Contact sheet: `.playwright-cli/blender/shading/contact_sheet.png` (36 modes). Larger finalists: `.playwright-cli/blender/shading_finalists/contact_sheet.png`.

### What reads best

| Rank | Mode | Notes |
|---|---|---|
| **1 (recommended default)** | **Studio `studio.sl` + cavity `BOTH` + shadows** | Neutral, consistent form shading; cavity darkens creases/valleys (abs, sternum, groin, under-pec) and lifts ridges; clear silhouette and overlap order. Best all-round depth read. |
| 2 | Studio `Default` + cavity + shadows | Almost as good, slightly softer highlights/less edge separation than `studio.sl`. |
| 3 | MatCap `clay_studio` + cavity + shadows | Soft neutral clay; most flattering/least clinical. Less micro-contrast than Studio; good for sculpting feel, weaker for cut/crease inspection. |
| 4 | MatCap `basic_side` | Strong single side light → very sculptural, unmistakable relief direction; copper tint + glossy specular and hard side falloff can exaggerate/hide grooves. |
| — | Studio plain / `paint.sl` / `outdoor.sl` | No cavity: soft, creases wash out. |
| — | Studio `rim.sl` | Too dark/flat on the body core. |
| — | MatCap `pearl`, `ceramic_*`, `hard_surface_*`, metals | Glossy specular hotspots dominate; reflective/too shiny, poor for judging anatomy. |
| — | MatCap `check_*`, `toon_*` | Debug patterns / banded toon ramps — not for form. |
| — | Flat | No shading at all — silhouette only. |

Takeaway: enable **cavity (BOTH) + shadows + specular** on Studio `studio.sl`; keep `MatCap clay_studio` as an alternate clay look. All Workbench Studio/MatCap lighting is view-space (fixed to the camera), so it reads like a headlamp while orbiting, not a world-fixed key light.

## Depth-perception view (user idea)

- Blender has no built-in viewport "false colour by camera distance", so the pipeline is:
  1. `tools/blender/dump_depth_scene.py` — from the live 3D viewport, dumps `region_3d.view_matrix`, lens, viewport size and world-space triangles of visible meshes to `.playwright-cli/blender/depth_scene.json`.
  2. `tools/blender/depth_perception.py` — numpy z-buffer rasterizer (2× supersample, perspective-correct barycentrics, **Euclidean distance from the camera in metres**), colormapped (near = warm cream → orange → magenta → blue = far), and composed with a **separate legend strip added above the image** (title, gradient bar, `NEAR`/`FAR`, tick labels in metres, nice-rounded range).
- Result for the test view: `.playwright-cli/blender/shading/depth_thermal.png` (also `depth_viridis.png`). Camera-to-surface distance spans **2.13–2.875 m**; legend auto-picks **2.1–2.9 m**, 0.1 m ticks.
- Projection gotcha found while calibrating: the Blender 3D viewport fits the 36 mm sensor to the **viewport height** (`f_px = lens/36 * H`), not width — using width zoomed/cropped the depth render ~1.76× relative to the viewport screenshot.

### Assessment

- **Works well for global space/depth**: near/far layering, occlusion order, which limb is in front, and absolute distance read instantly (near left arm/leg bright warm; far right arm/leg cool violet). The top legend strip makes the colors quantitative without covering the render.
- **Weak for local form**: the whole body spans ~0.75 m of camera distance while muscle/crease relief is ~1–3 cm; on a 0.8 m colour bar that is only ~2–4% of the ramp, so abs/ribs/groin nearly vanish in the pure depth image. It complements, but cannot replace, shading for judging curvature/detail.
- Best use: an on-demand **depth check / spatial ruler** alongside the recommended Studio+cavity shading. If local relief must be read from depth, the next step would be a hybrid (depth tint × shading luminance) or true surface-normal / curvature view, not a pure distance map.

## Repro

```bash
# 1) shading matrix (writes .playwright-cli/blender/shading/*.png + contact_sheet.png)
node .playwright-cli/blender/make_shade_cfg.mjs
node tools/blender/shading_sheet.mjs

# 2) depth view (after focus_view.py has framed the live viewport)
node tools/blender/blender-rpc.mjs exec --file tools/blender/focus_view.py
node tools/blender/blender-rpc.mjs exec --file tools/blender/dump_depth_scene.py
python tools/blender/depth_perception.py --colormap thermal --out .playwright-cli/blender/shading/depth_thermal.png \
  --title "Depth perception view" --subtitle "QUAD G4 1/1  ·  3/4 perspective  ·  colour = distance from camera (m)"

# custom subset of modes
node tools/blender/shading_sheet.mjs --config .playwright-cli/blender/shade_finalists.json
```

`focus_view.py` now accepts optional shading params in `view_params.json`: `light` (`STUDIO|MATCAP|FLAT`), `studio_light`, `color_type`, `cavity`, `cavity_type`, `curvature_ridge`, `curvature_valley`, `cavity_ridge`, `cavity_valley`, `shadow`, `specular`, `outline`, `xray`, `xray_alpha`, `backface_culling`, `background`.
