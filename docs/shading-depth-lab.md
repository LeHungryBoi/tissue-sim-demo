# Blender shading & depth-perception lab

Date: 2026-12-19 (updated after user review) · Blender 5.3.1 live GUI (MCP addon port 9877) · subject `QUAD G4 1/1`, 3/4 perspective, same camera and material.

## Shading: reviewed recommendation

The first pass captured all **6 Studio lights**, all **27 MatCaps** and **Flat** (36 modes, `.playwright-cli/blender/shading/`). After reviewing them, only a curated set is kept in `.playwright-cli/blender/shading_curated/contact_sheet.png` (12 modes, 4×3, larger tiles).

### Use these

| Role | Mode | Why |
|---|---|---|
| **Primary (static depth/form)** | **MatCap `clay_studio`** | Neutral, soft matte clay; smooth, readable relief with no specular glare. Reviewer: "looks pretty good." Fits depth/spatial perception best overall. |
| **Motion & subtle highlights** | **MatCap `basic_dark`** | Dark matte body with bright specular ridges; catches reflections and small surface motion (jiggle/swing, breathing, poke) very clearly. Also highlights all subtle forms. |
| Clay family variants | MatCap `clay_warm`, `clay_brown`, `clay_green` | Same soft matte shading; warm/brown/green tint. `clay_studio` remains the most neutral. |
| Neutral matte alternates | MatCap `ceramic_dark`, `basic_grey`, `basic_bright` | Lower-gloss neutral looks; `ceramic_dark` is darker with a bright specular shoulder, useful for ridge spotting. |
| Strong directional relief | MatCap `basic_side` | Strong single side light; dramatic relief, slightly glossy/tinted — careful it can exaggerate grooves. |
| Real-light comparison | Studio `Default`, `basic.sl`, `outdoor.sl` | Clean Workbench studio lights with no cavity/shadow overlays; usable reference but weaker depth read than clay materials. |

### Removed after review (do not prefer)

- **Toon** `toon_dark`, `toon_light`: banded ramp, useless for our purposes — gone.
- **`pearl`** (too shiny; not generally useful for depth/spatial perception), `resin`, `red_wax`, `hard_surface_*`, `ceramic_lightbulb`, `metal_*`, `fullmetal`, `brush_thumbnail_preview`: glossy/reflective toy looks, highlights dominate.
- **`check_*`**: debug patterns (reflection/normal/gradient/rim) — not for depth. (See `check_normal+y` note below: exists and is documented, just not part of the depth set.)
- **Studio `rim.sl`** (confusing), **`studio.sl`** (lacks depth perception), **`paint.sl`** (bad).
- **Any cavity / cavity+shadow variant**: looked weird on skin — do not enable cavity/shadow overlays for default inspection.
- Flat: silhouette only.

Note: Workbench Studio/MatCap lighting is **camera-space** (fixed like a headlamp while orbiting), not a world-fixed key light. No cavity/shadow overlays; keep `specular` on (helps material form read).

### `MatCap check_normal+y` (exists — known built-in diagnostic)

Blender ships **`check_normal+y.exr`**, a MatCap that renders **view-space surface normals as RGB** (not a lit material). It exists in the standard MATCAP list and was captured as `.playwright-cli/blender/shading/matcap_check_normal_y.png` (32 px/° tangent: outward-facing surfaces encode normals; e.g. right-facing pink, up green, left cyan). It is not a depth/relief shading, but agents should know it is available as a quick **normal-direction / fold / twisted-normal diagnostic** (useful for spotting flipped normals, mis-oriented patches, or seam discontinuities; same family: `check_gradient`, `check_reflection_*`, `check_rim_*`). Excluded from the curated depth set, kept here so it is not forgotten.

## Depth-perception view (multi-colour update)

Pipeline: `tools/blender/dump_depth_scene.py` (live viewport `view_matrix`, lens, viewport size, visible world-space triangles → `.playwright-cli/blender/depth_scene.json`) → `tools/blender/depth_perception.py` (numpy z-buffer, 2× supersample, perspective-correct barycentrics, **Euclidean distance from camera in metres**; legend strip added above the image, never overlaid).

Colormaps available: `thermal` (default — first version, near warm cream → amber → coral → magenta → violet → deep blue far), `viridis`, `turbo`, `coolwarm`, `spectrum` (14-stop prism), `bands8`, `gray`; optional `--contours 0.05` adds depth isolines. A blind subagent benchmark (8 fresh agents, one per variant) found all encodings 10/10 on coarse relative pairs; absolute estimates/ratings favoured `viridis` (MAE 2.22 cm, overall 8/10), while the first `thermal` ramp stayed human-preferred (intuitive near-warm/far-cool order; overall 7/10). `gray` and `bands8` were filtered out (few levels / worst error 5.92 cm). See `docs/depth-perception-benchmark.md` and `.playwright-cli/depth_bench/` (`benchmark_sheet.png`, `shortlist_sheet.png`).

- Reference renders: `.playwright-cli/blender/shading/depth_spectrum.png` (spectrum variant, legend `2.10–2.90 m`, measured surface range 2.13–2.875 m); shortlist sheet `.playwright-cli/depth_bench/shortlist_sheet.png`.
- What it does well: global depth layering, occlusion order, which limb is front/back, quantitative distance reading from the top strip.
- Limitation: cm-scale local relief is still only a few percent of a 0.8 m range; even rich hue ramps leave abs/creases subtle. Use `--contours 0.05` or shading alongside for local form; keep depth as a complementary quantitative check.

## Tooling / repro

- `tools/blender/focus_view.py`: optional shading params in `.playwright-cli/blender/view_params.json` — `light` (`STUDIO|MATCAP|FLAT`), `studio_light`, `color_type`, `cavity`, `cavity_type`, `curvature_ridge`, `curvature_valley`, `cavity_ridge`, `cavity_valley`, `shadow`, `specular`, `outline`, `xray`, `xray_alpha`, `backface_culling`, `background`.
- `tools/blender/shading_sheet.mjs --config .playwright-cli/blender/shade_curated.json` → curated sheet (12 modes). Full 36-mode lab configs remain in `.playwright-cli/blender/shade_lab.json` for reference.
- Live gallery is left at full `QUAD G4` front view using **MatCap `clay_studio`** (no cavity/shadow).

```bash
# curated shading sheet
node tools/blender/shading_sheet.mjs --config .playwright-cli/blender/shade_curated.json

# depth view (multi-hue spectrum default)
node tools/blender/blender-rpc.mjs exec --file tools/blender/dump_depth_scene.py
python tools/blender/depth_perception.py --colormap spectrum \
  --out .playwright-cli/blender/shading/depth_spectrum.png \
  --title "Depth perception view" \
  --subtitle "QUAD G4 1/1  ·  3/4 perspective  ·  colour = distance from camera (m)"
```

Projection gotcha: Blender's 3D viewport fits the 36 mm sensor to viewport **height** (`f_px = lens/36 × H`); using width zoomed/cropped the depth image ~1.76× relative to the viewport screenshot.
