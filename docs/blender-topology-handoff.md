# Blender Topology Fix — Handoff (2026-12-18)

Status: **investigation + tooling done, fix not implemented yet**. Nothing in `src/` has been changed.
Git: branch `main`, last code commit `03a64e4`; handoff tooling + this doc committed as the save point right after it.

## Goal
The runtime-generated skin mesh has bad topology/geometry. Reference geometry exists locally (not in `INDEX.md`) and Blender 5.3.1 is installed. Wanted: fix the generated skin topology, verified somehow (vision/Blender/browser), committing locally as save points.

## Blender + MCP setup (done)
- Blender 5.3.1: `D:/IDE/Blender/blender-5.3.1-windows-x64/blender.exe` (not on PATH).
- Addon "MCP for Blender" (ahujasid, v2.3 upstream) in `%APPDATA%/Blender Foundation/Blender/5.3/scripts/addons/blender_mcp.py`. Updated from protocol 19 → **addon 2.9 / protocol 22** via `uvx mcp-for-blender install-addon` to match server 1.30.0.
- **Addon preference port is 9877**, not the default 9876 (`port` pref saved as 9877; `auto_start_server=true`, bind `localhost`).
- WorkBuddy MCP config `C:/Users/fatty/.workbuddy/mcp.json` (outside repo):
  ```json
  {"mcpServers": {"blender": {"command": "C:\\Users\\fatty\\.local\\bin\\uvx.exe",
    "args": ["mcp-for-blender", "--port", "9877"]}}}
  ```
  Verified stdio `initialize` / `tools/list` / `get_addon_status` (up_to_date, protocol 22). Native MCP tools only show up after restarting WorkBuddy; in-session use the bridge below.
- Bridge CLI (no MCP needed): `tools/blender/blender-rpc.mjs` — `ping | info | obj <name> | exec "<py>" | exec --file - | shot <png> [--max N] | raw '<json>'`, default port 9877.
- Helper scripts: `tools/blender/import_live_skin.py` (imports the dumped live skin JSONs at X=12/15/18 into the open scene as `LIVE current_fat*_muscle*`), `tools/blender/focus_view.py` (reads `.playwright-cli/blender/view_params.json`: `only`/`targets`, `loc`, `dist`, `rot`, `color`, `wire`).
- Launch GUI (background task): `blender.exe "D:/Project/tissue-sim-demo/research/body-reference/body-reference-work.blend"`. Headless works too (`blender.exe -b file.blend --python-expr ...`).
- The open Blender scene currently contains unsaved `LIVE ...` objects. Do **not** Ctrl+S over `body-reference-work.blend` unless intended; the file is the user's working copy (tracked? it is local/ignored per its README).

Pitfalls hit:
- WorkBuddy sandbox denies `reg.exe` registry queries; use paths instead.
- Git Bash heredocs with inline single quotes inside `node ... exec` sometimes fail (`unexpected EOF`); write python to a file and use `--file`.
- MCP addon port ≠ server default: always pass `--port 9877`.

## Reference geometry (not in INDEX)
- Bought Daz/G8-based models: `D:/DazContent/The Brute 8.blend`, `The Brute 8 with Maxx.blend`, `The Brute 8 Maxx Comparison.blend`, `Genesis 8 Brute Maxx Comparison.blend`, `fresh-body-reference-imports.blend`; Daz content in `D:/DazContent/Content`, import addon `import_daz` installed.
- All share the same Daz Genesis 8 Male base mesh: **16,384 verts / 16,196 all-quad polys**, 167 vertex groups, 188-bone armature, UV `Base Male`, modifiers ARMATURE+SUBSURF (levels 1/2 or 1/4). Shape keys: `FBMPortly`, `FBMBodybuilderSize`, `FBMTheBrute8`, `FHMTheBrute8`, `FBMMAXX…`, 89 total in the sanitized work file (mostly facial JCMs).
- `research/body-reference/body-reference-work.blend`: 4 sanitized copies at X=0/3/6/9 (`Base - 0% Fat 0% Muscle`, `Character - 15% Fat 100% Muscle`, `45% Fat 110% Muscle`, `100% Fat 110% Muscle`), custom props `Portly`, `Bodybuilder Size`, `Character Control`. Export script `export_body_references.py`; README explains ownership. Four GLBs are its exports (`*.glb`).
- Prototype exploration artifacts + metrics: `.playwright-cli/skin-topology/` (wireframe PNGs `wire/*.png`, `ref-topology.json`, etc.).

## What the production skin pipeline currently does
- `src/anatomy/skinEnvelope.ts` (`buildEnvelopedSkinSurface`): builds procedural muscle+fat SDF → Surface Nets (`extractSurfaceNetsMesh`, target positions used only as fit reference) → `fitSkinTopologyTemplate(...)` (line ~1133) → zone classification → returns positions/indices/zones.
- `src/anatomy/skinTopologyFit.ts` (557 lines, untouched): template data from `skinTopologyTemplateData.ts` = **5,160 verts / 10,316 tris, 5,158 quads reconstructed, closed genus-0**. Fit = RBF blend of 4 reference states (`REFERENCE_ANCHORS [0,0],[0.15,1],[0.45,1.1],[1,1.1]`) → `skeletalBlendPositions` (segment LBS to app A-pose joints) → 24 iters of {nearest-vertex forward pulls from Surface Nets target samples (stride 2) + SDF-grid trilinear Newton projection (backward weight 1.5)} + 2 Laplacian displacement smooths → 10 tangential relax pass + SDF reproject. No edge-length/area regularization, no fold/inversion rejection.
- Template generator `tools/skin-topology/buildSkinTemplate.mjs`: crops reference GLB to `y∈[0.15,1.55], |x|≤0.525`, keeps quad pairs, **caps 5 cut loops with triangle fans**.
- Downstream consumes generic positions/indices: `skinMesh.ts`, `skinMeshVertexBindings.ts`, voxelizer, fascia, `skinStretchCoupling`, physics — topology-agnostic.

## Measured baseline (fresh, `bun tools/skin-topology/dumpCurrentSkin.ts --presets "1,1;0,0;2,2" --out .playwright-cli/skin-topology/live`)
| preset | verts | edge mm mean/median/max/p95 | min-angle p05 | <15° | >120° | dihedral p95 / >30° | build ms |
|---|---|---|---|---|---|---|---|
| 0/0 | 5160 | 18.4 / 17.6 / 111.2 / 28.9 | 18.45° | 3.3% | 4.2% | 32.8° / 5.9% | 2471 |
| 1/1 | 5160 | 25.8 / 25.35 / 97.0 / 41.0 | 11.46° | 6.5% | 7.7% | 37.5° / 6.1% | 3340 |
| 2/2 | 5160 | 39.2 / 37.5 / 255.5 / 71.5 | 3.95° | 23.2% | 25.8% | 86.0° / 15.9% | 4053 |

Valence (same all presets, from template): quad-graph hist `{2:12, 3:158, 4:4859, 5:126, 9:2, 14:2, 22:1}`; valence max 44 — these are the **fan-cap pole vertices** (44/22/14-valent) plus 12 valence-2 corners. Topology is unchanged by fit (94.2% valence-4).

Visual evidence:
- `.playwright-cli/blender/live_1_1_close.png`: wireframe at 1/1 — heavily skewed/crossing triangles, pinch at armpits/hips/navel.
- `.playwright-cli/blender/live_2_2.png`: 200/200 — arms/legs collapsed into stubby blobs, navel pinch hole, folds.
- `.playwright-cli/blender/live_0_0.png`: lean looks acceptable in silhouette but has shading artifacts at shoulders/chest/calves.
- Reference (clean quad loops): `ref_four.png` (4 states), `.playwright-cli/blender/open.png`.

## Diagnosis / hypotheses
1. **Template cap topology defect** (asset): 5 cropped loops are closed with triangle fans → giant valence poles (44/22/14), 12 valence-2 corners, 158 valence-3. Fix: close loops in Blender with proper quad caps / rework crop (e.g., Grid Fill on neck/wrist/ankle loops) and regenerate `skinTopologyTemplateData.ts`; or export a new template from Blender.
2. **Runtime fit warps geometry badly** (main issue): nearest-vertex pull + pure Laplacian displacement smoothing + weak tangential relax has no local-shape preservation, so at high fat/muscle the template collapses, folds, and creates slanted triangles. Candidate fixes:
   - Better initial map (closest point on target surface, not nearest vertex; or volumetric/grid-based displacement).
   - ARAP / edge-length-preserving iterative projection (project → tangential relax with edge-length weighting → re-project), fold/inversion detection with rollback, normal-consistent projection, progressive schedule.
   - Possibly lower reliance on SDF target at extreme 2/2 where procedural body differs hugely from reference (reference max Portly=1.0; app supports up to 2.0) — consider extrapolated reference states / Blender-authored additional shape-key states for 1.5/2.0.
   - Alternative architecture (bigger): use reference-blended + skeleton LBS as shape source (already clean), apply only small SDF residual; or author a proper morphable Blender asset with shape keys exported to runtime.
3. Verification ideas: metrics via `dumpCurrentSkin.ts` (per-preset table above), plus Blender visual check via bridge (`import_live_skin.py` + `focus_view.py` + `shot`); optionally browser via `tools/inspect-sim.mjs` / live-page. No automated reward loop built yet.

## Suggested next steps
1. Reproduce a debug loop: dump stages (target Surface Nets vs skeletal-blend vs final fitted) and view in Blender. `buildEnvelopedSkinSurface` is exported; target only lives inside it, so add a temporary debug return/option if needed.
2. Fix template caps (Blender quad caps → regenerate template asset) and verify template metrics (no high-valence poles; valence-2 count).
3. Improve `fitSkinTopologyTemplate` with shape-preserving regularized projection; re-run dump metrics until 1/1 has ~0 low-angle tris, no long edges, ~no folds; check 0/0 & 2/2; visual check in Blender.
4. `git commit` after each working save point. Update `docs/skin-topology-plan.md`, `ARCHITECTURE.md`, `INDEX.md` when the approach changes.

## Scratch artifacts (ignored by git)
`.playwright-cli/skin-topology/live/` (fresh dumps + summary), `.playwright-cli/blender/` (screenshots, params, scripts copies), `.workbuddy/memory/2026-12-18.md`.
