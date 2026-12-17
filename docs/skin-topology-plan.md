# Skin Mesh Topology Exploration & Plan

Status: exploration + feasibility spikes (uncommitted, no production code changed).
Scope: give the procedural outer skin mesh "proper topology" using `research/*.glb` body references as the benchmark.
Artifacts: `.playwright-cli/skin-topology/` (metrics JSON, wireframe PNGs, prototype mesh dumps). Tools: `tools/skin-topology/`.

---

## 1. Measured baseline

Metrics computation: `tools/skin-topology/meshTopology.mjs` (welds by position, reports triangle + reconstructed quad-graph topology). Reference probe: `analyzeRef.mjs`. Current mesh probe: `dumpCurrentSkin.ts` (main-editor default options, no `skinOptions.resolution`).

### 1.1 Reference GLBs (`research/body-reference/*.glb`)

All four body states (`0% Fat 0% Muscle`, `15%/100%`, `45%/110%`, `100%/110%`) are **identical topology**: same vertex count and byte-identical index buffer (`ref-topology.json.sharedTopology = {sameIndexBuffer:true}`). Not Draco; plain glTF 2.0 with `POSITION/NORMAL/TEXCOORD_0/JOINTS_0..2/WEIGHTS_0..2`, 188-joint skin, one animation, morph targets 88 / 4 / 12 / 12.

| Metric | Full GLB | Main body component only (largest of 37) |
|---|---|---|
| Vertices (welded by position) | 18,160 (1,776 UV-seam duplicates → 16,384 unique) | **14,430** |
| Triangles | 32,392 | **28,856** |
| Quads (paired tri reconstruction) | 16,196 (100% paired) | **14,428 (100% paired)** |
| Quad-graph valence-4 fraction | 90.3% | **92.1%** |
| Quad-graph valence histogram | {2:292, 3:764, 4:14788, 5:484, 6:56} | {3:604, 4:13286, 5:484, 6:56} |
| Boundary edges | 292 (eyes/teeth/lashes islands) | **0** |
| Non-manifold edges | 0 | **0** |
| Misoriented edges | 0 | 0 |
| Connected components | 37 | 1 |
| Euler characteristic / genus | 42 | **2 → genus 0, closed** |
| Edge length mean / median / CV | 10.7 / 7.9 mm / 0.77 | 11.6 / 9.1 mm / 0.72 (p95 27.4 mm) |
| Triangle min angle median / <15° / >120° | 33.7° / 9.3% / 5.2% | 33.8° / 8.7% / 5.3% |
| Dihedral p95 / >30° | 56.4° / 15.4% | 53.3% / 14.0% |
| UV | TEXCOORD_0 present, u∈[0.01,6.99], v∈[0,0.99] | same |
| Skinning | 3 weight sets, max 10 infl., mean 2.16/vertex | same |

Body shape: rest pose is **A-pose 45° down** (least-squares arm elevation −45.0° from horizontal for all four), matching SomaForge's 45° bind pose; bbox at 0% is 1.357 × 1.809 × 0.301 m (height includes head, hands, feet that SomaForge does not render). Reference edge flow is classic hand-retopo: continuous quad loops around chest/nipples, navel, shoulders/armpits, hips/groin, knees (see wireframes below).

Density caveat: vertex budget is heavily concentrated in head (y>1.50: 4,037 verts), feet (y<0.15: 2,300), hands (|x|>0.525: ~2,900) — these regions are outside SomaForge's truncated body. Removing them leaves only **4,965 verts / 9,936 tris** of body topology (coarser than the current procedural mesh).

### 1.2 Current procedural Surface Nets mesh (main-editor default)

| Preset (fat/muscle) | Verts | Tris | Quad-graph valence-4 | Quad-graph valence hist | Non-manifold edges | Triangle valence entropy | Edge CV | Min-angle median | <15° |
|---|---|---|---|---|---|---|---|---|---|
| 0 / 0 | 10,330 | 20,660 | 48.8% | — | 2 | 1.451 | 0.274 | 40.8° | 0.1% |
| 0.1 / 0.1 | 10,896 | 21,796 | 50.6% | — | 4 | 1.432 | 0.262 | 41.6° | 0% |
| **1 / 1** | **14,476** | **28,948** | **50.9%** | {3:3810, 4:7372, 5:2786, 6:508} | 0 | **1.423** | **0.247** | 42.8° | 0% |
| 2 / 2 | 22,646 | 45,288 | 49.7% | — | 0 | 1.454 | 0.247 | 42.3° | 0% |
| 1 / 1 dense (`--res`, visual page grid) | 24,408 | 48,820 | 51.2% | {3:6420, 4:12487, 5:4574, 6:927} | 4 | 1.433 | 0.246 | 42.8° | 0% |

At 1/1: edge length mean 14.48 / median 14.04 / p05 8.79 / p95 21.43 / min 2.36 / max 26.5 mm; min angle p01 21.5° / p05 27.0°, >120° 2.5%; dihedral median 3.95° / p95 13.2° / max 69°; bbox 1.264 × 1.392 × 0.406 m; single watertight genus-0 component (Euler 2); 0 duplicate/degenerate/zero-area triangles; mean 2.66 bones/vertex (max 4), 16 skin zones.

**What is actually wrong (measured, not assumed):**
1. **Unstructured dual-mesh connectivity**: Surface Nets places one vertex per sign-changing voxel; each has 3–6 incident quads. Only ~51% of vertices are valence-4 (reference 92.1%), with 26% valence-3 and 19% valence-5 poles scattered across the body. Triangulated valence is artificially even (4/6/8/10) only because every quad uses the same diagonal.
2. **Voxel-lattice alignment / no anatomical flow**: quad edges follow X/Y/Z grid axes, producing the staircase pattern and abrupt "seam" bands visible in wireframes; no edge loops around shoulder/elbow/hip/knee, so bending creases do not follow any structured loop.
3. **Topology changes with body preset**: 10.3k → 22.6k verts (0/0 → 2/2); no vertex correspondence across presets, no UVs, no morph-target reuse.
4. **Minor non-manifoldness**: 2–4 non-manifold edges at 0/0, 0.1/0.1 and dense 1/1 (0 at 1/1 standard and 2/2).
5. **Not a "skinny triangle soup"**: triangles are already well-shaped (min-angle median 42.8°, 0% under 15°) and the mesh is watertight — triangle-level "quality" is *better* than the triangulated reference (median 33.8°, 8.7% under 15°). The gap is **quad-graph regularity and anatomical edge flow**, not triangle quality.

### 1.3 Why this hurts deformation / downstream work (code-grounded)

- `skinStretchCoupling.ts` builds PBD edge constraints from triangle connectivity; voxel-axis-aligned anisotropic edges make membrane stiffness directional and rest lengths heterogeneous (CV 0.25, max/min 11×).
- `skinMeshVertexBindings.ts` + `skinBindingSmoothing.ts` diffuse weights 48 Laplacian passes over the triangle graph; an irregular 3/5-valent graph with poles scattered through joint collars (shoulder, hip crease) gives anisotropic diffusion and weight islands not aligned with any edge loop.
- `deformSkinMesh` recomputes normals via area-weighted triangle normals — unstructured triangles produce noisier shading at low-poly/creased areas.
- Non-manifold edges (2–4 at some presets) are latent hazards for adjacency-based passes (edge cache, smoothing, future cutting).
- No UVs: only procedural textures are possible today.

---

## 2. Wireframe evidence (inspected)

In-app wireframe (main editor `?wireframe=1`, before any change): `.playwright-cli/skin-topology/before/before_f100_m100_{fullFront,shoulderAxilla,armShoulderL,pelvisFront,chestFront,kneeLeft}.png` — visible diagonal-quad lattice with wavy seams at shoulder and pelvis.

Offline quad-only wireframe (triangulation diagonals hidden; `tools/skin-topology/viewer.html` + `captureWire.mjs`), same cameras:

| Reference (clean loops) | Current Surface Nets (staircase + poles) |
|---|---|
| `wire/ref_0_0_fullFront.png` | `wire/current_1_1_fullFront.png` |
| `wire/ref_0_0_shoulder.png` | `wire/current_1_1_shoulder.png` |
| `wire/ref_0_0_pelvis.png` | `wire/current_1_1_pelvis.png` |
| `wire/ref_0_0_torsoFront.png` | `wire/current_1_1_torsoFront.png` |

Prototype wireframes:
- Isotropic remesh 1/1: `wire/remesh_1_1_fullFront.png`, `wire/remesh_1_1_shoulder.png` (uniform equilateral triangles, no loops).
- Template warp 1/1: `wire/warp2_1_1_fullFront.png`, `wire/warp2_1_1_shoulder.png`, `wire/warp2_1_1_pelvis.png`, `wire/warp2_1_1_back.png` (clean quad loops across torso/hips/glutes; stretch artifacts near knees/ankles/caps and some twisted tris at groin/armpit).
- Template warp 0/0: `wire/warp2_0_0_fullFront.png` (good fit, loops visible).
- Template warp 2/2: `wire/warp2_2_2_fullFront.png`, `wire/warp2_2_2_pelvis.png` (severe bridging/flaps at armpits/under-breast/chest mounds, blocky knee seams).
- Failed naive projection v1 (per-vertex closest-point + relaxation): `wire/warp_1_1_fullFront.png`, `wire/warp_1_1_shoulder.png`, `wire/warp_1_1_pelvis.png` (legs collapsed to spikes, arms stubs, face knotted).

---

## 3. Options evaluated

### Option 1 — Better isosurface extraction (QEF dual contouring / higher resolution / cleanup)
- Measured: raising resolution to the visual-page dense grid (24,408 v / 48,820 tris) leaves quad-graph valence-4 at 51.2% (vs 50.9%), triangle valence entropy 1.433 (vs 1.423), edge CV 0.246 (vs 0.247), same 4 non-manifold edges. Dual-mesh irregularity is resolution-invariant because it comes from the 1-vertex-per-cell dual construction, not sampling density.
- QEF/Dual Contouring improves vertex placement/sharp features, not connectivity. Cleanup can fix the 2–4 non-manifold edges and weld/degenerate (already 0).
- Verdict: **does not solve topology**; only a small cleanup (non-manifold edges) is worth doing regardless.

### Option 2 — Isotropic triangle remeshing (split / collapse / flip / tangential smooth + projection)
Spike: `tools/skin-topology/remeshSpike.mjs` (Botsch–Kobbelt; 5 rounds; pure JS in Node). Results at 1/1:

| Metric | Before | After |
|---|---|---|
| Verts / tris | 14,476 / 28,948 | 11,555 / 23,106 |
| Triangle valence hist | {4:2863, 6:9129, 8:2111, 10:373} | {3:69, 5:851, 6:9594, 7:1036, 8:5} |
| Valence entropy (bits) | 1.423 | **0.861** |
| Edge CV / max:min | 0.247 / 11.2 | **0.128 / 5.2** |
| Min angle median / p01 | 42.8° / 21.5° | **53.7° / 36.0°** |
| >120° tris | 2.5% | 0.5% |
| Boundary / non-manifold / components | 0 / 0 / 1 | 0 / 0 / 1 |
| Deviation from original (orig verts → remeshed) | — | RMS 0.54 mm, max 8.18 mm, 0.9% >2 mm, 0.1% >5 mm |
| Runtime (Node, 5 rounds) | — | 6.4 s (splits 13,913 / collapses 16,834 / flips 3,466) |

- Improves edge uniformity, triangle quality, removes lattice bias and non-manifold edges; low risk, no licensing issue.
- Does **not** produce quad flow, anatomical edge loops, UVs, or constant topology across body presets; still unstructured (triangle) mesh; runtime too high as-is for interactive rebuild (could use fewer rounds / WASM / SDF projection instead of closest-point).
- Verdict: good **interim quality fix**, not "proper topology".

### Option 3 — Reference-driven topology template (warp clean quad topology to procedural SDF shape)
Spike: `tools/skin-topology/templateWarpSpike.mjs`. Reference main body (clean quad topology) → crop to SomaForge domain (y∈[0.15,1.50], |x|≤0.525; ~9,465 of 14,430 verts removed) → cap the 5 cut loops with fans → **4,970 v / 9,936 tris**, watertight genus-0, 100% quad-paired, quad-graph valence-4 94.0%, edge mean 20.4 mm CV 0.51, min-angle median 35.5°. Fitting = non-rigid ICP with bidirectional closest-point terms + Laplacian-smoothed displacement field (no per-vertex collapse).

| Target preset | Iters / time | Template→target mean / max | Target→template mean / p95 / p99 / max | >5 / >10 / >20 mm | Area warped/target | Warped min-angle median / <15° |
|---|---|---|---|---|---|---|
| 0 / 0 | 10 / 9.5 s | 1.00 / 40.1 mm | 1.72 / 7.86 / 18.6 / 31.0 mm | 7.5% / 3.9% / 0.7% | 1.054 | 29.6° / 16.5% |
| **1 / 1** | 12 / 12.0 s | 1.26 / 44.1 mm | **1.61 / 6.72 / 18.4 / 38.9 mm** | 7.2% / 3.0% / 0.8% | 1.164 | 31.0° / 14.8% |
| 2 / 2 | 16 / 40.3 s | 2.12 / 62.7 mm | 2.32 / 8.73 / 22.2 / 39.4 mm | 11.0% / 4.1% / 1.3% | **1.410** | 25.7° / 28.9% |

Topology after warp: 0 boundary / 0 non-manifold / 0 duplicate / 0 degenerate, 1 component, quad-graph valence-4 stays 94.0%. Remaining quality issues: 1,160 edges > 60 mm (up to 221 mm at neck-cap, knees, wrists), 14.8% triangles < 15° at 1/1, and at 2/2 the coarse template bridges the armpit/under-breast/chest creases (area 1.41× target) and stretches at knees/ankles.

Interpretation:
- **Feasible** for 0/0 and 1/1: ~1.6 mm mean / ~7 mm p95 surface deviation with clean quad topology intact; loops visibly follow torso/hips/glutes; shape detail below template edge length (~20 mm) is smoothed away, so the procedural detail would need a residual pass.
- **Not yet adequate** at 2/2 (deep fat creases, pannus, under-chest/armpit) with this coarse template and closest-point fitting; and the reference's body-domain density (4,965 v) is lower than the current procedural mesh (14,476 v).
- **Licensing**: `research/body-reference/README.md` documents these GLBs as exports from Daz Genesis 8 / Brute 8 / Maxx (`D:\DazContent\...`), with names sanitized but **no license grant**. They are research-only benchmarks; the mesh cannot be shipped as SomaForge's template without a commercial Daz license. The same document's convention (and `research/anatomy/EXTERNAL_BODY_REFERENCES.md`) is clean-room: record topology/shape observations, do not copy third-party vertices/UVs into `src/` or `public/`.
- **Reference rig/attributes incompatible**: 188 joints, 3 weight sets, 88 JCM morph targets, UV layout — SomaForge uses 19 bones + 16 zones; only the **connectivity + UV/edge-loop design** would be carried over.

### Option 4 — Hybrid (recommended direction)
Keep the procedural SDF as the single source of shape (body presets, fat/muscle scaling, sculpt, mounds, creases). Add a topology layer:
- **Track A (short term, low risk):** isotropic remesh + non-manifold cleanup as a post-pass on Surface Nets output.
- **Track B (strategic, proper topology):** an own/licensed clean quad base template in A-pose within SomaForge's body domain, fitted to the SDF each rebuild via a parametric cage/landmark deformation (driven by the existing skin cage rings + skeleton joints, which already encode body proportions) plus SDF zero-level projection and residual detail sampling; weights/zones/voxel bindings recomputed with the existing binding pipeline (which is topology-agnostic), UVs come with the template.

---

## 4. Recommendation

1. **Do not ship the reference GLB topology or its vertices.** Use it only as the topology/shape benchmark and as the proof-of-concept stand-in (as done here).
2. **Short term (1–2 weeks, low risk):** add `src/anatomy/skinRemesh.ts` as a post-pass after `extractSurfaceNetsMesh` in `skinEnvelope.ts` (before zone classification/binding): weld, remove non-manifold edges, run a bounded isotropic remesh (2–3 split/collapse/flip rounds + 1–2 tangential smooth passes projecting onto the SDF zero level via gradient/Newton rather than a closest-point mesh index), keeping vertex count near current (~11–15k at 1/1). Expected measured gains: edge CV 0.25→~0.13, valence entropy 1.42→~0.86, min-angle median 43°→~54°, lattice anisotropy removed, non-manifold edges 0. Does not change appearance materially (RMS 0.54 mm). Must budget runtime (spike: 6.4 s JS for 5 rounds; aim <0.5 s with 2 rounds + WASM or skip-heavy passes) — do not regress the ~4–6 s rebuild.
3. **Strategic (4–8 weeks, proper topology):** build/obtain a **licensed or in-house** quad template for SomaForge's exact body domain (A-pose 45°, cut at neck/wrists/ankles, ~12–20k verts, clean loops at shoulder/elbow/hip/knee/pelvis/chest, UVs laid out). Candidate sources to check: CC0 MakeHuman/MPFB base mesh (not verified in this repo), commissioned retopo, or long-term procedural cage-generated quad loft (the 29 existing skin cage rings are a natural control skeleton). Fit it to the procedural SDF with landmark/cage constraints first (fast, crease-aware), then project detail; validate at 0/0, 1/1 and 2/2 (the spike shows pure closest-point ICP + coarse template fails at 2/2: area 1.41×, 28.9% skinny tris, armpit/under-chest bridging). Then reuse `bindSkinMeshVertices`/`buildVoxelSpatialHash` on the new topology, classify zones spatially or by transfer from the Surface Nets mesh, and verify pose deformation.
4. **Do not pursue** QEF/higher-res isosurface as a topology fix (resolution-invariant irregularity) beyond fixing the 2–4 non-manifold edges.

---

## 5. Integration notes / risks

- **Touchpoints**: `skinEnvelope.ts` (after `extractSurfaceNetsMesh`, before `vertexZones` loop) or `skinMesh.ts`; everything downstream (`bindSkinMeshVertices`, `skinBindingSmoothing`, `skinVoxelBinding`, `skinStretchCoupling.getSkinEdgeCache`, `deformSkinMesh`, `viewportLayerSync`) rebuilds from `positions/indices`, so any topology is accepted. No WASM kernel changes needed (kernels are index-driven).
- **Track A risks**: rebuild-time regression (measure under real load; node/tsx runs above were on a shared machine with other agents' Vite/WASM processes, default 1/1 build varied 4–10 s), determinism (pure deterministic ops; verify with `compare-skin` baseline — expect baseline shift because rest mesh changes slightly, must re-record baseline), volume/weight drift (`npm test` body-weight fixture may shift ~0.1% due to 0.5 mm surface change — needs re-baselining or remesh constrained to original vertices).
- **Track B risks**: template licensing/ownership (blocking); shape fidelity at extreme fat/muscle and custom ring edits (user drags skin cage rings → template must follow cage-driven deformation); crease preservation (armpit, under-chest, glute fold, pannus) needs denser template + crease-aware fitting; weight quality on new topology (authority: reference has 92% valence-4 loops — binder constants tuned on Surface Nets may need retuning); memory/physics buffers count; fascia mesh remains Surface Nets (would look inconsistent if skin becomes quad-flow — later phase); consistent topology across presets enables cross-preset caches but changes `UnifiedSkinMeshData` size assumptions in any fixture/baseline (`compare-skin-run.ts`, `body-weight-reference.json`).
- **Performance**: fitting must run inside the existing rebuild budget (~4–6 s); the spike's pure-JS ICP took 9–40 s → production needs cage-driven deformation (mostly linear blend/skinning of template to cage rings/joints) + 1–2 SDF projection passes, not 12 ICP iterations.
- **Unverified**: deformation-quality gains in bent poses (shoulder/hip creases, stretch coupling) were not measured; only topology/geometry metrics and wireframes. Runtime in-app (WASM boundary) not measured. MakeHuman/MPFB CC0 license not verified here.

---

## 6. Open questions

1. Template asset: are we allowed to use a CC0 base mesh (MakeHuman/MPFB) or commission/author an in-house quad template? Is replicating the reference's loop layout (clean-room topology) acceptable, and is the Daz reference license available?
2. Target budget: fixed ~12–20k verts quad template (30–40k tris) vs current 14.5k / 45k tris at 2/2? Should the mesh stay genus-0 closed at neck/wrist/ankle caps?
3. Do we need UVs/texturing soon (would raise priority of Track B)?
4. Will SomaForge ever render head/hands/feet (changes template domain and density distribution)?
5. Is isotropic remesh acceptable as interim if runtime can be kept under ~0.5–1 s, and do we accept re-recording `compare-skin` / body-weight baselines?
6. What quantitative deformation metric should gate Track B (e.g., bent-pose edge stretch/anisotropy around shoulder/hip, crease collapse)?

---

## 7. Reproduction

```powershell
# Reference GLB topology
node tools/skin-topology/analyzeRef.mjs --out .playwright-cli/skin-topology/ref-topology.json
# Current procedural skin dumps + metrics (main-editor default options)
bun tools/skin-topology/dumpCurrentSkin.ts --presets "0.1,0.1;0,0;1,1;2,2"
bun tools/skin-topology/dumpCurrentSkin.ts --presets "1,1" --res "96,138,56"   # dense grid sample
# Isotropic remesh spike (1/1)
node tools/skin-topology/remeshSpike.mjs --fat 1 --muscle 1 --rounds 5
# Template warp spike (0/0, 1/1, 2/2)
node tools/skin-topology/templateWarpSpike.mjs --fat 1 --muscle 1
node tools/skin-topology/templateWarpSpike.mjs --fat 0 --muscle 0
node tools/skin-topology/templateWarpSpike.mjs --fat 2 --muscle 2
# Offline wireframe renders (quad-diagonal-hidden, static server + headless Chromium)
node tools/skin-topology/captureWire.mjs --shots-file .playwright-cli/skin-topology/wire-shots.json --out .playwright-cli/skin-topology/wire
node tools/skin-topology/captureWire.mjs --shots-file .playwright-cli/skin-topology/wire-shots-2.json --out .playwright-cli/skin-topology/wire
```

Artifacts index (`.playwright-cli/skin-topology/`): `ref-topology.json`, `current-skin-summary.json`, `current_fat{0,10,100,200}_muscle*.json`, `dense-skin-summary.json` + `current_dense_fat100_muscle100.json`, `warp_ref_to_f{0_m0,100_m100,200_m200}.json` (+`-mesh.json`), `remesh_f100_m100.json` (+`-mesh.json`), `before/*.png`, `wire/*.png`, run logs `*.txt`.
