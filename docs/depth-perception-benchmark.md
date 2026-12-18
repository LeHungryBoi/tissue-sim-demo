# Depth perception view — blind subagent benchmark

Date: 2026-12-19 · Bench: `.playwright-cli/depth_bench/` · Sheets: `benchmark_sheet.png`, `shortlist_sheet.png`

## Method

- **Scene / camera**: `QUAD G4 1/1`, 3/4 perspective (the same camera as the shading lab), 1574×1022 output (1574×896 render + 126 px legend strip added above, never overlaid).
- **Variants (8)**, each mapped to a randomized blind folder (no variant name or colormap name exposed to the agent):
  1. `thermal` — first version (near bright cream → amber → coral → magenta → violet → deep blue far)
  2. `spectrum` — 14-stop multi-hue prism ramp (second version)
  3. `turbo` — rainbow-like red→yellow→green→cyan→blue→violet
  4. `viridis` — perceptually uniform yellow→green→teal→purple
  5. `bands8` — 8 flat color bands, 0.10 m each
  6. `gray` — white near → dark gray far
  7. `coolwarm` — amber → coral → cream → sky → navy
  8. `spectrum + 0.05 m contours` — multi-hue ramp with thin depth isolines every 5 cm
- **Agent protocol**: one fresh-context general-purpose subagent per variant, blind to all other variants and files. Each got only its own depth image + the same neutral clay landmark map (`probe_map.png`, no depth colors). Same prompt for all: 10 forced-choice relative pairs (which landmark is nearer), 4 absolute distance estimates (m) from the legend, and four 1–10 ratings, plus a free comment.
- **Ground truth**: sampled from the z-buffer at fixed landmark pixels (median of a 13×13 patch):
  L forearm 2.161 m · chest 2.242 m · L shoulder 2.293 m · L thigh 2.326 m · L shin 2.422 m · R shoulder 2.471 m · neck 2.491 m · R thigh 2.536 m · R shin 2.673 m · R forearm 2.723 m · R hand 2.742 m · belly 2.278 m.
  Relative pairs had depth gaps of 0.13–0.56 m.
- **Limitation**: n = 1 agent per variant (a single subject per image), so differences of 1–2 cm / 1 rating point are indicative, not statistically significant. The forced-choice relative set saturated (all 8 agents 10/10), so it does not discriminate between encodings; absolute estimates, ratings and palette separability do.
- **Palette separability** (objective, independent of agents): CIEDE76 (CIE76 Lab ΔE) on 1 cm depth steps over the 2.15–2.70 m body range; "levels" = greedy count of steps with ΔE ≥ 10 over the full 2.1–2.9 m legend.

## Results

Sorted by absolute-estimate error (lower is better):

| Variant | Relative pairs | MAE (cm) | RMSE (cm) | Ratings rel / legend / color-sep / overall | Levels (ΔE≥10) | ΔE/cm median | Verdict |
|---|---|---|---|---|---|---|---|
| **Viridis** | 10/10 | **2.22** | **2.41** | 8 / **7** / 7 / **8** | 21 | 2.53 | Best estimate error + best overall rating; torso band compressed (agent) |
| Grayscale | 10/10 | 2.78 | 2.88 | 6 / 5 / 5 / 6 | 7 | 0.79 | **Filtered out** — only a few gray levels, lowest ratings |
| **Spectrum 14-hue (v2)** | 10/10 | 3.53 | 3.84 | 8 / 6 / 8 / 7 | 41 | 5.12 | Most color levels on paper, but mid-torso hues close; user finds it confusing |
| **Cool-warm diverging** | 10/10 | 3.77 | 3.97 | 8 / 6 / 7 / 7 | 24 | 2.70 | Clear warm→cool order; white band near 2.5 m can read like a highlight |
| **Turbo rainbow** | 10/10 | 3.78 | 3.94 | 8 / 6 / 8 / 7 | 32 | 4.44 | Vivid; orange→yellow stretch visually compressed |
| **Spectrum + 0.05 m contours** | 10/10 | 3.78 | 3.84 | 8 / 5 / 7 / 7 | 41 | 5.12 | Same coarse scores as spectrum; contours help local relief but agent did not credit them |
| **Thermal (v1)** | 10/10 | 4.03 | 4.18 | 8 / 6 / 8 / 7 | 22 | 2.79 | Human-preferred first version; simple warm→cool order; mid orange/red/magenta close |
| 8 bands (0.1 m steps) | 10/10 | 5.92 | 7.63 | 8 / 6 / 7 / 7 | 8 | 0.00 | **Filtered out** — flat bands make precise distances hard (R shin error +13.7 cm) |

Answer key check: all agents returned the correct nearer landmark for all 10 pairs (both 5-A / 5-B balanced option sets). So the relative comparison task is easy in every encoding tested — color granularity matters for **fine/absolute** depth reading, not for coarse front/back order.

### What the agents actually said

- **Thermal**: "Smooth yellow-orange-red-magenta-purple ramp separates near vs far well, but adjacent mid-range hues (orange/red vs magenta) are close... hundredth-meter precision is hard."
- **Spectrum**: "Rainbow gradient continuous; torso shoulder/neck/chest color differences small; absolute meters need careful legend matching."
- **Turbo**: "Orange-to-yellow stretch visually compressed; near absolute meters hard to pin down; far-side ordering easy."
- **Viridis**: "Separates yellow near arm from blue-purple far limbs clearly; torso/neck sit in a compressed yellow-green-to-teal band (~2.25–2.45 m), ±0.05 m there."
- **Cool-warm**: "Near/far ordering obvious; white band near 2.5 m reads like a highlight; orange-red near steps subtle."
- **Grayscale**: "Only a few gray levels for nearby landmarks; absolute meter readings rough."
- **Bands8**: "Broad flat color bands make precise distances hard."
- **Contours**: "Most of the torso sits in a narrow green-cyan band (~2.25–2.31 m), subtle; arms/legs high contrast."

## Interpretation

1. **More colors ≠ better read.** `spectrum` and `turbo` have the highest objective ΔE/cm and level counts (41 / 32 levels), but did not produce the best estimates or ratings — and the user's eye read the spectrum version as "blending" because cycling hue removes the natural near-warm / far-cool ordering. The subjective separation comes from an ordered ramp, not just ΔE.
2. **Viridis** is the measurable leader in this run: lowest MAE (2.22 cm), highest legend-ease (7) and overall (8), 21 distinguishable levels over 0.8 m. Its weakness is a visually narrow middle band (torso/neck ~2.25–2.45 m), echoed by the agent and visible in the image.
3. **Thermal (v1)** remains the human-preferred intuitive ramp; its absolute error (4.03 cm) is within about 1.8 cm of viridis and its color-separation rating matches the best (8). If the goal is a human eyeballing form, it is a defensible default; if the goal is quantitative reading of the strip, viridis has the edge.
4. **Contours** did not improve the coarse numerical score, but clearly help local depth relief (0.05 m isolines): keep as an optional overlay (`--contours 0.05`) rather than a separate palette.
5. **Filtered out**: `gray` (lowest marks, only 7 luminance levels) and `bands8` (quantization error, worst MAE 5.92 cm / R shin +13.7 cm). Also no toon shadings anywhere in the active set.

## Recommendation

- **Keep for the depth view**: `thermal` (default, human-intuitive first version), `viridis` (best blind-agent estimate/overall score), `coolwarm` (alternate warm/cool), and `spectrum + contours` as an optional relief/diagnostic view.
- **Drop**: `gray`, `bands8`; keep `turbo` only as a reference. `spectrum` (v2 alone) is redundant with the contour variant and is the one the user found confusing.
- Shortlist sheet: `.playwright-cli/depth_bench/shortlist_sheet.png`; full evidence sheet: `.playwright-cli/depth_bench/benchmark_sheet.png`; raw variant renders: `.playwright-cli/depth_bench/raw/`.

## Repro

```bash
# variants were rendered with tools/blender/depth_perception.py from depth_scene.json:
#   thermal / spectrum / turbo / viridis / bands8 / gray / coolwarm
#   spectrum with --contours 0.05
# blind folders: .playwright-cli/depth_bench/agents/{a7f3,b2e9,c5d1,d8a4,e1c6,f4b8,g6e2,h3d7}/
# mapping: .playwright-cli/depth_bench/mapping.json ; scores: results.json ; sheets: make_report_assets.py
```


## Follow-up (fast A/B glance)

Two user-requested edits to the benchmark winner `viridis`: replace near yellow with red (`redviridis`), then replace the dull teal/slate mid-band between green and purple with vivid cyan/electric blue (`redvivid`). One fast fresh-context subagent saw both side by side: **B = `redvivid` 9/10 vs A = `viridis` 7/10** ("stronger warm/cool contrast; near/far arms and legs easier to distinguish"). **Final depth palette: `redvivid` (default in `depth_perception.py`).** Final render: `.playwright-cli/depth_bench/raw/redvivid.png`.
