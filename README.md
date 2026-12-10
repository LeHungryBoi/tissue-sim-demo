# SomaForge 3D

**Procedural Anatomy & Tissue Studio**

[🚀 Open the Live Demo](https://lehungryboi.github.io/tissue-sim-demo/)

[🏃 Open the Run Around Demo](https://lehungryboi.github.io/tissue-sim-demo/run.html)

[🔬 Open the Tissue Visual Test Bench](https://lehungryboi.github.io/tissue-sim-demo/visual.html)

[⚖️ Open the Side-by-Side Comparison Bench](https://lehungryboi.github.io/tissue-sim-demo/compare.html)

SomaForge 3D is an interactive 3D anatomy editor for exploring and shaping the skeletal, muscular, skin, and subcutaneous-fat layers of a procedural human model.

## Visual test bench

Open `/visual.html` to inspect the same anatomy renderer with repeatable camera presets and downloadable screenshots. It can isolate the skin SDF from muscle relief, disable the skin bump map, compare standard and dense Surface Nets extraction, inspect wireframe topology, and freeze the run rig at a selected phase.

Use the same view and camera when comparing captures. Rebuild after changing SDF, resolution, smoothing, body-fat, or muscle-mass settings.

## Run locally

```bash
npm install
npm run dev
```

Vite prints the local development URL in the terminal.

## Production build

```bash
npm run build
```

The production site is built and deployed to GitHub Pages automatically whenever changes are pushed to `main`.

## CPU benchmark

```bash
npm run bench
```

Show benchmark options:

```bash
npm run bench -- --help
```

Run a larger benchmark across every preset and both fat solvers:

```bash
npm run bench -- --presets all --solver both --frames 50
```
