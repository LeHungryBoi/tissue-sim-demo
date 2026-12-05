# SomaForge 3D

**Procedural Anatomy & Tissue Studio**

[🚀 Open the Live Demo](https://lehungryboi.github.io/tissue-sim-demo/)

[🏃 Open the Run Around Demo](https://lehungryboi.github.io/tissue-sim-demo/run.html)

[🔬 Open the Tissue Visual Test Bench](https://lehungryboi.github.io/tissue-sim-demo/visual.html)

[⚖️ Open the Side-by-Side Comparison Bench](https://lehungryboi.github.io/tissue-sim-demo/compare.html)

SomaForge 3D is an interactive 3D anatomy editor for exploring and shaping the skeletal, muscular, skin, and subcutaneous-fat layers of a procedural human model.

## Classic version

The complete pre-refactor version is preserved as a standalone snapshot in [`classic/`](classic/), copied from [commit `71d3f72`](https://github.com/LeHungryBoi/tissue-sim-demo/commit/71d3f72d7df8560077f558151adba069890c5d74). It includes the original source, UI, assets, package manifest and lockfile, build configuration, and deployment workflow.

To run the classic version locally:

```bash
cd classic
npm install
npm run dev
```

Build it with `npm run build`. The snapshot is intentionally kept separate from the current codebase.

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
