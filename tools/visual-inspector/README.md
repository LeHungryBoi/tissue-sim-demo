# Visual Inspector

A repository-local browser harness for running Tissue Sim and inspecting its actual WebGL output.

The renderer starts the Vite app, captures the normal application and the deterministic /visual.html anatomy inspection bench, switches the mesh between skin, muscle, skeleton, and combined views, and saves screenshots plus browser diagnostics under artifacts/visual-inspector/.

The GitHub Actions workflow runs the same harness on a hosted Ubuntu runner and uploads the screenshots as an artifact.
