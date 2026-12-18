/*
 * Quad-flow wireframe indices for the paired-triangle skin mesh.
 *
 * The skin mesh is stored as triangle pairs (two triangles per reference quad). Drawing every
 * triangle edge makes the wireframe overlay show each quad's diagonal, which reads as a
 * triangle soup. This helper drops the shared diagonal inside each pair and keeps only the
 * four quad-boundary edges, so the overlay shows the actual quad topology (as in Blender's
 * quad wireframe of the reference model). Unpaired triangles fall back to their three edges.
 */

/** Returns a line-segment index list (2 indices per segment) for the quad wireframe. */
export function buildQuadWireSegmentIndices(indices: Uint32Array): Uint32Array {
  const out: number[] = [];
  const triCount = Math.floor(indices.length / 3);
  let t = 0;
  while (t < triCount) {
    if (t + 1 < triCount) {
      const a0 = indices[t * 3], a1 = indices[t * 3 + 1], a2 = indices[t * 3 + 2];
      const b0 = indices[(t + 1) * 3], b1 = indices[(t + 1) * 3 + 1], b2 = indices[(t + 1) * 3 + 2];
      // Shared diagonal: the two vertices present in both triangles of the pair.
      let s0 = -1, s1 = -1;
      for (const a of [a0, a1, a2]) {
        for (const b of [b0, b1, b2]) {
          if (a === b && a !== s0 && a !== s1) {
            if (s0 < 0) s0 = a;
            else s1 = a;
          }
        }
      }
      if (s1 >= 0) {
        const emit = (p: number, q: number): void => {
          const isDiagonal = (p === s0 && q === s1) || (p === s1 && q === s0);
          if (!isDiagonal) out.push(p, q);
        };
        const emitTriEdges = (x: number, y: number, z: number): void => {
          emit(x, y);
          emit(y, z);
          emit(z, x);
        };
        emitTriEdges(a0, a1, a2);
        emitTriEdges(b0, b1, b2);
        t += 2;
        continue;
      }
    }
    // Unpaired triangle: emit all three edges.
    const p0 = indices[t * 3], p1 = indices[t * 3 + 1], p2 = indices[t * 3 + 2];
    out.push(p0, p1, p1, p2, p2, p0);
    t += 1;
  }
  return Uint32Array.from(out);
}
