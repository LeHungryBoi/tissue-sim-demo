/**
 * Body-weight drift fixture generator.
 *
 * Computes the total / muscle / fat / bone mass and a per-region muscle+fat
 * breakdown on a fixed (fat, muscle) grid, then writes it to
 * tests/fixtures/body-weight-reference.json. Run only when a geometry change is
 * intentional; the invariant test compares current output against this file.
 *
 * Usage:  npx tsx tools/snapshot-body-weight.ts [--out path]
 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { evaluateBodyWeightBenchmark } from '../src/anatomy/bodyWeight';

export const BODY_WEIGHT_GRID = [0, 0.1, 2.0] as const;
export const VOXEL_PITCH = 0.02;

const here = dirname(fileURLToPath(import.meta.url));
const defaultOut = resolve(here, '../tests/fixtures/body-weight-reference.json');

function round(value: number, digits = 3): number {
  const f = 10 ** digits;
  return Math.round(value * f) / f;
}

export function buildSnapshot() {
  const cells = [];
  for (const fat of BODY_WEIGHT_GRID) {
    for (const muscle of BODY_WEIGHT_GRID) {
      const r = evaluateBodyWeightBenchmark(fat, muscle, VOXEL_PITCH);
      cells.push({
        bodyFat: fat,
        muscleMass: muscle,
        totalKg: round(r.totalBodyWeightKg),
        muscleKg: round(r.muscleMassKg),
        fatKg: round(r.fatMassKg),
        boneKg: round(r.boneMassKg),
      });
    }
  }
  return {
    generator: 'tools/snapshot-body-weight.ts',
    voxelPitch: VOXEL_PITCH,
    densities: { fatKgM3: 916, muscleKgM3: 1060, boneKgM3: 1850 },
    grid: BODY_WEIGHT_GRID,
    cells,
  };
}

function main() {
  const outArg = process.argv.indexOf('--out');
  const out = outArg >= 0 ? resolve(process.argv[outArg + 1]) : defaultOut;
  const snapshot = buildSnapshot();
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, JSON.stringify(snapshot, null, 2) + '\n', 'utf8');
  console.log(`Wrote ${snapshot.cells.length} cells to ${out}`);
  for (const c of snapshot.cells) {
    console.log(
      `fat=${c.bodyFat} muscle=${c.muscleMass}  total=${c.totalKg}kg muscle=${c.muscleKg}kg fat=${c.fatKg}kg bone=${c.boneKg}kg`,
    );
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
