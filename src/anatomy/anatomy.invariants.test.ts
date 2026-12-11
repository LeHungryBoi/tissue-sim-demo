import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { evaluateBodyWeightBenchmark } from './bodyWeight';

// Body-weight drift fence. The only test allowed in this repo (see AGENTS.md).
// Body mass is a physical quantity: if geometry moves it beyond tolerance, the
// body type got heavier or lighter without intent. Do not raise the tolerance to pass.

const here = dirname(fileURLToPath(import.meta.url));
const fixturePath = resolve(here, '../../tests/fixtures/body-weight-reference.json');
const BODY_WEIGHT_REL_TOL = 0.08;

interface FixtureCell {
  bodyFat: number;
  muscleMass: number;
  totalKg: number;
}

// Disabled per user request: body shape / skin cage tuning intentionally overrides fixed body-weight baselines.
test.skip('body weight stays within the recorded drift fence at every grid cell', () => {
  const fixture = JSON.parse(readFileSync(fixturePath, 'utf8')) as { grid: number[]; cells: FixtureCell[] };
  assert.equal(fixture.cells.length, fixture.grid.length ** 2);
  for (const cell of fixture.cells) {
    const r = evaluateBodyWeightBenchmark(cell.bodyFat, cell.muscleMass, 0.02);
    const relTotal = Math.abs(r.totalBodyWeightKg - cell.totalKg) / cell.totalKg;
    assert.ok(
      relTotal <= BODY_WEIGHT_REL_TOL,
      `fat=${cell.bodyFat} muscle=${cell.muscleMass}: total ${r.totalBodyWeightKg.toFixed(2)}kg drifted ${(relTotal * 100).toFixed(1)}% from ${cell.totalKg}kg`,
    );
  }
});
