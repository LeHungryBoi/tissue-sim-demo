/*
 * Purpose: Aggregates the regional muscle template builders into one baseline list.
 * Inputs: None; calls the upper/arm/lower body template builders.
 * Outputs: MuscleDef[] baseline templates anchored in station order.
 * To change regional muscle catalogues, edit musclePresetsUpper.ts; not this file.
 */
import { buildArmMuscleTemplates } from './musclePresetsArm';
import { buildLowerBodyMuscleTemplates } from './musclePresetsLower';
import { buildUpperBodyMuscleTemplates } from './musclePresetsUpper';
import type { MuscleDef } from './types';

/**
 * Z-Anatomy calibrated baseline (10% setting) écorché muscle stations:
 * 109 bilateral pairs + 1 midline (Thoracic Diaphragm) = 219 muscles across all 10 anatomical regions
 * within the C4 neck, wrist, and ankle cutoffs.
 *
 * Low-setting (0%) shrinks these toward Z-Anatomy's slim contours; high-setting (10%..200%) generalizes
 * muscular hypertrophy artistically while preserving joint-crossing `distalBoneId` attachments.
 *
 * IMPORTANT INVARIANT: For every cross-joint muscle (`distalBoneId` defined), `stations[0]` MUST be
 * the attachment end nearest `boneId`, and `stations[last]` MUST be the end nearest `distalBoneId`
 * so DQS blending and Poisson stretch ratios orient accurately during articulation.
 */
export function buildBaselineMuscleTemplates(): MuscleDef[] {
  return [
    ...buildUpperBodyMuscleTemplates(),
    ...buildArmMuscleTemplates(),
    ...buildLowerBodyMuscleTemplates(),
  ];
}
