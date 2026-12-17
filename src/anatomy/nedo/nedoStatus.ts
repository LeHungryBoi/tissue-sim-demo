/*
 * Purpose: Single gate and wording for the implementation status of the NeDO solver path.
 * Inputs: None.
 * Outputs: NEDO_SOLVER_ENABLED, NEDO_STATUS_LABEL, NEDO_STATUS_NOTE.
 * The NeDO integration is currently marked non-functional (skin vertices glitch out).
 * Flip NEDO_SOLVER_ENABLED back to true once the soft-body output is fixed.
 */
export const NEDO_SOLVER_ENABLED: boolean = false;

export const NEDO_STATUS_LABEL = 'NeDO (not working)';

export const NEDO_STATUS_NOTE =
  'NeDO is currently marked as not working: skin vertices glitch out in the soft-body path. XPBD drives the soft tissue instead.';
