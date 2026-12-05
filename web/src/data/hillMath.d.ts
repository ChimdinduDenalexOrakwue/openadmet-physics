export interface HillConstants {
  pC: number;
  assayFloorPic50: number;
  inactiveLog2fcCutoff: number;
}

export interface HillEvalResult {
  l2fc: number;
  pIC50: number;
  isFloor: boolean;
}

export function clamp(v: number, lo: number, hi: number): number;

export function evalHillCurve(
  inhPct: number,
  b: number,
  delta: number,
  slope: number,
  applyFloor: boolean,
  constants: HillConstants
): HillEvalResult;

export function computeFloorCutoffPct(
  b: number,
  delta: number,
  slope: number,
  constants: HillConstants
): number;
