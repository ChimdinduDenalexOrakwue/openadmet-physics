/**
 * Exact 3-parameter physical Hill isotherm from src/calibrate_openadmet_cyp_train.py
 * Given primary-screen % inhibition at 49.505 uM -> log2fc = log2(1 - inhPct / 100)
 */
export function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function evalHillCurve(
  inhPct,
  b,
  delta,
  slope,
  applyFloor,
  constants
) {
  const { pC, assayFloorPic50, inactiveLog2fcCutoff } = constants;
  const fracRemaining = Math.max(0.005, 1 - inhPct / 100);
  const l2fc = Math.log2(fracRemaining);
  if (applyFloor && l2fc >= inactiveLog2fcCutoff) {
    return { l2fc, pIC50: assayFloorPic50, isFloor: true };
  }
  const fracInh = clamp(1.0 - Math.pow(2.0, slope * (l2fc - b)), 0.004, 0.996);
  const pIC50 = clamp(
    pC + Math.log10(fracInh / (1.0 - fracInh)) + delta,
    assayFloorPic50,
    7.0
  );
  return { l2fc, pIC50, isFloor: pIC50 <= assayFloorPic50 + 1e-6 };
}

/**
 * Exact fold-specific inhibition % where evalHillCurve(..., applyFloor=true).isFloor
 * flips from true (assay floor) to false (active blocker).
 * Combines the primary-screen inactive cutoff (l2fc >= inactiveLog2fcCutoff)
 * with the fold-specific Hill curve floor clamp (pIC50 <= assayFloorPic50 + 1e-6).
 */
export function computeFloorCutoffPct(b, delta, slope, constants) {
  const { pC, assayFloorPic50, inactiveLog2fcCutoff } = constants;
  const inactiveCutoffPct = (1 - Math.pow(2, inactiveLog2fcCutoff)) * 100;

  const floorLogit = assayFloorPic50 + 1e-6 - pC - delta;
  const odds = Math.pow(10, floorLogit);
  const fracInhAtFloor = odds / (1 + odds);

  let curveFloorPct = 0;
  if (fracInhAtFloor >= 0.996) {
    curveFloorPct = 100;
  } else if (fracInhAtFloor >= 0.004 && slope > 0) {
    const l2fcFloor = b + Math.log2(1 - fracInhAtFloor) / slope;
    const remFloor = Math.pow(2, l2fcFloor);
    curveFloorPct = remFloor <= 0.005 ? 100 : clamp((1 - remFloor) * 100, 0, 100);
  }

  return Math.max(inactiveCutoffPct, curveFloorPct);
}
