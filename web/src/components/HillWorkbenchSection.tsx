import { useMemo, useState } from 'react';
import rawData from '../data/openadmetData.json';
import { clamp, computeFloorCutoffPct, evalHillCurve } from '../data/hillMath.js';
import type { OpenAdmetData } from '../data/types.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

const DATA = rawData as unknown as OpenAdmetData;

const HILL_CONSTANTS = {
  pC: DATA.hillCalibration.pC,
  assayFloorPic50: DATA.hillCalibration.assayFloorPic50,
  inactiveLog2fcCutoff: DATA.hillCalibration.inactiveLog2fcCutoff,
};

export function HillWorkbenchSection() {
  const [selectedIso, setSelectedIso] = useState<string>('CYP2D6');
  const [selectedFold, setSelectedFold] = useState<number>(0);
  const [inhPct, setInhPct] = useState<number>(38);

  const hc = DATA.hillCalibration;
  const isoData = hc.isoforms.find((i) => i.isoform === selectedIso) ?? hc.isoforms[2];
  const foldData = isoData.folds.find((f) => f.fold === selectedFold) ?? isoData.folds[0];

  const floorCutoffPct = useMemo(
    () => computeFloorCutoffPct(foldData.b, foldData.delta, foldData.slope, HILL_CONSTANTS),
    [foldData.b, foldData.delta, foldData.slope]
  );

  const liveEval = useMemo(
    () => evalHillCurve(inhPct, foldData.b, foldData.delta, foldData.slope, true, HILL_CONSTANTS),
    [inhPct, foldData.b, foldData.delta, foldData.slope]
  );

  // SVG plot geometry (560 x 244)
  const W = 560;
  const H = 244;
  const padL = 50;
  const padR = 20;
  const padT = 22;
  const padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const yMin = 2.0;
  const yMax = 7.2;

  const toX = (pct: number) => padL + (clamp(pct, 0, 100) / 100) * plotW;
  const toY = (pic: number) => padT + ((yMax - clamp(pic, yMin, yMax)) / (yMax - yMin)) * plotH;

  const floorDividerX = toX(floorCutoffPct);

  const foldPaths = useMemo(() => {
    return isoData.folds.map((f) => {
      const fCutoff = computeFloorCutoffPct(f.b, f.delta, f.slope, HILL_CONSTANTS);
      const xs: number[] = [];
      for (let p = 0; p <= 100; p += 1) xs.push(p);
      if (fCutoff > 0 && fCutoff < 100) {
        xs.push(Math.max(0, fCutoff - 1e-5), Math.min(100, fCutoff + 1e-4));
      }
      xs.sort((a, b) => a - b);
      const pts = xs.map((p) => {
        const res = evalHillCurve(p, f.b, f.delta, f.slope, true, HILL_CONSTANTS);
        return `${toX(p).toFixed(1)},${toY(res.pIC50).toFixed(1)}`;
      });
      return { fold: f.fold, d: `M ${pts.join(' L ')}` };
    });
  }, [isoData]);

  const activeDotX = toX(inhPct);
  const activeDotY = toY(liveEval.pIC50);

  // Before / after visual bar scale (max = 1.05 for clean headroom)
  const beforeBarPct = Math.round((hc.drcOnlyMacro.macro_mae / 1.05) * 100);
  const afterBarPct = Math.round((hc.calibratedMacro.macro_mae / 1.05) * 100);
  const foldLocalBarPct = Math.round((hc.foldLocalMacro.macro_mae / 1.05) * 100);

  return (
    <section id="hill-workbench" className="band-section band-tinted">
      <div className="container">
        <div className="section-header-row">
          <div className="section-heading-stack">
            <h2 className="section-title">
              2. Adding weak blockers back into training{' '}
              <InfoTooltip
                ariaLabel="Technical details on Hill primary-screen calibration"
                content="Full 8-point dose-response curves ran mostly on active blockers, leaving out weak or inactive compounds (CYP2D6 train median pIC50 is 4.73 vs. 2.31 in test). Using only the 49.5 µM primary training screen (4,376 compounds, 0/0/0 test overlap), a 3-parameter Hill isotherm fitted inside each training fold restores assay-floor weak blockers with lower uncertainty weight (std = 0.55, w ≈ 0.29)."
              />
            </h2>
            <p className="section-intro">
              Labs usually run full curves only on active blockers. Without weak blockers in training, AI over-predicts
              enzyme blocking. Slide below to see how our curve turns quick one-dose screens into blocking scores.
            </p>
          </div>
          <span className="plate-meta mono">4,376 quick-screen drugs · 0 test overlap</span>
        </div>

        <div className="hill-grid">
          {/* Left Plate: Interactive Weak-Blocker Curve Simulator */}
          <div className="plate hill-sim-plate">
            <div className="hill-controls-top">
              <div className="control-cluster">
                <span className="control-label mono">LIVER ENZYME</span>
                <div className="mini-tab-row" role="tablist" aria-label="Select liver enzyme">
                  {hc.isoforms.map((item) => (
                    <button
                      key={item.isoform}
                      type="button"
                      role="tab"
                      aria-selected={selectedIso === item.isoform}
                      className={`mini-tab${selectedIso === item.isoform ? ' active' : ''}`}
                      onClick={() => setSelectedIso(item.isoform)}
                    >
                      {item.isoform}
                    </button>
                  ))}
                </div>
              </div>

              <div className="control-cluster">
                <span className="control-label mono">FOLD FIT</span>
                <InfoTooltip
                  align="right"
                  ariaLabel="What are the 5 fold fits?"
                  content="To prevent any data peeking, we fit a separate 3-parameter Hill curve (b, δ, slope) inside each of the 5 training folds using only overlapping dose-response rows (20 fits total across 4 CYP enzymes)."
                />
                <div className="mini-tab-row" role="tablist" aria-label="Select training fold fit">
                  {isoData.folds.map((f) => (
                    <button
                      key={f.fold}
                      type="button"
                      role="tab"
                      aria-selected={selectedFold === f.fold}
                      className={`mini-tab mono${selectedFold === f.fold ? ' active' : ''}`}
                      onClick={() => setSelectedFold(f.fold)}
                    >
                      F{f.fold}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Plain-English Interactive Slider */}
            <div className="hill-slider-box">
              <div className="slider-head">
                <label htmlFor="hill-inh-slider" className="slider-label">
                  Quick lab test: how strongly did this drug block the liver enzyme?
                </label>
                <span className={`tag-badge ${liveEval.isFloor ? 'tag-pine' : 'tag-vermilion'} mono`}>
                  {inhPct}% · {liveEval.isFloor ? 'Weak Blocker (Floor)' : 'Active Blocker'}
                </span>
              </div>
              <input
                id="hill-inh-slider"
                type="range"
                min={0}
                max={100}
                step={1}
                value={inhPct}
                onChange={(e) => setInhPct(Number(e.target.value))}
                className="sq-slider pine-slider"
              />
              <div className="slider-scale mono">
                <span className="pine-val bold">0% Weak Blocker</span>
                <span>{floorCutoffPct.toFixed(1)}% floor</span>
                <span>50% Moderate</span>
                <span className="risk-val bold">100% Strong Blocker</span>
              </div>
            </div>

            {/* Live SVG Curve with Colored Assay-Floor Weak Blocker vs Active Blocker Zone */}
            <div className="hill-svg-wrap">
              <svg
                viewBox={`0 0 ${W} ${H}`}
                width="100%"
                style={{ display: 'block' }}
                role="img"
                aria-label={`Interactive Hill calibration curve for ${isoData.isoform} fold ${selectedFold} showing the green assay-floor weak blockers zone (0 to ${floorCutoffPct.toFixed(1)} percent) missing from normal AI and the warm active blocker zone across 0 to 100 percent enzyme blocking`}
              >
                {/* Fold-specific assay-floor weak blockers (0% to floorCutoffPct) - green tint */}
                <rect
                  data-zone="assay-floor"
                  x={padL}
                  y={padT}
                  width={floorDividerX - padL}
                  height={plotH}
                  fill="#EBF6F2"
                />
                {/* Active blocker zone (floorCutoffPct to 100%) - subtle warm tint */}
                <rect
                  data-zone="active-blocker"
                  x={floorDividerX}
                  y={padT}
                  width={W - padR - floorDividerX}
                  height={plotH}
                  fill="#FAF0ED"
                  fillOpacity="0.42"
                />
                <line
                  data-role="floor-divider"
                  x1={floorDividerX}
                  y1={padT}
                  x2={floorDividerX}
                  y2={padT + plotH}
                  stroke="#16735B"
                  strokeWidth="1.2"
                  strokeDasharray="3.5 2.5"
                />

                {/* Horizontal grid lines */}
                {[2.15, 3, 4, 5, 6, 7].map((tick) => (
                  <g key={`gy-${tick}`}>
                    <line
                      x1={padL}
                      y1={toY(tick)}
                      x2={W - padR}
                      y2={toY(tick)}
                      stroke={tick === 2.15 ? '#16735B' : '#E6E2D8'}
                      strokeOpacity={tick === 2.15 ? '0.45' : '1'}
                      strokeWidth={tick === 2.15 ? '1.1' : '0.85'}
                      strokeDasharray={tick === 2.15 ? '4 3' : undefined}
                    />
                    <text
                      x={padL - 8}
                      y={toY(tick) + 3.5}
                      textAnchor="end"
                      fill={tick === 2.15 ? '#16735B' : '#646E7D'}
                      fontSize="9.5"
                      fontWeight={tick === 2.15 ? '600' : '400'}
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {tick === 2.15 ? '2.15' : tick.toFixed(0)}
                    </text>
                  </g>
                ))}

                {/* Vertical ticks */}
                {[0, 25, 50, 75, 100].map((pct) => (
                  <g key={`gx-${pct}`}>
                    <line
                      x1={toX(pct)}
                      y1={padT + plotH}
                      x2={toX(pct)}
                      y2={padT + plotH + 4}
                      stroke="#C7C4B8"
                      strokeWidth="1"
                    />
                    <text
                      x={toX(pct)}
                      y={H - 12}
                      textAnchor={pct === 100 ? 'end' : pct === 0 ? 'start' : 'middle'}
                      fill="#646E7D"
                      fontSize="9.5"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {pct === 0 ? '0% Weak' : pct === 100 ? '100% Blocker' : `${pct}%`}
                    </text>
                  </g>
                ))}

                {/* Axes */}
                <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#14181F" strokeWidth="1.1" />
                <line
                  x1={padL}
                  y1={padT + plotH}
                  x2={W - padR}
                  y2={padT + plotH}
                  stroke="#14181F"
                  strokeWidth="1.1"
                />

                {/* All 5 fold curves overlaid lightly */}
                {foldPaths.map((fp) => (
                  <path
                    key={`curve-${fp.fold}`}
                    d={fp.d}
                    fill="none"
                    stroke={fp.fold === selectedFold ? '#16735B' : '#8EB5A8'}
                    strokeWidth={fp.fold === selectedFold ? '2.5' : '1'}
                    strokeOpacity={fp.fold === selectedFold ? '1' : '0.45'}
                  />
                ))}

                {/* Live crosshair & point */}
                <line
                  x1={activeDotX}
                  y1={padT + 20}
                  x2={activeDotX}
                  y2={padT + plotH}
                  stroke="#2457C5"
                  strokeWidth="1"
                  strokeDasharray="2.5 2.5"
                />
                <line
                  x1={padL}
                  y1={activeDotY}
                  x2={activeDotX}
                  y2={activeDotY}
                  stroke="#2457C5"
                  strokeWidth="1"
                  strokeDasharray="2.5 2.5"
                />
                <rect
                  data-role="active-dot"
                  x={activeDotX - 4.5}
                  y={activeDotY - 4.5}
                  width="9"
                  height="9"
                  fill={liveEval.isFloor ? '#16735B' : '#C84B31'}
                  stroke="#FFFFFF"
                  strokeWidth="1.5"
                />

                {/* Zone Header Badges with opaque backdrop */}
                <rect x={padL + 3} y={padT + 2} width="268" height="16" rx="2" fill="#FFFFFF" fillOpacity="0.95" />
                <text
                  x={padL + 8}
                  y={padT + 13}
                  fill="#16735B"
                  fontSize="8.6"
                  fontWeight="700"
                  fontFamily="IBM Plex Sans, sans-serif"
                >
                  Assay-floor weak blockers (missing from normal AI)
                </text>

                <g data-role="floor-cutoff-badge">
                  <rect
                    x={floorDividerX + 4}
                    y={padT + 22}
                    width="74"
                    height="15"
                    rx="2"
                    fill="#FFFFFF"
                    fillOpacity="0.95"
                    stroke="#C4E2D7"
                    strokeWidth="0.75"
                  />
                  <text
                    x={floorDividerX + 8}
                    y={padT + 32.5}
                    fill="#16735B"
                    fontSize="8.2"
                    fontWeight="600"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    ≤{floorCutoffPct.toFixed(1)}% floor
                  </text>
                </g>

                <rect x={W - padR - 182} y={padT + 2} width="178" height="16" rx="2" fill="#FFFFFF" fillOpacity="0.95" />
                <text
                  x={W - padR - 8}
                  y={padT + 13}
                  textAnchor="end"
                  fill="#A63923"
                  fontSize="8.6"
                  fontWeight="700"
                  fontFamily="IBM Plex Sans, sans-serif"
                >
                  Active Blocker · {isoData.isoform} (Fold {selectedFold})
                </text>
              </svg>
            </div>

            {/* Clean 3-Cell Live Output Strip */}
            <div className="sim-readout-grid sim-readout-3">
              <div className="sim-readout-cell">
                <span className="mini-kpi-label mono">BLOCKING SCORE (pIC50)</span>
                <span className={`sim-big mono ${liveEval.isFloor ? 'pine-val' : 'risk-val'}`}>
                  {liveEval.pIC50.toFixed(2)}
                </span>
              </div>
              <div className="sim-readout-cell">
                <span className="mini-kpi-label mono">ASSAY ZONE</span>
                <span className="sim-val">
                  {liveEval.isFloor
                    ? `Weak blocker — 2.15 floor (≤${floorCutoffPct.toFixed(1)}%)`
                    : `Active blocker — scored by curve (>${floorCutoffPct.toFixed(1)}%)`}
                </span>
              </div>
              <div className="sim-readout-cell">
                <div className="mini-kpi-head-row">
                  <span className="mini-kpi-label mono">CONFIDENCE WEIGHT</span>
                  <InfoTooltip
                    align="right"
                    ariaLabel="Hill curve fit parameters and sample weight"
                    content={`Quick-screen estimates get lower training weight (std = ${hc.imputedStd}, w ≈ 0.29) than full lab curves. Fold ${selectedFold} params: b = ${foldData.b.toFixed(3)}, δ = ${foldData.delta.toFixed(3)}, slope = ${foldData.slope.toFixed(2)}, fit MAE = ${foldData.trainFoldFitMae.toFixed(4)} on ${foldData.nFitDrc.toLocaleString()} drugs (log2FC = ${liveEval.l2fc.toFixed(2)}).`}
                  />
                </div>
                <span className="sim-val">Down-weighted quick screen</span>
              </div>
            </div>

            <div className="plate-foot-note mono">
              Restored {isoData.nSingleConcImputed.toLocaleString()} weak blockers ({isoData.nDrcBefore.toLocaleString()} →{' '}
              {isoData.nTotalAfter.toLocaleString()} total) · Fold {selectedFold}: b={foldData.b.toFixed(3)}, δ=
              {foldData.delta.toFixed(3)}, s={foldData.slope.toFixed(2)}
            </div>
          </div>

          {/* Right Column: Visual Before/After Bar + 4-Enzyme Table + Honest Delayed-Blocking Note */}
          <div className="hill-right-stack">
            <div className="plate hill-impact-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">Error drops by one-third (750 test drugs)</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="Exact Hill calibration macro metrics before and after"
                    content={`Same 5-pillar model trained on DRC-only rows vs. Hill-calibrated rows: Macro MAE ${hc.drcOnlyMacro.macro_mae.toFixed(4)} → ${hc.calibratedMacro.macro_mae.toFixed(4)} (−32.6%), MA-ST-RAE ${hc.drcOnlyMacro.macro_st_rae.toFixed(4)} → ${hc.calibratedMacro.macro_st_rae.toFixed(4)} (−30.6%), Macro Spearman ρ ${hc.drcOnlyMacro.macro_spearman.toFixed(4)} → ${hc.calibratedMacro.macro_spearman.toFixed(4)}, Macro R² ${hc.drcOnlyMacro.macro_r2.toFixed(4)} → ${hc.calibratedMacro.macro_r2.toFixed(4)}. Strictly fold-local Hill + SVD hits Macro MAE ${hc.foldLocalMacro.macro_mae.toFixed(4)}, MA-ST-RAE ${hc.foldLocalMacro.macro_st_rae.toFixed(4)}, ρ ${hc.foldLocalMacro.macro_spearman.toFixed(4)}, R² ${hc.foldLocalMacro.macro_r2.toFixed(4)}.`}
                  />
                </div>
                <span className="tag-badge tag-pine">−32.6% error</span>
              </div>

              {/* Clear Visual Before / After Comparison Bars */}
              <div className="before-after-bars">
                <div className="ba-bar-row">
                  <div className="ba-bar-head">
                    <span className="ba-label">Before (active blockers only)</span>
                    <span className="mono risk-val bold">{hc.drcOnlyMacro.macro_mae.toFixed(3)} error</span>
                  </div>
                  <div className="ba-track">
                    <div className="ba-fill ba-fill-before" style={{ width: `${beforeBarPct}%` }} />
                  </div>
                </div>

                <div className="ba-bar-row">
                  <div className="ba-bar-head">
                    <span className="ba-label bold-ink">After (weak blockers added)</span>
                    <span className="mono pine-val bold">{hc.calibratedMacro.macro_mae.toFixed(3)} error (−32.6%)</span>
                  </div>
                  <div className="ba-track">
                    <div className="ba-fill ba-fill-after" style={{ width: `${afterBarPct}%` }} />
                  </div>
                </div>

                <div className="ba-bar-row">
                  <div className="ba-bar-head">
                    <span className="ba-label">Strict fold-local curve refit</span>
                    <span className="mono cobalt-val bold">{hc.foldLocalMacro.macro_mae.toFixed(4)} average</span>
                  </div>
                  <div className="ba-track">
                    <div className="ba-fill ba-fill-fold" style={{ width: `${foldLocalBarPct}%` }} />
                  </div>
                </div>
              </div>

              {/* Exact 4 Liver-Enzyme Table (True Fold-Local Hill Refit Scores) */}
              <div className="table-scroll">
                <table className="editorial-table compact-hill-table">
                  <thead>
                    <tr>
                      <th>Liver Enzyme</th>
                      <th className="num">Before</th>
                      <th className="num">With Curve</th>
                      <th className="num">Strict Fold-Local</th>
                    </tr>
                  </thead>
                  <tbody>
                    {hc.isoforms.map((iso) => (
                      <tr
                        key={iso.isoform}
                        className={selectedIso === iso.isoform ? 'highlight-pine-row' : undefined}
                        onClick={() => setSelectedIso(iso.isoform)}
                        style={{ cursor: 'pointer' }}
                      >
                        <td className="mono bold-ink">{iso.isoform}</td>
                        <td className="num mono muted-num">{iso.drcOnlyTestMae.toFixed(4)}</td>
                        <td className="num mono pine-val bold">{iso.calibratedTestMae.toFixed(4)}</td>
                        <td className="num mono cobalt-val bold">{iso.foldLocalTestMae.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                  <tfoot>
                    <tr>
                      <td className="bold-ink">4-Enzyme Average</td>
                      <td className="num mono muted-num">{hc.drcOnlyMacro.macro_mae.toFixed(4)}</td>
                      <td className="num mono pine-val bold">{hc.calibratedMacro.macro_mae.toFixed(4)}</td>
                      <td className="num mono cobalt-val bold">{hc.foldLocalMacro.macro_mae.toFixed(4)}</td>
                    </tr>
                  </tfoot>
                </table>
              </div>
            </div>

            {/* Concise Honest Check on Delayed Blocking (CYP_TDI) */}
            <div className="plate tdi-callout-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">Honest check: delayed liver blocking (CYP_TDI)</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="Technical details on CYP_TDI measured-only ablation"
                    content={`In CYP_TDI, ${hc.tdiAblation.putativeNegCyp2d6.toLocaleString()} CYP2D6 and ${hc.tdiAblation.putativeNegCyp3a4} CYP3A4 unmeasured non-inhibitors receive label 0 at unit weight w_i = 1.0 (no uncertainty downweight). Removing them drops PhysNet Full MA-MCC from ${hc.tdiAblation.augmentedMacro.macro_mcc.toFixed(4)} (AUROC ${hc.tdiAblation.augmentedMacro.macro_auroc.toFixed(4)}) to ${hc.tdiAblation.measuredOnlyMacro.macro_mcc.toFixed(4)} (below Morgan LGBM ${hc.tdiAblation.measuredOnlyMorganMacro.macro_mcc.toFixed(4)}). CYP2D6_is_TDI ΔMCC = +${hc.tdiAblation.cyp2d6DeltaMcc.toFixed(4)} (p = ${hc.tdiAblation.cyp2d6P.toFixed(4)}); CYP3A4_is_TDI ΔMCC = +${hc.tdiAblation.cyp3a4DeltaMcc.toFixed(4)} (p = ${hc.tdiAblation.cyp3a4P.toFixed(4)}).`}
                  />
                </div>
                <span className="tag-badge tag-vermilion">Honest Limit</span>
              </div>

              <p className="tdi-copy">
                For delayed blocking (<span className="mono">CYP_TDI</span>), adding unmeasured primary-screen
                non-binders as negatives drives most of the gain. Without those added negatives, accuracy drops below
                our tree baseline.
              </p>

              <div className="tdi-compare-strip">
                <div>
                  <span className="mini-kpi-label mono">WITH ADDED NEGATIVES</span>
                  <div className="mono bold-ink">
                    Score {hc.tdiAblation.augmentedMacro.macro_mcc.toFixed(4)}
                  </div>
                </div>
                <div className="tdi-arrow mono">→</div>
                <div>
                  <span className="mini-kpi-label mono">MEASURED DRUGS ONLY</span>
                  <div className="mono risk-val bold">
                    Score {hc.tdiAblation.measuredOnlyMacro.macro_mcc.toFixed(4)}
                  </div>
                  <div className="mono muted-num tdi-sub">
                    Morgan baseline: {hc.tdiAblation.measuredOnlyMorganMacro.macro_mcc.toFixed(4)}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
