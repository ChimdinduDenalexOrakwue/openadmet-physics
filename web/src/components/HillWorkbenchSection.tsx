import { useMemo, useState } from 'react';
import rawData from '../data/openadmetData.json';
import type { OpenAdmetData } from '../data/types.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

const DATA = rawData as unknown as OpenAdmetData;

const PC = DATA.hillCalibration.pC;
const ASSAY_FLOOR = DATA.hillCalibration.assayFloorPic50;
const INACTIVE_L2FC_CUTOFF = DATA.hillCalibration.inactiveLog2fcCutoff; // -0.15 => ~9.88% inhibition

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * Exact 3-parameter physical Hill isotherm from src/calibrate_openadmet_cyp_train.py
 * Given primary-screen % inhibition at 49.505 uM -> log2fc = log2(1 - inhPct / 100)
 */
function evalHillCurve(inhPct: number, b: number, delta: number, slope: number, applyFloor: boolean): {
  l2fc: number;
  pIC50: number;
  isFloor: boolean;
} {
  const fracRemaining = Math.max(0.005, 1 - inhPct / 100);
  const l2fc = Math.log2(fracRemaining);
  if (applyFloor && l2fc >= INACTIVE_L2FC_CUTOFF) {
    return { l2fc, pIC50: ASSAY_FLOOR, isFloor: true };
  }
  const fracInh = clamp(1.0 - Math.pow(2.0, slope * (l2fc - b)), 0.004, 0.996);
  const pIC50 = clamp(PC + Math.log10(fracInh / (1.0 - fracInh)) + delta, ASSAY_FLOOR, 7.0);
  return { l2fc, pIC50, isFloor: pIC50 <= ASSAY_FLOOR + 1e-6 };
}

export function HillWorkbenchSection() {
  const [selectedIso, setSelectedIso] = useState<string>('CYP2D6');
  const [selectedFold, setSelectedFold] = useState<number>(0);
  const [inhPct, setInhPct] = useState<number>(38);

  const hc = DATA.hillCalibration;
  const isoData = hc.isoforms.find((i) => i.isoform === selectedIso) ?? hc.isoforms[2];
  const foldData = isoData.folds.find((f) => f.fold === selectedFold) ?? isoData.folds[0];

  const liveEval = useMemo(
    () => evalHillCurve(inhPct, foldData.b, foldData.delta, foldData.slope, true),
    [inhPct, foldData.b, foldData.delta, foldData.slope]
  );

  // SVG plot geometry (560 x 238)
  const W = 560;
  const H = 238;
  const padL = 48;
  const padR = 20;
  const padT = 18;
  const padB = 36;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const yMin = 2.0;
  const yMax = 7.2;

  const toX = (pct: number) => padL + (clamp(pct, 0, 99) / 99) * plotW;
  const toY = (pic: number) => padT + ((yMax - clamp(pic, yMin, yMax)) / (yMax - yMin)) * plotH;

  const cutoffPct = (1 - Math.pow(2, INACTIVE_L2FC_CUTOFF)) * 100; // ~9.88%

  const foldPaths = useMemo(() => {
    const xs: number[] = [];
    for (let p = 0; p <= 98; p += 1) xs.push(p);
    return isoData.folds.map((f) => {
      const pts = xs.map((p) => {
        const res = evalHillCurve(p, f.b, f.delta, f.slope, true);
        return `${toX(p).toFixed(1)},${toY(res.pIC50).toFixed(1)}`;
      });
      return { fold: f.fold, d: `M ${pts.join(' L ')}` };
    });
  }, [isoData]);

  const activeDotX = toX(inhPct);
  const activeDotY = toY(liveEval.pIC50);

  return (
    <section id="hill-workbench" className="band-section band-tinted">
      <div className="container">
        <div className="section-header-row">
          <div className="section-heading-stack">
            <h2 className="section-title">
              Hill Primary-Screen Calibration Workbench{' '}
              <InfoTooltip
                ariaLabel="How Hill primary-screen calibration fixes selection bias"
                content="Full 8-point curves ran mostly on active hits, leaving out safe drugs (CYP2D6 train median pIC50 is 4.73 vs. 2.31 in test). We use only the 49.5 µM training screen (4,376 drugs, 0/0/0 test overlap). A 3-parameter Hill fit inside each fold restores safe drugs with lower weight (std = 0.55)."
              />
            </h2>
            <p className="section-intro">
              Full dose-response curves leave out most safe, inactive drugs. Pick a liver CYP enzyme and drag the{' '}
              <strong>49.5 µM</strong> primary-screen slider to see how a 3-parameter Hill curve turns raw inhibition
              into calibrated training labels.
            </p>
          </div>
          <span className="plate-meta mono">
            4,376 train drugs · 0 / 0 / 0 test overlap · 20 fold-local fits
          </span>
        </div>

        <div className="hill-grid">
          {/* Left Plate: Interactive Hill Simulator */}
          <div className="plate hill-sim-plate">
            <div className="hill-controls-top">
              <div className="control-cluster">
                <span className="control-label mono">CYP ISOFORM</span>
                <div className="mini-tab-row" role="tablist" aria-label="Select CYP isoform">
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
                <span className="control-label mono">TRAINING FOLD</span>
                <div className="mini-tab-row" role="tablist" aria-label="Select fold-local Hill fit">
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

            {/* Interactive Slider Row */}
            <div className="hill-slider-box">
              <div className="slider-head">
                <label htmlFor="hill-inh-slider" className="slider-label">
                  Primary Screen % Inhibition at <span className="mono">49.5 µM</span>
                </label>
                <span className="slider-readout mono">
                  <strong>{inhPct}%</strong>{' '}
                  <span className="muted-num">(log2FC = {liveEval.l2fc.toFixed(2)})</span>
                </span>
              </div>
              <input
                id="hill-inh-slider"
                type="range"
                min={0}
                max={98}
                step={1}
                value={inhPct}
                onChange={(e) => setInhPct(Number(e.target.value))}
                className="sq-slider pine-slider"
              />
              <div className="slider-scale mono">
                <span>0% (inactive floor)</span>
                <span>~10% cutoff (log2FC −0.15)</span>
                <span>50% (IC50 ≈ 49.5 µM)</span>
                <span>98% (potent blocker)</span>
              </div>
            </div>

            {/* Live SVG Hill Curve Plot */}
            <div className="hill-svg-wrap">
              <svg
                viewBox={`0 0 ${W} ${H}`}
                width="100%"
                style={{ display: 'block' }}
                role="img"
                aria-label={`Interactive 3-parameter Hill calibration curve for ${isoData.isoform} fold ${selectedFold} showing calibrated pIC50 across 0 to 98 percent primary screen inhibition at 49.5 micromolar`}
              >
                {/* Censored inactive floor zone */}
                <rect
                  x={padL}
                  y={padT}
                  width={toX(cutoffPct) - padL}
                  height={plotH}
                  fill="#FAF0ED"
                  fillOpacity="0.8"
                />
                <line
                  x1={toX(cutoffPct)}
                  y1={padT}
                  x2={toX(cutoffPct)}
                  y2={padT + plotH}
                  stroke="#C84B31"
                  strokeWidth="1"
                  strokeDasharray="3 2.5"
                />

                {/* Horizontal grid lines */}
                {[2.15, 3, 4, 5, 6, 7].map((tick) => (
                  <g key={`gy-${tick}`}>
                    <line
                      x1={padL}
                      y1={toY(tick)}
                      x2={W - padR}
                      y2={toY(tick)}
                      stroke={tick === 2.15 ? '#C7C4B8' : '#ECEAE2'}
                      strokeWidth={tick === 2.15 ? '1.1' : '0.85'}
                      strokeDasharray={tick === 2.15 ? '4 3' : undefined}
                    />
                    <text
                      x={padL - 8}
                      y={toY(tick) + 3.5}
                      textAnchor="end"
                      fill={tick === 2.15 ? '#A63923' : '#646E7D'}
                      fontSize="9.5"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {tick === 2.15 ? '2.15' : tick.toFixed(0)}
                    </text>
                  </g>
                ))}

                {/* Vertical ticks */}
                {[0, 25, 50, 75, 95].map((pct) => (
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
                      textAnchor="middle"
                      fill="#646E7D"
                      fontSize="9.5"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {pct}%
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

                {/* All 5 fold-local Hill curves overlaid lightly */}
                {foldPaths.map((fp) => (
                  <path
                    key={`curve-${fp.fold}`}
                    d={fp.d}
                    fill="none"
                    stroke={fp.fold === selectedFold ? '#16735B' : '#9EB8AF'}
                    strokeWidth={fp.fold === selectedFold ? '2.4' : '1'}
                    strokeOpacity={fp.fold === selectedFold ? '1' : '0.45'}
                  />
                ))}

                {/* Live crosshair & point (drawn before top label badges so text stays crisp) */}
                <line
                  x1={activeDotX}
                  y1={padT + 18}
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
                  x={activeDotX - 4.5}
                  y={activeDotY - 4.5}
                  width="9"
                  height="9"
                  fill={liveEval.isFloor ? '#C84B31' : '#2457C5'}
                  stroke="#FFFFFF"
                  strokeWidth="1.5"
                />

                {/* Top labels with subtle opaque paper backdrop so crosshair never crosses text */}
                <rect x={toX(cutoffPct) + 3} y={padT + 1} width="154" height="15" rx="2" fill="#FFFFFF" fillOpacity="0.94" />
                <text
                  x={toX(cutoffPct) + 7}
                  y={padT + 11.5}
                  fill="#A63923"
                  fontSize="8.8"
                  fontWeight="600"
                  fontFamily="JetBrains Mono, monospace"
                >
                  ≤ 9.9% → floor pIC50 = 2.15
                </text>
                <rect x={W - padR - 178} y={padT + 1} width="176" height="15" rx="2" fill="#FFFFFF" fillOpacity="0.94" />
                <text
                  x={W - padR - 5}
                  y={padT + 11.5}
                  textAnchor="end"
                  fill="#16735B"
                  fontSize="8.8"
                  fontWeight="600"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {isoData.isoform} Fold {selectedFold} (5 folds shown)
                </text>
              </svg>
            </div>

            {/* Live Simulator Output Strip */}
            <div className="sim-readout-grid">
              <div className="sim-readout-cell">
                <span className="mini-kpi-label mono">CALIBRATED pIC50</span>
                <span className={`sim-big mono ${liveEval.isFloor ? 'risk-val' : 'pine-val'}`}>
                  {liveEval.pIC50.toFixed(2)}
                </span>
              </div>
              <div className="sim-readout-cell">
                <span className="mini-kpi-label mono">LABEL REGIME</span>
                <span className="sim-val">
                  {liveEval.isFloor ? 'Assay floor (inactive)' : 'Weighted Hill pseudo-label'}
                </span>
              </div>
              <div className="sim-readout-cell">
                <span className="mini-kpi-label mono">PRECISION WEIGHT</span>
                <span className="sim-val mono">std = {hc.imputedStd} (w ≈ 0.29)</span>
              </div>
              <div className="sim-readout-cell">
                <span className="mini-kpi-label mono">FOLD {selectedFold} FIT PARAMS</span>
                <span className="sim-val mono">
                  b={foldData.b.toFixed(3)}, δ={foldData.delta.toFixed(3)}, s={foldData.slope.toFixed(2)}
                </span>
              </div>
            </div>

            <div className="plate-foot-note mono">
              Fold {selectedFold} fitted on {foldData.nFitDrc.toLocaleString()} DRC train rows (fit MAE{' '}
              {foldData.trainFoldFitMae.toFixed(4)}) · Imputed {isoData.nSingleConcImputed.toLocaleString()} inactives (
              {isoData.nDrcBefore.toLocaleString()} → {isoData.nTotalAfter.toLocaleString()} total)
            </div>
          </div>

          {/* Right Column: Verified Before/After Scorecard + Honest CYP TDI Ablation */}
          <div className="hill-right-stack">
            {/* Before vs After Scorecard */}
            <div className="plate hill-impact-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">Before vs. After Calibration (n = 750)</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="About OpenADMET CYP Inhibition before and after Hill calibration"
                    content="Same 5-pillar model, folds, seeds, and features trained on DRC-only rows vs. Hill-calibrated rows. Strictly fold-local Hill + SVD hits Macro MAE 0.6655, MA-ST-RAE 0.5666, Macro ρ 0.7419, and Macro R² 0.5647."
                  />
                </div>
                <span className="tag-badge tag-pine">−32.6% MAE</span>
              </div>

              <div className="impact-kpi-grid">
                <div className="impact-kpi-cell">
                  <span className="mini-kpi-label mono">MACRO MAE ↓</span>
                  <div className="impact-transition mono">
                    <span className="before-num">{hc.drcOnlyMacro.macro_mae.toFixed(4)}</span>
                    <span className="arrow-sep">→</span>
                    <strong className="pine-val">{hc.calibratedMacro.macro_mae.toFixed(4)}</strong>
                  </div>
                  <span className="impact-sub mono">
                    −32.6% · fold-local {hc.foldLocalMacro.macro_mae.toFixed(4)}
                  </span>
                </div>

                <div className="impact-kpi-cell">
                  <span className="mini-kpi-label mono">MA-ST-RAE ↓</span>
                  <div className="impact-transition mono">
                    <span className="before-num">{hc.drcOnlyMacro.macro_st_rae.toFixed(4)}</span>
                    <span className="arrow-sep">→</span>
                    <strong className="pine-val">{hc.calibratedMacro.macro_st_rae.toFixed(4)}</strong>
                  </div>
                  <span className="impact-sub mono">
                    −30.6% · fold-local {hc.foldLocalMacro.macro_st_rae.toFixed(4)}
                  </span>
                </div>

                <div className="impact-kpi-cell">
                  <span className="mini-kpi-label mono">MACRO ρ ↑</span>
                  <div className="impact-transition mono">
                    <span className="before-num">{hc.drcOnlyMacro.macro_spearman.toFixed(4)}</span>
                    <span className="arrow-sep">→</span>
                    <strong className="pine-val">{hc.calibratedMacro.macro_spearman.toFixed(4)}</strong>
                  </div>
                  <span className="impact-sub mono">fold-local {hc.foldLocalMacro.macro_spearman.toFixed(4)}</span>
                </div>

                <div className="impact-kpi-cell">
                  <span className="mini-kpi-label mono">MACRO R² ↑</span>
                  <div className="impact-transition mono">
                    <span className="before-num">{hc.drcOnlyMacro.macro_r2.toFixed(4)}</span>
                    <span className="arrow-sep">→</span>
                    <strong className="pine-val">{hc.calibratedMacro.macro_r2.toFixed(4)}</strong>
                  </div>
                  <span className="impact-sub mono">fold-local {hc.foldLocalMacro.macro_r2.toFixed(4)}</span>
                </div>
              </div>

              {/* Per-Isoform Compact Breakdown */}
              <div className="table-scroll">
                <table className="editorial-table compact-hill-table">
                  <thead>
                    <tr>
                      <th>Isoform</th>
                      <th className="num">DRC-Only MAE</th>
                      <th className="num">Hill MAE</th>
                      <th className="num">Fold-Local</th>
                      <th className="num hide-mobile-col">ρ</th>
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
                        <td className="num mono cobalt-val">{iso.foldLocalTestMae.toFixed(4)}</td>
                        <td className="num mono hide-mobile-col">{iso.calibratedSpearman.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Honest Callout Box: CYP_TDI Measured-Label-Only Ablation */}
            <div className="plate tdi-callout-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">Honest Caveat: CYP_TDI Measured-Only Ablation</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="About CYP TDI putative-negative weights and measured-only ablation"
                    content="In CYP_TDI, 2,725 CYP2D6 and 197 CYP3A4 unmeasured non-inhibitors get label 0 at unit weight w_i = 1.0 (no std downweight). With zero putative negatives, PhysNet Full drops from MA-MCC 0.3263 to 0.2266 (below Morgan LGBM 0.2930)."
                  />
                </div>
                <span className="tag-badge tag-vermilion">wᵢ = 1.0 Audit</span>
              </div>

              <p className="tdi-copy">
                In <span className="mono">CYP_TDI</span>, unmeasured primary-screen non-binders (
                <span className="mono">{hc.tdiAblation.putativeNegCyp2d6.toLocaleString()}</span> CYP2D6,{' '}
                <span className="mono">{hc.tdiAblation.putativeNegCyp3a4}</span> CYP3A4) receive putative negative
                label <span className="mono">0</span> at unit weight <span className="mono">wᵢ = 1.0</span>.
              </p>

              <div className="tdi-compare-strip">
                <div>
                  <span className="mini-kpi-label mono">PUTATIVE-NEG AUG.</span>
                  <div className="mono bold-ink">
                    MA-MCC {hc.tdiAblation.augmentedMacro.macro_mcc.toFixed(4)}
                  </div>
                  <div className="mono muted-num tdi-sub">
                    AUROC {hc.tdiAblation.augmentedMacro.macro_auroc.toFixed(4)} · AUPRC{' '}
                    {hc.tdiAblation.augmentedMacro.macro_auprc.toFixed(4)}
                  </div>
                </div>
                <div className="tdi-arrow mono">→</div>
                <div>
                  <span className="mini-kpi-label mono">MEASURED-ONLY (0 PUT. NEG.)</span>
                  <div className="mono risk-val bold">
                    MA-MCC {hc.tdiAblation.measuredOnlyMacro.macro_mcc.toFixed(4)}
                  </div>
                  <div className="mono muted-num tdi-sub">
                    Morgan LGBM: {hc.tdiAblation.measuredOnlyMorganMacro.macro_mcc.toFixed(4)}
                  </div>
                </div>
              </div>

              <div className="plate-foot-note">
                Putative negatives drive the <span className="mono">CYP2D6_is_TDI</span> gain (
                <span className="mono">ΔMCC = +{hc.tdiAblation.cyp2d6DeltaMcc.toFixed(4)}</span>,{' '}
                <span className="mono">p = {hc.tdiAblation.cyp2d6P.toFixed(4)}</span>).{' '}
                <span className="mono">CYP3A4_is_TDI</span> shows no significant shift (
                <span className="mono">ΔMCC = +{hc.tdiAblation.cyp3a4DeltaMcc.toFixed(4)}</span>,{' '}
                <span className="mono">p = {hc.tdiAblation.cyp3a4P.toFixed(4)}</span>).
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
