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

  const beforeBarPct = Math.round((hc.drcOnlyMacro.macro_mae / 1.05) * 100);
  const afterBarPct = Math.round((hc.calibratedMacro.macro_mae / 1.05) * 100);
  const foldLocalBarPct = Math.round((hc.foldLocalMacro.macro_mae / 1.05) * 100);

  return (
    <section id="hill-workbench" className="band-section band-tinted">
      <div className="container">
        <div className="section-header-row">
          <div className="section-heading-stack">
            <h2 className="section-title">
              Weak-blocker dose curve{' '}
              <InfoTooltip
                ariaLabel="How the dose curve restores missing weak liver blockers"
                content="Labs usually run full multi-dose tests only on strong enzyme blockers, leaving weak or inactive molecules out of training data. Fitting a standard Hill dose curve to quick one-dose screens estimates those missing weak blockers inside each training split so models learn both ends of the scale."
              />
            </h2>
          </div>
        </div>

        <div className="hill-grid">
          <div className="plate hill-sim-plate">
            <div className="hill-controls-top">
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

              <div className="control-cluster">
                <InfoTooltip
                  align="right"
                  ariaLabel="Per-fold dose curve fits"
                  content="Each tab shows a dose curve fitted strictly inside one of five separate training splits, using only drugs that have both quick-screen and full multi-dose lab measurements."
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

            <div className="hill-slider-box">
              <div className="slider-head">
                <label htmlFor="hill-inh-slider" className="slider-label">
                  Enzyme blocking (%)
                </label>
                <span className={`tag-badge ${liveEval.isFloor ? 'tag-pine' : 'tag-vermilion'} mono`}>
                  {inhPct}% · {liveEval.isFloor ? 'Weak floor' : 'Active blocker'}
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
                <span className="pine-val bold">0%</span>
                <span>{floorCutoffPct.toFixed(1)}% floor</span>
                <span>50%</span>
                <span className="risk-val bold">100%</span>
              </div>
            </div>

            <div className="hill-svg-wrap">
              <svg
                viewBox={`0 0 ${W} ${H}`}
                width="100%"
                style={{ display: 'block' }}
                role="img"
                aria-label={`Interactive Hill dose curve for ${isoData.isoform} fold ${selectedFold} showing the Weak floor zone (0 to ${floorCutoffPct.toFixed(1)} percent) and Active zone across 0 to 100 percent blocking`}
              >
                <rect
                  data-zone="assay-floor"
                  x={padL}
                  y={padT}
                  width={floorDividerX - padL}
                  height={plotH}
                  fill="#EBF6F2"
                />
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
                      {pct}%
                    </text>
                  </g>
                ))}

                <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#14181F" strokeWidth="1.1" />
                <line
                  x1={padL}
                  y1={padT + plotH}
                  x2={W - padR}
                  y2={padT + plotH}
                  stroke="#14181F"
                  strokeWidth="1.1"
                />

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

                {/* Zone Header Badges */}
                <rect x={padL + 3} y={padT + 2} width="124" height="16" rx="2" fill="#FFFFFF" fillOpacity="0.95" />
                <text
                  x={padL + 8}
                  y={padT + 13}
                  fill="#16735B"
                  fontSize="8.6"
                  fontWeight="700"
                  fontFamily="IBM Plex Sans, sans-serif"
                >
                  Weak Blocker (Floor)
                </text>

                <g data-role="floor-cutoff-badge">
                  <rect
                    x={floorDividerX + 4}
                    y={padT + 22}
                    width="52"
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
                    ≤{floorCutoffPct.toFixed(1)}%
                  </text>
                </g>

                <rect x={W - padR - 116} y={padT + 2} width="112" height="16" rx="2" fill="#FFFFFF" fillOpacity="0.95" />
                <text
                  x={W - padR - 8}
                  y={padT + 13}
                  textAnchor="end"
                  fill="#A63923"
                  fontSize="8.6"
                  fontWeight="700"
                  fontFamily="IBM Plex Sans, sans-serif"
                >
                  {isoData.isoform} · Fold {selectedFold}
                </text>
              </svg>
            </div>

            <div className="sim-readout-grid sim-readout-3">
              <div className="sim-readout-cell">
                <div className="mini-kpi-head-row">
                  <span className="mini-kpi-label mono">STRENGTH</span>
                  <InfoTooltip
                    align="left"
                    ariaLabel="What estimated blocking strength means"
                    content="Estimated blocking strength on the pIC50 scale, where higher numbers mean stronger blocking of the liver enzyme. Drugs below the cutoff sit at the measurement floor of 2.15."
                  />
                </div>
                <span className={`sim-big mono ${liveEval.isFloor ? 'pine-val' : 'risk-val'}`}>
                  {liveEval.pIC50.toFixed(2)}
                </span>
              </div>
              <div className="sim-readout-cell">
                <span className="mini-kpi-label mono">ZONE</span>
                <span className="sim-val mono">{liveEval.isFloor ? 'Assay floor' : 'Active curve'}</span>
              </div>
              <div className="sim-readout-cell">
                <div className="mini-kpi-head-row">
                  <span className="mini-kpi-label mono">WEIGHT</span>
                  <InfoTooltip
                    align="right"
                    ariaLabel="Why quick-screen estimates carry lower training weight"
                    content={`Estimated weak blockers (+${isoData.nSingleConcImputed.toLocaleString()} added for ${isoData.isoform}) carry less training weight (0.29) than full multi-dose lab tests because single-dose screens are noisier. In fold ${selectedFold}, the fitted curve had an average error of ${foldData.trainFoldFitMae.toFixed(4)} across ${foldData.nFitDrc.toLocaleString()} measured drugs.`}
                  />
                </div>
                <span className="sim-val mono">0.29</span>
              </div>
            </div>
          </div>

          <div className="hill-right-stack">
            <div className="plate hill-impact-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">Liver prediction error</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="Exact error reduction across four liver enzymes"
                    content={`Adding weak-blocker estimates cuts average prediction error across four major liver enzymes (750 test drugs) from ${hc.drcOnlyMacro.macro_mae.toFixed(3)} to ${hc.calibratedMacro.macro_mae.toFixed(3)} (−32.6%). Rank correlation also climbs from ${hc.drcOnlyMacro.macro_spearman.toFixed(3)} to ${hc.calibratedMacro.macro_spearman.toFixed(3)}, and refitting every curve strictly inside each training fold matches at ${hc.foldLocalMacro.macro_mae.toFixed(4)}.`}
                  />
                </div>
                <span className="tag-badge tag-pine mono">Lower is better</span>
              </div>

              <div className="before-after-bars">
                <div className="ba-bar-row">
                  <div className="ba-bar-head">
                    <span className="ba-label">Strong blockers only</span>
                    <span className="mono risk-val bold">{hc.drcOnlyMacro.macro_mae.toFixed(3)}</span>
                  </div>
                  <div className="ba-track">
                    <div className="ba-fill ba-fill-before" style={{ width: `${beforeBarPct}%` }} />
                  </div>
                </div>

                <div className="ba-bar-row">
                  <div className="ba-bar-head">
                    <span className="ba-label bold-ink">With weak blockers</span>
                    <span className="mono pine-val bold">{hc.calibratedMacro.macro_mae.toFixed(3)}</span>
                  </div>
                  <div className="ba-track">
                    <div className="ba-fill ba-fill-after" style={{ width: `${afterBarPct}%` }} />
                  </div>
                </div>

                <div className="ba-bar-row">
                  <div className="ba-bar-head">
                    <span className="ba-label">Strict fold-by-fold</span>
                    <span className="mono cobalt-val bold">{hc.foldLocalMacro.macro_mae.toFixed(4)}</span>
                  </div>
                  <div className="ba-track">
                    <div className="ba-fill ba-fill-fold" style={{ width: `${foldLocalBarPct}%` }} />
                  </div>
                </div>
              </div>

              <div className="table-scroll">
                <table className="editorial-table compact-hill-table">
                  <thead>
                    <tr>
                      <th>Enzyme</th>
                      <th className="num">Before</th>
                      <th className="num">With curve</th>
                      <th className="num">Fold-by-fold</th>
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
                      <td className="bold-ink">Average</td>
                      <td className="num mono muted-num">{hc.drcOnlyMacro.macro_mae.toFixed(4)}</td>
                      <td className="num mono pine-val bold">{hc.calibratedMacro.macro_mae.toFixed(4)}</td>
                      <td className="num mono cobalt-val bold">{hc.foldLocalMacro.macro_mae.toFixed(4)}</td>
                    </tr>
                  </tfoot>
                </table>
              </div>
            </div>

            <div className="plate tdi-compact-plate">
              <div className="plate-title-with-tip">
                <span className="bold-ink">Delayed liver block</span>
                <span className="tdi-compact-nums mono">
                  {hc.tdiAblation.augmentedMacro.macro_mcc.toFixed(3)} →{' '}
                  <strong className="risk-val">{hc.tdiAblation.measuredOnlyMacro.macro_mcc.toFixed(3)}</strong>
                </span>
                <InfoTooltip
                  align="right"
                  ariaLabel="Honest check on delayed liver blocking without estimated non-blockers"
                  content={`For delayed liver blocking (where a drug shuts down an enzyme over time), tagging unmeasured non-blockers as inactive (${hc.tdiAblation.putativeNegCyp2d6.toLocaleString()} for CYP2D6 and ${hc.tdiAblation.putativeNegCyp3a4} for CYP3A4) boosts balance score (MCC) to ${hc.tdiAblation.augmentedMacro.macro_mcc.toFixed(3)}. Training only on directly measured drugs drops it to ${hc.tdiAblation.measuredOnlyMacro.macro_mcc.toFixed(3)}, below a simpler tree baseline (${hc.tdiAblation.measuredOnlyMorganMacro.macro_mcc.toFixed(3)}).`}
                />
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
