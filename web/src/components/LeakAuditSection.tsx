import { useState } from 'react';
import rawData from '../data/openadmetData.json';
import type { OpenAdmetData } from '../data/types.ts';
import { DisguiseAtomSvg } from './Icons.tsx';
import { InfoTooltip } from './InfoTooltip.tsx';

const DATA = rawData as unknown as OpenAdmetData;

type LeakTab = 'text' | 'shape' | 'hydrogen' | 'repeats';

interface LeakTabMeta {
  id: LeakTab;
  shortLabel: string;
  countBadge: string;
  headline: string;
  plainCopy: string;
  tone: 'vermilion' | 'cobalt' | 'pine';
}

const LEAK_TABS: ReadonlyArray<LeakTabMeta> = [
  {
    id: 'text',
    shortLabel: 'Exact Text Copies',
    countBadge: '12',
    headline: '12 exact text copies across 7 public tests',
    plainCopy:
      'These study drugs match a test drug letter for letter after clearing salt tags. Even basic text checks spot them, yet all 12 stayed inside raw public data.',
    tone: 'cobalt',
  },
  {
    id: 'shape',
    shortLabel: '3D Shape & Salt Copies',
    countBadge: '64',
    headline: '64 mirror-shape and salt copies caught',
    plainCopy:
      'Clearing mirror flips and charge tags catches 64 more study copies. Most sat in two heart-safety sets (hERG_Karim and hERG).',
    tone: 'cobalt',
  },
  {
    id: 'hydrogen',
    shortLabel: 'Shifted-Hydrogen Disguises',
    countBadge: '67',
    headline: '67 disguised drugs across 6 public tests',
    plainCopy:
      'One moving hydrogen atom or charge makes the same drug look brand new as text. Checking the core atom frame catches 67 more copies across 6 public tests.',
    tone: 'vermilion',
  },
  {
    id: 'repeats',
    shortLabel: 'Repeat Study Cards',
    countBadge: '153',
    headline: '153 repeat cards inside one liver-clearance set',
    plainCopy:
      'We also merge repeated drugs inside each study set so copies never slip across practice folds. Final test sets stay untouched.',
    tone: 'pine',
  },
];

const EXAMPLE_TABS: ReadonlyArray<{ id: 'tautomer' | 'charge' | 'real_tdc'; label: string; plain: string }> = [
  {
    id: 'tautomer',
    label: 'Hopping H',
    plain: 'In water, one H atom hops from O to N. Text checks call them two drugs, but the core frame is the same.',
  },
  {
    id: 'charge',
    label: 'Charge Flip',
    plain: 'One file writes a neutral double bond; the other writes plus and minus charges. Both are the exact same drug.',
  },
  {
    id: 'real_tdc',
    label: 'Real Leak',
    plain: 'Found inside real public liver-enzyme tests (CYP2C9 & CYP2D6): charged form in study, neutral form in test.',
  },
];

export function LeakAuditSection() {
  const [activeTab, setActiveTab] = useState<LeakTab>('hydrogen');
  const [exampleIdx, setExampleIdx] = useState<number>(0);

  const { summary, affectedSplits, intraTrainSplits, chemicalExamples } = DATA.leakageAudit;
  const hergOfficial = DATA.tdc5Seed.officialTasks.find((t) => t.tdcName === 'hERG')!;
  const hergClean = DATA.tdc5Seed.hergCleanTrva;

  const tabMeta = LEAK_TABS.find((t) => t.id === activeTab) ?? LEAK_TABS[2];
  const activeExample = chemicalExamples[exampleIdx] ?? chemicalExamples[0];
  const activeExMeta = EXAMPLE_TABS[exampleIdx] ?? EXAMPLE_TABS[0];

  const getTabValue = (split: (typeof affectedSplits)[number]) => {
    if (activeTab === 'text') return split.stage1;
    if (activeTab === 'shape') return split.stage2;
    return split.stage3;
  };

  const maxBarVal =
    activeTab === 'repeats'
      ? Math.max(...intraTrainSplits.map((r) => r.duplicatesMerged), 1)
      : Math.max(...affectedSplits.map((r) => getTabValue(r)), 1);

  return (
    <section id="leak-audit" className="band-section">
      <div className="container">
        <div className="section-header-row">
          <div className="section-heading-stack">
            <h2 className="section-title">
              1. Catching hidden duplicate drugs{' '}
              <InfoTooltip
                ariaLabel="Technical details on the three-check molecule leak audit"
                content="Three-stage deduplication: (1) salt-stripped canonical SMILES (12 rows), (2) neutralized stereo-free connectivity (64 rows), and (3) 14-char InChIKey connectivity core (67 rows across 6 TDC splits; 59 global unique keys; 0/67 heavy-atom mismatches). All 143 removed rows span 7 TDC splits and come from training sets only — every official test split stays 100% untouched."
              />
            </h2>
            <p className="section-intro">
              One drug can look new on paper when its text changes. We found{' '}
              <strong>{summary.totalRemovedTrainRows}</strong> hidden copies across{' '}
              <strong>{summary.affectedSplitCount}</strong> public study sets and cut them before training. Zero test
              drugs were changed.
            </p>
          </div>
          <span className="plate-meta mono">
            {summary.totalRemovedTrainRows} copies cut · {summary.officialTestRowsAltered} test drugs edited
          </span>
        </div>

        {/* Plain-English 4-Tab Switcher */}
        <div className="stage-switcher-bar" role="tablist" aria-label="Duplicate drug check type">
          {LEAK_TABS.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={isActive}
                className={`stage-tab${isActive ? ' active' : ''} tone-${tab.tone}`}
                onClick={() => setActiveTab(tab.id)}
              >
                <span className="stage-tab-label">{tab.shortLabel}</span>
                <span className="stage-tab-count mono">{tab.countBadge}</span>
              </button>
            );
          })}
        </div>

        <div className="leak-grid">
          {/* Left Plate: Active Check Breakdown */}
          <div className="plate leak-breakdown-plate">
            <div className="plate-head-stack">
              <div className="plate-title-with-tip">
                <h3 className="plate-title">{tabMeta.headline}</h3>
                <InfoTooltip
                  align="right"
                  ariaLabel="Exact split breakdown for shifted-hydrogen and total removed rows"
                  content={`The ${summary.stage3InchiKey14} shifted-hydrogen/charge matches span ${summary.stage3AffectedSplitCount} TDC splits: hERG_Karim (${summary.stage3HergKarimRows}), CYP2C9 (1), CYP2D6 (2), CYP3A4 (2), hERG (1), and CYP2C19 (${summary.stage3Cyp2c19Rows}); CYP1A2 had 0. All ${summary.totalRemovedTrainRows} removed rows across all three checks span ${summary.affectedSplitCount} TDC splits. The ${summary.stage3InchiKey14} rows map to ${summary.stage3GlobalUniqueKeys} unique global InChIKey-14 cores (${summary.stage3PerSuiteKeySum} suite sum) with ${summary.stage3HeavyAtomMismatches}/67 heavy-atom mismatches.`}
                />
              </div>
              <p className="plate-caption">{tabMeta.plainCopy}</p>
            </div>

            {/* Clean 3-Box Summary Strip */}
            {activeTab !== 'repeats' ? (
              <div className="mini-kpi-strip mini-kpi-3">
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">TOTAL REMOVED</span>
                  <span className="mini-kpi-val mono">
                    {summary.totalRemovedTrainRows} rows ({summary.affectedSplitCount} tests)
                  </span>
                </div>
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">SHIFTED-H DISGUISES</span>
                  <span className="mini-kpi-val mono risk-val">
                    {summary.stage3InchiKey14} rows ({summary.stage3AffectedSplitCount} tests)
                  </span>
                </div>
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">TEST SETS EDITED</span>
                  <span className="mini-kpi-val mono pine-val">0 (100% untouched)</span>
                </div>
              </div>
            ) : (
              <div className="mini-kpi-strip mini-kpi-3">
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">MOST REPEATS</span>
                  <span className="mini-kpi-val mono risk-val">Clearance_Hep (153)</span>
                </div>
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">STUDY SET MERGED</span>
                  <span className="mini-kpi-val mono">970 → 817 drugs</span>
                </div>
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">LEAKS LEFT</span>
                  <span className="mini-kpi-val mono pine-val">0 across 17 sets</span>
                </div>
              </div>
            )}

            {/* Breakdown Table */}
            <div className="table-scroll">
              {activeTab !== 'repeats' ? (
                <table className="editorial-table leak-table">
                  <thead>
                    <tr>
                      <th>Public Test</th>
                      <th className="hide-mobile-col">Set</th>
                      <th className="num">Text</th>
                      <th className="num">Shape</th>
                      <th className="num">Shifted H</th>
                      <th className="num">Total</th>
                      <th className="hide-mobile-col">Study → Clean</th>
                    </tr>
                  </thead>
                  <tbody>
                    {affectedSplits.map((row) => {
                      const val = getTabValue(row);
                      const pct = val > 0 ? Math.max(8, Math.round((val / maxBarVal) * 100)) : 0;
                      const isOfficial = row.splitKind.startsWith('Official');
                      return (
                        <tr key={row.key} className={val > 0 ? 'row-active-stage' : 'row-muted-stage'}>
                          <td>
                            <div className="split-name-cell">
                              <span className="split-name mono">{row.label}</span>
                              <div className="inline-bar-track" aria-hidden="true">
                                <div
                                  className={`inline-bar-fill tone-${tabMeta.tone}`}
                                  style={{ width: `${pct}%` }}
                                />
                              </div>
                            </div>
                          </td>
                          <td className="hide-mobile-col">
                            <span className={`tag-badge ${isOfficial ? 'tag-cobalt' : 'tag-neutral'}`}>
                              {isOfficial ? 'Official' : 'Extended'}
                            </span>
                          </td>
                          <td className={`num mono${activeTab === 'text' && row.stage1 > 0 ? ' bold-ink' : ' muted-num'}`}>
                            {row.stage1}
                          </td>
                          <td className={`num mono${activeTab === 'shape' && row.stage2 > 0 ? ' bold-ink' : ' muted-num'}`}>
                            {row.stage2}
                          </td>
                          <td
                            className={`num mono${
                              activeTab === 'hydrogen' && row.stage3 > 0 ? ' risk-val bold' : ' muted-num'
                            }`}
                          >
                            {row.stage3}
                          </td>
                          <td className="num mono bold-ink">{row.totalRemoved}</td>
                          <td className="mono muted-num hide-mobile-col">
                            {row.rawTrain.toLocaleString()} → {row.cleanTrain.toLocaleString()}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                  <tfoot>
                    <tr>
                      <td className="bold-ink">7 Tests Total (6 with Shifted H)</td>
                      <td className="hide-mobile-col" />
                      <td className="num mono bold-ink">{summary.stage1Canonical}</td>
                      <td className="num mono bold-ink">{summary.stage2Connectivity}</td>
                      <td className="num mono risk-val bold">{summary.stage3InchiKey14}</td>
                      <td className="num mono bold-ink">{summary.totalRemovedTrainRows}</td>
                      <td className="mono pine-val hide-mobile-col">0 leaks left</td>
                    </tr>
                  </tfoot>
                </table>
              ) : (
                <table className="editorial-table leak-table">
                  <thead>
                    <tr>
                      <th>Public Test</th>
                      <th className="hide-mobile-col">Set</th>
                      <th className="num">Merged</th>
                      <th className="num">Study → Clean</th>
                      <th className="num hide-mobile-col">Test (Untouched)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {intraTrainSplits.slice(0, 8).map((row) => {
                      const pct = Math.max(6, Math.round((row.duplicatesMerged / maxBarVal) * 100));
                      const isTop = row.key === 'TDC::Clearance_Hepatocyte_AZ';
                      return (
                        <tr key={row.key} className={isTop ? 'highlight-warm-row' : undefined}>
                          <td>
                            <div className="split-name-cell">
                              <span className="split-name mono">{row.label}</span>
                              <div className="inline-bar-track" aria-hidden="true">
                                <div
                                  className={`inline-bar-fill ${isTop ? 'tone-vermilion' : 'tone-pine'}`}
                                  style={{ width: `${pct}%` }}
                                />
                              </div>
                            </div>
                          </td>
                          <td className="hide-mobile-col">
                            <span
                              className={`tag-badge ${
                                row.splitKind.startsWith('Official') ? 'tag-cobalt' : 'tag-neutral'
                              }`}
                            >
                              {row.splitKind.startsWith('Official') ? 'Official' : 'Extended'}
                            </span>
                          </td>
                          <td className={`num mono bold ${isTop ? 'risk-val' : 'pine-val'}`}>
                            {row.duplicatesMerged}
                          </td>
                          <td className="num mono">
                            {row.rawTrain.toLocaleString()} → {row.cleanTrain.toLocaleString()}
                          </td>
                          <td className="num mono muted-num hide-mobile-col">{row.testCount.toLocaleString()}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>

            <div className="plate-foot-note">
              The <strong>{summary.stage3InchiKey14}</strong> shifted-hydrogen disguises span{' '}
              <strong>{summary.stage3AffectedSplitCount}</strong> public splits ({summary.stage3HergKarimRows} in{' '}
              <span className="mono">hERG_Karim</span>, 6 across 4 official splits, 2 in{' '}
              <span className="mono">CYP2C19</span>). All 4 OpenADMET challenge sets had 0 leaks.
            </div>
          </div>

          {/* Right Column: Visual Disguise Diagram + Heart-Safety Clean Check */}
          <div className="leak-right-stack">
            {/* Upgraded Visual Disguise Card */}
            <div className="plate disguise-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">See how one moving atom fools text checks</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="How InChIKey-14 catches shifted hydrogen and charge forms"
                    content="The first 14 characters of an InChIKey encode only the heavy-atom connectivity frame. Shifting a hydrogen atom (tautomer) or formal charge alters later blocks, not the first 14 characters — so both forms share one core ID."
                  />
                </div>
                <div className="mini-tab-row" role="tablist" aria-label="Disguised drug example">
                  {EXAMPLE_TABS.map((ex, idx) => (
                    <button
                      key={ex.id}
                      type="button"
                      role="tab"
                      aria-selected={exampleIdx === idx}
                      className={`mini-tab${exampleIdx === idx ? ' active' : ''}`}
                      onClick={() => setExampleIdx(idx)}
                    >
                      {ex.label}
                    </button>
                  ))}
                </div>
              </div>

              <p className="plate-caption">{activeExMeta.plain}</p>

              {/* Visual Study Set vs Final Exam Diagram */}
              <div className="disguise-svg-frame">
                <DisguiseAtomSvg kind={activeExMeta.id} />
              </div>

              {/* Plain Verdict Row */}
              <div className="disguise-verdict-row">
                <div className="verdict-chip verdict-miss">
                  <span className="verdict-kicker mono">TEXT CHECK</span>
                  <span className="verdict-text">&ldquo;Different!&rdquo;</span>
                </div>
                <div className="verdict-chip verdict-catch">
                  <span className="verdict-kicker mono">OUR ATOM-CORE CHECK</span>
                  <span className="verdict-text">&ldquo;Same drug — removed from study set!&rdquo;</span>
                </div>
              </div>

              <div className="ik14-match-strip">
                <span className="mono ik14-tag">SHARED CORE ID</span>
                <code className="mono ik14-code">{activeExample.inchiKey14}</code>
                <span className="ik14-src mono">
                  {activeExample.smilesA.slice(0, 18)}
                  {activeExample.smilesA.length > 18 ? '…' : ''} ≠ {activeExample.smilesB.slice(0, 18)}
                  {activeExample.smilesB.length > 18 ? '…' : ''}
                </span>
              </div>
            </div>

            {/* Heart-Safety Clean Split Check */}
            <div className="plate herg-ablation-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">Heart-safety clean check (hERG)</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="Technical details on the separated hERG clean_trva 5-seed ablation"
                    content="Kept strictly separate from official unmodified PyTDC leaderboard scores. Here we remove test overlaps from both train ([5,6,5,7,6]) and validation ([2,1,2,0,1]) across Seeds 1–5, leaving 0 overlap while test (n = 132) stays untouched. Raw InChIKey-14 overlap is 6/523; 3-key union is 7/523. Exact 4-decimal scores: 0.8633 ± 0.0109 vs. 0.8713 ± 0.0068 (mean Δ +0.007987, two-sided Wilcoxon p = 0.1875)."
                  />
                </div>
                <span className="tag-badge tag-cobalt">5-Run Check</span>
              </div>

              <p className="plate-caption">
                Removing overlapping copies from both study and check splits nudges scores up on{' '}
                <strong>{hergClean.nSeedsImproved} of 5</strong> runs.
              </p>

              <div className="herg-compare-grid">
                <div className="herg-stat-box">
                  <span className="mini-kpi-label mono">ORIGINAL PUBLIC SPLIT</span>
                  <div className="herg-big-num mono">
                    {hergOfficial.evalFull[0].toFixed(3)} ± {hergOfficial.evalFull[1].toFixed(3)}
                  </div>
                  <div className="herg-sub mono">MapLight: {hergOfficial.evalMaplight[0].toFixed(3)}</div>
                </div>

                <div className="herg-stat-box tone-pine-box">
                  <span className="mini-kpi-label mono">COPIES REMOVED</span>
                  <div className="herg-big-num mono pine-val">
                    {hergClean.evalFull[0].toFixed(3)} ± {hergClean.evalFull[1].toFixed(3)}
                  </div>
                  <div className="herg-sub mono">MapLight: {hergClean.evalMaplight[0].toFixed(3)}</div>
                </div>
              </div>

              <div className="herg-delta-bar">
                <span>
                  Observed positive shift:{' '}
                  <strong className="mono pine-val">+{hergClean.meanDeltaUnrounded.toFixed(4)}</strong> (
                  {hergClean.nSeedsImproved}/5 higher)
                </span>
                <span className="mono muted-num">p = {hergClean.wilcoxonP.toFixed(4)} (small n = 5)</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
