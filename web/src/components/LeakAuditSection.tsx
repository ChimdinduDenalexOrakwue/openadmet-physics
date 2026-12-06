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
  detailNote: string;
  tone: 'vermilion' | 'cobalt' | 'pine';
}

const LEAK_TABS: ReadonlyArray<LeakTabMeta> = [
  {
    id: 'text',
    shortLabel: 'SMILES',
    countBadge: '12',
    headline: '12 canonical SMILES leaks (7 splits)',
    detailNote:
      'Salt-stripped canonical SMILES matches still present between raw training and official test rows.',
    tone: 'cobalt',
  },
  {
    id: 'shape',
    shortLabel: 'Connectivity',
    countBadge: '64',
    headline: '64 stereo / salt connectivity leaks',
    detailNote:
      'Neutralized stereo-free connectivity duplicates caught across raw training sets, primarily hERG_Karim and hERG.',
    tone: 'cobalt',
  },
  {
    id: 'hydrogen',
    shortLabel: 'InChIKey-14',
    countBadge: '67',
    headline: '67 shifted-H / charge leaks (6 splits)',
    detailNote:
      'Tautomer and formal-charge forms that change SMILES strings while sharing the same 14-character heavy-atom core.',
    tone: 'vermilion',
  },
  {
    id: 'repeats',
    shortLabel: 'Intra-train',
    countBadge: '153',
    headline: '153 intra-train repeats merged (Clearance_Hep)',
    detailNote:
      'Duplicate training rows merged prior to cross-validation so identical molecules never span folds. Official test splits stay untouched.',
    tone: 'pine',
  },
];

const EXAMPLE_TABS: ReadonlyArray<{ id: 'tautomer' | 'charge' | 'real_tdc'; label: string }> = [
  { id: 'tautomer', label: 'Tautomer' },
  { id: 'charge', label: 'Charge' },
  { id: 'real_tdc', label: 'CYP leak' },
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
              1. Molecule leak audit{' '}
              <InfoTooltip
                ariaLabel="Technical details on the three-stage molecule leak audit"
                content="Three-stage deduplication: (1) salt-stripped canonical SMILES (12 rows), (2) neutralized stereo-free connectivity (64 rows), and (3) 14-char InChIKey connectivity core (67 rows across 6 TDC splits; 59 global unique keys; 0/67 heavy-atom mismatches). All 143 removed rows span 7 TDC splits and come from training sets only — every official test split stays 100% untouched."
              />
            </h2>
          </div>
          <span className="plate-meta mono">
            {summary.totalRemovedTrainRows} removed ({summary.affectedSplitCount} splits) · {summary.officialTestRowsAltered} test edits
          </span>
        </div>

        {/* 4-Stage Switcher */}
        <div className="stage-switcher-bar" role="tablist" aria-label="Deduplication stage">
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
          {/* Left Plate: Active Stage Breakdown */}
          <div className="plate leak-breakdown-plate">
            <div className="plate-head-stack">
              <div className="plate-title-with-tip">
                <h3 className="plate-title">{tabMeta.headline}</h3>
                <InfoTooltip
                  align="right"
                  ariaLabel="Exact split breakdown for shifted-hydrogen and total removed rows"
                  content={`${tabMeta.detailNote} The ${summary.stage3InchiKey14} shifted-hydrogen/charge matches span ${summary.stage3AffectedSplitCount} TDC splits: hERG_Karim (${summary.stage3HergKarimRows}), CYP2C9 (1), CYP2D6 (2), CYP3A4 (2), hERG (1), and CYP2C19 (${summary.stage3Cyp2c19Rows}); CYP1A2 had 0. All ${summary.totalRemovedTrainRows} removed rows span ${summary.affectedSplitCount} TDC splits (${summary.stage3GlobalUniqueKeys} global unique InChIKey-14 keys; ${summary.stage3HeavyAtomMismatches}/67 heavy-atom mismatches). All 4 OpenADMET challenge sets had 0 leaks.`}
                />
              </div>
            </div>

            {/* Breakdown Table */}
            <div className="table-scroll">
              {activeTab !== 'repeats' ? (
                <table className="editorial-table leak-table">
                  <thead>
                    <tr>
                      <th>Split</th>
                      <th className="hide-mobile-col">Kind</th>
                      <th className="num">S1</th>
                      <th className="num">S2</th>
                      <th className="num">S3</th>
                      <th className="num">Total</th>
                      <th className="hide-mobile-col">Train → Clean</th>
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
                              {isOfficial ? 'Official' : 'Ext'}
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
                      <td className="bold-ink">
                        Total ({summary.affectedSplitCount} splits · {summary.stage3AffectedSplitCount} S3)
                      </td>
                      <td className="hide-mobile-col" />
                      <td className="num mono bold-ink">{summary.stage1Canonical}</td>
                      <td className="num mono bold-ink">{summary.stage2Connectivity}</td>
                      <td className="num mono risk-val bold">{summary.stage3InchiKey14}</td>
                      <td className="num mono bold-ink">{summary.totalRemovedTrainRows}</td>
                      <td className="mono pine-val hide-mobile-col">0 test edits</td>
                    </tr>
                  </tfoot>
                </table>
              ) : (
                <table className="editorial-table leak-table">
                  <thead>
                    <tr>
                      <th>Split</th>
                      <th className="hide-mobile-col">Kind</th>
                      <th className="num">Merged</th>
                      <th className="num">Train → Clean</th>
                      <th className="num hide-mobile-col">Test</th>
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
                              {row.splitKind.startsWith('Official') ? 'Official' : 'Ext'}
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
          </div>

          {/* Right Column: Shifted-Atom Disguise + hERG Clean-Split Check */}
          <div className="leak-right-stack">
            <div className="plate disguise-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">InChIKey-14 match</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="How InChIKey-14 catches shifted hydrogen and charge forms"
                    content="The first 14 characters of an InChIKey encode only the heavy-atom connectivity frame. Shifting a hydrogen atom (tautomer) or formal charge alters SMILES strings and later InChIKey blocks, not the first 14 characters — so both forms share one core ID."
                  />
                </div>
                <div className="mini-tab-row" role="tablist" aria-label="Disguised molecule example">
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

              <div className="disguise-svg-frame">
                <DisguiseAtomSvg kind={activeExMeta.id} />
              </div>

              <div className="ik14-match-strip">
                <span className="mono ik14-tag">IK14</span>
                <code className="mono ik14-code">{activeExample.inchiKey14}</code>
                <span className="ik14-src mono">
                  {activeExample.smilesA.slice(0, 18)}
                  {activeExample.smilesA.length > 18 ? '…' : ''} ≠ {activeExample.smilesB.slice(0, 18)}
                  {activeExample.smilesB.length > 18 ? '…' : ''}
                </span>
              </div>
            </div>

            <div className="plate herg-ablation-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">hERG leak-free ablation</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="Technical details on the separated hERG clean_trva 5-seed ablation"
                    content="Kept strictly separate from official unmodified PyTDC leaderboard scores. Here we remove test overlaps from both train ([5,6,5,7,6]) and validation ([2,1,2,0,1]) across Seeds 1–5, leaving 0 overlap while test (n = 132) stays untouched. Raw InChIKey-14 overlap is 6/523; 3-key union is 7/523. Exact 4-decimal scores: 0.8633 ± 0.0109 vs. 0.8713 ± 0.0068 (mean Δ +0.007987, two-sided Wilcoxon p = 0.1875)."
                  />
                </div>
                <span className="mono muted-num">5 seeds</span>
              </div>

              <div className="herg-compare-grid">
                <div className="herg-stat-box">
                  <span className="mini-kpi-label mono">OFFICIAL</span>
                  <div className="herg-big-num mono">
                    {hergOfficial.evalFull[0].toFixed(3)} ± {hergOfficial.evalFull[1].toFixed(3)}
                  </div>
                  <div className="herg-sub mono">MapLight {hergOfficial.evalMaplight[0].toFixed(3)}</div>
                </div>

                <div className="herg-stat-box tone-pine-box">
                  <span className="mini-kpi-label mono">CLEAN</span>
                  <div className="herg-big-num mono pine-val">
                    {hergClean.evalFull[0].toFixed(3)} ± {hergClean.evalFull[1].toFixed(3)}
                  </div>
                  <div className="herg-sub mono">MapLight {hergClean.evalMaplight[0].toFixed(3)}</div>
                </div>
              </div>

              <div className="herg-delta-bar mono">
                <span className="pine-val bold">
                  Δ +{hergClean.meanDeltaUnrounded.toFixed(4)} ({hergClean.nSeedsImproved}/5)
                </span>
                <span className="muted-num">p = {hergClean.wilcoxonP.toFixed(4)}</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
