import { useState } from 'react';
import rawData from '../data/openadmetData.json';
import type { OpenAdmetData } from '../data/types.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

const DATA = rawData as unknown as OpenAdmetData;

type LeakStage = 'stage1' | 'stage2' | 'stage3' | 'intratrain';

interface StageTabMeta {
  id: LeakStage;
  shortLabel: string;
  countBadge: string;
  headline: string;
  plainCopy: string;
  tone: 'vermilion' | 'cobalt' | 'pine';
}

const STAGE_TABS: ReadonlyArray<StageTabMeta> = [
  {
    id: 'stage1',
    shortLabel: 'Stage 1: Canonical SMILES',
    countBadge: '12',
    headline: '12 exact text copies across 7 TDC splits',
    plainCopy:
      'These train rows match a test drug letter-for-letter after cleaning salts. Even basic SMILES filters catch them, yet all 12 still sat inside raw public splits.',
    tone: 'cobalt',
  },
  {
    id: 'stage2',
    shortLabel: 'Stage 2: Connectivity & Stereo',
    countBadge: '64',
    headline: '64 stereoisomer and charge-normalized matches',
    plainCopy:
      'Stripping mirror-image tags and neutralizing charges catches 64 more leaking train rows. Most sit in hERG_Karim (56) and official TDC hERG (5).',
    tone: 'cobalt',
  },
  {
    id: 'stage3',
    shortLabel: 'Stage 3: Tautomer & Charge InChIKey-14',
    countBadge: '67',
    headline: '67 disguised drug copies missed by SMILES filters',
    plainCopy:
      'Matching the 14-character InChIKey connectivity core catches 67 more leaking train rows (59 global unique keys; 62 per-suite sum; 0/67 heavy-atom mismatches).',
    tone: 'vermilion',
  },
  {
    id: 'intratrain',
    shortLabel: 'Intra-Train Duplicates',
    countBadge: '153 Hep.',
    headline: '153 repeated drugs inside Clearance_Hepatocyte_AZ train',
    plainCopy:
      'Before cross-validation, we also merge exact duplicate drugs inside each training set so copies cannot leak across CV folds. Official test splits stay untouched.',
    tone: 'pine',
  },
];

export function LeakAuditSection() {
  const [activeStage, setActiveStage] = useState<LeakStage>('stage3');
  const [exampleIdx, setExampleIdx] = useState<number>(0);

  const { summary, affectedSplits, intraTrainSplits, chemicalExamples } = DATA.leakageAudit;
  const hergOfficial = DATA.tdc5Seed.officialTasks.find((t) => t.tdcName === 'hERG')!;
  const hergClean = DATA.tdc5Seed.hergCleanTrva;

  const stageMeta = STAGE_TABS.find((t) => t.id === activeStage) ?? STAGE_TABS[2];
  const activeExample = chemicalExamples[exampleIdx] ?? chemicalExamples[0];

  const getStageValue = (split: (typeof affectedSplits)[number]) => {
    if (activeStage === 'stage1') return split.stage1;
    if (activeStage === 'stage2') return split.stage2;
    return split.stage3;
  };

  const maxStageVal =
    activeStage === 'intratrain'
      ? Math.max(...intraTrainSplits.map((r) => r.duplicatesMerged), 1)
      : Math.max(...affectedSplits.map((r) => getStageValue(r)), 1);

  return (
    <section id="leak-audit" className="band-section">
      <div className="container">
        <div className="section-header-row">
          <div className="section-heading-stack">
            <h2 className="section-title">
              3-Stage Chemical Leak &amp; Tautomer Inspector{' '}
              <InfoTooltip
                ariaLabel="About the 3-stage chemical leak audit"
                content="We check train and test overlap in three steps: (1) clean canonical SMILES, (2) neutral stereo-free bonds, and (3) the 14-char InChIKey core. We drop leaking train rows only. Every official test set stays 100% untouched."
              />
            </h2>
            <p className="section-intro">
              Standard text checks miss identical drugs written in a shifted hydrogen or charge form. Our 3-stage audit
              found <strong>{summary.totalRemovedTrainRows}</strong> leaking train rows across{' '}
              <strong>{summary.affectedSplitCount}</strong> TDC splits and cut overlap to{' '}
              <span className="mono">0 / 0 / 0</span> across all 17 suites.
            </p>
          </div>
          <span className="plate-meta mono">
            {summary.totalRemovedTrainRows} leaks cut · {summary.officialTestRowsAltered} test rows altered
          </span>
        </div>

        {/* Interactive 4-Stage Switcher */}
        <div className="stage-switcher-bar" role="tablist" aria-label="Chemical leakage audit stage">
          {STAGE_TABS.map((tab) => {
            const isActive = activeStage === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={isActive}
                className={`stage-tab${isActive ? ' active' : ''} tone-${tab.tone}`}
                onClick={() => setActiveStage(tab.id)}
              >
                <span className="stage-tab-label">{tab.shortLabel}</span>
                <span className="stage-tab-count mono">{tab.countBadge}</span>
              </button>
            );
          })}
        </div>

        <div className="leak-grid">
          {/* Left Plate: Active Stage Per-Suite Breakdown */}
          <div className="plate leak-breakdown-plate">
            <div className="plate-head-stack">
              <div className="plate-title-with-tip">
                <h3 className="plate-title">{stageMeta.headline}</h3>
                <InfoTooltip
                  align="right"
                  ariaLabel="Stage 3 unique key reconciliation"
                  content={`Stage 3 cuts ${summary.stage3InchiKey14} train rows across 7 TDC splits: ${summary.stage3HergKarimRows} in hERG_Karim, ${summary.stage3OfficialAdmetGroupRows} across 4 official admet_group splits (CYP2C9 1, CYP2D6 2, CYP3A4 2, hERG 1), and ${summary.stage3Cyp2c19Rows} in CYP2C19. Those 67 rows map to ${summary.stage3GlobalUniqueKeys} unique global keys (${summary.stage3PerSuiteKeySum} suite sum) with ${summary.stage3HeavyAtomMismatches}/67 heavy-atom mismatches.`}
                />
              </div>
              <p className="plate-caption">{stageMeta.plainCopy}</p>
            </div>

            {/* KPI Mini-Strip inside Left Plate */}
            {activeStage !== 'intratrain' ? (
              <div className="mini-kpi-strip">
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">TOTAL CUT (7 SPLITS)</span>
                  <span className="mini-kpi-val mono">{summary.totalRemovedTrainRows} rows</span>
                </div>
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">STAGE 3 KEYS</span>
                  <span className="mini-kpi-val mono">
                    {summary.stage3GlobalUniqueKeys} global / {summary.stage3PerSuiteKeySum} sum
                  </span>
                </div>
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">HEAVY-ATOM MISMATCH</span>
                  <span className="mini-kpi-val mono pine-val">
                    {summary.stage3HeavyAtomMismatches} / {summary.stage3InchiKey14}
                  </span>
                </div>
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">OFFICIAL TEST SPLITS</span>
                  <span className="mini-kpi-val mono pine-val">100% untouched</span>
                </div>
              </div>
            ) : (
              <div className="mini-kpi-strip">
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">TOP DUPLICATE SUITE</span>
                  <span className="mini-kpi-val mono risk-val">Clearance_Hep (153)</span>
                </div>
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">TRAIN ROWS MERGED</span>
                  <span className="mini-kpi-val mono">970 → 817</span>
                </div>
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">SECOND LARGEST</span>
                  <span className="mini-kpi-val mono">hERG_Karim (125)</span>
                </div>
                <div className="mini-kpi">
                  <span className="mini-kpi-label mono">CROSS-FOLD SCAFFOLDS</span>
                  <span className="mini-kpi-val mono pine-val">0 / 17 suites</span>
                </div>
              </div>
            )}

            {/* Table + Visual Bar Breakdown */}
            <div className="table-scroll">
              {activeStage !== 'intratrain' ? (
                <table className="editorial-table leak-table">
                  <thead>
                    <tr>
                      <th>TDC Split</th>
                      <th className="hide-mobile-col">Group</th>
                      <th className="num">S1</th>
                      <th className="num">S2</th>
                      <th className="num">S3 (IK-14)</th>
                      <th className="num">Total Cut</th>
                      <th className="hide-mobile-col">Train → Clean (Test)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {affectedSplits.map((row) => {
                      const val = getStageValue(row);
                      const pct = val > 0 ? Math.max(8, Math.round((val / maxStageVal) * 100)) : 0;
                      const isOfficial = row.splitKind.startsWith('Official');
                      return (
                        <tr key={row.key} className={val > 0 ? 'row-active-stage' : 'row-muted-stage'}>
                          <td>
                            <div className="split-name-cell">
                              <span className="split-name mono">{row.label}</span>
                              <div className="inline-bar-track" aria-hidden="true">
                                <div
                                  className={`inline-bar-fill tone-${stageMeta.tone}`}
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
                          <td className={`num mono${activeStage === 'stage1' && row.stage1 > 0 ? ' bold-ink' : ' muted-num'}`}>
                            {row.stage1}
                          </td>
                          <td className={`num mono${activeStage === 'stage2' && row.stage2 > 0 ? ' bold-ink' : ' muted-num'}`}>
                            {row.stage2}
                          </td>
                          <td
                            className={`num mono${
                              activeStage === 'stage3' && row.stage3 > 0 ? ' risk-val bold' : ' muted-num'
                            }`}
                          >
                            {row.stage3}
                          </td>
                          <td className="num mono bold-ink">{row.totalRemoved}</td>
                          <td className="mono muted-num hide-mobile-col">
                            {row.rawTrain.toLocaleString()} → {row.cleanTrain.toLocaleString()} ({row.testCount.toLocaleString()})
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                  <tfoot>
                    <tr>
                      <td colSpan={2} className="bold-ink">
                        7 Affected TDC Splits (10 others had 0)
                      </td>
                      <td className="num mono bold-ink">{summary.stage1Canonical}</td>
                      <td className="num mono bold-ink">{summary.stage2Connectivity}</td>
                      <td className="num mono risk-val bold">{summary.stage3InchiKey14}</td>
                      <td className="num mono bold-ink">{summary.totalRemovedTrainRows}</td>
                      <td className="mono pine-val hide-mobile-col">Post-clean: 0 / 0 / 0</td>
                    </tr>
                  </tfoot>
                </table>
              ) : (
                <table className="editorial-table leak-table">
                  <thead>
                    <tr>
                      <th>TDC Suite</th>
                      <th className="hide-mobile-col">Group</th>
                      <th className="num">Merged Copies</th>
                      <th className="num">Train → Clean</th>
                      <th className="num hide-mobile-col">Test (Untouched)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {intraTrainSplits.slice(0, 8).map((row) => {
                      const pct = Math.max(6, Math.round((row.duplicatesMerged / maxStageVal) * 100));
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
              <strong>Stage-3 breakdown:</strong> {summary.stage3HergKarimRows} rows in{' '}
              <span className="mono">hERG_Karim</span>, {summary.stage3OfficialAdmetGroupRows} across 4 official{' '}
              <span className="mono">admet_group</span> splits, and {summary.stage3Cyp2c19Rows} in{' '}
              <span className="mono">CYP2C19_Veith</span>. All 4 OpenADMET challenge suites had 0 train-test overlap.
            </div>
          </div>

          {/* Right Column: Stacked Visual Disguise Card + Separated hERG Ablation Card */}
          <div className="leak-right-stack">
            {/* Chemical-Form Disguise Interactive Card */}
            <div className="plate disguise-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">How one drug fools a SMILES filter</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="Why InChIKey-14 catches tautomers and charge forms"
                    content="The first 14 letters of an InChIKey track only the core atom links. Moving a hydrogen atom or formal charge changes later blocks, not the first 14 letters. So both forms share one key."
                  />
                </div>
                <div className="mini-tab-row" role="tablist" aria-label="Chemical disguise example">
                  {['H-Shift', 'Charge', 'Real TDC'].map((lbl, idx) => (
                    <button
                      key={lbl}
                      type="button"
                      role="tab"
                      aria-selected={exampleIdx === idx}
                      className={`mini-tab${exampleIdx === idx ? ' active' : ''}`}
                      onClick={() => setExampleIdx(idx)}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>

              <p className="plate-caption">{activeExample.plainExplain}</p>

              {/* Side-by-Side Disguise Comparison SVG + SMILES */}
              <div className="disguise-pair-grid">
                <div className="disguise-form-box form-train">
                  <span className="form-kicker mono">TRAIN FORM</span>
                  <div className="form-label">{activeExample.labelA}</div>
                  <code className="form-smiles mono">{activeExample.smilesA}</code>
                </div>
                <div className="disguise-arrow-col" aria-hidden="true">
                  <span className="disguise-neq mono">SMILES ≠</span>
                  <span className="disguise-eq mono">IK-14 =</span>
                </div>
                <div className="disguise-form-box form-test">
                  <span className="form-kicker mono">TEST FORM</span>
                  <div className="form-label">{activeExample.labelB}</div>
                  <code className="form-smiles mono">{activeExample.smilesB}</code>
                </div>
              </div>

              <div className="ik14-match-strip">
                <span className="mono ik14-tag">SHARED INCHIKEY-14</span>
                <code className="mono ik14-code">{activeExample.inchiKey14}</code>
                <span className="ik14-src">{activeExample.sourceNote}</span>
              </div>
            </div>

            {/* Separated 5-Seed hERG Clean Ablation Card */}
            <div className="plate herg-ablation-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">Separated hERG 5-Seed Clean Ablation</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="About the separated hERG clean_trva 5-seed ablation"
                    content="Kept separate from official unmodified PyTDC runs. Here we drop test overlaps from BOTH train ([5,6,5,7,6]) and valid ([2,1,2,0,1]) across Seeds 1–5. That leaves 0 overlap in train and valid, while test (n = 132) stays untouched. Raw IK-14 overlap is 6/523; 3-key union is 7/523."
                  />
                </div>
                <span className="tag-badge tag-cobalt">Separate Ablation</span>
              </div>

              <p className="plate-caption">
                Removing the <span className="mono">{hergClean.rawIk14Overlap}</span> raw IK-14 (
                <span className="mono">{hergClean.unionOverlap}</span> union) overlaps from both train and valid moves{' '}
                <strong>PhysNet Full</strong> upward on 4 of 5 seeds.
              </p>

              <div className="herg-compare-grid">
                <div className="herg-stat-box">
                  <span className="mini-kpi-label mono">OFFICIAL UNMODIFIED</span>
                  <div className="herg-big-num mono">
                    {hergOfficial.evalFull[0].toFixed(3)} ± {hergOfficial.evalFull[1].toFixed(3)}
                  </div>
                  <div className="herg-sub mono">
                    Exact {hergOfficial.exactMean4.toFixed(4)} ± {hergOfficial.exactStd4.toFixed(4)} · MapLight{' '}
                    {hergOfficial.evalMaplight[0].toFixed(3)}
                  </div>
                </div>

                <div className="herg-stat-box tone-pine-box">
                  <span className="mini-kpi-label mono">CLEAN_TRVA (0 OVERLAP)</span>
                  <div className="herg-big-num mono pine-val">
                    {hergClean.evalFull[0].toFixed(3)} ± {hergClean.evalFull[1].toFixed(3)}
                  </div>
                  <div className="herg-sub mono">
                    Exact {hergClean.exactMean4.toFixed(4)} ± {hergClean.exactStd4.toFixed(4)} · MapLight{' '}
                    {hergClean.evalMaplight[0].toFixed(3)}
                  </div>
                </div>
              </div>

              <div className="herg-delta-bar">
                <span>
                  Observed positive shift:{' '}
                  <strong className="mono pine-val">+{hergClean.meanDeltaUnrounded.toFixed(6)}</strong> (
                  {hergClean.nSeedsImproved}/5 seeds higher)
                </span>
                <span className="mono muted-num">
                  Wilcoxon p = {hergClean.wilcoxonP.toFixed(4)} (not significant at n = 5)
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
