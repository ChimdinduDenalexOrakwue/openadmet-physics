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
    shortLabel: 'Exact text',
    countBadge: '12',
    headline: '12 exact text duplicates',
    detailNote:
      'Identical drug formulas that appeared in both training and test sets even after stripping off simple salt ions.',
    tone: 'cobalt',
  },
  {
    id: 'shape',
    shortLabel: '3D & salts',
    countBadge: '64',
    headline: '64 salt or 3D-shape copies',
    detailNote:
      'The same drug stored with different salt partners, charges, or 3D mirror shapes, mostly inside heart-safety datasets.',
    tone: 'cobalt',
  },
  {
    id: 'hydrogen',
    shortLabel: 'Atom shift',
    countBadge: '67',
    headline: '67 atom-shift duplicates (6 sets)',
    detailNote:
      'Forms where one hydrogen atom or electric charge shifted, changing the text formula while keeping the exact same heavy-atom backbone.',
    tone: 'vermilion',
  },
  {
    id: 'repeats',
    shortLabel: 'Train repeats',
    countBadge: '153',
    headline: '153 training repeats merged',
    detailNote:
      'Duplicate entries inside the training data itself (mostly liver-clearance rows) were merged so identical drugs never appear on both sides of a validation split.',
    tone: 'pine',
  },
];

const EXAMPLE_TABS: ReadonlyArray<{ id: 'tautomer' | 'charge' | 'real_tdc'; label: string }> = [
  { id: 'tautomer', label: 'H shift' },
  { id: 'charge', label: 'Charge' },
  { id: 'real_tdc', label: 'Real case' },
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
              Hidden duplicates{' '}
              <InfoTooltip
                ariaLabel="How the three-stage duplicate check works"
                content="The same molecule can show up in both training and test data under slightly different text formulas—after stripping salts, changing 3D mirror forms, or shifting one hydrogen atom or charge. Removing hidden overlaps from training data alone keeps every official test set untouched and honest."
              />
            </h2>
          </div>
        </div>

        <div className="stage-switcher-bar" role="tablist" aria-label="Duplicate type">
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
          <div className="plate leak-breakdown-plate">
            <div className="plate-head-stack">
              <div className="plate-title-with-tip">
                <h3 className="plate-title">{tabMeta.headline}</h3>
                <InfoTooltip
                  align="right"
                  ariaLabel="Exact dataset breakdown for removed training duplicates"
                  content={`${tabMeta.detailNote} The ${summary.stage3InchiKey14} atom-shift duplicates appeared across ${summary.stage3AffectedSplitCount} datasets: hERG_Karim (${summary.stage3HergKarimRows}), CYP2D6 (2), CYP3A4 (2), CYP2C19 (${summary.stage3Cyp2c19Rows}), CYP2C9 (1), and hERG (1), with none in CYP1A2. In total, ${summary.totalRemovedTrainRows} training rows were removed across ${summary.affectedSplitCount} datasets (${summary.stage3GlobalUniqueKeys} unique drug cores and ${summary.stage3HeavyAtomMismatches} mismatches).`}
                />
              </div>
            </div>

            <div className="table-scroll">
              {activeTab !== 'repeats' ? (
                <table className="editorial-table leak-table">
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th className="hide-mobile-col">Source</th>
                      <th className="num">Text</th>
                      <th className="num">3D/Salt</th>
                      <th className="num">Shift</th>
                      <th className="num">Total</th>
                      <th className="hide-mobile-col">Training rows</th>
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
                      <td className="bold-ink">Total ({summary.affectedSplitCount} sets)</td>
                      <td className="hide-mobile-col" />
                      <td className="num mono bold-ink">{summary.stage1Canonical}</td>
                      <td className="num mono bold-ink">{summary.stage2Connectivity}</td>
                      <td className="num mono risk-val bold">{summary.stage3InchiKey14}</td>
                      <td className="num mono bold-ink">{summary.totalRemovedTrainRows}</td>
                      <td className="mono pine-val hide-mobile-col">Test untouched</td>
                    </tr>
                  </tfoot>
                </table>
              ) : (
                <table className="editorial-table leak-table">
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th className="hide-mobile-col">Source</th>
                      <th className="num">Merged</th>
                      <th className="num">Training rows</th>
                      <th className="num hide-mobile-col">Test rows</th>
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
          </div>

          <div className="leak-right-stack">
            <div className="plate disguise-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">Disguised drug</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="How atom-core matching catches disguised duplicates"
                    content={`The first 14 letters of an InChIKey act like a barcode for a drug's main atom skeleton. Shifting a hydrogen atom or electric charge creates two different text codes (${activeExample.smilesA} vs. ${activeExample.smilesB}), yet both match the exact same core barcode (${activeExample.inchiKey14}).`}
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

              <div className="disguise-svg-frame">
                <DisguiseAtomSvg kind={activeExMeta.id} />
              </div>

              <div className="ik14-match-strip">
                <span className="mono ik14-tag">CORE ID</span>
                <code className="mono ik14-code">{activeExample.inchiKey14}</code>
                <InfoTooltip
                  align="right"
                  ariaLabel="Compare the two different formula codes for this drug"
                  content={`Training formula: ${activeExample.smilesA}. Test formula: ${activeExample.smilesB}. Even though the text looks different, both describe the exact same heavy-atom core (${activeExample.inchiKey14}).`}
                />
              </div>
            </div>

            <div className="plate herg-ablation-plate">
              <div className="plate-head-row">
                <div className="plate-title-with-tip">
                  <h3 className="plate-title">Heart safety check</h3>
                  <InfoTooltip
                    align="right"
                    ariaLabel="Details on the leak-cleaned heart safety check"
                    content="To test whether removing leaks hurts accuracy, we ran a separate five-seed check on the public hERG heart-channel test while leaving all 132 test drugs untouched. Removing the 7 overlapping drugs from training and validation actually nudged ranking accuracy up slightly, from 0.8633 to 0.8713 (p = 0.1875)—confirming the model was not relying on memorized answers."
                  />
                </div>
                <span className="mono muted-num">5 seeds</span>
              </div>

              <div className="herg-compare-grid">
                <div className="herg-stat-box">
                  <span className="mini-kpi-label mono">ORIGINAL</span>
                  <div className="herg-big-num mono">
                    {hergOfficial.evalFull[0].toFixed(3)}±{hergOfficial.evalFull[1].toFixed(3)}
                  </div>
                </div>

                <div className="herg-stat-box tone-pine-box">
                  <span className="mini-kpi-label mono">CLEANED</span>
                  <div className="herg-big-num mono pine-val">
                    {hergClean.evalFull[0].toFixed(3)}±{hergClean.evalFull[1].toFixed(3)}
                  </div>
                </div>
              </div>

              <div className="herg-delta-bar mono">
                <span className="pine-val bold">Δ+{hergClean.meanDeltaUnrounded.toFixed(4)}</span>
                <span className="muted-num">p={hergClean.wilcoxonP.toFixed(4)}</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
