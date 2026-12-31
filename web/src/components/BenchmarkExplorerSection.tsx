import { useMemo, useState } from 'react';
import rawData from '../data/openadmetData.json';
import { RELEASE_URL, type CuratedEndpoint, type OpenAdmetData } from '../data/types.ts';
import { SearchIcon, StepElectronSvg, StepProteinDockSvg, StepShapeSvg } from './Icons.tsx';
import { InfoTooltip } from './InfoTooltip.tsx';

const DATA = rawData as unknown as OpenAdmetData;

type ExplorerTab = 'curated29' | 'tdc5seed' | 'physics6';
type DomainFilter = 'all' | 'metabolism_cyp' | 'toxicity' | 'clearance_adme' | 'retrospective';
type SortKey = 'default' | 'full' | 'gain_maplight' | 'fold_delta' | 'n_test';

const COMPACT_ROW_COUNT = 12;

const METRIC_PLAIN: Record<string, string> = {
  AUPRC: 'Hits',
  AUROC: 'Rank',
  MCC: 'Bal',
  MAE: 'Error',
  Spearman: 'Order',
};

const PROTEIN_PLAIN_ROLES: Record<
  string,
  { plainName: string; plainPocket: string; shortSignal: string; tooltipNote: string }
> = {
  '7CN1': {
    plainName: 'Heart channel (hERG)',
    plainPocket: 'Heartbeat potassium pore',
    shortSignal: 'Rank 0.654 (test) · 0.668 (all)',
    tooltipNote:
      'Docking score alone ranks heart-channel blockers with 0.6542 accuracy on 132 test drugs (0.6678 across 635 total drugs) without any machine learning.',
  },
  '4D6Z': {
    plainName: 'Liver enzyme CYP3A4',
    plainPocket: 'Broad breakdown pocket',
    shortSignal: 'Fat-affinity +0.50 · Docking −0.33',
    tooltipNote:
      'Large fat-loving molecules bind most tightly here (correlation +0.50), along with iron-binding nitrogen rings (+0.32) and 3D docking score (−0.33).',
  },
  '4WNU': {
    plainName: 'Liver enzyme CYP2D6',
    plainPocket: 'Basic-drug pocket',
    shortSignal: 'Positive charge +0.32 · pKa +0.30',
    tooltipNote:
      'An acidic pocket wall pulls in positively charged basic drugs (fat-loving base correlation +0.32, basic pKa +0.30, 3D docking −0.15).',
  },
  '1R9O': {
    plainName: 'Liver enzyme CYP2C9',
    plainPocket: 'Polar-ring pocket',
    shortSignal: 'LogD7.4 +0.48 · Docking −0.38',
    tooltipNote:
      'Water-versus-fat balance at blood pH (+0.48) and 3D docking fit (−0.38) both track how strongly drugs block this polar-aromatic pocket.',
  },
  '2HI4': {
    plainName: 'Liver enzyme CYP1A2',
    plainPocket: 'Flat aromatic slot',
    shortSignal: 'Flatness +0.56 · Docking −0.24',
    tooltipNote:
      'Because this enzyme pocket is a narrow slot, flat ring-shaped drugs fit best (molecular flatness correlation +0.56, 3D docking −0.24).',
  },
  '1M13': {
    plainName: 'Liver sensor PXR',
    plainPocket: 'Nuclear receptor dome',
    shortSignal: 'Bulky fit +0.60 · Docking −0.24',
    tooltipNote:
      'This large sensor cavity triggers liver-enzyme production when filled by bulky, water-repelling drugs (size/fat correlation +0.60, 3D docking −0.24).',
  },
};

function plainMetric(metric: string): string {
  return METRIC_PLAIN[metric] ?? metric;
}

function cleanEndpointLabel(label: string): string {
  return label
    .replace(/\s*\(Ext\.\)/g, '')
    .replace(/\s*\(Clean\)/g, '')
    .replace(/_/g, ' ')
    .trim();
}

function isWin(ep: CuratedEndpoint, baselineVal: number): boolean {
  return ep.higherIsBetter ? ep.scores.full > baselineVal : ep.scores.full < baselineVal;
}

function gainVsMaplight(ep: CuratedEndpoint): number {
  return ep.higherIsBetter
    ? ep.scores.full - ep.scores.maplight
    : ep.scores.maplight - ep.scores.full;
}

function formatSigned(val: number, decimals = 4): string {
  const sign = val >= 0 ? '+' : '−';
  return `${sign}${Math.abs(val).toFixed(decimals)}`;
}

function formatPublishedRefs(refs: Record<string, number>): string {
  return Object.entries(refs)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([k, v]) => `${k.replace('MapLight+GNN', 'ML+GNN').replace('ContextPred', 'CtxPred')} ${v.toFixed(3)}`)
    .join(', ');
}

export function BenchmarkExplorerSection() {
  const [activeTab, setActiveTab] = useState<ExplorerTab>('curated29');
  const [domainFilter, setDomainFilter] = useState<DomainFilter>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [sortBy, setSortBy] = useState<SortKey>('default');
  const [showFoldLocal, setShowFoldLocal] = useState(false);
  const [showAllRows, setShowAllRows] = useState(true);

  const stats = DATA.headlineStats;
  const flSum = stats.foldLocalSummary;
  const tdc5 = DATA.tdc5Seed;
  const phys = DATA.physicsAndProteins;

  const filteredEndpoints = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = DATA.endpoints29.filter((ep) => {
      if (domainFilter === 'retrospective') {
        if (!ep.isRetrospective) return false;
      } else if (domainFilter !== 'all' && ep.domain !== domainFilter) {
        return false;
      }
      if (!q) return true;
      return (
        ep.label.toLowerCase().includes(q) ||
        ep.suiteLabel.toLowerCase().includes(q) ||
        ep.metric.toLowerCase().includes(q) ||
        plainMetric(ep.metric).toLowerCase().includes(q) ||
        ep.target.toLowerCase().includes(q)
      );
    });

    if (sortBy === 'default') return list;
    return [...list].sort((a, b) => {
      if (sortBy === 'full') return b.scores.full - a.scores.full;
      if (sortBy === 'gain_maplight') return gainVsMaplight(b) - gainVsMaplight(a);
      if (sortBy === 'fold_delta') return b.foldLocal.dirNormDelta - a.foldLocal.dirNormDelta;
      if (sortBy === 'n_test') return b.nTest - a.nTest;
      return 0;
    });
  }, [domainFilter, searchQuery, sortBy]);

  const isFiltered = searchQuery.trim().length > 0 || domainFilter !== 'all' || sortBy !== 'default';
  const visibleEndpoints =
    showAllRows || isFiltered ? filteredEndpoints : filteredEndpoints.slice(0, COMPACT_ROW_COUNT);

  return (
    <section id="benchmarks" className="band-section">
      <div className="container">
        <div className="section-header-row">
          <div className="section-heading-stack">
            <h2 className="section-title">
              Safety tests{' '}
              <InfoTooltip
                ariaLabel="How the three test views are separated"
                content="Browse duplicate-free safety tests across liver enzymes, heart toxicity, and clearance, inspect separate standard public benchmarks, or see how 3D molecular shape, electrons, and protein-pocket docking work—including where physics fell short."
              />
            </h2>
          </div>
        </div>

        {/* 3 Top-Level Tabs */}
        <div className="explorer-tabs-bar" role="tablist" aria-label="Test result view">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'curated29'}
            className={`explorer-tab${activeTab === 'curated29' ? ' active' : ''}`}
            onClick={() => setActiveTab('curated29')}
          >
            <span>29 Clean tests</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'tdc5seed'}
            className={`explorer-tab${activeTab === 'tdc5seed' ? ' active' : ''}`}
            onClick={() => setActiveTab('tdc5seed')}
          >
            <span>10 Public checks</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'physics6'}
            className={`explorer-tab${activeTab === 'physics6' ? ' active' : ''}`}
            onClick={() => setActiveTab('physics6')}
          >
            <span>3D physics</span>
          </button>
        </div>

        {/* ==================== TAB 1: ALL 29 ENDPOINTS ==================== */}
        {activeTab === 'curated29' && (
          <div className="explorer-panel" role="tabpanel" aria-label="29 Clean tests">
            <div className="filter-bar">
              <div className="filter-pills" role="group" aria-label="Filter tests by category">
                {[
                  { id: 'all', label: 'All' },
                  { id: 'metabolism_cyp', label: 'Liver' },
                  { id: 'toxicity', label: 'Toxicity' },
                  { id: 'clearance_adme', label: 'Body flow' },
                  { id: 'retrospective', label: 'Published' },
                ].map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    className={`filter-pill${domainFilter === f.id ? ' active' : ''}`}
                    onClick={() => setDomainFilter(f.id as DomainFilter)}
                  >
                    {f.label}
                  </button>
                ))}
              </div>

              <div className="filter-actions-right">
                <label className="filter-search-wrap" aria-label="Search tests">
                  <SearchIcon />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search 29 tests..."
                    className="filter-search-input"
                  />
                </label>

                <select
                  aria-label="Sort tests"
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as SortKey)}
                  className="sort-select"
                >
                  <option value="default">Default order</option>
                  <option value="gain_maplight">Largest gain</option>
                  <option value="fold_delta">Strict-fold diff</option>
                  <option value="n_test">Test size</option>
                  <option value="full">Top score</option>
                </select>
              </div>
            </div>

            <div className={`svd-toggle-banner${showFoldLocal ? ' active' : ''}`}>
              <label className="svd-toggle-label">
                <input
                  type="checkbox"
                  checked={showFoldLocal}
                  onChange={(e) => setShowFoldLocal(e.target.checked)}
                  className="sq-checkbox"
                />
                <strong>Show strict fold-by-fold check</strong>
              </label>

              <div className="svd-toggle-stats mono">
                <span className="pine-val">
                  Δ{formatSigned(flSum.medianDirNormDelta, 4)} ({flSum.nInductiveGeTransductive}/29)
                </span>
                <InfoTooltip
                  align="right"
                  ariaLabel="How strict fold-by-fold refitting confirms zero leakage"
                  content={`Our main model compressed unlabeled chemical features across all 48,261 molecules (never using test labels). Refitting every compression step, dose curve, and physics filter strictly inside each training fold keeps accuracy virtually identical (median shift ${formatSigned(flSum.medianDirNormDelta, 4)}, winning ${flSum.winsVsFoldLocalMaplight} against the same strict tree baseline). Check this box to inspect those extra columns.`}
                />
              </div>
            </div>

            <div className="plate table-plate">
              <div className="table-scroll bench-29-scroll">
                <table className="editorial-table bench-29-table">
                  <thead>
                    <tr>
                      <th>
                        <span className="plate-title-with-tip">
                          <span>Test</span>
                          <InfoTooltip
                            align="left"
                            ariaLabel="How each test is scored"
                            content="Badges show each test's score type: Hits↑ (AUPRC), Rank↑ (AUROC), Bal↑ (MCC balance), Error↓ (average miss, lower is better), and Order↑ (rank correlation). A star (★) marks wins that survive strict correction across all 116 paired tests, and Post marks challenges scored after answers were published."
                          />
                        </span>
                      </th>
                      <th className="num hide-mobile-col">Drugs</th>
                      <th className="num hide-mobile-col">Morgan</th>
                      <th className="num">
                        <span className="plate-title-with-tip">
                          <span>MapLight-style</span>
                          <InfoTooltip
                            align="right"
                            ariaLabel="About the re-implemented MapLight-style baseline"
                            content="MapLight-style GBDT (re-implemented) trained on these clean splits. Published Notwell & Wood MapLight scores appear under 10 Public checks."
                          />
                        </span>
                      </th>
                      <th className="num hide-tablet-col">Neural Net</th>
                      <th className="num hide-tablet-col">CheMeleon</th>
                      <th className="num">PhysNet</th>
                      {showFoldLocal && (
                        <>
                          <th className="num cobalt-col-head">Strict fold</th>
                          <th className="num cobalt-col-head">Diff</th>
                          <th className="num cobalt-col-head hide-mobile-col">Strict MapL</th>
                        </>
                      )}
                      <th className="num hide-mobile-col">p-value</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleEndpoints.map((ep) => {
                      const beatsMaplight = isWin(ep, ep.scores.maplight);
                      const beatsMorgan = isWin(ep, ep.scores.morgan);
                      const dirLabel = ep.higherIsBetter ? '↑' : '↓';
                      const flGood = ep.foldLocal.dirNormDelta >= 0;
                      const holmSigMapl = beatsMaplight && ep.pHolm116.maplight < 0.05;
                      const nomSigMapl = beatsMaplight && ep.pTwoSided.maplight < 0.05;
                      return (
                        <tr key={ep.id}>
                          <td>
                            <div className="ep-name-wrap">
                              <span className="ep-name" title={ep.label}>
                                {cleanEndpointLabel(ep.label)}
                              </span>
                              <span className="ep-meta-badges">
                                <span
                                  className="mono metric-pill"
                                  title={`${ep.metric} (${ep.higherIsBetter ? 'higher is better' : 'lower is better'})`}
                                >
                                  {plainMetric(ep.metric)}
                                  {dirLabel}
                                </span>
                                {ep.isRetrospective && (
                                  <span
                                    className="retro-pill"
                                    title="Scored after public challenge answers were released"
                                  >
                                    Post
                                  </span>
                                )}
                              </span>
                            </div>
                          </td>
                          <td className="num mono muted-num hide-mobile-col">{ep.nTest.toLocaleString()}</td>
                          <td className={`num mono hide-mobile-col${!beatsMorgan ? ' bold-ink' : ' muted-num'}`}>
                            {ep.scores.morgan.toFixed(4)}
                          </td>
                          <td className={`num mono${!beatsMaplight ? ' bold-ink' : ''}`}>
                            {ep.scores.maplight.toFixed(4)}
                          </td>
                          <td className="num mono muted-num hide-tablet-col">{ep.scores.fmPure.toFixed(4)}</td>
                          <td className="num mono muted-num hide-tablet-col">
                            {ep.scores.chemeleonPure.toFixed(4)}
                          </td>
                          <td className="num mono">
                            <span className={`score-main${beatsMaplight ? ' pine-val bold' : ' bold-ink'}`}>
                              {ep.scores.full.toFixed(4)}
                            </span>
                            <span className="ci-sub mono">
                              {ep.scores.ci95[0].toFixed(3)}–{ep.scores.ci95[1].toFixed(3)}
                            </span>
                          </td>
                          {showFoldLocal && (
                            <>
                              <td className="num mono cobalt-val bold">{ep.foldLocal.fullTest.toFixed(4)}</td>
                              <td className={`num mono ${flGood ? 'pine-val' : 'risk-val'}`}>
                                {formatSigned(ep.foldLocal.dirNormDelta, 4)}
                              </td>
                              <td className="num mono muted-num hide-mobile-col">
                                {ep.foldLocal.maplightTest.toFixed(4)}
                              </td>
                            </>
                          )}
                          <td className="num mono hide-mobile-col">
                            <span className={holmSigMapl ? 'pine-val bold' : nomSigMapl ? 'bold-ink' : 'muted-num'}>
                              {ep.pTwoSided.maplight < 0.001
                                ? ep.pTwoSided.maplight.toFixed(4)
                                : ep.pTwoSided.maplight.toFixed(3)}
                            </span>
                            {holmSigMapl && (
                              <span className="holm-mark mono" title="Passes strict Holm-Bonferroni correction across 116 tests">
                                ★
                              </span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                    {visibleEndpoints.length === 0 && (
                      <tr>
                        <td colSpan={showFoldLocal ? 11 : 8} className="empty-table-cell">
                          No tests match &ldquo;{searchQuery}&rdquo;.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>

              <div className="plate-foot-note table-foot-flex mono">
                <span>
                  {visibleEndpoints.length} of {filteredEndpoints.length} tests · ★ strict p &lt; 0.05 (116 tests) · Post = scored after release
                </span>
                {!isFiltered && filteredEndpoints.length > COMPACT_ROW_COUNT && (
                  <button
                    type="button"
                    className="table-expand-btn"
                    onClick={() => setShowAllRows((v) => !v)}
                  >
                    {showAllRows ? `Top ${COMPACT_ROW_COUNT}` : `Show all ${filteredEndpoints.length}`}
                  </button>
                )}
              </div>
            </div>
          </div>
        )}

        {/* ==================== TAB 2: PUBLIC 5-SEED (10) ==================== */}
        {activeTab === 'tdc5seed' && (
          <div className="explorer-panel" role="tabpanel" aria-label="10 Public checks">
            <div className="tdc-compact-bar">
              <div className="plate-title-with-tip">
                <span className="mono bold-ink">
                  Standard 5-seed public checks
                </span>
                <InfoTooltip
                  align="left"
                  ariaLabel="How the 10 public benchmarks were run"
                  content={`Kept separate from our cleaned tests, this table covers ${tdc5.officialTaskCount} standard tasks from the public Therapeutics Data Commons suite, each averaged across 5 random training seeds. All ${DATA.meta.releaseArchives} archived prediction files replay cleanly to zero difference.`}
                />
              </div>
              <a href={RELEASE_URL} target="_blank" rel="noreferrer" className="inline-link mono">
                Download archives ↗
              </a>
            </div>

            <div className="plate table-plate">
              <div className="table-scroll">
                <table className="editorial-table tdc5-table">
                  <thead>
                    <tr>
                      <th>Public task</th>
                      <th className="num">PhysNet</th>
                      <th className="num hide-mobile-col">Exact (4 dec)</th>
                      <th className="num">
                        <span className="plate-title-with-tip">
                          <span>MapLight-style</span>
                          <InfoTooltip
                            align="right"
                            ariaLabel="Re-implemented MapLight-style GBDT versus published Notwell and Wood MapLight"
                            content="MapLight-style GBDT (re-implemented) across the same 5 seeds. PhysNet beats this internal baseline on 10/10 tasks, while trailing published Notwell & Wood MapLight on 3 of 9 published tasks (hERG, CYP2D6 substrate, Clearance_Microsome_AZ)."
                          />
                        </span>
                      </th>
                      <th className="num hide-tablet-col">Physics only</th>
                      <th className="hide-mobile-col">Published leaders</th>
                    </tr>
                  </thead>
                  <tbody>
                    {tdc5.officialTasks.map((task) => {
                      const physBest = task.evalPhysOnly[0] > task.evalFull[0];
                      return (
                        <tr key={task.tdcName}>
                          <td>
                            <div className="ep-name-wrap">
                              <span className="ep-name mono">{task.tdcName.replace(/_/g, ' ')}</span>
                              <span className="ep-meta-badges">
                                <span className="mono metric-pill" title={task.metric}>
                                  {plainMetric(task.metric)}
                                </span>
                                {task.noLeadNote && (
                                  <InfoTooltip
                                    align="left"
                                    ariaLabel="Published comparison note for liver microsome clearance"
                                    content={`PhysNet (${task.evalFull[0].toFixed(3)} ± ${task.evalFull[1].toFixed(3)}) beats our re-implemented MapLight-style GBDT (${task.evalMaplight[0].toFixed(3)} ± ${task.evalMaplight[1].toFixed(3)}). It trails published Notwell & Wood MapLight (0.626) and MapLight+GNN (0.630).`}
                                  />
                                )}
                              </span>
                            </div>
                          </td>
                          <td className="num mono pine-val bold">
                            {task.evalFull[0].toFixed(3)} ± {task.evalFull[1].toFixed(3)}
                          </td>
                          <td className="num mono muted-num hide-mobile-col">
                            {task.exactMean4.toFixed(4)} ± {task.exactStd4.toFixed(4)}
                          </td>
                          <td className="num mono">
                            {task.evalMaplight[0].toFixed(3)} ± {task.evalMaplight[1].toFixed(3)}
                          </td>
                          <td className={`num mono hide-tablet-col${physBest ? ' cobalt-val bold' : ' muted-num'}`}>
                            {task.evalPhysOnly[0].toFixed(3)} ± {task.evalPhysOnly[1].toFixed(3)}
                          </td>
                          <td className="mono muted-num hide-mobile-col refs-cell">
                            {formatPublishedRefs(task.publishedBaselines)}
                          </td>
                        </tr>
                      );
                    })}

                    <tr className="ablation-divider-row">
                      <td colSpan={6} className="mono">
                        Separate leak-cleaned check
                      </td>
                    </tr>
                    <tr className="ablation-clean-row">
                      <td>
                        <div className="ep-name-wrap">
                          <span className="ep-name mono">hERG (duplicates removed)</span>
                          <span className="mono metric-pill" title="AUROC">Rank</span>
                        </div>
                      </td>
                      <td className="num mono cobalt-val bold">
                        {tdc5.hergCleanTrva.evalFull[0].toFixed(3)} ± {tdc5.hergCleanTrva.evalFull[1].toFixed(3)}
                      </td>
                      <td className="num mono muted-num hide-mobile-col">
                        {tdc5.hergCleanTrva.exactMean4.toFixed(4)} ± {tdc5.hergCleanTrva.exactStd4.toFixed(4)}
                      </td>
                      <td className="num mono">
                        {tdc5.hergCleanTrva.evalMaplight[0].toFixed(3)} ± {tdc5.hergCleanTrva.evalMaplight[1].toFixed(3)}
                      </td>
                      <td className="num mono cobalt-val bold hide-tablet-col">
                        {tdc5.hergCleanTrva.evalPhysOnly[0].toFixed(3)} ± {tdc5.hergCleanTrva.evalPhysOnly[1].toFixed(3)}
                      </td>
                      <td className="mono muted-num hide-mobile-col refs-cell">
                        Δ +{tdc5.hergCleanTrva.meanDeltaUnrounded.toFixed(4)}, p ={' '}
                        {tdc5.hergCleanTrva.wilcoxonP.toFixed(4)}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* ==================== TAB 3: 3D PHYSICS ==================== */}
        {activeTab === 'physics6' && (
          <div className="explorer-panel" role="tabpanel" aria-label="3D physics">
            <div className="scale-cards-grid">
              <div className="plate scale-card">
                <div className="step-icon-head">
                  <StepShapeSvg />
                  <InfoTooltip
                    align="right"
                    ariaLabel="Details on 2D and 3D shape measurements"
                    content={`144 molecular shape and chemical-group measurements generated in 3D from each drug's formula. Valid 3D shapes succeeded on ${phys.descriptors2d3d.converged3d.toLocaleString()} of ${phys.descriptors2d3d.totalMolecules.toLocaleString()} unique drugs (${phys.descriptors2d3d.convergencePct.toFixed(2)}%).`}
                  />
                </div>
                <h3 className="step-title">3D Shape</h3>
                <p className="scale-desc">
                  Measures molecular size, flexibility, polar surface area, and fat-versus-water balance in 3D.
                </p>
              </div>

              <div className="plate scale-card">
                <div className="step-icon-head">
                  <StepElectronSvg />
                  <InfoTooltip
                    align="right"
                    ariaLabel="Details on quantum electron calculations"
                    content="Fast quantum-chemistry calculations capture electron energy gaps, reactive hotspots, charge polarity, and water solubility energy."
                  />
                </div>
                <h3 className="step-title">Quantum Electrons</h3>
                <p className="scale-desc">
                  Captures electron energy gaps, partial charges, and reactive sites across each molecule.
                </p>
              </div>

              <div className="plate scale-card">
                <div className="step-icon-head">
                  <StepProteinDockSvg />
                  <InfoTooltip
                    align="right"
                    ariaLabel="Details on 3D protein pocket docking"
                    content="Fits each molecule's 3D shape into six experimental human protein structures—covering one heart channel, four liver enzymes, and one liver sensor."
                  />
                </div>
                <h3 className="step-title">Protein Docking</h3>
                <p className="scale-desc">
                  Tests how each 3D molecule fits inside six human heart and liver protein pockets.
                </p>
              </div>
            </div>

            <div className="protein-grid">
              {phys.proteins.map((prot) => {
                const plain = PROTEIN_PLAIN_ROLES[prot.pdb];
                return (
                  <div key={prot.pdb} className="plate protein-card">
                    <div className="protein-card-head">
                      <div>
                        <span className="pdb-badge mono">PDB {prot.pdb}</span>
                        <span className="protein-method mono">{prot.method}</span>
                      </div>
                    </div>
                    <h3 className="protein-name">{plain ? plain.plainName : prot.name}</h3>
                    <p className="protein-pocket">{plain ? plain.plainPocket : prot.pocketNotes}</p>
                    <div className="protein-signal-box">
                      <div className="mini-kpi-head-row">
                        <span className="mini-kpi-label mono">PHYSICS SIGNAL</span>
                        <InfoTooltip
                          align="right"
                          ariaLabel={`Standalone physics signal for ${plain ? plain.plainName : prot.name}`}
                          content={`${plain ? plain.tooltipNote : prot.zeroShotStat} Docked ${prot.converged.toLocaleString()} of ${prot.attempts.toLocaleString()} drug shapes into human PDB ${prot.pdb} (p = ${prot.pValue}).`}
                        />
                      </div>
                      <div className="protein-stat mono">
                        {plain ? plain.shortSignal : prot.zeroShotStat.replace(/\bTest AUROC\b/g, 'Rank')}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="ablation-limits-grid">
              <div className="plate neural-lift-plate">
                <div className="plate-head-row">
                  <h3 className="plate-title">Why adding 3D physics helps</h3>
                </div>
                <div className="neg-list">
                  <div className="neg-item" style={{ background: 'var(--color-pine-tint)', borderColor: 'var(--color-pine-border)' }}>
                    <div className="neg-item-head" style={{ color: 'var(--color-pine)' }}>
                      <strong>Complements 2D chemical graphs</strong>
                    </div>
                    <p>
                      Standard graph and neural models read flat bond diagrams, which miss 3D pocket shape and charge balance. Adding 3D physical features gives them direct binding clues.
                    </p>
                  </div>
                  <div className="neg-item" style={{ background: 'var(--color-pine-tint)', borderColor: 'var(--color-pine-border)' }}>
                    <div className="neg-item-head" style={{ color: 'var(--color-pine)' }}>
                      <strong>Transfers to unfamiliar chemical families</strong>
                    </div>
                    <p>
                      Physical forces like fat-water balance, acidity, and pocket fit follow the same chemistry even on brand-new molecules not seen during training.
                    </p>
                  </div>
                </div>
              </div>

              <div className="plate negative-results-plate">
                <div className="plate-head-row">
                  <h3 className="plate-title">Where physics fell short</h3>
                </div>
                <div className="neg-list">
                  <div className="neg-item">
                    <div className="neg-item-head">
                      <strong>Delayed liver-block quantum test ({phys.negativeResults.cyp3a4TdiQm.n} drugs)</strong>
                    </div>
                    <p className="mono">
                      Quantum rank {phys.negativeResults.cyp3a4TdiQm.gapAuroc.toFixed(3)}–
                      {phys.negativeResults.cyp3a4TdiQm.gSolvAuroc.toFixed(3)} · local alerts{' '}
                      {phys.negativeResults.cyp3a4TdiQm.alertsAuroc.toFixed(3)}
                    </p>
                  </div>
                  <div className="neg-item">
                    <div className="neg-item-head">
                      <strong>Fast acidity (pKa) rules on new ring drugs</strong>
                    </div>
                    <p className="mono">
                      Bases error {phys.negativeResults.siriusT3Pka.basesMae.toFixed(2)} ({phys.negativeResults.siriusT3Pka.nBases} drugs) · Acids{' '}
                      {phys.negativeResults.siriusT3Pka.acidsMae.toFixed(2)} ({phys.negativeResults.siriusT3Pka.nAcids} drugs)
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
