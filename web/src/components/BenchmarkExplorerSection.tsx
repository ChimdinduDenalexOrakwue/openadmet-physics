import { useMemo, useState } from 'react';
import rawData from '../data/openadmetData.json';
import { RELEASE_URL, type CuratedEndpoint, type OpenAdmetData } from '../data/types.ts';
import { SearchIcon } from './Icons.tsx';
import { InfoTooltip } from './InfoTooltip.tsx';

const DATA = rawData as unknown as OpenAdmetData;

type ExplorerTab = 'curated29' | 'tdc5seed' | 'physics6';
type DomainFilter = 'all' | 'metabolism_cyp' | 'toxicity' | 'clearance_adme' | 'retrospective';
type SortKey = 'default' | 'full' | 'gain_maplight' | 'fold_delta' | 'n_test';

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

  return (
    <section id="benchmarks" className="band-section">
      <div className="container">
        <div className="section-header-row">
          <div className="section-heading-stack">
            <h2 className="section-title">
              Full Benchmark &amp; Physics Explorer{' '}
              <InfoTooltip
                ariaLabel="How the three benchmark tabs stay strictly separated"
                content="Tab 1 shows clean 5-fold CV on all 29 tests (with a fold-local SVD toggle). Tab 2 keeps official unmodified 5-seed PyTDC runs strictly separate. Tab 3 covers 3D features, xTB quantum math, 6 human proteins, and honest limits."
              />
            </h2>
            <p className="section-intro">
              Compare every score without mixing protocols. Clean 5-fold CV runs, official unmodified 5-seed PyTDC
              tasks, and multi-scale physics checks each sit in their own tab.
            </p>
          </div>
          <span className="plate-meta mono">5,000 bootstrap resamples · 0 external assay pretraining</span>
        </div>

        {/* 3 Clean Top-Level Tabs */}
        <div className="explorer-tabs-bar" role="tablist" aria-label="Benchmark explorer view">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'curated29'}
            className={`explorer-tab${activeTab === 'curated29' ? ' active' : ''}`}
            onClick={() => setActiveTab('curated29')}
          >
            <span>29 Curated Endpoints</span>
            <span className="tab-sub mono">17 Suites · Clean CV</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'tdc5seed'}
            className={`explorer-tab${activeTab === 'tdc5seed' ? ' active' : ''}`}
            onClick={() => setActiveTab('tdc5seed')}
          >
            <span>Official 5-Seed PyTDC</span>
            <span className="tab-sub mono">10/22 Unmodified Tasks</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'physics6'}
            className={`explorer-tab${activeTab === 'physics6' ? ' active' : ''}`}
            onClick={() => setActiveTab('physics6')}
          >
            <span>Multi-Scale Physics &amp; 6 PDBs</span>
            <span className="tab-sub mono">3D · xTB · Vina · Limits</span>
          </button>
        </div>

        {/* ==================== TAB 1: 29 CURATED ENDPOINTS ==================== */}
        {activeTab === 'curated29' && (
          <div className="explorer-panel" role="tabpanel" aria-label="29 Curated Endpoints across 17 Suites">
            {/* Baseline Win Summary Strip */}
            <div className="win-strip-grid">
              {[
                { key: 'vs_Morgan_LGBM', label: 'vs. Morgan LightGBM' },
                { key: 'vs_CheMeleon_DMPNN_Pure', label: 'vs. CheMeleon D-MPNN' },
                { key: 'vs_MapLight_GBDT', label: 'vs. MapLight GBDT' },
                { key: 'vs_FM_Pure_MLP', label: 'vs. Pure MLP (Multi-FM)' },
              ].map((b) => {
                const mol = stats.moleculeLevel[b.key];
                const scaf = stats.scaffoldCluster[b.key];
                return (
                  <div key={b.key} className="win-strip-card">
                    <div className="win-strip-top">
                      <span className="win-strip-label">{b.label}</span>
                      <InfoTooltip
                        align="right"
                        ariaLabel={`Statistical breakdown ${b.label}`}
                        content={`5,000-bootstrap test: ${mol.wins} wins, ${mol['nominal_p_lt_0.05']}/29 at p < 0.05, and ${mol['holm_116_p_lt_0.05']}/29 after Holm–Bonferroni across all 116 tests. Scaffold-cluster check: ${scaf['nominal_p_lt_0.05']}/29 at p < 0.05 and ${scaf['holm_116_p_lt_0.05']}/29 Holm-116.`}
                      />
                    </div>
                    <div className="win-strip-main mono pine-val">{mol.wins}</div>
                    <div className="win-strip-sub mono">
                      {mol['nominal_p_lt_0.05']}/29 nom. · <strong>{mol['holm_116_p_lt_0.05']}/29 Holm-116</strong>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Filter + Search + Fold-Local SVD Toggle Bar */}
            <div className="filter-bar">
              <div className="filter-pills" role="group" aria-label="Filter endpoints by domain">
                {[
                  { id: 'all', label: 'All (29)' },
                  { id: 'metabolism_cyp', label: 'Metabolism / CYP (15)' },
                  { id: 'toxicity', label: 'Toxicity (3)' },
                  { id: 'clearance_adme', label: 'Clearance & ADME (11)' },
                  { id: 'retrospective', label: 'Challenge Partitions — Retrospective (16)' },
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
                <label className="filter-search-wrap" aria-label="Search endpoints">
                  <SearchIcon />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Filter endpoint..."
                    className="filter-search-input"
                  />
                </label>

                <select
                  aria-label="Sort endpoints"
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as SortKey)}
                  className="sort-select"
                >
                  <option value="default">Suite order</option>
                  <option value="gain_maplight">Gain vs. MapLight</option>
                  <option value="fold_delta">Fold-local Δ</option>
                  <option value="n_test">Test size (n)</option>
                  <option value="full">PhysNet score</option>
                </select>
              </div>
            </div>

            {/* Strictly Fold-Local SVD Sensitivity Live Toggle Row */}
            <div className={`svd-toggle-banner${showFoldLocal ? ' active' : ''}`}>
              <label className="svd-toggle-label">
                <input
                  type="checkbox"
                  checked={showFoldLocal}
                  onChange={(e) => setShowFoldLocal(e.target.checked)}
                  className="sq-checkbox"
                />
                <span>
                  <strong>Inspect Strictly Fold-Local Tabular SVD Sensitivity (29/29)</strong> — disclose transductive
                  288-d <span className="mono">TruncatedSVD</span> vs. fold-local refits
                </span>
              </label>

              <div className="svd-toggle-stats mono">
                <span className="pine-val">
                  Dir-norm median Δ {formatSigned(flSum.medianDirNormDelta, 4)} ({flSum.nInductiveGeTransductive}/29)
                </span>
                <span className="muted-num">·</span>
                <span>Raw median {formatSigned(flSum.medianRawSignedDelta, 4)}</span>
                <InfoTooltip
                  align="right"
                  ariaLabel="Transductive vs strictly fold-local tabular SVD protocol"
                  content={`Primary tree and kernel runs fit 288-d TruncatedSVD on 48,261 unlabeled drugs (0 test labels used). Refitting SVD, Hill curves, and feature masks inside each train fold gives dir-norm median Δ +${flSum.medianDirNormDelta.toFixed(4)} (${flSum.nInductiveGeTransductive}/29 >= archive), raw median ${flSum.medianRawSignedDelta.toFixed(4)}, and keeps 28/28/27/23 wins (${flSum.winsVsFoldLocalMaplight} vs. fold-local MapLight).`}
                />
              </div>
            </div>

            {/* 29-Endpoint Table */}
            <div className="plate table-plate">
              <div className="table-scroll">
                <table className="editorial-table bench-29-table">
                  <thead>
                    <tr>
                      <th>Endpoint (Metric)</th>
                      <th className="num hide-mobile-col">n_test</th>
                      <th className="num">Morgan</th>
                      <th className="num">MapLight</th>
                      <th className="num hide-tablet-col">Pure MLP</th>
                      <th className="num hide-tablet-col">CheMeleon</th>
                      <th className="num">PhysNet Full</th>
                      {showFoldLocal && (
                        <>
                          <th className="num cobalt-col-head">Fold-Local</th>
                          <th className="num cobalt-col-head">Dir-Norm Δ</th>
                          <th className="num cobalt-col-head hide-mobile-col">FL MapLight</th>
                        </>
                      )}
                      <th className="num hide-mobile-col">p (MapL)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredEndpoints.map((ep) => {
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
                              <span className="ep-name">{ep.label}</span>
                              <span className="ep-meta-badges">
                                <span className="mono metric-pill">
                                  {ep.metric} {dirLabel}
                                </span>
                                {ep.isRetrospective && (
                                  <span className="retro-pill" title="Retrospective evaluation on TEST-UNBLINDED challenge split">
                                    Retrospective
                                  </span>
                                )}
                              </span>
                            </div>
                          </td>
                          <td className="num mono muted-num hide-mobile-col">{ep.nTest.toLocaleString()}</td>
                          <td className={`num mono${!beatsMorgan ? ' bold-ink' : ' muted-num'}`}>
                            {ep.scores.morgan.toFixed(4)}
                          </td>
                          <td className={`num mono${!beatsMaplight ? ' bold-ink' : ''}`}>
                            {ep.scores.maplight.toFixed(4)}
                          </td>
                          <td className="num mono muted-num hide-tablet-col">{ep.scores.fmPure.toFixed(4)}</td>
                          <td className="num mono muted-num hide-tablet-col">{ep.scores.chemeleonPure.toFixed(4)}</td>
                          <td className="num mono">
                            <span className={`score-main${beatsMaplight ? ' pine-val bold' : ' bold-ink'}`}>
                              {ep.scores.full.toFixed(4)}
                            </span>
                            <span className="ci-sub mono">
                              [{ep.scores.ci95[0].toFixed(3)}, {ep.scores.ci95[1].toFixed(3)}]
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
                            {holmSigMapl && <span className="holm-mark mono" title="Survives Holm-Bonferroni across 116 tests">H</span>}
                          </td>
                        </tr>
                      );
                    })}
                    {filteredEndpoints.length === 0 && (
                      <tr>
                        <td colSpan={showFoldLocal ? 11 : 8} className="empty-table-cell">
                          No endpoints match &ldquo;{searchQuery}&rdquo;. Try clearing the search filter.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>

              <div className="plate-foot-note">
                Showing <strong>{filteredEndpoints.length}</strong> of 29 endpoints.{' '}
                <span className="mono">H</span> marks wins passing global Holm–Bonferroni across all 116 paired tests.
                Challenge rows use public <span className="mono">TEST-UNBLINDED</span> releases and are labeled{' '}
                <strong>Retrospective</strong>.
              </div>
            </div>
          </div>
        )}

        {/* ==================== TAB 2: OFFICIAL 5-SEED PYTDC ==================== */}
        {activeTab === 'tdc5seed' && (
          <div className="explorer-panel" role="tabpanel" aria-label="Official Unmodified 5-Seed PyTDC Benchmarks">
            <div className="protocol-banner">
              <div className="protocol-banner-left">
                <span className="tag-badge tag-cobalt">Strictly Separate Protocol</span>
                <p>
                  Every row below runs on <strong>unmodified official PyTDC admet_group 5-seed splits</strong> via{' '}
                  <span className="mono">evaluate_many()</span> ({tdc5.officialTaskCount} selected tasks out of{' '}
                  {tdc5.totalOfficialAdmetGroupTasks}). All {DATA.meta.releaseArchives} prediction archives replay to{' '}
                  <span className="mono">max|Δ| = 0.0</span> from Release{' '}
                  <a href={RELEASE_URL} target="_blank" rel="noreferrer" className="inline-link mono">
                    {DATA.meta.releaseTag} ↗
                  </a>
                  .
                </p>
              </div>
              <div className="protocol-kpis">
                <div className="protocol-kpi-item">
                  <span className="mini-kpi-label mono">VS. MATCHED MAPLIGHT</span>
                  <span className="protocol-kpi-val mono pine-val">
                    {tdc5.winsVsMatchedMaplight}/{tdc5.officialTaskCount} won
                  </span>
                </div>
                <div className="protocol-kpi-item">
                  <span className="mini-kpi-label mono">HONEST LEADERBOARD CHECK</span>
                  <span className="protocol-kpi-val mono">Microsome 0.623 &lt; 0.630</span>
                </div>
              </div>
            </div>

            <div className="plate table-plate">
              <div className="table-scroll">
                <table className="editorial-table tdc5-table">
                  <thead>
                    <tr>
                      <th>Official PyTDC Task (Metric)</th>
                      <th className="num">PhysNet Full (5-Seed)</th>
                      <th className="num hide-mobile-col">Exact 4-Dec</th>
                      <th className="num">Matched MapLight</th>
                      <th className="num hide-tablet-col">Matched Phys-Only</th>
                      <th className="hide-mobile-col">Published TDC References</th>
                    </tr>
                  </thead>
                  <tbody>
                    {tdc5.officialTasks.map((task) => {
                      const physBest = task.evalPhysOnly[0] > task.evalFull[0];
                      return (
                        <tr key={task.tdcName}>
                          <td>
                            <div className="ep-name-wrap">
                              <span className="ep-name mono">{task.tdcName}</span>
                              <span className="mono metric-pill">{task.metric}</span>
                              {task.noLeadNote && (
                                <span className="no-lead-pill">Trails ML+GNN 0.630 (no lead claim)</span>
                              )}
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

                    {/* Strictly separated clean_trva ablation row */}
                    <tr className="ablation-divider-row">
                      <td colSpan={6} className="mono">
                        SEPARATED ZERO-OVERLAP ABLATION (NOT MIXED WITH OFFICIAL UNMODIFIED SCORES ABOVE)
                      </td>
                    </tr>
                    <tr className="ablation-clean-row">
                      <td>
                        <div className="ep-name-wrap">
                          <span className="ep-name mono">hERG (clean_trva · train+valid clean)</span>
                          <span className="mono metric-pill">AUROC</span>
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
                        Mean Δ +{tdc5.hergCleanTrva.meanDeltaUnrounded.toFixed(6)}, Wilcoxon p ={' '}
                        {tdc5.hergCleanTrva.wilcoxonP.toFixed(4)} ({tdc5.hergCleanTrva.rawIk14Overlap} raw /{' '}
                        {tdc5.hergCleanTrva.unionOverlap} union)
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <div className="plate-foot-note">
                <strong>No leaderboard overclaim:</strong> On <span className="mono">Clearance_Microsome_AZ</span>,
                PhysNet Full (<span className="mono">0.623 ± 0.013</span>) beats matched 5-seed MapLight GBDT (
                <span className="mono">0.613 ± 0.014</span>) but trails live leaderboard leader{' '}
                <span className="mono">MapLight+GNN</span> (<span className="mono">0.630</span>).
              </div>
            </div>
          </div>
        )}

        {/* ==================== TAB 3: MULTI-SCALE PHYSICS & 6 PDBs ==================== */}
        {activeTab === 'physics6' && (
          <div className="explorer-panel" role="tabpanel" aria-label="Multi-Scale Physics and 6 Human Protein Structures">
            {/* 3-Scale Computation Pillars */}
            <div className="scale-cards-grid">
              <div className="plate scale-card">
                <span className="mini-kpi-label mono">SCALE 1 · 2D / 3D CHEMISTRY</span>
                <div className="scale-big mono">{phys.descriptors2d3d.featureCount} features</div>
                <p className="scale-desc">
                  ETKDGv3 / MMFF94s 3D conformers converged on{' '}
                  <strong className="mono">{phys.descriptors2d3d.convergencePct.toFixed(2)}%</strong> of all{' '}
                  <span className="mono">{phys.descriptors2d3d.totalMolecules.toLocaleString()}</span> unique molecules
                  ({phys.descriptors2d3d.converged3d.toLocaleString()} converged).
                </p>
              </div>

              <div className="plate scale-card">
                <span className="mini-kpi-label mono">SCALE 2 · SEMI-EMPIRICAL QUANTUM</span>
                <div className="scale-big mono cobalt-val">{phys.quantumXtb.featureCount} xTB features</div>
                <p className="scale-desc">
                  <span className="mono">{phys.quantumXtb.version}</span> frontier orbitals, Fukui reactivity, and
                  solvation energy converged on{' '}
                  <strong className="mono">{phys.quantumXtb.convergencePct.toFixed(2)}%</strong> of{' '}
                  <span className="mono">{phys.quantumXtb.totalMolecules.toLocaleString()}</span> core-suite drugs (
                  {phys.quantumXtb.converged.toLocaleString()} converged).
                </p>
              </div>

              <div className="plate scale-card">
                <span className="mini-kpi-label mono">SCALE 3 · 3D PROTEIN DOCKING</span>
                <div className="scale-big mono pine-val">
                  {phys.vinaDocking.totalAttempts.toLocaleString()} runs
                </div>
                <p className="scale-desc">
                  <span className="mono">{phys.vinaDocking.version}</span> converged on{' '}
                  <strong className="mono">{phys.vinaDocking.totalConverged.toLocaleString()}</strong> poses (
                  <strong className="mono">{phys.vinaDocking.convergencePct.toFixed(2)}%</strong>) across{' '}
                  <strong>{phys.vinaDocking.proteinCount} human protein structures</strong>.
                </p>
              </div>
            </div>

            {/* 6 Human Protein Structure Cards (3x2 grid) */}
            <div className="protein-grid">
              {phys.proteins.map((prot) => (
                <div key={prot.pdb} className="plate protein-card">
                  <div className="protein-card-head">
                    <div>
                      <span className="pdb-badge mono">PDB {prot.pdb}</span>
                      <span className="protein-method mono">{prot.method}</span>
                    </div>
                    <span className="mono pine-val conv-tag">
                      {prot.converged.toLocaleString()}/{prot.attempts.toLocaleString()} ({prot.convergencePct.toFixed(1)}%)
                    </span>
                  </div>
                  <h3 className="protein-name">{prot.name}</h3>
                  <p className="protein-pocket">{prot.pocketNotes}</p>
                  <div className="protein-signal-box">
                    <span className="mini-kpi-label mono">ZERO-TRAINING SIGNAL (0 ML LABELS)</span>
                    <div className="protein-stat mono">{prot.zeroShotStat}</div>
                    <div className="protein-p mono muted-num">Two-sided p = {prot.pValue}</div>
                  </div>
                </div>
              ))}
            </div>

            {/* Controlled Neural Ablations + Transparent Negative Results */}
            <div className="ablation-limits-grid">
              <div className="plate neural-lift-plate">
                <div className="plate-head-row">
                  <h3 className="plate-title">Controlled Physics Lift Inside Identical Neural Models</h3>
                  <span className="tag-badge tag-pine">Controlled Ablation</span>
                </div>
                <p className="plate-caption">
                  Adding our 144 physics features to the exact same neural network improves test scores across most
                  benchmarks, with no extra training labels.
                </p>
                <div className="neural-lift-pair">
                  <div className="neural-lift-box">
                    <span className="mini-kpi-label mono">CHEMELEON D-MPNN + PHYSICS</span>
                    <div className="neural-lift-val mono pine-val">
                      {stats.controlledNeuralAblations.chemeleonPhysWins}/{stats.controlledNeuralAblations.totalEndpoints}
                    </div>
                    <div className="neural-lift-sub">
                      endpoints improved ({stats.controlledNeuralAblations.chemeleonPhysSuiteWins}/
                      {stats.controlledNeuralAblations.totalSuites} suites at macro level)
                    </div>
                  </div>
                  <div className="neural-lift-box">
                    <span className="mini-kpi-label mono">MULTI-FM RESMLP + PHYSICS</span>
                    <div className="neural-lift-val mono pine-val">
                      {stats.controlledNeuralAblations.fmPhysWins}/{stats.controlledNeuralAblations.totalEndpoints}
                    </div>
                    <div className="neural-lift-sub">
                      endpoints improved vs. identical pure foundation ResMLP
                    </div>
                  </div>
                </div>
              </div>

              <div className="plate negative-results-plate">
                <div className="plate-head-row">
                  <h3 className="plate-title">Transparent Negative Results (Where Physics Fails)</h3>
                  <span className="tag-badge tag-vermilion">Honest Limits</span>
                </div>
                <div className="neg-list">
                  <div className="neg-item">
                    <div className="neg-item-head">
                      <strong>1. Global GFN2-xTB shifts flip on CYP3A4_TDI (n = {phys.negativeResults.cyp3a4TdiQm.n})</strong>
                    </div>
                    <p>
                      Structural alerts rise in TDI positives (
                      <span className="mono">AUROC {phys.negativeResults.cyp3a4TdiQm.alertsAuroc.toFixed(4)}</span>,{' '}
                      <span className="mono">p = {phys.negativeResults.cyp3a4TdiQm.alertsP.toFixed(4)}</span>), but
                      three global quantum features shift backward:{' '}
                      <span className="mono">−gap {phys.negativeResults.cyp3a4TdiQm.gapAuroc.toFixed(4)}</span>,{' '}
                      <span className="mono">f⁻_max {phys.negativeResults.cyp3a4TdiQm.fMinusAuroc.toFixed(4)}</span>,
                      and <span className="mono">G_solv {phys.negativeResults.cyp3a4TdiQm.gSolvAuroc.toFixed(4)}</span>.
                      Positives tend to be larger, more saturated rings; site-specific quantum reactivity is needed next.
                    </p>
                  </div>
                  <div className="neg-item">
                    <div className="neg-item-head">
                      <strong>2. Rule-based pKa degrades on SiriusT3 heterocycles</strong>
                    </div>
                    <p>
                      Our fast Hammett rule misses electron-deficient rings on external SiriusT3 lab tests: bases{' '}
                      <span className="mono">
                        MAE {phys.negativeResults.siriusT3Pka.basesMae.toFixed(3)} (ρ ={' '}
                        {phys.negativeResults.siriusT3Pka.basesSpearman.toFixed(4)}, n ={' '}
                        {phys.negativeResults.siriusT3Pka.nBases})
                      </span>{' '}
                      and acids{' '}
                      <span className="mono">
                        MAE {phys.negativeResults.siriusT3Pka.acidsMae.toFixed(3)} (ρ ={' '}
                        {phys.negativeResults.siriusT3Pka.acidsSpearman.toFixed(4)}, n ={' '}
                        {phys.negativeResults.siriusT3Pka.nAcids})
                      </span>
                      . A trained quantum pKa model is the clear next upgrade.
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
