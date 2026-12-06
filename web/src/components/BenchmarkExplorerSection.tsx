import { useMemo, useState } from 'react';
import rawData from '../data/openadmetData.json';
import { RELEASE_URL, type CuratedEndpoint, type OpenAdmetData } from '../data/types.ts';
import { SearchIcon, StepElectronSvg, StepProteinDockSvg, StepShapeSvg } from './Icons.tsx';
import { InfoTooltip } from './InfoTooltip.tsx';

const DATA = rawData as unknown as OpenAdmetData;

type ExplorerTab = 'curated29' | 'tdc5seed' | 'physics6';
type DomainFilter = 'all' | 'metabolism_cyp' | 'toxicity' | 'clearance_adme' | 'retrospective';
type SortKey = 'default' | 'full' | 'gain_maplight' | 'fold_delta' | 'n_test';

const PROTEIN_PLAIN_ROLES: Record<string, { plainName: string; plainPocket: string }> = {
  '7CN1': {
    plainName: 'hERG',
    plainPocket: 'Cardiac K⁺ pore',
  },
  '4D6Z': {
    plainName: 'CYP3A4',
    plainPocket: 'Broad liver oxidase',
  },
  '4WNU': {
    plainName: 'CYP2D6',
    plainPocket: 'Basic-amine liver pocket',
  },
  '1R9O': {
    plainName: 'CYP2C9',
    plainPocket: 'Polar-aromatic liver pocket',
  },
  '2HI4': {
    plainName: 'CYP1A2',
    plainPocket: 'Planar aromatic slot',
  },
  '1M13': {
    plainName: 'PXR',
    plainPocket: 'Nuclear receptor dome',
  },
};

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
              3. Benchmarks{' '}
              <InfoTooltip
                ariaLabel="Benchmark protocol separation"
                content="Tab 1 reports 5-fold cross-validation across all 29 duplicate-free endpoints (with a toggle for strictly fold-local tabular SVD refits). Tab 2 keeps unmodified official 5-seed PyTDC admet_group splits strictly separate. Tab 3 inspects 3D descriptors, GFN2-xTB quantum features, AutoDock Vina protein docking, controlled neural ablations, and negative results."
              />
            </h2>
          </div>
          <span className="plate-meta mono">5,000 bootstraps</span>
        </div>

        {/* 3 Top-Level Tabs */}
        <div className="explorer-tabs-bar" role="tablist" aria-label="Benchmark view">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'curated29'}
            className={`explorer-tab${activeTab === 'curated29' ? ' active' : ''}`}
            onClick={() => setActiveTab('curated29')}
          >
            <span>29 Endpoints</span>
            <span className="tab-sub mono">5-fold CV</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'tdc5seed'}
            className={`explorer-tab${activeTab === 'tdc5seed' ? ' active' : ''}`}
            onClick={() => setActiveTab('tdc5seed')}
          >
            <span>PyTDC 5-Seed (10)</span>
            <span className="tab-sub mono">Unmodified splits</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'physics6'}
            className={`explorer-tab${activeTab === 'physics6' ? ' active' : ''}`}
            onClick={() => setActiveTab('physics6')}
          >
            <span>3D Physics (6 PDBs)</span>
            <span className="tab-sub mono">Shape · xTB · Vina</span>
          </button>
        </div>

        {/* ==================== TAB 1: ALL 29 ENDPOINTS ==================== */}
        {activeTab === 'curated29' && (
          <div className="explorer-panel" role="tabpanel" aria-label="29 Endpoints">
            {/* Compact Win Strip */}
            <div className="win-strip-grid">
              {[
                { key: 'vs_Morgan_LGBM', label: 'vs. Morgan' },
                { key: 'vs_CheMeleon_DMPNN_Pure', label: 'vs. CheMeleon' },
                { key: 'vs_MapLight_GBDT', label: 'vs. MapLight' },
                { key: 'vs_FM_Pure_MLP', label: 'vs. Multi-FM' },
              ].map((b) => {
                const mol = stats.moleculeLevel[b.key];
                const scaf = stats.scaffoldCluster[b.key];
                return (
                  <div key={b.key} className="win-strip-card">
                    <div className="win-strip-top">
                      <span className="win-strip-label">{b.label}</span>
                      <InfoTooltip
                        align="right"
                        ariaLabel={`Statistical test details ${b.label}`}
                        content={`Paired 5,000-bootstrap test: ${mol.wins} wins, ${mol['nominal_p_lt_0.05']}/29 at p < 0.05, and ${mol['holm_116_p_lt_0.05']}/29 surviving global Holm–Bonferroni correction across all 116 paired tests. Scaffold-cluster check: ${scaf['nominal_p_lt_0.05']}/29 at p < 0.05 and ${scaf['holm_116_p_lt_0.05']}/29 Holm-116.`}
                      />
                    </div>
                    <div className="win-strip-main mono pine-val">{mol.wins}</div>
                    <div className="win-strip-sub mono">
                      <strong>{mol['holm_116_p_lt_0.05']}</strong> Holm-116
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Filter Chips + Search + Sort */}
            <div className="filter-bar">
              <div className="filter-pills" role="group" aria-label="Filter endpoints by domain">
                {[
                  { id: 'all', label: 'All (29)' },
                  { id: 'metabolism_cyp', label: 'CYP (15)' },
                  { id: 'toxicity', label: 'Toxicity (3)' },
                  { id: 'clearance_adme', label: 'ADME (11)' },
                  { id: 'retrospective', label: 'Retrospective (16)' },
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
                    placeholder="Filter..."
                    className="filter-search-input"
                  />
                </label>

                <select
                  aria-label="Sort endpoints"
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as SortKey)}
                  className="sort-select"
                >
                  <option value="default">Default</option>
                  <option value="gain_maplight">Gain vs. MapLight</option>
                  <option value="fold_delta">Fold-local Δ</option>
                  <option value="n_test">Sample size</option>
                  <option value="full">Score</option>
                </select>
              </div>
            </div>

            {/* Compact Fold-Local SVD Toggle */}
            <div className={`svd-toggle-banner${showFoldLocal ? ' active' : ''}`}>
              <label className="svd-toggle-label">
                <input
                  type="checkbox"
                  checked={showFoldLocal}
                  onChange={(e) => setShowFoldLocal(e.target.checked)}
                  className="sq-checkbox"
                />
                <strong>Fold-local SVD</strong>
              </label>

              <div className="svd-toggle-stats mono">
                <span className="pine-val">
                  Median Δ {formatSigned(flSum.medianDirNormDelta, 4)} ({flSum.nInductiveGeTransductive}/29 ≥)
                </span>
                <InfoTooltip
                  align="right"
                  ariaLabel="Primary transductive SVD vs strictly fold-local refit protocol"
                  content={`Primary archived tree and kernel models fitted unsupervised 288-d TruncatedSVD on all 48,261 unlabeled molecules (0 test labels used). Refitting 288-d TruncatedSVD, keep_fp masks, Hill curves, and xTB/Vina block gating strictly inside each training fold yields direction-normalized median Δ ${formatSigned(flSum.medianDirNormDelta, 4)} (${flSum.nInductiveGeTransductive}/29 >= primary), raw signed median ${formatSigned(flSum.medianRawSignedDelta, 4)}, and keeps 28/28/27/23 headline wins (${flSum.winsVsFoldLocalMaplight} vs. fold-local MapLight).`}
                />
              </div>
            </div>

            {/* 29-Endpoint Table */}
            <div className="plate table-plate">
              <div className="table-scroll">
                <table className="editorial-table bench-29-table">
                  <thead>
                    <tr>
                      <th>Endpoint</th>
                      <th className="num hide-mobile-col">n</th>
                      <th className="num hide-mobile-col">Morgan</th>
                      <th className="num">MapLight</th>
                      <th className="num hide-tablet-col">Multi-FM</th>
                      <th className="num hide-tablet-col">CheMeleon</th>
                      <th className="num">PhysNet</th>
                      {showFoldLocal && (
                        <>
                          <th className="num cobalt-col-head">Fold-Local</th>
                          <th className="num cobalt-col-head">Δ</th>
                          <th className="num cobalt-col-head hide-mobile-col">FL MapL</th>
                        </>
                      )}
                      <th className="num hide-mobile-col">p</th>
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
                                  <span
                                    className="retro-pill"
                                    title="Retrospective (evaluated after challenge labels were released)"
                                  >
                                    Retro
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
                          <td className="num mono muted-num hide-tablet-col">{ep.scores.chemeleonPure.toFixed(4)}</td>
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
                              <span className="holm-mark mono" title="Passes Holm-Bonferroni correction across 116 tests">
                                ★
                              </span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                    {filteredEndpoints.length === 0 && (
                      <tr>
                        <td colSpan={showFoldLocal ? 11 : 8} className="empty-table-cell">
                          No endpoints match &ldquo;{searchQuery}&rdquo;.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>

              <div className="plate-foot-note mono">
                {filteredEndpoints.length}/29 · ★ Holm-116 p &lt; 0.05 · Retro = post-release
              </div>
            </div>
          </div>
        )}

        {/* ==================== TAB 2: PYTDC 5-SEED (10) ==================== */}
        {activeTab === 'tdc5seed' && (
          <div className="explorer-panel" role="tabpanel" aria-label="PyTDC 5-Seed (10)">
            <div className="tdc-compact-bar">
              <div className="plate-title-with-tip">
                <span className="mono bold-ink">
                  PyTDC admet_group · {tdc5.winsVsMatchedMaplight}/{tdc5.officialTaskCount} vs. matched MapLight
                </span>
                <InfoTooltip
                  align="left"
                  ariaLabel="Technical protocol for official 5-seed PyTDC runs"
                  content={`Kept separate from clean 5-fold CV runs. Covers ${tdc5.officialTaskCount} selected tasks out of ${tdc5.totalOfficialAdmetGroupTasks} unmodified PyTDC admet_group tasks via evaluate_many() across 5 seeds. All ${DATA.meta.releaseArchives} prediction archives replay to max|Δ| = 0.0 from Release ${DATA.meta.releaseTag}.`}
                />
              </div>
              <a href={RELEASE_URL} target="_blank" rel="noreferrer" className="inline-link mono">
                Archives ↗
              </a>
            </div>

            <div className="plate table-plate">
              <div className="table-scroll">
                <table className="editorial-table tdc5-table">
                  <thead>
                    <tr>
                      <th>Task</th>
                      <th className="num">PhysNet (5-seed)</th>
                      <th className="num hide-mobile-col">4-Dec</th>
                      <th className="num">MapLight</th>
                      <th className="num hide-tablet-col">Phys-Only</th>
                      <th className="hide-mobile-col">Published</th>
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
                              <span className="ep-meta-badges">
                                <span className="mono metric-pill">{task.metric}</span>
                                {task.noLeadNote && (
                                  <InfoTooltip
                                    align="left"
                                    ariaLabel="Published comparison note for Clearance_Microsome_AZ"
                                    content={`PhysNet (${task.evalFull[0].toFixed(3)} ± ${task.evalFull[1].toFixed(3)}) beats matched 5-seed MapLight GBDT (${task.evalMaplight[0].toFixed(3)} ± ${task.evalMaplight[1].toFixed(3)}) and trails published MapLight+GNN (0.630).`}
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
                        Separated leak-free ablation
                      </td>
                    </tr>
                    <tr className="ablation-clean-row">
                      <td>
                        <div className="ep-name-wrap">
                          <span className="ep-name mono">hERG (clean train/val)</span>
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

        {/* ==================== TAB 3: 3D PHYSICS (6 PDBs) ==================== */}
        {activeTab === 'physics6' && (
          <div className="explorer-panel" role="tabpanel" aria-label="3D Physics (6 PDBs)">
            {/* 3 Scale Cards */}
            <div className="scale-cards-grid">
              <div className="plate scale-card">
                <div className="step-icon-head">
                  <StepShapeSvg />
                  <InfoTooltip
                    align="right"
                    ariaLabel="Technical details on 2D/3D descriptors"
                    content={`144 2D/3D chemistry and pharmacophore descriptors via RDKit ETKDGv3 + MMFF94s 3D conformers. Converged on ${phys.descriptors2d3d.converged3d.toLocaleString()} of ${phys.descriptors2d3d.totalMolecules.toLocaleString()} unique molecules (${phys.descriptors2d3d.convergencePct.toFixed(2)}%).`}
                  />
                </div>
                <h3 className="step-title">2D/3D Descriptors</h3>
                <div className="scale-big mono">{phys.descriptors2d3d.featureCount} features</div>
                <p className="scale-desc mono">
                  {phys.descriptors2d3d.convergencePct.toFixed(2)}% of{' '}
                  {phys.descriptors2d3d.totalMolecules.toLocaleString()}
                </p>
              </div>

              <div className="plate scale-card">
                <div className="step-icon-head">
                  <StepElectronSvg />
                  <InfoTooltip
                    align="right"
                    ariaLabel="Technical details on GFN2-xTB quantum features"
                    content={`28 semi-empirical quantum mechanics features via ${phys.quantumXtb.version} (HOMO/LUMO gap, Fukui reactivity indices, dipole, solvation energy). Converged on ${phys.quantumXtb.converged.toLocaleString()} of ${phys.quantumXtb.totalMolecules.toLocaleString()} core-suite molecules (${phys.quantumXtb.convergencePct.toFixed(2)}%).`}
                  />
                </div>
                <h3 className="step-title">GFN2-xTB Quantum</h3>
                <div className="scale-big mono cobalt-val">{phys.quantumXtb.featureCount} features</div>
                <p className="scale-desc mono">
                  {phys.quantumXtb.convergencePct.toFixed(2)}% of {phys.quantumXtb.totalMolecules.toLocaleString()}
                </p>
              </div>

              <div className="plate scale-card">
                <div className="step-icon-head">
                  <StepProteinDockSvg />
                  <InfoTooltip
                    align="right"
                    ariaLabel="Technical details on AutoDock Vina docking"
                    content={`${phys.vinaDocking.version} 3D rigid-pocket docking across ${phys.vinaDocking.proteinCount} human crystal/cryo-EM structures: ${phys.vinaDocking.totalConverged.toLocaleString()} of ${phys.vinaDocking.totalAttempts.toLocaleString()} poses converged (${phys.vinaDocking.convergencePct.toFixed(2)}%).`}
                  />
                </div>
                <h3 className="step-title">AutoDock Vina</h3>
                <div className="scale-big mono pine-val">{phys.vinaDocking.totalConverged.toLocaleString()} poses</div>
                <p className="scale-desc mono">
                  {phys.vinaDocking.convergencePct.toFixed(2)}% · 6 PDBs
                </p>
              </div>
            </div>

            {/* 6 Human Protein Cards */}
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
                      <span className="mono pine-val conv-tag">{prot.convergencePct.toFixed(1)}%</span>
                    </div>
                    <h3 className="protein-name">{plain ? plain.plainName : prot.name}</h3>
                    <p className="protein-pocket">{plain ? plain.plainPocket : prot.pocketNotes}</p>
                    <div className="protein-signal-box">
                      <div className="mini-kpi-head-row">
                        <span className="mini-kpi-label mono">ZERO-SHOT</span>
                        <InfoTooltip
                          align="right"
                          ariaLabel={`Zero-shot physics signal for PDB ${prot.pdb}`}
                          content={`${prot.name} (${prot.pocketNotes}). Converged ${prot.converged.toLocaleString()}/${prot.attempts.toLocaleString()} poses. Two-sided p = ${prot.pValue}.`}
                        />
                      </div>
                      <div className="protein-stat mono">{prot.zeroShotStat}</div>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Controlled Physics Lift + Negative Results */}
            <div className="ablation-limits-grid">
              <div className="plate neural-lift-plate">
                <div className="plate-head-row">
                  <h3 className="plate-title">Physics feature ablation</h3>
                </div>
                <div className="neural-lift-pair">
                  <div className="neural-lift-box">
                    <span className="mini-kpi-label mono">CHEMELEON + PHYSICS</span>
                    <div className="neural-lift-val mono pine-val">
                      {stats.controlledNeuralAblations.chemeleonPhysWins}/{stats.controlledNeuralAblations.totalEndpoints}
                    </div>
                    <div className="neural-lift-sub mono">
                      {stats.controlledNeuralAblations.chemeleonPhysSuiteWins}/
                      {stats.controlledNeuralAblations.totalSuites} suites
                    </div>
                  </div>
                  <div className="neural-lift-box">
                    <span className="mini-kpi-label mono">MULTI-FM + PHYSICS</span>
                    <div className="neural-lift-val mono pine-val">
                      {stats.controlledNeuralAblations.fmPhysWins}/{stats.controlledNeuralAblations.totalEndpoints}
                    </div>
                    <div className="neural-lift-sub mono">vs. pure architecture</div>
                  </div>
                </div>
              </div>

              <div className="plate negative-results-plate">
                <div className="plate-head-row">
                  <h3 className="plate-title">Negative results</h3>
                </div>
                <div className="neg-list">
                  <div className="neg-item">
                    <div className="neg-item-head">
                      <strong>CYP3A4_TDI global QM (n = {phys.negativeResults.cyp3a4TdiQm.n})</strong>
                    </div>
                    <p className="mono">
                      xTB AUROC {phys.negativeResults.cyp3a4TdiQm.gapAuroc.toFixed(4)}–
                      {phys.negativeResults.cyp3a4TdiQm.gSolvAuroc.toFixed(4)} · alerts{' '}
                      {phys.negativeResults.cyp3a4TdiQm.alertsAuroc.toFixed(4)}
                    </p>
                  </div>
                  <div className="neg-item">
                    <div className="neg-item-head">
                      <strong>SiriusT3 external pKa rules</strong>
                    </div>
                    <p className="mono">
                      Bases MAE {phys.negativeResults.siriusT3Pka.basesMae.toFixed(3)} (n ={' '}
                      {phys.negativeResults.siriusT3Pka.nBases}) · Acids MAE{' '}
                      {phys.negativeResults.siriusT3Pka.acidsMae.toFixed(3)} (n ={' '}
                      {phys.negativeResults.siriusT3Pka.nAcids})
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
