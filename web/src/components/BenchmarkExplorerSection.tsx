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
    plainName: 'Heart Rhythm Channel (hERG)',
    plainPocket: 'Heart pore that keeps each beat steady. Drugs stuck here can cause arrhythmia.',
  },
  '4D6Z': {
    plainName: 'Main Liver Enzyme (CYP3A4)',
    plainPocket: 'Wide, flexible liver pocket that breaks down nearly half of all medicines.',
  },
  '4WNU': {
    plainName: 'Key Liver Enzyme (CYP2D6)',
    plainPocket: 'Acidic pocket that grabs positively charged drugs in the liver.',
  },
  '1R9O': {
    plainName: 'Liver Enzyme (CYP2C9)',
    plainPocket: 'Polar-aromatic liver pocket that clears blood thinners and painkillers.',
  },
  '2HI4': {
    plainName: 'Liver Enzyme (CYP1A2)',
    plainPocket: 'Tight, flat slot that traps flat ring-shaped drug molecules.',
  },
  '1M13': {
    plainName: 'Liver Safety Sensor (PXR)',
    plainPocket: 'Large oily dome that switches on drug-clearing genes when triggered.',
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
              3. How well it predicts real lab safety tests{' '}
              <InfoTooltip
                ariaLabel="How the three test tabs stay strictly separated"
                content="Tab 1 reports 5-fold cross-validation across all 29 duplicate-free endpoints (with a toggle for strictly fold-local tabular SVD refits). Tab 2 keeps unmodified official 5-seed PyTDC admet_group splits strictly separate. Tab 3 inspects our 3D descriptors, GFN2-xTB quantum physics, AutoDock Vina protein docking, controlled neural ablations, and negative results."
              />
            </h2>
            <p className="section-intro">
              Browse every score below. Our 29 clean lab tests, the official public leaderboard, and our 3D physics
              checks each stay in their own tab.
            </p>
          </div>
          <span className="plate-meta mono">5,000 repeat checks · 0 outside lab labels</span>
        </div>

        {/* 3 Plain-English Top-Level Tabs */}
        <div className="explorer-tabs-bar" role="tablist" aria-label="Lab test explorer view">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'curated29'}
            className={`explorer-tab${activeTab === 'curated29' ? ' active' : ''}`}
            onClick={() => setActiveTab('curated29')}
          >
            <span>All 29 Lab Tests</span>
            <span className="tab-sub mono">17 public test sets</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'tdc5seed'}
            className={`explorer-tab${activeTab === 'tdc5seed' ? ' active' : ''}`}
            onClick={() => setActiveTab('tdc5seed')}
          >
            <span>Public Leaderboard (10 Tests)</span>
            <span className="tab-sub mono">Unmodified TDC splits · 5 runs</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'physics6'}
            className={`explorer-tab${activeTab === 'physics6' ? ' active' : ''}`}
            onClick={() => setActiveTab('physics6')}
          >
            <span>Inside the Physics (6 Human Proteins)</span>
            <span className="tab-sub mono">3D shape · electrons · docking</span>
          </button>
        </div>

        {/* ==================== TAB 1: ALL 29 LAB TESTS ==================== */}
        {activeTab === 'curated29' && (
          <div className="explorer-panel" role="tabpanel" aria-label="All 29 Lab Tests">
            {/* Plain Head-to-Head Win Strip */}
            <div className="win-strip-grid">
              {[
                { key: 'vs_Morgan_LGBM', label: 'vs. Standard Trees (Morgan)' },
                { key: 'vs_CheMeleon_DMPNN_Pure', label: 'vs. Graph AI (CheMeleon)' },
                { key: 'vs_MapLight_GBDT', label: 'vs. MapLight Trees' },
                { key: 'vs_FM_Pure_MLP', label: 'vs. Pretrained AI (Multi-FM)' },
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
                    <div className="win-strip-sub">
                      <strong>{mol['holm_116_p_lt_0.05']}/29</strong> strict stats wins
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Plain Filter Chips + Search + Sort */}
            <div className="filter-bar">
              <div className="filter-pills" role="group" aria-label="Filter lab tests by body system">
                {[
                  { id: 'all', label: 'All (29)' },
                  { id: 'metabolism_cyp', label: 'Liver Enzymes (15)' },
                  { id: 'toxicity', label: 'Heart & Organ Safety (3)' },
                  { id: 'clearance_adme', label: 'Clearance & Absorption (11)' },
                  { id: 'retrospective', label: 'Challenge Sets (Retrospective) (16)' },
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
                <label className="filter-search-wrap" aria-label="Search lab tests">
                  <SearchIcon />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search test..."
                    className="filter-search-input"
                  />
                </label>

                <select
                  aria-label="Sort lab tests"
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as SortKey)}
                  className="sort-select"
                >
                  <option value="default">Default order</option>
                  <option value="gain_maplight">Biggest lead vs. MapLight</option>
                  <option value="fold_delta">Strict split shift</option>
                  <option value="n_test">Most test drugs</option>
                  <option value="full">Highest score</option>
                </select>
              </div>
            </div>

            {/* Plain Toggle: Show stricter math split */}
            <div className={`svd-toggle-banner${showFoldLocal ? ' active' : ''}`}>
              <label className="svd-toggle-label">
                <input
                  type="checkbox"
                  checked={showFoldLocal}
                  onChange={(e) => setShowFoldLocal(e.target.checked)}
                  className="sq-checkbox"
                />
                <span>
                  <strong>Show stricter math split</strong> — refits all compression strictly inside each study fold
                </span>
              </label>

              <div className="svd-toggle-stats mono">
                <span className="pine-val">
                  Median shift {formatSigned(flSum.medianDirNormDelta, 4)} ({flSum.nInductiveGeTransductive}/29 equal or
                  better)
                </span>
                <InfoTooltip
                  align="right"
                  ariaLabel="Primary transductive SVD vs strictly fold-local refit protocol"
                  content={`Primary archived tree and kernel models fitted unsupervised 288-d TruncatedSVD on all 48,261 unlabeled molecules (0 test labels used). Refitting 288-d TruncatedSVD, keep_fp masks, Hill curves, and xTB/Vina block gating strictly inside each training fold yields direction-normalized median Δ ${formatSigned(flSum.medianDirNormDelta, 4)} (${flSum.nInductiveGeTransductive}/29 >= primary), raw signed median ${formatSigned(flSum.medianRawSignedDelta, 4)}, and keeps 28/28/27/23 headline wins (${flSum.winsVsFoldLocalMaplight} vs. fold-local MapLight).`}
                />
              </div>
            </div>

            {/* 29-Test Table */}
            <div className="plate table-plate">
              <div className="table-scroll">
                <table className="editorial-table bench-29-table">
                  <thead>
                    <tr>
                      <th>Lab Test (Metric)</th>
                      <th className="num hide-mobile-col">Drugs</th>
                      <th className="num hide-mobile-col">Morgan</th>
                      <th className="num">MapLight</th>
                      <th className="num hide-tablet-col">Multi-FM</th>
                      <th className="num hide-tablet-col">CheMeleon</th>
                      <th className="num">Our Model</th>
                      {showFoldLocal && (
                        <>
                          <th className="num cobalt-col-head">Strict Split</th>
                          <th className="num cobalt-col-head">Shift</th>
                          <th className="num cobalt-col-head hide-mobile-col">Strict MapL</th>
                        </>
                      )}
                      <th className="num hide-mobile-col">p-value</th>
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
                                    title="Evaluated after challenge labels were released (TEST-UNBLINDED)"
                                  >
                                    Retrospective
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
                            {holmSigMapl && (
                              <span className="holm-mark mono" title="Passes strict Holm-Bonferroni correction across 116 tests">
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
                          No lab tests match &ldquo;{searchQuery}&rdquo;. Clear the search box to see all 29.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>

              <div className="plate-foot-note">
                Showing <strong>{filteredEndpoints.length}</strong> of 29 lab tests. Arrows show whether higher (↑) or
                lower (↓) is better. <span className="mono">★</span> marks wins that pass strict multiple-test checks.
                Challenge rows ran after public answer release and are marked <strong>Retrospective</strong>.
              </div>
            </div>
          </div>
        )}

        {/* ==================== TAB 2: PUBLIC LEADERBOARD (10 TESTS) ==================== */}
        {activeTab === 'tdc5seed' && (
          <div className="explorer-panel" role="tabpanel" aria-label="Public Leaderboard (10 Tests)">
            <div className="protocol-banner">
              <div className="protocol-banner-left">
                <div className="plate-title-with-tip">
                  <span className="tag-badge tag-cobalt">Official Public Splits</span>
                  <InfoTooltip
                    align="left"
                    ariaLabel="Technical protocol for official 5-seed PyTDC leaderboard runs"
                    content={`Kept strictly separate from our clean 29-endpoint tests. Covers ${tdc5.officialTaskCount} selected tasks out of ${tdc5.totalOfficialAdmetGroupTasks} official unmodified PyTDC admet_group tasks via evaluate_many() across 5 random seeds. All ${DATA.meta.releaseArchives} prediction archives replay to max|Δ| = 0.0 from GitHub Release ${DATA.meta.releaseTag}.`}
                  />
                </div>
                <p>
                  Exact unmodified public TDC splits across 5 runs — beats matched MapLight on{' '}
                  <strong>10 of 10</strong> tests, though trails the live leader on one liver-clearance test (
                  <span className="mono">0.623</span> vs <span className="mono">0.630</span>).{' '}
                  <a href={RELEASE_URL} target="_blank" rel="noreferrer" className="inline-link mono">
                    Verify archives ↗
                  </a>
                </p>
              </div>
              <div className="protocol-kpis">
                <div className="protocol-kpi-item">
                  <span className="mini-kpi-label mono">VS. MATCHED MAPLIGHT</span>
                  <span className="protocol-kpi-val mono pine-val">
                    {tdc5.winsVsMatchedMaplight} of {tdc5.officialTaskCount} won
                  </span>
                </div>
                <div className="protocol-kpi-item">
                  <span className="mini-kpi-label mono">HONEST CHECK</span>
                  <span className="protocol-kpi-val mono">Microsome 0.623 &lt; 0.630</span>
                </div>
              </div>
            </div>

            <div className="plate table-plate">
              <div className="table-scroll">
                <table className="editorial-table tdc5-table">
                  <thead>
                    <tr>
                      <th>Public Test (Metric)</th>
                      <th className="num">Our Model (5 Runs)</th>
                      <th className="num hide-mobile-col">Exact 4-Dec</th>
                      <th className="num">Matched MapLight</th>
                      <th className="num hide-tablet-col">Physics Only</th>
                      <th className="hide-mobile-col">Published Leaders</th>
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
                                  <span className="no-lead-pill">Trails live leader (0.630)</span>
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
                        SEPARATE CLEAN-SPLIT CHECK (NOT MIXED WITH OFFICIAL PUBLIC SCORES ABOVE)
                      </td>
                    </tr>
                    <tr className="ablation-clean-row">
                      <td>
                        <div className="ep-name-wrap">
                          <span className="ep-name mono">hERG (duplicates removed)</span>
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
                        Shift +{tdc5.hergCleanTrva.meanDeltaUnrounded.toFixed(4)}, p ={' '}
                        {tdc5.hergCleanTrva.wilcoxonP.toFixed(4)} (not sig. at n = 5)
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* ==================== TAB 3: INSIDE THE PHYSICS (6 HUMAN PROTEINS) ==================== */}
        {activeTab === 'physics6' && (
          <div className="explorer-panel" role="tabpanel" aria-label="Inside the Physics (6 Human Proteins)">
            {/* 3 Crisp Visual Step Cards */}
            <div className="scale-cards-grid">
              <div className="plate scale-card">
                <div className="step-icon-head">
                  <StepShapeSvg />
                  <div className="plate-title-with-tip">
                    <span className="step-pill mono">STEP 1</span>
                    <InfoTooltip
                      align="right"
                      ariaLabel="Technical details on 3D drug shape features"
                      content={`144 2D/3D chemistry and pharmacophore descriptors via RDKit ETKDGv3 + MMFF94s 3D conformers. Converged on ${phys.descriptors2d3d.converged3d.toLocaleString()} of ${phys.descriptors2d3d.totalMolecules.toLocaleString()} unique molecules (${phys.descriptors2d3d.convergencePct.toFixed(2)}%).`}
                    />
                  </div>
                </div>
                <h3 className="step-title">1. 3D Drug Shape</h3>
                <div className="scale-big mono">{phys.descriptors2d3d.featureCount} shape traits</div>
                <p className="scale-desc">
                  Built 3D shapes for <strong className="mono">{phys.descriptors2d3d.convergencePct.toFixed(2)}%</strong>{' '}
                  of all <span className="mono">{phys.descriptors2d3d.totalMolecules.toLocaleString()}</span> drugs.
                </p>
              </div>

              <div className="plate scale-card">
                <div className="step-icon-head">
                  <StepElectronSvg />
                  <div className="plate-title-with-tip">
                    <span className="step-pill mono">STEP 2</span>
                    <InfoTooltip
                      align="right"
                      ariaLabel="Technical details on GFN2-xTB electron chemistry"
                      content={`28 semi-empirical quantum mechanics features via ${phys.quantumXtb.version} (HOMO/LUMO gap, Fukui reactivity indices, dipole, solvation energy). Converged on ${phys.quantumXtb.converged.toLocaleString()} of ${phys.quantumXtb.totalMolecules.toLocaleString()} core-suite molecules (${phys.quantumXtb.convergencePct.toFixed(2)}%).`}
                    />
                  </div>
                </div>
                <h3 className="step-title">2. Electron Chemistry</h3>
                <div className="scale-big mono cobalt-val">{phys.quantumXtb.featureCount} quantum traits</div>
                <p className="scale-desc">
                  Measured electron pull and energy on{' '}
                  <strong className="mono">{phys.quantumXtb.convergencePct.toFixed(2)}%</strong> of{' '}
                  <span className="mono">{phys.quantumXtb.totalMolecules.toLocaleString()}</span> core drugs.
                </p>
              </div>

              <div className="plate scale-card">
                <div className="step-icon-head">
                  <StepProteinDockSvg />
                  <div className="plate-title-with-tip">
                    <span className="step-pill mono">STEP 3</span>
                    <InfoTooltip
                      align="right"
                      ariaLabel="Technical details on 3D protein docking"
                      content={`${phys.vinaDocking.version} 3D rigid-pocket docking across ${phys.vinaDocking.proteinCount} human crystal/cryo-EM structures: ${phys.vinaDocking.totalConverged.toLocaleString()} of ${phys.vinaDocking.totalAttempts.toLocaleString()} poses converged (${phys.vinaDocking.convergencePct.toFixed(2)}%).`}
                    />
                  </div>
                </div>
                <h3 className="step-title">3. Fit in 6 Human Proteins</h3>
                <div className="scale-big mono pine-val">{phys.vinaDocking.totalConverged.toLocaleString()} 3D fits</div>
                <p className="scale-desc">
                  Tested how tightly drugs fit into <strong>6 real human proteins</strong> (
                  <strong className="mono">{phys.vinaDocking.convergencePct.toFixed(2)}%</strong> converged).
                </p>
              </div>
            </div>

            {/* 6 Human Protein Cards (3x2 grid) */}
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
                      <span className="mono pine-val conv-tag">{prot.convergencePct.toFixed(1)}% fit</span>
                    </div>
                    <h3 className="protein-name">{plain ? plain.plainName : prot.name}</h3>
                    <p className="protein-pocket">{plain ? plain.plainPocket : prot.pocketNotes}</p>
                    <div className="protein-signal-box">
                      <div className="mini-kpi-head-row">
                        <span className="mini-kpi-label mono">PHYSICS-ONLY SIGNAL (NO AI)</span>
                        <InfoTooltip
                          align="right"
                          ariaLabel={`Zero-training physics signal for PDB ${prot.pdb}`}
                          content={`${prot.name} (${prot.pocketNotes}). Converged ${prot.converged.toLocaleString()}/${prot.attempts.toLocaleString()} poses. Two-sided p = ${prot.pValue}.`}
                        />
                      </div>
                      <div className="protein-stat mono">{prot.zeroShotStat}</div>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Controlled Physics Lift + Where Physics Didn't Help */}
            <div className="ablation-limits-grid">
              <div className="plate neural-lift-plate">
                <div className="plate-head-row">
                  <h3 className="plate-title">Adding physics boosts standard AI models</h3>
                  <span className="tag-badge tag-pine">Same AI + Physics</span>
                </div>
                <p className="plate-caption">
                  Giving the exact same neural network our 144 shape and physics traits improves scores on most lab
                  tests — with zero extra training labels.
                </p>
                <div className="neural-lift-pair">
                  <div className="neural-lift-box">
                    <span className="mini-kpi-label mono">GRAPH AI (CHEMELEON)</span>
                    <div className="neural-lift-val mono pine-val">
                      {stats.controlledNeuralAblations.chemeleonPhysWins}/{stats.controlledNeuralAblations.totalEndpoints}
                    </div>
                    <div className="neural-lift-sub">
                      tests improved ({stats.controlledNeuralAblations.chemeleonPhysSuiteWins}/
                      {stats.controlledNeuralAblations.totalSuites} sets overall)
                    </div>
                  </div>
                  <div className="neural-lift-box">
                    <span className="mini-kpi-label mono">PRETRAINED AI (MULTI-FM)</span>
                    <div className="neural-lift-val mono pine-val">
                      {stats.controlledNeuralAblations.fmPhysWins}/{stats.controlledNeuralAblations.totalEndpoints}
                    </div>
                    <div className="neural-lift-sub">tests improved over the exact same AI without physics</div>
                  </div>
                </div>
              </div>

              <div className="plate negative-results-plate">
                <div className="plate-head-row">
                  <h3 className="plate-title">Where physics didn&apos;t help</h3>
                  <span className="tag-badge tag-vermilion">Honest Limits</span>
                </div>
                <div className="neg-list">
                  <div className="neg-item">
                    <div className="neg-item-head">
                      <strong>1. Whole-drug quantum scores failed on delayed liver blocking (CYP3A4_TDI)</strong>
                    </div>
                    <p>
                      Chemical warning alerts help (
                      <span className="mono">AUROC {phys.negativeResults.cyp3a4TdiQm.alertsAuroc.toFixed(3)}</span>),
                      but global quantum scores pointed the wrong way (
                      <span className="mono">
                        {phys.negativeResults.cyp3a4TdiQm.gapAuroc.toFixed(3)}–
                        {phys.negativeResults.cyp3a4TdiQm.gSolvAuroc.toFixed(3)}
                      </span>
                      ). Atom-by-atom reaction math is needed next.
                    </p>
                  </div>
                  <div className="neg-item">
                    <div className="neg-item-head">
                      <strong>2. Fast acidity rules struggled on external lab tests (SiriusT3 pKa)</strong>
                    </div>
                    <p>
                      Our quick textbook acidity rules missed complex drug rings — off by{' '}
                      <span className="mono">{phys.negativeResults.siriusT3Pka.basesMae.toFixed(2)}</span> on bases (
                      <span className="mono">n = {phys.negativeResults.siriusT3Pka.nBases}</span>) and{' '}
                      <span className="mono">{phys.negativeResults.siriusT3Pka.acidsMae.toFixed(2)}</span> on acids (
                      <span className="mono">n = {phys.negativeResults.siriusT3Pka.nAcids}</span>). A trained quantum
                      acidity model is next.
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
