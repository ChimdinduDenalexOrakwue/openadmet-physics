import { useState } from 'react';
import rawData from '../data/openadmetData.json';
import {
  CONCEPT_DOI_URL,
  GITHUB_URL,
  GLOSSARY_ITEMS,
  ORCID_URL,
  PYPI_URL,
  RELEASE_URL,
  RESEARCH_HUB_URL,
  type OpenAdmetData,
} from '../data/types.ts';
import { BookIcon, CheckIcon, ClipboardIcon, DocIcon, GitHubIcon, GridIcon } from './Icons.tsx';
import { InfoTooltip } from './InfoTooltip.tsx';

const DATA = rawData as unknown as OpenAdmetData;

type CodeTab = 'uv' | 'pip' | 'python' | 'cli' | 'replay';

const PYTHON_EXAMPLE = [
  'from openadmet_physics import canonicalize_smiles, featurize_single_smiles, mechanistic_flags',
  '',
  'can, _ = canonicalize_smiles("COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1")',
  'phys = featurize_single_smiles((can, True))',
  'print(f"pKa={phys[\'phys_est_basic_pka_max\']:.1f}  LogD7.4={phys[\'phys_est_logd_ph74\']:.2f}")',
  'print("flags =", mechanistic_flags(phys))',
].join('\n');

const REPLAY_VENV_SNIPPET = [
  'mkdir -p tdc_5seed_assets && cd tdc_5seed_assets',
  'gh release download v0.1.0-tdc-5seed -R ChimdinduDenalexOrakwue/openadmet-physics',
  'uv venv --python 3.12 .venv-tdc && source .venv-tdc/bin/activate',
  'uv pip install "rdkit>=2025.3,<2026.0" numpy scipy scikit-learn \\',
  '  pandas requests tqdm fuzzywuzzy packaging huggingface-hub "setuptools<81"',
  'uv pip install --no-deps PyTDC',
  'env -u PYTHONPATH python -OB replay_tdc_5seed.py --dir .',
  'env -u PYTHONPATH python -OB run_fold_local_inductive_sensitivity.py --part replay --release-dir .',
].join('\n');

const CODE_TABS: Record<CodeTab, { label: string; meta: string; code: string }> = {
  uv: {
    label: 'uv',
    meta: 'Python 3.11–3.13',
    code: 'uv add openadmet-physics',
  },
  pip: {
    label: 'pip',
    meta: 'Python 3.11–3.13',
    code: 'pip install openadmet-physics',
  },
  python: {
    label: 'Python',
    meta: 'Astemizole example',
    code: PYTHON_EXAMPLE,
  },
  cli: {
    label: 'CLI inspect',
    meta: 'Clone + inspect',
    code: [
      'git clone https://github.com/ChimdinduDenalexOrakwue/openadmet-physics.git && cd openadmet-physics',
      'openadmet-physics inspect',
    ].join('\n'),
  },
  replay: {
    label: 'Full replay',
    meta: 'Python 3.11 / 3.12 · v0.1.0-tdc-5seed',
    code: REPLAY_VENV_SNIPPET,
  },
};

type CopyStatus = 'idle' | 'copied' | 'failed';

export function QuickstartAndFooter() {
  const [codeTab, setCodeTab] = useState<CodeTab>('uv');
  const [copyStatus, setCopyStatus] = useState<CopyStatus>('idle');

  const handleCopy = async (text: string) => {
    try {
      if (!navigator.clipboard || typeof navigator.clipboard.writeText !== 'function') {
        throw new Error('Clipboard API unavailable');
      }
      await navigator.clipboard.writeText(text);
      setCopyStatus('copied');
    } catch {
      setCopyStatus('failed');
    }
    window.setTimeout(() => {
      setCopyStatus('idle');
    }, 1800);
  };

  const renderCopyLabel = () => {
    if (copyStatus === 'copied') return 'Copied';
    if (copyStatus === 'failed') return 'Copy failed';
    return 'Copy';
  };

  const activeSnippet = CODE_TABS[codeTab];
  const { cyp3a4TdiQm, siriusT3Pka } = DATA.physicsAndProteins.negativeResults;
  const qmGlobalAurocs = [cyp3a4TdiQm.gapAuroc, cyp3a4TdiQm.fMinusAuroc, cyp3a4TdiQm.gSolvAuroc];
  const qmMinAuroc = Math.min(...qmGlobalAurocs);
  const qmMaxAuroc = Math.max(...qmGlobalAurocs);

  return (
    <>
      <section id="quickstart" className="band-section band-tinted">
        <div className="container">
          <div className="section-header-row">
            <div className="section-heading-stack">
              <h2 className="section-title">
                Run locally{' '}
                <InfoTooltip
                  ariaLabel="Python version note for install and full replay"
                  content="The core openadmet-physics package runs on Python 3.11–3.13. Running `openadmet-physics inspect` reads results/benchmark_summary.json from a clone of the repository. Use Python 3.11 or 3.12 for the v0.1.0-tdc-5seed PyTDC replay, since PyTDC does not support 3.13 yet."
                />
              </h2>
            </div>
            <span className="plate-meta mono">MIT · PyPI</span>
          </div>

          <div className="console-box">
            <div className="terminal-chrome">
              <div className="terminal-chrome-left">
                <div className="terminal-switcher" role="tablist" aria-label="Run locally command">
                  {(['uv', 'pip', 'python', 'cli', 'replay'] as const).map((tab) => (
                    <button
                      key={tab}
                      type="button"
                      role="tab"
                      aria-selected={codeTab === tab}
                      className={`terminal-switch-tab mono${codeTab === tab ? ' active' : ''}`}
                      onClick={() => {
                        setCodeTab(tab);
                        setCopyStatus('idle');
                      }}
                    >
                      {CODE_TABS[tab].label}
                    </button>
                  ))}
                </div>
                <span className="terminal-title mono">{activeSnippet.meta}</span>
              </div>
              <button
                type="button"
                className={`term-copy-btn${copyStatus === 'failed' ? ' copy-failed' : ''}`}
                aria-label="Copy command"
                onClick={() => void handleCopy(activeSnippet.code)}
              >
                {copyStatus === 'copied' ? <CheckIcon /> : <ClipboardIcon />}
                <span className="copy-btn-text">{renderCopyLabel()}</span>
              </button>
            </div>
            <pre className="console-pre">
              <code>{activeSnippet.code}</code>
            </pre>
          </div>
        </div>
      </section>

      {/* Collapsible <details> Drawers */}
      <section className="drawers-section">
        <div className="container drawers-stack">
          <details className="drawer-card">
            <summary className="drawer-trigger">
              <span className="drawer-title-wrap">
                <span className="drawer-title">Method &amp; verification</span>
              </span>
              <span className="drawer-icon" aria-hidden="true" />
            </summary>
            <div className="drawer-body">
              <div className="details-grid">
                <div>
                  <div className="glossary-term">Five-Pillar Out-of-Fold Blend</div>
                  <div className="glossary-def">
                    OpenADMET-PhysNet blends five model families using out-of-fold validation weights only, with zero
                    external lab-assay pretraining: (1) Physics + xTB + Vina CatBoost, (2) MapLight + Physics GBDTs,
                    (3) Smooth Dense models, (4) Multi-FM ResMLP, and (5) CheMeleon D-MPNN.
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Transductive vs. Strictly Fold-Local SVD &amp; Hill Refit</div>
                  <div className="glossary-def">
                    Primary archived tree and kernel pillars used unsupervised 288-d TruncatedSVD fit on all 48,261
                    unlabeled molecules (zero test labels). Refitting SVD, keep_fp masks, Hill curves, and xTB/Vina
                    gating strictly per training fold gives dir-norm median Δ +0.0004 (20/29 ≥ archive; raw median
                    −0.0003; fold-local Hill CYP Macro MAE 0.6655 with CYP2D6 = 0.8192) and keeps headline wins
                    unchanged (28/28/27/23; 28/29 vs. fold-local MapLight).
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Scaffold-Cluster &amp; Series Multiplicity</div>
                  <div className="glossary-def">
                    Under Bemis–Murcko scaffold-cluster 5,000-bootstrap resampling, PhysNet keeps 24/16/15/16 nominal
                    wins and 15/10/8/7 global Holm–Bonferroni(116) wins vs. Morgan, CheMeleon, MapLight, and Multi-FM.
                    On OpenADMET Butina 0.60 series clusters, it wins 15/16 vs. Morgan, CheMeleon, and MapLight.
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Three-Stage Chemical Deduplication (143 Total / 67 Stage-3)</div>
                  <div className="glossary-def">
                    Stage 1 (canonical SMILES, 12 rows), Stage 2 (neutralized stereo-free connectivity, 64 rows), and
                    Stage 3 (InChIKey-14 tautomer/charge core, 67 rows across 6 TDC splits: hERG_Karim 59, CYP2D6 2,
                    CYP3A4 2, CYP2C19 2, CYP2C9 1, hERG 1; 59 global keys; 0/67 heavy-atom mismatches). All 143 removed
                    training rows span 7 TDC splits; 0 official test rows were modified.
                  </div>
                </div>
              </div>
            </div>
          </details>

          <details className="drawer-card">
            <summary className="drawer-trigger">
              <span className="drawer-title-wrap">
                <span className="drawer-title">Limits &amp; negative results</span>
              </span>
              <span className="drawer-icon" aria-hidden="true" />
            </summary>
            <div className="drawer-body">
              <div className="details-grid">
                <div>
                  <div className="glossary-term">Clearance_Microsome_AZ Public Leaderboard</div>
                  <div className="glossary-def">
                    On unmodified 5-seed PyTDC Clearance_Microsome_AZ, PhysNet Full (0.623 ± 0.013) beats matched
                    5-seed MapLight GBDT (0.613 ± 0.014) and trails published MapLight+GNN (0.630).
                  </div>
                </div>
                <div>
                  <div className="glossary-term">CYP_TDI Putative-Negative Dependence</div>
                  <div className="glossary-def">
                    In CYP_TDI, tagging unmeasured primary-screen non-binders as label 0 at unit weight wᵢ = 1.0 drives
                    the CYP2D6_is_TDI gain (MA-MCC 0.3263). Trained on measured labels only, PhysNet Full drops to
                    0.2266 (below Morgan LGBM 0.2930).
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Small Splits &amp; Rigid Protein Pockets</div>
                  <div className="glossary-def">
                    On small TDC splits (CYP2C9_Substrate, CYP3A4_Substrate, hERG), PhysNet sits within bootstrap error
                    bars of MapLight or Multi-FM. AutoDock Vina holds protein pockets rigid, missing flexible loop
                    shifts and covalent heme Fe–N bonds.
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Global QM &amp; Rule-Based pKa Negative Results</div>
                  <div className="glossary-def">
                    On CYP3A4_TDI (n = {cyp3a4TdiQm.n}, {cyp3a4TdiQm.nPos} positives), global GFN2-xTB features flip
                    direction (AUROC {qmMinAuroc.toFixed(4)}–{qmMaxAuroc.toFixed(4)}; local alerts{' '}
                    {cyp3a4TdiQm.alertsAuroc.toFixed(4)}). On external SiriusT3 heterocycles, fast Hammett acidity rules
                    degrade: bases MAE {siriusT3Pka.basesMae.toFixed(3)} (n = {siriusT3Pka.nBases}), acids MAE{' '}
                    {siriusT3Pka.acidsMae.toFixed(3)} (n = {siriusT3Pka.nAcids}).
                  </div>
                </div>
              </div>
            </div>
          </details>

          <details className="drawer-card">
            <summary className="drawer-trigger">
              <span className="drawer-title-wrap">
                <BookIcon />
                <span className="drawer-title">Glossary</span>
              </span>
              <span className="drawer-icon" aria-hidden="true" />
            </summary>
            <div className="drawer-body">
              <div className="glossary-grid">
                {GLOSSARY_ITEMS.map((item) => (
                  <div key={item.term}>
                    <div className="glossary-term">{item.term}</div>
                    <div className="glossary-def">{item.definition}</div>
                  </div>
                ))}
              </div>
            </div>
          </details>
        </div>
      </section>

      <footer className="site-footer">
        <div className="container">
          <div className="footer-top-row">
            <div className="footer-author-block">
              <span className="footer-author-name">Chimdindu Denalex Orakwue</span>
              <span className="footer-dot" aria-hidden="true">·</span>
              <a href={ORCID_URL} target="_blank" rel="noreferrer" className="footer-mono-link mono">
                ORCID 0009-0003-9851-042X
              </a>
              <span className="footer-dot" aria-hidden="true">·</span>
              <span className="footer-license mono">MIT / CC BY 4.0</span>
            </div>

            <div className="footer-links-row">
              <a href={CONCEPT_DOI_URL} target="_blank" rel="noreferrer" className="footer-icon-link">
                <DocIcon color="currentColor" />
                <span className="mono">DOI 10.5281/zenodo.24733473</span>
              </a>
              <span className="footer-vrule" aria-hidden="true" />
              <a href={GITHUB_URL} target="_blank" rel="noreferrer" className="footer-icon-link">
                <GitHubIcon />
                <span>GitHub</span>
              </a>
              <span className="footer-vrule" aria-hidden="true" />
              <a href={PYPI_URL} target="_blank" rel="noreferrer" className="footer-icon-link">
                <span>PyPI</span>
              </a>
              <span className="footer-vrule" aria-hidden="true" />
              <a href={RELEASE_URL} target="_blank" rel="noreferrer" className="footer-icon-link">
                <span className="mono">v0.1.0-tdc-5seed</span>
              </a>
              <span className="footer-vrule" aria-hidden="true" />
              <a href={RESEARCH_HUB_URL} target="_blank" rel="noreferrer" className="footer-icon-link">
                <GridIcon color="currentColor" />
                <span>Hub</span>
              </a>
            </div>
          </div>
        </div>
      </footer>
    </>
  );
}
