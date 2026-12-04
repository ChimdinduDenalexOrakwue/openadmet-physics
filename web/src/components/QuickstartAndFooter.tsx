import { useState } from 'react';
import {
  CONCEPT_DOI_URL,
  GITHUB_URL,
  GLOSSARY_ITEMS,
  ORCID_URL,
  PYPI_URL,
  RELEASE_URL,
  RESEARCH_HUB_URL,
} from '../data/types.ts';
import { BookIcon, CheckIcon, ClipboardIcon, DocIcon, GitHubIcon, GridIcon } from './Icons.tsx';
import { InfoTooltip } from './InfoTooltip.tsx';

type InstallTab = 'uv' | 'pip' | 'cli';

const INSTALL_SNIPPETS: Record<InstallTab, { label: string; raw: string }> = {
  uv: {
    label: 'uv',
    raw: 'uv add openadmet-physics',
  },
  pip: {
    label: 'pip',
    raw: 'pip install openadmet-physics',
  },
  cli: {
    label: 'CLI',
    raw: 'openadmet-physics inspect',
  },
};

const PYTHON_EXAMPLE = [
  'from openadmet_physics import (',
  '    canonicalize_smiles, featurize_single_smiles, mechanistic_flags,',
  ')',
  '',
  'smi = "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1"  # Astemizole',
  'can, _ = canonicalize_smiles(smi)',
  'phys = featurize_single_smiles((can, True))',
  'print(f"pKa={phys[\'phys_est_basic_pka_max\']:.1f}  LogD7.4={phys[\'phys_est_logd_ph74\']:.2f}")',
  'print("flags =", mechanistic_flags(phys))',
].join('\n');

const REPLAY_VENV_SNIPPET = [
  'mkdir -p tdc_5seed_assets && cd tdc_5seed_assets',
  'gh release download v0.1.0-tdc-5seed \\',
  '  -R ChimdinduDenalexOrakwue/openadmet-physics',
  '',
  '# Fresh Python 3.11 or 3.12 env (PyTDC does not yet support 3.13)',
  'uv venv --python 3.12 .venv-tdc && source .venv-tdc/bin/activate',
  'uv pip install "rdkit>=2025.3,<2026.0" numpy scipy scikit-learn \\',
  '  pandas requests tqdm fuzzywuzzy packaging huggingface-hub "setuptools<81"',
  'uv pip install --no-deps PyTDC',
  '',
  '# Replay all 11 5-seed TDC archives + SHA-256 checks (4/4 PASS)',
  'env -u PYTHONPATH python -OB replay_tdc_5seed.py --dir .',
  '',
  '# Replay fold-local Hill CYP + all 29 fold-local checks (2/2 PASS)',
  'env -u PYTHONPATH python -OB \\',
  '  run_fold_local_inductive_sensitivity.py --part replay --release-dir .',
].join('\n');

type CopyStatus = 'idle' | 'copied' | 'failed';

export function QuickstartAndFooter() {
  const [installTab, setInstallTab] = useState<InstallTab>('uv');
  const [copyStates, setCopyStates] = useState<Record<string, CopyStatus>>({});
  const [techOpen, setTechOpen] = useState(false);
  const [glossaryOpen, setGlossaryOpen] = useState(false);

  const handleCopy = async (text: string, key: string) => {
    try {
      if (!navigator.clipboard || typeof navigator.clipboard.writeText !== 'function') {
        throw new Error('Clipboard API unavailable');
      }
      await navigator.clipboard.writeText(text);
      setCopyStates((prev) => ({ ...prev, [key]: 'copied' }));
    } catch {
      setCopyStates((prev) => ({ ...prev, [key]: 'failed' }));
    }
    window.setTimeout(() => {
      setCopyStates((prev) => ({ ...prev, [key]: 'idle' }));
    }, 1800);
  };

  const renderCopyLabel = (key: string) => {
    const st = copyStates[key] ?? 'idle';
    if (st === 'copied') return 'Copied';
    if (st === 'failed') return 'Copy failed';
    return 'Copy';
  };

  const activeInstall = INSTALL_SNIPPETS[installTab];

  return (
    <>
      <section id="quickstart" className="band-section band-tinted">
        <div className="container">
          <div className="section-header-row">
            <div className="section-heading-stack">
              <h2 className="section-title">
                Quickstart &amp; Exact Replay{' '}
                <InfoTooltip
                  ariaLabel="Python version note for OpenADMET-PhysNet and PyTDC replay"
                  content="The core openadmet-physics tool and 29-test check run on Python 3.11–3.13. Use Python 3.11 or 3.12 for the v0.1.0-tdc-5seed PyTDC replay, since PyTDC does not support 3.13 yet."
                />
              </h2>
              <p className="section-intro">
                Install the Python package in seconds or replay all 11 official 5-seed archives and all 29 fold-local
                sensitivity checks from a fresh Python 3.12 virtual environment.
              </p>
            </div>
            <span className="plate-meta mono">MIT License · PyPI openadmet-physics</span>
          </div>

          <div className="quickstart-grid">
            {/* Left Column: Package Install + 6-Line Python Example */}
            <div className="quickstart-col">
              <div className="terminal-box">
                <div className="terminal-chrome">
                  <div className="terminal-chrome-left">
                    <span className="terminal-dots" aria-hidden="true">
                      <span className="terminal-dot" />
                      <span className="terminal-dot" />
                      <span className="terminal-dot" />
                    </span>
                    <span className="terminal-title mono">install · python 3.11–3.13</span>
                  </div>
                  <div className="terminal-switcher" role="tablist" aria-label="Install method">
                    {(['uv', 'pip', 'cli'] as const).map((tab) => (
                      <button
                        key={tab}
                        type="button"
                        role="tab"
                        aria-selected={installTab === tab}
                        className={`terminal-switch-tab mono${installTab === tab ? ' active' : ''}`}
                        onClick={() => setInstallTab(tab)}
                      >
                        {INSTALL_SNIPPETS[tab].label}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="terminal-row">
                  <code className="terminal-cmd mono">
                    <span className="tok-kw">$ </span>
                    {activeInstall.raw}
                  </code>
                  <button
                    type="button"
                    className={`term-copy-btn${copyStates.install === 'failed' ? ' copy-failed' : ''}`}
                    aria-label="Copy install command"
                    onClick={() => void handleCopy(activeInstall.raw, 'install')}
                  >
                    {copyStates.install === 'copied' ? <CheckIcon /> : <ClipboardIcon />}
                    <span className="copy-btn-text">{renderCopyLabel('install')}</span>
                  </button>
                </div>
              </div>

              <div className="console-box">
                <div className="console-tabs-bar">
                  <span className="console-title mono">6-line python featurizer (astemizole)</span>
                  <button
                    type="button"
                    className={`term-copy-btn${copyStates.python === 'failed' ? ' copy-failed' : ''}`}
                    aria-label="Copy Python example"
                    onClick={() => void handleCopy(PYTHON_EXAMPLE, 'python')}
                  >
                    {copyStates.python === 'copied' ? <CheckIcon /> : <ClipboardIcon />}
                    <span className="copy-btn-text">{renderCopyLabel('python')}</span>
                  </button>
                </div>
                <pre className="console-pre">
                  <code>{PYTHON_EXAMPLE}</code>
                </pre>
              </div>
            </div>

            {/* Right Column: Exact Clean-Venv Python 3.11/3.12 Replay */}
            <div className="console-box replay-console-box">
              <div className="console-tabs-bar">
                <span className="console-title mono">
                  release v0.1.0-tdc-5seed replay · python 3.11 / 3.12 clean venv
                </span>
                <button
                  type="button"
                  className={`term-copy-btn${copyStates.replay === 'failed' ? ' copy-failed' : ''}`}
                  aria-label="Copy clean-venv replay commands"
                  onClick={() => void handleCopy(REPLAY_VENV_SNIPPET, 'replay')}
                >
                  {copyStates.replay === 'copied' ? <CheckIcon /> : <ClipboardIcon />}
                  <span className="copy-btn-text">{renderCopyLabel('replay')}</span>
                </button>
              </div>
              <pre className="console-pre replay-pre">
                <code>{REPLAY_VENV_SNIPPET}</code>
              </pre>
            </div>
          </div>
        </div>
      </section>

      {/* Collapsible Technical Details / Honest Limits & Plain-Language Glossary */}
      <section className="drawers-section">
        <div className="container drawers-stack">
          <div className="drawer-card">
            <button
              type="button"
              className="drawer-trigger"
              aria-expanded={techOpen}
              onClick={() => setTechOpen((v) => !v)}
            >
              <span className="drawer-title-wrap">
                <span className="mono drawer-kicker">TECHNICAL DETAILS &amp; HONEST LIMITS</span>
                <span className="drawer-sub">
                  5-pillar blend, transductive vs. fold-local SVD, scaffold-cluster tests &amp; rigid-pocket limits
                </span>
              </span>
              <span className="drawer-icon" aria-hidden="true">
                {techOpen ? '−' : '+'}
              </span>
            </button>

            {techOpen && (
              <div className="drawer-body">
                <div className="details-grid">
                  <div>
                    <div className="glossary-term">Five-Pillar Out-of-Fold Blend</div>
                    <div className="glossary-def">
                      OpenADMET-PhysNet combines five model families using out-of-fold validation weights only, with no
                      external lab-assay pretraining: (1) Physics + xTB + Vina CatBoost, (2) MapLight + Physics GBDTs,
                      (3) Smooth Dense models, (4) Multi-FM ResMLP, and (5) CheMeleon D-MPNN.
                    </div>
                  </div>
                  <div>
                    <div className="glossary-term">Transductive vs. Strictly Fold-Local SVD</div>
                    <div className="glossary-def">
                      Primary archived tree and kernel pillars used unsupervised 288-d TruncatedSVD fit on all 48,261
                      unlabeled molecules (zero test labels). Refitting SVD, keep_fp masks, Hill curves, and xTB/Vina
                      gating strictly per training fold gives dir-norm median Δ +0.0004 (20/29 ≥ archive; raw median
                      −0.0003; CYP Macro MAE 0.6655) and keeps headline wins unchanged (28/28/27/23; 28/29 vs. fold-local
                      MapLight).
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
                    <div className="glossary-term">Small Splits &amp; Rigid Docking Pockets</div>
                    <div className="glossary-def">
                      On small TDC splits (CYP2C9_Substrate, CYP3A4_Substrate, hERG), PhysNet sits within bootstrap
                      error bars of MapLight or Multi-FM. AutoDock Vina holds protein pockets rigid, so it misses loop
                      shifts and covalent heme Fe–N bonds.
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="drawer-card">
            <button
              type="button"
              className="drawer-trigger"
              aria-expanded={glossaryOpen}
              onClick={() => setGlossaryOpen((v) => !v)}
            >
              <span className="drawer-title-wrap">
                <BookIcon />
                <span className="drawer-title">Words you&apos;ll see (plain-language glossary)</span>
              </span>
              <span className="drawer-icon" aria-hidden="true">
                {glossaryOpen ? '−' : '+'}
              </span>
            </button>

            {glossaryOpen && (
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
            )}
          </div>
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
              <span className="footer-license mono">MIT / CC-BY 4.0</span>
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
                <span>Research Hub</span>
              </a>
            </div>
          </div>
        </div>
      </footer>
    </>
  );
}
