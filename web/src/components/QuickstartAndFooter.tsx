import { useState } from 'react';
import rawData from '../data/openadmetData.json';
import {
  CONCEPT_DOI_URL,
  GITHUB_URL,
  GLOSSARY_ITEMS,
  ORCID_URL,
  PYPI_URL,
  RELEASE_URL,
  type OpenAdmetData,
} from '../data/types.ts';
import { BookIcon, CheckIcon, ClipboardIcon, DocIcon, GitHubIcon } from './Icons.tsx';
import { InfoTooltip } from './InfoTooltip.tsx';
import { FooterSuiteNav } from './ProjectSwitcher.tsx';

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
    meta: 'Py 3.11+',
    code: 'uv add openadmet-physics',
  },
  pip: {
    label: 'pip',
    meta: 'Py 3.11+',
    code: 'pip install openadmet-physics',
  },
  python: {
    label: 'Python',
    meta: 'Astemizole example',
    code: PYTHON_EXAMPLE,
  },
  cli: {
    label: 'CLI',
    meta: 'Clone + inspect',
    code: [
      'git clone https://github.com/ChimdinduDenalexOrakwue/openadmet-physics.git && cd openadmet-physics',
      'openadmet-physics inspect',
    ].join('\n'),
  },
  replay: {
    label: 'Replay',
    meta: 'Python 3.11 / 3.12',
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
                  content="The openadmet-physics package runs on Python 3.11 to 3.13. To inspect saved benchmark summaries from the command line, clone the code repository first. For the five-seed public benchmark replay, use Python 3.11 or 3.12 because PyTDC does not support 3.13 yet."
                />
              </h2>
            </div>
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
                  <div className="glossary-term">Five-Model Blend</div>
                  <div className="glossary-def">
                    OpenADMET-PhysNet combines five distinct model families—physics-driven trees, fingerprint trees,
                    smooth kernel models, a multi-model neural network, and a molecular graph network. Blending weights
                    are tuned strictly on held-out validation splits, with no outside lab-assay pretraining.
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Strict Fold-by-Fold Verification</div>
                  <div className="glossary-def">
                    Our main tree and kernel models compressed unlabeled chemical features across all 48,261 molecules
                    without ever seeing test answers. To confirm that step gave no unfair advantage, we refitted every
                    compression step, dose curve, and physics filter strictly inside each training fold. Accuracy stayed
                    virtually identical (median shift +0.0004, matching or beating the main run on 20 of 29 tests, with
                    liver-enzyme error at 0.6655 and CYP2D6 at 0.8192) and preserved all headline wins (28 of 29 against
                    the same strict tree baseline).
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Testing Across Chemical Families</div>
                  <div className="glossary-def">
                    Real drug discovery tests brand-new chemical families, so we also resampled entire molecular core
                    groups 5,000 times. OpenADMET-PhysNet keeps 15, 10, 8, and 7 statistically strict wins (corrected
                    across all 116 comparisons) against Morgan trees, CheMeleon graph nets, re-implemented MapLight-style
                    GBDT trees, and the neural network, plus 15 of 16 wins across clustered drug series.
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Three-Stage Duplicate Cleaning (143 Rows)</div>
                  <div className="glossary-def">
                    We screened for hidden train-to-test overlaps in three stages: 12 exact text matches after salt
                    removal, 64 salt or 3D-shape copies, and 67 shifted hydrogen or charge matches sharing the same
                    14-character chemical core across 6 public datasets (59 in hERG_Karim, 2 each in CYP2D6, CYP3A4, and
                    CYP2C19, and 1 each in CYP2C9 and hERG, with zero heavy-atom mismatches). All 143 removed rows came
                    from training sets across 7 datasets, leaving every official test set untouched.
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
                  <div className="glossary-term">Published MapLight &amp; Clearance Comparisons</div>
                  <div className="glossary-def">
                    Our internal tree baseline is a re-implemented MapLight-style GBDT trained on identical splits.
                    PhysNet beats it on all 10 five-seed public tasks. Against published Notwell &amp; Wood MapLight
                    scores, PhysNet trails on 3 of 9 published tasks: hERG (0.863 vs. 0.871), CYP2D6 substrate (0.712
                    vs. 0.713), and Clearance_Microsome_AZ (0.623 vs. 0.626; MapLight+GNN reaches 0.630).
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Reliance on Estimated Non-Blockers in Delayed Tests</div>
                  <div className="glossary-def">
                    In delayed liver blocking (CYP_TDI), labeling unmeasured quick-screen non-blockers as inactive at
                    full weight drives most of the gain on CYP2D6 (average balance score 0.3263). Trained only on
                    directly measured drugs, PhysNet drops to 0.2266—below a simpler Morgan tree baseline (0.2930).
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Small Datasets &amp; Rigid Protein Pockets</div>
                  <div className="glossary-def">
                    On smaller public datasets (CYP2C9 substrate, CYP3A4 substrate, and hERG), PhysNet lands within
                    statistical error bars of strong tree or neural baselines. AutoDock Vina also treats protein pockets
                    as rigid shapes, so it cannot model flexible protein loops or direct iron-bond chemistry inside
                    liver enzymes.
                  </div>
                </div>
                <div>
                  <div className="glossary-term">Where Quantum Scores &amp; Acidity Rules Fell Short</div>
                  <div className="glossary-def">
                    On delayed CYP3A4 liver blocking (n = {cyp3a4TdiQm.n}, {cyp3a4TdiQm.nPos} active drugs),
                    whole-molecule quantum scores did not rank blockers well on their own (ranking accuracy{' '}
                    {qmMinAuroc.toFixed(4)}–{qmMaxAuroc.toFixed(4)}, compared with {cyp3a4TdiQm.alertsAuroc.toFixed(4)}{' '}
                    for local chemical alerts). On external acidity tests with complex ring drugs, fast rule-based pKa
                    estimates also lost accuracy: bases error {siriusT3Pka.basesMae.toFixed(3)} ({siriusT3Pka.nBases}{' '}
                    drugs) and acids error {siriusT3Pka.acidsMae.toFixed(3)} ({siriusT3Pka.nAcids} drugs).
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
          <FooterSuiteNav currentId="openadmet" />

          <div className="footer-links-row">
            <a
              href={CONCEPT_DOI_URL}
              target="_blank"
              rel="noreferrer"
              className="footer-icon-link"
              title="DOI 10.5281/zenodo.24733473"
            >
              <DocIcon color="currentColor" />
              <span>Paper</span>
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
              <span>Archive</span>
            </a>
            <span className="footer-vrule" aria-hidden="true" />
            <a
              href={ORCID_URL}
              target="_blank"
              rel="noreferrer"
              className="footer-icon-link"
              aria-label="Denalex Orakwue ORCID 0009-0003-9851-042X"
              title="ORCID 0009-0003-9851-042X"
            >
              <span>Denalex Orakwue</span>
            </a>
          </div>
        </div>
      </footer>
    </>
  );
}
