import { useState } from 'react';
import { BenchmarkExplorerSection } from './components/BenchmarkExplorerSection.tsx';
import { HillWorkbenchSection } from './components/HillWorkbenchSection.tsx';
import {
  GitHubIcon,
  HeroAdmetSvgDesktop,
  HeroAdmetSvgMobile,
  OpenADMETEmblem,
} from './components/Icons.tsx';
import { InfoTooltip } from './components/InfoTooltip.tsx';
import { LeakAuditSection } from './components/LeakAuditSection.tsx';
import { QuickstartAndFooter } from './components/QuickstartAndFooter.tsx';
import {
  CONCEPT_DOI_URL,
  GITHUB_URL,
  PYPI_URL,
  RELEASE_URL,
  RESEARCH_HUB_URL,
} from './data/types.ts';

type ActiveNav = 'leak-audit' | 'hill-workbench' | 'benchmarks' | 'quickstart';

export function App() {
  const [activeNav, setActiveNav] = useState<ActiveNav>('leak-audit');

  return (
    <div className="page-shell">
      {/* Sticky Editorial Header */}
      <header className="site-header">
        <div className="container header-inner">
          <div className="header-left">
            <a href="#top" className="brand-link" onClick={() => setActiveNav('leak-audit')}>
              <OpenADMETEmblem />
              <span>OpenADMET-PhysNet</span>
            </a>

            <nav className="nav-links" aria-label="Primary navigation">
              <a
                href="#leak-audit"
                className={`nav-link${activeNav === 'leak-audit' ? ' active' : ''}`}
                onClick={() => setActiveNav('leak-audit')}
              >
                Leak Audit
              </a>
              <a
                href="#hill-workbench"
                className={`nav-link${activeNav === 'hill-workbench' ? ' active' : ''}`}
                onClick={() => setActiveNav('hill-workbench')}
              >
                Hill Curve
              </a>
              <a
                href="#benchmarks"
                className={`nav-link${activeNav === 'benchmarks' ? ' active' : ''}`}
                onClick={() => setActiveNav('benchmarks')}
              >
                Benchmarks
              </a>
              <a
                href="#quickstart"
                className={`nav-link${activeNav === 'quickstart' ? ' active' : ''}`}
                onClick={() => setActiveNav('quickstart')}
              >
                Quickstart
              </a>
            </nav>
          </div>

          <div className="header-right">
            <a href={RESEARCH_HUB_URL} target="_blank" rel="noreferrer" className="header-ext muted-ext">
              <span>Research Hub</span>
            </a>
            <span className="header-sep" aria-hidden="true" />
            <a href={CONCEPT_DOI_URL} target="_blank" rel="noreferrer" className="header-ext">
              <span>Paper</span>
            </a>
            <a href={PYPI_URL} target="_blank" rel="noreferrer" className="header-ext">
              <span>PyPI</span>
            </a>
            <a href={RELEASE_URL} target="_blank" rel="noreferrer" className="header-ext mono">
              <span>v0.1.0</span>
            </a>
            <a href={GITHUB_URL} target="_blank" rel="noreferrer" className="header-ext github-ext">
              <GitHubIcon />
              <span>GitHub</span>
            </a>
          </div>

          <div className="mobile-header-links">
            <a href="#benchmarks" className="mobile-nav-link" onClick={() => setActiveNav('benchmarks')}>
              Benchmarks
            </a>
            <a href={CONCEPT_DOI_URL} target="_blank" rel="noreferrer" className="mobile-nav-link">
              Paper
            </a>
            <a
              href={GITHUB_URL}
              target="_blank"
              rel="noreferrer"
              className="mobile-nav-icon"
              aria-label="OpenADMET-PhysNet on GitHub"
            >
              <GitHubIcon />
            </a>
          </div>
        </div>
      </header>

      <main id="top">
        {/* Editorial Hero Section */}
        <section className="hero-section">
          <div className="container">
            <div className="hero-grid">
              <div className="hero-copy-col">
                <p className="hero-eyebrow mono">OPEN-SOURCE DRUG SAFETY &amp; ADMET BIOPHYSICS</p>
                <h1 className="hero-title">Catch drug safety risks before wet-lab tests</h1>
                <p className="hero-subtitle">
                  <span className="desktop-only-inline">
                    Drug-AI models often score high on paper yet miss real liver and heart risks. Hidden train-test
                    molecule copies and missing inactive drugs skew public tests. OpenADMET-PhysNet cleans both flaws,
                    then fuses 3D physics, quantum math, and 6 human protein docks across 29 tests and 48,261 drugs.
                  </span>
                  <span className="mobile-only-inline">
                    Fixes 143 hidden drug leaks and biased CYP screens, then fuses 3D physics, quantum math, and protein
                    docking across 29 tests and 48,261 drugs.
                  </span>
                </p>

                <div className="hero-actions desktop-only-flex">
                  <a
                    href="#benchmarks"
                    className="primary-btn"
                    onClick={() => setActiveNav('benchmarks')}
                  >
                    Explore 29 endpoints ↓
                  </a>
                  <a href={CONCEPT_DOI_URL} target="_blank" rel="noreferrer" className="paper-link">
                    Read paper (Zenodo) ↗
                  </a>
                  <a href={RELEASE_URL} target="_blank" rel="noreferrer" className="paper-link mono">
                    v0.1.0-tdc-5seed ↗
                  </a>
                </div>
              </div>

              <div className="hero-visual-col">
                <div className="hero-diagram-frame">
                  <div className="desktop-only-block">
                    <HeroAdmetSvgDesktop />
                  </div>
                  <div className="mobile-only-block">
                    <HeroAdmetSvgMobile />
                  </div>
                </div>

                <div className="hero-why-row">
                  <InfoTooltip
                    align="right"
                    ariaLabel="Why does early drug safety screening matter?"
                    triggerText="Why does early ADMET screening matter?"
                    content="In Hwang et al. (JAMA Internal Medicine, 2016), 57% of late trial failures came from weak efficacy and 17% came from safety risks. Early checks flag drugs that block liver CYP450 enzymes, clog the hERG heart channel, hurt the liver (DILI), or clear too fast."
                  />
                </div>

                <a
                  href="#benchmarks"
                  className="primary-btn mobile-hero-cta mobile-only-block"
                  onClick={() => setActiveNav('benchmarks')}
                >
                  Explore 29 endpoints ↓
                </a>
              </div>
            </div>

            {/* Crisp Architectural 4-Metric Strip with Viewport-Clamped InfoTooltips */}
            <div className="hero-metric-strip" aria-label="Headline audited metrics">
              <div className="metric-strip-cell">
                <div className="metric-cell-top">
                  <span className="metric-cell-val mono pine-val">−32.6% CYP Error</span>
                  <InfoTooltip
                    align="left"
                    ariaLabel="Details on minus 32.6 percent CYP error drop"
                    content="On OpenADMET CYP Direct Inhibition (n = 750), a Hill curve fitted on the 49.5 µM training screen (0 test overlap) cuts Macro MAE from 0.9890 to 0.6661 (−32.6%). Fold-local Hill+SVD hits 0.6655, and MA-ST-RAE drops from 0.8167 to 0.5665 (−30.6%)."
                  />
                </div>
                <span className="metric-cell-sub">Macro MAE 0.9890 → 0.6661 (Hill curve)</span>
              </div>

              <div className="metric-strip-cell">
                <div className="metric-cell-top">
                  <span className="metric-cell-val mono pine-val">28/29 Endpoints Won</span>
                  <InfoTooltip
                    align="center"
                    ariaLabel="Details on 28 of 29 curated endpoint wins"
                    content="Across 17 clean suites (29 tests, 5,000-bootstrap): PhysNet beats Morgan LGBM on 28/29 (18/29 Holm-116) and CheMeleon D-MPNN on 28/29 (12/29 Holm-116). It also beats MapLight GBDT on 27/29 (9/29 Holm-116) and Pure MLP on 23/29 (11/29 Holm-116)."
                  />
                </div>
                <span className="metric-cell-sub">17 clean suites · 48,261 unique drugs</span>
              </div>

              <div className="metric-strip-cell">
                <div className="metric-cell-top">
                  <span className="metric-cell-val mono cobalt-val">10/10 TDC 5-Seed</span>
                  <InfoTooltip
                    align="center"
                    ariaLabel="Details on official 5-seed PyTDC benchmark"
                    content="Kept separate from clean 5-fold CV runs. Across 10 selected tasks out of 22 official unmodified PyTDC splits, PhysNet beats matched 5-seed MapLight GBDT on 10/10 tasks. On Clearance_Microsome_AZ (0.623 ± 0.013), we trail MapLight+GNN (0.630) and claim no lead."
                  />
                </div>
                <span className="metric-cell-sub">Official unmodified PyTDC (10/22 tasks)</span>
              </div>

              <div className="metric-strip-cell">
                <div className="metric-cell-top">
                  <span className="metric-cell-val mono risk-val">143 Hidden Leaks Cut</span>
                  <InfoTooltip
                    align="right"
                    ariaLabel="Details on 143 removed hidden train leaks"
                    content="Our 3-stage check cuts 143 leaking train rows across 7 TDC splits: 12 exact SMILES, 64 bond/stereo copies, and 67 InChIKey-14 tautomer or charge forms (59 global keys; 0/67 heavy-atom mismatches). Official test splits stay 100% untouched."
                  />
                </div>
                <span className="metric-cell-sub">67 tautomer/charge disguises · 0 test edits</span>
              </div>
            </div>
          </div>
        </section>

        {/* Interactive Module 1: 3-Stage Chemical Leak & Tautomer Inspector */}
        <LeakAuditSection />

        {/* Interactive Module 2: Hill Primary-Screen Calibration Workbench */}
        <HillWorkbenchSection />

        {/* Interactive Module 3: Full Benchmark Explorer (3 Clean Tabs, ZERO Conflation) */}
        <BenchmarkExplorerSection />

        {/* Quickstart, Replay, Drawers & Footer */}
        <QuickstartAndFooter />
      </main>
    </div>
  );
}

export default App;
