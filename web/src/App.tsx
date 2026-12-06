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
                Leaks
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
                Run
              </a>
            </nav>
          </div>

          <div className="header-right">
            <a href={RESEARCH_HUB_URL} target="_blank" rel="noreferrer" className="header-ext muted-ext">
              <span>Hub</span>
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
                <h1 className="hero-title">Clean-split drug safety with 3D physics</h1>
                <p className="hero-subtitle">
                  <span className="desktop-only-inline">
                    Removes 143 train–test molecule leaks, calibrates primary-screen weak blockers via Hill isotherms,
                    and adds 3D protein docking across 29 ADMET endpoints.
                  </span>
                  <span className="mobile-only-inline">
                    Removes 143 split leaks, calibrates weak blockers via Hill curves, and docks 6 human proteins across
                    29 endpoints.
                  </span>
                </p>

                <div className="hero-actions desktop-only-flex">
                  <a
                    href="#benchmarks"
                    className="primary-btn"
                    onClick={() => setActiveNav('benchmarks')}
                  >
                    Benchmarks ↓
                  </a>
                  <a href={CONCEPT_DOI_URL} target="_blank" rel="noreferrer" className="paper-link">
                    Paper ↗
                  </a>
                  <a href={RELEASE_URL} target="_blank" rel="noreferrer" className="paper-link mono">
                    v0.1.0 ↗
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

                <a
                  href="#benchmarks"
                  className="primary-btn mobile-hero-cta mobile-only-block"
                  onClick={() => setActiveNav('benchmarks')}
                >
                  Benchmarks ↓
                </a>
              </div>
            </div>

            {/* Crisp 4-Metric KPI Bar with Rich Technical Tooltips */}
            <div className="hero-metric-strip" aria-label="Headline audited metrics">
              <div className="metric-strip-cell">
                <div className="metric-cell-top">
                  <span className="metric-cell-val mono pine-val">−32.6% CYP MAE</span>
                  <InfoTooltip
                    align="left"
                    ariaLabel="Technical details on minus 32.6 percent CYP MAE"
                    content="On OpenADMET CYP Direct Inhibition (n = 750), a 3-parameter Hill curve fitted on the 49.5 µM training screen (0 test overlap) cuts Macro MAE from 0.9890 to 0.6661 (−32.6%). Strictly fold-local Hill+SVD hits 0.6655, and MA-ST-RAE drops from 0.8167 to 0.5665 (−30.6%)."
                  />
                </div>
                <span className="metric-cell-sub mono">0.989 → 0.666</span>
              </div>

              <div className="metric-strip-cell">
                <div className="metric-cell-top">
                  <span className="metric-cell-val mono pine-val">28 / 29 endpoints</span>
                  <InfoTooltip
                    align="center"
                    ariaLabel="Technical details on 28 of 29 endpoints won"
                    content="Across 17 clean suites (29 endpoints, 5,000-bootstrap): PhysNet beats Morgan LightGBM on 28/29 (18/29 Holm-116) and CheMeleon D-MPNN on 28/29 (12/29 Holm-116). It also beats MapLight GBDT on 27/29 (9/29 Holm-116) and Multi-FM ResMLP on 23/29 (11/29 Holm-116)."
                  />
                </div>
                <span className="metric-cell-sub">48,261 molecules · 17 suites</span>
              </div>

              <div className="metric-strip-cell">
                <div className="metric-cell-top">
                  <span className="metric-cell-val mono cobalt-val">10 / 10 PyTDC</span>
                  <InfoTooltip
                    align="center"
                    ariaLabel="Technical details on 10 of 10 PyTDC tasks"
                    content="Kept separate from clean 5-fold CV runs. Across 10 selected tasks out of 22 official unmodified PyTDC admet_group splits (5 seeds each), PhysNet beats matched 5-seed MapLight GBDT on 10/10 tasks. On Clearance_Microsome_AZ (0.623 ± 0.013), PhysNet trails published MapLight+GNN (0.630)."
                  />
                </div>
                <span className="metric-cell-sub">Unmodified 5-seed splits</span>
              </div>

              <div className="metric-strip-cell">
                <div className="metric-cell-top">
                  <span className="metric-cell-val mono risk-val">143 train leaks</span>
                  <InfoTooltip
                    align="right"
                    ariaLabel="Technical details on 143 train leaks removed"
                    content="Removes 143 leaking train rows across 7 TDC splits: 12 exact canonical SMILES, 64 3D/salt/charge connectivity copies, and 67 InChIKey-14 shifted-hydrogen or charge disguises across 6 splits (59 global unique keys; 0/67 heavy-atom mismatches). Official test splits stay 100% untouched."
                  />
                </div>
                <span className="metric-cell-sub">67 Stage-3 (6 splits) · 0 test edits</span>
              </div>
            </div>
          </div>
        </section>

        {/* Section 1: Catching hidden duplicate drugs */}
        <LeakAuditSection />

        {/* Section 2: Adding weak blockers back into training */}
        <HillWorkbenchSection />

        {/* Section 3: How well it predicts real lab safety tests */}
        <BenchmarkExplorerSection />

        {/* Quickstart, Replay, Drawers & Footer */}
        <QuickstartAndFooter />
      </main>
    </div>
  );
}

export default App;
