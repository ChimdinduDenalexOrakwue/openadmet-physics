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
                Hidden Copies
              </a>
              <a
                href="#hill-workbench"
                className={`nav-link${activeNav === 'hill-workbench' ? ' active' : ''}`}
                onClick={() => setActiveNav('hill-workbench')}
              >
                Safe Drugs Curve
              </a>
              <a
                href="#benchmarks"
                className={`nav-link${activeNav === 'benchmarks' ? ' active' : ''}`}
                onClick={() => setActiveNav('benchmarks')}
              >
                Lab Tests
              </a>
              <a
                href="#quickstart"
                className={`nav-link${activeNav === 'quickstart' ? ' active' : ''}`}
                onClick={() => setActiveNav('quickstart')}
              >
                Run It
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
              Lab Tests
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
                <p className="hero-eyebrow mono">OPEN-SOURCE DRUG SAFETY AI</p>
                <h1 className="hero-title">Spot unsafe drugs before lab tests</h1>
                <p className="hero-subtitle">
                  <span className="desktop-only-inline">
                    Standard drug AI often fails in real labs. Hidden copies sneak into tests, and safe drugs go missing
                    from training sets. We fix both flaws, then add 3D shape and human protein physics across 29 safety
                    tests.
                  </span>
                  <span className="mobile-only-inline">
                    Removes 143 hidden duplicate drugs, adds missing safe drugs back, and uses 3D physics across 29
                    safety tests.
                  </span>
                </p>

                <div className="hero-actions desktop-only-flex">
                  <a
                    href="#benchmarks"
                    className="primary-btn"
                    onClick={() => setActiveNav('benchmarks')}
                  >
                    See all 29 lab tests ↓
                  </a>
                  <a href={CONCEPT_DOI_URL} target="_blank" rel="noreferrer" className="paper-link">
                    Read paper ↗
                  </a>
                  <a href={RELEASE_URL} target="_blank" rel="noreferrer" className="paper-link mono">
                    v0.1.0 data ↗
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
                    ariaLabel="Why check drug safety early?"
                    triggerText="Why check drug safety early?"
                    content="In Hwang et al. (JAMA Internal Medicine, 2016), 57% of late trial failures came from weak efficacy and 17% came from safety risks. Early checks spot drugs that block liver CYP450 enzymes, disturb heart rhythm (hERG), injure the liver (DILI), or clear too fast."
                  />
                </div>

                <a
                  href="#benchmarks"
                  className="primary-btn mobile-hero-cta mobile-only-block"
                  onClick={() => setActiveNav('benchmarks')}
                >
                  See all 29 lab tests ↓
                </a>
              </div>
            </div>

            {/* Crisp 4-Metric KPI Bar with Rich Technical Tooltips */}
            <div className="hero-metric-strip" aria-label="Headline audited metrics">
              <div className="metric-strip-cell">
                <div className="metric-cell-top">
                  <span className="metric-cell-val mono pine-val">−32.6% Liver Enzyme Error</span>
                  <InfoTooltip
                    align="left"
                    ariaLabel="Technical details on minus 32.6 percent liver enzyme error"
                    content="On OpenADMET CYP Direct Inhibition (n = 750), a 3-parameter Hill curve fitted on the 49.5 µM training screen (0 test overlap) cuts Macro MAE from 0.9890 to 0.6661 (−32.6%). Strictly fold-local Hill+SVD hits 0.6655, and MA-ST-RAE drops from 0.8167 to 0.5665 (−30.6%)."
                  />
                </div>
                <span className="metric-cell-sub">Error drops 0.989 → 0.666 with safe-drug curve</span>
              </div>

              <div className="metric-strip-cell">
                <div className="metric-cell-top">
                  <span className="metric-cell-val mono pine-val">28 of 29 Lab Tests Won</span>
                  <InfoTooltip
                    align="center"
                    ariaLabel="Technical details on 28 of 29 lab tests won"
                    content="Across 17 clean suites (29 endpoints, 5,000-bootstrap): PhysNet beats Morgan LightGBM on 28/29 (18/29 Holm-116) and CheMeleon D-MPNN on 28/29 (12/29 Holm-116). It also beats MapLight GBDT on 27/29 (9/29 Holm-116) and Multi-FM ResMLP on 23/29 (11/29 Holm-116)."
                  />
                </div>
                <span className="metric-cell-sub">48,261 unique drugs across 17 public sets</span>
              </div>

              <div className="metric-strip-cell">
                <div className="metric-cell-top">
                  <span className="metric-cell-val mono cobalt-val">10 of 10 Public Leaderboard</span>
                  <InfoTooltip
                    align="center"
                    ariaLabel="Technical details on 10 of 10 public leaderboard tasks"
                    content="Kept separate from clean 5-fold CV runs. Across 10 selected tasks out of 22 official unmodified PyTDC admet_group splits (5 seeds each), PhysNet beats matched 5-seed MapLight GBDT on 10/10 tasks. On Clearance_Microsome_AZ (0.623 ± 0.013), we trail MapLight+GNN (0.630) and claim no lead."
                  />
                </div>
                <span className="metric-cell-sub">Exact unmodified TDC splits · 5 runs each</span>
              </div>

              <div className="metric-strip-cell">
                <div className="metric-cell-top">
                  <span className="metric-cell-val mono risk-val">143 Hidden Copies Removed</span>
                  <InfoTooltip
                    align="right"
                    ariaLabel="Technical details on 143 hidden duplicate drugs removed"
                    content="Removes 143 leaking train rows across 7 TDC splits: 12 exact canonical SMILES, 64 3D/salt/charge connectivity copies, and 67 InChIKey-14 shifted-hydrogen or charge disguises across 6 splits (59 global unique keys; 0/67 heavy-atom mismatches). Official test splits stay 100% untouched."
                  />
                </div>
                <span className="metric-cell-sub">67 shifted-H disguises (6 tests) · 0 test edits</span>
              </div>
            </div>
          </div>
        </section>

        {/* Section 1: Catching hidden duplicate drugs */}
        <LeakAuditSection />

        {/* Section 2: Adding missing safe drugs back into training */}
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
