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
import { ProjectSwitcher } from './components/ProjectSwitcher.tsx';
import { QuickstartAndFooter } from './components/QuickstartAndFooter.tsx';
import { VideoExplainer } from './components/VideoExplainer.tsx';
import {
  CONCEPT_DOI_URL,
  GITHUB_URL,
  PYPI_URL,
  RESEARCH_HUB_URL,
} from './data/types.ts';

type ActiveNav = 'leak-audit' | 'hill-workbench' | 'benchmarks' | 'quickstart';

export function App() {
  const [activeNav, setActiveNav] = useState<ActiveNav>('leak-audit');

  return (
    <div className="page-shell">
      <header className="site-header">
        <div className="container header-inner">
          <div className="header-left">
            <a href={RESEARCH_HUB_URL} className="header-hub-link">
              <span aria-hidden="true">←</span>
              <span>All Research</span>
            </a>
            <span className="header-left-sep" aria-hidden="true" />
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
                Duplicates
              </a>
              <a
                href="#hill-workbench"
                className={`nav-link${activeNav === 'hill-workbench' ? ' active' : ''}`}
                onClick={() => setActiveNav('hill-workbench')}
              >
                Dose Curve
              </a>
              <a
                href="#benchmarks"
                className={`nav-link${activeNav === 'benchmarks' ? ' active' : ''}`}
                onClick={() => setActiveNav('benchmarks')}
              >
                Tests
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
            <ProjectSwitcher currentId="openadmet" />
            <span className="header-sep" aria-hidden="true" />
            <a href={CONCEPT_DOI_URL} target="_blank" rel="noreferrer" className="header-ext">
              <span>Paper</span>
            </a>
            <a href={PYPI_URL} target="_blank" rel="noreferrer" className="header-ext">
              <span>PyPI</span>
            </a>
            <a href={GITHUB_URL} target="_blank" rel="noreferrer" className="header-ext github-ext">
              <GitHubIcon />
              <span>GitHub</span>
            </a>
          </div>

          <div className="mobile-header-links">
            <a href={RESEARCH_HUB_URL} className="mobile-hub-link" aria-label="All Research Hub">
              ← Hub
            </a>
            <ProjectSwitcher currentId="openadmet" compact />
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
        <section className="hero-section">
          <div className="container">
            <div className="hero-grid">
              <div className="hero-copy-col">
                <h1 className="hero-title">
                  Spot unsafe drugs before lab tests{' '}
                  <InfoTooltip
                    align="left"
                    ariaLabel="How OpenADMET-PhysNet models drug safety"
                    title="How OpenADMET-PhysNet works"
                    content="Before a new medicine reaches patients, scientists check whether it blocks liver enzymes, harms heart rhythms, or clears too fast. OpenADMET-PhysNet cleans hidden duplicate molecules out of training data, estimates missing weak blockers with a dose curve, and models how each 3D molecule fits into human protein pockets."
                  />
                </h1>
                <p className="hero-subtitle">
                  Cleans hidden duplicate molecules, restores missing weak blockers with a dose curve, and models 3D fit
                  inside human liver and heart proteins.
                </p>

                <div className="hero-actions desktop-only-flex">
                  <a
                    href="#benchmarks"
                    className="primary-btn"
                    onClick={() => setActiveNav('benchmarks')}
                  >
                    Explore tests ↓
                  </a>
                  <a href={CONCEPT_DOI_URL} target="_blank" rel="noreferrer" className="paper-link">
                    Paper ↗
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
                  Explore tests ↓
                </a>
              </div>
            </div>
          </div>
        </section>

        <VideoExplainer
          slug="openadmet_drug_safety"
          title="Why Changing One Atom Can Flip a Safe Drug Into a Toxin"
          duration="2:51"
          version="1e992ec9"
        />

        <LeakAuditSection />

        <HillWorkbenchSection />

        <BenchmarkExplorerSection />

        <QuickstartAndFooter />
      </main>
    </div>
  );
}

export default App;
