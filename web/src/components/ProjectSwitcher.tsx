import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

export type ProjectId =
  | 'hub'
  | 'efficient-learning'
  | 'thermoab'
  | 'thermorna'
  | 'thermoidp'
  | 'openadmet'
  | 'bbb'
  | 'huntington'
  | 'qldpc'
  | 'electrolytes'
  | 'kernels'
  | 'combinatorics'
  | 'lefttosolve'
  | 'history-scripts';

export type ExplorerId = Exclude<ProjectId, 'hub' | 'history-scripts'>;

export interface ProjectEntry {
  id: ProjectId;
  title: string;
  url: string;
  subtitle: string;
}

export interface ProjectGroup {
  label: string;
  items: readonly ProjectEntry[];
}

export const SUITE_HUB_URL = 'https://denalex-computational-science.pages.dev/';

export const PROJECT_GROUPS: readonly ProjectGroup[] = [
  {
    label: 'Overall Hub',
    items: [
      {
        id: 'hub',
        title: 'All Research Hub',
        url: SUITE_HUB_URL,
        subtitle: 'All 12 tools, papers & videos',
      },
    ],
  },
  {
    label: 'Efficient AI',
    items: [
      {
        id: 'efficient-learning',
        title: 'Efficient Learning Lab',
        url: 'https://denalex-efficient-learning.pages.dev',
        subtitle: '5 faster, smaller AI papers',
      },
    ],
  },
  {
    label: 'Proteins & RNA',
    items: [
      {
        id: 'thermoab',
        title: 'ThermoAb',
        url: 'https://thermoab.dev',
        subtitle: 'Antibody stability and clumping physics',
      },
      {
        id: 'thermorna',
        title: 'ThermoRNA',
        url: 'https://thermorna.com',
        subtitle: 'RNA folding and loop protection',
      },
      {
        id: 'thermoidp',
        title: 'ThermoIDP',
        url: 'https://thermoidp.com',
        subtitle: 'Flexible proteins, droplets & tangles',
      },
    ],
  },
  {
    label: 'Drug Safety & Brain',
    items: [
      {
        id: 'openadmet',
        title: 'OpenADMET',
        url: 'https://openadmet-physics.pages.dev',
        subtitle: 'Drug safety and liver tests',
      },
      {
        id: 'bbb',
        title: 'Blood-Brain Barrier',
        url: 'https://bbb-kpuu.pages.dev',
        subtitle: 'How medicines enter brain tissue',
      },
      {
        id: 'huntington',
        title: "Huntington's DNA Kinetics",
        url: 'https://huntington-kinetics.pages.dev',
        subtitle: 'DNA repeat growth & proofs',
      },
    ],
  },
  {
    label: 'Quantum, Materials & Hardware',
    items: [
      {
        id: 'qldpc',
        title: 'Quantum Error Codes',
        url: 'https://qldpc-codes.pages.dev',
        subtitle: 'Two-layer quantum bit protection',
      },
      {
        id: 'electrolytes',
        title: 'Solid Battery Crystals',
        url: 'https://solid-electrolytes.pages.dev',
        subtitle: '305 sulfur-free lithium crystals',
      },
      {
        id: 'kernels',
        title: 'GPU Serving Kernels',
        url: 'https://exact-decode-kernels.pages.dev',
        subtitle: 'Memory-speed AI chip kernels',
      },
    ],
  },
  {
    label: 'Math & History',
    items: [
      {
        id: 'combinatorics',
        title: 'DNA Storage Bounds',
        url: 'https://combinatorial-certificates.pages.dev',
        subtitle: 'Proved limits for DNA storage',
      },
      {
        id: 'lefttosolve',
        title: 'LeftToSolve Math Proofs',
        url: 'https://open-math-agents.pages.dev',
        subtitle: '16 machine-checked Lean 4 proofs',
      },
      {
        id: 'history-scripts',
        title: 'History & Ancient Scripts',
        url: 'https://denalex-computational-science.pages.dev/#history-scripts',
        subtitle: '1520 cipher, khipus & Linear A',
      },
    ],
  },
] as const;

export const EXPLORER_LOOP: readonly ProjectEntry[] = [
  PROJECT_GROUPS[1].items[0],
  PROJECT_GROUPS[2].items[0],
  PROJECT_GROUPS[2].items[1],
  PROJECT_GROUPS[2].items[2],
  PROJECT_GROUPS[3].items[0],
  PROJECT_GROUPS[3].items[1],
  PROJECT_GROUPS[3].items[2],
  PROJECT_GROUPS[4].items[0],
  PROJECT_GROUPS[4].items[1],
  PROJECT_GROUPS[4].items[2],
  PROJECT_GROUPS[5].items[0],
  PROJECT_GROUPS[5].items[1],
];

export function getAdjacentExplorers(currentId: ExplorerId): {
  prev: ProjectEntry;
  next: ProjectEntry;
} {
  const idx = EXPLORER_LOOP.findIndex((entry) => entry.id === currentId);
  const safeIdx = idx >= 0 ? idx : 0;
  const n = EXPLORER_LOOP.length;
  return {
    prev: EXPLORER_LOOP[(safeIdx - 1 + n) % n],
    next: EXPLORER_LOOP[(safeIdx + 1) % n],
  };
}

interface ProjectSwitcherProps {
  currentId: ProjectId;
  compact?: boolean;
}

export function ProjectSwitcher({ currentId, compact = false }: ProjectSwitcherProps) {
  const [open, setOpen] = useState(false);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const menuId = useId();

  useLayoutEffect(() => {
    if (!open) return;

    const positionPanel = () => {
      const trigger = triggerRef.current;
      const panel = panelRef.current;
      if (!trigger || !panel) return;

      const rect = trigger.getBoundingClientRect();
      const vw = Math.min(window.innerWidth, document.documentElement.clientWidth || window.innerWidth);
      const vh = Math.min(window.innerHeight, document.documentElement.clientHeight || window.innerHeight);

      const panelWidth = Math.min(vw >= 640 ? 520 : 340, vw - 24);
      const left = Math.max(12, Math.min(rect.right - panelWidth, vw - panelWidth - 12));
      const top = rect.bottom + 8;
      const maxHeight = Math.max(180, Math.min(540, vh - top - 16));

      panel.style.width = `${Math.round(panelWidth)}px`;
      panel.style.left = `${Math.round(left)}px`;
      panel.style.top = `${Math.round(top)}px`;
      panel.style.maxHeight = `${Math.round(maxHeight)}px`;
    };

    positionPanel();
    window.addEventListener('scroll', positionPanel, { passive: true });
    return () => {
      window.removeEventListener('scroll', positionPanel);
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;

    const handlePointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (triggerRef.current?.contains(target) || panelRef.current?.contains(target)) {
        return;
      }
      setOpen(false);
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };

    const handleResize = () => {
      setOpen(false);
    };

    document.addEventListener('pointerdown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    window.addEventListener('resize', handleResize);
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('resize', handleResize);
    };
  }, [open]);

  const menuPortal =
    open && typeof document !== 'undefined'
      ? createPortal(
          <div
            ref={panelRef}
            id={menuId}
            className="project-switcher-panel"
            role="menu"
            aria-label="Research projects"
          >
            <div className="project-switcher-grid">
              {PROJECT_GROUPS.map((group) => (
                <div key={group.label} className="project-switcher-group">
                  <div className="project-switcher-group-label mono">{group.label}</div>
                  <div className="project-switcher-list">
                    {group.items.map((item) => {
                      const isCurrent = item.id === currentId;
                      return (
                        <a
                          key={item.id}
                          href={item.url}
                          role="menuitem"
                          aria-current={isCurrent ? 'page' : undefined}
                          className={`project-switcher-item${isCurrent ? ' is-current' : ''}`}
                          onClick={() => setOpen(false)}
                        >
                          <span className="project-switcher-item-top">
                            <span className="project-switcher-item-title">{item.title}</span>
                            {isCurrent && <span className="project-switcher-badge mono">Current</span>}
                          </span>
                          <span className="project-switcher-item-sub">{item.subtitle}</span>
                        </a>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>,
          document.body
        )
      : null;

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        className={`project-switcher-trigger${compact ? ' is-compact' : ''}`}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        onClick={() => setOpen((prev) => !prev)}
      >
        <span>Projects</span>
        <svg
          className={`project-switcher-chevron${open ? ' is-open' : ''}`}
          width="11"
          height="11"
          viewBox="0 0 12 12"
          fill="none"
          aria-hidden="true"
        >
          <path
            d="M2.5 4.25L6 7.75L9.5 4.25"
            stroke="currentColor"
            strokeWidth="1.4"
            strokeLinecap="square"
          />
        </svg>
      </button>
      {menuPortal}
    </>
  );
}

export function FooterSuiteNav({ currentId }: { currentId: ExplorerId }) {
  const { prev, next } = getAdjacentExplorers(currentId);

  return (
    <nav className="footer-suite-nav" aria-label="Research suite navigation">
      <a href={prev.url} className="footer-suite-link footer-suite-prev">
        <span className="footer-suite-kicker mono">
          <span aria-hidden="true">←</span> Prev project
        </span>
        <span className="footer-suite-title">{prev.title}</span>
      </a>

      <a href={SUITE_HUB_URL} className="footer-suite-hub">
        <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <rect x="2" y="2" width="5" height="5" stroke="currentColor" strokeWidth="1.25" />
          <rect x="9" y="2" width="5" height="5" stroke="currentColor" strokeWidth="1.25" />
          <rect x="2" y="9" width="5" height="5" stroke="currentColor" strokeWidth="1.25" />
          <rect x="9" y="9" width="5" height="5" stroke="currentColor" strokeWidth="1.25" />
        </svg>
        <span>All Research Hub</span>
      </a>

      <a href={next.url} className="footer-suite-link footer-suite-next">
        <span className="footer-suite-kicker mono">
          Next project <span aria-hidden="true">→</span>
        </span>
        <span className="footer-suite-title">{next.title}</span>
      </a>
    </nav>
  );
}
