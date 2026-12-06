export function OpenADMETEmblem() {
  return (
    <svg
      className="brand-emblem"
      width="25"
      height="25"
      viewBox="0 0 44 44"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <polygon
        points="22,4 37,12.5 37,31.5 22,40 7,31.5 7,12.5"
        stroke="#14181F"
        strokeWidth="1.85"
        strokeLinejoin="miter"
        fill="none"
      />
      <polygon
        points="22,10.5 31.5,16 31.5,28 22,33.5 12.5,28 12.5,16"
        stroke="#16735B"
        strokeWidth="1.4"
        strokeDasharray="2.4 2"
        fill="none"
      />
      <line x1="22" y1="4" x2="22" y2="15" stroke="#C84B31" strokeWidth="1.8" />
      <rect x="19" y="19" width="6" height="6" fill="#2457C5" />
      <rect x="20.4" y="2.4" width="3.2" height="3.2" fill="#C84B31" />
      <rect x="35.4" y="10.9" width="3.2" height="3.2" fill="#14181F" />
      <rect x="35.4" y="29.9" width="3.2" height="3.2" fill="#16735B" />
      <rect x="5.4" y="29.9" width="3.2" height="3.2" fill="#14181F" />
    </svg>
  );
}

export function GitHubIcon() {
  return (
    <svg width="14.5" height="14.5" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 1.5C6.2 1.5 1.5 6.2 1.5 12c0 4.64 3.01 8.57 7.18 9.96.52.1.72-.23.72-.5 0-.25-.01-1.08-.01-1.96-2.92.64-3.54-1.24-3.54-1.24-.48-1.21-1.17-1.53-1.17-1.53-.96-.65.07-.64.07-.64 1.06.08 1.62 1.09 1.62 1.09.94 1.61 2.47 1.15 3.07.88.09-.68.37-1.15.67-1.41-2.33-.27-4.78-1.17-4.78-5.19 0-1.15.41-2.08 1.08-2.82-.11-.26-.47-1.34.1-2.79 0 0 .88-.28 2.89 1.08a10.05 10.05 0 0 1 5.26 0c2-1.36 2.88-1.08 2.88-1.08.58 1.45.22 2.53.11 2.79.67.74 1.08 1.67 1.08 2.82 0 4.03-2.46 4.92-4.8 5.18.38.33.72.97.72 1.96 0 1.42-.01 2.56-.01 2.91 0 .28.19.61.73.5A10.51 10.51 0 0 0 22.5 12c0-5.8-4.7-10.5-10.5-10.5Z" />
    </svg>
  );
}

export function InfoIcon() {
  return (
    <svg className="info-svg" width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <circle cx="8" cy="8" r="6.5" stroke="currentColor" strokeWidth="1.35" />
      <line x1="8" y1="7.2" x2="8" y2="11.2" stroke="currentColor" strokeWidth="1.35" strokeLinecap="round" />
      <circle cx="8" cy="4.8" r="0.65" fill="currentColor" />
    </svg>
  );
}

export function ClipboardIcon() {
  return (
    <svg width="13.5" height="13.5" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="5.2" y="5.2" width="8.3" height="8.3" rx="1.2" stroke="currentColor" strokeWidth="1.3" />
      <path
        d="M10.8 5.2V3.6C10.8 2.94 10.26 2.4 9.6 2.4H3.6C2.94 2.4 2.4 2.94 2.4 3.6V9.6C2.4 10.26 2.94 10.8 3.6 10.8H5.2"
        stroke="currentColor"
        strokeWidth="1.3"
      />
    </svg>
  );
}

export function CheckIcon() {
  return (
    <svg width="13.5" height="13.5" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path d="M3.2 8.4L6.4 11.6L12.8 4.8" stroke="#81C9A8" strokeWidth="1.6" strokeLinecap="square" />
    </svg>
  );
}

export function DocIcon({ color = 'currentColor' }: { color?: string }) {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="2.5" y="1.75" width="11" height="12.5" rx="1" stroke={color} strokeWidth="1.2" />
      <line x1="5" y1="5.5" x2="11" y2="5.5" stroke={color} strokeWidth="1.2" />
      <line x1="5" y1="8.2" x2="11" y2="8.2" stroke={color} strokeWidth="1.2" />
      <line x1="5" y1="10.9" x2="9" y2="10.9" stroke={color} strokeWidth="1.2" />
    </svg>
  );
}

export function GridIcon({ color = 'currentColor' }: { color?: string }) {
  return (
    <svg width="13.5" height="13.5" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="2" y="2" width="5" height="5" stroke={color} strokeWidth="1.2" />
      <rect x="9" y="2" width="5" height="5" stroke={color} strokeWidth="1.2" />
      <rect x="2" y="9" width="5" height="5" stroke={color} strokeWidth="1.2" />
      <rect x="9" y="9" width="5" height="5" stroke={color} strokeWidth="1.2" />
    </svg>
  );
}

export function BookIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path
        d="M2 3.2C3.8 2.6 6 2.8 8 4C10 2.8 12.2 2.6 14 3.2V12.8C12.2 12.2 10 12.4 8 13.5C6 12.4 3.8 12.2 2 12.8V3.2Z"
        stroke="#646E7D"
        strokeWidth="1.2"
      />
      <line x1="8" y1="4" x2="8" y2="13.5" stroke="#646E7D" strokeWidth="1.2" />
    </svg>
  );
}

export function SearchIcon() {
  return (
    <svg width="13.5" height="13.5" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <circle cx="7.2" cy="7.2" r="4.8" stroke="currentColor" strokeWidth="1.35" />
      <line x1="10.8" y1="10.8" x2="14" y2="14" stroke="currentColor" strokeWidth="1.45" strokeLinecap="square" />
    </svg>
  );
}

export function HeroAdmetSvgDesktop() {
  return (
    <svg
      viewBox="0 0 628 228"
      width="100%"
      style={{ display: 'block' }}
      role="img"
      aria-label="Schematic comparing raw splits with 143 leaks and DRC-only CYP MAE 0.989 against OpenADMET-PhysNet with 0 test edits, Hill calibration, and CYP MAE 0.666"
    >
      {/* Left Panel: Raw Splits */}
      <rect x="0.5" y="0.5" width="306" height="227" rx="3" fill="#FAF0ED" stroke="#E9CFC7" />
      <text x="16" y="24" fill="#A63923" fontSize="11.5" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Raw splits
      </text>

      {/* Panel 1a: Tautomer leak */}
      <rect x="16" y="36" width="274" height="68" rx="2" fill="#FFFFFF" stroke="#E6C7BE" strokeWidth="1.1" />
      <polygon points="44,58 55,64.5 55,77.5 44,84 33,77.5 33,64.5" fill="#FAF0ED" stroke="#C84B31" strokeWidth="1.25" />
      <text x="44" y="74" textAnchor="middle" fill="#A63923" fontSize="7.4" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        O–H
      </text>
      <text x="44" y="95" textAnchor="middle" fill="#646E7D" fontSize="7.2" fontFamily="IBM Plex Sans, sans-serif">
        Train
      </text>
      <path d="M60 69 Q75 56 90 69" fill="none" stroke="#C84B31" strokeWidth="1.3" strokeDasharray="2.5 2" />
      <polygon points="106,58 117,64.5 117,77.5 106,84 95,77.5 95,64.5" fill="#EEF3FC" stroke="#2457C5" strokeWidth="1.25" />
      <text x="106" y="74" textAnchor="middle" fill="#2457C5" fontSize="7.4" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        N–H
      </text>
      <text x="106" y="95" textAnchor="middle" fill="#646E7D" fontSize="7.2" fontFamily="IBM Plex Sans, sans-serif">
        Test
      </text>
      <rect x="134" y="52" width="144" height="36" rx="2" fill="#FAF0ED" stroke="#E9CFC7" />
      <text x="206" y="68" textAnchor="middle" fill="#A63923" fontSize="9.2" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        143 leaks
      </text>
      <text x="206" y="81" textAnchor="middle" fill="#646E7D" fontSize="7.8" fontFamily="IBM Plex Sans, sans-serif">
        67 shifted-H
      </text>

      {/* Panel 1b: Active-only DRC bias */}
      <rect x="16" y="118" width="274" height="68" rx="2" fill="#FFFFFF" stroke="#E6C7BE" strokeWidth="1.1" />
      <line x1="28" y1="168" x2="154" y2="168" stroke="#C7C4B8" strokeWidth="1" />
      <rect x="32" y="142" width="14" height="26" fill="#ECEAE2" stroke="#C7C4B8" strokeDasharray="2 1.5" />
      <rect x="50" y="150" width="14" height="18" fill="#ECEAE2" stroke="#C7C4B8" strokeDasharray="2 1.5" />
      <rect x="68" y="158" width="14" height="10" fill="#ECEAE2" stroke="#C7C4B8" strokeDasharray="2 1.5" />
      <rect x="94" y="152" width="14" height="16" fill="#C84B31" fillOpacity="0.85" />
      <rect x="112" y="138" width="14" height="30" fill="#C84B31" />
      <rect x="130" y="147" width="14" height="21" fill="#C84B31" fillOpacity="0.85" />
      <text x="57" y="179" textAnchor="middle" fill="#646E7D" fontSize="7.4" fontFamily="IBM Plex Sans, sans-serif">
        Weak
      </text>
      <text x="119" y="179" textAnchor="middle" fill="#A63923" fontSize="7.4" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Active
      </text>
      <text x="168" y="151" fill="#14181F" fontSize="8.8" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        DRC-only
      </text>
      <text x="168" y="165" fill="#646E7D" fontSize="8" fontFamily="IBM Plex Sans, sans-serif">
        Weak floor missing
      </text>

      <text x="16" y="211" fill="#A63923" fontSize="9.5" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        CYP MAE 0.989
      </text>

      {/* Right Panel: PhysNet */}
      <rect x="321.5" y="0.5" width="306" height="227" rx="3" fill="#EBF6F2" stroke="#C7E4D9" />
      <text x="338" y="24" fill="#16735B" fontSize="11.5" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        OpenADMET-PhysNet
      </text>

      {/* Panel 2a: InChIKey-14 clean */}
      <rect x="338" y="36" width="274" height="68" rx="2" fill="#FFFFFF" stroke="#B7DDD0" strokeWidth="1.1" />
      <rect x="350" y="53" width="34" height="34" rx="2" fill="#EBF6F2" stroke="#B7DDD0" />
      <path d="M360 70.5 L365 75.5 L375 64" fill="none" stroke="#16735B" strokeWidth="2.2" strokeLinecap="square" />
      <text x="398" y="67" fill="#14181F" fontSize="9.6" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        InChIKey-14 clean
      </text>
      <text x="398" y="81" fill="#47505E" fontSize="8.2" fontFamily="JetBrains Mono, monospace">
        0 test edits
      </text>

      {/* Panel 2b: Hill curve + 3D physics */}
      <rect x="338" y="118" width="274" height="68" rx="2" fill="#FFFFFF" stroke="#B7DDD0" strokeWidth="1.1" />
      <rect x="350" y="135" width="28" height="34" fill="#EBF6F2" />
      <line x1="350" y1="169" x2="454" y2="169" stroke="#C7C4B8" strokeWidth="1" />
      <line x1="350" y1="135" x2="350" y2="169" stroke="#C7C4B8" strokeWidth="1" />
      <path
        d="M351 166 L376 166 C394 166, 407 152, 424 144 C438 139, 446 138, 452 138"
        stroke="#16735B"
        strokeWidth="2.2"
        fill="none"
      />
      <circle cx="410" cy="152" r="3" fill="#2457C5" />
      <text x="364" y="162" textAnchor="middle" fill="#16735B" fontSize="6.8" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Floor
      </text>
      <rect x="468" y="134" width="132" height="36" rx="2" fill="#EBF6F2" stroke="#C7E4D9" />
      <text x="534" y="150" textAnchor="middle" fill="#16735B" fontSize="9.8" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        −32.6% MAE
      </text>
      <text x="534" y="163" textAnchor="middle" fill="#47505E" fontSize="7.8" fontFamily="JetBrains Mono, monospace">
        Hill + 6 PDBs
      </text>

      <text x="338" y="211" fill="#16735B" fontSize="9.5" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        CYP MAE 0.666 · 28/29 wins
      </text>

      {/* Center arrow */}
      <rect x="299" y="102" width="30" height="22" rx="2" fill="#FFFFFF" stroke="#C7C4B8" strokeWidth="1.15" />
      <text x="314" y="116.5" textAnchor="middle" fill="#14181F" fontSize="11" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        →
      </text>
    </svg>
  );
}

export function HeroAdmetSvgMobile() {
  return (
    <svg
      viewBox="0 0 350 132"
      width="100%"
      style={{ display: 'block' }}
      role="img"
      aria-label="Raw splits (143 leaks, CYP MAE 0.989) versus OpenADMET-PhysNet (0 test edits, Hill + 3D physics, CYP MAE 0.666, 28/29 wins)"
    >
      <rect x="0.5" y="0.5" width="170" height="131" rx="3" fill="#FAF0ED" stroke="#E9CFC7" />
      <text x="10" y="19" fill="#A63923" fontSize="8.8" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Raw splits
      </text>
      <rect x="10" y="28" width="150" height="34" rx="2" fill="#FFFFFF" stroke="#E6C7BE" />
      <text x="18" y="43" fill="#A63923" fontSize="8.5" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        143 leaks
      </text>
      <text x="18" y="55" fill="#646E7D" fontSize="7.6" fontFamily="IBM Plex Sans, sans-serif">
        67 shifted-H
      </text>
      <rect x="10" y="69" width="150" height="34" rx="2" fill="#FFFFFF" stroke="#E6C7BE" />
      <text x="18" y="84" fill="#A63923" fontSize="8.5" fontWeight="700" fontFamily="IBM Plex Sans, sans-serif">
        DRC-only
      </text>
      <text x="18" y="96" fill="#646E7D" fontSize="7.6" fontFamily="IBM Plex Sans, sans-serif">
        Weak floor missing
      </text>
      <text x="10" y="121" fill="#A63923" fontSize="8" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        CYP MAE 0.989
      </text>

      <rect x="179.5" y="0.5" width="170" height="131" rx="3" fill="#EBF6F2" stroke="#C7E4D9" />
      <text x="189" y="19" fill="#16735B" fontSize="8.8" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        PhysNet
      </text>
      <rect x="189" y="28" width="150" height="34" rx="2" fill="#FFFFFF" stroke="#B7DDD0" />
      <text x="197" y="43" fill="#16735B" fontSize="8.5" fontWeight="700" fontFamily="IBM Plex Sans, sans-serif">
        InChIKey-14 clean
      </text>
      <text x="197" y="55" fill="#47505E" fontSize="7.6" fontFamily="JetBrains Mono, monospace">
        0 test edits
      </text>
      <rect x="189" y="69" width="150" height="34" rx="2" fill="#FFFFFF" stroke="#B7DDD0" />
      <text x="197" y="84" fill="#16735B" fontSize="8.5" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        −32.6% MAE
      </text>
      <text x="197" y="96" fill="#47505E" fontSize="7.6" fontFamily="IBM Plex Sans, sans-serif">
        Hill + 6 PDBs
      </text>
      <text x="189" y="121" fill="#16735B" fontSize="8" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        0.666 · 28/29 wins
      </text>

      <rect x="163" y="56" width="24" height="18" rx="2" fill="#FFFFFF" stroke="#C7C4B8" />
      <text x="175" y="68" textAnchor="middle" fill="#14181F" fontSize="9.5" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        →
      </text>
    </svg>
  );
}

export function DisguiseAtomSvg({ kind }: { kind: 'tautomer' | 'charge' | 'real_tdc' }) {
  const leftTag = kind === 'tautomer' ? 'O–H' : kind === 'charge' ? 'P=O' : 'O⁻';
  const rightTag = kind === 'tautomer' ? 'N–H' : kind === 'charge' ? 'P⁺–O⁻' : 'N–H';
  const moveLabel =
    kind === 'tautomer'
      ? 'H shift'
      : kind === 'charge'
        ? 'Charge flip'
        : 'CYP2C9 / 2D6';

  return (
    <svg
      viewBox="0 0 460 110"
      width="100%"
      style={{ display: 'block' }}
      role="img"
      aria-label={`Diagram showing Train (${leftTag}) and Test (${rightTag}) share the same heavy-atom core`}
    >
      {/* Train Box */}
      <rect x="1" y="4" width="164" height="102" rx="3" fill="#FAF0ED" stroke="#E9CFC7" />
      <text x="83" y="20" textAnchor="middle" fill="#A63923" fontSize="8.8" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        TRAIN
      </text>
      <polygon
        points="83,35 106,48 106,74 83,87 60,74 60,48"
        fill="#FFFFFF"
        stroke="#47505E"
        strokeWidth="1.6"
      />
      <rect x="64" y="25" width="38" height="17" rx="2" fill="#C84B31" />
      <text x="83" y="36.5" textAnchor="middle" fill="#FFFFFF" fontSize="9.2" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        {leftTag}
      </text>

      {/* Center Hop Arrow */}
      <path d="M174 48 Q230 18 286 48" fill="none" stroke="#C84B31" strokeWidth="1.8" strokeDasharray="4 3" />
      <polygon points="287,48 279,42 280,51" fill="#C84B31" />
      <rect x="180" y="54" width="100" height="22" rx="2" fill="#FFFFFF" stroke="#DFDDD5" />
      <text x="230" y="68" textAnchor="middle" fill="#14181F" fontSize="8.6" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        {moveLabel}
      </text>
      <text x="230" y="91" textAnchor="middle" fill="#16735B" fontSize="8.4" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        Same core
      </text>

      {/* Test Box */}
      <rect x="295" y="4" width="164" height="102" rx="3" fill="#EEF3FC" stroke="#C9D8F7" />
      <text x="377" y="20" textAnchor="middle" fill="#2457C5" fontSize="8.8" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        TEST
      </text>
      <polygon
        points="377,35 400,48 400,74 377,87 354,74 354,48"
        fill="#FFFFFF"
        stroke="#47505E"
        strokeWidth="1.6"
      />
      <rect x="387" y="52" width="44" height="17" rx="2" fill="#2457C5" />
      <text x="409" y="63.5" textAnchor="middle" fill="#FFFFFF" fontSize="9.2" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        {rightTag}
      </text>
    </svg>
  );
}

export function StepShapeSvg() {
  return (
    <svg width="42" height="32" viewBox="0 0 42 32" fill="none" aria-hidden="true">
      <polygon points="16,4 27,10 27,22 16,28 5,22 5,10" stroke="#14181F" strokeWidth="1.5" fill="#FAF8F4" />
      <line x1="27" y1="10" x2="36" y2="7" stroke="#2457C5" strokeWidth="1.6" />
      <line x1="27" y1="22" x2="36" y2="25" stroke="#16735B" strokeWidth="1.6" />
      <circle cx="36" cy="7" r="2.5" fill="#2457C5" />
      <circle cx="36" cy="25" r="2.5" fill="#16735B" />
      <circle cx="16" cy="16" r="2.2" fill="#C84B31" />
    </svg>
  );
}

export function StepElectronSvg() {
  return (
    <svg width="42" height="32" viewBox="0 0 42 32" fill="none" aria-hidden="true">
      <ellipse cx="21" cy="16" rx="17" ry="7.5" stroke="#2457C5" strokeWidth="1.35" fill="#EEF3FC" fillOpacity="0.55" />
      <ellipse cx="21" cy="16" rx="7.5" ry="13.5" stroke="#16735B" strokeWidth="1.35" />
      <circle cx="21" cy="16" r="3" fill="#14181F" />
      <circle cx="35" cy="12" r="2.4" fill="#2457C5" />
      <circle cx="9" cy="20" r="2.4" fill="#C84B31" />
    </svg>
  );
}

export function StepProteinDockSvg() {
  return (
    <svg width="42" height="32" viewBox="0 0 42 32" fill="none" aria-hidden="true">
      <path
        d="M5 7 H37 V13 H28 V20 H37 V26 H5 V7 Z"
        fill="#EBF6F2"
        stroke="#16735B"
        strokeWidth="1.45"
        strokeLinejoin="miter"
      />
      <rect x="29" y="14.5" width="9" height="4" rx="1" fill="#C84B31" />
      <circle cx="15" cy="16.5" r="3" stroke="#16735B" strokeWidth="1.3" fill="#FFFFFF" />
    </svg>
  );
}
