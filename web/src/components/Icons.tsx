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
      viewBox="0 0 628 248"
      width="100%"
      style={{ display: 'block' }}
      role="img"
      aria-label="Two-step visual story: why standard drug AI gets fooled by 143 hidden duplicate drugs and missing weak blockers, versus how OpenADMET-PhysNet removes all 143 duplicates and adds weak blockers back with a Hill curve and 3D physics to cut liver-enzyme error by 32.6 percent"
    >
      {/* Left Panel: Why Standard Drug AI Gets Fooled */}
      <rect x="0.5" y="0.5" width="308" height="247" rx="3" fill="#FAF0ED" stroke="#E9CFC7" />
      <text
        x="16"
        y="22"
        fill="#C84B31"
        fontSize="9"
        fontWeight="600"
        letterSpacing="0.06em"
        fontFamily="JetBrains Mono, monospace"
      >
        THE PROBLEM
      </text>
      <text x="16" y="40" fill="#14181F" fontSize="13" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Why standard drug AI gets fooled
      </text>

      {/* Step 1: Hidden Duplicate Drugs */}
      <rect x="16" y="51" width="276" height="68" rx="2" fill="#FFFFFF" stroke="#E6C7BE" strokeWidth="1.1" />
      <text x="26" y="66" fill="#A63923" fontSize="8.5" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        1. HIDDEN DUPLICATE DRUGS
      </text>
      {/* Study drug ring */}
      <polygon points="44,77 55,83.5 55,96.5 44,103 33,96.5 33,83.5" fill="#FAF0ED" stroke="#C84B31" strokeWidth="1.25" />
      <text x="44" y="93" textAnchor="middle" fill="#A63923" fontSize="7.4" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        O–H
      </text>
      <text x="44" y="113" textAnchor="middle" fill="#646E7D" fontSize="7" fontFamily="IBM Plex Sans, sans-serif">
        Study
      </text>
      {/* Hop arrow */}
      <path d="M60 88 Q74 75 88 88" fill="none" stroke="#C84B31" strokeWidth="1.3" strokeDasharray="2.5 2" />
      <text x="74" y="77" textAnchor="middle" fill="#A63923" fontSize="7.2" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        same
      </text>
      {/* Test drug ring */}
      <polygon points="104,77 115,83.5 115,96.5 104,103 93,96.5 93,83.5" fill="#EEF3FC" stroke="#2457C5" strokeWidth="1.25" />
      <text x="104" y="93" textAnchor="middle" fill="#2457C5" fontSize="7.4" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        N–H
      </text>
      <text x="104" y="113" textAnchor="middle" fill="#646E7D" fontSize="7" fontFamily="IBM Plex Sans, sans-serif">
        Test
      </text>
      {/* Plain summary box */}
      <rect x="130" y="74" width="152" height="36" rx="2" fill="#FAF0ED" stroke="#E9CFC7" />
      <text x="206" y="89" textAnchor="middle" fill="#A63923" fontSize="8.8" fontWeight="700" fontFamily="IBM Plex Sans, sans-serif">
        143 hidden copies
      </text>
      <text x="206" y="102" textAnchor="middle" fill="#646E7D" fontSize="7.6" fontFamily="IBM Plex Sans, sans-serif">
        Same drug, different spelling
      </text>

      {/* Step 2: Missing Weak Blockers */}
      <rect x="16" y="146" width="276" height="68" rx="2" fill="#FFFFFF" stroke="#E6C7BE" strokeWidth="1.1" />
      <text x="26" y="161" fill="#A63923" fontSize="8.5" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        2. MISSING WEAK BLOCKERS
      </text>
      {/* Mini chart: missing weak vs active only */}
      <line x1="26" y1="199" x2="152" y2="199" stroke="#C7C4B8" strokeWidth="1" />
      <rect x="30" y="174" width="14" height="25" fill="#ECEAE2" stroke="#C7C4B8" strokeDasharray="2 1.5" />
      <rect x="48" y="182" width="14" height="17" fill="#ECEAE2" stroke="#C7C4B8" strokeDasharray="2 1.5" />
      <rect x="66" y="189" width="14" height="10" fill="#ECEAE2" stroke="#C7C4B8" strokeDasharray="2 1.5" />
      <rect x="92" y="183" width="14" height="16" fill="#C84B31" fillOpacity="0.85" />
      <rect x="110" y="170" width="14" height="29" fill="#C84B31" />
      <rect x="128" y="179" width="14" height="20" fill="#C84B31" fillOpacity="0.85" />
      <text x="55" y="209" textAnchor="middle" fill="#646E7D" fontSize="7.2" fontFamily="IBM Plex Sans, sans-serif">
        Weak (missing)
      </text>
      <text x="117" y="209" textAnchor="middle" fill="#A63923" fontSize="7.2" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Active only
      </text>
      <text x="162" y="182" fill="#14181F" fontSize="8.4" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Skewed training
      </text>
      <text x="162" y="195" fill="#646E7D" fontSize="7.6" fontFamily="IBM Plex Sans, sans-serif">
        Full lab curves run
      </text>
      <text x="162" y="205" fill="#646E7D" fontSize="7.6" fontFamily="IBM Plex Sans, sans-serif">
        mostly on active hits
      </text>

      <text x="16" y="234" fill="#A63923" fontSize="9.2" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        Result: high liver-enzyme error (0.989)
      </text>

      {/* Right Panel: What OpenADMET-PhysNet Fixes */}
      <rect x="319.5" y="0.5" width="308" height="247" rx="3" fill="#EBF6F2" stroke="#C7E4D9" />
      <text
        x="336"
        y="22"
        fill="#16735B"
        fontSize="9"
        fontWeight="600"
        letterSpacing="0.06em"
        fontFamily="JetBrains Mono, monospace"
      >
        OUR FIX
      </text>
      <text x="336" y="40" fill="#14181F" fontSize="13" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        What OpenADMET-PhysNet fixes
      </text>

      {/* Fix 1: Clean study sets */}
      <rect x="336" y="51" width="276" height="68" rx="2" fill="#FFFFFF" stroke="#B7DDD0" strokeWidth="1.1" />
      <text x="346" y="66" fill="#16735B" fontSize="8.5" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        1. REMOVE ALL 143 HIDDEN COPIES
      </text>
      {/* Shield / check icon */}
      <rect x="346" y="75" width="34" height="34" rx="2" fill="#EBF6F2" stroke="#B7DDD0" />
      <path d="M356 92.5 L361 97.5 L371 86" fill="none" stroke="#16735B" strokeWidth="2.2" strokeLinecap="square" />
      <text x="392" y="89" fill="#14181F" fontSize="9.5" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Cleaned before training
      </text>
      <text x="392" y="103" fill="#47505E" fontSize="8" fontFamily="IBM Plex Sans, sans-serif">
        Matches core atom links · 0 test drugs edited
      </text>

      {/* Fix 2: Hill curve + 3D physics */}
      <rect x="336" y="146" width="276" height="68" rx="2" fill="#FFFFFF" stroke="#B7DDD0" strokeWidth="1.1" />
      <text x="346" y="161" fill="#16735B" fontSize="8.5" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        2. HILL CURVE + 3D PHYSICS
      </text>
      {/* Mini Hill curve with assay-floor weak blockers */}
      <rect x="348" y="170" width="28" height="33" fill="#EBF6F2" />
      <line x1="348" y1="203" x2="452" y2="203" stroke="#C7C4B8" strokeWidth="1" />
      <line x1="348" y1="170" x2="348" y2="203" stroke="#C7C4B8" strokeWidth="1" />
      <path
        d="M349 200 L374 200 C392 200, 405 186, 422 178 C436 173, 444 172, 450 172"
        stroke="#16735B"
        strokeWidth="2.2"
        fill="none"
      />
      <circle cx="408" cy="186" r="3" fill="#2457C5" />
      <text x="362" y="196" textAnchor="middle" fill="#16735B" fontSize="6.6" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Weak
      </text>
      {/* Result badge */}
      <rect x="466" y="170" width="136" height="35" rx="2" fill="#EBF6F2" stroke="#C7E4D9" />
      <text x="534" y="185" textAnchor="middle" fill="#16735B" fontSize="9.8" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        −32.6% error
      </text>
      <text x="534" y="198" textAnchor="middle" fill="#47505E" fontSize="7.6" fontFamily="IBM Plex Sans, sans-serif">
        0.989 → 0.666 · 6 proteins
      </text>

      <text x="336" y="234" fill="#16735B" fontSize="9.2" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        Result: 28 of 29 lab tests won · 48,261 drugs
      </text>

      {/* Center bridge pill */}
      <rect x="275" y="123" width="78" height="19" rx="2" fill="#FFFFFF" stroke="#C7C4B8" strokeWidth="1.15" />
      <text x="314" y="135.5" textAnchor="middle" fill="#14181F" fontSize="8.6" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Our fix →
      </text>
    </svg>
  );
}

export function HeroAdmetSvgMobile() {
  return (
    <svg
      viewBox="0 0 350 152"
      width="100%"
      style={{ display: 'block' }}
      role="img"
      aria-label="Why standard drug AI gets fooled by 143 hidden copies and missing weak blockers versus how OpenADMET-PhysNet removes all copies and cuts liver-enzyme error by 32.6 percent"
    >
      <rect x="0.5" y="0.5" width="171" height="151" rx="3" fill="#FAF0ED" stroke="#E9CFC7" />
      <text x="10" y="18" fill="#C84B31" fontSize="8.2" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        THE PROBLEM
      </text>
      <rect x="10" y="26" width="151" height="40" rx="2" fill="#FFFFFF" stroke="#E6C7BE" />
      <text x="18" y="42" fill="#A63923" fontSize="8.5" fontWeight="700" fontFamily="IBM Plex Sans, sans-serif">
        1. Hidden duplicates
      </text>
      <text x="18" y="56" fill="#646E7D" fontSize="7.6" fontFamily="IBM Plex Sans, sans-serif">
        143 copies across splits
      </text>
      <rect x="10" y="88" width="151" height="40" rx="2" fill="#FFFFFF" stroke="#E6C7BE" />
      <text x="18" y="104" fill="#A63923" fontSize="8.5" fontWeight="700" fontFamily="IBM Plex Sans, sans-serif">
        2. Missing weak blockers
      </text>
      <text x="18" y="118" fill="#646E7D" fontSize="7.6" fontFamily="IBM Plex Sans, sans-serif">
        Labs curve active hits only
      </text>
      <text x="10" y="143" fill="#A63923" fontSize="7.6" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        Liver error: 0.989
      </text>

      <rect x="178.5" y="0.5" width="171" height="151" rx="3" fill="#EBF6F2" stroke="#C7E4D9" />
      <text x="188" y="18" fill="#16735B" fontSize="8.2" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        OUR FIX
      </text>
      <rect x="188" y="26" width="151" height="40" rx="2" fill="#FFFFFF" stroke="#B7DDD0" />
      <text x="196" y="42" fill="#16735B" fontSize="8.5" fontWeight="700" fontFamily="IBM Plex Sans, sans-serif">
        1. Cut all 143 copies
      </text>
      <text x="196" y="56" fill="#47505E" fontSize="7.6" fontFamily="IBM Plex Sans, sans-serif">
        0 test drugs edited
      </text>
      <rect x="188" y="88" width="151" height="40" rx="2" fill="#FFFFFF" stroke="#B7DDD0" />
      <text x="196" y="104" fill="#16735B" fontSize="8.5" fontWeight="700" fontFamily="IBM Plex Sans, sans-serif">
        2. −32.6% liver error
      </text>
      <text x="196" y="118" fill="#47505E" fontSize="7.6" fontFamily="IBM Plex Sans, sans-serif">
        Hill curve + 3D physics
      </text>
      <text x="188" y="143" fill="#16735B" fontSize="7.6" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        28 of 29 tests won
      </text>

      <rect x="148" y="68" width="54" height="18" rx="2" fill="#FFFFFF" stroke="#C7C4B8" />
      <text x="175" y="80" textAnchor="middle" fill="#14181F" fontSize="7.6" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Fix →
      </text>
    </svg>
  );
}

export function DisguiseAtomSvg({ kind }: { kind: 'tautomer' | 'charge' | 'real_tdc' }) {
  const leftTag = kind === 'tautomer' ? 'O–H' : kind === 'charge' ? 'P=O' : 'O⁻';
  const rightTag = kind === 'tautomer' ? 'N–H' : kind === 'charge' ? 'P⁺–O⁻' : 'N–H';
  const moveLabel =
    kind === 'tautomer'
      ? '1 hopping H atom'
      : kind === 'charge'
        ? 'Same atoms, charge flipped'
        : 'Real public leak (H moved)';

  return (
    <svg
      viewBox="0 0 460 126"
      width="100%"
      style={{ display: 'block' }}
      role="img"
      aria-label={`Diagram showing Study Set Drug (${leftTag}) and Final Exam Drug (${rightTag}) are the exact same drug molecule even though text checks miss it`}
    >
      {/* Study Set Drug Box */}
      <rect x="1" y="4" width="164" height="118" rx="3" fill="#FAF0ED" stroke="#E9CFC7" />
      <text x="83" y="21" textAnchor="middle" fill="#A63923" fontSize="8.8" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        STUDY SET DRUG
      </text>
      {/* Hexagon core */}
      <polygon
        points="83,38 106,51 106,77 83,90 60,77 60,51"
        fill="#FFFFFF"
        stroke="#47505E"
        strokeWidth="1.6"
      />
      <text x="83" y="68" textAnchor="middle" fill="#646E7D" fontSize="8" fontFamily="IBM Plex Sans, sans-serif">
        same core
      </text>
      {/* Highlighted hopping atom on left */}
      <rect x="64" y="26" width="38" height="17" rx="2" fill="#C84B31" />
      <text x="83" y="37.5" textAnchor="middle" fill="#FFFFFF" fontSize="9.2" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        {leftTag}
      </text>
      <text x="83" y="110" textAnchor="middle" fill="#646E7D" fontSize="8.5" fontFamily="IBM Plex Sans, sans-serif">
        Written one way
      </text>

      {/* Center Hop Arrow & Label */}
      <path d="M174 52 Q230 22 286 52" fill="none" stroke="#C84B31" strokeWidth="1.8" strokeDasharray="4 3" />
      <polygon points="287,52 279,46 280,55" fill="#C84B31" />
      <rect x="174" y="59" width="112" height="22" rx="2" fill="#FFFFFF" stroke="#DFDDD5" />
      <text x="230" y="73" textAnchor="middle" fill="#14181F" fontSize="8.4" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        {moveLabel}
      </text>
      <text x="230" y="96" textAnchor="middle" fill="#16735B" fontSize="8.4" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        Same atom core!
      </text>

      {/* Final Exam Drug Box */}
      <rect x="295" y="4" width="164" height="118" rx="3" fill="#EEF3FC" stroke="#C9D8F7" />
      <text x="377" y="21" textAnchor="middle" fill="#2457C5" fontSize="8.8" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        FINAL EXAM DRUG
      </text>
      {/* Hexagon core */}
      <polygon
        points="377,38 400,51 400,77 377,90 354,77 354,51"
        fill="#FFFFFF"
        stroke="#47505E"
        strokeWidth="1.6"
      />
      <text x="377" y="68" textAnchor="middle" fill="#646E7D" fontSize="8" fontFamily="IBM Plex Sans, sans-serif">
        same core
      </text>
      {/* Highlighted moved atom on right */}
      <rect x="387" y="55" width="44" height="17" rx="2" fill="#2457C5" />
      <text x="409" y="66.5" textAnchor="middle" fill="#FFFFFF" fontSize="9.2" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        {rightTag}
      </text>
      <text x="377" y="110" textAnchor="middle" fill="#646E7D" fontSize="8.5" fontFamily="IBM Plex Sans, sans-serif">
        Written another way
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
