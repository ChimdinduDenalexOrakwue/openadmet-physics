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
      viewBox="0 0 628 244"
      width="100%"
      style={{ display: 'block' }}
      role="img"
      aria-label="Comparison between standard ADMET benchmarks with 143 hidden train-test drug copies and skewed CYP dose screens versus OpenADMET-PhysNet tautomer-clean splits, Hill calibration, and 5-pillar biophysical fusion"
    >
      {/* Panel 01: Hidden Benchmark Flaws */}
      <rect x="0.5" y="0.5" width="308" height="243" rx="3" fill="#FAF0ED" stroke="#E9CFC7" />
      <text
        x="16"
        y="23"
        fill="#C84B31"
        fontSize="9.5"
        fontWeight="600"
        letterSpacing="0.06em"
        fontFamily="JetBrains Mono, monospace"
      >
        01 · STANDARD BENCHMARKS
      </text>
      <text x="16" y="42" fill="#14181F" fontSize="13" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Hidden copies &amp; skewed curves
      </text>

      {/* Top flaw card inside Panel 01: Tautomer copy slips past SMILES */}
      <rect x="16" y="52" width="276" height="64" rx="2" fill="#FFFFFF" stroke="#E6C7BE" strokeWidth="1.1" />
      <text x="26" y="68" fill="#A63923" fontSize="8.6" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        FLAW A · TAUTOMER DISGUISES
      </text>
      {/* Ring A: Enol */}
      <polygon points="48,77 60,84 60,98 48,105 36,98 36,84" fill="#FAF0ED" stroke="#C84B31" strokeWidth="1.2" />
      <text x="48" y="94" textAnchor="middle" fill="#A63923" fontSize="7.6" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        O–H
      </text>
      <text x="72" y="94.5" fill="#646E7D" fontSize="8.8" fontFamily="JetBrains Mono, monospace">
        ≠ text →
      </text>
      {/* Ring B: Keto */}
      <polygon points="138,77 150,84 150,98 138,105 126,98 126,84" fill="#FAF0ED" stroke="#C84B31" strokeWidth="1.2" />
      <text x="138" y="94" textAnchor="middle" fill="#A63923" fontSize="7.6" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        N–H
      </text>
      <rect x="166" y="76" width="116" height="31" rx="2" fill="#FAF0ED" stroke="#E9CFC7" />
      <text x="224" y="89" textAnchor="middle" fill="#A63923" fontSize="8.4" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        143 train leaks
      </text>
      <text x="224" y="101" textAnchor="middle" fill="#646E7D" fontSize="7.5" fontFamily="JetBrains Mono, monospace">
        67 missed by SMILES
      </text>

      {/* Bottom flaw card inside Panel 01: Biased DRC distribution */}
      <rect x="16" y="144" width="276" height="66" rx="2" fill="#FFFFFF" stroke="#E6C7BE" strokeWidth="1.1" />
      <text x="26" y="160" fill="#A63923" fontSize="8.6" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        FLAW B · MISSING SAFE DRUGS (CYP2D6)
      </text>
      {/* Skewed mini histogram bars */}
      <line x1="28" y1="199" x2="178" y2="199" stroke="#C7C4B8" strokeWidth="1" />
      {/* Test distribution ghost bars (low pIC50) */}
      <rect x="34" y="172" width="16" height="27" fill="#DFDDD5" />
      <rect x="54" y="180" width="16" height="19" fill="#DFDDD5" />
      <rect x="74" y="188" width="16" height="11" fill="#DFDDD5" />
      {/* Train DRC-only bars (high pIC50 only) */}
      <rect x="108" y="183" width="16" height="16" fill="#C84B31" fillOpacity="0.85" />
      <rect x="128" y="170" width="16" height="29" fill="#C84B31" />
      <rect x="148" y="180" width="16" height="19" fill="#C84B31" fillOpacity="0.85" />
      <text x="190" y="180" fill="#A63923" fontSize="8.3" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        DRC med: 4.73
      </text>
      <text x="190" y="194" fill="#646E7D" fontSize="8.3" fontFamily="JetBrains Mono, monospace">
        Test med: 2.31
      </text>

      <text x="16" y="229" fill="#A63923" fontSize="9.6" fontFamily="JetBrains Mono, monospace">
        CYP Macro MAE 0.9890 · R² 0.1206
      </text>

      {/* Panel 02: OpenADMET-PhysNet Fix */}
      <rect x="319.5" y="0.5" width="308" height="243" rx="3" fill="#EBF6F2" stroke="#C7E4D9" />
      <text
        x="336"
        y="23"
        fill="#16735B"
        fontSize="9.5"
        fontWeight="600"
        letterSpacing="0.06em"
        fontFamily="JetBrains Mono, monospace"
      >
        02 · OPENADMET-PHYSNET
      </text>
      <text x="336" y="42" fill="#14181F" fontSize="13" fontWeight="600" fontFamily="IBM Plex Sans, sans-serif">
        Clean splits + Hill + 3D physics
      </text>

      {/* Clean Split + Hill Curve box */}
      <rect x="336" y="52" width="276" height="64" rx="2" fill="#FFFFFF" stroke="#B7DDD0" strokeWidth="1.1" />
      <text x="346" y="68" fill="#16735B" fontSize="8.6" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        HILL CALIBRATION (49.5 µM SCREEN)
      </text>
      {/* Crisp Hill sigmoid curve */}
      <line x1="348" y1="106" x2="464" y2="106" stroke="#DFDDD5" strokeWidth="1" />
      <line x1="348" y1="76" x2="348" y2="106" stroke="#DFDDD5" strokeWidth="1" />
      <path d="M350 104 L374 104 C394 104, 408 92, 426 84 C442 78, 454 77, 462 77" stroke="#16735B" strokeWidth="2.1" fill="none" />
      <rect x="350" y="101" width="24" height="5" fill="#CBE9DF" />
      <circle cx="416" cy="88" r="3" fill="#2457C5" />
      <rect x="478" y="75" width="124" height="32" rx="2" fill="#EBF6F2" stroke="#C7E4D9" />
      <text x="540" y="88.5" textAnchor="middle" fill="#16735B" fontSize="9.1" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        −32.6% MAE
      </text>
      <text x="540" y="101" textAnchor="middle" fill="#47505E" fontSize="7.6" fontFamily="JetBrains Mono, monospace">
        0.9890 → 0.6661
      </text>

      {/* Multi-Scale Physics Pillars box */}
      <rect x="336" y="144" width="276" height="66" rx="2" fill="#FFFFFF" stroke="#B7DDD0" strokeWidth="1.1" />
      <text x="346" y="160" fill="#2457C5" fontSize="8.6" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        MULTI-SCALE BIOPHYSICS + AI FUSION
      </text>
      <rect x="346" y="168" width="80" height="33" rx="2" fill="#EEF3FC" stroke="#C9D8F7" />
      <text x="386" y="182" textAnchor="middle" fill="#2457C5" fontSize="8.4" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        144 3D
      </text>
      <text x="386" y="194" textAnchor="middle" fill="#47505E" fontSize="7.3" fontFamily="IBM Plex Sans, sans-serif">
        48,261 drugs
      </text>

      <rect x="434" y="168" width="80" height="33" rx="2" fill="#EEF3FC" stroke="#C9D8F7" />
      <text x="474" y="182" textAnchor="middle" fill="#2457C5" fontSize="8.4" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        28 xTB QM
      </text>
      <text x="474" y="194" textAnchor="middle" fill="#47505E" fontSize="7.3" fontFamily="IBM Plex Sans, sans-serif">
        4,233 drugs
      </text>

      <rect x="522" y="168" width="80" height="33" rx="2" fill="#EBF6F2" stroke="#C7E4D9" />
      <text x="562" y="182" textAnchor="middle" fill="#16735B" fontSize="8.4" fontWeight="700" fontFamily="JetBrains Mono, monospace">
        6 PDBs
      </text>
      <text x="562" y="194" textAnchor="middle" fill="#47505E" fontSize="7.3" fontFamily="IBM Plex Sans, sans-serif">
        7,460 poses
      </text>

      <text x="336" y="229" fill="#16735B" fontSize="9.6" fontFamily="JetBrains Mono, monospace">
        28/29 endpoints won · 0/0/0 leak
      </text>

      {/* Center Squared Transition Badge in clean corridor between rows */}
      <rect x="275" y="119" width="78" height="22" rx="2" fill="#FFFFFF" stroke="#C7C4B8" strokeWidth="1.15" />
      <text x="314" y="133.5" textAnchor="middle" fill="#14181F" fontSize="8.6" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        Fix + Fuse →
      </text>
    </svg>
  );
}

export function HeroAdmetSvgMobile() {
  return (
    <svg
      viewBox="0 0 350 144"
      width="100%"
      style={{ display: 'block' }}
      role="img"
      aria-label="Standard ADMET flaws with 143 leaks and skewed CYP screens versus OpenADMET-PhysNet clean splits and Hill calibration"
    >
      <rect x="0.5" y="0.5" width="171" height="143" rx="3" fill="#FAF0ED" stroke="#E9CFC7" />
      <text x="10" y="18" fill="#C84B31" fontSize="8.2" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        01 · TWO FLAWS
      </text>
      <rect x="10" y="25" width="151" height="39" rx="2" fill="#FFFFFF" stroke="#E6C7BE" />
      <text x="18" y="41" fill="#A63923" fontSize="8.4" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        143 train leaks
      </text>
      <text x="18" y="54" fill="#646E7D" fontSize="7.5" fontFamily="IBM Plex Sans, sans-serif">
        67 tautomer disguises
      </text>
      <rect x="10" y="84" width="151" height="38" rx="2" fill="#FFFFFF" stroke="#E6C7BE" />
      <text x="18" y="100" fill="#A63923" fontSize="8.4" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        Skewed CYP train
      </text>
      <text x="18" y="113" fill="#646E7D" fontSize="7.5" fontFamily="IBM Plex Sans, sans-serif">
        Safe drugs missing
      </text>
      <text x="10" y="135" fill="#A63923" fontSize="7.6" fontFamily="JetBrains Mono, monospace">
        Pre-Hill MAE 0.9890
      </text>

      <rect x="178.5" y="0.5" width="171" height="143" rx="3" fill="#EBF6F2" stroke="#C7E4D9" />
      <text x="188" y="18" fill="#16735B" fontSize="8.2" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        02 · PHYSNET FIX
      </text>
      <rect x="188" y="25" width="151" height="39" rx="2" fill="#FFFFFF" stroke="#B7DDD0" />
      <text x="196" y="41" fill="#16735B" fontSize="8.4" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        0/0/0 clean splits
      </text>
      <text x="196" y="54" fill="#47505E" fontSize="7.5" fontFamily="IBM Plex Sans, sans-serif">
        InChIKey-14 · test safe
      </text>
      <rect x="188" y="84" width="151" height="38" rx="2" fill="#FFFFFF" stroke="#B7DDD0" />
      <text x="196" y="100" fill="#16735B" fontSize="8.4" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        −32.6% CYP MAE
      </text>
      <text x="196" y="113" fill="#47505E" fontSize="7.5" fontFamily="IBM Plex Sans, sans-serif">
        Hill curve + 6 PDBs
      </text>
      <text x="188" y="135" fill="#16735B" fontSize="7.6" fontFamily="JetBrains Mono, monospace">
        28/29 endpoints won
      </text>

      <rect x="150" y="65" width="50" height="18" rx="2" fill="#FFFFFF" stroke="#C7C4B8" />
      <text x="175" y="77" textAnchor="middle" fill="#14181F" fontSize="7.5" fontWeight="600" fontFamily="JetBrains Mono, monospace">
        Fix →
      </text>
    </svg>
  );
}
