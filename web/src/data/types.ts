export const RESEARCH_HUB_URL = 'https://denalex-computational-science.pages.dev/';
export const GITHUB_URL = 'https://github.com/ChimdinduDenalexOrakwue/openadmet-physics';
export const PYPI_URL = 'https://pypi.org/project/openadmet-physics/';
export const RELEASE_URL =
  'https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/releases/tag/v0.1.0-tdc-5seed';
export const CONCEPT_DOI_URL = 'https://doi.org/10.5281/zenodo.24733473';
export const ORCID_URL = 'https://orcid.org/0009-0003-9851-042X';

export interface AffectedSplit {
  key: string;
  label: string;
  splitKind: string;
  rawTrain: number;
  cleanTrain: number;
  testCount: number;
  trainDuplicatesMerged: number;
  stage1: number;
  stage2: number;
  stage3: number;
  stage3UniqueKeys: number;
  totalRemoved: number;
  postCleanOverlap: number;
}

export interface IntraTrainSplit {
  key: string;
  label: string;
  splitKind: string;
  rawTrain: number;
  cleanTrain: number;
  testCount: number;
  duplicatesMerged: number;
  leakRowsRemoved: number;
}

export interface ChemicalExample {
  id: string;
  title: string;
  plainExplain: string;
  smilesA: string;
  labelA: string;
  smilesB: string;
  labelB: string;
  inchiKey14: string;
  sourceNote: string;
}

export interface HillFoldFit {
  fold: number;
  nFitDrc: number;
  b: number;
  delta: number;
  slope: number;
  trainFoldFitMae: number;
}

export interface HillIsoform {
  isoform: string;
  target: string;
  nDrcBefore: number;
  nSingleConcImputed: number;
  nTotalAfter: number;
  fullTrainParams: [number, number, number];
  trainDrcFitMae: number;
  postTrainMedianPic50: number;
  drcOnlyTestMae: number;
  calibratedTestMae: number;
  foldLocalTestMae: number;
  calibratedStRae: number;
  calibratedSpearman: number;
  calibratedR2: number;
  hillVsDrcDeltaMae: number;
  hillVsDrcP: number;
  folds: HillFoldFit[];
}

export interface CuratedEndpoint {
  id: string;
  tag: string;
  target: string;
  label: string;
  suiteLabel: string;
  domain: 'metabolism_cyp' | 'toxicity' | 'clearance_adme';
  isRetrospective: boolean;
  metric: string;
  higherIsBetter: boolean;
  nTrain: number;
  nTest: number;
  scores: {
    full: number;
    ci95: [number, number];
    morgan: number;
    maplight: number;
    fmPure: number;
    chemeleonPure: number;
    physOnly: number;
    fmPhys: number;
    chemeleonPhys: number;
  };
  secondary: {
    spearman: number | null;
    r2: number | null;
    stRae: number | null;
    auroc: number | null;
    auprc: number | null;
    auc5: number | null;
  };
  pTwoSided: {
    morgan: number;
    maplight: number;
    fmPure: number;
    chemeleonPure: number;
  };
  pHolm116: {
    morgan: number;
    maplight: number;
    fmPure: number;
    chemeleonPure: number;
  };
  foldLocal: {
    fullTest: number;
    maplightTest: number;
    dirNormDelta: number;
    rawSignedDelta: number;
    pTwoSided: number;
  };
}

export interface OfficialTdc5Task {
  tdcName: string;
  metric: string;
  evalFull: [number, number];
  exactMean4: number;
  exactStd4: number;
  evalMaplight: [number, number];
  evalPhysOnly: [number, number];
  publishedBaselines: Record<string, number>;
  perSeedScores: number[];
  noLeadNote: boolean;
}

export interface ProteinCard {
  pdb: string;
  name: string;
  method: string;
  pocketNotes: string;
  attempts: number;
  converged: number;
  convergencePct: number;
  zeroShotStat: string;
  pValue: string;
  rawMetric: number;
  pooledMetric?: number;
}

export interface OpenAdmetData {
  meta: {
    totalBenchmarks: number;
    totalEndpoints: number;
    totalUniqueMolecules: number;
    bootstrapResamples: number;
    zeroLeakageVerified: boolean;
    conceptDoi: string;
    conceptDoiUrl: string;
    releaseTag: string;
    releaseArchives: number;
  };
  leakageAudit: {
    summary: {
      totalRemovedTrainRows: number;
      affectedSplitCount: number;
      stage3AffectedSplitCount: number;
      stage1Canonical: number;
      stage2Connectivity: number;
      stage3InchiKey14: number;
      stage3GlobalUniqueKeys: number;
      stage3PerSuiteKeySum: number;
      stage3HeavyAtomMismatches: number;
      stage3HergKarimRows: number;
      stage3OfficialAdmetGroupRows: number;
      stage3Cyp2c19Rows: number;
      intraTrainClearanceHep: number;
      officialTestRowsAltered: number;
    };
    affectedSplits: AffectedSplit[];
    intraTrainSplits: IntraTrainSplit[];
    chemicalExamples: ChemicalExample[];
  };
  hillCalibration: {
    screeningConcUM: number;
    pC: number;
    assayFloorPic50: number;
    singleConcCompounds: number;
    inactiveLog2fcCutoff: number;
    imputedStd: number;
    cyp2d6DrcTrainMedian: number;
    cyp2d6TestMedian: number;
    testOverlap: {
      canonical: number;
      connectivity: number;
      inchiKey14: number;
    };
    drcOnlyMacro: {
      macro_primary: number;
      macro_mae: number;
      macro_spearman: number;
      macro_r2: number;
      macro_st_rae: number;
    };
    calibratedMacro: {
      macro_primary: number;
      macro_mae: number;
      macro_spearman: number;
      macro_r2: number;
      macro_st_rae: number;
    };
    foldLocalMacro: {
      macro_primary: number;
      macro_mae: number;
      macro_st_rae: number;
      macro_spearman: number;
      macro_r2: number;
    };
    relDeltaMaePct: number;
    relDeltaStRaePct: number;
    isoforms: HillIsoform[];
    tdiAblation: {
      unitWeight: number;
      putativeNegCyp2d6: number;
      putativeNegCyp3a4: number;
      augmentedMacro: {
        macro_primary: number;
        macro_mcc: number;
        macro_auroc: number;
        macro_auprc: number;
        macro_f1: number;
      };
      augmentedMorganMacro: {
        macro_primary: number;
        macro_mcc: number;
        macro_auroc: number;
        macro_auprc: number;
        macro_f1: number;
      };
      measuredOnlyMacro: {
        macro_primary: number;
        macro_mcc: number;
        macro_auroc: number;
        macro_auprc: number;
        macro_f1: number;
      };
      measuredOnlyMorganMacro: {
        macro_primary: number;
        macro_mcc: number;
        macro_auroc: number;
        macro_auprc: number;
        macro_f1: number;
      };
      cyp2d6DeltaMcc: number;
      cyp2d6P: number;
      cyp3a4DeltaMcc: number;
      cyp3a4P: number;
    };
  };
  endpoints29: CuratedEndpoint[];
  challengeMacros: {
    pxrFull: {
      test: number;
      ci_95: [number, number];
      test_spearman: number;
      test_r2: number;
      test_active_auroc_pEC50_5: number;
    };
    expansionRxMacro: {
      macro_primary: number;
      macro_mae: number;
      macro_spearman: number;
      macro_r2: number;
    };
    expansionRxMorgan: { macro_primary: number };
    expansionRxMaplight: { macro_primary: number };
  };
  headlineStats: {
    moleculeLevel: Record<
      string,
      {
        wins: string;
        'nominal_p_lt_0.05': number;
        'holm_116_p_lt_0.05': number;
        'holm_29_p_lt_0.05': number;
      }
    >;
    scaffoldCluster: Record<
      string,
      {
        wins: string;
        'nominal_p_lt_0.05': number;
        'holm_116_p_lt_0.05': number;
      }
    >;
    foldLocalSummary: {
      medianDirNormDelta: number;
      medianRawSignedDelta: number;
      nInductiveGeTransductive: number;
      meanAbsDiff: number;
      nonTdi27MeanAbsDiff: number;
      winsVsBaselines: Record<string, string>;
      winsVsFoldLocalMaplight: string;
    };
    controlledNeuralAblations: {
      chemeleonPhysWins: number;
      chemeleonPhysSuiteWins: number;
      fmPhysWins: number;
      totalEndpoints: number;
      totalSuites: number;
    };
  };
  tdc5Seed: {
    officialTaskCount: number;
    totalOfficialAdmetGroupTasks: number;
    winsVsMatchedMaplight: number;
    officialTasks: OfficialTdc5Task[];
    hergCleanTrva: {
      evalFull: [number, number];
      exactMean4: number;
      exactStd4: number;
      evalMaplight: [number, number];
      evalPhysOnly: [number, number];
      meanDeltaUnrounded: number;
      nSeedsImproved: number;
      wilcoxonP: number;
      rawIk14Overlap: string;
      unionOverlap: string;
      excisedTrainPerSeed: number[];
      excisedValidPerSeed: number[];
      perSeedScores: number[];
    };
  };
  physicsAndProteins: {
    descriptors2d3d: {
      featureCount: number;
      totalMolecules: number;
      converged3d: number;
      convergencePct: number;
    };
    quantumXtb: {
      featureCount: number;
      version: string;
      totalMolecules: number;
      converged: number;
      convergencePct: number;
    };
    vinaDocking: {
      version: string;
      totalAttempts: number;
      totalConverged: number;
      convergencePct: number;
      proteinCount: number;
    };
    proteins: ProteinCard[];
    negativeResults: {
      cyp3a4TdiQm: {
        n: number;
        nPos: number;
        alertsAuroc: number;
        alertsP: number;
        gapAuroc: number;
        gapP: number;
        fMinusAuroc: number;
        fMinusP: number;
        gSolvAuroc: number;
        gSolvP: number;
      };
      siriusT3Pka: {
        nBases: number;
        basesSpearman: number;
        basesMae: number;
        nAcids: number;
        acidsSpearman: number;
        acidsMae: number;
      };
    };
  };
}

export const GLOSSARY_ITEMS: ReadonlyArray<{ term: string; definition: string }> = [
  {
    term: 'ADMET',
    definition:
      'Short for Absorption, Distribution, Metabolism, Excretion, and Toxicity—the five key checks for how a medicine moves through the body and whether it causes harm.',
  },
  {
    term: 'SMILES',
    definition:
      'A compact text code that writes a molecule using letters and symbols. Because atoms can be ordered differently, the same drug can have more than one valid SMILES text.',
  },
  {
    term: 'Tautomer & Core ID (InChIKey-14)',
    definition:
      'In water, a single hydrogen atom can hop to a neighboring atom, changing the drug\'s text code. The first 14 letters of its InChIKey stay identical even when that hydrogen moves.',
  },
  {
    term: 'Liver Enzymes (CYP450 & TDI)',
    definition:
      'Liver proteins (like CYP3A4 and CYP2D6) that break down most medicines. Blocking them right away—or shutting them down over time (TDI)—can cause unsafe drug buildup.',
  },
  {
    term: 'Heart Channel (hERG) & Liver Injury (DILI)',
    definition:
      'hERG is a potassium channel that keeps your heartbeat steady; blocking it risks dangerous heart rhythms. DILI stands for drug-induced liver injury. Both are vital early safety screens.',
  },
  {
    term: 'Blocking Strength (pIC50) & Dose Curve',
    definition:
      'pIC50 measures how strongly a drug blocks an enzyme (higher means stronger). A Hill dose curve converts a quick one-dose lab readout into an estimated pIC50.',
  },
  {
    term: 'Prediction Error (MAE)',
    definition:
      'Mean Absolute Error (MAE) is the average size of a model\'s prediction misses, where lower is better. Noise-scaled error compares those misses against typical lab spread.',
  },
  {
    term: 'Ranking & Balance Scores (AUROC, AUPRC, MCC)',
    definition:
      'Scores for yes/no safety tests (higher is better). AUROC and AUPRC measure how accurately the model ranks risky compounds above low-risk ones, while MCC checks overall balance when active hits are rare.',
  },
  {
    term: 'Quantum Chemistry & 3D Protein Docking',
    definition:
      'GFN2-xTB runs fast quantum calculations of electron energy and water solubility. AutoDock Vina fits each drug\'s 3D shape into real human protein pockets.',
  },
  {
    term: 'Strict Multiple-Test Correction',
    definition:
      'The Holm–Bonferroni method tightens p-value cutoffs across all 116 paired tests at once so lucky random wins do not pass as real improvements.',
  },
];
