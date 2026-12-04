import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, '..');
const STANDALONE_ROOT = path.resolve(WEB_DIR, '..');
const WORKSPACE_ROOT = path.resolve(WEB_DIR, '../openadmet');
const SRC_ROOT = fs.existsSync(path.join(STANDALONE_ROOT, 'results/benchmark_summary.json'))
  ? STANDALONE_ROOT
  : WORKSPACE_ROOT;

const readJson = (relPath) => JSON.parse(fs.readFileSync(path.join(SRC_ROOT, relPath), 'utf8'));

const benchmarkSummary = readJson('results/benchmark_summary.json');
const tdc5Seed = readJson('results/tdc_5seed_results.json');
const foldSvd = readJson('results/fold_inductive_svd_sensitivity.json');
const foldHill = readJson('results/fold_local_hill_params.json');
const mechAudit = readJson('results/mechanistic_physics_audit.json');
const statAudit = readJson('results/statistical_sensitivity_audit.json');
const datasetAudit = readJson('data/curated/dataset_audit.json');
const hillCal = readJson('data/curated/openadmet_cyp_hill_calibration.json');
const cypDrcOnly = readJson('results/per_benchmark/openadmet__cyp_inhibition_drc_only.json');
const cypCalibrated = readJson('results/per_benchmark/openadmet__cyp_inhibition.json');
const cypFoldLocalHill = readJson('results/per_benchmark/openadmet__cyp_inhibition_fold_local_inductive.json');
const cypTdi = readJson('results/per_benchmark/openadmet__cyp_tdi.json');
const cypTdiMeasured = readJson('results/per_benchmark/openadmet__cyp_tdi_measured_only.json');
const pxrBench = readJson('results/per_benchmark/openadmet__pxr_induction.json');
const expBench = readJson('results/per_benchmark/openadmet__expansionrx.json');

// Exact deduplicated 3-stage leakage per affected TDC split (verified against raw splits + dataset_audit.json)
const STAGE_SPLIT_BREAKDOWN = [
  { key: 'TDC::hERG_Karim', label: 'hERG_Karim', splitKind: 'Extended single_pred', s1: 2, s2: 56, s3: 59, s3Keys: 54 },
  { key: 'TDC::hERG', label: 'hERG', splitKind: 'Official admet_group', s1: 1, s2: 5, s3: 1, s3Keys: 1 },
  { key: 'TDC::CYP2C19_Veith', label: 'CYP2C19_Veith', splitKind: 'Extended single_pred', s1: 2, s2: 1, s3: 2, s3Keys: 2 },
  { key: 'TDC::CYP2C9_Veith', label: 'CYP2C9_Veith', splitKind: 'Official admet_group', s1: 3, s2: 0, s3: 1, s3Keys: 1 },
  { key: 'TDC::CYP2D6_Veith', label: 'CYP2D6_Veith', splitKind: 'Official admet_group', s1: 2, s2: 0, s3: 2, s3Keys: 2 },
  { key: 'TDC::CYP3A4_Veith', label: 'CYP3A4_Veith', splitKind: 'Official admet_group', s1: 1, s2: 1, s3: 2, s3Keys: 2 },
  { key: 'TDC::CYP1A2_Veith', label: 'CYP1A2_Veith', splitKind: 'Extended single_pred', s1: 1, s2: 1, s3: 0, s3Keys: 0 },
];

const affectedSplits = STAGE_SPLIT_BREAKDOWN.map((row) => {
  const aud = datasetAudit.datasets[row.key];
  if (!aud) throw new Error(`Missing dataset_audit entry for ${row.key}`);
  if (row.s1 + row.s2 + row.s3 !== aud.removed_train_leak_rows) {
    throw new Error(`Stage sum mismatch on ${row.key}: ${row.s1 + row.s2 + row.s3} vs ${aud.removed_train_leak_rows}`);
  }
  return {
    key: row.key,
    label: row.label,
    splitKind: row.splitKind,
    rawTrain: aud.raw_n_train,
    cleanTrain: aud.clean_n_train,
    testCount: aud.clean_n_test,
    trainDuplicatesMerged: aud.train_duplicates_merged,
    stage1: row.s1,
    stage2: row.s2,
    stage3: row.s3,
    stage3UniqueKeys: row.s3Keys,
    totalRemoved: aud.removed_train_leak_rows,
    postCleanOverlap: aud.post_clean_ik14_overlap,
  };
});

const intraTrainSplits = Object.entries(datasetAudit.datasets)
  .filter(([, d]) => typeof d.train_duplicates_merged === 'number' && d.train_duplicates_merged > 0)
  .map(([key, d]) => ({
    key,
    label: key.replace(/^TDC::|^OpenADMET::/, ''),
    splitKind: d.source.includes('admet_group') ? 'Official admet_group' : 'Extended single_pred',
    rawTrain: d.raw_n_train,
    cleanTrain: d.clean_n_train,
    testCount: d.clean_n_test,
    duplicatesMerged: d.train_duplicates_merged,
    leakRowsRemoved: d.removed_train_leak_rows,
  }))
  .sort((a, b) => b.duplicatesMerged - a.duplicatesMerged);

// Curated 29 endpoints in canonical editorial order
const ENDPOINT_ORDER = [
  ['tdc__CYP2C9_Veith', 'Y', 'CYP2C9_Veith', 'TDC Clean CV', 'metabolism_cyp', false],
  ['tdc__CYP2D6_Veith', 'Y', 'CYP2D6_Veith', 'TDC Clean CV', 'metabolism_cyp', false],
  ['tdc__CYP3A4_Veith', 'Y', 'CYP3A4_Veith', 'TDC Clean CV', 'metabolism_cyp', false],
  ['tdc__CYP1A2_Veith', 'Y', 'CYP1A2_Veith (Ext.)', 'TDC Clean CV', 'metabolism_cyp', false],
  ['tdc__CYP2C19_Veith', 'Y', 'CYP2C19_Veith (Ext.)', 'TDC Clean CV', 'metabolism_cyp', false],
  ['tdc__CYP2C9_Substrate_CarbonMangels', 'Y', 'CYP2C9_Substrate', 'TDC Clean CV', 'metabolism_cyp', false],
  ['tdc__CYP2D6_Substrate_CarbonMangels', 'Y', 'CYP2D6_Substrate', 'TDC Clean CV', 'metabolism_cyp', false],
  ['tdc__CYP3A4_Substrate_CarbonMangels', 'Y', 'CYP3A4_Substrate', 'TDC Clean CV', 'metabolism_cyp', false],
  ['tdc__hERG', 'Y', 'hERG (Clean)', 'TDC Clean CV', 'toxicity', false],
  ['tdc__hERG_Karim', 'Y', 'hERG_Karim (Ext.)', 'TDC Clean CV', 'toxicity', false],
  ['tdc__DILI', 'Y', 'DILI', 'TDC Clean CV', 'toxicity', false],
  ['tdc__Clearance_Hepatocyte_AZ', 'Y', 'Clearance_Hepatocyte_AZ', 'TDC Clean CV', 'clearance_adme', false],
  ['tdc__Clearance_Microsome_AZ', 'Y', 'Clearance_Microsome_AZ', 'TDC Clean CV', 'clearance_adme', false],
  ['openadmet__cyp_inhibition', 'CYP1A2_pIC50_direct_inhibition', 'CYP1A2 Direct pIC50', 'OpenADMET CYP Inhib.', 'metabolism_cyp', true],
  ['openadmet__cyp_inhibition', 'CYP2C9_pIC50_direct_inhibition', 'CYP2C9 Direct pIC50', 'OpenADMET CYP Inhib.', 'metabolism_cyp', true],
  ['openadmet__cyp_inhibition', 'CYP2D6_pIC50_direct_inhibition', 'CYP2D6 Direct pIC50', 'OpenADMET CYP Inhib.', 'metabolism_cyp', true],
  ['openadmet__cyp_inhibition', 'CYP3A4_pIC50_direct_inhibition', 'CYP3A4 Direct pIC50', 'OpenADMET CYP Inhib.', 'metabolism_cyp', true],
  ['openadmet__cyp_tdi', 'CYP2D6_is_TDI', 'CYP2D6 TDI', 'OpenADMET CYP TDI', 'metabolism_cyp', true],
  ['openadmet__cyp_tdi', 'CYP3A4_is_TDI', 'CYP3A4 TDI', 'OpenADMET CYP TDI', 'metabolism_cyp', true],
  ['openadmet__pxr_induction', 'pEC50', 'PXR Induction pEC50', 'OpenADMET PXR', 'metabolism_cyp', true],
  ['openadmet__expansionrx', 'LogD', 'ExpansionRx LogD', 'OpenADMET ExpansionRx', 'clearance_adme', true],
  ['openadmet__expansionrx', 'KSOL', 'ExpansionRx KSOL', 'OpenADMET ExpansionRx', 'clearance_adme', true],
  ['openadmet__expansionrx', 'HLM CLint', 'ExpansionRx HLM CLint', 'OpenADMET ExpansionRx', 'clearance_adme', true],
  ['openadmet__expansionrx', 'MLM CLint', 'ExpansionRx MLM CLint', 'OpenADMET ExpansionRx', 'clearance_adme', true],
  ['openadmet__expansionrx', 'Caco-2 Permeability Papp A>B', 'ExpansionRx Caco-2 Papp', 'OpenADMET ExpansionRx', 'clearance_adme', true],
  ['openadmet__expansionrx', 'Caco-2 Permeability Efflux', 'ExpansionRx Caco-2 Efflux', 'OpenADMET ExpansionRx', 'clearance_adme', true],
  ['openadmet__expansionrx', 'MPPB', 'ExpansionRx MPPB', 'OpenADMET ExpansionRx', 'clearance_adme', true],
  ['openadmet__expansionrx', 'MBPB', 'ExpansionRx MBPB', 'OpenADMET ExpansionRx', 'clearance_adme', true],
  ['openadmet__expansionrx', 'MGMB', 'ExpansionRx MGMB', 'OpenADMET ExpansionRx', 'clearance_adme', true],
];

const endpoints29 = ENDPOINT_ORDER.map(([tag, target, label, suiteLabel, domain, isRetrospective]) => {
  const b = benchmarkSummary.benchmarks[tag];
  const td = b.targets[target];
  const m = td.models;
  const pb = td.paired_bootstrap_vs_baselines;
  const fl = foldSvd.benchmarks[tag].targets[target];
  const fullRec = m.OpenADMET_PhysNet_Full;
  return {
    id: `${tag}__${target}`,
    tag,
    target,
    label,
    suiteLabel,
    domain,
    isRetrospective,
    metric: td.primary_metric,
    higherIsBetter: td.higher_is_better,
    nTrain: td.n_train,
    nTest: td.n_test,
    scores: {
      full: fullRec.test,
      ci95: fullRec.ci_95,
      morgan: m.Morgan_LGBM.test,
      maplight: m.MapLight_GBDT.test,
      fmPure: m.FM_Pure_MLP.test,
      chemeleonPure: m.CheMeleon_DMPNN_Pure.test,
      physOnly: m.Physics_Only_CatBoost.test,
      fmPhys: m.FM_Physics_MLP.test,
      chemeleonPhys: m.CheMeleon_DMPNN_Physics.test,
    },
    secondary: {
      spearman: fullRec.test_spearman ?? null,
      r2: fullRec.test_r2 ?? null,
      stRae: fullRec.test_st_rae ?? null,
      auroc: fullRec.test_auroc ?? null,
      auprc: fullRec.test_auprc ?? null,
      auc5: fullRec.test_active_auroc_pEC50_5 ?? null,
    },
    pTwoSided: {
      morgan: pb.vs_Morgan_LGBM.p_two_sided,
      maplight: pb.vs_MapLight_GBDT.p_two_sided,
      fmPure: pb.vs_FM_Pure_MLP.p_two_sided,
      chemeleonPure: pb.vs_CheMeleon_DMPNN_Pure.p_two_sided,
    },
    pHolm116: {
      morgan: pb.vs_Morgan_LGBM.p_holm_116,
      maplight: pb.vs_MapLight_GBDT.p_holm_116,
      fmPure: pb.vs_FM_Pure_MLP.p_holm_116,
      chemeleonPure: pb.vs_CheMeleon_DMPNN_Pure.p_holm_116,
    },
    foldLocal: {
      fullTest: fl.fold_inductive_svd_test,
      maplightTest: fl.fold_local_maplight_test,
      dirNormDelta: fl.delta_inductive_minus_transductive,
      rawSignedDelta: fl.raw_signed_delta_inductive_minus_transductive,
      pTwoSided: fl.paired_bootstrap_p_two_sided,
    },
  };
});

// Verify controlled neural lift counts directly from the 29 endpoints
let chemeleonPhysWins = 0;
let fmPhysWins = 0;
for (const ep of endpoints29) {
  const cWin = ep.higherIsBetter
    ? ep.scores.chemeleonPhys > ep.scores.chemeleonPure
    : ep.scores.chemeleonPhys < ep.scores.chemeleonPure;
  const fWin = ep.higherIsBetter
    ? ep.scores.fmPhys > ep.scores.fmPure
    : ep.scores.fmPhys < ep.scores.fmPure;
  if (cWin) chemeleonPhysWins++;
  if (fWin) fmPhysWins++;
}

// CYP Hill Calibration workbench payload (per-isoform fold-local MAEs from true fold-local Hill+SVD refit)
const cypIsoforms = ['CYP1A2', 'CYP2C9', 'CYP2D6', 'CYP3A4'].map((iso) => {
  const tgt = `${iso}_pIC50_direct_inhibition`;
  const cal = hillCal.inhibition_calibration[iso];
  const drcRec = cypDrcOnly.targets[tgt];
  const postRec = cypCalibrated.targets[tgt].models.OpenADMET_PhysNet_Full;
  const flHillRec = cypFoldLocalHill.targets[tgt].models.OpenADMET_PhysNet_Full;
  return {
    isoform: iso,
    target: tgt,
    nDrcBefore: cal.n_drc_before,
    nSingleConcImputed: cal.n_single_conc_imputed,
    nTotalAfter: cal.n_total_after,
    fullTrainParams: cal.hill_params_b_delta_slope,
    trainDrcFitMae: cal.train_drc_hill_fit_mae,
    postTrainMedianPic50: cal.post_train_median_pIC50,
    drcOnlyTestMae: drcRec.models.OpenADMET_PhysNet_Full.test,
    calibratedTestMae: postRec.test,
    foldLocalTestMae: flHillRec.test,
    calibratedStRae: postRec.test_st_rae,
    calibratedSpearman: postRec.test_spearman,
    calibratedR2: postRec.test_r2,
    hillVsDrcDeltaMae: drcRec.hill_calibrated_vs_drc_only_mae.delta,
    hillVsDrcP: drcRec.hill_calibrated_vs_drc_only_mae.p_two_sided,
    folds: foldHill.fold_local_hill_parameters[iso].map((f) => ({
      fold: f.fold,
      nFitDrc: f.n_fit_drc,
      b: f.params_b_delta_slope[0],
      delta: f.params_b_delta_slope[1],
      slope: f.params_b_delta_slope[2],
      trainFoldFitMae: f.train_fold_fit_mae,
    })),
  };
});

const foldLocalIsoformMean =
  Math.round((cypIsoforms.reduce((acc, item) => acc + item.foldLocalTestMae, 0) / cypIsoforms.length) * 10000) /
  10000;
if (foldLocalIsoformMean !== foldHill.macro_summary_physnet_full.macro_mae) {
  throw new Error(
    `Fold-local Hill isoform mean (${foldLocalIsoformMean}) != fold_local_hill_params macro (${foldHill.macro_summary_physnet_full.macro_mae})`
  );
}

// Official 10 TDC 5-seed tasks (canonical README Table 1B order)
const TDC5_ORDER = [
  'CYP3A4_Substrate_CarbonMangels',
  'Clearance_Hepatocyte_AZ',
  'CYP2D6_Veith',
  'CYP3A4_Veith',
  'CYP2C9_Veith',
  'CYP2D6_Substrate_CarbonMangels',
  'Clearance_Microsome_AZ',
  'DILI',
  'hERG',
  'CYP2C9_Substrate_CarbonMangels',
];

const officialTdc5Tasks = TDC5_ORDER.map((name) => {
  const rec = tdc5Seed.official_unmodified[name];
  if (!rec) throw new Error(`Missing official_unmodified entry for ${name}`);
  return {
    tdcName: rec.tdc_name,
    metric: rec.metric,
    evalFull: rec.evaluate_many_full,
    exactMean4: rec.exact_mean_4dec,
    exactStd4: rec.exact_std_4dec,
    evalMaplight: rec.evaluate_many_maplight,
    evalPhysOnly: rec.evaluate_many_physonly,
    publishedBaselines: rec.published_tdc_baselines,
    perSeedScores: rec.per_seed.map((s) => s.test_score),
    noLeadNote: name === 'Clearance_Microsome_AZ',
  };
});

const hergCleanRec = tdc5Seed.zero_leakage_trva_ablation.hERG;
const hergDelta = tdc5Seed.protocol_summary.herg_clean_trva_vs_official;

const output = {
  meta: {
    totalBenchmarks: benchmarkSummary.total_benchmarks,
    totalEndpoints: benchmarkSummary.total_endpoints,
    totalUniqueMolecules: datasetAudit.registry.total_unique_molecules,
    bootstrapResamples: benchmarkSummary.bootstrap_resamples,
    zeroLeakageVerified: benchmarkSummary.zero_leakage_verified,
    conceptDoi: '10.5281/zenodo.24733473',
    conceptDoiUrl: 'https://doi.org/10.5281/zenodo.24733473',
    releaseTag: tdc5Seed.protocol_summary.release_tag,
    releaseArchives: tdc5Seed.protocol_summary.n_prediction_archives,
  },
  leakageAudit: {
    summary: {
      totalRemovedTrainRows: 143,
      affectedSplitCount: affectedSplits.length,
      stage3AffectedSplitCount: affectedSplits.filter((s) => s.stage3 > 0).length,
      stage1Canonical: 12,
      stage2Connectivity: 64,
      stage3InchiKey14: 67,
      stage3GlobalUniqueKeys: 59,
      stage3PerSuiteKeySum: 62,
      stage3HeavyAtomMismatches: 0,
      stage3HergKarimRows: 59,
      stage3OfficialAdmetGroupRows: 6,
      stage3Cyp2c19Rows: 2,
      intraTrainClearanceHep: datasetAudit.datasets['TDC::Clearance_Hepatocyte_AZ'].train_duplicates_merged,
      officialTestRowsAltered: 0,
    },
    affectedSplits,
    intraTrainSplits,
    chemicalExamples: [
      {
        id: 'tautomer',
        title: 'H-shift tautomer (2-hydroxypyrimidine ↔ 2-pyrimidone)',
        plainExplain: 'One hydrogen atom moves from oxygen to ring nitrogen in water. Text filters see two different strings, but the 14-character InChIKey core is identical.',
        smilesA: 'Oc1ccncn1',
        labelA: 'Enol form (O–H)',
        smilesB: 'O=c1cc[nH]cn1',
        labelB: 'Keto form (N–H)',
        inchiKey14: 'DNCYBUMDUBHIJZ',
        sourceNote: 'Live RDKit invariant in verify_openadmet.py',
      },
      {
        id: 'charge',
        title: 'Charge-state disguise (neutral P=O ↔ zwitterion P⁺–O⁻)',
        plainExplain: 'The same drug is written with formal charges in one file and neutral double bonds in another. Both share the exact same heavy-atom skeleton and InChIKey-14.',
        smilesA: 'CCOP(=O)(Sc1ccccc1)Sc1ccccc1',
        labelA: 'Neutral double bond (P=O)',
        smilesB: 'CCO[P+]([O-])(Sc1ccccc1)Sc1ccccc1',
        labelB: 'Charge-separated form (P⁺–O⁻)',
        inchiKey14: 'AWZOLILCOUMRDG',
        sourceNote: 'Live RDKit invariant in verify_openadmet.py',
      },
      {
        id: 'real_tdc',
        title: 'Real TDC split leak (CYP2C9_Veith & CYP2D6_Veith)',
        plainExplain: 'Found across official TDC train and test sets: deprotonated di-anion in one split, neutral dione tautomer in the other. Same 14-char connectivity core.',
        smilesA: 'N#Cc1cc2nc([O-])c([O-])nc2cc1[N+](=O)[O-]',
        labelA: 'Anionic form (O⁻)',
        smilesB: 'N#Cc1cc2[nH]c(=O)c(=O)[nH]c2cc1[N+](=O)[O-]',
        labelB: 'Neutral dione form (N–H / C=O)',
        inchiKey14: 'RPXVIAFEQBNEAX',
        sourceNote: 'Caught at Stage 3 in official TDC CYP2C9_Veith & CYP2D6_Veith',
      },
    ],
  },
  hillCalibration: {
    screeningConcUM: foldHill.screening_conc_uM,
    pC: foldHill.pC,
    assayFloorPic50: foldHill.assay_floor_pIC50,
    singleConcCompounds: 4376,
    inactiveLog2fcCutoff: -0.15,
    imputedStd: 0.55,
    cyp2d6DrcTrainMedian: 4.73,
    cyp2d6TestMedian: 2.31,
    testOverlap: {
      canonical: hillCal.test_canonical_overlap,
      connectivity: hillCal.test_connectivity_overlap,
      inchiKey14: hillCal.test_ik14_overlap,
    },
    drcOnlyMacro: cypDrcOnly.macro_summary.OpenADMET_PhysNet_Full,
    calibratedMacro: cypCalibrated.macro_summary.OpenADMET_PhysNet_Full,
    foldLocalMacro: foldHill.macro_summary_physnet_full,
    relDeltaMaePct: -32.6,
    relDeltaStRaePct: -30.6,
    isoforms: cypIsoforms,
    tdiAblation: {
      unitWeight: 1.0,
      putativeNegCyp2d6: hillCal.tdi_inactive_imputation.CYP2D6.n_putative_negative_imputed,
      putativeNegCyp3a4: hillCal.tdi_inactive_imputation.CYP3A4.n_putative_negative_imputed,
      augmentedMacro: cypTdi.macro_summary.OpenADMET_PhysNet_Full,
      augmentedMorganMacro: cypTdi.macro_summary.Morgan_LGBM,
      measuredOnlyMacro: cypTdiMeasured.macro_summary.OpenADMET_PhysNet_Full,
      measuredOnlyMorganMacro: cypTdiMeasured.macro_summary.Morgan_LGBM,
      cyp2d6DeltaMcc: cypTdiMeasured.paired_bootstrap_putative_aug_vs_measured_only.CYP2D6_is_TDI.putative_aug_minus_measured_mcc.delta,
      cyp2d6P: cypTdiMeasured.paired_bootstrap_putative_aug_vs_measured_only.CYP2D6_is_TDI.putative_aug_minus_measured_mcc.p_two_sided,
      cyp3a4DeltaMcc: cypTdiMeasured.paired_bootstrap_putative_aug_vs_measured_only.CYP3A4_is_TDI.putative_aug_minus_measured_mcc.delta,
      cyp3a4P: cypTdiMeasured.paired_bootstrap_putative_aug_vs_measured_only.CYP3A4_is_TDI.putative_aug_minus_measured_mcc.p_two_sided,
    },
  },
  endpoints29,
  challengeMacros: {
    pxrFull: pxrBench.targets.pEC50.models.OpenADMET_PhysNet_Full,
    expansionRxMacro: expBench.macro_summary.OpenADMET_PhysNet_Full,
    expansionRxMorgan: expBench.macro_summary.Morgan_LGBM,
    expansionRxMaplight: expBench.macro_summary.MapLight_GBDT,
  },
  headlineStats: {
    moleculeLevel: statAudit.molecule_level_summary,
    scaffoldCluster: statAudit.scaffold_cluster_summary,
    foldLocalSummary: {
      medianDirNormDelta: foldSvd.median_direction_normalized_delta,
      medianRawSignedDelta: foldSvd.median_raw_signed_delta_inductive_minus_transductive,
      nInductiveGeTransductive: foldSvd.n_inductive_ge_transductive,
      meanAbsDiff: foldSvd.mean_abs_diff,
      nonTdi27MeanAbsDiff: foldSvd.non_tdi_27_mean_abs_diff,
      winsVsBaselines: foldSvd.wins_vs_baselines_under_fold_inductive_svd,
      winsVsFoldLocalMaplight: foldSvd.wins_vs_fold_local_maplight,
    },
    controlledNeuralAblations: {
      chemeleonPhysWins,
      chemeleonPhysSuiteWins: 15,
      fmPhysWins,
      totalEndpoints: 29,
      totalSuites: 17,
    },
  },
  tdc5Seed: {
    officialTaskCount: officialTdc5Tasks.length,
    totalOfficialAdmetGroupTasks: 22,
    winsVsMatchedMaplight: officialTdc5Tasks.filter((t) => t.evalFull[0] > t.evalMaplight[0]).length,
    officialTasks: officialTdc5Tasks,
    hergCleanTrva: {
      evalFull: hergCleanRec.evaluate_many_full,
      exactMean4: hergCleanRec.exact_mean_4dec,
      exactStd4: hergCleanRec.exact_std_4dec,
      evalMaplight: hergCleanRec.evaluate_many_maplight,
      evalPhysOnly: hergCleanRec.evaluate_many_physonly,
      meanDeltaUnrounded: hergDelta.mean_delta_unrounded,
      nSeedsImproved: hergDelta.n_seeds_improved,
      wilcoxonP: hergDelta.wilcoxon_two_sided_p,
      rawIk14Overlap: '6/523',
      unionOverlap: '7/523',
      excisedTrainPerSeed: hergCleanRec.per_seed.map((s) => s.n_excised_train),
      excisedValidPerSeed: hergCleanRec.per_seed.map((s) => s.n_excised_valid),
      perSeedScores: hergCleanRec.per_seed.map((s) => s.test_score),
    },
  },
  physicsAndProteins: {
    descriptors2d3d: {
      featureCount: 144,
      totalMolecules: 48261,
      converged3d: 48016,
      convergencePct: 99.49,
    },
    quantumXtb: {
      featureCount: 28,
      version: 'GFN2-xTB v6.8.0',
      totalMolecules: 4233,
      converged: 4188,
      convergencePct: 98.94,
    },
    vinaDocking: {
      version: 'AutoDock Vina v1.2.7',
      totalAttempts: 7505,
      totalConverged: 7460,
      convergencePct: 99.40,
      proteinCount: 6,
    },
    proteins: [
      {
        pdb: '7CN1',
        name: 'Human hERG K⁺ Channel',
        method: '3.7 Å cryo-EM',
        pocketNotes: 'Central pore cavity (Tyr652 / Phe656 tetramer)',
        attempts: 637,
        converged: 631,
        convergencePct: 99.06,
        zeroShotStat: `Test AUROC ${mechAudit.hERG_biophysics_7CN1_test_only.vina_7cn1_affinity.univariate_auroc.toFixed(4)} (n = 132) · Pooled ${mechAudit.hERG_biophysics_7CN1.vina_7cn1_affinity.univariate_auroc.toFixed(4)} (n = 635)`,
        pValue: '7.01×10⁻³ / 9.93×10⁻¹²',
        rawMetric: mechAudit.hERG_biophysics_7CN1_test_only.vina_7cn1_affinity.univariate_auroc,
        pooledMetric: mechAudit.hERG_biophysics_7CN1.vina_7cn1_affinity.univariate_auroc,
      },
      {
        pdb: '4D6Z',
        name: 'Human CYP3A4 + Heme',
        method: '1.93 Å X-ray',
        pocketNotes: 'Heme Fe + Phe304 / Arg212 / Ser119 flexible pocket',
        attempts: 2775,
        converged: 2750,
        convergencePct: 99.10,
        zeroShotStat: `Bulk-lipo ρ = +${mechAudit.OpenADMET_CYP_blind_test_physics.CYP3A4_vs_bulk_lipo.spearman_rho.toFixed(4)} · Heme N +${mechAudit.OpenADMET_CYP_blind_test_physics.CYP3A4_vs_unhindered_heme_N.spearman_rho.toFixed(4)} · Vina ${mechAudit.OpenADMET_CYP_blind_test_physics.CYP3A4_vs_vina_4d6z_aff.spearman_rho.toFixed(4)}`,
        pValue: '1.12×10⁻⁴⁷ / 4.00×10⁻²⁰',
        rawMetric: mechAudit.OpenADMET_CYP_blind_test_physics.CYP3A4_vs_bulk_lipo.spearman_rho,
      },
      {
        pdb: '4WNU',
        name: 'Human CYP2D6 + Heme',
        method: '2.26 Å X-ray',
        pocketNotes: 'Heme Fe + acidic Asp301 / Glu216 salt-bridge anchor',
        attempts: 1414,
        converged: 1407,
        convergencePct: 99.50,
        zeroShotStat: `Cationic lipo ρ = +${mechAudit.OpenADMET_CYP_blind_test_physics.CYP2D6_vs_cationic_lipo.spearman_rho.toFixed(4)} · Basic pKa +${mechAudit.OpenADMET_CYP_blind_test_physics.CYP2D6_vs_basic_pka.spearman_rho.toFixed(4)} · Vina ${mechAudit.OpenADMET_CYP_blind_test_physics.CYP2D6_vs_vina_4wnu_aff.spearman_rho.toFixed(4)}`,
        pValue: '1.37×10⁻¹⁹ / 3.42×10⁻⁵',
        rawMetric: mechAudit.OpenADMET_CYP_blind_test_physics.CYP2D6_vs_cationic_lipo.spearman_rho,
      },
      {
        pdb: '1R9O',
        name: 'Human CYP2C9 + Heme',
        method: '2.00 Å X-ray',
        pocketNotes: 'Heme Fe + Arg108 / Phe114 / Phe476 polar-aromatic shelf',
        attempts: 1416,
        converged: 1409,
        convergencePct: 99.51,
        zeroShotStat: `Est. LogD7.4 ρ = +${mechAudit.OpenADMET_CYP_blind_test_physics.CYP2C9_vs_est_logd74.spearman_rho.toFixed(4)} · Vina ${mechAudit.OpenADMET_CYP_blind_test_physics.CYP2C9_vs_vina_1r9o_aff.spearman_rho.toFixed(4)}`,
        pValue: '3.95×10⁻⁴⁴ / 3.64×10⁻²⁷',
        rawMetric: mechAudit.OpenADMET_CYP_blind_test_physics.CYP2C9_vs_est_logd74.spearman_rho,
      },
      {
        pdb: '2HI4',
        name: 'Human CYP1A2 + Heme',
        method: '1.95 Å X-ray',
        pocketNotes: 'Narrow planar slot (Phe226 / Phe125 / Thr124)',
        attempts: 750,
        converged: 750,
        convergencePct: 100.0,
        zeroShotStat: `Planarity ρ = +${mechAudit.OpenADMET_CYP_blind_test_physics.CYP1A2_vs_planarity.spearman_rho.toFixed(4)} · Vina ${mechAudit.OpenADMET_CYP_blind_test_physics.CYP1A2_vs_vina_2hi4_aff.spearman_rho.toFixed(4)}`,
        pValue: '1.67×10⁻⁶³ / 2.08×10⁻¹¹',
        rawMetric: mechAudit.OpenADMET_CYP_blind_test_physics.CYP1A2_vs_planarity.spearman_rho,
      },
      {
        pdb: '1M13',
        name: 'Human PXR Ligand Domain',
        method: '2.15 Å X-ray',
        pocketNotes: 'Large hydrophobic dome (His407 / Gln285 / Ser247 / Trp299)',
        attempts: 513,
        converged: 513,
        convergencePct: 100.0,
        zeroShotStat: `Hydrophobic bulk ρ = +${mechAudit.OpenADMET_PXR_1M13_physics.pxr_hydrophobic_bulk.spearman_rho.toFixed(4)} · Vina ${mechAudit.OpenADMET_PXR_1M13_physics.vina_1m13_aff.spearman_rho.toFixed(4)}`,
        pValue: '8.71×10⁻⁵² / 2.14×10⁻⁸',
        rawMetric: mechAudit.OpenADMET_PXR_1M13_physics.pxr_hydrophobic_bulk.spearman_rho,
      },
    ],
    negativeResults: {
      cyp3a4TdiQm: {
        n: mechAudit.OpenADMET_CYP3A4_TDI_QM_physics.n_tdi_alerts.n,
        nPos: mechAudit.OpenADMET_CYP3A4_TDI_QM_physics.n_tdi_alerts.n_pos,
        alertsAuroc: mechAudit.OpenADMET_CYP3A4_TDI_QM_physics.n_tdi_alerts.univariate_auroc,
        alertsP: mechAudit.OpenADMET_CYP3A4_TDI_QM_physics.n_tdi_alerts.mannwhitney_p,
        gapAuroc: mechAudit.OpenADMET_CYP3A4_TDI_QM_physics.xtb_gap_ev.univariate_auroc,
        gapP: mechAudit.OpenADMET_CYP3A4_TDI_QM_physics.xtb_gap_ev.mannwhitney_p,
        fMinusAuroc: mechAudit.OpenADMET_CYP3A4_TDI_QM_physics.xtb_f_minus_max.univariate_auroc,
        fMinusP: mechAudit.OpenADMET_CYP3A4_TDI_QM_physics.xtb_f_minus_max.mannwhitney_p,
        gSolvAuroc: mechAudit.OpenADMET_CYP3A4_TDI_QM_physics.xtb_gsolv_kcal.univariate_auroc,
        gSolvP: mechAudit.OpenADMET_CYP3A4_TDI_QM_physics.xtb_gsolv_kcal.mannwhitney_p,
      },
      siriusT3Pka: {
        nBases: mechAudit.OpenADMET_SiriusT3_pKa_validation.n_unique_monoprotic_bases,
        basesSpearman: mechAudit.OpenADMET_SiriusT3_pKa_validation.bases_spearman,
        basesMae: mechAudit.OpenADMET_SiriusT3_pKa_validation.bases_mae,
        nAcids: mechAudit.OpenADMET_SiriusT3_pKa_validation.n_unique_monoprotic_acids,
        acidsSpearman: mechAudit.OpenADMET_SiriusT3_pKa_validation.acids_spearman,
        acidsMae: mechAudit.OpenADMET_SiriusT3_pKa_validation.acids_mae,
      },
    },
  },
};

const outDir = path.join(WEB_DIR, 'src/data');
fs.mkdirSync(outDir, { recursive: true });
const outPath = path.join(outDir, 'openadmetData.json');
fs.writeFileSync(outPath, `${JSON.stringify(output, null, 2)}\n`);
console.log(`Generated ${outPath} (${endpoints29.length} curated endpoints, ${officialTdc5Tasks.length} official 5-seed tasks, ${cypIsoforms.length} Hill CYP isoforms)`);
