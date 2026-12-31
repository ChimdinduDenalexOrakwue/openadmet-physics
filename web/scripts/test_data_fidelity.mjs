import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { computeFloorCutoffPct, evalHillCurve } from '../src/data/hillMath.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, '..');
const STANDALONE_ROOT = path.resolve(WEB_DIR, '..');
const WORKSPACE_ROOT = path.resolve(WEB_DIR, '../openadmet');
const SRC_ROOT = fs.existsSync(path.join(STANDALONE_ROOT, 'results/benchmark_summary.json'))
  ? STANDALONE_ROOT
  : WORKSPACE_ROOT;

const readJson = (absPath) => JSON.parse(fs.readFileSync(absPath, 'utf8'));
const readSrcJson = (relPath) => readJson(path.join(SRC_ROOT, relPath));

function approxEq(a, b, tol = 1e-4, label = '') {
  assert.ok(
    Math.abs(a - b) <= tol,
    `${label}: expected ${a} within ${tol} of ${b} (diff=${Math.abs(a - b)})`
  );
}

console.log('=== OpenADMET-PhysNet Web App Data Fidelity & Hygiene Audit ===');

const data = readJson(path.join(WEB_DIR, 'src/data/openadmetData.json'));
const bs = readSrcJson('results/benchmark_summary.json');
const tdc5 = readSrcJson('results/tdc_5seed_results.json');
const foldSvd = readSrcJson('results/fold_inductive_svd_sensitivity.json');
const foldHill = readSrcJson('results/fold_local_hill_params.json');
const mech = readSrcJson('results/mechanistic_physics_audit.json');
const stat = readSrcJson('results/statistical_sensitivity_audit.json');
const audit = readSrcJson('data/curated/dataset_audit.json');
const hillCal = readSrcJson('data/curated/openadmet_cyp_hill_calibration.json');
const drcOnly = readSrcJson('results/per_benchmark/openadmet__cyp_inhibition_drc_only.json');
const cypCal = readSrcJson('results/per_benchmark/openadmet__cyp_inhibition.json');
const cypFoldLocalHill = readSrcJson('results/per_benchmark/openadmet__cyp_inhibition_fold_local_inductive.json');
const cypTdi = readSrcJson('results/per_benchmark/openadmet__cyp_tdi.json');
const cypTdiMeas = readSrcJson('results/per_benchmark/openadmet__cyp_tdi_measured_only.json');

// 1. Verify all 29 curated endpoints AND all 29 fold-local SVD deltas
assert.equal(data.endpoints29.length, 29, 'Must embed exactly 29 curated endpoints');
let nChemeleonLift = 0;
let nFmLift = 0;
for (const ep of data.endpoints29) {
  const srcTarget = bs.benchmarks[ep.tag]?.targets?.[ep.target];
  assert.ok(srcTarget, `Missing benchmark_summary entry for ${ep.tag}::${ep.target}`);
  const m = srcTarget.models;
  const pb = srcTarget.paired_bootstrap_vs_baselines;
  approxEq(ep.scores.full, m.OpenADMET_PhysNet_Full.test, 1e-6, `${ep.id} full`);
  approxEq(ep.scores.ci95[0], m.OpenADMET_PhysNet_Full.ci_95[0], 1e-6, `${ep.id} ci_low`);
  approxEq(ep.scores.ci95[1], m.OpenADMET_PhysNet_Full.ci_95[1], 1e-6, `${ep.id} ci_high`);
  approxEq(ep.scores.morgan, m.Morgan_LGBM.test, 1e-6, `${ep.id} morgan`);
  approxEq(ep.scores.maplight, m.MapLight_GBDT.test, 1e-6, `${ep.id} maplight`);
  approxEq(ep.scores.fmPure, m.FM_Pure_MLP.test, 1e-6, `${ep.id} fmPure`);
  approxEq(ep.scores.chemeleonPure, m.CheMeleon_DMPNN_Pure.test, 1e-6, `${ep.id} chemeleonPure`);
  approxEq(ep.scores.physOnly, m.Physics_Only_CatBoost.test, 1e-6, `${ep.id} physOnly`);
  approxEq(ep.scores.fmPhys, m.FM_Physics_MLP.test, 1e-6, `${ep.id} fmPhys`);
  approxEq(ep.scores.chemeleonPhys, m.CheMeleon_DMPNN_Physics.test, 1e-6, `${ep.id} chemeleonPhys`);

  approxEq(ep.pTwoSided.morgan, pb.vs_Morgan_LGBM.p_two_sided, 1e-6, `${ep.id} p morgan`);
  approxEq(ep.pTwoSided.maplight, pb.vs_MapLight_GBDT.p_two_sided, 1e-6, `${ep.id} p maplight`);
  approxEq(ep.pTwoSided.fmPure, pb.vs_FM_Pure_MLP.p_two_sided, 1e-6, `${ep.id} p fm`);
  approxEq(ep.pTwoSided.chemeleonPure, pb.vs_CheMeleon_DMPNN_Pure.p_two_sided, 1e-6, `${ep.id} p chemeleon`);

  approxEq(ep.pHolm116.morgan, pb.vs_Morgan_LGBM.p_holm_116, 1e-6, `${ep.id} h116 morgan`);
  approxEq(ep.pHolm116.maplight, pb.vs_MapLight_GBDT.p_holm_116, 1e-6, `${ep.id} h116 maplight`);
  approxEq(ep.pHolm116.fmPure, pb.vs_FM_Pure_MLP.p_holm_116, 1e-6, `${ep.id} h116 fm`);
  approxEq(ep.pHolm116.chemeleonPure, pb.vs_CheMeleon_DMPNN_Pure.p_holm_116, 1e-6, `${ep.id} h116 chemeleon`);

  const fl = foldSvd.benchmarks[ep.tag]?.targets?.[ep.target];
  assert.ok(fl, `Missing fold_inductive_svd entry for ${ep.tag}::${ep.target}`);
  approxEq(ep.foldLocal.fullTest, fl.fold_inductive_svd_test, 1e-6, `${ep.id} foldLocal full`);
  approxEq(ep.foldLocal.maplightTest, fl.fold_local_maplight_test, 1e-6, `${ep.id} foldLocal maplight`);
  approxEq(ep.foldLocal.dirNormDelta, fl.delta_inductive_minus_transductive, 1e-6, `${ep.id} dirNormDelta`);
  approxEq(ep.foldLocal.rawSignedDelta, fl.raw_signed_delta_inductive_minus_transductive, 1e-6, `${ep.id} rawDelta`);

  if (ep.higherIsBetter ? ep.scores.chemeleonPhys > ep.scores.chemeleonPure : ep.scores.chemeleonPhys < ep.scores.chemeleonPure) {
    nChemeleonLift++;
  }
  if (ep.higherIsBetter ? ep.scores.fmPhys > ep.scores.fmPure : ep.scores.fmPhys < ep.scores.fmPure) {
    nFmLift++;
  }
}

assert.equal(nChemeleonLift, 22, 'CheMeleon+Physics must improve 22/29 endpoints');
assert.equal(nFmLift, 21, 'Multi-FM+Physics must improve 21/29 endpoints');
assert.equal(data.headlineStats.moleculeLevel.vs_Morgan_LGBM.wins, '28/29');
assert.equal(data.headlineStats.moleculeLevel.vs_Morgan_LGBM['holm_116_p_lt_0.05'], 18);
assert.equal(data.headlineStats.moleculeLevel.vs_CheMeleon_DMPNN_Pure.wins, '28/29');
assert.equal(data.headlineStats.moleculeLevel.vs_CheMeleon_DMPNN_Pure['holm_116_p_lt_0.05'], 12);
assert.equal(data.headlineStats.moleculeLevel.vs_MapLight_GBDT.wins, '27/29');
assert.equal(data.headlineStats.moleculeLevel.vs_MapLight_GBDT['holm_116_p_lt_0.05'], 9);
assert.equal(data.headlineStats.moleculeLevel.vs_FM_Pure_MLP.wins, '23/29');
assert.equal(data.headlineStats.moleculeLevel.vs_FM_Pure_MLP['holm_116_p_lt_0.05'], 11);
assert.deepEqual(data.headlineStats.moleculeLevel, stat.molecule_level_summary);

approxEq(data.headlineStats.foldLocalSummary.medianDirNormDelta, 0.0004, 1e-6, 'fold-local dir-norm median');
approxEq(data.headlineStats.foldLocalSummary.medianRawSignedDelta, -0.0003, 1e-6, 'fold-local raw median');
assert.equal(data.headlineStats.foldLocalSummary.nInductiveGeTransductive, 20);
assert.equal(data.headlineStats.foldLocalSummary.winsVsFoldLocalMaplight, '28/29');
console.log('✓ Verified all 29 curated endpoints, bootstrap CIs, Holm-116 counts, neural ablations (22/29, 21/29), and all 29 fold-local SVD deltas');

// 2. Verify all 10 official 5-seed PyTDC tasks + separated hERG clean_trva ablation
assert.equal(data.tdc5Seed.officialTasks.length, 10, 'Must embed all 10 official 5-seed PyTDC tasks');
assert.equal(data.tdc5Seed.winsVsMatchedMaplight, 10, 'Must verify 10/10 wins vs matched 5-seed MapLight');
for (const task of data.tdc5Seed.officialTasks) {
  const src = tdc5.official_unmodified[task.tdcName];
  assert.ok(src, `Missing official_unmodified entry for ${task.tdcName}`);
  assert.deepEqual(task.evalFull, src.evaluate_many_full, `${task.tdcName} evalFull`);
  assert.deepEqual(task.evalMaplight, src.evaluate_many_maplight, `${task.tdcName} evalMaplight`);
  assert.deepEqual(task.evalPhysOnly, src.evaluate_many_physonly, `${task.tdcName} evalPhysOnly`);
  approxEq(task.exactMean4, src.exact_mean_4dec, 1e-6, `${task.tdcName} exactMean4`);
  approxEq(task.exactStd4, src.exact_std_4dec, 1e-6, `${task.tdcName} exactStd4`);
}
const hergCleanSrc = tdc5.zero_leakage_trva_ablation.hERG;
const hergDeltaSrc = tdc5.protocol_summary.herg_clean_trva_vs_official;
assert.deepEqual(data.tdc5Seed.hergCleanTrva.evalFull, hergCleanSrc.evaluate_many_full);
assert.deepEqual(data.tdc5Seed.hergCleanTrva.evalFull, [0.871, 0.007]);
approxEq(data.tdc5Seed.hergCleanTrva.exactMean4, 0.8713, 1e-6);
approxEq(data.tdc5Seed.hergCleanTrva.exactStd4, 0.0068, 1e-6);
approxEq(data.tdc5Seed.hergCleanTrva.meanDeltaUnrounded, hergDeltaSrc.mean_delta_unrounded, 1e-6);
approxEq(data.tdc5Seed.hergCleanTrva.wilcoxonP, 0.1875, 1e-6);
console.log('✓ Verified all 10 official 5-seed PyTDC tasks + separated hERG clean_trva ablation (0.871 ± 0.007, p = 0.1875)');

// 3. Verify Hill CYP metrics, all 20 fold-local Hill params, and CYP_TDI measured-only ablation
const hc = data.hillCalibration;
approxEq(hc.drcOnlyMacro.macro_mae, drcOnly.macro_summary.OpenADMET_PhysNet_Full.macro_mae, 1e-6, 'DRC-only Macro MAE');
approxEq(hc.drcOnlyMacro.macro_mae, 0.9890, 1e-6);
approxEq(hc.calibratedMacro.macro_mae, cypCal.macro_summary.OpenADMET_PhysNet_Full.macro_mae, 1e-6, 'Hill Macro MAE');
approxEq(hc.calibratedMacro.macro_mae, 0.6661, 1e-6);
approxEq(hc.foldLocalMacro.macro_mae, foldHill.macro_summary_physnet_full.macro_mae, 1e-6, 'Fold-local Hill MAE');
approxEq(hc.foldLocalMacro.macro_mae, 0.6655, 1e-6);
approxEq(hc.drcOnlyMacro.macro_st_rae, 0.8167, 1e-6);
approxEq(hc.calibratedMacro.macro_st_rae, 0.5665, 1e-6);
approxEq(hc.drcOnlyMacro.macro_spearman, 0.6864, 1e-6);
approxEq(hc.calibratedMacro.macro_spearman, 0.7417, 1e-6);
approxEq(hc.drcOnlyMacro.macro_r2, 0.1206, 1e-6);
approxEq(hc.calibratedMacro.macro_r2, 0.5646, 1e-6);

let totalFoldFits = 0;
assert.equal(hc.isoforms.length, 4, 'Must embed all 4 CYP isoforms');
const foldLocalIsoMaes = [];
for (const iso of hc.isoforms) {
  const srcFlIso = cypFoldLocalHill.targets[iso.target]?.models?.OpenADMET_PhysNet_Full;
  assert.ok(srcFlIso, `Missing fold-local Hill target ${iso.target}`);
  approxEq(iso.foldLocalTestMae, srcFlIso.test, 1e-6, `${iso.isoform} fold-local Hill MAE`);
  if (iso.isoform === 'CYP2D6') {
    approxEq(iso.foldLocalTestMae, 0.8192, 1e-6, 'CYP2D6 true fold-local Hill MAE must be 0.8192');
  }
  foldLocalIsoMaes.push(iso.foldLocalTestMae);

  const srcFolds = foldHill.fold_local_hill_parameters[iso.isoform];
  assert.equal(iso.folds.length, 5, `${iso.isoform} must have 5 fold-local Hill fits`);
  for (let i = 0; i < 5; i++) {
    const f = iso.folds[i];
    const sf = srcFolds[i];
    assert.equal(f.fold, sf.fold);
    assert.equal(f.nFitDrc, sf.n_fit_drc);
    approxEq(f.b, sf.params_b_delta_slope[0], 1e-6, `${iso.isoform} F${i} b`);
    approxEq(f.delta, sf.params_b_delta_slope[1], 1e-6, `${iso.isoform} F${i} delta`);
    approxEq(f.slope, sf.params_b_delta_slope[2], 1e-6, `${iso.isoform} F${i} slope`);
    approxEq(f.trainFoldFitMae, sf.train_fold_fit_mae, 1e-6, `${iso.isoform} F${i} mae`);
    totalFoldFits++;
  }
}
const meanFoldLocalIsoMae = foldLocalIsoMaes.reduce((a, b) => a + b, 0) / foldLocalIsoMaes.length;
assert.equal(
  Math.round(meanFoldLocalIsoMae * 10000) / 10000,
  0.6655,
  `Mean of 4 fold-local Hill isoform MAEs (${meanFoldLocalIsoMae}) must round to 0.6655`
);
approxEq(
  cypFoldLocalHill.macro_summary.OpenADMET_PhysNet_Full.macro_mae,
  0.6655,
  1e-6,
  'Fold-local Hill archive macro MAE'
);
assert.equal(totalFoldFits, 20, 'Must verify all 20 fold-local Hill parameter triples');

approxEq(hc.tdiAblation.augmentedMacro.macro_mcc, cypTdi.macro_summary.OpenADMET_PhysNet_Full.macro_mcc, 1e-6);
approxEq(hc.tdiAblation.augmentedMacro.macro_mcc, 0.3263, 1e-6);
approxEq(hc.tdiAblation.measuredOnlyMacro.macro_mcc, cypTdiMeas.macro_summary.OpenADMET_PhysNet_Full.macro_mcc, 1e-6);
approxEq(hc.tdiAblation.measuredOnlyMacro.macro_mcc, 0.2266, 1e-6);
assert.equal(hc.tdiAblation.unitWeight, 1.0);
assert.equal(hc.tdiAblation.putativeNegCyp2d6, hillCal.tdi_inactive_imputation.CYP2D6.n_putative_negative_imputed);
assert.equal(hc.tdiAblation.putativeNegCyp3a4, hillCal.tdi_inactive_imputation.CYP3A4.n_putative_negative_imputed);

// 3b. Exhaustive 2,020-point (4 isoforms x 5 folds x 101 slider positions) Hill floor boundary check
const hillConstants = {
  pC: hc.pC,
  assayFloorPic50: hc.assayFloorPic50,
  inactiveLog2fcCutoff: hc.inactiveLog2fcCutoff,
};
let hillGridPoints = 0;
for (const iso of hc.isoforms) {
  for (const f of iso.folds) {
    const floorCutoffPct = computeFloorCutoffPct(f.b, f.delta, f.slope, hillConstants);
    assert.ok(
      Number.isFinite(floorCutoffPct) && floorCutoffPct > 0 && floorCutoffPct < 100,
      `${iso.isoform} F${f.fold} invalid floorCutoffPct=${floorCutoffPct}`
    );
    for (let inhPct = 0; inhPct <= 100; inhPct++) {
      const res = evalHillCurve(inhPct, f.b, f.delta, f.slope, true, hillConstants);
      assert.equal(
        inhPct <= floorCutoffPct,
        res.isFloor,
        `Floor zone mismatch at ${iso.isoform} F${f.fold} ${inhPct}% (floorCutoffPct=${floorCutoffPct.toFixed(6)}, isFloor=${res.isFloor}, pIC50=${res.pIC50})`
      );
      hillGridPoints++;
    }
    if (iso.isoform === 'CYP1A2' && f.fold === 1) {
      const res12 = evalHillCurve(12, f.b, f.delta, f.slope, true, hillConstants);
      const res13 = evalHillCurve(13, f.b, f.delta, f.slope, true, hillConstants);
      assert.ok(12 <= floorCutoffPct, `CYP1A2 F1 12% must be <= floorCutoffPct (${floorCutoffPct})`);
      assert.equal(res12.isFloor, true, 'CYP1A2 F1 12% must be on assay floor');
      approxEq(res12.pIC50, hc.assayFloorPic50, 1e-6, 'CYP1A2 F1 12% pIC50');
      assert.ok(13 > floorCutoffPct, `CYP1A2 F1 13% must be > floorCutoffPct (${floorCutoffPct})`);
      assert.equal(res13.isFloor, false, 'CYP1A2 F1 13% must be active blocker');
    }
  }
}
assert.equal(hillGridPoints, 2020, 'Must exhaustively check all 4 x 5 x 101 = 2,020 Hill slider positions');
const hillWorkbenchSrc = fs.readFileSync(path.join(WEB_DIR, 'src/components/HillWorkbenchSection.tsx'), 'utf8');
assert.ok(
  hillWorkbenchSrc.includes('computeFloorCutoffPct') && hillWorkbenchSrc.includes('toX(floorCutoffPct)'),
  'HillWorkbenchSection.tsx must compute fold-specific floorCutoffPct and position the SVG divider at toX(floorCutoffPct)'
);
assert.ok(
  !hillWorkbenchSrc.includes('toX(cutoffPct)'),
  'HillWorkbenchSection.tsx must not use static toX(cutoffPct)'
);
console.log('✓ Verified CYP Hill calibration (0.9890 -> 0.6661, fold-local 0.6655), all 20 fold-local Hill fits, 2,020/2,020 exact floor-boundary agreement (incl. CYP1A2 F1 12%), and CYP_TDI measured-only ablation (0.3263 -> 0.2266)');

// 4. Verify exact 143 / 12 / 64 / 67 / 59 leak counts, 6 splits for 67 Stage-3 vs 7 splits for all 143, and 0/0/0 post-clean
const lk = data.leakageAudit;
assert.equal(lk.summary.totalRemovedTrainRows, 143);
assert.equal(lk.summary.affectedSplitCount, 7, 'All 143 removed rows must span exactly 7 TDC splits');
assert.equal(lk.summary.stage3AffectedSplitCount, 6, 'The 67 shifted-hydrogen/charge matches must span exactly 6 TDC splits');
assert.equal(lk.affectedSplits.length, 7);
assert.equal(
  lk.affectedSplits.filter((sp) => sp.stage3 > 0).length,
  6,
  'Exactly 6 TDC splits have shifted-hydrogen/charge (Stage 3) matches (CYP1A2_Veith has 0)'
);
assert.equal(lk.summary.stage1Canonical, 12);
assert.equal(lk.summary.stage2Connectivity, 64);
assert.equal(lk.summary.stage3InchiKey14, 67);
assert.equal(lk.summary.stage3GlobalUniqueKeys, 59);
assert.equal(lk.summary.stage3PerSuiteKeySum, 62);
assert.equal(lk.summary.stage3HeavyAtomMismatches, 0);
assert.equal(lk.summary.stage3HergKarimRows, 59);
assert.equal(lk.summary.stage3OfficialAdmetGroupRows, 6);
assert.equal(lk.summary.intraTrainClearanceHep, 153);
assert.equal(lk.summary.officialTestRowsAltered, 0);
let sumS1 = 0;
let sumS2 = 0;
let sumS3 = 0;
let sumRem = 0;
for (const sp of lk.affectedSplits) {
  const srcAud = audit.datasets[sp.key];
  assert.ok(srcAud, `Missing dataset_audit for ${sp.key}`);
  assert.equal(sp.totalRemoved, srcAud.removed_train_leak_rows);
  assert.equal(sp.stage1 + sp.stage2 + sp.stage3, sp.totalRemoved);
  assert.equal(srcAud.post_clean_exact_smiles_overlap, 0);
  assert.equal(srcAud.post_clean_connectivity_overlap, 0);
  assert.equal(srcAud.post_clean_ik14_overlap, 0);
  sumS1 += sp.stage1;
  sumS2 += sp.stage2;
  sumS3 += sp.stage3;
  sumRem += sp.totalRemoved;
}
assert.equal(sumS1, 12);
assert.equal(sumS2, 64);
assert.equal(sumS3, 67);
assert.equal(sumRem, 143);
console.log('✓ Verified exact 3-stage leakage audit (12 + 64 + 67 = 143; 59 global S3 keys; 153 Clearance_Hepatocyte_AZ intra-train duplicates)');

// 5. Verify Multi-scale physics & mechanistic audit numbers
assert.equal(data.physicsAndProteins.descriptors2d3d.totalMolecules, 48261);
approxEq(data.physicsAndProteins.descriptors2d3d.convergencePct, 99.49, 1e-4);
assert.equal(data.physicsAndProteins.quantumXtb.totalMolecules, 4233);
approxEq(data.physicsAndProteins.quantumXtb.convergencePct, 98.94, 1e-4);
assert.equal(data.physicsAndProteins.vinaDocking.totalAttempts, 7505);
assert.equal(data.physicsAndProteins.vinaDocking.totalConverged, 7460);
approxEq(data.physicsAndProteins.vinaDocking.convergencePct, 99.40, 1e-4);
assert.deepEqual(
  data.physicsAndProteins.proteins.map((p) => p.pdb),
  ['7CN1', '4D6Z', '4WNU', '1R9O', '2HI4', '1M13']
);
approxEq(
  data.physicsAndProteins.proteins[0].rawMetric,
  mech.hERG_biophysics_7CN1_test_only.vina_7cn1_affinity.univariate_auroc,
  1e-6
);
approxEq(
  data.physicsAndProteins.negativeResults.cyp3a4TdiQm.gapAuroc,
  mech.OpenADMET_CYP3A4_TDI_QM_physics.xtb_gap_ev.univariate_auroc,
  1e-6
);
assert.equal(data.physicsAndProteins.negativeResults.cyp3a4TdiQm.n, 750);
assert.equal(data.physicsAndProteins.negativeResults.cyp3a4TdiQm.nPos, 232);
approxEq(data.physicsAndProteins.negativeResults.cyp3a4TdiQm.gapAuroc, 0.4406, 1e-6);
approxEq(data.physicsAndProteins.negativeResults.cyp3a4TdiQm.fMinusAuroc, 0.4460, 1e-6);
approxEq(data.physicsAndProteins.negativeResults.cyp3a4TdiQm.gSolvAuroc, 0.4542, 1e-6);
approxEq(data.physicsAndProteins.negativeResults.cyp3a4TdiQm.alertsAuroc, 0.5556, 1e-6);
assert.equal(data.physicsAndProteins.negativeResults.siriusT3Pka.nBases, 314);
approxEq(
  data.physicsAndProteins.negativeResults.siriusT3Pka.basesMae,
  mech.OpenADMET_SiriusT3_pKa_validation.bases_mae,
  1e-6
);
approxEq(data.physicsAndProteins.negativeResults.siriusT3Pka.basesMae, 2.996, 1e-6);
assert.equal(data.physicsAndProteins.negativeResults.siriusT3Pka.nAcids, 192);
approxEq(
  data.physicsAndProteins.negativeResults.siriusT3Pka.acidsMae,
  mech.OpenADMET_SiriusT3_pKa_validation.acids_mae,
  1e-6
);
approxEq(data.physicsAndProteins.negativeResults.siriusT3Pka.acidsMae, 3.415, 1e-6);
console.log('✓ Verified multi-scale physics counts, 6 human PDB structures, and negative-result audit metrics');

// 6. Static Hygiene Audit: Concept DOI 24733473 (0 v1 24733474), 0 PII, 0 placeholder affiliation, radius <= 4px, clipboard rejection handling
const srcFiles = [];
function collectFiles(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (['node_modules', 'dist'].includes(entry.name)) continue;
      collectFiles(full);
    } else if (/\.(js|ts|tsx|css|html|json)$/.test(entry.name)) {
      srcFiles.push(full);
    }
  }
}
collectFiles(path.join(WEB_DIR, 'src'));
srcFiles.push(path.join(WEB_DIR, 'index.html'));

const forbidden = [
  { re: new RegExp(['', 'Users', ''].join('/')), label: 'local home path (/Users/)' },
  { re: new RegExp(['', 'home', ''].join('/')), label: 'local home path (/home/)' },
  { re: new RegExp(['Independent', 'Researcher'].join(' '), 'i'), label: 'placeholder affiliation' },
  { re: /@[a-z0-9.-]+\.(com|edu|org|io)/i, label: 'personal email' },
  { re: new RegExp(['24733', '474'].join('')), label: 'pinned v1 Zenodo DOI 24733474 (must use Concept DOI 24733473)' },
  { re: /n\s*=\s*398/i, label: 'stale CYP3A4_TDI sample size (n = 398; must use dynamic n = 750)' },
  { re: /0\.4328/, label: 'stale CYP3A4_TDI QM AUROC (0.4328; must use dynamic 0.4406–0.4542)' },
  { re: /0\.4530/, label: 'stale CYP3A4_TDI QM AUROC (0.4530; must use dynamic 0.4406–0.4542)' },
  { re: /1\.430/, label: 'stale SiriusT3 bases MAE (1.430; must use dynamic 2.996)' },
  { re: /1\.544/, label: 'stale SiriusT3 acids MAE (1.544; must use dynamic 3.415)' },
  { re: /Safe Zone/i, label: 'inaccurate clinical-safety assay-floor label ("Safe Zone")' },
  { re: /\bsafe drugs\b/i, label: 'inaccurate assay-floor label ("safe drugs")' },
  { re: /\bsafe-drug\b/i, label: 'inaccurate assay-floor label ("safe-drug")' },
  { re: /Risky Zone/i, label: 'inaccurate assay-floor label ("Risky Zone")' },
  { re: /2\.28%/, label: 'retracted 3D chiral MLM claim (2.28%)' },
  { re: /82\.7%/, label: 'retracted 3D chiral separation claim (82.7%)' },
  { re: /393 stereoisomer/i, label: 'retracted 393 stereoisomer chiral claim' },
  { re: /\+0\.07%/, label: 'retracted Bayesian LogD (+0.07%) claim' },
  { re: /Inverse-variance blending/i, label: 'retracted Bayesian inverse-variance blending claim' },
];

for (const file of srcFiles) {
  const content = fs.readFileSync(file, 'utf8');
  for (const { re, label } of forbidden) {
    assert.ok(!re.test(content), `Forbidden ${label} found in ${path.relative(WEB_DIR, file)}`);
  }
}

const typesSrc = fs.readFileSync(path.join(WEB_DIR, 'src/data/types.ts'), 'utf8');
assert.ok(
  typesSrc.includes('https://doi.org/10.5281/zenodo.24733473'),
  'src/data/types.ts must point CONCEPT_DOI_URL to https://doi.org/10.5281/zenodo.24733473'
);

const qsSrc = fs.readFileSync(path.join(WEB_DIR, 'src/components/QuickstartAndFooter.tsx'), 'utf8');
assert.ok(qsSrc.includes('Copy failed'), 'QuickstartAndFooter.tsx must handle clipboard rejection with "Copy failed"');
assert.ok(qsSrc.includes('uv venv --python 3.12 .venv-tdc'), 'QuickstartAndFooter.tsx must include exact Python 3.12 clean-venv replay');
assert.ok(
  qsSrc.includes('git clone https://github.com/ChimdinduDenalexOrakwue/openadmet-physics.git && cd openadmet-physics') &&
    qsSrc.includes('openadmet-physics inspect'),
  'QuickstartAndFooter.tsx must clone repo before running openadmet-physics inspect'
);
assert.ok(qsSrc.includes('ORCID 0009-0003-9851-042X'), 'Footer must include author ORCID');
assert.ok(
  qsSrc.includes('physicsAndProteins.negativeResults') &&
    qsSrc.includes('cyp3a4TdiQm') &&
    qsSrc.includes('siriusT3Pka'),
  'QuickstartAndFooter.tsx must bind Limits drawer negative results dynamically to data.physicsAndProteins.negativeResults'
);

const leakSrc = fs.readFileSync(path.join(WEB_DIR, 'src/components/LeakAuditSection.tsx'), 'utf8');
assert.ok(
  !/67[^.\n]*7\s+(?:TDC\s+)?(?:splits|public\s+tests)/i.test(leakSrc) &&
    !/stage3InchiKey14\}[^.\n]*7\s+(?:TDC\s+)?(?:splits|public\s+tests)/i.test(leakSrc),
  'LeakAuditSection.tsx must not say the 67 shifted-hydrogen/charge matches span 7 splits (they span 6)'
);

const css = fs.readFileSync(path.join(WEB_DIR, 'src/styles.css'), 'utf8');
const radii = [...css.matchAll(/border-radius:\s*([^;]+);/g)].map((m) => m[1].trim());
for (const r of radii) {
  if (r.startsWith('var(')) continue;
  const px = parseFloat(r);
  assert.ok(!r.includes('%') && Number.isFinite(px) && px <= 4, `CSS border-radius exceeds 4px: ${r}`);
}

const indexHtml = fs.readFileSync(path.join(WEB_DIR, 'index.html'), 'utf8');
const ldMatch = indexHtml.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/);
assert.ok(ldMatch, 'index.html must contain an application/ld+json block');
const ldJson = JSON.parse(ldMatch[1]);
const ldGraph = Array.isArray(ldJson['@graph']) ? ldJson['@graph'] : [ldJson];
const scholarlyNode = ldGraph.find((n) => n['@type'] === 'ScholarlyArticle' || (Array.isArray(n['@type']) && n['@type'].includes('ScholarlyArticle')));
const appNode = ldGraph.find((n) => n['@type'] === 'WebApplication' || (Array.isArray(n['@type']) && n['@type'].includes('WebApplication')));
assert.ok(scholarlyNode, 'index.html JSON-LD must include a ScholarlyArticle node');
assert.equal(
  scholarlyNode.license,
  'https://creativecommons.org/licenses/by/4.0/',
  'ScholarlyArticle.license must be CC BY 4.0 (matching live Zenodo record)'
);
assert.ok(appNode, 'index.html JSON-LD must include a WebApplication node');
assert.equal(
  appNode.license,
  'https://opensource.org/licenses/MIT',
  'WebApplication.license must remain MIT'
);

console.log(`✓ Static hygiene & JSON-LD audit passed across ${srcFiles.length} files (Concept DOI 24733473, 0 v1 24733474, ScholarlyArticle CC BY 4.0 / WebApplication MIT, 0 PII, max radius <= 4px)`);
console.log('=== ALL OPENADMET-PHYSNET WEB FIDELITY & HYGIENE CHECKS PASSED ===');
