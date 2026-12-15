"""A6. Sensitivity analysis of the statistical tests (requested by the authors before finalising R1-C9 / R2-M1 / R2-M6).

Herlev (5 fixed folds x 5 training seeds; every image is a test image once per seed):
  NB-5     original primary test: Nadeau-Bengio corrected resampled t on the 5 seed-averaged fold differences (df 4)
  NB-25    Bouckaert-Frank r x k variant on all 25 fold-by-seed differences (df 24), for reference only
  IMG      paired bootstrap of the saved out-of-fold test predictions: images resampled within each fold, models fixed
  CLU      paired two-way cluster bootstrap: training seeds (clusters of the 5 folds' models) resampled with replacement,
           crossed with the within-fold image resample of IMG
  SEED     seed-only cluster bootstrap (images fixed), reported to decompose the CLU variance
APACC (same 6,402 images for all 25 frozen units; 20 smears):
  SMEAR    paired smear-level cluster bootstrap, models fixed (the original APACC design, now with B = 10,000 and p values)
  CLU      two-way cluster bootstrap: training seeds crossed with smears
  IMGu     image-level bootstrap ignoring smear clustering (shown only to quantify the effect of ignoring clustering)
  SEEDt    paired t over the 5 seed means (fold-averaged), images fixed: training variability only
Every resample is paired: the same images (or smears) and the same seeds enter both configurations of a comparison.
Statistic in all methods: the mean over the 25 fold-by-seed units of the per-unit metric difference (the reported estimand).
Bootstrap p values: two-sided, centred (null-shifted) percentile rule p = (1 + #|D*-D| >= |D|) / (B + 1).
Holm: within each comparison over the original 10-metric family (as in the paper); also over all 80 family tests.
Usage: python a6_test_sensitivity.py OUTDIR [B]
"""
import os, sys, time, json
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats
import rev_common as RC
import boot_engine as BE
H, E = RC.H, RC.E
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
B = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
SEED_IMG, SEED_SEEDS, SEED_SMEAR, SEED_SEEDS_A, SEED_IMG_A = 20261217, 20261218, 20261219, 20261220, 20261221
CH = 1000
LOG = open(f'{OUT}/A6_log.txt', 'a')
def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()

R, seeds, store, raw = RC.herlev_store()
FOLDS = range(H.N_FOLDS); CF = RC.CONFIGS; MET = BE.ALL

# ------------------------------------------------------------------ 1. engine validation against the original metrics
def ref_metrics(y, p):
    m = H.core(y, p); a, o, e = RC.excess_aurc(y, p)
    return {k: (m[k] if k in m else None) for k in BE.FAMILY} | {'excess_aurc': e}

rng_v = np.random.default_rng(1)
maxdev = {k: 0.0 for k in MET}
for (s, k) in [(42, 0), (456, 1), (2026, 4)]:
    for c in CF:
        y, p = store[(s, k)][c][2], store[(s, k)][c][3]
        idxs = [np.sort(rng_v.integers(0, len(y), len(y))) for _ in range(15)] + [np.arange(len(y))]
        Wv = np.stack([np.bincount(i, minlength=len(y)) for i in idxs])
        got = BE.metrics(y, p, Wv)
        for b, i in enumerate(idxs):
            ref = ref_metrics(y[i], p[i])
            for kk in MET: maxdev[kk] = max(maxdev[kk], abs(got[kk][b] - ref[kk]))
log('engine vs original metric functions (Herlev, 48 resamples x 5 configs), max |diff|:', {k: f'{v:.1e}' for k, v in maxdev.items()})
assert max(maxdev.values()) < 1e-10

# ------------------------------------------------------------------ 2. Herlev bootstrap
def run_unit(args):
    y, p, W = args
    out = {k: [] for k in MET}
    for i in range(0, len(W), CH):
        r = BE.metrics(y, p, W[i:i + CH])
        for k in MET: out[k].append(r[k])
    return {k: np.concatenate(v) for k, v in out.items()}

rng = np.random.default_rng(SEED_IMG)
Wf = {k: rng.multinomial(len(store[(seeds[0], k)][CF[0]][2]), np.full(len(store[(seeds[0], k)][CF[0]][2]), 1 / len(store[(seeds[0], k)][CF[0]][2])), size=B)
      for k in FOLDS}
Sseed = np.random.default_rng(SEED_SEEDS).multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=B)   # B x 5 seed counts
t0 = time.time()
jobs = [(s, k, c) for s in seeds for k in FOLDS for c in CF]
with Pool(2) as pool:
    res = pool.map(run_unit, [(store[(s, k)][c][2], store[(s, k)][c][3], Wf[k]) for s, k, c in jobs])
MH = {j: r for j, r in zip(jobs, res)}
log(f'Herlev bootstrap B={B}: {time.time() - t0:.0f} s')
PH = {(s, k, c): {m: v[0] for m, v in BE.metrics(store[(s, k)][c][2], store[(s, k)][c][3], np.ones((1, len(store[(s, k)][c][2])))).items()}
      for s, k, c in jobs}
# point estimates must equal the published per-unit metrics
pub = pd.read_csv(f'{RC.REPO}/results/herlev/per_fold_per_seed_metrics.csv').set_index(['seed', 'fold', 'config'])
for (s, k, c), d in PH.items():
    for m in ['aurc', 'auroc', 'ece15', 'ece15_mass', 'nll', 'brier', 'accuracy', 'sensitivity', 'macro_f1', 'zero_err_cov']:
        assert abs(d[m] - pub.loc[(s, k, c), m]) < 1e-12, (s, k, c, m)


def pval(Db, D):
    Db = Db[np.isfinite(Db)]
    if D == 0 or not np.isfinite(D): return np.nan
    return (1 + np.sum(np.abs(Db - D) >= abs(D))) / (len(Db) + 1)


def summarise(name, D, Db):
    return {f'{name}_lo': np.percentile(Db, 2.5), f'{name}_hi': np.percentile(Db, 97.5), f'{name}_se': np.std(Db, ddof=1),
            f'{name}_p': pval(Db, D), f'{name}_frac_below0': float(np.mean(Db < 0))}


rows, reps = [], {}
for e, b in RC.COMPS:
    for m in MET:
        d_unit = np.array([[PH[(s, k, e)][m] - PH[(s, k, b)][m] for k in FOLDS] for s in seeds])          # 5 seeds x 5 folds
        D = d_unit.mean()
        d_b = np.stack([np.stack([MH[(s, k, e)][m] - MH[(s, k, b)][m] for k in FOLDS]) for s in seeds])   # 5 x 5 x B
        seedfold = d_b.mean(1)                                                                            # 5 x B
        D_img = seedfold.mean(0)
        D_clu = (Sseed.T * seedfold).sum(0) / len(seeds)
        D_seed = (Sseed * d_unit.mean(1)[None, :]).sum(1) / len(seeds)
        d5 = d_unit.mean(0); d25 = d_unit.ravel()
        t5, p5 = H.corrected_t(d5); t25, p25 = H.corrected_t(d25)
        _, lo5, hi5 = RC.corrected_ci(d5) if np.var(d5) > 0 else (D, np.nan, np.nan)
        _, lo25, hi25 = RC.corrected_ci(d25) if np.var(d25) > 0 else (D, np.nan, np.nan)
        se5 = np.sqrt((1 / 5 + .25) * np.var(d5, ddof=1)); se25 = np.sqrt((1 / 25 + .25) * np.var(d25, ddof=1))
        row = dict(comparison=f'{e} - {b}', metric=m, in_holm_family=m in BE.FAMILY, estimate=D,
                   NB5_lo=lo5, NB5_hi=hi5, NB5_se=se5, NB5_p=p5, NB25_lo=lo25, NB25_hi=hi25, NB25_se=se25, NB25_p=p25)
        row |= summarise('IMG', D, D_img) | summarise('CLU', D, D_clu) | summarise('SEED', D, D_seed)
        rows.append(row); reps[(e, b, m)] = (D_img.astype(np.float32), D_clu.astype(np.float32))
HT = pd.DataFrame(rows)

# ------------------------------------------------------------------ 3. APACC
y, smear, units = RC.apacc_units(R, seeds)
snames = sorted(set(smear)); sidx = np.array([snames.index(v) for v in smear]); G = len(snames)
UA = {(u['seed'], u['fold'], c): u['P'][c] for u in units for c in CF}


def run_apacc(args):
    p, C = args
    out = {k: [] for k in MET}
    if isinstance(C, str):          # image-level resample regenerated chunk by chunk (identical in every job)
        chunks = [np.random.default_rng([SEED_IMG_A, i]).multinomial(len(y), np.full(len(y), 1 / len(y)), size=min(CH, B - i))
                  for i in range(0, B, CH)]
    else:
        chunks = [C[i:i + CH][:, sidx] for i in range(0, len(C), CH)]
    for W in chunks:
        r = BE.metrics(y, p, W)
        for k in MET: out[k].append(r[k])
    return {k: np.concatenate(v) for k, v in out.items()}


# 3a. reproduce the original APACC smear bootstrap (B = 1000, its own seeds) with this engine
Corig = np.stack([np.bincount(np.random.default_rng(E.BOOT_SEED + b).integers(0, G, G), minlength=G) for b in range(1000)])
jobsA = [(s, k, c) for s in seeds for k in FOLDS for c in CF]
with Pool(2) as pool:
    resO = pool.map(run_apacc, [(UA[j], Corig) for j in jobsA])
MO = dict(zip(jobsA, resO))
dci = pd.read_csv(f'{RC.REPO}/results/apacc/apacc_bootstrap_diff_ci.csv')
chk = []
for e, b in RC.COMPS:
    for m in ['accuracy', 'sensitivity', 'auroc', 'ece15', 'ece15_mass', 'nll', 'brier', 'aurc']:
        db = np.mean([MO[(s, k, e)][m] - MO[(s, k, b)][m] for s in seeds for k in FOLDS], axis=0)
        r0 = dci[(dci.comparison == f'{e} - {b}') & (dci.metric == m)].iloc[0]
        chk.append(dict(comparison=f'{e} - {b}', metric=m, orig_lo=r0.ci_lo, engine_lo=np.percentile(db, 2.5),
                        orig_hi=r0.ci_hi, engine_hi=np.percentile(db, 97.5)))
CHK = pd.DataFrame(chk); CHK['absdiff_max'] = np.maximum((CHK.orig_lo - CHK.engine_lo).abs(), (CHK.orig_hi - CHK.engine_hi).abs())
log('engine vs original APACC bootstrap (B=1000, original resamples): max |CI diff| by metric',
    CHK.groupby('metric').absdiff_max.max().to_dict())

# 3b. new bootstraps
Csm = np.random.default_rng(SEED_SMEAR).multinomial(G, np.full(G, 1 / G), size=B)
SseedA = np.random.default_rng(SEED_SEEDS_A).multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=B)
t0 = time.time()
with Pool(2) as pool:
    resS = pool.map(run_apacc, [(UA[j], Csm) for j in jobsA])
MS = dict(zip(jobsA, resS)); log(f'APACC smear bootstrap B={B}: {time.time() - t0:.0f} s')
t0 = time.time()
with Pool(2) as pool:
    resI = pool.map(run_apacc, [(UA[j], 'image') for j in jobsA])
MI = dict(zip(jobsA, resI)); log(f'APACC image bootstrap B={B}: {time.time() - t0:.0f} s')
PA = {j: {m: v[0] for m, v in BE.metrics(y, UA[j], np.ones((1, len(y)))).items()} for j in jobsA}

rowsA, repsA = [], {}
for e, b in RC.COMPS:
    for m in MET:
        d_unit = np.array([[PA[(s, k, e)][m] - PA[(s, k, b)][m] for k in FOLDS] for s in seeds]); D = d_unit.mean()
        sm = np.stack([np.stack([MS[(s, k, e)][m] - MS[(s, k, b)][m] for k in FOLDS]) for s in seeds]).mean(1)   # 5 x B
        im = np.stack([np.stack([MI[(s, k, e)][m] - MI[(s, k, b)][m] for k in FOLDS]) for s in seeds]).mean(1)
        D_sm = sm.mean(0); D_clu = (SseedA.T * sm).sum(0) / len(seeds); D_im = im.mean(0)
        ds = d_unit.mean(1)
        if np.var(ds) > 0:
            tt = stats.ttest_1samp(ds, 0); q = stats.t.ppf(.975, 4); se = ds.std(ddof=1) / np.sqrt(5)
            seedt = dict(SEEDt_lo=D - q * se, SEEDt_hi=D + q * se, SEEDt_se=se, SEEDt_p=tt.pvalue)
        else:
            seedt = dict(SEEDt_lo=np.nan, SEEDt_hi=np.nan, SEEDt_se=0, SEEDt_p=np.nan)
        row = dict(comparison=f'{e} - {b}', metric=m, in_holm_family=m in BE.FAMILY, estimate=D)
        row |= summarise('SMEAR', D, D_sm) | summarise('CLU', D, D_clu) | summarise('IMGu', D, D_im) | seedt
        o = dci[(dci.comparison == f'{e} - {b}') & (dci.metric == m)]
        row |= dict(ORIG1000_lo=o.ci_lo.iloc[0] if len(o) else np.nan, ORIG1000_hi=o.ci_hi.iloc[0] if len(o) else np.nan)
        rowsA.append(row); repsA[(e, b, m)] = (D_sm.astype(np.float32), D_clu.astype(np.float32))
AT = pd.DataFrame(rowsA)


# ------------------------------------------------------------------ 4. multiplicity
def add_holm(T, methods):
    for mth in methods:
        T[f'{mth}_holm_cmp'] = np.nan; T[f'{mth}_holm_all80'] = np.nan
        fam = T[T.in_holm_family]
        for _, g in fam.groupby('comparison'):
            T.loc[g.index, f'{mth}_holm_cmp'] = H.holm(g[f'{mth}_p'].fillna(1).values)
        T.loc[fam.index, f'{mth}_holm_all80'] = H.holm(fam[f'{mth}_p'].fillna(1).values)
    return T


HT = add_holm(HT, ['NB5', 'NB25', 'IMG', 'CLU', 'SEED'])
AT = add_holm(AT, ['SMEAR', 'CLU', 'IMGu', 'SEEDt'])
# the original primary p values (NB5, Holm within comparison) must be reproduced exactly
orig = pd.read_excel(f'{RC.REPO}/results/herlev/herlev_revision_results.xlsx', sheet_name='Paired_tests')
mm = HT.merge(orig[['comparison', 'metric', 'corrected_p_seedavg', 'holm_p_seedavg']], on=['comparison', 'metric'])
assert np.allclose(mm.NB5_p.fillna(-1), mm.corrected_p_seedavg.fillna(-1), atol=1e-12)
assert np.allclose(mm.NB5_holm_cmp.fillna(-1), mm.holm_p_seedavg.fillna(-1), atol=1e-12)
log('original NB5 p values and Holm values reproduced')

# variance decomposition (Herlev): image vs seed components of the two-way bootstrap variance
HT['var_ratio_CLU_over_IMG'] = (HT.CLU_se / HT.IMG_se) ** 2
HT['var_share_seed_in_CLU'] = HT.SEED_se ** 2 / HT.CLU_se ** 2

HT.to_csv(f'{OUT}/A6_herlev_methods.csv', index=False); AT.to_csv(f'{OUT}/A6_apacc_methods.csv', index=False)
CHK.to_csv(f'{OUT}/A6_apacc_engine_check.csv', index=False)
np.savez_compressed(f'{OUT}/A6_bootstrap_replicate_differences.npz',
                    **{f'herlev|{e}|{b}|{m}|{w}': v[i] for (e, b, m), v in reps.items() for i, w in enumerate(['IMG', 'CLU'])},
                    **{f'apacc|{e}|{b}|{m}|{w}': v[i] for (e, b, m), v in repsA.items() for i, w in enumerate(['SMEAR', 'CLU'])})
json.dump(dict(B=B, seeds_used=seeds, rng='numpy.random.default_rng(seed).multinomial, all replicates drawn at once',
               herlev_image_resample_seed=SEED_IMG, herlev_seed_resample_seed=SEED_SEEDS, apacc_smear_seed=SEED_SMEAR,
               apacc_seed_resample_seed=SEED_SEEDS_A, apacc_image_seed=f'default_rng([{SEED_IMG_A}, chunk_start]) per chunk of {CH}', engine_max_dev=maxdev,
               numpy=np.__version__, pandas=pd.__version__), open(f'{OUT}/A6_settings.json', 'w'), indent=1, default=float)
log('done')
