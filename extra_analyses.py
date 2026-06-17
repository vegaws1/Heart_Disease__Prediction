"""Extra analyses requested by reviewers:
 1. PSO feature-set stability (mean pairwise Jaccard across repetitions)
 2. External macro EXCLUDING the small/imbalanced Switzerland cohort (sensitivity)
 3. Compact trade-off rank table (internal AUC / external macro AUC / external macro MCC / inference)
 4. PSO swarm-size sensitivity (8x6 vs 16x12) over a few seeds
Writes results/extra.json and prints a summary.
"""
import os, json, itertools, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
MODELS = ['TFGD', 'TFGD_PSO', 'LogRegEN', 'ExtraTrees', 'HistGB', 'XGBoost', 'LightGBM', 'Stacking']


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def pso_stability():
    pf = json.load(open(os.path.join(RES, 'pso_features.json')))
    reps = pf['per_rep']
    sims = [jaccard(reps[i], reps[j]) for i, j in itertools.combinations(range(len(reps)), 2)]
    freq = pf['frequency']
    n_unique = len(freq)
    n_total = sum(c for _, c in freq)
    recur = sum(1 for _, c in freq if c >= 2)
    return {'mean_pairwise_jaccard': float(np.mean(sims)),
            'sd_pairwise_jaccard': float(np.std(sims)),
            'n_unique_constructions': n_unique,
            'n_total_slots': n_total,
            'n_recurring_ge2': recur}


def switzerland_sensitivity():
    ext = pd.read_csv(os.path.join(RES, 'external_metrics.csv'))
    keep = ext[ext.held_out != 'Switzerland']
    macro_all = ext.groupby('model')[['AUC', 'MCC', 'F1']].mean()
    macro_noswiss = keep.groupby('model')[['AUC', 'MCC', 'F1']].mean()
    out = {}
    for m in MODELS:
        out[m] = {'auc_all': float(macro_all.loc[m, 'AUC']),
                  'auc_no_switzerland': float(macro_noswiss.loc[m, 'AUC']),
                  'mcc_all': float(macro_all.loc[m, 'MCC']),
                  'mcc_no_switzerland': float(macro_noswiss.loc[m, 'MCC'])}
    rank_all = macro_all['AUC'].rank(ascending=False).astype(int)
    rank_no = macro_noswiss['AUC'].rank(ascending=False).astype(int)
    return out, {m: (int(rank_all[m]), int(rank_no[m])) for m in MODELS}


def rank_table():
    summ = pd.read_csv(os.path.join(RES, 'summary.csv'))
    intern = summ[summ.metric == 'AUC'].set_index('model')['mean']
    extmac = pd.read_csv(os.path.join(RES, 'external_macro.csv')).set_index('model')
    fr = pd.read_csv(os.path.join(RES, 'fair_runtime.csv')).set_index('model')
    rows = []
    r_int = intern.rank(ascending=False)
    r_extauc = extmac['AUC'].rank(ascending=False)
    r_extmcc = extmac['MCC'].rank(ascending=False)
    r_lat = fr['infer_ms_per1k'].rank(ascending=True)  # lower latency = better rank
    for m in MODELS:
        rows.append(dict(model=m,
                         internal_auc=round(float(intern[m]), 4), r_internal=int(r_int[m]),
                         ext_auc=round(float(extmac.loc[m, 'AUC']), 3), r_ext_auc=int(r_extauc[m]),
                         ext_mcc=round(float(extmac.loc[m, 'MCC']), 3), r_ext_mcc=int(r_extmcc[m]),
                         infer_ms=round(float(fr.loc[m, 'infer_ms_per1k']), 3), r_infer=int(r_lat[m])))
    return rows


def pso_size_sensitivity(seeds=(42, 43, 44, 45, 46)):
    import core
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    df = core.engineer_features(pd.read_csv(os.path.join(ROOT, 'data', 'heart.csv')))
    y = df[core.TARGET].values; X = df.drop(columns=[core.TARGET])
    res = {'small': [], 'large': []}
    for s in seeds:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=s)
        Xtr_e, Xte_e, cols = core.encode_for_tfgd(Xtr, Xte)
        Xin, Xva, yin, yva = train_test_split(Xtr_e, ytr, test_size=0.25, stratify=ytr, random_state=s + 100)
        for tag, (P, G) in [('small', (8, 6)), ('large', (16, 12))]:
            pso = core.PSOFeatureConstructor(n_features=6, n_particles=P, n_gen=G,
                    tfgd_kwargs=dict(alpha=0.3, lam=0.3, lr=0.1, epochs=150), seed=s + 7).fit(Xin, yin, Xva, yva)
            m = core.TFGDLogistic(alpha=0.3, lam=0.3, lr=0.1, epochs=300).fit(pso.transform(Xtr_e), ytr)
            res[tag].append(roc_auc_score(yte, m.predict_proba(pso.transform(Xte_e))[:, 1]))
    small = np.array(res['small']); large = np.array(res['large'])
    return {'seeds': list(seeds),
            'small_mean_auc': float(small.mean()), 'large_mean_auc': float(large.mean()),
            'mean_abs_delta': float(np.mean(np.abs(large - small))),
            'mean_delta_large_minus_small': float((large - small).mean())}


def main():
    out = {}
    out['pso_stability'] = pso_stability()
    sens, ranks = switzerland_sensitivity()
    out['switzerland_sensitivity'] = sens
    out['switzerland_rank_shift'] = ranks
    out['rank_table'] = rank_table()
    print("Running PSO size sensitivity (this takes a couple of minutes)...")
    t = time.time()
    out['pso_size_sensitivity'] = pso_size_sensitivity()
    print(f"  done in {time.time()-t:.0f}s")
    json.dump(out, open(os.path.join(RES, 'extra.json'), 'w'), indent=2)
    print("\n=== PSO stability ===");      print(json.dumps(out['pso_stability'], indent=2))
    print("\n=== Switzerland sensitivity (macro AUC all vs no-Switzerland) ===")
    for m in MODELS:
        s = sens[m]; print(f"  {m:11} AUC {s['auc_all']:.3f} -> {s['auc_no_switzerland']:.3f} | MCC {s['mcc_all']:.3f} -> {s['mcc_no_switzerland']:.3f}")
    print("\n=== rank table ===")
    print(pd.DataFrame(out['rank_table']).to_string(index=False))
    print("\n=== PSO size sensitivity ==="); print(json.dumps(out['pso_size_sensitivity'], indent=2))


if __name__ == '__main__':
    main()
