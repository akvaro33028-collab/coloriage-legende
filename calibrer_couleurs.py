"""Calibration et mesure de l'inference multi-passes des couleurs.
Gammes de test (jamais vues) coupees en deux : calibration / mesure finale.
Met a jour model_couleurs.json (seuils + metriques)."""
import json
import numpy as np
import sys
import train_couleurs as tc
from modele import deq

PATH = sys.argv[1] if len(sys.argv) > 1 else 'model_couleurs.json'
model = json.load(open(PATH))
layers = [(deq(l['W']), deq(l['b'])) for l in model['layers']]
TAU = 2.0
P, Q = 64, 120  # pixels de la case (8x8, ordre ligne) / pixels de papier


def predict(patch, paper):
    h = tc.features(patch, paper)
    for W, b in layers[:-1]:
        h = np.tanh(h @ W + b)
    return (h @ layers[-1][0] + layers[-1][1]) * 100


def variants(patch_px, paper_px):
    """4 vues : sous-zones (quadrants) de la case x estimation du blanc (percentiles du papier)."""
    n = len(patch_px)
    q = patch_px.reshape(n, 8, 8, 3)
    zones = [q[:, 1:5, 1:5], q[:, 3:7, 3:7], q[:, 1:5, 3:7], q[:, 3:7, 1:5]]
    lum = paper_px @ np.array([0.2126, 0.7152, 0.0722])
    out = []
    for z, pc in zip(zones, (50, 60, 70, 80)):
        thr = np.percentile(lum, pc, axis=1)[:, None]
        sel = lum >= thr
        w = (paper_px * sel[..., None]).sum(1) / sel.sum(1)[:, None]
        out.append((np.median(z.reshape(n, -1, 3), 1), w))
    return out


def probs(lab, lab_cat):
    d = tc.de2000(lab[:, None, :], lab_cat[None])
    z = -d / TAU
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True), d


ranges = json.load(open('catalogue_gammes.json'))
ranges = [[tc.hex_to_rgb(h) for h in r] for r in ranges if len(r) >= 3]
perm = np.random.default_rng(7).permutation(len(ranges))
test = [ranges[i] for i in perm[:len(ranges) // 5]]
halves = [test[0::2], test[1::2]]


def run(rs, seed, reps=4):
    r = np.random.default_rng(seed)
    rows = []
    for rg in rs:
        cols = np.array(rg)
        lab_cat = tc.lin_to_lab(tc.srgb_to_lin(cols))
        same = tc.de2000(lab_cat[:, None], lab_cat[None]) < 1e-6
        for _ in range(reps):
            pp, wp, _ = tc.simulate(cols, r, pix=(P, Q))
            # une passe : moyenne de toute la case, blanc = mediane du papier
            p1, _ = probs(predict(np.median(pp, 1), np.median(wp, 1)), lab_cat)
            pw, _ = probs(tc.white_ref(np.median(pp, 1), np.median(wp, 1)), lab_cat)
            vs = [probs(predict(a, b), lab_cat)[0] for a, b in variants(pp, wp)]
            pm = np.mean(vs, 0)
            for i in range(len(cols)):
                ok = lambda k: bool(same[i, k])
                b1, bw, bm = int(p1[i].argmax()), int(pw[i].argmax()), int(pm[i].argmax())
                nv = sum(bool(same[bm, int(v[i].argmax())]) for v in vs)
                top3 = np.argsort(-pm[i])[:3]
                rows.append((ok(b1), p1[i, b1], ok(bm), pm[i, bm], nv >= 3, any(ok(int(k)) for k in top3),
                             ok(bw), pw[i, bw]))
    return np.array(rows, float)


def pick(ok, conf, mask, target=0.96):
    for th in np.arange(0.10, 1.0, 0.01):
        a = mask & (conf >= th)
        if a.sum() > 20 and ok[a].mean() >= target:
            return float(round(th, 2))
    return 0.99


def stats(ok, conf, mask, th):
    a = mask & (conf >= th)
    return {'justesse_reponses': round(float(ok[a].mean()) if a.any() else 0, 4), 'part_repondue': round(float(a.mean()), 4)}


cal, fin = run(halves[0], 1), run(halves[1], 2)
B = lambda c: c.astype(bool)
one = lambda d: np.ones(len(d), bool)
thw = pick(B(cal[:, 6]), cal[:, 7], one(cal))
th1 = pick(B(cal[:, 0]), cal[:, 1], one(cal))
th4 = pick(B(cal[:, 2]), cal[:, 3], B(cal[:, 4]))
ans4 = B(fin[:, 4]) & (fin[:, 3] >= th4)
res = {
    'blanc_reference_une_passe': {'seuil': thw, **stats(B(fin[:, 6]), fin[:, 7], one(fin), thw), 'top1_sans_seuil': round(float(fin[:, 6].mean()), 4)},
    'ia_une_passe': {'seuil': th1, **stats(B(fin[:, 0]), fin[:, 1], one(fin), th1), 'top1_sans_seuil': round(float(fin[:, 0].mean()), 4)},
    'ia_multi_passes': {'seuil': th4, 'consensus': '3/4', **stats(B(fin[:, 2]), fin[:, 3], B(fin[:, 4]), th4),
                        'top1_sans_seuil': round(float(fin[:, 2].mean()), 4), 'top3': round(float(fin[:, 5].mean()), 4),
                        'bon_feutre_dans_top3_si_incertain': round(float(fin[:, 5][~ans4].mean()), 4)},
    'tau': TAU, 'n_mesure': len(fin), 'gammes_mesure': len(halves[1]),
}
print(json.dumps(res, indent=1))
model['threshold'] = th4
model['tau'] = TAU
model['tta'] = res
json.dump(model, open(PATH, 'w'), separators=(',', ':'))
