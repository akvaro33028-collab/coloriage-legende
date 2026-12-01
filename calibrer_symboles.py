"""Calibration et mesure de l'inference multi-passes des symboles.
Polices de test (jamais vues) coupees en deux : calibration du seuil / mesure finale.
Met a jour model_symboles.json (seuils + metriques)."""
import json
import numpy as np
import train_symboles as t
from modele import Symboles
from pretraitement import preprocess

import sys
PATH = sys.argv[1] if len(sys.argv) > 1 else 'model_symboles.json'
m = Symboles(PATH)
groups = t.build_groups()
fonts = t.list_fonts()
cover = {f: t.coverage(f) for f in fonts}
fonts = [f for f in fonts if len(cover[f]) >= 20]
perm = np.random.default_rng(11).permutation(len(fonts))
test_fonts = [fonts[i] for i in perm[:max(8, len(fonts) // 6)]]
halves = [test_fonts[0::2], test_fonts[1::2]]


def gconf(p):
    best = m.classes[int(np.argmax(p))]
    gb = m.groups.get(best, best)
    return gb, sum(p[i] for i, c in enumerate(m.classes) if m.groups.get(c, c) == gb)


def run(fl, seed, per=12):
    r = np.random.default_rng(seed)
    rows = []
    for c in t.CLASSES:
        cand = [f for f in fl if c in cover[f]]
        for _ in range(per if cand else 0):
            g = t.augment(cand[int(r.integers(len(cand)))], c, r)
            if g is None or preprocess(g) is None:
                continue
            truth = groups[c]
            p1, _ = m.forward(preprocess(g))
            g1, c1 = gconf(p1)
            _, sym, cm, top3 = m.glyph_tta(g, 0.0)
            ps = [m.forward(preprocess(v))[0] for v in __import__('pretraitement').variants(g) if preprocess(v) is not None]
            votes = [gconf(p)[0] for p in ps]
            gb = m.groups.get(sym, sym)
            rows.append((g1 == truth, c1, gb == truth, cm, sum(v == gb for v in votes) >= 3,
                         truth in [m.groups.get(s, s) for s, _ in top3]))
    return np.array(rows, float)


def pick(ok, conf, mask, target=0.96):
    for th in np.arange(0.30, 1.0, 0.01):
        a = mask & (conf >= th)
        if a.sum() and ok[a].mean() >= target:
            return float(round(th, 2))
    return 0.99


def stats(ok, conf, mask, th):
    a = mask & (conf >= th)
    return {'justesse_reponses': round(float(ok[a].mean()), 4), 'part_repondue': round(float(a.mean()), 4)}


cal = run(halves[0], 1)
fin = run(halves[1], 2)
ones = lambda d: np.ones(len(d), bool)
th1 = pick(cal[:, 0].astype(bool), cal[:, 1], ones(cal))
th4 = pick(cal[:, 2].astype(bool), cal[:, 3], cal[:, 4].astype(bool))
res = {
    'une_passe': {'seuil': th1, **stats(fin[:, 0].astype(bool), fin[:, 1], ones(fin), th1),
                  'justesse_sans_seuil': round(float(fin[:, 0].mean()), 4)},
    'multi_passes': {'seuil': th4, 'consensus': '3/4', **stats(fin[:, 2].astype(bool), fin[:, 3], fin[:, 4].astype(bool), th4),
                     'justesse_sans_seuil': round(float(fin[:, 2].mean()), 4),
                     'bonne_reponse_dans_top3_si_incertain': round(float(fin[:, 5][~(fin[:, 4].astype(bool) & (fin[:, 3] >= th4))].mean()), 4)},
    'n_mesure': len(fin), 'niveau': 'groupes de symboles indiscernables (o/O/0, l/I/1, ...)',
}
print(json.dumps(res, indent=1))
model = json.load(open(PATH))
model['threshold'] = th4
model['tta'] = res
json.dump(model, open(PATH, 'w'), separators=(',', ':'), ensure_ascii=False)
