"""Evaluation des codes lettre+chiffre sur polices de test (segmentation + modele)."""
import json
import numpy as np
import train_symboles as t
from modele import Symboles

m = Symboles()
groups = t.build_groups()
fonts = t.list_fonts()
cover = {f: t.coverage(f) for f in fonts}
fonts = [f for f in fonts if len(cover[f]) >= 20]
perm = np.random.default_rng(11).permutation(len(fonts))
test_fonts = [fonts[i] for i in perm[:max(8, len(fonts) // 6)]]
ok_f = [f for f in test_fonts if all(c in cover[f] for c in t.DIGITS + t.UPPER)]
r = np.random.default_rng(5)
ok = tot = 0
for _ in range(500):
    f = ok_f[int(r.integers(len(ok_f)))]
    txt = t.UPPER[int(r.integers(26))] + ''.join(t.DIGITS[int(r.integers(10))] for _ in range(int(r.integers(1, 3))))
    g = t.augment(f, txt, r)
    if g is None:
        continue
    out = ''.join(groups.get(c, c) for c, _ in m.text(g))
    tot += 1
    ok += out == ''.join(groups[c] for c in txt)
print(json.dumps({'combinaisons_lettre_chiffre': round(ok / tot, 4), 'n': tot, 'polices': len(ok_f)}))
