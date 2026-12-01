"""Inference numpy du modele de symboles (meme logique que legende-ia.js)."""
import base64
import json
import numpy as np
from pretraitement import preprocess, segment, split_point, variants


def deq(x):
    if isinstance(x, dict):
        q = np.frombuffer(base64.b64decode(x['q']), np.int8 if x.get('bits', 8) == 8 else '<i2').astype(np.float64)
        return (q * x['s']).reshape(x['shape'])
    return np.array(x)


class Symboles:
    def __init__(self, path='model_symboles.json'):
        m = json.load(open(path))
        self.classes = m['classes']
        self.groups = m.get('groups', {})
        self.pool = m.get('pool', 1)
        self.layers = [(deq(l['W']), deq(l['b'])) for l in m['layers']]
        self.threshold = m.get('threshold', 0.6)

    def forward(self, v):
        if self.pool == 2:
            v = np.concatenate([v[:576].reshape(12, 2, 12, 2).mean((1, 3)).ravel(), v[576:]])
        return self.forward_vec(v)

    def forward_vec(self, v):
        h = v
        for W, b in self.layers[:-1]:
            h = np.maximum(h @ W + b, 0)
        z = h @ self.layers[-1][0] + self.layers[-1][1]
        p = np.exp(z - z.max())
        return p / p.sum(), h

    def glyph(self, g):
        v = preprocess(g)
        if v is None:
            return None
        p, _ = self.forward(v)
        k = int(np.argmax(p))
        return self.classes[k], float(p[k])

    def _read(self, g, depth=0):
        r = self.glyph(g)
        if r is None:
            return []
        cut = split_point(g) if depth < 3 else None
        if cut is not None:
            left = self._read(g[:, :cut + 1], depth + 1)
            right = self._read(g[:, cut:], depth + 1)
            if left and right:
                ms = min(x[1] for x in left + right)
                if ms > r[1]:
                    return left + right
        return [r]

    def text(self, g):
        out = []
        for p in segment(g):
            out += self._read(p)
        return out

    def glyph_tta(self, g, threshold):
        """Multi-passes : vote + moyenne des probabilites. Renvoie (statut, symbole, conf, top3)."""
        ps, votes = [], []
        for v in variants(g):
            x = preprocess(v)
            if x is None:
                continue
            p, _ = self.forward(x)
            ps.append(p)
            votes.append(self.groups.get(self.classes[int(np.argmax(p))], self.classes[int(np.argmax(p))]))
        if not ps:
            return 'vide', None, 0.0, []
        pm = np.mean(ps, 0)
        order = np.argsort(-pm)
        best = self.classes[int(order[0])]
        gb = self.groups.get(best, best)
        nv = sum(v == gb for v in votes)
        top3 = [(self.classes[int(i)], float(pm[i])) for i in order[:3]]
        gp = sum(pm[i] for i, c in enumerate(self.classes) if self.groups.get(c, c) == gb)
        if nv >= 3 and gp >= threshold:
            return 'ok', best, float(gp), top3
        return 'incertain', best, float(gp), top3
