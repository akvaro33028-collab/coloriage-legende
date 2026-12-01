"""Entrainement du modele de correction de couleur (lumiere variable 2850 K - 6500 K).

Usage : python3 train_couleurs.py
Entree : catalogue_gammes.json (couleurs hex des gammes de feutres, export Supabase marker_ranges)
Sortie : model_couleurs.json
"""
import json
import numpy as np
from sklearn.neural_network import MLPRegressor

rng = np.random.default_rng(7)
CCT_A, CCT_B = 2850.0, 6500.0

M_SRGB = np.array([[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]])
M_INV = np.linalg.inv(M_SRGB)
M_BFD = np.array([[0.8951, 0.2664, -0.1614],
                  [-0.7502, 1.7135, 0.0367],
                  [0.0389, -0.0685, 1.0296]])
D65 = np.array([0.95047, 1.0, 1.08883])


def srgb_to_lin(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def cct_to_xyz(T):
    T = np.asarray(T, float)
    x = np.where(T <= 4000,
                 -0.2661239e9 / T**3 - 0.2343589e6 / T**2 + 0.8776956e3 / T + 0.179910,
                 -3.0258469e9 / T**3 + 2.1070379e6 / T**2 + 0.2226347e3 / T + 0.240390)
    y = np.where(T <= 2222, -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683,
                 np.where(T <= 4000, -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867,
                          3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483))
    return np.stack([x / y, np.ones_like(x), (1 - x - y) / y], -1)


def bradford(src_xyz, dst_xyz):
    s = src_xyz @ M_BFD.T
    d = dst_xyz @ M_BFD.T
    g = d / s
    return np.einsum('ij,njk,kl->nil', np.linalg.inv(M_BFD), np.eye(3)[None] * g[:, None, :], M_BFD)


def lin_to_lab(lin):
    xyz = lin @ M_SRGB.T / D65
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def de2000(l1, l2):
    L1, a1, b1 = l1[..., 0], l1[..., 1], l1[..., 2]
    L2, a2, b2 = l2[..., 0], l2[..., 1], l2[..., 2]
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm**7 / (Cm**7 + 25.0**7)))
    a1p, a2p = a1 * (1 + G), a2 * (1 + G)
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(C1p * C2p == 0, 0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lm, Cmp = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    hm = np.where(C1p * C2p == 0, hs, np.where(np.abs(h1p - h2p) > 180, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2), hs / 2))
    T = 1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm)) + 0.32 * np.cos(np.radians(3 * hm + 6)) - 0.20 * np.cos(np.radians(4 * hm - 63))
    dth = 30 * np.exp(-(((hm - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cmp**7 / (Cmp**7 + 25.0**7))
    Sl = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cmp, 1 + 0.015 * Cmp * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def hex_to_rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


PAPER_NOMINAL = np.array([0.95, 0.94, 0.91])


def simulate(true_srgb, n_rng, pix=None):
    """Photo simulee d'une case de couleur et du papier blanc qui l'entoure."""
    n = len(true_srgb)
    lin = srgb_to_lin(true_srgb)
    paper = srgb_to_lin(np.clip(PAPER_NOMINAL + n_rng.normal(0, 0.012, (n, 3)), 0, 1))
    T = np.exp(n_rng.uniform(np.log(CCT_A), np.log(CCT_B), n))
    ill = cct_to_xyz(T)
    M = np.einsum('ij,njk,kl->nil', M_INV, bradford(np.repeat(D65[None], n, 0), ill), M_SRGB)
    scene_patch = np.einsum('nij,nj->ni', M, lin)
    scene_paper = np.einsum('nij,nj->ni', M, paper)
    # balance des blancs auto imparfaite : correction partielle vers D65 + erreur de gain
    alpha = n_rng.uniform(0.2, 0.9, (n, 1))
    gw = scene_paper / scene_paper[:, 1:2]
    gains = (1 / gw) ** alpha * np.exp(n_rng.normal(0, 0.03, (n, 3)))
    expo = n_rng.uniform(0.45, 1.25, (n, 1)) / (scene_paper @ np.array([0.2126, 0.7152, 0.0722]))[:, None]
    shadow_paper = n_rng.uniform(0.75, 1.0, (n, 1))
    shadow_patch = shadow_paper * n_rng.uniform(0.9, 1.08, (n, 1))
    cam_patch = scene_patch * gains * expo * shadow_patch
    cam_paper = scene_paper * gains * expo * shadow_paper
    # legere matrice couleur capteur (diaphonie)
    X = np.eye(3)[None] + n_rng.normal(0, 0.02, (n, 3, 3))
    X /= X.sum(2, keepdims=True)
    cam_patch = np.einsum('nij,nj->ni', X, cam_patch)
    cam_paper = np.einsum('nij,nj->ni', X, cam_paper)
    g = n_rng.uniform(0.9, 1.12, (n, 1))
    if pix is not None:
        # pixels individuels : bruit capteur + degrade d'ombre local
        P, Q = pix
        def field(k):
            ramp = np.linspace(-1, 1, k)[None, :, None] * n_rng.normal(0, 0.03, (n, 1, 1))
            return 1 + ramp
        gp = g[:, None, :]
        def enc(v):
            v = np.clip(v + n_rng.normal(0, 0.012, v.shape) * np.sqrt(np.maximum(v, 0.01)), 0, 1) ** gp
            return np.round(lin_to_srgb(v) * 255) / 255
        return enc(cam_patch[:, None, :] * field(P)), enc(cam_paper[:, None, :] * field(Q)), T
    def encode(v, k):
        v = np.clip(v + n_rng.normal(0, 0.006, v.shape) / np.sqrt(k), 0, 1) ** g
        return np.round(lin_to_srgb(v) * 255) / 255
    # moyenne sur k pixels : bruit attenue
    return encode(cam_patch, 40), encode(cam_paper, 200), T


def features(patch_srgb, paper_srgb):
    p = srgb_to_lin(patch_srgb)
    w = np.maximum(srgb_to_lin(paper_srgb), 1e-4)
    ratio = p / w
    wy = w @ np.array([0.2126, 0.7152, 0.0722])
    wc = w / np.maximum(w.sum(1, keepdims=True), 1e-4)
    return np.column_stack([np.cbrt(np.clip(ratio, 0, 1.5)), wc[:, 0], wc[:, 2], wy])


def white_ref(patch_srgb, paper_srgb):
    p = srgb_to_lin(patch_srgb)
    w = np.maximum(srgb_to_lin(paper_srgb), 1e-4)
    return lin_to_lab(np.clip(p / w, 0, 1.2) * srgb_to_lin(PAPER_NOMINAL))


def main():
    ranges = json.load(open('catalogue_gammes.json'))
    ranges = [[hex_to_rgb(h) for h in r] for r in ranges if len(r) >= 3]
    perm = rng.permutation(len(ranges))
    n_test = len(ranges) // 5
    test_r = [ranges[i] for i in perm[:n_test]]
    train_r = [ranges[i] for i in perm[n_test:]]
    train_cols = np.array([c for r in train_r for c in r])
    # entrainement : couleurs des gammes d'entrainement + couleurs aleatoires
    base = np.vstack([train_cols, rng.uniform(0, 1, (4000, 3))])
    Xs, Ys = [], []
    for _ in range(12):
        ps, ws, _ = simulate(base, rng)
        Xs.append(features(ps, ws))
        Ys.append(lin_to_lab(srgb_to_lin(base)))
    X, Y = np.vstack(Xs), np.vstack(Ys)
    Ysc = Y / 100.0
    mlp = MLPRegressor(hidden_layer_sizes=(48, 48), activation='tanh', max_iter=300, alpha=1e-4,
                       learning_rate_init=2e-3, batch_size=512, early_stopping=True, random_state=1)
    mlp.fit(X, Ysc)

    # test : gammes jamais vues, recherche du feutre dans sa gamme
    trng = np.random.default_rng(123)
    stats = {'ia': [0, 0], 'blanc': [0, 0], 'brut': [0, 0]}
    de_ia, de_w, n = [], [], 0
    for r in test_r:
        cols = np.array(r)
        lab_cat = lin_to_lab(srgb_to_lin(cols))
        for _ in range(5):
            ps, ws, _ = simulate(cols, trng)
            preds = {'ia': mlp.predict(features(ps, ws)) * 100, 'blanc': white_ref(ps, ws),
                     'brut': lin_to_lab(srgb_to_lin(ps))}
            for k, lab in preds.items():
                d = de2000(lab[:, None, :], lab_cat[None, :, :])
                # doublons de couleur exacte dans la gamme : toute case identique compte comme bonne
                dtrue = d[np.arange(len(cols)), np.arange(len(cols))]
                rank = (d < dtrue[:, None] - 1e-9).sum(1)
                stats[k][0] += (rank < 1).sum()
                stats[k][1] += (rank < 3).sum()
            de_ia.append(de2000(preds['ia'], lab_cat))
            de_w.append(de2000(preds['blanc'], lab_cat))
            n += len(cols)
    res = {k: {'top1': round(v[0] / n, 4), 'top3': round(v[1] / n, 4)} for k, v in stats.items()}
    res['deltaE_median_ia'] = round(float(np.median(np.concatenate(de_ia))), 2)
    res['deltaE_median_blanc'] = round(float(np.median(np.concatenate(de_w))), 2)
    res['n_test'] = n
    res['gammes_test'] = n_test
    print(json.dumps(res, indent=1))
    model = {
        'version': 1,
        'cct': [CCT_A, CCT_B],
        'paper_nominal': PAPER_NOMINAL.tolist(),
        'layers': [{'W': np.round(W, 6).tolist(), 'b': np.round(b, 6).tolist()} for W, b in zip(mlp.coefs_, mlp.intercepts_)],
        'activation': 'tanh',
        'out_scale': 100,
        'metrics': res,
    }
    json.dump(model, open('model_couleurs.json', 'w'), separators=(',', ':'))


if __name__ == '__main__':
    main()
