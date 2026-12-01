"""Entrainement du modele de reconnaissance des symboles de legende.

Usage : python3 train_symboles.py
Sortie : model_symboles.json
Jeu de test : polices jamais vues a l'entrainement + augmentations independantes.
"""
import json
import subprocess
import io
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from sklearn.neural_network import MLPClassifier

from pretraitement import preprocess, segment, N

rng = np.random.default_rng(11)

DIGITS = list('0123456789')
UPPER = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
LOWER = list('abcdefghijklmnopqrstuvwxyz')
GREEK = list('αβγδεζηθικλμνξπρσςτυφχψωΓΔΘΛΞΠΣΦΨΩ')
MATHS = list('+−×÷=≠<>≤≥±∞√∑∫∂∏%#&@*?!$€£¥§¶~^°/\\|()[]{}')
SHAPES = list('♥♦♣♠★☆●○■□▲△▼▽◆◇◎♪♫☀☁☂☺✓✗✚✿❀⬟⬢←→↑↓↔↕⇒⇐')
CLASSES = DIGITS + UPPER + LOWER + GREEK + MATHS + SHAPES

# Groupes visuellement identiques une fois le glyphe isole (la taille relative est perdue)
CONFUSABLES = ['oO0', 'cC', 'sS', 'vV', 'wW', 'xX×', 'zZ', 'uU', 'pP', 'kK', 'lI1|', 'ο', 'Ss',
               'κk', 'ρp', 'ωw', 'χx', 'ιi', 'υu', 'ςs', '°o', 'yγ']


def build_groups():
    parent = {c: c for c in CLASSES}
    def find(c):
        while parent[c] != c:
            c = parent[c]
        return c
    for g in CONFUSABLES:
        g = [c for c in g if c in parent]
        for c in g[1:]:
            parent[find(c)] = find(g[0])
    return {c: find(c) for c in CLASSES}


def list_fonts():
    out = subprocess.run(['fc-list', ':', 'file'], capture_output=True, text=True).stdout
    files = sorted({l.split(':')[0].strip() for l in out.splitlines() if l.strip()})
    files = [f for f in files if f.lower().endswith(('.ttf', '.otf')) and not any(k in f.lower() for k in ('emoji', 'caps', 'dunhill', 'symbol', 'dingbat', 'math'))]
    return files


def render_raw(font, ch, size=64):
    img = Image.new('L', (size * 3, size * 3), 255)
    d = ImageDraw.Draw(img)
    d.text((size, size), ch, font=font, fill=0)
    return np.array(img)


def coverage(path):
    """Caracteres reellement dessines par la police (different du glyphe manquant)."""
    try:
        font = ImageFont.truetype(path, 64)
    except Exception:
        return []
    miss = [render_raw(font, c) for c in ('', '\U0010FFF0')]
    ok = []
    for c in CLASSES:
        a = render_raw(font, c)
        if (a < 128).sum() < 8:
            continue
        if any(np.array_equal(a, m) for m in miss):
            continue
        ok.append(c)
    return ok


def paper_bg(h, w, r):
    base = r.uniform(185, 250)
    tint = r.normal(0, 6, 3).mean()
    gy, gx = np.mgrid[0:h, 0:w] / max(h, w)
    grad = (r.uniform(-40, 40) * gx + r.uniform(-40, 40) * gy)
    tex = cv2.GaussianBlur(r.normal(0, 6, (h, w)), (0, 0), r.uniform(0.6, 2))
    return np.clip(base + tint + grad + tex, 0, 255)


def augment(font_path, text, r):
    size_px = int(r.integers(11, 25))
    scale = 4
    font = ImageFont.truetype(font_path, size_px * scale)
    bb = font.getbbox(text)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    pad = size_px * scale
    img = Image.new('L', (w + 2 * pad, h + 2 * pad), 0)
    ImageDraw.Draw(img).text((pad - bb[0], pad - bb[1]), text, font=font, fill=255)
    ink = np.array(img, np.float32) / 255
    k = int(r.integers(-2, 4))
    if k:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (abs(k) * 2 + 1, abs(k) * 2 + 1))
        ink = cv2.dilate(ink, ker) if k > 0 else cv2.erode(ink, ker)
        if ink.max() < 0.3:
            ink = np.array(img, np.float32) / 255
    H, W = ink.shape
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    j = 0.06 * min(W, H)
    dst = src + r.uniform(-j, j, (4, 2)).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    R = cv2.getRotationMatrix2D((W / 2, H / 2), r.uniform(-7, 7), 1)
    M = np.vstack([R, [0, 0, 1]]) @ M
    ink = cv2.warpPerspective(ink, M, (W, H))
    small = cv2.resize(ink, (max(3, W // scale), max(3, H // scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    bg = paper_bg(sh, sw, r)
    inkcol = r.uniform(0, 90)
    img = bg * (1 - small) + inkcol * small
    sig = r.uniform(0.2, 1.0)
    img = cv2.GaussianBlur(img, (0, 0), sig)
    img = img + r.normal(0, r.uniform(1, 9), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    q = int(r.integers(25, 90))
    _, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
    img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    # rognage approximatif autour du symbole
    m = int(r.integers(1, 5))
    ys, xs = np.where(small > 0.3)
    if len(ys) == 0:
        return None
    y0, y1 = max(0, ys.min() - m), min(sh, ys.max() + m + 1)
    x0, x1 = max(0, xs.min() - m), min(sw, xs.max() + m + 1)
    return img[y0:y1, x0:x1]


def make_set(fonts, cover, per_class, r):
    X, y = [], []
    for ci, c in enumerate(CLASSES):
        fl = [f for f in fonts if c in cover[f]]
        if not fl:
            continue
        for _ in range(per_class):
            f = fl[int(r.integers(len(fl)))]
            g = augment(f, c, r)
            if g is None:
                continue
            v = preprocess(g)
            if v is None:
                continue
            X.append(v)
            y.append(ci)
    return np.array(X, np.float32), np.array(y)


def main():
    fonts = list_fonts()
    cover = {f: coverage(f) for f in fonts}
    fonts = [f for f in fonts if len(cover[f]) >= 20]
    print('polices utilisables', len(fonts))
    perm = rng.permutation(len(fonts))
    n_test = max(8, len(fonts) // 6)
    test_fonts = [fonts[i] for i in perm[:n_test]]
    train_fonts = [fonts[i] for i in perm[n_test:]]
    missing = [c for c in CLASSES if not any(c in cover[f] for f in train_fonts)]
    print('classes sans police', missing)

    Xtr, ytr = make_set(train_fonts, cover, 450, rng)
    Xte, yte = make_set(test_fonts, cover, 40, np.random.default_rng(99))
    print('train', Xtr.shape, 'test', Xte.shape)

    clf = MLPClassifier(hidden_layer_sizes=(512, 128), activation='relu', alpha=3e-4, batch_size=256,
                        learning_rate_init=1e-3, max_iter=60, early_stopping=True, n_iter_no_change=6,
                        random_state=0, verbose=False)
    clf.fit(Xtr, ytr)
    classes = [CLASSES[i] for i in clf.classes_]
    proba = clf.predict_proba(Xte)
    pred = clf.classes_[proba.argmax(1)]
    groups = build_groups()
    strict = float((pred == yte).mean())
    grouped = float(np.mean([groups[CLASSES[a]] == groups[CLASSES[b]] for a, b in zip(pred, yte)]))
    top3 = float(np.mean([yte[i] in clf.classes_[np.argsort(-proba[i])[:3]] for i in range(len(yte))]))
    conf = proba.max(1)
    thr = 0.55
    acc_conf = float((pred == yte)[conf >= thr].mean())
    cover_conf = float((conf >= thr).mean())

    # combinaisons lettre + chiffre (segmentation puis classification)
    cr = np.random.default_rng(5)
    alnum_ok = [f for f in test_fonts if all(c in cover[f] for c in DIGITS + UPPER)]
    ok = tot = 0
    for _ in range(600):
        f = alnum_ok[int(cr.integers(len(alnum_ok)))]
        txt = UPPER[int(cr.integers(26))] + ''.join(DIGITS[int(cr.integers(10))] for _ in range(int(cr.integers(1, 3))))
        g = augment(f, txt, cr)
        if g is None:
            continue
        parts = segment(g)
        out = ''
        for p in parts:
            v = preprocess(p)
            if v is not None:
                out += groups[classes[int(np.argmax(clf.predict_proba(v[None])[0]))]]
        tot += 1
        ok += out == ''.join(groups[c] for c in txt)
    combo = ok / max(tot, 1)

    metrics = {'test_strict_top1': round(strict, 4), 'test_top3': round(top3, 4),
               'test_groupes_confusables_top1': round(grouped, 4),
               'seuil_confiance': thr, 'precision_si_confiant': round(acc_conf, 4),
               'part_confiant': round(cover_conf, 4), 'combinaisons_lettre_chiffre': round(combo, 4),
               'n_test': int(len(yte)), 'polices_test': len(test_fonts), 'polices_train': len(train_fonts),
               'n_classes': len(classes)}
    print(json.dumps(metrics, indent=1))
    model = {'version': 1, 'input': N, 'classes': classes,
             'groups': {c: groups[c] for c in classes if groups[c] != c},
             'threshold': thr,
             'layers': [{'W': np.round(W, 5).tolist(), 'b': np.round(b, 5).tolist()}
                        for W, b in zip(clf.coefs_, clf.intercepts_)],
             'metrics': metrics}
    json.dump(model, open('model_symboles.json', 'w'), separators=(',', ':'), ensure_ascii=False)


if __name__ == '__main__':
    main()
