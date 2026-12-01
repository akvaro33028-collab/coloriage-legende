"""Modele de symboles compact (entree 12x12, poids int8) pour livraison legere.

Usage : python3 train_symboles_mini.py [cache]
Sortie : model_symboles_mini.json
"""
import base64
import json
import os
import sys
import numpy as np
from sklearn.neural_network import MLPClassifier
import train_symboles as t

HID = int(os.environ.get('HID', 112))


def pool(X):
    n = len(X)
    img = X[:, :576].reshape(n, 12, 2, 12, 2).mean((2, 4)).reshape(n, 144)
    return np.hstack([img, X[:, 576:]]).astype(np.float32)


def quant(a, bits=8):
    lim = 127 if bits == 8 else 32767
    s = float(np.abs(a).max()) / lim or 1.0
    q = np.clip(np.round(a / s), -lim, lim).astype(np.int8 if bits == 8 else '<i2')
    d = {'s': s, 'shape': list(a.shape), 'q': base64.b64encode(q.tobytes()).decode()}
    if bits != 8:
        d['bits'] = bits
    return d


def data():
    if os.path.exists('/tmp/sym_data.npz'):
        d = np.load('/tmp/sym_data.npz')
        return d['Xtr'], d['ytr'], d['Xte'], d['yte']
    rng = np.random.default_rng(11)
    fonts = t.list_fonts()
    cover = {f: t.coverage(f) for f in fonts}
    fonts = [f for f in fonts if len(cover[f]) >= 20]
    perm = rng.permutation(len(fonts))
    n_test = max(8, len(fonts) // 6)
    test_f = [fonts[i] for i in perm[:n_test]]
    train_f = [fonts[i] for i in perm[n_test:]]
    Xtr, ytr = t.make_set(train_f, cover, 600, np.random.default_rng(21))
    Xte, yte = t.make_set(test_f, cover, 40, np.random.default_rng(99))
    np.savez('/tmp/sym_data.npz', Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


def main():
    Xtr, ytr, Xte, yte = data()
    Xtr, Xte = pool(Xtr), pool(Xte)
    clf = MLPClassifier(hidden_layer_sizes=(HID,), activation='relu', alpha=1e-4, batch_size=256,
                        learning_rate_init=2e-3, max_iter=80, early_stopping=True, n_iter_no_change=8, random_state=0)
    clf.fit(Xtr, ytr)
    classes = [t.CLASSES[i] for i in clf.classes_]
    layers = [{'W': quant(W), 'b': quant(b)} for W, b in zip(clf.coefs_, clf.intercepts_)]
    model = {'version': 2, 'pool': 2, 'classes': classes,
             'groups': {c: g for c, g in t.build_groups().items() if c in classes and g != c},
             'threshold': 0.6, 'layers': layers}
    json.dump(model, open('model_symboles_mini.json', 'w'), separators=(',', ':'), ensure_ascii=False)
    from modele import Symboles
    m = Symboles('model_symboles_mini.json')
    pred = np.array([np.argmax(m.forward_vec(x)[0]) for x in Xte])
    yi = np.array([classes.index(t.CLASSES[y]) for y in yte])
    print(json.dumps({'hid': HID, 'test_strict_top1_int8': round(float((pred == yi).mean()), 4),
                      'test_strict_top1_float': round(float(clf.score(Xte, yte)), 4),
                      'octets': os.path.getsize('model_symboles_mini.json')}))


if __name__ == '__main__':
    main()
