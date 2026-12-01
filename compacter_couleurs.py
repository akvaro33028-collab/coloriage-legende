"""Version compacte (poids int8) du modele de couleurs : model_couleurs_mini.json"""
import json
from train_symboles_mini import quant
import numpy as np

m = json.load(open('model_couleurs.json'))
mini = {k: m[k] for k in ('version', 'cct', 'paper_nominal', 'activation', 'out_scale', 'tau', 'threshold')}
mini['layers'] = [{'W': quant(np.array(l['W']), 16), 'b': quant(np.array(l['b']), 16)} for l in m['layers']]
json.dump(mini, open('model_couleurs_mini.json', 'w'), separators=(',', ':'))
