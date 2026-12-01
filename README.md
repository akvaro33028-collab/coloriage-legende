# IA légende (symboles + couleurs)

Inférence 100 % navigateur, JS pur, sans dépendance : `legende-ia.js` (module ES) + `model_symboles_mini.json` + `model_couleurs_mini.json` (poids quantifiés int8/int16 en base64, déquantifiés au chargement). Les versions complètes `model_symboles.json` / `model_couleurs.json` restent lisibles par le même code.

## Utilisation
```js
import * as IA from './legende-ia.js';
const { symboles, couleurs } = await IA.chargerModeles('/ia/model_symboles_mini.json', '/ia/model_couleurs_mini.json');

// Code d'une case (rect = zone du code dans la photo de légende)
const g = IA.niveauxDeGris(ctx.getImageData(0, 0, w, h), rect);
const code = IA.reconnaitreCode(symboles, g, lexique);   // {statut:'ok'|'incertain', texte, symboles:[{symbole, confiance, top3, embedding}]}

// Couleur d'une case (le papier blanc autour sert de référence)
const cat = IA.preparerCatalogue(gamme.items);           // items de marker_ranges ({color_hex,...})
const img = ctx.getImageData(0, 0, w, h);
const r = IA.reconnaitreFeutre(couleurs, IA.echantillonCase(img, rectCase), IA.echantillonPapier(img, rectCase), cat);
// {statut, feutre, confiance, votes, top3:[{feutre, p, deltaE}]}
```
Chaque élément passe 4 fois (variantes légèrement différentes). Réponse `ok` seulement si 3 votes sur 4 concordent et confiance ≥ seuil calibré ; sinon `incertain` + 3 propositions.

Symbole inconnu : si `incertain`, l'utilisateur choisit/saisit le bon symbole ; stocker `{symbole, embedding: IA.encoderEmbedding(s.embedding)}` (ex. colonne `glyph_lexicon.bits`). Passer ce lexique à `reconnaitreCode` : il est consulté (similarité cosinus ≥ 0,92) pour les cas incertains.

## Réentraîner
```
python3 train_couleurs.py && python3 calibrer_couleurs.py
python3 train_symboles.py && python3 calibrer_symboles.py && python3 eval_combinaisons.py
python3 train_symboles_mini.py && python3 calibrer_symboles.py model_symboles_mini.json
python3 compacter_couleurs.py && python3 calibrer_couleurs.py model_couleurs_mini.json
```
`catalogue_gammes.json` = couleurs des gammes de `marker_ranges` (export lecture seule).

Lumière simulée : 2850 K (ampoule à incandescence / LED blanc chaud, éclairage intérieur du soir) à 6500 K (D65, lumière du jour, écran/LED blanc froid courant) ; adaptation Bradford, balance des blancs auto partielle, exposition, ombre, diaphonie capteur, bruit, gamma.
