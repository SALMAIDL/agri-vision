# Agri-vision : détection de maladies de plantes

Classification de feuilles par maladie, puis mesure de la perte de performance sur des images réelles. Projet du module Vision par ordinateur, ENSA Khouribga.

Aide à la décision uniquement : le projet classe la maladie, il ne donne aucun conseil de traitement.

## Données

- PlantVillage, version `color` (entraînement, validation et test en laboratoire), 15 classes, 21 373 images découpées en 70 / 15 / 15 % sans fuite entre groupes de quasi-doublons (`data_files/splits.csv`, `reports/effectifs.csv`, `reports/repartition.png`)
- PlantDoc, CC BY 4.0 (test en conditions réelles), voir `reports/fiche_donnees_reelles.md`

## Structure

| Fichier | Rôle |
|---|---|
| `data.py` | chargement des images listées dans un CSV |
| `make_sample.py` | petit échantillon pour tester l'entraînement |
| `train.py` | référence simple et EfficientNet-B0 (suivi MLflow) |
| `evaluate.py` | scores, tableau par classe, matrices de confusion, erreurs |
| `choose_threshold.py` | choix du seuil de confiance sur `preds_val.csv` |
| `make_fake_preds.py` | prédictions inventées pour tester `evaluate.py` |
| `strategies.py` | semaine 3 : augmentation forte et affinage avec de vraies photos |
| `comparer.py` | comparaison de deux architectures et de trois graines |
| `api/` | API FastAPI, page de démonstration, Dockerfile |
| `test_api.py` | test automatique de l'API lancée |
| `notebooks/` | données, test réel, Grad-CAM, réduction de l'écart, architectures |
| `data_files/` | copies des CSV (classes, splits, PlantDoc) |
| `reports/` | figures, fiches de données, introduction du rapport |

## Installation

    pip install -r requirements.txt

## Entraînement

Modèle : EfficientNet-B0 pré-entraîné, 15 classes PlantVillage.

### Préparation (Google Colab avec GPU)

```
pip install mlflow
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset
git -C PlantVillage-Dataset sparse-checkout set raw/color
```

### Lancer l'entraînement

```
python train.py --mode baseline --csv data_files/splits.csv
python train.py --mode finetune --csv data_files/splits.csv
```

- baseline : régression logistique sur les caractéristiques d'EfficientNet-B0
- finetune : entraînement de la tête seule, puis affinage des blocs profonds, avec arrêt anticipé sur le F1 macro de validation
- Test rapide : `python make_sample.py`, puis `python train.py --csv sample.csv --head-epochs 1 --ft-epochs 1`
- Si la mémoire GPU manque : ajouter `--batch 16`

### Fichiers produits

- model.pt (contient state_dict et classes)
- preds.csv, preds_val.csv, preds_baseline.csv (colonnes path, y_true, y_pred, confidence)

### Paramètres

Images 224 x 224, graine 42, batch 32, tête 3 époques (lr 1e-3), affinage jusqu'à 10 époques (lr 1e-4), patience 3, optimiseur AdamW.
Durée d'entraînement : fine-tuning environ 18 minutes, baseline environ 1,5 minute. Taille du modèle : 16,4 Mo.

## Évaluation

Placer `preds.csv` et `preds_baseline.csv` à la racine, puis :

```
python evaluate.py --preds preds.csv --out reports
python evaluate.py --preds preds_baseline.csv --out reports/baseline
```

Chaque dossier de sortie contient :

- `scores.txt` : exactitude et F1 macro
- `par_classe.csv` : précision, rappel et F1 par classe
- `confusion.png`, `confusion_norm.png` : matrices de confusion (effectifs, normalisée par classe réelle)
- `erreurs.csv` : erreurs triées par confiance décroissante
- `confusions.csv` : paires (réel, prédit) les plus confondues

Test de l'outil sans modèle : `python make_fake_preds.py` puis `python evaluate.py --preds preds_fake.csv --out essai`. Ces prédictions sont inventées et ne figurent jamais dans le rapport.

### Résultats sur le test PlantVillage

| Modèle | Exactitude | F1 macro |
|---|---|---|
| Référence simple (régression logistique) | 0,976 | 0,968 |
| EfficientNet-B0 affiné | 0,993 | 0,991 |

Jeu de test : 3243 images, 22 erreurs pour EfficientNet-B0. Détail dans `reports/` (EfficientNet-B0) et `reports/baseline/` (référence simple) : `scores.txt`, `par_classe.csv`, `confusion.png`, `confusion_norm.png`, `erreurs.csv`, `confusions.csv`.

Analyse :

- Classe au F1 le plus faible, pour les deux modèles : maïs cercosporiose (F1 0,945 contre 0,868 pour la référence), la plus petite classe avec 76 images de test.
- Paire la plus confondue : maïs cercosporiose pris pour maïs helminthosporiose (7 erreurs pour EfficientNet-B0, 10 dans chaque sens pour la référence).
- Autres confusions : tomate tache bactérienne pris pour tomate septoriose (4), tomate alternariose pris pour tomate mildiou (2).
- Le fine-tuning réduit nettement les erreurs par rapport à la référence simple (exactitude 0,993 contre 0,976 ; F1 macro 0,991 contre 0,968), surtout sur les classes à symptômes proches (tomate alternariose pris pour mildiou : 8 erreurs pour la référence, 2 pour le modèle affiné).

Ces scores sont mesurés en laboratoire : ils ne disent rien de la performance sur images réelles (PlantDoc, photos de l'équipe), présentée ci-dessous.

### Résultats sur photos réelles (124 images de test PlantDoc)

| Modèle | F1 labo | F1 réel | Écart |
|---|---|---|---|
| EfficientNet-B0 de départ | 0,991 | 0,167 | 0,823 |
| A : augmentation forte | 0,988 | 0,245 | 0,743 |
| **B : affiné avec de vraies photos (retenu)** | 0,858 | **0,576** | 0,282 |
| C : A puis vraies photos | 0,856 | 0,569 | 0,287 |

Le modèle B a été choisi sur 256 photos de validation (`data_files/plantdoc_roles.csv`), jamais sur le test. Son IC à 95 % sur photos réelles est de 0,490 à 0,648. En contrepartie, il perd 0,13 de F1 en laboratoire.

Sans vraies photos, l'écart reste élevé sur trois graines (0,827 ± 0,017) et avec ResNet50 (F1 réel 0,224). Détail dans `reports/semaine3/`, `reports/comparaison/`, `reports/plantdoc/` et `reports/gradcam/`.

## API

Le modèle retenu, `model_B.pt` (16,4 Mo), n'est pas versionné : le placer à la racine du dépôt.

### Avec Docker

```
docker build -f api/Dockerfile -t agri-vision .
docker run --rm -p 8000:8000 agri-vision
```

### Sans Docker

```
pip install -r requirements.txt
uvicorn api.main:app
```

### Utilisation

- Page de démonstration : http://localhost:8000
- Documentation interactive : http://localhost:8000/docs
- `GET /health` : état, modèle chargé, seuil, nombre de classes
- `POST /predict` : envoi d'une image (champ `file`), retourne la prédiction, la probabilité et le top 3

Exemples de requêtes :

```
curl http://localhost:8000/health
curl -F "file=@feuille.jpg" http://localhost:8000/predict
```

Test automatique, API lancée : `python test_api.py feuille.jpg`

Sans modèle, la réponse est toujours « incertain » et `trained_model` vaut `false`.

### Seuil de confiance

Sous le seuil de 0,80, l'API répond « incertain, vérification humaine recommandée ». Ce seuil a été choisi sur les 256 photos réelles de validation : la moitié des photos est acceptée, avec 79 % d'exactitude. Sur les 124 photos de test, 63 sont acceptées, dont 50 justes. Une réponse affichée comme sûre est donc fausse environ une fois sur cinq.

Variables d'environnement : `MODEL_PATH` (défaut `model_B.pt`) et `THRESHOLD` (défaut `0.80`). Exemple : `docker run --rm -p 8000:8000 -e THRESHOLD=0.90 agri-vision`.

## Limites

- Aide à la décision uniquement, pas un diagnostic ; aucun conseil de traitement
- 15 classes de 4 cultures (tomate, pomme de terre, maïs, raisin) : les autres cultures et maladies ne sont pas couvertes
- PlantVillage est photographié sur fond uniforme ; la performance sur photos réelles est nettement plus faible
- Étiquettes PlantDoc issues d'internet, sans expert agronome ; test réel de 124 photos seulement
- Le modèle B est affiné et testé sur PlantDoc : ses performances sur une autre source de photos restent à vérifier
- Le seuil de confiance doit être choisi sur la validation, jamais sur le test
