# agri-vision
## Entraînement (personne 3)

Modèle : EfficientNet-B0 pré-entraîné, 15 classes PlantVillage.

### Préparation (Google Colab avec GPU)

```
pip install mlflow
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset
git -C PlantVillage-Dataset sparse-checkout set raw/color
```

### Lancer l'entraînement

```
python train.py --mode baseline --csv splits.csv
python train.py --mode finetune --csv splits.csv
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

### Résultats sur le test

Intervalle de confiance à 95 % : bootstrap par groupe (colonne group de splits.csv), 1 000 tirages, graine 42.

- Baseline : exactitude 0,976 [0,970 ; 0,982], F1 macro 0,967 [0,959 ; 0,975]
- Fine-tuning : exactitude 0,993 [0,990 ; 0,996], F1 macro 0,991 [0,986 ; 0,995]

Les intervalles des deux modèles ne se chevauchent pas. Cet intervalle mesure l'incertitude liée au choix des images de test, pas celle liée à l'entraînement.

### Analyse des erreurs du fine-tuning (test)

Sur 3 243 images de test, 22 sont mal classées.

Classes les plus difficiles :

| Classe | Mesure | Valeur | Images de test |
|---|---|---|---|
| Corn Cercospora leaf spot | rappel | 0,908 | 76 |
| Corn Northern Leaf Blight | précision | 0,949 | 150 |
| Tomato Septoria leaf spot | précision | 0,967 | 261 |

Confusions les plus fréquentes :

| Vraie classe | Classe prédite | Nombre |
|---|---|---|
| Corn Cercospora leaf spot | Corn Northern Leaf Blight | 7 |
| Tomato Bacterial spot | Tomato Septoria leaf spot | 4 |
| Potato Early blight | Tomato Septoria leaf spot | 2 |
| Tomato Early blight | Tomato Late blight | 2 |
| Tomato Bacterial spot | Tomato Yellow Leaf Curl Virus | 2 |
| Tomato Early blight | Tomato Septoria leaf spot | 2 |

Les autres confusions concernent 1 image chacune. Un tiers des erreurs vient d'une seule confusion (Cercospora prise pour Northern Leaf Blight sur le maïs). Ce sont de petits effectifs : les scores des petites classes varient vite avec quelques images. Ces observations sont à confirmer avec la matrice de confusion de la personne 4.
