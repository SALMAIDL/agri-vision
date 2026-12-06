# Introduction

## Contexte

Les maladies des cultures provoquent chaque année des pertes de rendement importantes : champignons, bactéries et virus peuvent détruire une part notable d'une récolte lorsqu'ils sont détectés trop tard. Le diagnostic repose souvent sur l'œil de l'agriculteur ou d'un agronome, qui n'est pas toujours disponible ni rapide. La vision par ordinateur permet de reconnaître une maladie à partir d'une simple photo de feuille et ouvre la voie à un outil d'aide accessible depuis un téléphone.

## Problème

Les modèles de classification de maladies atteignent des scores très élevés sur les jeux de données de laboratoire comme PlantVillage, où les feuilles sont photographiées isolément, sur fond uniforme et sous un éclairage contrôlé. Un modèle entraîné dans ces conditions généralise souvent mal au champ : fond chargé, ombres, feuilles partielles, qualité de photo variable. Un score élevé en laboratoire peut donc donner une fausse impression de fiabilité. Il faut mesurer cet écart, comprendre ses causes et chercher à le réduire.

## Objectifs

Le projet Agri-vision poursuit cinq objectifs :

1. **Classer** la maladie d'une feuille parmi 15 classes (tomate, pomme de terre, maïs, raisin) avec EfficientNet-B0, comparé à une référence simple (régression logistique sur caractéristiques extraites) ;
2. **Mesurer** la perte de performance entre les images de laboratoire (PlantVillage) et les images réelles (PlantDoc, photos de l'équipe) ;
3. **Expliquer** cette perte, par l'analyse des erreurs et des cartes d'activation (Grad-CAM) ;
4. **Réduire** l'écart, par l'augmentation de données, le remplacement de fond et l'affinage sur des images réelles ;
5. **Déployer** le modèle derrière une API (FastAPI, puis Docker) qui répond « incertain, vérification humaine recommandée » lorsque la confiance est insuffisante.

## Périmètre

Le projet se limite à la **classification** de maladies sur 15 classes de quatre cultures. Il ne fournit ni détection ni localisation des lésions, ni conseil de traitement : le résultat est une aide à la décision et ne remplace pas l'avis d'un spécialiste. Les résultats ne s'étendent pas aux cultures et conditions non testées.

## Organisation du rapport

La suite présente les données et leur préparation, les modèles et leur entraînement, l'évaluation (exactitude, F1 macro, matrice de confusion), le test sur images réelles, puis l'API de démonstration et les limites du travail.
