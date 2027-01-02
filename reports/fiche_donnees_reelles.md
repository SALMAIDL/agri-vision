# Fiche de données : images réelles 

Source : PlantDoc, https://github.com/pratikkayal/PlantDoc-Dataset
Licence : CC BY 4.0
Citation : Singh et al. (2020), PlantDoc: A Dataset for Visual Plant
Disease Detection, CoDS-COMAD 2020

Préparation : 15 classes communes avec PlantVillage, retrait des images
d'empreinte identique, relecture visuelle.

- Images lues : 1475
- Doublons retirés : 48 (reste 1427 : 131 test, 1296 adapt)
- Images rejetées : 19 (7 test, 12 adapt), voir images_retirees.csv
- Images finales : 1408 (124 test, 1284 adapt)

Utilisation : test 124 images, jamais utilisées pour l'entraînement ni
les réglages ; adapt partagé en 1028 images d'entraînement et 256 de
validation (data_files/plantdoc_roles.csv).

Contrôle des quasi-doublons par hachage perceptuel (4 bits d'écart au
plus) : aucun entre test et adapt, aucun entre PlantDoc et PlantVillage.

Relecture de adapt : les 1296 images ont été relues, 12 rejetées.

Limites : 4 à 12 images de test par classe ; étiquettes issues
d'internet, sans expert agronome ; une image recadrée ou retournée peut
échapper au contrôle des doublons ; mini-corpus personnel non réalisé.