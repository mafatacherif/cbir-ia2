 Application CBIR avec Classification (IA2)

 Description
Ce projet consiste à développer une application de recherche d’images par le contenu (CBIR - Content-Based Image Retrieval) en intégrant une étape de classification automatique.

L’objectif est de prédire la classe d’une image requête afin de limiter la recherche aux images pertinentes et améliorer la précision des résultats.



 Objectifs
- Extraire des caractéristiques visuelles des images (GLCM)
- Entraîner plusieurs modèles de classification
- Comparer les performances (accuracy, précision, recall, f1-score)
- Sauvegarder le meilleur modèle
- Implémenter un système CBIR
- Créer une interface web avec Streamlit



 Méthodologie

1. Extraction des caractéristiques
- Utilisation du descripteur **GLCM (Gray Level Co-occurrence Matrix)**
- Extraction de :
  - contrast
  - dissimilarity
  - homogeneity
  - energy
  - correlation



2.Classification
Modèles utilisés :
- Decision Tree
- Random Forest

Évaluation avec :
- Accuracy
- Precision
- Recall
- F1-score
- Matrice de confusion

Meilleur modèle : **RandomForest**



3. Système CBIR
Pour une image requête :

1. Extraction des caractéristiques
2. Prédiction de la classe
3. Filtrage des images du dataset par classe
4. Calcul des distances :
   - Euclidienne
   - Canberra
   - Cosinus
5. Affichage des images les plus similaires



4. Interface utilisateur
Développée avec **Streamlit** :

- Upload d’image
- Choix du nombre d’images similaires
- Choix de la distance
- Affichage des résultats
