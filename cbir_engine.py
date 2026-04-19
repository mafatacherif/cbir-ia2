import numpy as np
import cv2
import pickle
from skimage.feature import graycomatrix, graycoprops
from scipy.spatial.distance import euclidean, canberra, cosine



def extraire_glcm(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128))

    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]

    return np.array([contrast, dissimilarity, homogeneity, energy, correlation])



features = np.load('features/glcm_features.npy', allow_pickle=True)
labels = np.load('features/labels.npy', allow_pickle=True)
image_paths = np.load('features/image_paths.npy', allow_pickle=True)

model_loaded = pickle.load(open('models/meilleur_modele.pkl', 'rb'))



def calculer_distance(v1, v2, methode='euclidean'):
    if methode == 'euclidean':
        return euclidean(v1, v2)
    elif methode == 'canberra':
        return canberra(v1, v2)
    elif methode == 'cosine':
        return cosine(v1, v2)
    else:
        return euclidean(v1, v2)



def rechercher_images_similaires(chemin_image_requete, top_k=5, methode='euclidean'):
    image = cv2.imread(chemin_image_requete)

    if image is None:
        print("Erreur : image requête introuvable")
        return

    
    caract_requete = extraire_glcm(image)

    
    classe_predite = model_loaded.predict([caract_requete])[0]
    print("Classe prédite :", classe_predite)

    
    distances = []

    for feat, label, path in zip(features, labels, image_paths):
        if label == classe_predite:
            dist = calculer_distance(caract_requete, feat, methode)
            distances.append((path, dist))

    
    distances = sorted(distances, key=lambda x: x[1])

    print(f"\nTop {top_k} images similaires :")
    for path, dist in distances[:top_k]:
        print(path, " ---> Distance :", dist)

    return classe_predite, distances[:top_k]



chemin_test = 'dataset_animaux/bear/0e6a8744de.jpg'
rechercher_images_similaires(chemin_test, top_k=5, methode='euclidean')