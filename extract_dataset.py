import os
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def extraire_glcm(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128))

    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]

    return [contrast, dissimilarity, homogeneity, energy, correlation]

try:
    chemin_dataset = 'dataset_animaux'

    X = []
    Y = []
    chemins_images = []

    for classe in os.listdir(chemin_dataset):
        dossier_classe = os.path.join(chemin_dataset, classe)

        if os.path.isdir(dossier_classe):
            for fichier in os.listdir(dossier_classe):
                chemin_image = os.path.join(dossier_classe, fichier)

                image = cv2.imread(chemin_image)

                if image is not None:
                    caract = extraire_glcm(image)

                    X.append(caract)
                    Y.append(classe)
                    chemins_images.append(chemin_image)

    X = np.array(X)
    Y = np.array(Y)
    chemins_images = np.array(chemins_images)

    print("Chargement réussi")
    print("Nombre d'images :", len(X))
    print("Classes trouvées :", np.unique(Y))
    print("Taille de X :", X.shape)
    print("Taille de Y :", Y.shape)

except:
    print("Erreur de Lecture")

    
np.save('features/glcm_features.npy', X)
np.save('features/labels.npy', Y)
np.save('features/image_paths.npy', chemins_images)

print("Caractéristiques sauvegardées dans le dossier features/")