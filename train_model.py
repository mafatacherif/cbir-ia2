import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from matplotlib import pyplot as plt



try:
    X = np.load('features/glcm_features.npy', allow_pickle=True)
    Y = np.load('features/labels.npy', allow_pickle=True)

    print("Chargement réussi")
    print("Taille de X :", X.shape)
    print("Taille de Y :", Y.shape)

except:
    print("Erreur de Lecture")



test = 0.3
seed = 11

x_train, x_test, y_train, y_test = train_test_split(
    X, Y, test_size=test, random_state=seed, stratify=Y
)



modeles = {
    "DecisionTree": DecisionTreeClassifier(criterion='entropy', random_state=11),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=11),
    
}

meilleur_modele = None
meilleur_nom = ""
meilleure_accuracy = 0



for nom, model in modeles.items():
    print(f"\n===== MODELE : {nom} =====")

    model.fit(x_train, y_train)

    resultat = model.score(x_test, y_test)
    print(f'Accuracy : {round(resultat * 100, 2)} %')

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f'Accuracy (Exactitude) : {100 * accuracy:.2f} %')
    print(f'Precision : {100 * precision:.2f} %')
    print(f'Recall (Rappel) : {100 * recall:.2f} %')
    print(f'F1-Score : {100 * f1:.2f} %')

    rapport = classification_report(y_test, y_pred)
    print()
    print(f'Rapport de classification :\n--------------------------\n{rapport}')

    matrice = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(confusion_matrix=matrice).plot(cmap='Blues')
   #plt.title(f'Matrice de confusion - {nom}')
    #plt.show()

    if accuracy > meilleure_accuracy:
        meilleure_accuracy = accuracy
        meilleur_modele = model
        meilleur_nom = nom


print("\n======================================")
print(f"Meilleur modèle : {meilleur_nom}")
print(f"Meilleure accuracy : {round(meilleure_accuracy * 100, 2)} %")



model_name = 'models/meilleur_modele.pkl'
pickle.dump(meilleur_modele, open(model_name, 'wb'))
print(f"Modèle sauvegardé : {model_name}")