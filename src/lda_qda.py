# %% [markdown]
# # Analyse Discriminante Décisionnelle : LDA et QDA (ISOLET)

# %% Imports et chemins
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Racine du projet : fonctionne depuis la racine, src/ ou notebooks/
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "data" / "raw").exists())
OUT = ROOT / "results" / "lda_qda"
OUT.mkdir(parents=True, exist_ok=True)
LETTRES = [chr(c) for c in range(ord("A"), ord("Z") + 1)]


# %% 1. Préparation et séparation Train / Test
def charger(nom):
    df = pd.read_csv(ROOT / "data" / "raw" / nom, header=None)
    X = df.iloc[:, :-1].to_numpy()
    y = np.array([LETTRES[int(v) - 1] for v in df.iloc[:, -1]])
    return X, y


# Découpage officiel UCI (80/20) : les locuteurs du test sont nouveaux
X_train, y_train = charger("isolet1+2+3+4.data")
X_test, y_test = charger("isolet5.data")
print("Train :", X_train.shape, "| Test :", X_test.shape)


# %% 2. Choix du nombre de composantes (sur le train uniquement)
def pipeline(classifieur, k):
    # Standardisation et ACP sont apprises sur le train : pas de fuite
    return Pipeline([("scaler", StandardScaler()),
                     ("acp", PCA(n_components=k, random_state=42)),
                     ("clf", classifieur)])


MODELES = {"LDA": LinearDiscriminantAnalysis,
           "QDA": QuadraticDiscriminantAnalysis}
GRILLE = [10, 15, 30, 50, 75, 100, 150]
# Sans mélange : les blocs contigus séparent (à peu près) les locuteurs
cv = KFold(n_splits=5)

lignes = []
for nom, Classe in MODELES.items():
    for k in GRILLE:
        s = cross_val_score(pipeline(Classe(), k), X_train, y_train, cv=cv)
        lignes.append({"modele": nom, "composantes": k,
                       "accuracy_cv": s.mean(), "ecart_type": s.std()})
resultats_cv = pd.DataFrame(lignes)
resultats_cv.to_csv(OUT / "choix_composantes.csv", index=False)
print(resultats_cv.round(4).to_string(index=False))

meilleur_k = {
    nom: int(g.loc[g["accuracy_cv"].idxmax(), "composantes"])
    for nom, g in resultats_cv.groupby("modele")
}
print("Nombre de composantes retenu :", meilleur_k)

plt.figure(figsize=(8, 5))
for nom, g in resultats_cv.groupby("modele"):
    plt.errorbar(g["composantes"], g["accuracy_cv"], yerr=g["ecart_type"],
                 marker="o", label=nom)
plt.xlabel("Nombre de composantes principales")
plt.ylabel("Accuracy (validation croisée, train)")
plt.title("Choix de la dimension pour LDA et QDA")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "choix_composantes.png", dpi=200)
plt.show()

# %% 3. Entraînement, prédiction, matrices de confusion et métriques
predictions, synthese = {}, []
for nom, Classe in MODELES.items():
    modele = pipeline(Classe(), meilleur_k[nom]).fit(X_train, y_train)
    y_pred = predictions[nom] = modele.predict(X_test)

    p, r, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0)
    synthese.append({
        "modele": nom, "composantes": meilleur_k[nom],
        "accuracy_train": modele.score(X_train, y_train),
        "accuracy_test": accuracy_score(y_test, y_pred),
        "precision_macro": p, "recall_macro": r, "f1_macro": f1})

    rapport = classification_report(y_test, y_pred, labels=LETTRES,
                                    output_dict=True, zero_division=0)
    pd.DataFrame(rapport).T.to_csv(OUT / f"rapport_{nom}.csv")

    mc = confusion_matrix(y_test, y_pred, labels=LETTRES)
    pd.DataFrame(mc, index=LETTRES, columns=LETTRES).to_csv(
        OUT / f"confusion_{nom}.csv")
    fig, ax = plt.subplots(figsize=(11, 11))
    ConfusionMatrixDisplay(mc, display_labels=LETTRES).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Matrice de confusion {nom} (jeu de test)")
    ax.set_xlabel("Lettre prédite")
    ax.set_ylabel("Lettre réelle")
    plt.tight_layout()
    plt.savefig(OUT / f"confusion_{nom}.png", dpi=200)
    plt.show()

synthese = pd.DataFrame(synthese)
synthese.to_csv(OUT / "comparaison_modeles.csv", index=False)
print(synthese.round(4).to_string(index=False))

# %% 4. Analyse : F1 par lettre et principales confusions
f1_lettres = pd.DataFrame({
    nom: precision_recall_fscore_support(
        y_test, y_pred, labels=LETTRES, zero_division=0)[2]
    for nom, y_pred in predictions.items()}, index=LETTRES)
f1_lettres.plot(kind="bar", figsize=(13, 5), width=0.8)
plt.ylabel("F1-score")
plt.xlabel("Lettre")
plt.title("F1-score par lettre : LDA et QDA")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUT / "f1_par_lettre.png", dpi=200)
plt.show()

for nom, y_pred in predictions.items():
    erreurs = pd.crosstab(pd.Series(y_test, name="reelle"),
                          pd.Series(y_pred, name="predite")).stack()
    erreurs = erreurs[[reel != pred for reel, pred in erreurs.index]]
    print(f"\n{nom} : 8 confusions les plus fréquentes")
    print(erreurs.sort_values(ascending=False).head(8).to_string())