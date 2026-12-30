# Compléments à la partie AFD / ACP (sans modifier le notebook 01)
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "data" / "raw").exists())
AFD, ACP = ROOT / "results" / "afd", ROOT / "results" / "acp"
AFD.mkdir(parents=True, exist_ok=True)
ACP.mkdir(parents=True, exist_ok=True)

fichiers = ["isolet1+2+3+4.data", "isolet5.data"]
df = pd.concat([pd.read_csv(ROOT / "data" / "raw" / f, header=None)
                for f in fichiers], ignore_index=True)
X = df.iloc[:, :-1]
y = np.array([chr(64 + int(v)) for v in df.iloc[:, -1]])

# 1. Valeurs propres de tous les axes discriminants (K - 1 = 25)
afd = LinearDiscriminantAnalysis(solver="svd")
Z = afd.fit_transform(X, y)
coords = pd.DataFrame(Z)
moyennes = coords.groupby(y).transform("mean")
inter = ((moyennes - coords.mean()) ** 2).sum()
intra = ((coords - moyennes) ** 2).sum()
vp = (inter / intra).to_numpy()  # lambda = inter / intra
tableau = pd.DataFrame({
    "axe": [f"F{i}" for i in range(1, len(vp) + 1)],
    "valeur_propre": vp,
    "pourcentage": 100 * vp / vp.sum(),
    "cumul": 100 * np.cumsum(vp) / vp.sum(),
    "rapport_correlation": vp / (1 + vp)})
tableau.to_csv(AFD / "valeurs_propres.csv", index=False)
print(tableau.round(3).to_string(index=False))

# 2. AFD et ACP côte à côte, avec les lettres sur les barycentres
Xs = StandardScaler().fit_transform(X)
P = PCA(n_components=2, random_state=42).fit_transform(Xs)
codes = pd.factorize(y, sort=True)[0]
fig, axes = plt.subplots(1, 2, figsize=(18, 8))
for ax, W, titre in [(axes[0], P, "ACP (PC1, PC2)"),
                     (axes[1], Z[:, :2], "AFD (F1, F2)")]:
    ax.scatter(W[:, 0], W[:, 1], c=codes, cmap="gist_ncar", s=6, alpha=0.25)
    for lettre in np.unique(y):
        g = W[y == lettre].mean(axis=0)
        ax.text(g[0], g[1], lettre, fontsize=12, fontweight="bold",
                ha="center", va="center",
                bbox=dict(boxstyle="circle", fc="white", alpha=0.85))
    ax.set_title(titre)
plt.tight_layout()
plt.savefig(ACP / "acp_vs_afd.png", dpi=200)
plt.close()

# 3. Variables qui caractérisent chaque lettre (écart à la moyenne, en écarts-types)
z = pd.DataFrame(Xs, columns=X.columns).groupby(y).mean()
lignes = []
for lettre, ligne in z.iterrows():
    top = ligne.abs().nlargest(5).index
    lignes.append({"lettre": lettre, "variables": " ; ".join(
        f"V{v + 1} ({ligne[v]:+.2f})" for v in top)})
caract = pd.DataFrame(lignes)
caract.to_csv(AFD / "variables_par_classe.csv", index=False)
print(caract.to_string(index=False))