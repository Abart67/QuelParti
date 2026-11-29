# Cartographie politique

Application Streamlit de comparaison d'un profil citoyen avec neuf références politiques.

## Lancer l'application

1. Installer Python 3.10 ou plus récent.
2. Ouvrir un terminal dans le dossier du projet.
3. Créer un environnement virtuel (recommandé) :

```bash
python -m venv .venv
```

Sous Windows :

```powershell
.venv\Scripts\activate
```

4. Installer les dépendances :

```bash
pip install -r requirements.txt
```

5. Lancer :

```bash
streamlit run app.py
```

## Fichiers

- `app.py` : application.
- `positions_references.csv` : matrice des positions préremplies et modifiable.
- `requirements.txt` : dépendances Python.

## Modifier les positions

Ouvrir `positions_references.csv` avec Excel ou un éditeur de texte.
Les colonnes Q1 à Q10 correspondent aux questions affichées dans l'application.
Les lignes correspondent aux partis.
Valeurs autorisées : 1 à 5. Une cellule vide est traitée comme une donnée manquante.

Conserver les noms de colonnes Q1 à Q10 et la première colonne `reference`.
Après modification du CSV, redémarrer l'application ou vider le cache Streamlit.

## Important

Les notes politiques sont une première proposition de codage, à vérifier et corriger. Elles représentent une interprétation des formulations du questionnaire et ne sont pas des données officielles.
