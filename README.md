# Prévision expérimentale de demande municipale

Ce projet explore une chaîne de prévision horaire et de MLOps pour Québec, Montréal, Laval, Gatineau et Lévis. Il combine des sources publiques, une cible synthétique, deux modèles, un registre MLflow local, une API et des outils de supervision.

> **La demande municipale horaire est synthétique : elle n’est pas mesurée.** Les prévisions, les pointes et les alertes sont expérimentales, sans garantie, et impropres à la conduite d’un réseau ou à toute décision opérationnelle. Les scores indiquent dans quelle mesure un modèle retrouve la cible fabriquée, pas sa précision sur une consommation municipale réelle.

## Sommaire

1. [Comprendre le parcours](#parcours)
2. [Préparer l’environnement](#installation)
3. [Sources, droits et provenance](#sources)
4. [Extraction, capture et relecture](#extraction)
5. [Construire la cible synthétique](#synthese)
6. [Valider les données](#validation)
7. [Feast : démonstration facultative](#feast)
8. [Entraîner et évaluer les modèles](#entrainement)
9. [Pipeline isolé](#pipeline)
10. [Suivre les expériences avec MLflow](#mlflow)
11. [Prévoir et servir le modèle](#api)
12. [Docker Compose et supervision](#supervision)
13. [Comparer les distributions et répondre à une dérive](#derive)
14. [Tests et intégration continue](#tests)
15. [Publication et déploiement contrôlés](#deploiement)
16. [Sécurité, limites et dépannage](#limites)
17. [Fichiers et dossiers](#fichiers)

<a id="parcours"></a>
## 1. Comprendre le parcours

Le *machine learning* ajuste ici un modèle sur des exemples, choisit un candidat sur une période ultérieure et l’évalue sur une autre période. Le *MLOps* ajoute des pratiques autour de ce modèle : contrôle des données, conservation des expériences et des artefacts, tests du service et observation de son fonctionnement. Ces briques sont distinctes et ne forment pas une boucle entièrement automatique.

```text
Sources publiques ── capture de réponses brutes, ou extraction en CSV
      │
      └── relecture vérifiée de l’archive → trois CSV de travail
                                           ↓
                        cible synthétique et exclusions → validation
                                           ↓
                       apprentissage 2023 → choix 2024 → test 2025
                                           ↓
                              artefacts → registre MLflow local
                                           ↓
                   modèle servi par l’API → Prometheus → Grafana
```

Feast et les outils de dérive sont des démonstrations séparées. Feast ne fournit pas automatiquement les caractéristiques à l’entraînement ou à l’API. Une dérive ne déclenche ni réentraînement, ni promotion, ni mise en service automatique. Le registre MLflow ne choisit pas automatiquement le fichier chargé par l’API.

<a id="installation"></a>
## 2. Préparer l’environnement

Les exemples utilisent PowerShell depuis la racine du projet et Python 3.12. Ils appellent explicitement l’interpréteur de `.venv`, sans activation. Une connexion est nécessaire pour installer les dépendances, extraire les sources ou demander une météo future. La relecture de l’archive et le pipeline isolé travaillent à partir de fichiers locaux.

Dans PowerShell, placez-vous dans le dossier contenant ce README, puis vérifiez que `src`, `data` et `requirements.txt` sont présents :

```powershell
Set-Location 'CHEMIN_VERS_LE_PROJET'
Get-Location
Get-ChildItem
py -3.12 --version
```

Si le lanceur ou Python 3.12 manque, installez une version compatible depuis [python.org](https://www.python.org/downloads/) avant de poursuivre. Dans une copie où `.venv` n’existe pas encore :

```powershell
if (Test-Path -LiteralPath .\.venv) { throw 'Environnement déjà présent : choisissez une copie de travail neuve.' }
py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Création de l’environnement impossible.' }
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Installation des dépendances impossible.' }
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw 'Installation des outils de test impossible.' }
.\.venv\Scripts\python.exe -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Incohérence de dépendances.' }
```

`venv` isole les paquets ; `pip check` vérifie leurs dépendances déclarées. Les listes sont dans [requirements.txt](requirements.txt) et [requirements-dev.txt](requirements-dev.txt). Une erreur doit être comprise avant de continuer. `$LASTEXITCODE` contient le code de la dernière commande native ; PowerShell ne s’arrête pas nécessairement de lui-même après un échec.

**Effets des commandes.** Les modules `src.*` sont les scripts du projet, pas des scripts externes à télécharger. L’installation récupère toutefois des paquets tiers ; Docker peut récupérer des images ; les extractions et prévisions interrogent des services externes. Les commandes créent selon le cas des environnements, dossiers d’exécution, rapports, magasins ou volumes. Les chemins de sortie sont décrits à chaque étape : utilisez un nom neuf lorsque demandé et examinez une sortie partielle après erreur au lieu de la réutiliser.

<a id="sources"></a>
## 3. Sources, droits et provenance

| Source | Fichier de travail | Rôle et limites |
| --- | --- | --- |
| [Demande provinciale Hydro-Québec](https://donnees.hydroquebec.com/explore/dataset/historique-demande-electricite-quebec/) | [data/province_horaire.csv](data/province_horaire.csv) | Puissance provinciale horaire en MW, hors réseaux autonomes. Elle ne mesure pas la demande d’une ville. |
| [Consommation municipale mensuelle Hydro-Québec](https://donnees.hydroquebec.com/explore/dataset/historique-consommation-secteur-activite-mun-mois/) | [data/totaux_mensuels_sources.csv](data/totaux_mensuels_sources.csv) | Somme en kWh des secteurs numériques disponibles par ville et mois. Un total peut ne pas couvrir toute la consommation locale. |
| [Prévisions archivées Open-Meteo](https://open-meteo.com/en/docs/previous-runs-api) | [data/temperatures_prevues_sources.csv](data/temperatures_prevues_sources.csv) | `temperature_2m_previous_day1`, modèle `gfs_seamless` : température prévue à échéance nominale de 24 heures, non observation. |

Les copies de travail contiennent respectivement 27 020 lignes provinciales, 180 totaux ville-mois et 131 520 lignes météo. On compte trois heures provinciales absentes, 16 totaux vides et 2 460 températures manquantes. Une valeur manquante n’est pas un zéro. Les fournisseurs peuvent réviser les sources ; une nouvelle extraction peut différer.

### Attributions et conditions

Les deux jeux Hydro-Québec sont indiqués sous [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) : créditer Hydro-Québec, joindre la licence, indiquer les transformations et respecter la restriction non commerciale. Ne pas suggérer son approbation du projet. Mention possible : « Données Hydro-Québec, historiques de la demande provinciale et de la consommation municipale par secteur ; données sélectionnées et transformées ; CC BY-NC 4.0. » Inclure les liens des jeux ci-dessus.

Les données Open-Meteo sont indiquées sous [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Créditer [Open-Meteo](https://open-meteo.com/) et NOAA/NCEP, indiquer les modifications et placer un lien vers Open-Meteo près de l’affichage. Les [conditions du service Open-Meteo](https://open-meteo.com/en/terms) sont distinctes de la licence des données : l’offre gratuite est indiquée comme non commerciale et soumise à des quotas. Vérifiez les conditions en vigueur, les obligations des fournisseurs et les autorisations nécessaires avant toute réutilisation. Un accès à un service météo ne lève pas la restriction des données Hydro-Québec.

### Distinguer les deux captures

Le fichier [data/provenance.json](data/provenance.json) décrit une extraction terminée le **6 décembre 2026 UTC**. Il conserve les paramètres et les empreintes des réponses et des CSV, mais pas les corps bruts de ces réponses. Les CSV de `data/capture_2023_2025` et leurs copies à la racine de `data` sont identiques octet pour octet.

L’archive brute `data/archive_brute_2023_2025` contient **36 réponses capturées le 14 décembre 2026 UTC**, leur [manifeste](data/archive_brute_2023_2025/manifeste.jsonl) et le [sceau de fin](data/archive_brute_2023_2025/capture_terminee.json). La relecture de cette archive a reconstruit les trois CSV actuels à l’identique. Les empreintes des 16 réponses Hydro-Québec correspondent à celles inscrites le 6 décembre ; celles des 20 réponses météo diffèrent. Les corps météo du 6 décembre ne sont pas fournis : l’archive du 14 décembre ne prouve pas l’origine ou la date de récupération de copies antérieures, ni une correspondance brute complète entre les deux captures.

Une empreinte SHA-256 identifie des octets et aide à repérer une modification ; elle ne prouve ni leur authenticité ni leur disponibilité à une date passée. Conservez ensemble les données, les réponses brutes lorsqu’elles existent, les manifestes, le code, les dépendances et les résultats.

<a id="extraction"></a>
## 4. Extraction, capture et relecture

Deux chemins sont disponibles :

- [src/extraction.py](src/extraction.py) télécharge les sources et écrit trois CSV et une provenance. Il ne conserve pas les corps bruts et ne construit pas de modèle.
- [src/parcours_brut.py](src/parcours_brut.py) capture les réponses réussies et leur manifeste, les relit, reconstruit les CSV, puis lance synthèse, validation, entraînement et enregistrement MLflow isolé. Avec `--archive`, il relit une archive existante sans redemander les données aux fournisseurs.

La demande provinciale inclut les 719 heures précédant la première heure cible, utiles pour la moyenne sur 720 heures. Les totaux mensuels concernent le même mois 24 mois auparavant. Les requêtes municipales sont paginées et les données météo sont découpées par année. Le code vérifie notamment dates, unités, pages et réponses. Les absences restent absentes. Les erreurs de connexion et certains statuts temporaires sont retentés jusqu’à trois fois ; une extraction peut échouer malgré cela.

### Extraire uniquement les CSV

`--dossier` doit être un nom simple inédit, directement sous `data` : lettres ASCII, chiffres, tirets et soulignés, avec une lettre ou un chiffre au début. Le parent `data` doit être un dossier réel. Les bornes sont des mois locaux inclus. Depuis la racine :

```powershell
.\.venv\Scripts\python.exe -m src.extraction --dossier nouvelle_capture_2023_2025 --debut 2023-01 --fin 2025-12
if ($LASTEXITCODE -ne 0) { throw 'Extraction incomplète : inspecter la sortie avant de recommencer avec un nouveau nom.' }
Get-Content -Raw .\data\nouvelle_capture_2023_2025\provenance.json
```

Choisissez un autre nom s’il existe déjà. La présence de `provenance.json` indique une extraction terminée ; inspectez son bilan. La synthèse normale lit uniquement les trois CSV à la racine de `data`, pas ceux de ce nouveau sous-dossier. Une plage courte peut être extraite, mais l’entraînement décrit plus loin exige une couverture suffisante sur 2023–2025.

Pour examiner la synthèse de cette extraction sans modifier les fichiers livrés, appelez la fonction en mémoire en adaptant le nom du dossier :

```powershell
@'
from pathlib import Path
import pandas as pd
from src.synthese import reconstituer

source = Path('data') / 'nouvelle_capture_2023_2025'
province = pd.read_csv(source / 'province_horaire.csv')
mensuel = pd.read_csv(source / 'totaux_mensuels_sources.csv')
meteo = pd.read_csv(source / 'temperatures_prevues_sources.csv')
heures, exclusions = reconstituer(province, mensuel, meteo)
print('Lignes ville-heure synthétiques :', len(heures))
print('Mois-villes exclus :', len(exclusions))
print(exclusions[:5])
'@ | .\.venv\Scripts\python.exe -
if ($LASTEXITCODE -ne 0) { throw 'Synthèse en mémoire échouée.' }
```

### Relire l’archive fournie

L’exemple crée une sortie inédite hors du projet ; son parent doit exister et ne comporter ni lien symbolique ni jonction. Le parcours recopie l’archive, vérifie son manifeste, ses corps et ses empreintes, puis relit les réponses et lance le pipeline local. Il crée aussi son propre magasin MLflow, sans promouvoir `champion`. Le blocage réseau concerne les appels socket Python et ne remplace pas un pare-feu général.

```powershell
$archiveFournie = (Resolve-Path '.\data\archive_brute_2023_2025').Path
$relectureFournie = Join-Path ([System.IO.Path]::GetTempPath()) ('municipal-relecture-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -B -m src.parcours_brut --sortie $relectureFournie --archive $archiveFournie --debut 2023-01 --fin 2025-12
if ($LASTEXITCODE -ne 0) { throw "Relecture incomplète. Consulter $relectureFournie\journal.log" }
Get-Content -Raw (Join-Path $relectureFournie 'SUCCES.json')
```

Si le répertoire temporaire ou un de ses parents est un lien ou une jonction, choisissez un autre parent autorisé. `SUCCES.json` marque la fin ; `journal.log`, le dossier `archive`, le code copié et `pipeline/` permettent d’examiner le travail. Une sortie partielle ne doit pas être réutilisée.

### Capturer puis relire de nouvelles réponses

Cette commande **appelle les fournisseurs**, consomme du réseau et entraîne un modèle. Vérifiez préalablement quotas et conditions, puis utilisez deux sorties neuves :

```powershell
$capture = Join-Path ([System.IO.Path]::GetTempPath()) ('municipal-capture-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -B -m src.parcours_brut --sortie $capture --debut 2023-01 --fin 2025-12
if ($LASTEXITCODE -ne 0) { throw "Capture incomplète. Consulter $capture\journal.log" }
Get-Content -Raw (Join-Path $capture 'SUCCES.json')
$relecture = Join-Path ([System.IO.Path]::GetTempPath()) ('municipal-relecture-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -B -m src.parcours_brut --sortie $relecture --archive (Join-Path $capture 'archive') --debut 2023-01 --fin 2025-12
if ($LASTEXITCODE -ne 0) { throw "Relecture incomplète. Consulter $relecture\journal.log" }
Get-Content -Raw (Join-Path $relecture 'SUCCES.json')
```

Dans l’essai du 14 décembre 2026, les CSV, l’historique, les métriques et les prédictions comparés étaient identiques entre capture et relecture. Les deux fichiers `modele.joblib` entraînés avaient cependant des empreintes différentes. La répétition d’une exécution ne garantit donc pas des fichiers modèle identiques octet pour octet.

<a id="synthese"></a>
## 5. Construire la cible synthétique

Pour une ville et une heure, [src/synthese.py](src/synthese.py) combine :

1. **Base municipale :** le total en kWh du même mois 24 mois auparavant est divisé par 1 000, puis par le nombre réel d’heures du mois de référence. La base obtenue est une puissance moyenne en MW.
2. **Forme horaire :** cette base est multipliée par la demande provinciale de l’instant divisée par sa moyenne sur 720 heures. La mesure provinciale datée `t` décrit l’heure se terminant à `t` ; la cible et la météo datées `t` décrivent l’heure commençant à `t`.
3. **Correction météo illustrative :** le facteur utilise le froid sous 18 °C et la chaleur au-dessus de 22 °C. Ses coefficients ne sont pas calibrés sur des mesures municipales horaires.

Extrait réel du calcul, après contrôle des entrées et des heures disponibles :

```python
cold = np.clip(18 - temp.to_numpy(), 0, 50)
heat = np.clip(temp.to_numpy() - 22, 0, 50)
demande = (total / 1000 / nombre_heures) * (pv.to_numpy() / pm.to_numpy()) * (1 + 0.02*cold + 0.01*heat)
```

La somme des heures produites n’est pas nécessairement égale au total mensuel réel ou au total de référence. Si une donnée nécessaire manque, le mois-ville entier est exclu, sans interpolation. Le [bilan livré](data/municipal/exclusions.json) indique les raisons. Le calcul vérifié a produit 96 297 lignes ville-heure et exclu 48 des 180 mois-ville examinés. Cette sélection rétrospective de mois complets peut biaiser les résultats.

Les instants sont en UTC ; les mois, jours et années sont calculés dans `America/Toronto`. Un jour civil peut comporter 23 ou 25 heures lors d’un changement d’heure. Les dates locales affichées avec leur décalage permettent de distinguer les instants répétés.

### Refaire manuellement sans remplacer les fichiers livrés

La synthèse et l’entraînement refusent normalement d’écraser leurs sorties. Le projet contient déjà l’historique et les artefacts. Ce bloc crée une copie minimale **hors du projet**, réutilise l’interpréteur installé et revient ensuite à la racine initiale :

```powershell
$racine = (Get-Location).Path
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$manuel = Join-Path ([System.IO.Path]::GetTempPath()) ('municipal-manuel-' + [guid]::NewGuid().ToString('N'))
if (Test-Path -LiteralPath $manuel) { throw 'La sortie existe déjà.' }
New-Item -ItemType Directory -Path $manuel -ErrorAction Stop | Out-Null
New-Item -ItemType Directory -Path (Join-Path $manuel 'data') -ErrorAction Stop | Out-Null
Copy-Item -Path .\src -Destination $manuel -Recurse -ErrorAction Stop
Copy-Item -Path .\data\province_horaire.csv, .\data\totaux_mensuels_sources.csv, .\data\temperatures_prevues_sources.csv -Destination (Join-Path $manuel 'data') -ErrorAction Stop
try {
    Set-Location $manuel -ErrorAction Stop
    & $python -m src.synthese
    if ($LASTEXITCODE -ne 0) { throw 'Échec de la synthèse.' }
    & $python -m src.validation --demontrer-corruptions --rapport .\validation.json
    if ($LASTEXITCODE -ne 0) { throw 'Échec de la validation.' }
    & $python -m src.entrainement
    if ($LASTEXITCODE -ne 0) { throw 'Échec de l’entraînement.' }
    Get-Content -Raw .\data\municipal\exclusions.json
} finally {
    Set-Location $racine
}
```

La copie contient alors son propre `data/municipal/`, `validation.json` et `artefacts/`. Pour refaire un essai, choisissez une nouvelle copie. Le [pipeline isolé](#pipeline) effectue ces étapes en conservant aussi un journal et une provenance.

<a id="validation"></a>
## 6. Valider les données

La **validation des données** contrôle un contrat de fichier ; l’évaluation du modèle mesure ensuite l’écart de ses prédictions à la cible. Une validation réussie ne prouve ni l’origine, ni la représentativité, ni la justesse métier.

[src/validation.py](src/validation.py) vérifie les colonnes requises, la présence de lignes et de villes non vides, les dates avec fuseau, l’unicité ville-instant en UTC, les nombres finis, une demande strictement positive et une température entre −70 et 60 °C inclus. L’option de démonstration altère des copies en mémoire pour vérifier leur rejet ; elle ne modifie pas le CSV.

```powershell
.\.venv\Scripts\python.exe -m src.validation --demontrer-corruptions
if ($LASTEXITCODE -ne 0) { throw 'Validation échouée ou démonstration incomplète.' }
```

Sans `--rapport`, le JSON est affiché. Pour créer un rapport, ajouter `--rapport CHEMIN_NEUF.json` ; un fichier existant est refusé. `--fichier` permet de choisir un autre CSV. Les codes sont 0 pour une validation réussie, 1 pour un contrôle échoué et 2 pour une erreur de lecture ou d’exécution.

### Great Expectations : validation facultative

[src/validation_gx.py](src/validation_gx.py) emploie Great Expectations 1.24.1 dans un contexte en mémoire. Il vérifie notamment les cinq noms autorisés, les heures entières avec fuseau, les doublons et les bornes numériques. Il teste ensuite une copie corrompue lorsque la source est conforme. Ces règles complètent les contrôles natifs et ne sont pas identiques ; par exemple, le validateur natif exige seulement une ville renseignée.

Installez [requirements-validation.txt](requirements-validation.txt) dans un environnement neuf distinct :

```powershell
if (Test-Path -LiteralPath .\.venv-validation) { throw 'Choisissez un environnement neuf.' }
py -3.12 -m venv .venv-validation
if ($LASTEXITCODE -ne 0) { throw 'Création de l’environnement impossible.' }
.\.venv-validation\Scripts\python.exe -m pip install -r requirements-validation.txt
if ($LASTEXITCODE -ne 0) { throw 'Installation Great Expectations impossible.' }
.\.venv-validation\Scripts\python.exe -m src.validation_gx
if ($LASTEXITCODE -ne 0) { throw 'Validation Great Expectations non réussie.' }
```

Le JSON est affiché, sans rapport écrit. `--csv CHEMIN` sélectionne une autre entrée. Le code 0 indique source conforme et copie corrompue rejetée ; 1 signale un contrôle échoué ; 2, notamment une erreur de lecture. Le contexte GX est éphémère. Ces contrôles ne prouvent pas la complétude temporelle ou la disponibilité historique des valeurs.

<a id="feast"></a>
## 7. Feast : démonstration facultative

Un magasin de caractéristiques aide à définir et retrouver des variables de façon cohérente. La démonstration [src/feast_demo.py](src/feast_demo.py) prépare un Parquet et une vue déclarée dans [feature_store/municipal_features.py](feature_store/municipal_features.py). Elle utilise la ville et l’heure cible comme clés, puis la température prévue et les champs de calendrier. Elle n’exporte pas la cible de consommation et n’alimente pas automatiquement le modèle ou l’API.

La jointure historique recherche une ligne de même ville et même heure cible, dont l’événement est antérieur ou égal à l’instant de requête, avec un TTL de 48 heures. La vue est hors ligne ; la configuration d’un magasin en ligne ne signifie pas qu’elle y est matérialisée. L’événement est **calculé** à heure cible moins 24 heures : cette convention ne prouve pas la date réelle de publication ou de disponibilité de la prévision météo.

Avec l’historique synthétique présent, créez un environnement neuf et installez [requirements-feast.txt](requirements-feast.txt) :

```powershell
if (Test-Path -LiteralPath .\.venv-features) { throw 'Choisissez un environnement neuf.' }
py -3.12 -m venv .venv-features
if ($LASTEXITCODE -ne 0) { throw 'Création de l’environnement impossible.' }
.\.venv-features\Scripts\python.exe -m pip install -r requirements-feast.txt
if ($LASTEXITCODE -ne 0) { throw 'Installation Feast impossible.' }
.\.venv-features\Scripts\python.exe -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Incohérence de dépendances Feast.' }
.\.venv-features\Scripts\python.exe -m src.feast_demo preparer
if ($LASTEXITCODE -ne 0) { throw 'Préparation Feast échouée.' }
.\.venv-features\Scripts\python.exe -m src.feast_demo enregistrer
if ($LASTEXITCODE -ne 0) { throw 'Enregistrement Feast échoué.' }
.\.venv-features\Scripts\python.exe -m src.feast_demo demontrer
if ($LASTEXITCODE -ne 0) { throw 'Démonstration Feast échouée.' }
```

`preparer` crée `feature_store/data/meteo_calendrier.parquet` ; `enregistrer` crée un registre local et peut créer un magasin SQLite. La démonstration vérifie notamment que la jointure est vide une seconde avant l’événement supposé et disponible à cet événement. Les commandes de création refusent par défaut leurs fichiers existants. Pour recommencer sans remplacement, utilisez une nouvelle copie ; `--ecraser` autorise explicitement des modifications et doit être utilisé seulement après vérification. Après déplacement du projet, réenregistrez la vue : le chemin de sa source est absolu.

<a id="entrainement"></a>
## 8. Entraîner et évaluer les modèles

[src/commun.py](src/commun.py) transforme la ville, l’heure UTC et la température prévue en caractéristiques : température, heure locale, jour de semaine, mois, indicateur d’hiver et indicateurs de ville. L’entraînement et la prévision utilisent la même transformation ; chaque heure est prévue indépendamment.

[src/entrainement.py](src/entrainement.py) ajuste deux candidats sur 2023 : une régression Ridge avec standardisation et un modèle à arbres `HistGradientBoostingRegressor`. Il choisit la plus petite erreur absolue moyenne horaire globale de 2024. Le gagnant reste ajusté sur 2023, sans nouvel ajustement sur 2024, et seul ce gagnant est évalué sur 2025. Chaque ville doit avoir des données dans les trois années, des exemples hivernaux en 2023 et au moins une semaine complète en 2025.

Extrait réel des paramètres et de la sélection :

```python
candidats = {
    "Ridge_StandardScaler": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=250, max_leaf_nodes=31, min_samples_leaf=30,
        learning_rate=0.06, l2_regularization=1.0, early_stopping=False, random_state=42),
}
```

```python
gagnant = min(candidats, key=lambda n: validation[n]["mae_mw"])
modele = candidats[gagnant]
prediction_train = modele.predict(X.loc[train])
prediction = modele.predict(X.loc[test])
```

La **MAE** est la moyenne des écarts absolus en MW ; la **RMSE** donne davantage de poids aux grandes erreurs ; le **R²** compare les résultats à une référence constante et peut être négatif. Les scores ne concernent que la cible synthétique et les lignes disponibles.

| Période locale | Rôle | Lignes ville-heure | MAE globale du gagnant |
| --- | --- | ---: | ---: |
| 2023 | Apprentissage | 31 339 | Non indiquée dans le JSON livré |
| 2024 | Validation et sélection | 28 483 | 76,15 MW |
| 2025 | Test du gagnant | 36 475 | 80,46 MW |

Le gagnant indiqué par [artefacts/metriques.json](artefacts/metriques.json) est `HistGradientBoosting`. La MAE de Ridge en 2024 est de 362,89 MW. Le JSON livré est antérieur au calcul de la métrique d’entraînement du gagnant : le code actuel peut la produire, mais elle ne figure pas dans ce fichier. Consultez aussi la couverture et les scores par ville : Québec ne comprend que février, mars et août en validation 2024, et les données de 2025 vont de janvier à octobre pour chaque ville. Les 31 339 lignes de 2023 comptent des **ville-heures**, pas des heures distinctes d’une seule ville.

L’évaluation contient 210 ville-semaines complètes en 2025, avec une MAE pondérée de 79,06 MW. Ces semaines utilisent des prévisions météo historiques nominales à 24 heures pour chaque heure. Elles ne valident pas une météo émise réellement à J−7 pour l’ensemble d’une semaine. Le jeu 2025 ayant déjà été examiné plusieurs fois, une future évaluation finale indépendante nécessite une nouvelle période réservée.

Les sorties sont [artefacts/modele.joblib](artefacts/modele.joblib), le JSON de métriques et [artefacts/predictions_test.csv](artefacts/predictions_test.csv). Le premier contient le modèle et son contrat d’utilisation ; le dernier compare cible et estimation sur les heures de test disponibles. Pour un autre entraînement, `--sortie CHEMIN_NEUF` choisit un répertoire distinct ; la prévision et le suivi par défaut continuent de lire `artefacts/` et n’utilisent pas automatiquement ce nouveau répertoire.

<a id="pipeline"></a>
## 9. Pipeline isolé

[src/pipeline.py](src/pipeline.py) part des trois CSV de la racine `data`. Il copie les entrées et les modules nécessaires, contrôle leurs empreintes, construit l’historique, valide, entraîne et enregistre par défaut une version dans un magasin MLflow propre à la sortie. Il ne télécharge pas de données, ne promeut pas `champion` et ne remplace pas les artefacts fournis. La documentation unique et la provenance sont copiées lorsqu’elles sont disponibles.

La sortie doit être inexistante et son parent doit exister. L’exemple choisit un nom inédit hors du projet :

```powershell
$sortie = Join-Path ([System.IO.Path]::GetTempPath()) ('municipal-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -B -m src.pipeline --sortie $sortie
if ($LASTEXITCODE -ne 0) { throw "Échec du pipeline. Consulter $sortie\journal.log" }
Get-Content -Raw (Join-Path $sortie 'provenance_pipeline.json')
Get-Content -Raw (Join-Path $sortie 'enregistrement_mlflow.json')
```

La sortie contient les copies, l’historique et les exclusions, `validation.json`, les trois artefacts, `journal.log`, la provenance et le magasin `mlruns/`. Pour omettre le suivi, ajouter `--sans-mlflow` et choisir une autre sortie neuve : aucun magasin ni version MLflow ne sera créé. Une erreur peut laisser un dossier partiel ; examinez-le et utilisez un autre nom pour recommencer. Les versions et la plateforme peuvent modifier les résultats ou les octets produits. Les chemins d’artefacts du magasin sont liés à son emplacement : un déplacement n’est pas automatiquement portable.

<a id="mlflow"></a>
## 10. Suivre les expériences avec MLflow

Une **expérience** regroupe des essais ; un **run** enregistre un essai, ses paramètres, ses métriques et ses fichiers ; une **version de registre** référence un artefact de modèle. Dans [src/suivi.py](src/suivi.py), l’expérience s’appelle `municipal_synthetique` et le modèle enregistré `demande_municipale_synthetique`.

`enregistrer` lit les artefacts et l’historique déjà présents, les contrôle et crée un run et une version. Il ne lance pas l’apprentissage et ne modifie pas l’alias `champion`. Les sources et le code disponibles sont archivés avec un manifeste et leurs empreintes. Une empreinte ne constitue pas une signature. Évitez d’archiver des secrets ou des données sensibles.

```powershell
.\.venv\Scripts\python.exe -m src.suivi enregistrer
if ($LASTEXITCODE -ne 0) { throw 'Échec de l’enregistrement MLflow.' }
.\.venv\Scripts\python.exe -m src.suivi info
if ($LASTEXITCODE -ne 0) { throw 'Échec de la lecture du registre.' }
```

Ces commandes créent ou modifient `mlruns/` ; `info` peut initialiser le magasin. Les anciennes expériences et versions ne sont pas incluses. Conservez la base, les artefacts et leur marqueur à leur emplacement : un magasin copié ou déplacé peut être refusé et aucune migration automatique n’est prévue.

### Ouvrir l’interface visuelle

Après avoir enregistré au moins un essai avec la commande précédente, ouvrez un autre terminal PowerShell à la racine du projet. Démarrez l’interface en lui indiquant la base créée par le projet :

```powershell
if (-not (Test-Path -LiteralPath .\mlruns\mlflow.db)) { throw 'Base MLflow absente : enregistrez d’abord un essai depuis la racine du projet.' }
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri 'sqlite:///mlruns/mlflow.db' --host 127.0.0.1 --port 5000
```

Laissez ce terminal ouvert et visitez `http://127.0.0.1:5000` dans le navigateur. Dans **Experiments**, ouvrez `municipal_synthetique`, puis un run pour examiner ses paramètres, ses métriques et ses artefacts. Dans **Models**, ouvrez `demande_municipale_synthetique` pour voir les versions enregistrées et, s’il est défini, l’alias `champion`. Les noms exacts des menus peuvent varier avec la version de MLflow. `Ctrl+C` dans le terminal arrête l’interface ; si le port est déjà utilisé, choisissez par exemple `--port 5001` et ouvrez cette nouvelle adresse. Cette interface locale peut aussi modifier le magasin : ne l’exposez pas sur Internet sans protections appropriées.

Après inspection de `info`, et seulement si la version choisie existe, est prête et a une provenance et une empreinte contrôlées, associez explicitement l’alias. Remplacez `1` par le numéro réel :

```powershell
.\.venv\Scripts\python.exe -m src.suivi promouvoir --version 1
if ($LASTEXITCODE -ne 0) { throw 'Promotion refusée.' }
.\.venv\Scripts\python.exe -m src.suivi info
```

Pour revenir à une version existante et vérifiée, remplacez à nouveau `1` par le numéro approprié :

```powershell
.\.venv\Scripts\python.exe -m src.suivi rollback --version 1
if ($LASTEXITCODE -ne 0) { throw 'Retour de l’alias refusé.' }
.\.venv\Scripts\python.exe -m src.suivi info
```

Ces deux opérations réaffectent seulement `champion`. **L’API ne consulte pas cet alias** : elle charge un fichier au démarrage. La promotion ou le retour dans MLflow ne copie pas l’artefact, ne recharge pas le processus et ne déploie rien sur Azure.

<a id="api"></a>
## 11. Prévoir et servir le modèle

La prévision utilise une météo actuelle Open-Meteo et un modèle `joblib` de confiance compatible. Les villes sont Québec, Montréal, Laval, Gatineau et Lévis ; les accents sont facultatifs. L’horizon est de **1 ou 7 jours civils à partir de demain** dans `America/Toronto`. Les changements d’heure peuvent modifier le nombre d’heures.

En ligne de commande, depuis la racine :

```powershell
.\.venv\Scripts\python.exe -m src.prevision --ville Quebec --jours 1
if ($LASTEXITCODE -ne 0) { throw 'Première prévision échouée.' }
.\.venv\Scripts\python.exe -m src.prevision --ville Montreal --jours 7
if ($LASTEXITCODE -ne 0) { throw 'Seconde prévision échouée.' }
```

[src/prevision.py](src/prevision.py) affiche les heures, la pointe de chaque jour et les mois non représentés à l’entraînement. Le seuil par ville est le 95e percentile des heures hivernales synthétiques d’apprentissage. Le signal comparé à ce seuil est expérimental, pas une alerte réseau. Une météo manquante ou invalide provoque une erreur sans interpolation.

### API locale sans conteneur

Dans un terminal dédié, après installation et vérification du modèle :

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Laissez ce terminal ouvert. Dans un second terminal, les routes de [src/api.py](src/api.py) sont accessibles sur `http://127.0.0.1:8000` :

| Route | Utilité |
| --- | --- |
| `GET /docs` | Interface interactive pour lire le contrat et essayer l’API. |
| `GET /health` | État de chargement du modèle ; 503 s’il est indisponible. |
| `GET /modele` | Nom, version, variables, seuils et `sha256_modele` du modèle chargé. |
| `POST /prevoir` | Prévisions horaires, pointe de la période, seuil et alerte expérimentale. |
| `GET /metrics` | Mesures au format Prometheus. |

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health'
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/modele'
$corps = @{ ville = 'quebec'; jours = 1 } | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/prevoir' -Method Post -ContentType 'application/json' -Body $corps
$corps7 = @{ ville = 'montreal'; jours = 7 } | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/prevoir' -Method Post -ContentType 'application/json' -Body $corps7
```

La documentation interactive est à `http://127.0.0.1:8000/docs`. Une entrée invalide renvoie 422, une météo inaccessible ou incomplète 502 et un modèle indisponible 503. La pointe API concerne toute la période demandée ; le programme local donne un résumé par jour. La météo future a des échéances variables, différentes des archives nominales à 24 heures utilisées lors de l’évaluation.

### Identité et retour arrière du service

`VERSION_MODELE=courante` charge `artefacts/modele.joblib`. Une version nommée charge `artefacts/versions/<version>/modele.joblib` ; le nom est limité aux caractères autorisés par le code. L’API calcule le SHA-256 des octets lus, puis désérialise et vérifie le contrat, les villes, les variables et la version de scikit-learn. La valeur est consultable par `/modele`.

Le modèle fourni a pour empreinte `dc22a3a44297ed6583b1cd4128ec54f74bb3ce474c1e713b66833ba9879bbc38`. Elle aide à comparer les octets mais n’établit pas leur origine fiable. **Un fichier `joblib` peut exécuter du code au chargement** : n’utilisez qu’un artefact de confiance et protégez son emplacement en écriture.

Le processus charge le modèle une seule fois. Pour un retour local, conservez au préalable un modèle de confiance sous une version nommée, vérifiez son empreinte, choisissez `VERSION_MODELE`, puis redémarrez ou recréez le service et contrôlez `/health`, `/modele` et une prévision. Ne remplacez pas un artefact sans sauvegarde explicite. Dans Azure, vérifiez séparément l’image, la révision et le trafic de l’application ; un changement de fichier local ou d’alias MLflow ne les modifie pas.

<a id="supervision"></a>
## 12. Docker Compose et supervision

Le [Dockerfile](Dockerfile) inclut le modèle fourni dans l’image. Le [docker-compose.yml](docker-compose.yml) démarre l’API, Prometheus et Grafana sur des ports liés à `127.0.0.1`. Il monte `artefacts/` en lecture seule dans l’API : ce montage masque le dossier d’artefacts de l’image. Vérifiez donc que le fichier local monté est fiable et compatible. Pour la construction CI, le modèle doit aussi être présent dans le checkout.

Avec Docker et Compose disponibles, un mot de passe Grafana et les ressources nécessaires, démarrez volontairement les services :

```powershell
$secret = Read-Host -Prompt 'Mot de passe Grafana' -AsSecureString
$pointeur = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secret)
try { $env:GRAFANA_PASSWORD = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointeur) } finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointeur) }
docker compose up -d --build
if ($LASTEXITCODE -ne 0) { throw 'Échec du démarrage Compose.' }
docker compose ps
if ($LASTEXITCODE -ne 0) { throw 'Impossible de vérifier les services Compose.' }
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health'
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/modele'
```

La variable est transmise à Compose et peut être lisible par des processus autorisés. Grafana utilise initialement l’utilisateur `admin` à `http://127.0.0.1:3000` ; le mot de passe initial persiste dans son volume. Changer la variable ne le réinitialise pas automatiquement. Prometheus est accessible à `http://127.0.0.1:9090`.

### Préparer et sélectionner une version locale

Avant un changement, si `v1` n’existe pas encore, le bloc suivant conserve une copie du modèle courant. Vérifiez préalablement sa provenance et comparez l’empreinte affichée à celle attendue :

```powershell
$versionDir = '.\artefacts\versions\v1'
if (Test-Path -LiteralPath $versionDir) { throw 'La version v1 existe déjà : choisissez un autre nom.' }
New-Item -ItemType Directory -Path $versionDir -Force -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath .\artefacts\modele.joblib -Destination (Join-Path $versionDir 'modele.joblib') -ErrorAction Stop
Get-FileHash -Algorithm SHA256 (Join-Path $versionDir 'modele.joblib')
```

Pour servir ultérieurement cette copie contrôlée, avec `GRAFANA_PASSWORD` encore défini dans la session Compose :

```powershell
$env:VERSION_MODELE = 'v1'
docker compose up -d --no-deps --force-recreate api
if ($LASTEXITCODE -ne 0) { throw 'Recréation du service API échouée.' }
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health'
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/modele'
```

Vérifiez la version et l’empreinte renvoyées, puis envoyez une prévision. Cette recréation peut interrompre le service. Pour une autre version, adaptez ensemble le nom de dossier et `VERSION_MODELE`. L’exemple n’agit ni sur le registre MLflow ni sur Azure.

Pour arrêter les services sans supprimer les volumes :

```powershell
docker compose down
Remove-Item Env:GRAFANA_PASSWORD -ErrorAction SilentlyContinue
Remove-Item Env:VERSION_MODELE -ErrorAction SilentlyContinue
Remove-Variable secret, pointeur -ErrorAction SilentlyContinue
```

Prometheus collecte `/metrics` toutes les 15 secondes et conserve les séries sept jours selon [supervision/prometheus.yml](supervision/prometheus.yml). Le [tableau de bord Grafana](supervision/grafana/dashboards/municipal.json) affiche notamment requêtes, erreurs, latence, CPU, mémoire, identité du modèle et distributions. Certains panneaux de taux nécessitent plusieurs collectes et des requêtes. Les métriques du processus sont réinitialisées au redémarrage et ne mesurent pas la précision du modèle. Les volumes persistent après l’arrêt ; `depends_on` ne garantit pas qu’un service est déjà prêt. Aucun système de notification automatique opérationnelle n’est démontré.

La configuration Prometheus et le tableau Grafana décrits ici sont locaux. Ils ne démontrent pas leur déploiement dans Azure. Les configurations ne prouvent pas leur démarrage effectif.

<a id="derive"></a>
## 13. Comparer les distributions et répondre à une dérive

Une dérive signifie qu’une distribution ou la composition des données change entre une référence et un jeu courant. Elle n’établit pas à elle seule une baisse de précision. Les saisons, les heures manquantes et la dépendance entre observations peuvent modifier les résultats.

### Comparaison native

[src/derive.py](src/derive.py) compare la demande synthétique et la température prévue, globalement et par ville commune. Il signale aussi les villes apparues ou disparues. Il calcule la statistique de Kolmogorov-Smirnov, une p-valeur corrigée par Bonferroni et une distance de Wasserstein. Par défaut, il exige au moins 20 lignes par jeu et par groupe. Le signal numérique exige à la fois une p-valeur corrigée inférieure à 0,05 et une statistique KS d’au moins 0,10.

Ce contrôle compare volontairement le même fichier à lui-même, puis simule un décalage de 20 °C en mémoire. Ce n’est pas un événement observé ; le CSV et la cible ne sont pas modifiés :

```powershell
.\.venv\Scripts\python.exe -m src.derive --courant .\data\municipal\historique_synthetique.csv
if ($LASTEXITCODE -ne 0) { throw 'Comparaison incomplète.' }
.\.venv\Scripts\python.exe -m src.derive --courant .\data\municipal\historique_synthetique.csv --simuler-decalage-temperature 20
if ($LASTEXITCODE -ne 0) { throw 'Comparaison simulée incomplète.' }
```

Pour un jeu courant distinct et comparable, utilisez `--courant CHEMIN.csv` et éventuellement `--reference CHEMIN.csv`. `--rapport CHEMIN_NEUF.json` crée un rapport sans écraser un fichier existant. Le code 0 signifie que la comparaison a été effectuée, même si une dérive est détectée ; 3 indique des données insuffisantes et 2 une erreur.

### Evidently

[src/derive_evidently.py](src/derive_evidently.py) produit trois cas pour les températures **prévues** de Montréal : copie identique de février 2024, copie avec +20 °C simulés, et comparaison de février 2024 à février 2025. La copie identique vérifie le câblage, tandis que le décalage artificiel est un contrôle positif ; la comparaison saisonnière utilise des données non modifiées. Les fenêtres diffèrent en taille et les heures sont autocorrélées : le test KS et son seuil de p-valeur 0,05 sont indicatifs, pas une mesure directe de performance.

Les neuf rapports historiques de dérive sont absents de cette copie. Pour générer les rapports Evidently dans un environnement séparé et un dossier neuf :

```powershell
if (Test-Path -LiteralPath .\.venv-evidently) { throw 'Choisissez un environnement neuf.' }
py -3.12 -m venv .venv-evidently
if ($LASTEXITCODE -ne 0) { throw 'Création de l’environnement impossible.' }
.\.venv-evidently\Scripts\python.exe -m pip install -r requirements-evidently.txt
if ($LASTEXITCODE -ne 0) { throw 'Installation Evidently impossible.' }
$dossier = Join-Path ([System.IO.Path]::GetTempPath()) ('evidently-' + [guid]::NewGuid().ToString('N'))
.\.venv-evidently\Scripts\python.exe -m src.derive_evidently --dossier $dossier
if ($LASTEXITCODE -ne 0) { throw 'Génération Evidently incomplète.' }
Get-Content -Raw (Join-Path $dossier 'contexte.json') | ConvertFrom-Json
```

Les trois cas produisent chacun un HTML et un JSON ; `contexte.json` décrit les fenêtres et l’empreinte de la source. Un dossier existant est refusé. En cas d’erreur, un dossier partiel peut rester ; choisissez un autre nom. Inspectez les rapports avant partage, car ils peuvent révéler des statistiques et des dates.

### Réponse manuelle

1. Contrôler la qualité, les valeurs manquantes, les unités, les villes et la provenance. Comparer des périodes et saisons pertinentes.
2. Examiner l’ampleur et les causes possibles du changement. Évaluer séparément les performances avec des cibles appropriées et indépendantes lorsqu’elles existent.
3. Si nécessaire, lancer volontairement un nouvel entraînement isolé et comparer ses résultats et sa provenance. Ne pas réutiliser 2025 comme nouveau test indépendant.
4. Décider explicitement de conserver ou de proposer un modèle. Enregistrer, contrôler et déployer séparément toute version retenue, puis vérifier le service.

Aucune surveillance continue de la dérive ni boucle de réentraînement, promotion et déploiement automatiques n’est démontrée.

<a id="tests"></a>
## 14. Tests et intégration continue

Après l’installation de `requirements-dev.txt`, la suite principale se lance depuis la racine :

```powershell
.\.venv\Scripts\python.exe -m pytest
if ($LASTEXITCODE -ne 0) { throw 'Échec des tests ou aucun test collecté.' }
.\.venv\Scripts\python.exe -m ruff check --isolated --no-cache --target-version py312 --select E9,F63,F7,F82 src tests
if ($LASTEXITCODE -ne 0) { throw 'Contrôle Ruff en échec.' }
```

Ruff vérifie ici un ensemble ciblé d’erreurs statiques, distinct de pytest. Les tests peuvent créer des caches et des fichiers temporaires. Exemples ciblés :

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_extraction.py tests/test_parcours_brut.py
if ($LASTEXITCODE -ne 0) { throw 'Tests extraction ou parcours brut échoués.' }
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_pipeline.py tests/test_entrainement_evaluation.py tests/test_mlops.py
if ($LASTEXITCODE -ne 0) { throw 'Tests pipeline, entraînement ou suivi échoués.' }
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_api.py tests/test_identite_modele.py
if ($LASTEXITCODE -ne 0) { throw 'Tests API ou identité du modèle échoués.' }
```

Les tests API utilisent notamment une météo simulée ; ils ne prouvent pas le fonctionnement du service météo en ligne ni d’un déploiement réel. Les tests des outils facultatifs nécessitent leurs propres dépendances :

```powershell
.\.venv-validation\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_validation_gx.py
if ($LASTEXITCODE -ne 0) { throw 'Tests Great Expectations échoués ou non collectés.' }
.\.venv-features\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_feast_demo.py
if ($LASTEXITCODE -ne 0) { throw 'Tests Feast échoués ou non collectés.' }
.\.venv-evidently\Scripts\python.exe -m pip install 'pytest>=8,<10'
if ($LASTEXITCODE -ne 0) { throw 'Installation de pytest pour Evidently impossible.' }
.\.venv-evidently\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_derive_evidently.py
if ($LASTEXITCODE -ne 0) { throw 'Tests Evidently échoués ou non collectés.' }
```

Vérifiez `$LASTEXITCODE` immédiatement après chaque test. Un test ignoré parce qu’une dépendance manque ne vérifie pas cette intégration ; un module seul peut renvoyer 5 si aucun test n’est collecté.

### Résultats de vérification

Le 15 décembre 2026, après adaptation de deux références internes au README et ajout de deux tests, la suite principale a donné **105 tests réussis et 5 ignorés** sur une copie temporaire. Le contrôle Ruff ciblé a réussi. Les cinq tests ignorés dépendent d’intégrations facultatives ou de leur environnement.

Avant ces adaptations, les suites séparées Feast, Great Expectations et Evidently avaient réussi avec respectivement **12, 34 et 7 tests**. Elles n’ont pas été relancées après ces changements. Les commandes Feast `preparer`, `enregistrer` et `demontrer` ont aussi été exécutées auparavant. Ces résultats décrivent les copies et environnements utilisés et ne garantissent pas les résultats d’une exécution future.

Le pipeline complet et le parcours de capture/relecture ont également réussi le 14 décembre dans des sorties temporaires distinctes. Docker et Compose n’ont pas été exécutés lors de cette vérification faute de moteur disponible ; aucune construction Docker récente n’est attestée. Les exemples PowerShell doivent être vérifiés dans l’environnement où ils sont utilisés.

### Workflows

Le workflow [.github/workflows/ci.yml](.github/workflows/ci.yml) déclenche `verifier` sur chaque push, chaque pull request et un lancement manuel. Il installe Python 3.12 et les dépendances de développement, exécute Ruff et pytest avec couverture, puis construit une image locale sans la publier. Le workflow [.github/workflows/tests-complementaires.yml](.github/workflows/tests-complementaires.yml) se déclenche aussi sur push, pull request et lancement manuel ; sa matrice teste séparément Feast, Great Expectations et Evidently.

Ces fichiers décrivent des tâches prévues. Au 15 décembre 2026, le workflow principal n’a pas encore été exécuté dans le nouveau dépôt et aucun déploiement depuis ce dépôt n’a été effectué.

<a id="deploiement"></a>
## 15. Publication et déploiement contrôlés

Les trois jobs de publication ou déploiement du workflow principal sont **désactivés par défaut** : leurs variables doivent valoir `true` pour rendre les jobs admissibles. GitHub compare ces chaînes sans distinguer la casse ; le workflow vérifie aussi que la référence est exactement `refs/heads/main`.

| Job et variable | Conditions et effet |
| --- | --- |
| `publier_image` — `ENABLE_GHCR_PUBLISH` | Après réussite de `verifier`, uniquement sur push vers `main` ou lancement manuel ciblant `main`. Construit une image, démarre un conteneur et contrôle `/health`, puis publie sur GHCR. |
| `deployer_azure` — `ENABLE_AZURE_DEPLOY` | Après publication réussie, avec `ENABLE_GHCR_PUBLISH=true`, sur push ou lancement manuel ciblant `main`. Met à jour la Container App existante `api-demande-meteo` dans `rg-demande-meteo-mlops`. |
| `deployer` — `ENABLE_DEPLOY` | Chemin privé indépendant d’Azure, après `verifier`, uniquement sur push vers `main`. Il doit rester inactif par défaut ; le lancement manuel ne le déclenche pas. |

L’image GHCR est **distincte** et son nom dérive du nouveau dépôt : `ghcr.io/<propriétaire>/<dépôt>-api:<sha>`, avec le chemin en minuscules. L’étiquette est le SHA du commit, pas le digest de l’image ni l’empreinte du modèle. Le job Azure vérifie que le commit est toujours le dernier de `main` avant la connexion. Il vérifie ensuite la révision attendue, notamment son image, son état, ses réplicas, le trafic et la sonde `/health`.

Avant toute activation autorisée, configurez les permissions GitHub Actions, notamment l’écriture des packages pour la publication. Configurez séparément la fédération **OIDC** entre le nouveau dépôt et l’identité Azure, les droits Azure sur l’application et les secrets `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` et `AZURE_SUBSCRIPTION_ID`. Accordez à la Container App l’accès en lecture à la nouvelle image GHCR : le jeton Actions qui publie ne lui accorde pas automatiquement ce droit. Vérifiez visibilité de l’image, protections, modèle dans le checkout et configuration effective avant toute intervention.

Un dépôt nouvellement créé possède ses propres variables, secrets et droits : ils ne sont pas hérités d’un autre dépôt. Le package GHCR créé est privé par défaut ; vérifiez la méthode d’accès à l’image depuis Azure. Pour la fédération OIDC, relevez le sujet exact réellement émis pour le nouveau dépôt et configurez-le dans Microsoft Entra ID ; les sujets des nouveaux dépôts GitHub.com peuvent comporter des identifiants numériques. Un dépôt public rend aussi ses fichiers et journaux Actions accessibles publiquement : ne mettez pas de secrets dans les fichiers ni dans les sorties.

Pour une remise avec un historique neuf, créez un dépôt distinct à partir de cette copie sans dossier `.git`, puis effectuez son premier commit. Gardez l’ancien dépôt séparé. Les deux dépôts ne coordonnent pas leurs déploiements entre eux : choisissez lequel pilote l’application avant d’activer le nouveau circuit. Mettre à jour l’image change la révision active et peut interrompre le service. Contrôlez la configuration et obtenez l’autorisation avant toute bascule.

Le runner privé, s’il est activé séparément, exige un runner `self-hosted` étiqueté `municipal-meteo`, Docker Compose, l’environnement `production`, le secret `GRAFANA_PASSWORD` et la variable `MODELE_SOURCE` vers un modèle de confiance. Il n’est pas requis pour Azure et son activation lance Compose sur ce runner.

Le workflow distinct [.github/workflows/test-connexion-azure.yml](.github/workflows/test-connexion-azure.yml) est **uniquement manuel**. Il vérifie d’abord la référence ; son job de connexion ne s’exécute que sur la référence exacte `main`. Il utilise OIDC pour lire le nom de l’abonnement et les informations de la Container App. Ses commandes Azure sont en lecture seule ; ce test ne publie pas d’image et ne déploie pas l’application. La connexion et les droits doivent être configurés avant son utilisation.

Après un déploiement explicitement autorisé, consultez les journaux et la révision réellement active, puis vérifiez `/health`, `/modele` et une prévision. Les essais et captures Azure antérieurs sont historiques ; ils ne prouvent pas l’état actuel ni un déploiement par le nouveau dépôt.

<a id="limites"></a>
## 16. Sécurité, limites et dépannage

- **Fiabilité de la cible :** la forme provinciale est commune, les totaux municipaux peuvent être partiels et les coefficients météo sont illustratifs. Des scores favorables ne valident pas une demande municipale mesurée.
- **Disponibilité historique :** les dates de publication des totaux et de la demande provinciale, ainsi que l’heure exacte d’émission et de disponibilité de chaque prévision météo, ne sont pas toutes établies. Une information indisponible au moment d’une décision introduirait une fuite temporelle.
- **Validation réelle :** une évaluation pertinente demanderait des mesures horaires municipales indépendantes et autorisées, des archives météo par émission et échéance et des analyses par ville, saison et horizon, notamment à sept jours.
- **Sécurité :** ne partagez ni mot de passe, ni jeton, ni clé privée. Contrôlez les fichiers avant publication. L’API ne fournit pas d’authentification applicative ; une exposition élargie demande une gestion des accès, du chiffrement, des restrictions réseau et du débit. L’état de l’exposition Azure actuelle n’est pas vérifié ici.
- **Sortie existante :** conservez-la et choisissez un nouveau nom ou une nouvelle copie. Certaines commandes offrent explicitement l’écrasement ; les exemples de ce README ne l’activent pas.
- **Météo ou modèle indisponible :** vérifiez réseau, service, contrat et compatibilité des versions, puis redémarrez si nécessaire. Les heures manquantes ne sont pas inventées.
- **Registre déplacé :** conservez son contenu et rétablissez son chemin d’origine ou repartez d’un magasin neuf ; il n’y a pas de migration automatique.

Les aides des modules donnent les options de la version présente, par exemple :

```powershell
.\.venv\Scripts\python.exe -m src.parcours_brut --help
.\.venv\Scripts\python.exe -m src.entrainement --help
.\.venv\Scripts\python.exe -m src.suivi --help
```

<a id="fichiers"></a>
## 17. Fichiers et dossiers

| Emplacement | Contenu ou rôle |
| --- | --- |
| `data/` | CSV de travail, capture brute publique, provenance, historique synthétique et exclusions. |
| `src/` | Modules d’extraction, synthèse, validation, apprentissage, prévision, suivi, dérive, pipeline et API. |
| `artefacts/` | Modèle, métriques et prédictions de test fournis. |
| `tests/` | Tests automatisés, dont plusieurs utilisent des simulations et des dossiers temporaires. |
| `feature_store/` | Définitions Feast ; `feature_store/data/` est créé lors de la démonstration. |
| `supervision/` | Configuration Prometheus et tableau Grafana locaux. |
| [Dockerfile](Dockerfile) et [docker-compose.yml](docker-compose.yml) | Image du service et services locaux. |
| `.github/workflows/` | Vérifications, tests facultatifs et chemins de livraison conditionnels. |
| [requirements-evidently.txt](requirements-evidently.txt), [requirements-feast.txt](requirements-feast.txt), [requirements-validation.txt](requirements-validation.txt) | Dépendances des démonstrations facultatives, à isoler. |

Les dossiers `mlruns/`, `rapports/`, `feature_store/data/` et les environnements virtuels sont des sorties locales, créées seulement si les commandes correspondantes sont exécutées. Un nouveau parcours brut ou pipeline crée aussi son propre dossier de sortie et peut y laisser des fichiers partiels après un échec. Les volumes Compose persistent tant qu’ils ne sont pas supprimés explicitement.
