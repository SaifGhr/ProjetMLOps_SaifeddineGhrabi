# Prévision de la demande d’électricité au Québec et alerte de pointe

Ce projet MLOps associe des données publiques, un modèle de prévision, une API et une chaîne de déploiement. Il couvre cinq villes : Québec, Montréal, Laval, Gatineau et Lévis. La demande horaire municipale utilisée comme cible est synthétique : elle est construite à partir de données publiques et ne constitue pas une mesure de consommation réelle à l’échelle d’une ville.

<a id="architecture"></a>
## 1. Architecture générale du projet

### 1.1. Parcours principal

Le projet part de données publiques, prépare une cible synthétique, entraîne un modèle et le met à disposition par une API. La chaîne de livraison contrôle le code et peut déployer l’image sur Azure. MLflow, la supervision locale et la dérive accompagnent ce parcours.

```mermaid
flowchart TD
    A["Données publiques<br/>Hydro-Québec et Open-Meteo"] --> B["Préparation et validation<br/>de la cible synthétique"]
    B --> C["Entraînement et évaluation"]
    C --> D["Modèle sélectionné"]
    D --> E["API et image Docker"]
    E --> F["GitHub Actions<br/>publication et déploiement Azure"]
    C -. "suivi local" .-> G["MLflow"]
    E -. "API locale" .-> H["Prometheus et Grafana"]
```

Le schéma résume les principales étapes. La livraison par GitHub Actions nécessite une action sur le dépôt et les conditions du workflow. L'API utilise un fichier modèle configuré ; l'alias MLflow ne modifie pas ce fichier automatiquement. Prometheus et Grafana sont configurés localement et ne sont pas présentés comme déployés sur Azure.

### 1.2. Rôle des composants

| Composant | Rôle dans le projet | Périmètre |
| --- | --- | --- |
| Hydro-Québec et Open-Meteo | Fournissent les données utilisées pour la construction de la cible et les températures prévues | Sources externes |
| Python, pandas et scikit-learn | Préparent les données, entraînent les modèles et produisent les métriques | Parcours de données et de machine learning |
| Validation native et Great Expectations | Contrôlent différents aspects de la qualité des données | Validation native dans le parcours principal ; démonstration complémentaire pour Great Expectations |
| Feast | Illustre la définition et la recherche de caractéristiques | Démonstration locale séparée |
| MLflow | Suit des expériences et permet de gérer des versions de modèle | Registre et interface locaux ; distincts du fichier chargé par l’API |
| FastAPI | Expose les prévisions et l’identité du modèle | API locale ou conteneurisée ; API publique sur Azure |
| Docker et GHCR | Emballent et distribuent le service et son modèle | Image de conteneur |
| GitHub Actions | Automatise les vérifications et, sous conditions, la publication et le déploiement | Dépôt GitHub |
| Prometheus et Grafana | Collectent et présentent des métriques techniques | Configuration locale avec Docker Compose |
| Evidently et contrôle natif | Comparent des distributions pour rechercher une dérive | Démonstrations séparées |

### Accès rapide aux étapes

Commencer par [préparer l’environnement](#preparation), puis suivre les étapes souhaitées.

| Données et machine learning | MLOps et mise à disposition | Suivi et vérifications |
| --- | --- | --- |
| [2. Objectif et contexte](#objectif) | [10. Pipeline et artefacts](#pipeline) | [15. Déploiement Azure](#azure) |
| [3. Sources de données](#sources) | [11. Suivi avec MLflow](#mlflow) | [16. Supervision et journaux](#observabilite) |
| [4. Extraction et traçabilité](#extraction) | [12. API et alerte](#api) | [17. Détection de dérive](#derive) |
| [5. Cible synthétique](#synthese) | [13. Docker](#conteneurs) | [18. Tests et vérifications](#tests) |
| [6. Qualité des données](#qualite) | [14. GitHub Actions](#ci-cd) | [19. Limites et améliorations](#limites) |
| [7. Caractéristiques et Feast](#caracteristiques) | [8. Entraînement et sélection](#apprentissage) | [20. Organisation du dépôt](#fichiers) |
| [9. Résultats du modèle](#resultats-ml) | | |

---

<a id="preparation"></a>
## Préparer l’environnement avant les étapes

### Obtenir une copie du projet

Sur la page du dépôt, sélectionner **Code → Download ZIP**, puis extraire l’archive dans un dossier de travail. Ouvrir ce dossier : il doit contenir notamment `README.md`, `src`, `data`, `artefacts` et les fichiers `requirements`. Les commandes suivantes sont à saisir dans PowerShell depuis ce dossier.

Les exemples utilisent Python 3.12. Ils créent des fichiers locaux et téléchargent certaines dépendances. Garder le modèle et les données fournis ; les exemples de réentraînement écrivent dans des dossiers distincts. Ne pas ajouter automatiquement les dossiers d’essai au dépôt : un envoi sur `main` peut déclencher une publication et un déploiement.

### Installer les dépendances principales

Dans PowerShell ouvert à la racine du projet, exécuter les lignes suivantes **une à la fois**. Une commande longue tient sur une seule ligne. Si un message d’erreur apparaît, arrêter l’étape et le lire avant de poursuivre.

```powershell
py -3.12 --version; if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 est nécessaire.' }
```

Si Python 3.12 n’est pas disponible, l’installer depuis [python.org](https://www.python.org/downloads/). Dans une copie où `.venv` n’existe pas encore :

```powershell
if (Test-Path -LiteralPath .\.venv) { throw '.venv existe déjà : vérifier cet environnement ou utiliser une copie neuve.' }
py -3.12 -m venv .venv; if ($LASTEXITCODE -ne 0) { throw 'Impossible de créer cet environnement.' }
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt; if ($LASTEXITCODE -ne 0) { throw 'Installation des dépendances échouée.' }
.\.venv\Scripts\python.exe -m pip check; if ($LASTEXITCODE -ne 0) { throw 'Dépendances incohérentes.' }
```

Le fichier `requirements-dev.txt` inclut les dépendances principales et les outils de test. Les démonstrations Great Expectations, Feast et Evidently utilisent chacune un environnement séparé ; leur préparation est indiquée dans les sections correspondantes.

Les commandes n’activent pas l’environnement : elles appellent directement son interpréteur. Dans un nouveau terminal, retourner à la racine du projet et redéfinir `$env:PYTHONUTF8 = '1'`. Les variables PowerShell utilisées dans les étapes suivantes restent disponibles uniquement dans le terminal où elles ont été créées.

Avant de charger le modèle fourni, vérifier sa provenance et son empreinte :

```powershell
Get-FileHash -Algorithm SHA256 .\artefacts\modele.joblib
```

Le SHA-256 attendu pour le modèle livré est `dc22a3a44297ed6583b1cd4128ec54f74bb3ce474c1e713b66833ba9879bbc38`. Une empreinte permet d’identifier un fichier, mais ne garantit pas sa provenance. Un fichier `joblib` doit toujours être obtenu d’une source fiable.

---

<a id="objectif"></a>
## 2. Objectif et contexte

Le projet étudie la prévision horaire de la demande d’électricité à l’échelle municipale. Pour une ville et un horizon d’un jour ou de sept jours, il produit une courbe de demande estimée. Il repère également la valeur la plus élevée de la période et indique si elle atteint un seuil expérimental.

Les données publiques utilisées ne comprennent pas de mesure horaire municipale correspondant directement à la cible souhaitée. Le projet combine donc des totaux municipaux mensuels, une forme de demande provinciale et des températures prévues pour construire une cible horaire synthétique. Cette approche permet de démontrer une chaîne MLOps complète. Les résultats portent sur la reproduction de cette cible construite et non sur la précision de prévision d’une demande municipale mesurée.

L’alerte est calculée par rapport à un seuil issu des heures hivernales synthétiques d’apprentissage. Elle sert à illustrer le traitement d’une pointe ; ce n’est ni une alerte du réseau électrique ni une notification opérationnelle.

<a id="sources"></a>
## 3. Sources de données et conditions de réutilisation

| Source | Contenu et rôle | Fichier de travail |
| --- | --- | --- |
| [Hydro-Québec — demande provinciale d’électricité](https://donnees.hydroquebec.com/explore/dataset/historique-demande-electricite-quebec/) | Demande horaire provinciale en MW, hors réseaux autonomes. Elle fournit une forme temporelle ; elle ne mesure pas la demande d’une ville. | [province_horaire.csv](data/province_horaire.csv) |
| [Hydro-Québec — consommation municipale mensuelle](https://donnees.hydroquebec.com/explore/dataset/historique-consommation-secteur-activite-mun-mois/) | Totaux mensuels en kWh par ville, calculés à partir des secteurs numériques disponibles. Un total peut ne pas couvrir toute la consommation locale. | [totaux_mensuels_sources.csv](data/totaux_mensuels_sources.csv) |
| [Open-Meteo — prévisions archivées](https://open-meteo.com/en/docs/previous-runs-api) | Température prévue à 2 m, modèle `gfs_seamless`, avec une échéance nominale de 24 heures. Il s’agit de prévisions et non de températures observées. | [temperatures_prevues_sources.csv](data/temperatures_prevues_sources.csv) |

Les fichiers de travail contiennent respectivement 27 020 lignes provinciales, 180 totaux ville-mois et 131 520 lignes météo. Trois heures provinciales sont absentes, 16 totaux sont vides et 2 460 températures sont manquantes. Une donnée manquante n’est pas remplacée par zéro.

Les jeux Hydro-Québec sont indiqués sous licence [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Les données ont été sélectionnées et transformées pour ce projet. Toute réutilisation doit conserver l’attribution à Hydro-Québec, les liens des jeux, la licence, l’indication des transformations et la restriction non commerciale.

Les données Open-Meteo sont indiquées sous [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Le projet attribue les données à [Open-Meteo](https://open-meteo.com/) et à NOAA/NCEP. Les [conditions du service Open-Meteo](https://open-meteo.com/en/terms), notamment les quotas et les conditions d’utilisation, sont distinctes de la licence des données et doivent être vérifiées avant réutilisation.

### Consulter les données fournies

Depuis la racine du projet, les trois CSV de travail et l’archive sont déjà présents. Cette commande liste le dossier sans modifier les fichiers :

```powershell
Get-ChildItem .\data
```

Le téléchargement des sources nécessite une connexion. Les commandes d’extraction et de relecture sont présentées à l’étape suivante.

<a id="extraction"></a>
## 4. Extraction, données brutes et traçabilité

Le module [src/extraction.py](src/extraction.py) récupère les sources et produit les trois CSV de travail avec leurs informations de provenance. Le module [src/parcours_brut.py](src/parcours_brut.py) couvre un parcours plus large : il capture les réponses, conserve un manifeste, les relit et reconstruit les CSV avant la synthèse, la validation et l’entraînement.


L’archive [data/archive_brute_2023_2025](data/archive_brute_2023_2025) rassemble 36 réponses capturées le 14 décembre 2026 UTC, leur [manifeste](data/archive_brute_2023_2025/manifeste.jsonl) et un sceau de fin. La relecture de cette archive a reconstruit à l’identique les trois CSV de travail.

Le fichier [data/provenance.json](data/provenance.json) décrit une extraction terminée le 6 décembre 2026 UTC. Les corps bruts de cette première extraction ne sont pas fournis. Les empreintes des réponses Hydro-Québec de l’archive concordent avec celles enregistrées lors de la première extraction, tandis que celles des réponses météo diffèrent. Les CSV reconstruits sont identiques, mais cette comparaison ne prouve pas une correspondance brute complète entre les deux captures.

Une empreinte SHA-256 identifie des octets et permet de détecter une modification. Elle ne prouve pas, à elle seule, l’authenticité de la source ni la date à laquelle les données étaient disponibles.

### Exécuter une nouvelle extraction

**Depuis la racine du projet**, cette commande interroge les fournisseurs pour la période de janvier 2023 à décembre 2025. Elle crée `data/nouvelle_capture_2023_2025/` et ne remplace pas les trois CSV livrés. Le nom de dossier doit être simple et inexistant ; en cas de nouvel essai, choisir un autre nom. Les données et les disponibilités des fournisseurs peuvent avoir changé.

```powershell
.\.venv\Scripts\python.exe -m src.extraction --dossier nouvelle_capture_2023_2025 --debut 2023-01 --fin 2025-12; if ($LASTEXITCODE -ne 0) { throw 'Extraction incomplète : examiner la sortie avant un nouvel essai.' }
Get-Content -Raw -Encoding UTF8 .\data\nouvelle_capture_2023_2025\provenance.json
```

La présence de `provenance.json` indique la fin de l’extraction. La synthèse et le pipeline lisent normalement les CSV à la racine de leur propre dossier `data` : une nouvelle extraction n’est pas automatiquement utilisée. La section 5 montre comment choisir cette capture dans une copie de travail, sans remplacer les données fournies.

### Relire l’archive brute fournie

Cette autre possibilité reprend les réponses archivées, sans les redemander aux fournisseurs. Elle recopie l’archive et exécute la préparation, la validation, l’entraînement et un suivi MLflow isolé. Les lignes suivantes doivent être exécutées dans **la même session**, depuis la racine du projet :

```powershell
$archive = (Resolve-Path '.\data\archive_brute_2023_2025').Path
$relecture = Join-Path ([System.IO.Path]::GetTempPath()) ('municipal-relecture-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -B -m src.parcours_brut --sortie $relecture --archive $archive --debut 2023-01 --fin 2025-12; if ($LASTEXITCODE -ne 0) { throw 'Relecture incomplète : consulter le dossier et son journal.' }
Write-Output $relecture
Get-Content -Raw -Encoding UTF8 (Join-Path $relecture 'SUCCES.json')
```

Le chemin affiché contient les sorties de cet essai. Le dossier parent doit déjà exister et ne pas contenir de lien symbolique ou de jonction interdit par le programme. Si l’exécution échoue, conserver la sortie partielle pour diagnostic et choisir un nouveau nom pour un autre essai. Le blocage réseau de ce parcours concerne les appels socket Python des étapes prévues.

Pour capturer **de nouvelles réponses brutes** puis les traiter dans une sortie isolée, utiliser une sortie neuve sans l’option `--archive` :

```powershell
$capture = Join-Path ([System.IO.Path]::GetTempPath()) ('municipal-capture-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -B -m src.parcours_brut --sortie $capture --debut 2023-01 --fin 2025-12; if ($LASTEXITCODE -ne 0) { throw 'Capture ou traitement incomplet : examiner le journal.' }
Write-Output $capture
```

Cette dernière commande contacte les fournisseurs, utilise leurs quotas et entraîne un modèle dans la sortie isolée. Elle ne remplace pas le modèle servi par l’API.

<a id="synthese"></a>
## 5. Construction de la demande horaire synthétique

Le module [src/synthese.py](src/synthese.py) construit une valeur pour chaque ville et chaque heure retenue. Trois éléments sont combinés :

1. **Une base municipale.** Le total municipal du même mois, 24 mois auparavant, est converti de kWh en MWh puis divisé par le nombre réel d’heures du mois de référence. On obtient une puissance moyenne en MW.
2. **Une forme horaire provinciale.** La demande provinciale de l’heure est divisée par sa moyenne sur 720 heures. Ce rapport module la base municipale selon le profil provincial.
3. **Une correction météo illustrative.** Un facteur augmente la valeur selon l’écart de température sous 18 °C ou au-dessus de 22 °C. Les coefficients ne sont pas calibrés sur des mesures municipales horaires.

La formule correspondante s’écrit :

> **Demande synthétique** = base municipale × rapport de demande provinciale × facteur de température.

Le facteur de température est `1 + 0,02 × froid + 0,01 × chaleur`, avec `froid = max(18 − température, 0)` et `chaleur = max(température − 22, 0)`. Les valeurs de froid et de chaleur sont plafonnées à 50. Ce calcul construit une cible expérimentale : la somme des heures synthétiques n’est pas nécessairement égale au total mensuel d’origine.

La température prévue intervient à la fois dans la construction de la cible et parmi les entrées du modèle. Cette relation peut faciliter l’apprentissage de la cible fabriquée et contribue à expliquer pourquoi de bons scores ne valident pas une consommation réelle.

Si une donnée nécessaire manque, le mois-ville concerné est exclu en entier, sans interpolation. Le [bilan des exclusions](data/municipal/exclusions.json) indique les raisons. La construction livrée produit **96 297 lignes ville-heure** et exclut **48 des 180 mois-ville examinés**. Cette sélection peut affecter la représentativité des résultats.

Les instants sont conservés en UTC. Les mois, jours et années utiles au projet sont établis dans `America/Toronto`. Un changement d’heure peut produire une journée civile de 23 ou de 25 heures. La mesure provinciale datée `t` décrit l’heure se terminant à `t`, tandis que la cible et la météo datées `t` décrivent l’heure commençant à `t`.

### Exécuter la synthèse dans une copie isolée

La synthèse écrit un historique et un bilan d’exclusions. Pour conserver les fichiers livrés, préparer une copie de travail neuve. **Commencer à la racine du projet et conserver le même terminal ouvert** pour les sections 5, 6 et 8 :

```powershell
$projet = (Get-Location).Path
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$travail = Join-Path ([System.IO.Path]::GetTempPath()) ('municipal-manuel-' + [guid]::NewGuid().ToString('N'))
if (Test-Path -LiteralPath $travail) { throw 'La sortie existe déjà : choisir un nouveau nom.' }
New-Item -ItemType Directory -Path (Join-Path $travail 'data') -Force -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath (Join-Path $projet 'src') -Destination (Join-Path $travail 'src') -Recurse -ErrorAction Stop
$sourceDonnees = Join-Path $projet 'data'
```

La dernière ligne choisit les CSV **fournis**. Pour utiliser plutôt la nouvelle extraction de la section 4, remplacer cette ligne par celle-ci, après avoir vérifié que l’extraction a réussi :

```powershell
$sourceDonnees = Join-Path $projet 'data\nouvelle_capture_2023_2025'
```

Copier les trois CSV choisis, puis lancer la synthèse :

```powershell
Copy-Item -LiteralPath (Join-Path $sourceDonnees 'province_horaire.csv') -Destination (Join-Path $travail 'data') -ErrorAction Stop
Copy-Item -LiteralPath (Join-Path $sourceDonnees 'totaux_mensuels_sources.csv') -Destination (Join-Path $travail 'data') -ErrorAction Stop
Copy-Item -LiteralPath (Join-Path $sourceDonnees 'temperatures_prevues_sources.csv') -Destination (Join-Path $travail 'data') -ErrorAction Stop
Set-Location -LiteralPath $travail -ErrorAction Stop
& $python -B -m src.synthese; if ($LASTEXITCODE -ne 0) { throw 'Synthèse échouée : examiner la copie de travail.' }
Write-Output $travail
Get-ChildItem .\data\municipal
```

La copie contient alors `data/municipal/historique_synthetique.csv` et `exclusions.json`. La sortie affichée se trouve dans le dossier temporaire et peut être conservée pour examen. Avec une nouvelle extraction, le nombre de lignes et les exclusions peuvent différer de ceux du jeu fourni. Si une opération échoue, garder la sortie partielle et recommencer dans un autre dossier neuf.

<a id="qualite"></a>
## 6. Contrôle de la qualité des données

La validation contrôle le format et certaines propriétés des données avant l’entraînement. Elle est distincte de l’évaluation du modèle : une donnée conforme au contrat peut néanmoins être peu représentative ou ne pas correspondre à une mesure réelle.

### 6.1. Validation native

Le module [src/validation.py](src/validation.py) vérifie notamment les colonnes attendues, la présence de lignes et de villes renseignées, les dates avec fuseau, l’unicité des couples ville-instant en UTC, les valeurs numériques finies, une demande positive et des températures comprises entre −70 et 60 °C.

Le [rapport de validation livré](rapport-validation-ml.json) porte sur les 96 297 lignes synthétiques. Ses neuf contrôles signalent zéro erreur. Sept corruptions introduites sur des copies en mémoire ont été rejetées ; elles n’ont pas modifié le fichier source.

### 6.2. Great Expectations

La démonstration [src/validation_gx.py](src/validation_gx.py) applique des contrôles complémentaires avec Great Expectations. Elle vérifie notamment les cinq noms de ville autorisés, les heures avec fuseau, les doublons et les bornes numériques. Elle essaie aussi de détecter une copie corrompue.

Les règles natives et celles de Great Expectations ne sont pas identiques. Par exemple, la validation native exige qu’une ville soit renseignée, alors que la démonstration Great Expectations contrôle une liste de villes autorisées. Le contexte Great Expectations utilisé par cette démonstration est en mémoire.

### Exécuter la validation native

**Dans le même terminal, toujours dans `$travail`**, valider l’historique construit à l’étape 5 et créer un rapport neuf :

```powershell
$rapportValidation = Join-Path $travail 'validation.json'
& $python -B -m src.validation --demontrer-corruptions --rapport $rapportValidation; if ($LASTEXITCODE -ne 0) { throw 'Validation échouée ou démonstration incomplète.' }
Get-Content -Raw -Encoding UTF8 -LiteralPath $rapportValidation
```

Les corruptions sont introduites uniquement sur des copies en mémoire. La commande refuse de remplacer un rapport existant. Pour valider plutôt l’historique fourni, revenir d’abord à la racine du projet, puis exécuter :

```powershell
Set-Location -LiteralPath $projet -ErrorAction Stop
.\.venv\Scripts\python.exe -B -m src.validation --demontrer-corruptions; if ($LASTEXITCODE -ne 0) { throw 'Validation échouée.' }
```

### Exécuter Great Expectations

Si vous venez de valider l’historique dans `$travail`, revenez d’abord à la racine du projet avec la variable `$projet` définie à l’étape 5 :

```powershell
Set-Location -LiteralPath $projet -ErrorAction Stop
```

Si vous êtes déjà à la racine dans un nouveau terminal, cette ligne n’est pas nécessaire. Depuis la racine du projet, créer un environnement dédié neuf pour éviter les conflits de dépendances :

```powershell
if (Test-Path -LiteralPath .\.venv-validation) { throw '.venv-validation existe déjà : vérifier ou choisir une copie neuve.' }
py -3.12 -m venv .venv-validation; if ($LASTEXITCODE -ne 0) { throw 'Impossible de créer cet environnement.' }
.\.venv-validation\Scripts\python.exe -m pip install -r requirements-validation.txt; if ($LASTEXITCODE -ne 0) { throw 'Installation Great Expectations échouée.' }
.\.venv-validation\Scripts\python.exe -B -m src.validation_gx; if ($LASTEXITCODE -ne 0) { throw 'Contrôles Great Expectations non réussis.' }
```

Le résultat JSON apparaît dans le terminal ; aucun rapport permanent n’est créé par cette commande. Elle lit par défaut l’historique fourni. Si l’historique construit à l’étape 5 doit être contrôlé à la place et si `$travail` existe dans la session :

```powershell
.\.venv-validation\Scripts\python.exe -B -m src.validation_gx --csv (Join-Path $travail 'data\municipal\historique_synthetique.csv'); if ($LASTEXITCODE -ne 0) { throw 'Contrôles Great Expectations non réussis.' }
```

<a id="caracteristiques"></a>
## 7. Caractéristiques utilisées par le modèle et démonstration Feast

### 7.1. Variables d’entrée

Le module [src/commun.py](src/commun.py) applique une transformation commune à l’entraînement et à la prévision. Le modèle reçoit la température prévue, l’heure locale, le jour de la semaine, le mois, un indicateur d’hiver et des indicateurs correspondant aux cinq villes.

La température apporte une information météo. Les champs de calendrier permettent de représenter des profils différents selon le moment de la journée ou la saison. Les indicateurs de ville permettent à un même modèle de traiter les cinq municipalités.

### 7.2. Feast

[Feast](feature_store/municipal_features.py) illustre l’organisation de caractéristiques dans un magasin dédié. La démonstration [src/feast_demo.py](src/feast_demo.py) prépare un fichier Parquet et une vue définie par la ville et l’heure cible. Elle inclut la température prévue et des champs de calendrier, sans exporter la cible de consommation.

La jointure historique recherche la ligne correspondant à la ville et à l’heure cible, avec une durée de validité de 48 heures. L’événement est conventionnellement placé 24 heures avant l’heure cible. Cette convention ne prouve pas la date réelle de publication de la prévision météo.

Cette démonstration est séparée : elle n’alimente pas automatiquement l’entraînement ni l’API. La configuration d’un magasin en ligne ne signifie pas que les caractéristiques y sont matérialisées.

### Exécuter la démonstration Feast

Depuis la racine du projet, dans une copie où l’environnement et les sorties Feast n’existent pas encore :

```powershell
if (Test-Path -LiteralPath .\.venv-features) { throw '.venv-features existe déjà : vérifier ou choisir une copie neuve.' }
py -3.12 -m venv .venv-features; if ($LASTEXITCODE -ne 0) { throw 'Impossible de créer cet environnement.' }
.\.venv-features\Scripts\python.exe -m pip install -r requirements-feast.txt; if ($LASTEXITCODE -ne 0) { throw 'Installation Feast échouée.' }
.\.venv-features\Scripts\python.exe -B -m src.feast_demo preparer; if ($LASTEXITCODE -ne 0) { throw 'Préparation Feast échouée.' }
.\.venv-features\Scripts\python.exe -B -m src.feast_demo enregistrer; if ($LASTEXITCODE -ne 0) { throw 'Enregistrement Feast échoué.' }
.\.venv-features\Scripts\python.exe -B -m src.feast_demo demontrer; if ($LASTEXITCODE -ne 0) { throw 'Démonstration Feast échouée.' }
```

La démonstration crée notamment un Parquet et un registre local dans `feature_store/`. Les commandes de création refusent normalement leurs sorties existantes. Elles utilisent l’historique fourni et ne remplacent ni le modèle ni le service. Pour un nouvel essai sans modification des sorties existantes, utiliser une nouvelle copie du projet.

<a id="apprentissage"></a>
## 8. Entraînement et sélection des modèles

### 8.1. Découpage chronologique

Le module [src/entrainement.py](src/entrainement.py) sépare les données par année locale. Le découpage respecte l’ordre temporel : les données anciennes servent à l’apprentissage, une période ultérieure sert au choix et une autre à l’évaluation.

| Période | Rôle | Nombre de lignes ville-heure |
| --- | --- | ---: |
| 2023 | Entraînement | 31 339 |
| 2024 | Validation et sélection | 28 483 |
| 2025 | Test du modèle sélectionné | 36 475 |

Une ligne représente une ville pour une heure ; ces nombres ne représentent donc pas des heures distinctes pour une seule ville. La couverture est incomplète. En particulier, pour Québec en 2024, seuls février, mars et août sont représentés. Pour chacune des villes, le test 2025 couvre janvier à octobre.

### 8.2. Candidats et choix

Deux candidats sont entraînés sur les données d’apprentissage :

| Candidat | Principe et intérêt |
| --- | --- |
| `Ridge_StandardScaler` | Régression linéaire avec standardisation et régularisation. Elle sert de référence simple. |
| `HistGradientBoosting` | Ensemble d’arbres ajustés progressivement. Il peut représenter des relations non linéaires entre les caractéristiques et la cible. |

Le critère de sélection est la **MAE horaire globale sur 2024** : plus elle est faible, plus l’écart absolu moyen avec la cible synthétique est faible. `HistGradientBoosting` obtient une MAE de **76,15 MW**, contre **362,89 MW** pour Ridge. Il est donc sélectionné.

Le modèle gagnant reste entraîné sur les données de 2023 et n’est pas réajusté avec les données de validation. Le test de 2025 est effectué sur ce seul gagnant. Les résultats complets figurent dans [artefacts/metriques.json](artefacts/metriques.json).

### Réentraîner les candidats dans la copie isolée

Dans le terminal ayant créé `$travail` et `$python` à l’étape 5, retourner dans cette copie. L’historique doit avoir été construit et validé :

```powershell
Set-Location -LiteralPath $travail -ErrorAction Stop
& $python -B -m src.entrainement; if ($LASTEXITCODE -ne 0) { throw 'Entraînement échoué : examiner les données et la sortie.' }
Get-ChildItem .\artefacts
Get-Content -Raw -Encoding UTF8 .\artefacts\metriques.json
```

Le dossier de la copie contient un nouveau `modele.joblib`, les métriques et les prédictions de test. L’entraînement refuse normalement de remplacer ces trois artefacts s’ils existent déjà ; pour répéter l’essai, créer une nouvelle copie de travail. Les données utilisées sont celles choisies à l’étape 5.

Le modèle fourni dans le projet et celui de l’API ne sont pas modifiés. Pour poursuivre les autres étapes depuis le projet d’origine, revenir à sa racine dans le même terminal :

```powershell
Set-Location -LiteralPath $projet -ErrorAction Stop
```

<a id="resultats-ml"></a>
## 9. Résultats de l’évaluation du modèle

### 9.1. Comprendre les indicateurs

La **MAE** est la moyenne des écarts absolus entre les valeurs prédites et la cible. Une MAE de 80 MW signifie qu’en moyenne, sur les lignes considérées, la distance absolue à la cible est d’environ 80 MW. Elle ne décrit pas la direction de l’erreur.

La **RMSE** accorde davantage de poids aux grandes erreurs. Le **R²** compare les résultats à une référence constante : une valeur proche de 1 indique un bon ajustement sur le jeu étudié, mais ne garantit pas la validité de la cible ni les performances futures.

### 9.2. Résultats globaux

| Évaluation | Nombre de lignes ville-heure | MAE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| Validation 2024 — Ridge | 28 483 | 362,89 MW | 532,81 MW | 0,8151 |
| Validation 2024 — HistGradientBoosting | 28 483 | 76,15 MW | 155,64 MW | 0,9842 |
| Test 2025 — HistGradientBoosting | 36 475 | 80,46 MW | 145,60 MW | 0,9880 |

Les résultats de validation et de test sont proches pour la MAE globale du modèle retenu. Le fichier de métriques livré ne contient pas la MAE d’entraînement du gagnant. Un recalcul en mémoire effectué le 16 décembre 2026 à partir de l’artefact et des 31 339 lignes d’entraînement donne une MAE de **43,12 MW**, une RMSE de **82,92 MW** et un R² de **0,9965**. Ces chiffres décrivent l’ajustement sur les données ayant servi à l’apprentissage, et non une évaluation indépendante.

La MAE est plus élevée sur la validation de 2024 que sur l’entraînement. Cet écart peut refléter l’ajustement du modèle, mais aussi les différences de périodes et de couverture entre les jeux ; il ne suffit pas, à lui seul, à établir la cause de l’écart.

### 9.3. Résultats par ville en 2025

| Ville | Nombre de lignes | MAE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| Québec | 7 295 | 91,47 MW | 125,81 MW | 0,9514 |
| Montréal | 7 295 | 195,81 MW | 285,59 MW | 0,9693 |
| Laval | 7 295 | 40,98 MW | 58,26 MW | 0,9766 |
| Gatineau | 7 295 | 45,34 MW | 60,19 MW | 0,9510 |
| Lévis | 7 295 | 28,68 MW | 39,77 MW | 0,9452 |

L’erreur absolue en MW est plus élevée pour Montréal dans ce jeu. La comparaison des seules MAE ne tient cependant pas compte des différences d’échelle de demande entre les villes. Les lignes de prévision et les cibles correspondantes sont conservées dans [artefacts/predictions_test.csv](artefacts/predictions_test.csv).

### 9.4. Évaluation des semaines complètes

L’évaluation des semaines locales complètes de 2025 porte sur **210 semaines-ville** et **35 275 heures**. La MAE pondérée par le nombre d’heures est de **79,06 MW**. Les semaines vont du lundi au dimanche et conservent les journées de changement d’heure.

Cette évaluation utilise, pour chaque heure, une température archivée correspondant à une prévision nominale à 24 heures. Elle ne mesure donc pas la qualité d’une prévision météo unique réellement émise sept jours avant la période. Par ailleurs, les données de 2025 ayant déjà été examinées à plusieurs reprises, une nouvelle période réservée serait nécessaire pour une future évaluation finale indépendante.

Tous ces indicateurs mesurent la reproduction de la **cible synthétique** sur les lignes retenues. Ils ne mesurent pas la précision sur une demande municipale horaire réelle.

### Consulter les résultats fournis

Depuis la racine du projet, cette commande affiche les métriques de l’artefact livré :

```powershell
Get-Content -Raw -Encoding UTF8 .\artefacts\metriques.json | ConvertFrom-Json
```

Les résultats d’un nouvel essai doivent être lus dans le dossier de cet essai. Les chiffres ci-dessus sont ceux des fichiers livrés ou du recalcul daté ; ils ne sont pas des résultats automatiquement attribués à une nouvelle exécution.

<a id="pipeline"></a>
## 10. Pipeline reproductible et artefacts

Le pipeline [src/pipeline.py](src/pipeline.py) part des trois CSV de travail. Il copie les entrées et les modules nécessaires dans une sortie isolée, contrôle des empreintes et enchaîne la synthèse, la validation et l’entraînement. Par défaut, il crée aussi un enregistrement dans un magasin MLflow propre à cette sortie.

| Sortie | Contenu ou rôle |
| --- | --- |
| Historique synthétique et exclusions | Données construites et raisons des mois-ville exclus |
| Rapport de validation | Résultat des contrôles appliqués avant l’entraînement |
| `modele.joblib` | Modèle sélectionné et informations nécessaires à son utilisation |
| `metriques.json` | Découpage, résultats de validation et de test, couverture et seuils |
| `predictions_test.csv` | Comparaison des valeurs estimées avec la cible synthétique de test |
| Journal et provenance | Étapes du parcours et empreintes des fichiers concernés |
| Magasin MLflow isolé | Suivi et enregistrement de modèle lorsque le suivi est activé |

Le pipeline ne télécharge pas lui-même les données et ne remplace pas les artefacts fournis. Le parcours brut présenté à la section 4 permet, quant à lui, de partir de réponses capturées et de reconstruire les CSV avant ce traitement. Un nouvel entraînement produit ses propres sorties ; l’API continue à utiliser son fichier configuré tant qu’une nouvelle version n’est pas choisie et déployée.

Les fichiers livrés pour le modèle en cours sont [artefacts/modele.joblib](artefacts/modele.joblib), [artefacts/metriques.json](artefacts/metriques.json) et [artefacts/predictions_test.csv](artefacts/predictions_test.csv). Les versions des bibliothèques et de la plateforme peuvent modifier des résultats ou des octets lors d’une nouvelle exécution.

### Exécuter le pipeline isolé

Depuis la racine du projet, dans la même session :

```powershell
$sortiePipeline = Join-Path ([System.IO.Path]::GetTempPath()) ('municipal-pipeline-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -B -m src.pipeline --sortie $sortiePipeline; if ($LASTEXITCODE -ne 0) { throw 'Pipeline échoué : consulter le journal dans la sortie.' }
Write-Output $sortiePipeline
Get-Content -Raw -Encoding UTF8 (Join-Path $sortiePipeline 'provenance_pipeline.json')
Get-Content -Raw -Encoding UTF8 (Join-Path $sortiePipeline 'enregistrement_mlflow.json')
```

Le pipeline lit les trois CSV de la racine `data` du projet et crée une sortie neuve. Il n’utilise donc pas automatiquement une extraction stockée dans un autre sous-dossier. Il crée son propre registre MLflow, sans promotion ni déploiement. Un échec peut laisser une sortie partielle : lire `journal.log` et choisir un nouveau chemin pour recommencer. Le dossier parent doit exister et respecter les contrôles de liens du programme.

<a id="mlflow"></a>
## 11. MLflow : suivi des expériences et gestion des versions

### 11.1. Pourquoi utiliser MLflow ?

MLflow sert à conserver des informations sur un essai et à retrouver les versions enregistrées. Dans [src/suivi.py](src/suivi.py), l’expérience est nommée `municipal_synthetique` et le modèle enregistré `demande_municipale_synthetique`.

| Élément | Rôle |
| --- | --- |
| Expérience | Regroupe les essais liés à un même sujet. |
| Run | Représente un essai et enregistre des paramètres, métriques et artefacts. |
| Version de modèle | Référence un modèle enregistré dans le registre. |
| Alias `champion` | Désigne une version choisie dans le registre pour faciliter son repérage. |

L’enregistrement lit des artefacts et un historique déjà produits. Il ne lance pas lui-même l’entraînement et ne modifie pas automatiquement l’alias `champion`. Les sources et le code disponibles peuvent être archivés avec un manifeste et leurs empreintes.

L’interface visuelle MLflow permet d’examiner les essais, leurs métriques et leurs artefacts, puis de consulter les versions du registre. Le magasin est local à son environnement. Les anciens essais et versions ne sont pas fournis comme magasin préexistant dans cette copie.

### 11.2. Alias et modèle servi : deux décisions différentes


L’alias est une étiquette dans le registre. Une promotion ou un retour de l’alias change la version désignée dans MLflow, mais l’API ne consulte pas cet alias. Elle charge un fichier de modèle au démarrage.

Pour changer réellement le modèle servi, il faut choisir un artefact fiable, l’associer à la configuration du service, redémarrer ou déployer le service, puis contrôler son identité. Pour Azure, l’image, la révision et le trafic doivent également être vérifiés. Un retour de l’alias MLflow ne réalise pas ces opérations.

### Enregistrer et visualiser un essai MLflow

Les lignes suivantes créent une copie de travail et un magasin MLflow local dans un dossier temporaire. Elles utilisent les artefacts fournis **sans réentraîner le modèle**. Depuis la racine du projet et dans la même session :

```powershell
$suivi = Join-Path ([System.IO.Path]::GetTempPath()) ('municipal-suivi-' + [guid]::NewGuid().ToString('N'))
if (Test-Path -LiteralPath $suivi) { throw 'La sortie existe déjà : choisir un autre nom.' }
New-Item -ItemType Directory -Path $suivi -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath .\artefacts -Destination (Join-Path $suivi 'artefacts') -Recurse -ErrorAction Stop
Copy-Item -LiteralPath .\data -Destination (Join-Path $suivi 'data') -Recurse -ErrorAction Stop
Copy-Item -LiteralPath .\src -Destination (Join-Path $suivi 'src') -Recurse -ErrorAction Stop
.\.venv\Scripts\python.exe -B -m src.suivi --racine $suivi enregistrer; if ($LASTEXITCODE -ne 0) { throw 'Enregistrement MLflow échoué.' }
.\.venv\Scripts\python.exe -B -m src.suivi --racine $suivi info; if ($LASTEXITCODE -ne 0) { throw 'Lecture MLflow échouée.' }
Write-Output $suivi
```

La commande crée un run et une version dans **ce magasin isolé**. Elle ne change pas l’alias `champion`. Un nouvel enregistrement crée une autre version. Le chemin affiché sert à retrouver le magasin ; ne pas le déplacer en supposant que les chemins d’artefacts seront automatiquement adaptés.

Pour ouvrir l’interface visuelle du même magasin :

```powershell
$uriMLflow = 'sqlite:///' + (($suivi -replace '\\','/') + '/mlruns/mlflow.db')
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri $uriMLflow --host 127.0.0.1 --port 5000
```

Laisser le terminal ouvert et visiter [http://127.0.0.1:5000](http://127.0.0.1:5000) depuis la même machine. Dans **Experiments**, choisir `municipal_synthetique` pour consulter les essais et leurs métriques. Dans **Models**, choisir `demande_municipale_synthetique` pour examiner les versions. Les menus peuvent varier selon la version de MLflow. `Ctrl+C` arrête l’interface. Cette interface permet aussi de modifier le magasin ; elle reste locale.

### Choisir ou réaffecter l’alias

Après avoir arrêté l’interface et consulté les versions, une version existante et vérifiée peut être associée explicitement à `champion` dans le magasin isolé :

```powershell
$version = Read-Host 'Numéro de la version vérifiée à associer à champion'
.\.venv\Scripts\python.exe -B -m src.suivi --racine $suivi promouvoir --version $version; if ($LASTEXITCODE -ne 0) { throw 'Promotion refusée.' }
.\.venv\Scripts\python.exe -B -m src.suivi --racine $suivi info; if ($LASTEXITCODE -ne 0) { throw 'Lecture du registre échouée.' }
```

Pour réaffecter l’alias à une autre version déjà enregistrée et vérifiée, indiquer son numéro puis utiliser le retour d’alias :

```powershell
$version = Read-Host 'Numéro de la version vérifiée à retrouver'
.\.venv\Scripts\python.exe -B -m src.suivi --racine $suivi rollback --version $version; if ($LASTEXITCODE -ne 0) { throw 'Retour de la version MLflow refusé.' }
```

Une seule version ne suffit pas à démontrer un retour entre deux modèles distincts. Ces opérations changent l’alias MLflow seulement ; elles ne remplacent pas le fichier chargé par l’API et ne déploient rien sur Azure. La sélection d’un modèle servi et sa vérification sont séparées, comme indiqué à la section Docker.

<a id="api"></a>
## 12. API de prévision et alerte expérimentale

### 12.1. Contrat de l’API

L’API [FastAPI](src/api.py) accepte une ville parmi les cinq prises en charge et une durée entière de 1 ou 7 jours. La période commence le lendemain, dans le fuseau `America/Toronto`. La température horaire future est fournie par Open-Meteo. Si les données nécessaires sont absentes ou invalides, aucune heure n’est inventée.

| Route | Rôle |
| --- | --- |
| `GET /docs` | Interface visuelle interactive présentant les routes et le contrat de l’API |
| `GET /health` | État de chargement du modèle ; réponse 503 si le modèle est indisponible |
| `GET /modele` | Nom, version, variables, seuils, villes et empreinte du modèle chargé |
| `POST /prevoir` | Prévisions horaires, pointe de la période, seuil et indicateur d’alerte |
| `GET /metrics` | Métriques techniques au format Prometheus |

Une entrée invalide produit une réponse 422. Une météo inaccessible ou invalide produit une réponse 502. Si le modèle est indisponible, les routes qui en dépendent renvoient 503.

La réponse de prévision contient pour chaque heure la date en UTC et en heure locale, la température prévue et la demande synthétique estimée en MW. Elle indique aussi la pointe de la période, l’heure locale de cette pointe, le seuil de la ville et la valeur de `alerte_experimentale`.

Une journée habituelle comprend 24 heures et une semaine habituelle 168 heures. Lors d’un changement d’heure, une journée civile peut en compter 23 ou 25 ; le nombre de résultats s’adapte alors à la période locale.

### 12.2. Calcul du seuil de pointe

Pour chaque ville, le seuil est le **95e percentile des valeurs de demande synthétique des heures hivernales d’apprentissage**. Autrement dit, il est calculé à partir des mois de décembre, janvier et février présents dans cette période d’apprentissage.

| Ville | Seuil expérimental enregistré |
| --- | ---: |
| Québec | 2 957,27 MW |
| Montréal | 8 256,73 MW |
| Laval | 1 873,95 MW |
| Gatineau | 1 550,50 MW |
| Lévis | 904,94 MW |

L’API renvoie `alerte_experimentale = true` lorsque la pointe prévue de la période est **supérieure ou égale** au seuil de la ville. Le seuil provient des heures hivernales, mais la comparaison s’applique à la période demandée quelle que soit la saison. L’indicateur n’envoie aucun courriel et ne constitue pas une alerte d’exploitation du réseau.

### 12.3. Identité et chargement du modèle

Au démarrage, le service charge le fichier courant ou une version nommée dans un emplacement prédéfini. Il calcule l’empreinte SHA-256 du fichier et contrôle notamment les caractéristiques, les villes et la version de scikit-learn attendues. Le modèle est chargé une seule fois ; un changement de fichier nécessite donc un redémarrage ou un nouveau déploiement pour être pris en compte.

L’empreinte du modèle fourni est `dc22a3a44297ed6583b1cd4128ec54f74bb3ce474c1e713b66833ba9879bbc38`. Une empreinte identifie les octets, mais n’authentifie pas leur provenance. Le format `joblib` peut exécuter du code lors de la désérialisation : seul un fichier de confiance doit être chargé.

### Lancer l’API locale et utiliser son interface

Depuis la racine du projet, après installation et vérification du modèle, démarrer l’API dans un terminal dédié :

```powershell
$env:PYTHONUTF8 = '1'
$env:VERSION_MODELE = 'courante'
.\.venv\Scripts\python.exe -B -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Laisser ce terminal ouvert, puis ouvrir [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) dans le navigateur de la même machine. Dans **POST /prevoir**, sélectionner **Try it out**, saisir le contenu suivant puis cliquer sur **Execute** :

```json
{"ville": "quebec", "jours": 1}
```

Pour sept jours, remplacer `1` par `7`. L’appel contacte réellement Open-Meteo. Dans le navigateur, [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) indique l’état du modèle et [http://127.0.0.1:8000/modele](http://127.0.0.1:8000/modele) affiche son identité et son empreinte. Le contrôle de santé ne vérifie pas à lui seul l’accès à la météo.

`Ctrl+C` dans le terminal arrête l’API locale. L’arrêter avant de démarrer une autre API sur le même port avec Docker Compose. L’[API publique sur Azure](https://api-demande-meteo.politeriver-7ecfed98.canadacentral.azurecontainerapps.io/docs) est un service distinct.

<a id="conteneurs"></a>
## 13. Conteneurisation avec Docker

Le [Dockerfile](Dockerfile) construit une image contenant l’environnement Python, les dépendances, le code de l’API et le modèle fourni. L’application est exécutée avec un utilisateur non privilégié. L’image fournit une unité de livraison commune pour les vérifications et le déploiement.

Le fichier [docker-compose.yml](docker-compose.yml) décrit une pile locale composée de l’API, de Prometheus et de Grafana. Les ports publiés sont liés à l’interface locale. Les données de Prometheus et Grafana disposent de volumes persistants.

Dans cette configuration locale, le dossier d’artefacts est monté en lecture seule dans le conteneur de l’API. Ce montage masque le dossier équivalent inclus dans l’image. Le modèle utilisé localement dépend donc aussi du contenu du dossier monté. Cette pile locale est distincte de l’API déployée sur Azure.

### Démarrer la pile Docker Compose locale

Cette étape nécessite Docker Desktop ou un moteur compatible avec Compose. Elle construit l’image, peut télécharger des images et crée des conteneurs, un réseau et des volumes persistants. Les ports locaux 8000, 9090 et 3000 doivent être disponibles.

Depuis la racine du projet, exécuter les lignes suivantes dans la même session :

```powershell
docker compose version; if ($LASTEXITCODE -ne 0) { throw 'Docker Compose indisponible.' }
$projetCompose = 'municipal-' + [guid]::NewGuid().ToString('N').Substring(0,12)
$env:VERSION_MODELE = 'courante'
$secret = Read-Host -Prompt 'Nouveau mot de passe Grafana' -AsSecureString
if ($secret.Length -eq 0) { throw 'Le mot de passe ne peut pas être vide.' }
$pointeur = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secret)
try { $env:GRAFANA_PASSWORD = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointeur) } finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointeur) }
docker compose -p $projetCompose config --quiet; if ($LASTEXITCODE -ne 0) { throw 'Configuration Compose invalide.' }
docker compose -p $projetCompose up -d --build; if ($LASTEXITCODE -ne 0) { throw 'Démarrage échoué : examiner les journaux.' }
docker compose -p $projetCompose ps
Write-Output $projetCompose
```

Le mot de passe n’est pas affiché pendant la saisie, mais il est transmis à Compose dans une variable d’environnement et peut être accessible à des processus autorisés. Ne pas l’inclure dans une capture ou dans un fichier du dépôt. Le nom affiché identifie cette pile locale ; le conserver pour consulter les journaux et l’arrêter.

Une fois les services prêts, ouvrir l’[API locale](http://127.0.0.1:8000/docs), [Prometheus](http://127.0.0.1:9090) et [Grafana](http://127.0.0.1:3000) dans le navigateur de la même machine. La section 16 explique ce qu’il faut regarder. Le montage local de `artefacts/` masque le dossier équivalent de l’image : c’est le modèle local monté qui est chargé.

### Retour à une version de modèle locale

Un retour réel nécessite un **autre fichier modèle de confiance**, déjà sauvegardé dans un dossier de version. Une copie du modèle courant ne démontre pas, à elle seule, un retour vers un modèle différent. Par exemple, si une version fiable et compatible est disponible dans `artefacts/versions/v1/modele.joblib`, examiner sa provenance et son empreinte avant de l’utiliser :

```powershell
Get-FileHash -Algorithm SHA256 .\artefacts\versions\v1\modele.joblib
```

Lorsque la pile Compose précédente est en cours d’exécution et que son mot de passe et `$projetCompose` sont encore définis dans la session, sélectionner cette version et recréer uniquement l’API :

```powershell
$env:VERSION_MODELE = 'v1'
docker compose -p $projetCompose up -d --no-deps --force-recreate api; if ($LASTEXITCODE -ne 0) { throw 'Recréation du service API échouée.' }
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health'
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/modele'
```

Cette recréation peut interrompre brièvement le service. Vérifier le nom de version et son empreinte, puis effectuer une prévision depuis l’interface de l’API. Si aucune autre version fiable n’a été préparée, ne pas présenter cette manipulation comme un retour réussi. Elle ne change ni l’alias MLflow ni le déploiement Azure.

### Arrêter la pile locale

Après les essais ci-dessus et la consultation de la supervision à la section 16, arrêter la pile depuis la même session, sans supprimer ses volumes :

```powershell
docker compose -p $projetCompose down; if ($LASTEXITCODE -ne 0) { throw 'Arrêt Compose échoué.' }
Remove-Item Env:GRAFANA_PASSWORD -ErrorAction SilentlyContinue
Remove-Item Env:VERSION_MODELE -ErrorAction SilentlyContinue
Remove-Variable secret, pointeur -ErrorAction SilentlyContinue
```

Les volumes restent présents après l’arrêt. Si un volume Grafana existant est réutilisé, un changement de variable ne réinitialise pas automatiquement son mot de passe.

<a id="ci-cd"></a>
## 14. Intégration continue et livraison avec GitHub Actions

Le workflow principal est défini dans [.github/workflows/ci.yml](.github/workflows/ci.yml). Il sépare les vérifications, la publication de l’image et les possibilités de déploiement.

| Travail | Rôle et condition principale |
| --- | --- |
| `verifier` | Installe les dépendances, exécute un contrôle Ruff ciblé et les tests avec couverture, puis construit une image Docker. |
| `publier_image` | Après les vérifications, reconstruit et contrôle l’image, puis la publie sur GHCR lorsque les conditions de la branche et la variable d’activation sont satisfaites. |
| `deployer_azure` | Après la publication, met à jour l’application Azure lorsque les conditions et variables d’activation sont satisfaites. |
| `deployer` | Parcours séparé pour un runner privé avec Docker Compose ; il ne déploie pas sur Azure et reste désactivé dans la configuration observée. |

La couverture est calculée dans le travail de vérification, sans seuil minimal imposé dans le workflow. La publication GHCR utilise une étiquette correspondant au SHA du commit. Cette étiquette identifie le commit : elle est différente du digest de l’image et de l’empreinte du fichier modèle.

Pour Azure, le workflow utilise une identité fédérée **OIDC**. Il vérifie notamment que le commit est toujours en tête de `main`, puis contrôle la révision, son image, son état, ses réplicas, le trafic et la sonde de santé. Un travail peut être vert alors que certaines étapes ont été ignorées si les conditions ne sont plus réunies ; l’image et la révision réellement actives restent les éléments à vérifier.

Un second workflow, [tests-complementaires.yml](.github/workflows/tests-complementaires.yml), exécute séparément les tests de Feast, Great Expectations et Evidently. Le workflow [test-connexion-azure.yml](.github/workflows/test-connexion-azure.yml) est manuel et vérifie la connexion et certaines informations Azure en lecture seule.

### Consulter ou déclencher les workflows

Dans le [dépôt GitHub](https://github.com/SaifGhr/ProjetMLOps_SaifeddineGhrabi), ouvrir **Actions**, choisir **Vérification et déploiement contrôlé**, puis une exécution. Les blocs `verifier`, `publier_image`, `deployer_azure` et `deployer` montrent leurs états. Ouvrir un bloc pour voir les étapes et les journaux. Le job `deployer` peut être ignoré : il concerne le runner privé, pas Azure.

Une consultation ne déclenche rien. En revanche, un push sur `main` ou un lancement manuel du workflow principal sur `main` peut construire et publier une image puis redéployer l’application, car les variables correspondantes sont activées. Ne sélectionner **Run workflow** ou ne pousser un commit que si cette modification et ses effets sont souhaités. Les tests complémentaires apparaissent dans leur workflow séparé.

<a id="azure"></a>
## 15. Déploiement sur Azure Container Apps

### 15.1. Service accessible

L’API est déployée sur Azure Container Apps. L’application récupère une image depuis GitHub Container Registry et expose le service sur Internet. La documentation interactive du service est disponible à l’adresse suivante :

**[Ouvrir l’interface de l’API](https://api-demande-meteo.politeriver-7ecfed98.canadacentral.azurecontainerapps.io/docs)**

Le dépôt public est [SaifGhr/ProjetMLOps_SaifeddineGhrabi](https://github.com/SaifGhr/ProjetMLOps_SaifeddineGhrabi). L’image est publiée dans le [registre GHCR du projet](https://github.com/users/SaifGhr/packages/container/package/projetmlops_saifeddineghrabi-api).

### 15.2. Résultat du déploiement vérifié le 16 décembre 2026

| Élément contrôlé | Résultat observé |
| --- | --- |
| [Exécution GitHub Actions](https://github.com/SaifGhr/ProjetMLOps_SaifeddineGhrabi/actions/runs/49926802495) | `verifier`, `publier_image` et `deployer_azure` réussis ; `deployer` ignoré |
| Commit déployé | `cd4f89f0ed358366091a4621b7125758f92b50db` |
| Révision Azure | `api-demande-meteo--0000011`, active et recevant 100 % du trafic |
| État de l’API | `/health` répond et indique que le modèle est chargé |
| Modèle vérifié | `HistGradientBoosting`, avec la même empreinte SHA-256 que le modèle fourni |
| Prévision pour Québec | Une requête d’un jour a retourné 24 heures ; une requête de sept jours a retourné 168 heures |

L’image utilisée était `ghcr.io/saifghr/projetmlops_saifeddineghrabi-api:cd4f89f0ed358366091a4621b7125758f92b50db`. Le package GHCR était public à cette date. Le déploiement a utilisé le modèle existant ; il n’a pas réentraîné le modèle.

Ces résultats décrivent un contrôle à une date donnée. Une nouvelle révision, un changement de configuration, une indisponibilité ou un changement d’heure peuvent modifier l’état observé par la suite. Le déploiement automatique reste activé pour la branche `main` lorsque les conditions du workflow sont satisfaites.

### Vérifier l’application Azure

Ouvrir l’[interface publique de l’API](https://api-demande-meteo.politeriver-7ecfed98.canadacentral.azurecontainerapps.io/docs), puis utiliser **POST /prevoir → Try it out → Execute** avec une ville et un horizon autorisés, comme à la section 12. Les adresses [health](https://api-demande-meteo.politeriver-7ecfed98.canadacentral.azurecontainerapps.io/health) et [modele](https://api-demande-meteo.politeriver-7ecfed98.canadacentral.azurecontainerapps.io/modele) permettent de consulter la santé et l’identité du modèle chargé.

Dans le portail Azure, ouvrir **Container Apps**, choisir l’application `api-demande-meteo`, puis consulter les révisions, leur état et la répartition du trafic. Ces contrôles sont distincts de ceux de la pile Docker locale. La disponibilité future dépend notamment de l’application, des ressources Azure et du fournisseur météo.

Après la mise à jour du README, le [workflow du commit `694a4c84da0e2735e9343e81231b0177346ec1e3`](https://github.com/SaifGhr/ProjetMLOps_SaifeddineGhrabi/actions/runs/49931353036) a réussi le 16 décembre 2026 ; ses étapes de déploiement et de vérification de la révision ont bien été exécutées. L’API a répondu aux contrôles de santé et d’identité, ainsi qu’aux requêtes d’un jour et de sept jours pour Québec. Le modèle chargé avait la même empreinte que le modèle fourni. Ces contrôles sont datés et ne garantissent pas l’état futur du service.

<a id="observabilite"></a>
## 16. Supervision et observabilité

### 16.1. Architecture locale de supervision


La configuration [supervision/prometheus.yml](supervision/prometheus.yml) prévoit une collecte des métriques de l’API locale toutes les 15 secondes. Docker Compose définit une conservation de sept jours pour Prometheus. Le [tableau Grafana](supervision/grafana/dashboards/municipal.json) est fourni avec la configuration locale.

Ces fichiers décrivent une pile de supervision locale. Ils ne démontrent pas un déploiement de Prometheus ou Grafana dans Azure, ni une surveillance continue de l’application publique. L’interface `/metrics` du service expose des métriques, mais l’existence de cette route ne démontre pas qu’un collecteur Azure les conserve.

### 16.2. Métriques exposées

| Famille de mesures | Ce qu’elle décrit |
| --- | --- |
| Requêtes et erreurs | Nombre de requêtes et réponses en erreur par route ou catégorie. Les appels techniques peuvent aussi être comptés. |
| Latence | Durée mesurée dans le service autour du traitement d’une requête, y compris l’attente de la météo pour une prévision. |
| CPU et mémoire | Mesures du processus de l’API : utilisation CPU depuis la mesure précédente et mémoire résidente. |
| Modèle | Informations de version du service et du modèle chargé ; `/modele` fournit aussi son empreinte. |
| Températures et prévisions | Distributions des températures reçues et des demandes synthétiques produites lors des prévisions réussies. |

Les taux et quantiles de Grafana nécessitent plusieurs collectes et suffisamment d’activité. Les distributions dépendent des requêtes reçues : une demande répétée ou un horizon plus long peut y contribuer davantage. Elles ne mesurent pas la précision du modèle. Les compteurs du processus sont réinitialisés à son redémarrage.

### 16.3. Journaux

L’API produit des journaux structurés en JSON sur la sortie standard. Ils peuvent contenir l’heure UTC, le type d’événement, la route normalisée, le statut et la durée d’une requête. Le code évite de journaliser les corps de requêtes, les URL complètes, les secrets et les exceptions brutes.

La production de journaux par l’application ne prouve pas à elle seule leur collecte centralisée, leur conservation ou leur visualisation sur Azure. Ces éléments doivent être configurés et vérifiés séparément si nécessaire.

### Consulter Prometheus, Grafana et les journaux

Lorsque la pile locale de la section 13 est démarrée :

1. Ouvrir [Prometheus — targets](http://127.0.0.1:9090/targets). Après quelques collectes, vérifier que la cible `api_municipale` est indiquée **UP**.
2. Ouvrir [Grafana](http://127.0.0.1:3000), se connecter avec `admin` et le mot de passe choisi, puis chercher le tableau **Prévisions municipales — supervision** dans **Dashboards**.
3. Envoyer quelques prévisions depuis l’API locale. Les panneaux de taux nécessitent plusieurs collectes et ceux des distributions nécessitent de l’activité.

Les interfaces `127.0.0.1` s’ouvrent sur la même machine que les services. Pour lire les derniers journaux de la pile, depuis la session où `$projetCompose` et le mot de passe restent définis :

```powershell
docker compose -p $projetCompose logs --tail=100 api prometheus grafana
```

Pour suivre les journaux de l’API en direct :

```powershell
docker compose -p $projetCompose logs --follow --tail=50 api
```

`Ctrl+C` arrête le suivi des journaux, pas la pile. Examiner les journaux avant tout partage : les composants tiers peuvent contenir des informations sensibles.

<a id="derive"></a>
## 17. Détection de dérive des données

### 17.1. Principe

Une dérive correspond à un changement dans la distribution des données ou dans la composition d’un jeu, par rapport à une référence. Par exemple, les températures prévues pour une période peuvent avoir une distribution différente de celles d’une période de référence.

La dérive est distincte de la qualité d’un fichier : Great Expectations vérifie si un lot respecte des règles, tandis que la comparaison de dérive étudie les différences entre deux jeux. Une dérive n’établit pas à elle seule que la précision du modèle a diminué.


### 17.2. Comparaison native

Le module [src/derive.py](src/derive.py) compare la température prévue et la demande synthétique, globalement et par ville commune. Il signale également les villes présentes dans un jeu et absentes de l’autre.

Le contrôle calcule notamment la statistique de Kolmogorov-Smirnov, une p-valeur corrigée par Bonferroni et une distance de Wasserstein. Par défaut, un signal numérique exige une p-valeur corrigée inférieure à 0,05 et une statistique KS d’au moins 0,10. Les groupes trop petits ne permettent pas une conclusion dans les conditions prévues.

Une comparaison d’un fichier avec lui-même et un décalage artificiel de température en mémoire permettent d’illustrer le fonctionnement. Le décalage simulé ne représente pas une dérive réelle observée.

### 17.3. Evidently

La démonstration [src/derive_evidently.py](src/derive_evidently.py) se concentre sur les températures prévues de Montréal. Elle produit trois comparaisons : un jeu avec lui-même, une copie avec un décalage simulé de +20 °C et une comparaison de février 2024 à février 2025.

Les deux premières servent à vérifier le fonctionnement sur un cas identique et sur un changement artificiel. La comparaison entre années utilise des données non modifiées. Lors d’une exécution réussie, des rapports HTML et JSON sont produits pour les trois cas. Les rapports historiques ne sont pas inclus dans cette copie ; aucun résultat chiffré de la comparaison saisonnière n’est affirmé ici.

Les saisons, les heures manquantes, les tailles d’échantillon et les dépendances temporelles influencent l’interprétation. La démonstration Evidently et la comparaison native n’utilisent pas exactement les mêmes règles statistiques.

### 17.4. Réponse envisagée à un signal

Après un signal, l’analyse consiste à vérifier les données, les unités, les villes, les valeurs manquantes et la comparabilité des périodes. La performance doit être évaluée séparément si des cibles appropriées et indépendantes sont disponibles. Un éventuel réentraînement, la sélection d’une nouvelle version et son déploiement nécessitent une décision explicite.

Aucune boucle automatique reliant détection de dérive, réentraînement, promotion et déploiement n’est démontrée. Aucun système de notification automatique opérationnelle n’est établi pour cette chaîne.

### Exécuter les comparaisons natives

Depuis la racine du projet, comparer d’abord le jeu fourni à lui-même, puis simuler un décalage de +20 °C en mémoire :

```powershell
.\.venv\Scripts\python.exe -B -m src.derive --courant .\data\municipal\historique_synthetique.csv; if ($LASTEXITCODE -ne 0) { throw 'Comparaison incomplète ou en erreur.' }
.\.venv\Scripts\python.exe -B -m src.derive --courant .\data\municipal\historique_synthetique.csv --simuler-decalage-temperature 20; if ($LASTEXITCODE -ne 0) { throw 'Simulation incomplète ou en erreur.' }
```

La sortie est affichée en JSON. Le code de retour 0 indique que la comparaison a été effectuée, même si elle signale une dérive. Le second cas est une simulation ; les données sources restent inchangées. Un jeu courant différent peut être indiqué à la place du fichier fourni pour étudier une période comparable.

### Générer et ouvrir les rapports Evidently

Depuis la racine du projet, utiliser un environnement dédié neuf :

```powershell
if (Test-Path -LiteralPath .\.venv-evidently) { throw '.venv-evidently existe déjà : vérifier ou choisir une copie neuve.' }
py -3.12 -m venv .venv-evidently; if ($LASTEXITCODE -ne 0) { throw 'Impossible de créer cet environnement.' }
.\.venv-evidently\Scripts\python.exe -m pip install -r requirements-evidently.txt; if ($LASTEXITCODE -ne 0) { throw 'Installation Evidently échouée.' }
$rapports = Join-Path ([System.IO.Path]::GetTempPath()) ('evidently-' + [guid]::NewGuid().ToString('N'))
.\.venv-evidently\Scripts\python.exe -B -m src.derive_evidently --dossier $rapports; if ($LASTEXITCODE -ne 0) { throw 'Rapports incomplets : examiner la sortie et choisir un nouveau dossier.' }
Write-Output $rapports
Start-Process (Join-Path $rapports 'controle_negatif.html')
Start-Process (Join-Path $rapports 'controle_positif_simule.html')
Start-Process (Join-Path $rapports 'comparaison_saisonniere.html')
```

Les trois pages s’ouvrent dans le navigateur. Le dossier contient aussi les résultats JSON et `contexte.json`. Le premier cas compare une copie identique ; le deuxième est une simulation ; le troisième compare deux périodes sans modification artificielle. Ces rapports ne constituent pas une mesure directe de précision du modèle.

<a id="tests"></a>
## 18. Tests et résultats de vérification

### 18.1. Ce qui est testé

Les fichiers du dossier [tests](tests) couvrent notamment l’extraction et la relecture, la synthèse, la validation, l’entraînement, le pipeline, l’identité du modèle, la prévision et l’API. D’autres tests portent sur les démonstrations Feast, Great Expectations et Evidently.

Les tests d’API utilisent notamment une météo simulée. Ils vérifient le comportement du code dans les cas prévus, sans remplacer un essai du service météo réel ni une vérification du déploiement public. Ruff effectue un contrôle statique ciblé distinct des tests fonctionnels.

### 18.2. Résultats constatés

| Vérification | Résultat documenté |
| --- | --- |
| Qualité native des données | 96 297 lignes ; neuf contrôles sans erreur ; sept corruptions en mémoire rejetées |
| Suite principale sur une copie temporaire, 15 décembre 2026 | 105 tests réussis et 5 ignorés ; contrôle Ruff ciblé réussi |
| Tests complémentaires du dépôt | [Exécution GitHub réussie](https://github.com/SaifGhr/ProjetMLOps_SaifeddineGhrabi/actions/runs/49627535767) pour Feast, Great Expectations et Evidently |
| Livraison sur Azure, 16 décembre 2026 | [Workflow principal réussi](https://github.com/SaifGhr/ProjetMLOps_SaifeddineGhrabi/actions/runs/49926802495), image publiée et révision active vérifiée |
| Essai de l’API publique | Santé et identité du modèle vérifiées ; prévisions d’un jour et de sept jours pour Québec |

Un test ignoré n’apporte pas de vérification sur la fonctionnalité concernée. Chaque résultat est lié à la copie et à l’environnement de son exécution ; il ne garantit pas le résultat d’une exécution future.

### Exécuter les tests et le contrôle de qualité

Depuis la racine du projet, avec l’environnement principal préparé :

```powershell
.\.venv\Scripts\python.exe -B -m pytest --cov=src --cov-report=term-missing --cov-report=xml -rs; if ($LASTEXITCODE -ne 0) { throw 'Tests échoués ou non collectés.' }
.\.venv\Scripts\python.exe -B -m ruff check --isolated --no-cache --target-version py312 --select E9,F63,F7,F82 src tests; if ($LASTEXITCODE -ne 0) { throw 'Contrôle Ruff échoué.' }
```

Pytest affiche le nombre de tests réussis, échoués et ignorés ; il crée notamment `coverage.xml` et peut créer d’autres fichiers de travail. Les tests ignorés ne sont pas des tests réussis. Ruff vérifie ici une sélection ciblée d’erreurs. Les résultats peuvent varier selon les dépendances et les possibilités de l’environnement.

Les tests des intégrations séparées utilisent les environnements préparés aux sections précédentes :

```powershell
.\.venv-validation\Scripts\python.exe -B -m pytest -q -rs tests/test_validation_gx.py; if ($LASTEXITCODE -ne 0) { throw 'Tests Great Expectations échoués.' }
.\.venv-features\Scripts\python.exe -B -m pytest -q -rs tests/test_feast_demo.py; if ($LASTEXITCODE -ne 0) { throw 'Tests Feast échoués.' }
.\.venv-evidently\Scripts\python.exe -m pip install 'pytest>=8,<10'; if ($LASTEXITCODE -ne 0) { throw 'Installation de pytest échouée.' }
.\.venv-evidently\Scripts\python.exe -B -m pytest -q -rs tests/test_derive_evidently.py; if ($LASTEXITCODE -ne 0) { throw 'Tests Evidently échoués.' }
```

Ces commandes nécessitent la préparation préalable des environnements correspondants. Les tests API utilisent notamment une météo simulée ; un essai de l’API avec le fournisseur réel est une vérification séparée.

<a id="limites"></a>
## 19. Limites et pistes d’amélioration

| Sujet | Limite ou amélioration envisagée |
| --- | --- |
| Cible | La demande municipale horaire est synthétique. Des mesures municipales horaires autorisées et indépendantes seraient nécessaires pour évaluer la précision sur la demande réelle. |
| Construction | La forme provinciale est commune aux villes, les totaux peuvent être partiels et les coefficients météo sont illustratifs. Les mois incomplets sont exclus. |
| Disponibilité historique | Les dates exactes de disponibilité de toutes les valeurs d’entrée ne sont pas établies. Une information indisponible au moment d’une décision entraînerait une fuite temporelle. |
| Horizon de sept jours | Les températures archivées pour le test sont nominalement à 24 heures. Une évaluation à sept jours exige des archives de prévisions météo correspondant à cette échéance. |
| Représentativité | La couverture varie selon les villes et les mois. Une nouvelle période indépendante permettrait de compléter l’évaluation après les analyses déjà réalisées sur 2025. |
| Suivi de performance | Les métriques techniques ne comparent pas les prévisions à des valeurs municipales réelles. Une mesure de performance en service exige des cibles adaptées et disponibles. |
| Dérive | Les comparaisons sont des démonstrations séparées. Une surveillance continue, des règles d’action et des notifications nécessiteraient une mise en place supplémentaire. |
| Sécurité de l’API | L’API publique ne fournit pas d’authentification applicative. Une utilisation élargie demande notamment des contrôles d’accès, des restrictions réseau et de débit adaptés. |
| Identité et droits Azure | OIDC évite un secret client statique dans le workflow, mais les droits de l’identité restent à limiter. Le rôle `Container Apps Contributor` sur l’application autorise notamment sa modification et sa suppression. |
| Modèles de confiance | Un fichier `joblib` doit provenir d’une source fiable et être protégé en écriture. Son empreinte ne remplace pas une authentification de provenance. |
| Coordination des déploiements | Le mécanisme de concurrence du workflow est propre au dépôt. Un autre système qui déploie sur la même application n’est pas automatiquement coordonné avec lui. |

Les résultats et l’alerte ont un caractère expérimental. Ils ne doivent pas être utilisés pour une décision d’exploitation du réseau électrique.

<a id="fichiers"></a>
## 20. Organisation du dépôt et documents de référence

| Emplacement | Contenu |
| --- | --- |
| [data](data) | CSV de travail, capture brute, provenance, historique synthétique et exclusions |
| [src](src) | Modules d’extraction, de synthèse, de validation, d’entraînement, de suivi, d’API et de dérive |
| [artefacts](artefacts) | Modèle fourni, métriques et prévisions de test |
| [tests](tests) | Tests automatisés du parcours et des intégrations |
| [feature_store](feature_store) | Définition de la démonstration Feast |
| [supervision](supervision) | Configuration Prometheus et tableau de bord Grafana pour la pile locale |
| [Dockerfile](Dockerfile) et [docker-compose.yml](docker-compose.yml) | Image de l’API et définition des services locaux |
| [.github/workflows](.github/workflows) | Workflows de vérification, de tests complémentaires et de livraison |
| [rapport-validation-ml.json](rapport-validation-ml.json) | Résultat documenté de la validation native et des corruptions en mémoire |

Les dossiers locaux de suivi MLflow, les rapports générés et les sorties de nouveaux parcours apparaissent dans leurs environnements d’exécution respectifs. Ils ne sont pas automatiquement les artefacts utilisés par l’API déployée.
