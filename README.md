# Prévision de la demande d’électricité municipale au Québec et alerte expérimentale de pointe

Ce projet MLOps associe des données publiques, un modèle de prévision, une API et une chaîne de déploiement. Il couvre cinq villes : Québec, Montréal, Laval, Gatineau et Lévis. La demande horaire municipale utilisée comme cible est **synthétique** : elle est construite à partir de données publiques et ne constitue pas une mesure de consommation réelle à l’échelle d’une ville.

<a id="architecture"></a>
## 1. Architecture générale du projet

### 1.1. Vue d’ensemble

Le projet comporte deux parcours complémentaires. Le premier prépare les données, entraîne et évalue le modèle. Le second met à disposition un modèle déjà entraîné dans une API, puis suit le fonctionnement technique du service. Les passages entre les deux parcours sont contrôlés : enregistrer un nouveau modèle ou changer un alias ne remplace pas automatiquement le fichier chargé par l’API.

```mermaid
flowchart TD
    subgraph SOURCES["1 · Sources de données publiques"]
        HQP["Hydro-Québec<br/>demande provinciale horaire"]
        HQM["Hydro-Québec<br/>totaux municipaux mensuels"]
        METEOH["Open-Meteo<br/>prévisions archivées"]
    end

    subgraph ML["2 · Préparation et apprentissage"]
        CAP["Extraction, réponses archivées<br/>et CSV de travail"]
        SYN["Construction de la demande<br/>municipale synthétique"]
        VAL["Contrôle de qualité<br/>et validation"]
        ENT["Caractéristiques, entraînement<br/>et évaluation temporelle"]
        ART["Modèle et résultats enregistrés"]
        MLF["MLflow : suivi des expériences<br/>et registre local"]
    end

    subgraph MLOPS["3 · Livraison du service"]
        DEPOT["Dépôt GitHub : code<br/>et modèle fourni"]
        CI["GitHub Actions : contrôles<br/>et construction de l’image"]
        REG["GHCR : registre d’images"]
        AZ["Azure Container Apps :<br/>API publique"]
    end

    subgraph UTILISATION["4 · Utilisation et observation"]
        USER["Client ou interface interactive"]
        METEOF["Open-Meteo : prévisions futures"]
        RES["Prévisions horaires, pointe<br/>et alerte expérimentale"]
        LOC["API locale : métriques"]
        OBS["Supervision locale :<br/>Prometheus et Grafana"]
        DRIFT["Comparaisons de dérive<br/>séparées"]
    end

    HQP --> CAP
    HQM --> CAP
    METEOH --> CAP
    CAP --> SYN --> VAL --> ENT --> ART
    ENT -. "suivi facultatif" .-> MLF
    ART -. "modèle inclus dans le dépôt" .-> DEPOT
    DEPOT --> CI --> REG --> AZ
    USER --> AZ
    METEOF --> AZ
    AZ --> RES
    LOC --> OBS
    VAL -. "jeux de référence et courant" .-> DRIFT

    classDef source fill:#eaf2ff,stroke:#5275ad,color:#182b49;
    classDef ml fill:#eaf8f1,stroke:#43886a,color:#183b2b;
    classDef ops fill:#fff2dd,stroke:#b7771b,color:#4b3515;
    classDef usage fill:#f2eaff,stroke:#8263a8,color:#35264b;
    class HQP,HQM,METEOH,METEOF source;
    class CAP,SYN,VAL,ENT,ART,MLF ml;
    class DEPOT,CI,REG,AZ ops;
    class USER,RES,LOC,OBS,DRIFT usage;
```

**Lecture du schéma :** les flèches continues représentent les échanges du parcours principal. Les flèches pointillées indiquent un suivi séparé ou un lien contrôlé. Prometheus et Grafana sont configurés pour une utilisation locale ; le schéma ne signifie pas qu’ils sont déployés sur Azure. La démonstration de dérive est également séparée de l’API.

### 1.2. Du téléchargement au modèle entraîné

```mermaid
flowchart TD
    A["Données publiques"] --> B["Extraction et capture<br/>des réponses"]
    B --> C["Relecture et préparation<br/>des trois fichiers CSV"]
    C --> D["Synthèse horaire<br/>par ville"]
    D --> E["Validation<br/>des données"]
    E --> F["Découpage temporel<br/>2023 / 2024 / 2025"]
    F --> G["Entraînement<br/>et sélection"]
    G --> H["Modèle, métriques<br/>et prévisions de test"]
    G -. "enregistrement isolé" .-> I["MLflow"]
```

L’extraction et la capture des réponses permettent de retracer la préparation des données. Le pipeline utilise ensuite les fichiers préparés pour construire la cible synthétique, vérifier les données et entraîner les modèles. Les résultats sont enregistrés dans des artefacts ; le suivi MLflow peut être inclus dans le parcours isolé.

### 1.3. De la modification du dépôt à l’API Azure

```mermaid
flowchart TD
    A["Dépôt GitHub<br/>code et modèle"] --> B["Vérifications<br/>Ruff, tests et couverture"]
    B --> C["Construction et contrôle<br/>de l’image Docker"]
    C --> D["Publication de l’image<br/>dans GHCR"]
    D --> E["Déploiement contrôlé<br/>sur Azure"]
    E --> F["Révision active<br/>et contrôle de santé"]
    F --> G["API accessible<br/>sur Internet"]
```

Ce parcours s’exécute selon les conditions du workflow. La publication et le déploiement Azure sont activés pour le dépôt public. Le travail `deployer`, destiné à un runner privé, est un parcours distinct et n’est pas nécessaire au déploiement Azure.

### 1.4. Parcours d’une prévision

```mermaid
sequenceDiagram
    participant U as Utilisateur ou application
    participant A as API FastAPI
    participant M as Open-Meteo
    participant P as Modèle chargé
    U->>A: Ville et horizon : 1 ou 7 jours
    A->>M: Demander les températures futures
    M-->>A: Températures horaires prévues
    A->>A: Construire les caractéristiques de chaque heure
    A->>P: Estimer la demande synthétique
    P-->>A: Prévisions horaires en MW
    A->>A: Rechercher la pointe et comparer au seuil
    A-->>U: Prévisions, pointe et alerte expérimentale
```

La période commence le lendemain dans le fuseau `America/Toronto`. La température et les informations de calendrier sont transformées avec les mêmes règles que celles utilisées à l’entraînement. Chaque heure est estimée séparément. L’API compare ensuite la pointe de la période à un seuil propre à la ville.

### 1.5. Rôle des composants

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

<a id="extraction"></a>
## 4. Extraction, données brutes et traçabilité

Le module [src/extraction.py](src/extraction.py) récupère les sources et produit les trois CSV de travail avec leurs informations de provenance. Le module [src/parcours_brut.py](src/parcours_brut.py) couvre un parcours plus large : il capture les réponses, conserve un manifeste, les relit et reconstruit les CSV avant la synthèse, la validation et l’entraînement.

```mermaid
flowchart TD
    A["Fournisseurs<br/>de données"] --> B["Réponses<br/>capturées"]
    B --> C["Manifeste et<br/>empreintes"]
    B --> D["Relecture des<br/>réponses"]
    C --> D
    D --> E["Trois CSV<br/>de travail"]
    E --> F["Synthèse, validation<br/>et entraînement"]
    F --> G["Artefacts et<br/>provenance"]
```

L’archive [data/archive_brute_2023_2025](data/archive_brute_2023_2025) rassemble 36 réponses capturées le 14 décembre 2026 UTC, leur [manifeste](data/archive_brute_2023_2025/manifeste.jsonl) et un sceau de fin. La relecture de cette archive a reconstruit à l’identique les trois CSV de travail.

Le fichier [data/provenance.json](data/provenance.json) décrit une extraction terminée le 6 décembre 2026 UTC. Les corps bruts de cette première extraction ne sont pas fournis. Les empreintes des réponses Hydro-Québec de l’archive concordent avec celles enregistrées lors de la première extraction, tandis que celles des réponses météo diffèrent. Les CSV reconstruits sont identiques, mais cette comparaison ne prouve pas une correspondance brute complète entre les deux captures.

Une empreinte SHA-256 identifie des octets et permet de détecter une modification. Elle ne prouve pas, à elle seule, l’authenticité de la source ni la date à laquelle les données étaient disponibles.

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

<a id="qualite"></a>
## 6. Contrôle de la qualité des données

La validation contrôle le format et certaines propriétés des données avant l’entraînement. Elle est distincte de l’évaluation du modèle : une donnée conforme au contrat peut néanmoins être peu représentative ou ne pas correspondre à une mesure réelle.

### 6.1. Validation native

Le module [src/validation.py](src/validation.py) vérifie notamment les colonnes attendues, la présence de lignes et de villes renseignées, les dates avec fuseau, l’unicité des couples ville-instant en UTC, les valeurs numériques finies, une demande positive et des températures comprises entre −70 et 60 °C.

Le [rapport de validation livré](rapport-validation-ml.json) porte sur les 96 297 lignes synthétiques. Ses neuf contrôles signalent zéro erreur. Sept corruptions introduites sur des copies en mémoire ont été rejetées ; elles n’ont pas modifié le fichier source.

### 6.2. Great Expectations

La démonstration [src/validation_gx.py](src/validation_gx.py) applique des contrôles complémentaires avec Great Expectations. Elle vérifie notamment les cinq noms de ville autorisés, les heures avec fuseau, les doublons et les bornes numériques. Elle essaie aussi de détecter une copie corrompue.

Les règles natives et celles de Great Expectations ne sont pas identiques. Par exemple, la validation native exige qu’une ville soit renseignée, alors que la démonstration Great Expectations contrôle une liste de villes autorisées. Le contexte Great Expectations utilisé par cette démonstration est en mémoire.

<a id="caracteristiques"></a>
## 7. Caractéristiques utilisées par le modèle et démonstration Feast

### 7.1. Variables d’entrée

Le module [src/commun.py](src/commun.py) applique une transformation commune à l’entraînement et à la prévision. Le modèle reçoit la température prévue, l’heure locale, le jour de la semaine, le mois, un indicateur d’hiver et des indicateurs correspondant aux cinq villes.

La température apporte une information météo. Les champs de calendrier permettent de représenter des profils différents selon le moment de la journée ou la saison. Les indicateurs de ville permettent à un même modèle de traiter les cinq municipalités.

### 7.2. Feast

[Feast](feature_store/municipal_features.py) illustre l’organisation de caractéristiques dans un magasin dédié. La démonstration [src/feast_demo.py](src/feast_demo.py) prépare un fichier Parquet et une vue définie par la ville et l’heure cible. Elle inclut la température prévue et des champs de calendrier, sans exporter la cible de consommation.

La jointure historique recherche la ligne correspondant à la ville et à l’heure cible, avec une durée de validité de 48 heures. L’événement est conventionnellement placé 24 heures avant l’heure cible. Cette convention ne prouve pas la date réelle de publication de la prévision météo.

Cette démonstration est séparée : elle n’alimente pas automatiquement l’entraînement ni l’API. La configuration d’un magasin en ligne ne signifie pas que les caractéristiques y sont matérialisées.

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

```mermaid
flowchart TD
    A["Entraînement et artefacts"] --> B["Enregistrement d’un run<br/>et d’une version MLflow"]
    B --> C["Choix explicite de l’alias champion"]
    C -. "ne change pas automatiquement" .-> D["Fichier chargé par l’API"]
    E["Choix d’un artefact fiable<br/>et configuration du service"] --> D
    D --> F["Redémarrage ou déploiement<br/>et vérification de l’identité"]
```

L’alias est une étiquette dans le registre. Une promotion ou un retour de l’alias change la version désignée dans MLflow, mais l’API ne consulte pas cet alias. Elle charge un fichier de modèle au démarrage.

Pour changer réellement le modèle servi, il faut choisir un artefact fiable, l’associer à la configuration du service, redémarrer ou déployer le service, puis contrôler son identité. Pour Azure, l’image, la révision et le trafic doivent également être vérifiés. Un retour de l’alias MLflow ne réalise pas ces opérations.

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

<a id="conteneurs"></a>
## 13. Conteneurisation avec Docker

Le [Dockerfile](Dockerfile) construit une image contenant l’environnement Python, les dépendances, le code de l’API et le modèle fourni. L’application est exécutée avec un utilisateur non privilégié. L’image fournit une unité de livraison commune pour les vérifications et le déploiement.

Le fichier [docker-compose.yml](docker-compose.yml) décrit une pile locale composée de l’API, de Prometheus et de Grafana. Les ports publiés sont liés à l’interface locale. Les données de Prometheus et Grafana disposent de volumes persistants.

Dans cette configuration locale, le dossier d’artefacts est monté en lecture seule dans le conteneur de l’API. Ce montage masque le dossier équivalent inclus dans l’image. Le modèle utilisé localement dépend donc aussi du contenu du dossier monté. Cette pile locale est distincte de l’API déployée sur Azure.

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

<a id="observabilite"></a>
## 16. Supervision et observabilité

### 16.1. Architecture locale de supervision

```mermaid
flowchart TD
    U["Requêtes utilisateur"] --> A["API locale"]
    A --> L["Journaux JSON<br/>sur la sortie standard"]
    A --> M["Métriques /metrics"]
    M --> P["Prometheus<br/>collecte toutes les 15 s"]
    P --> G["Grafana<br/>tableau de bord"]
```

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

<a id="derive"></a>
## 17. Détection de dérive des données

### 17.1. Principe

Une dérive correspond à un changement dans la distribution des données ou dans la composition d’un jeu, par rapport à une référence. Par exemple, les températures prévues pour une période peuvent avoir une distribution différente de celles d’une période de référence.

La dérive est distincte de la qualité d’un fichier : Great Expectations vérifie si un lot respecte des règles, tandis que la comparaison de dérive étudie les différences entre deux jeux. Une dérive n’établit pas à elle seule que la précision du modèle a diminué.

```mermaid
flowchart TD
    R["Jeu de référence"] --> C["Comparaison des distributions"]
    N["Jeu courant ou simulé"] --> C
    C --> I["Indicateurs statistiques<br/>et rapport"]
    I --> H["Analyse humaine : qualité,<br/>saison et cause possible"]
    H --> D["Décision explicite : conserver,<br/>réévaluer ou réentraîner"]
```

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
