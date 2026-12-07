# Éprouver la grille sur le français

Le premier objectif est de déterminer si une grille de lettres-concepts aide un agent à produire une prédiction utile sur des mots tenus à l’écart de sa mise au point. Le prototype prépare les observations. Un script ajuste ensuite un adaptateur local à partir d’exemples annotés. Les résultats des expériences permettront de décider quelles associations conserver ou revoir.

## Affiner une version

1. **Figer la grille utilisée.** Donner une version à la grille et à la consigne. Relever les éléments attestés dans l’écriture du mot, comme les positions, les répétitions et les groupes contigus.
2. **Recenser les candidats.** Extraire les groupes de deux et trois lettres d’un corpus français. Compter leur fréquence et leurs positions. Inclure les groupes plus longs lorsqu’une hypothèse les désigne.
3. **Formuler une prédiction à l’avance.** Indiquer la lecture proposée, le rôle supposé de l’ordre ou de la répétition et le résultat qui ferait revoir l’association. Par exemple, comparer les lectures attendues d’un groupe et de son inverse dans plusieurs mots.
4. **Réviser sur les cas de travail.** Conserver la proposition, les exemples qui la motivent, les contre-exemples et le changement entre versions. À la révision suivante, reprendre l’examen sur un ensemble distinct.

Une correspondance convaincante après coup peut servir à formuler une hypothèse. Sa valeur prédictive se mesure sur d’autres mots.

## Comparer sur des mots tenus à l’écart

Préparer les définitions de référence et les choix de réponse avant les essais. Répartir les mots par familles morphologiques et étymologiques entre les cas de mise au point et les cas d’évaluation. Inclure des mots proches par la forme qui diffèrent par le sens et des mots proches par le sens qui diffèrent par la forme.

Commencer par une tâche simple. À partir du mot et, dans un essai séparé, d’une phrase d’usage, demander à l’agent de choisir parmi quatre sens plausibles ou de s’abstenir. Employer le même modèle, les mêmes mots, les mêmes choix et le même budget dans chaque condition.

| Condition | Données fournies à l’agent |
|---|---|
| Référence | Mot et quatre sens possibles |
| Morphologie | Données de référence et découpage morphologique disponible |
| Lettres-concepts | Données de référence et observations produites avec la grille figée |
| Contrôle | Observations de même forme dont les associations sont permutées entre opérateurs de même longueur, avec les cases vides conservées |

Alterner l’ordre des réponses proposées et répéter les essais pour estimer la variation du modèle. Mesurer la proportion de réponses correctes sur l’ensemble des cas, le taux d’abstention et des écarts entre conditions. Consigner aussi les lectures qui semblent plausibles malgré une prédiction fausse. L’évaluation des justifications gagne à se faire en aveugle, avec les passages du mot et de la grille sur lesquels chaque lecture s’appuie.

Les mots d’évaluation gardent leur rôle jusqu’à la fin de la comparaison. Si un résultat guide une révision, évaluer cette nouvelle version sur un autre lot tenu à l’écart.

Un mot inédit pour la grille peut être familier au modèle. Noter la fréquence des mots et regarder séparément les résultats sur les mots rares. Des expériences sur des mots inventés peuvent ensuite éprouver la cohérence des règles de composition avec des conventions fixées à l’avance.

## Préparer des données pour un agent

Si les essais dégagent un signal, enregistrer chaque cas annoté avec le mot, sa famille, la source de son sens d’usage, la version de la grille, les segments retenus, la lecture proposée, les incertitudes et le résultat de l’évaluation. Conserver les cas avec un contre-exemple et ceux où l’abstention est appropriée.

Le format de départ utilise une fiche JSON par ligne. Les champs `mot`, `famille` et `cible` sont requis pour l’entraînement. La cible comprend `segments`, `lecture` et `limites`. Les segments doivent reconstituer le mot dans son ordre écrit, accents compris. Un `contexte` peut préciser l’usage à examiner. En évaluation, les fiches contiennent le mot et sa famille et peuvent fournir le même type de contexte.

Tester d’abord la grille comme outil fourni à l’agent pendant l’analyse. Ensuite, utiliser des fiches annotées pour expérimenter l’apprentissage supervisé de la démarche. Comparer les résultats sur un nouveau lot tenu à l’écart. Le script écarte les mots et les familles partagés entre les deux corpus. La qualité des familles dépend du travail d’annotation préalable.

## Mesurer un éventuel gain en tokens

Le script compare le modèle de base avec le mot seul, le modèle de base enrichi des indices de la grille et le modèle adapté avec le mot seul. La comparaison entre les deux conditions à entrée identique isole l’effet de l’adaptation sur la forme et la longueur de la réponse. La comparaison avec la grille en entrée aide à vérifier si une partie des indices peut être économisée.

Les mesures portent sur les tokens réels du prompt et de la génération, y compris les éléments du gabarit de chat. Fixer la même limite de génération et relever les réponses qui atteignent ce plafond. Une réponse plus courte doit être examinée à qualité comparable. Le taux de réponses dont le format et les segments sont valides sert de contrôle technique. La justesse des lectures demande une évaluation indépendante, par exemple la comparaison à l’aveugle ou la tâche de choix de sens décrite plus haut. Une amélioration répétée sur un lot indépendant serait un premier résultat mesurable.
