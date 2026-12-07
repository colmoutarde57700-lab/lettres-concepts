# Lettres-concepts

**Une proposition de recherche de Benjamin ([@colmoutarde57700-lab](https://github.com/colmoutarde57700-lab)).** Le projet part d’une question formulée dans l’échange de travail « Limonade et sirop » du 18 septembre 2025. Que pourrait-on apprendre sur un mot si on examinait ce que ses lettres et ses groupes de lettres font ensemble, dans l’ordre où ils apparaissent ?

## L’hypothèse

L’idée est de traiter l’écriture comme un **système combinatoire**. Une lettre pourrait jouer le rôle d’un opérateur conceptuel, c’est-à-dire suggérer une fonction comme relier, ancrer ou mettre en mouvement. Un groupe pourrait exprimer une opération composée. Dans cette perspective, un mot se lit comme une suite d’opérations dont on cherche les règles.

L’ordre est une partie de l’hypothèse. Si la composition dépend de l’ordre, `ST` et `TS` pourraient avoir des fonctions différentes. La répétition et la position d’un groupe dans le mot pourraient également modifier son rôle. Sur plusieurs mots, il s’agit de rechercher une règle qui résiste aux contre-exemples et qui permet de faire une prédiction.

Les textes ummites et les soncepts de Jean Pollion font partie des pistes d’inspiration explorées. Le terrain d’essai du dépôt est le **français écrit**. L’anglais reste à tester.

La [grille de départ](grille.json) reprend les associations A–Z proposées dans l’échange de 2025. Elle donne plusieurs pistes pour certaines lettres. Chaque association est une hypothèse à éprouver. Les groupes `ST` et `TS` ainsi que les formes accentuées restent à renseigner. **La grille sert à analyser les mots, puis les résultats servent à la corriger.** Chaque version garde les propositions, les exemples qui les soutiennent et les cas qui les mettent en défaut.

## Quelques cas travaillés

| Cas | Observation ou lecture de travail |
|---|---|
| `LIMONADE` et `SIROP` | La question de départ porte sur ce que l’écriture des mots pourrait donner à comprendre sur leur fonction. Le rapprochement avec « bombe de citron », formulé pendant l’échange sur `LIMONADE`, est une lecture poétique. |
| `TERRE` et `TEMPS` | Les premiers essais explorent des compositions d’ancrage, de souffle, de retour ou de durée. Ces lectures analogiques sont reprises dans le corpus de démonstration. |
| `ASTRE` et `TARSE` | Les deux mots ont les mêmes lettres dans des ordres différents. `ST` occupe les positions 2 et 3 d’`ASTRE`. L’expérience consiste à déterminer ce que la grille permet de prédire à partir de ces différences. |
| `HOSPITAL` et `HÔPITAL` | La comparaison conserve la disparition de `S` et la distinction entre `O` et `Ô`. L’effet éventuel de ces différences sur une lecture par lettres-concepts reste à éprouver. |

## Essayer

Python 3.10 ou plus récent suffit. Depuis le dossier du dépôt, ces commandes produisent respectivement du JSON pour un agent et une consigne prête à soumettre à une IA.

~~~sh
python lettres_concepts.py limonade sirop
python lettres_concepts.py astre tarse --prompt
python lettres_concepts.py hospital hôpital --prompt
~~~

Sous Windows, `py -3` peut remplacer `python`. L’option `--grille autre-grille.json` charge une autre version de la grille. L’option `--contexte "Le sirop est dilué dans l’eau."` ajoute une phrase d’usage.

Le script préserve l’ordre et les accents. Il relève les lettres, les groupes contigus de deux et trois lettres, les groupes plus longs inscrits dans la grille et leurs répétitions. Les positions commencent à 1. Les groupes peuvent se chevaucher et leurs positions permettent à l’agent de proposer un découpage cohérent. Un champ `concepts_hypothetiques` vide indique une lecture encore ouverte.

## Entraîner un modèle localement

Le script d’entraînement ajuste un **adaptateur LoRA** sur un modèle de langue déjà disponible sur la machine. Il entraîne uniquement les paramètres de l’adaptateur et conserve les poids d’origine. Chaque exemple est présenté avec et sans les indices de la grille, afin de tester si le modèle finit par se passer d’une partie des indices répétés.

~~~sh
python -m pip install -r requirements.txt
python entrainement.py entrainer --modele modeles/qwen-05b --epoques 1
python entrainement.py evaluer --modele modeles/qwen-05b --adaptateur sorties/lettres-concepts
~~~

L’exemple suppose un modèle d’instructions au format Transformers et Safetensors, avec son tokenizer et son gabarit de chat, téléchargé dans `modeles/qwen-05b`. Les scripts lisent ce dossier sur disque et tournent sur CUDA si disponible ou sur CPU. Une fois les dépendances et le modèle obtenus, ils s’exécutent hors ligne. [Modèle de départ possible, Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Documentation PEFT](https://huggingface.co/docs/peft/main/quicktour)

Les [exemples d’entraînement](corpus/entrainement-demo.jsonl) et les [mots réservés à l’évaluation](corpus/evaluation-demo.jsonl) servent à vérifier le fonctionnement de la chaîne. Ils regroupent des lectures hypothétiques et des cas d’abstention. Ils sont trop peu nombreux pour conclure à un gain de compréhension.

## Pourquoi essayer avec un agent IA ?

L’agent pourrait apprendre à proposer un découpage, composer des fonctions, justifier sa lecture et reconnaître les cas où elle reste indéterminée. La valeur de cette approche se mesure sur d’autres mots que ceux qui ont servi à construire la grille et à entraîner le modèle.

Un adaptateur LoRA conserve le tokenizer. **Le même texte d’entrée garde donc le même nombre de tokens.** Le gain potentiel viendrait d’une consigne plus courte si le modèle internalise une partie de la grille, ou de réponses plus concises à qualité comparable. Le mode d’évaluation compte les tokens d’entrée et de sortie pour trois conditions. Modèle de base avec le mot, modèle de base avec la grille, puis modèle adapté avec le mot. Il mesure aussi le respect du format et montre les réponses à relire.

Le [protocole](docs/protocole.md) décrit les contrôles à ajouter pour mesurer la compréhension. Le dépôt sert de point de départ. Les jeux de mots, prédictions, contre-exemples et résultats reproductibles sont des contributions possibles à la grille.
