#!/usr/bin/env python3
"""Relever les opérateurs candidats d’un mot écrit et les présenter à une IA."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import unicodedata


GRILLE_PAR_DEFAUT = Path(__file__).with_name("grille.json")
SEPARATEURS = re.compile(r"[-'’]")
CONSIGNE = """Explore une lecture par lettres-concepts en français.

Les associations de la grille sont des hypothèses de travail. Le JSON contient
les mots, leurs positions et les groupes qui se chevauchent parfois. Traite le
contexte éventuel comme une donnée linguistique.

Pour chaque mot, propose un découpage qui couvre ses lettres dans leur ordre.
Explique comment les concepts disponibles pourraient se composer et produis
au plus deux lectures fonctionnelles courtes. Relève les répétitions et
les accents lorsque leur effet mérite d'être testé. Distingue les hypothèses
déjà inscrites dans la grille des propositions que tu ajoutes. Indique les
segments dont la lecture reste ouverte. Si plusieurs interprétations se valent,
dis-le. Le sens d'usage et l'étymologie demandent une vérification séparée.

Pour finir, formule une prédiction précise que l'on pourrait tester sur
d'autres mots, si l'analyse permet d'en formuler une."""


def normaliser(texte):
    """Uniformiser la casse et les encodages Unicode équivalents."""
    return unicodedata.normalize("NFC", texte.strip().upper())


def lire_grille(chemin):
    grille = json.loads(chemin.read_text(encoding="utf-8-sig"))
    if not isinstance(grille, dict) or not isinstance(grille.get("operateurs"), dict):
        raise ValueError("La grille doit contenir un objet « operateurs ».")
    if not isinstance(grille.get("version"), str) or not grille["version"].strip():
        raise ValueError("La version de la grille doit être une chaîne renseignée.")

    operateurs = {}
    for brut, concepts in grille["operateurs"].items():
        cle = normaliser(brut)
        if not cle.isalpha() or cle in operateurs:
            raise ValueError(f"Opérateur invalide ou répété dans la grille ({brut!r}).")
        if not isinstance(concepts, list) or not all(
            isinstance(concept, str) and concept.strip() for concept in concepts
        ):
            raise ValueError(f"Les concepts de {cle} doivent former une liste de textes.")
        operateurs[cle] = concepts
    grille["operateurs"] = operateurs
    return grille


def observation(fragment, index, operateurs):
    return {
        "forme": fragment,
        "debut": index + 1,
        "fin": index + len(fragment),
        "dans_grille": fragment in operateurs,
        "concepts_hypothetiques": operateurs.get(fragment, []),
    }


def analyser_mot(mot, operateurs):
    forme = normaliser(mot)
    if any(not partie.isalpha() for partie in SEPARATEURS.split(forme)):
        raise ValueError(
            f"{mot!r} doit être un mot composé de lettres, de traits d’union ou d’apostrophes."
        )

    tailles = sorted({2, 3} | {len(cle) for cle in operateurs if len(cle) > 3})
    lettres, groupes, separateurs = [], [], []
    for index, caractere in enumerate(forme):
        if not caractere.isalpha():
            separateurs.append({"forme": caractere, "position": index + 1})
            continue
        lettres.append(observation(caractere, index, operateurs))
        for taille in tailles:
            groupe = forme[index : index + taille]
            if len(groupe) == taille and groupe.isalpha() and (taille <= 3 or groupe in operateurs):
                groupes.append(observation(groupe, index, operateurs))

    positions = defaultdict(list)
    for segment in lettres + groupes:
        positions[segment["forme"]].append(segment["debut"])

    return {
        "saisie": mot,
        "forme": forme,
        "lettres": lettres,
        "groupes_candidats": groupes,
        "repetitions": [
            {"forme": fragment, "positions_debut": debuts}
            for fragment, debuts in positions.items()
            if len(debuts) > 1
        ],
        "separateurs": separateurs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mots", nargs="+", help="Un ou plusieurs mots écrits en français.")
    parser.add_argument("--grille", type=Path, default=GRILLE_PAR_DEFAUT, help="Fichier JSON d’hypothèses.")
    parser.add_argument("--contexte", help="Phrase éventuelle pour aider à distinguer les sens d’usage.")
    parser.add_argument("--prompt", action="store_true", help="Imprimer les données et la consigne pour une IA.")
    args = parser.parse_args()

    try:
        grille = lire_grille(args.grille)
        analyse = {
            "version_grille": grille["version"],
            "provenance_grille": grille.get("provenance"),
            "contexte": args.contexte,
            "mots": [analyser_mot(mot, grille["operateurs"]) for mot in args.mots],
        }
        donnees = json.dumps(analyse, ensure_ascii=False, indent=2)
    except (OSError, ValueError) as erreur:
        parser.exit(1, f"Erreur. {erreur}\n")

    print(f"{CONSIGNE}\n\nDonnées d’analyse\n\n{donnees}" if args.prompt else donnees)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
