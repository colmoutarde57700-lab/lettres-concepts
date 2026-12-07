#!/usr/bin/env python3
"""Adapter et évaluer localement un petit modèle de langue avec des exemples français."""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

from lettres_concepts import GRILLE_PAR_DEFAUT, analyser_mot, lire_grille, normaliser


DOSSIER = Path(__file__).parent
CONSIGNE = (
    "Propose une lecture fonctionnelle du mot écrit selon l’hypothèse des lettres-concepts. "
    "Respecte l’ordre et les accents, et explique les limites de la composition. "
    "Sépare les faits observables des hypothèses et du sens d’usage. "
    "Si les indices sont insuffisants, exprime l’indétermination. "
    "Réponds par un objet JSON avec segments (liste de chaînes), lecture et limites (textes). "
    "La concaténation des segments doit reconstituer le mot complet."
)
CONDITIONS = (
    ("base_mot", False, False),
    ("base_grille", False, True),
    ("adaptateur_mot", True, False),
)


def reponse_valide(reponse, mot):
    if not isinstance(reponse, dict):
        return False
    segments = reponse.get("segments")
    return (
        isinstance(segments, list)
        and bool(segments)
        and all(isinstance(s, str) and s.strip() for s in segments)
        and normaliser("".join(segments)) == normaliser(mot)
        and all(isinstance(reponse.get(c), str) and reponse[c].strip() for c in ("lecture", "limites"))
    )


def lire_corpus(chemin, avec_cibles=False):
    fiches = []
    with chemin.open(encoding="utf-8-sig") as fichier:
        for numero, ligne in enumerate(fichier, 1):
            if not ligne.strip():
                continue
            try:
                fiche = json.loads(ligne)
                if not isinstance(fiche, dict) or not all(
                    isinstance(fiche.get(cle), str) and fiche[cle].strip()
                    for cle in ("mot", "famille")
                ):
                    raise ValueError("Champs « mot » et « famille » obligatoires.")
                analyser_mot(fiche["mot"], {})
                if fiche.get("contexte") is not None and not isinstance(fiche["contexte"], str):
                    raise ValueError("Le contexte doit être un texte.")
                if avec_cibles and not reponse_valide(fiche.get("cible"), fiche["mot"]):
                    raise ValueError("La cible doit contenir les segments du mot, une lecture et ses limites.")
                fiches.append(fiche)
            except ValueError as erreur:
                raise ValueError(f"{chemin}, ligne {numero}. {erreur}") from erreur
    if not fiches:
        raise ValueError(f"Corpus vide ({chemin}).")
    return fiches


def messages(fiche, grille=None):
    donnees = {"mot": fiche["mot"]}
    if fiche.get("contexte"):
        donnees["contexte"] = fiche["contexte"]
    if grille is not None:
        analyse = analyser_mot(fiche["mot"], grille["operateurs"])
        donnees["hypotheses"] = {
            segment["forme"]: segment["concepts_hypothetiques"]
            for segment in analyse["lettres"] + analyse["groupes_candidats"]
            if segment["dans_grille"]
        }
        donnees["repetitions"] = analyse["repetitions"]
    texte_json = json.dumps(donnees, ensure_ascii=False, separators=(",", ":"))
    return [{"role": "user", "content": f"{CONSIGNE}\n\n{texte_json}"}]


def jetons_chat(tokenizer, conversation, generation):
    resultat = tokenizer.apply_chat_template(
        conversation, tokenize=True, add_generation_prompt=generation
    )
    return resultat if isinstance(resultat, list) else resultat["input_ids"]


def exemples_supervises(fiches, grille, tokenizer, limite):
    for fiche in fiches:
        cible = json.dumps(fiche["cible"], ensure_ascii=False, separators=(",", ":"))
        for donnees in (None, grille):
            echange = messages(fiche, donnees)
            prompt = jetons_chat(tokenizer, echange, generation=True)
            complet = jetons_chat(
                tokenizer, echange + [{"role": "assistant", "content": cible}], generation=False
            )
            if len(complet) <= len(prompt) or complet[:len(prompt)] != prompt:
                raise ValueError("Le modèle doit utiliser un gabarit de chat dont le prompt est préfixe de la réponse.")
            if len(complet) > limite:
                raise ValueError(f"{fiche['mot']!r} requiert {len(complet)} tokens. Limite configurée de {limite}.")
            yield complet, [-100] * len(prompt) + complet[len(prompt):]


def charger_base(dossier_modele, cpu):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    chemin = dossier_modele.resolve()
    if not (chemin / "config.json").is_file():
        raise ValueError(f"{chemin} doit être un dossier local de modèle Transformers.")
    appareil = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    precision = torch.bfloat16 if appareil.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(chemin, local_files_only=True)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError("Le modèle doit fournir un gabarit de chat et un token de fin.")
    modele = AutoModelForCausalLM.from_pretrained(
        chemin, local_files_only=True, use_safetensors=True, torch_dtype=precision
    )
    return modele, tokenizer, appareil


def entrainer(args, fiches, grille):
    import torch
    from peft import LoraConfig, get_peft_model

    if args.sortie.exists():
        raise ValueError(f"Choisis un dossier de sortie neuf. {args.sortie} existe déjà.")
    torch.manual_seed(args.graine)
    ordre = random.Random(args.graine)
    base, tokenizer, appareil = charger_base(args.modele, args.cpu)
    exemples = list(exemples_supervises(fiches, grille, tokenizer, args.max_tokens))
    modele = get_peft_model(
        base,
        LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules="all-linear"),
    ).to(appareil)
    taux = 2e-4
    optimiseur = torch.optim.AdamW((p for p in modele.parameters() if p.requires_grad), lr=taux)

    modele.train()
    pertes = []
    for epoque in range(1, args.epoques + 1):
        ordre.shuffle(exemples)
        cumul = 0.0
        for entree, cible in exemples:
            ids = torch.tensor([entree], dtype=torch.long, device=appareil)
            labels = torch.tensor([cible], dtype=torch.long, device=appareil)
            optimiseur.zero_grad(set_to_none=True)
            perte = modele(input_ids=ids, labels=labels, use_cache=False).loss
            if not torch.isfinite(perte).item():
                raise ValueError("Perte non finie pendant l’entraînement.")
            perte.backward()
            optimiseur.step()
            cumul += perte.item()
        pertes.append(cumul / len(exemples))
        print(f"Époque {epoque}/{args.epoques}, perte moyenne {pertes[-1]:.4f}", file=sys.stderr)

    trace = {
        "modele": args.modele.resolve().name,
        "version_grille": grille["version"],
        "sha256_grille": hashlib.sha256(args.grille.read_bytes()).hexdigest(),
        "sha256_corpus": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "mots": sorted({normaliser(f["mot"]) for f in fiches}),
        "familles": sorted({f["famille"].strip().casefold() for f in fiches}),
        "graine": args.graine,
        "epoques": args.epoques,
        "max_tokens": args.max_tokens,
        "taux_apprentissage": taux,
        "pertes_moyennes": pertes,
    }
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.sortie.parent) as temporaire:
        sauvegarde = Path(temporaire) / "adaptateur"
        modele.save_pretrained(sauvegarde, safe_serialization=True)
        (sauvegarde / "entrainement.json").write_text(
            json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if args.sortie.exists():
            raise ValueError(f"Le dossier {args.sortie} existe déjà.")
        sauvegarde.rename(args.sortie)
    print(f"Adaptateur LoRA enregistré dans {args.sortie}.")


def evaluer(args, fiches, grille):
    import torch
    from peft import PeftModel

    trace = json.loads((args.adaptateur / "entrainement.json").read_text(encoding="utf-8"))
    familles = {fiche["famille"].strip().casefold() for fiche in fiches}
    mots = {normaliser(fiche["mot"]) for fiche in fiches}
    if familles.intersection(trace["familles"]) or mots.intersection(trace["mots"]):
        raise ValueError("Le corpus d’évaluation contient des mots ou des familles d’entraînement.")

    base, tokenizer, appareil = charger_base(args.modele, args.cpu)
    modele = PeftModel.from_pretrained(base, args.adaptateur, local_files_only=True).to(appareil)
    modele.eval()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    lignes = []
    for fiche in fiches:
        for nom, adaptation, avec_grille in CONDITIONS:
            conversation = messages(fiche, grille if avec_grille else None)
            prompt = jetons_chat(tokenizer, conversation, generation=True)
            ids = torch.tensor([prompt], dtype=torch.long, device=appareil)
            with torch.inference_mode(), (nullcontext() if adaptation else modele.disable_adapter()):
                sequence = modele.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=args.max_nouveaux_tokens,
                    do_sample=False,
                    pad_token_id=pad,
                )
            generation = sequence[0, len(prompt):].cpu().tolist()
            lecture = tokenizer.decode(generation, skip_special_tokens=True)
            try:
                valide = reponse_valide(json.loads(lecture), fiche["mot"])
            except ValueError:
                valide = False
            lignes.append({
                "mot": fiche["mot"],
                "famille": fiche["famille"],
                "condition": nom,
                "tokens_entree": len(prompt),
                "tokens_sortie": len(generation),
                "plafond_atteint": len(generation) == args.max_nouveaux_tokens,
                "format_et_segments_valides": valide,
                "reponse": lecture,
            })

    resume = {}
    for nom, _, _ in CONDITIONS:
        condition = [ligne for ligne in lignes if ligne["condition"] == nom]
        entree = sum(ligne["tokens_entree"] for ligne in condition)
        sortie = sum(ligne["tokens_sortie"] for ligne in condition)
        resume[nom] = {
            "tokens_entree": entree,
            "tokens_sortie": sortie,
            "tokens_total": entree + sortie,
            "formats_valides": sum(ligne["format_et_segments_valides"] for ligne in condition),
            "plafonds_atteints": sum(ligne["plafond_atteint"] for ligne in condition),
            "cas": len(condition),
        }
    print(json.dumps({
        "version_grille": grille["version"],
        "sha256_grille": hashlib.sha256(args.grille.read_bytes()).hexdigest(),
        "sha256_grille_entrainement": trace["sha256_grille"],
        "resume": resume,
        "mesures": lignes,
    }, ensure_ascii=False, indent=2))


def entier_positif(texte):
    valeur = int(texte)
    if valeur < 1:
        raise argparse.ArgumentTypeError("Un entier positif est attendu.")
    return valeur


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commandes = parser.add_subparsers(dest="commande", required=True)
    train = commandes.add_parser("entrainer", help="Entraîner un adaptateur LoRA.")
    evaluation = commandes.add_parser("evaluer", help="Comparer les lectures et les tokens générés.")
    for commande, corpus in (
        (train, "entrainement-demo.jsonl"), (evaluation, "evaluation-demo.jsonl")
    ):
        commande.add_argument("--modele", type=Path, required=True, help="Dossier local du modèle de base.")
        commande.add_argument("--corpus", type=Path, default=DOSSIER / "corpus" / corpus)
        commande.add_argument("--grille", type=Path, default=GRILLE_PAR_DEFAUT)
        commande.add_argument("--cpu", action="store_true", help="Forcer l’utilisation du processeur.")
    train.add_argument("--sortie", type=Path, default=Path("sorties/lettres-concepts"))
    train.add_argument("--epoques", type=entier_positif, default=2)
    train.add_argument("--max-tokens", type=entier_positif, default=1024)
    train.add_argument("--graine", type=int, default=2026)
    evaluation.add_argument("--adaptateur", type=Path, required=True)
    evaluation.add_argument("--max-nouveaux-tokens", type=entier_positif, default=192)
    args = parser.parse_args()

    try:
        grille = lire_grille(args.grille)
        fiches = lire_corpus(args.corpus, avec_cibles=args.commande == "entrainer")
        if args.commande == "entrainer":
            entrainer(args, fiches, grille)
        else:
            evaluer(args, fiches, grille)
    except ImportError as erreur:
        parser.exit(1, f"Installe les dépendances de requirements.txt. Détail. {erreur}\n")
    except (OSError, ValueError, RuntimeError) as erreur:
        parser.exit(1, f"Erreur. {erreur}\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
