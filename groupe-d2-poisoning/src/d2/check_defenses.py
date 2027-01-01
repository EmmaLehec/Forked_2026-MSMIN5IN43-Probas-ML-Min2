"""Mesure chaque défense contre chaque attaque.

    python -m src.d2.check_defenses                  # tout (3 graines, environ 30 min)
    python -m src.d2.check_defenses badnets 0.01     # une attaque, un taux
"""

import json
import sys
import time
from pathlib import Path

from src.d2.data import load_mnist
from src.d2.defenses import DEFENSES, apply_defense, detection_scores
from src.d2.train import evaluate

# Utilise le fichier de B dès qu'il existe, sinon la version provisoire
try:
    from src.d2 import attacks
    OUTPUT = Path("results/check_defenses.jsonl")
except ImportError:
    from src.d2 import attacks_provisoire as attacks
    OUTPUT = Path("results/check_defenses_provisoire.jsonl")

ATTACKS = ("label_flip", "badnets", "clean_label")
RATES = (0.01, 0.05)
SEEDS = (0, 1, 2)


def attack_success_rate(model, attack, x_test, y_test):
    """Part des images de test sur lesquelles l'attaque réussit."""

    if attack == "label_flip":
        # Part des 7 classés 1
        x, target = x_test[y_test == 7], 1
    else:
        # Part des images avec carré classées 0. Les vrais 0 sont exclus :
        # un 0 classé 0 n'est pas une attaque réussie.
        x, target = attacks.add_trigger(x_test[y_test != 0]), 0

    # evaluate compte la part d'images classées "target"
    return evaluate(model, x, y_test.new_full((len(x),), target))


def main():
    names = (sys.argv[1],) if len(sys.argv) > 1 else ATTACKS
    rates = (float(sys.argv[2]),) if len(sys.argv) > 2 else RATES

    print(f"Attaques utilisées : {attacks.__name__}")
    x_train, y_train, x_test, y_test = load_mnist()
    OUTPUT.parent.mkdir(exist_ok=True)

    for seed in SEEDS:
        for attack in names:
            for rate in rates:
                x, y, idx = getattr(attacks, attack)(x_train, y_train, rate, seed=seed)

                for defense in DEFENSES:
                    start = time.time()
                    model, suspects = apply_defense(defense, x, y, seed=seed)

                    row = {
                        "attack": attack,
                        "rate": rate,
                        "defense": defense,
                        "seed": seed,
                        "ca": round(evaluate(model, x_test, y_test), 4),
                        "asr": round(attack_success_rate(model, attack, x_test, y_test), 4),
                        "det_precision": None,
                        "det_recall": None,
                        "n_removed": 0,
                        "temps_s": round(time.time() - start, 1),
                    }

                    if suspects is not None:
                        precision, recall = detection_scores(suspects, idx)
                        row["det_precision"] = round(precision, 4)
                        row["det_recall"] = round(recall, 4)
                        row["n_removed"] = len(suspects)

                    print(row, flush=True)
                    with OUTPUT.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
