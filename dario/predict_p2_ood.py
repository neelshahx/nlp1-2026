"""Score the P2 final models on the robustness test sets (shell; runs on Snellius, where the checkpoints live).

    python dario/predict_p2_ood.py                       # all SYSTEMS on mnli-fiction and mnli-telephone
    python dario/predict_p2_ood.py --testsets mnli-fiction --systems glove-gru

Writes results/<id>/final/predictions/seed-S-<testset>.csv via nli.experiment.predict_final, next to the dev/test
files run_final wrote, so dario.robustness.read_p2_final reads them the same way. snli-dev needs no run: its items
are already in the stored dev predictions. A test set that already has predictions is skipped.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nli.experiment import experiment_id, predict_final  # noqa: E402

SYSTEMS = {
    "bert-match": "snli-bert-bowman-combiner=matching-0c24c9b3",
    "glove-gru": "snli-glove-bowman-gru-freeze_embeddings=False-dc7ea50d",
    "glove-max": "snli-glove-bowman-max-freeze_embeddings=False-b6d749c2",
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testsets", nargs="+", default=["mnli-fiction", "mnli-telephone"])
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    ap.add_argument("--sets-dir", type=Path, default=Path("dario/robustness_sets"))
    args = ap.parse_args(argv)

    for name in args.systems:
        eid = SYSTEMS[name]
        final = Path("results") / eid / "final"
        config = json.loads((final / "config.json").read_text())
        config.pop("final_splits", None)  # bookkeeping added by run_final; not part of the experiment's identity
        if experiment_id(config) != eid:
            raise ValueError(f"{name}: config hashes to {experiment_id(config)}, not {eid}; wrong checkpoints")
        for testset in args.testsets:
            if (final / "predictions" / f"seed-{config['model_seeds'][0]}-{testset}.csv").exists():
                print(f"{name} / {testset}: already scored, skipped", flush=True)
                continue
            target = pd.read_csv(args.sets_dir / f"{testset}.csv")
            frames = predict_final(config, target, testset)
            accs = [float((f[[c for c in f if c.startswith("p_")]].to_numpy().argmax(1) == f["label"]).mean())
                    for f in frames]
            print(f"{name} / {testset}: accuracy per seed {[round(a, 3) for a in accs]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
