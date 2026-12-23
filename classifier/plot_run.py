r"""Draw the training graph of a finished fine-tuning run again (loss, validation accuracy and, for an
--unknown run, the held-out speed limit 40/90 panel) and save it where you want, e.g. in report/figures.

    python -m classifier.plot_run --run classifier\runs\ft_unknown --figure report\figures\m1_unknown_training.png
    python -m classifier.plot_run --run classifier\runs\ft_unknown --figure ... --unknown-before 0.62

Reads classifier/runs/<name>/metrics.json. Runs made with the newest finetune.py store the value before
fine-tuning (epoch 0) in metrics.json; for an older run you can give it with --unknown-before (a share,
0 to 1, printed in the training log as "before fine-tuning: held-out 40/90 ...").
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from classifier.finetune import plot_sources


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run folder with metrics.json, e.g. classifier/runs/ft_unknown")
    p.add_argument("--figure", type=Path, required=True, help="PNG to write")
    p.add_argument("--unknown-before", type=float, default=None, help="share of held-out 40/90 with confidence >= 0.50 before fine-tuning")
    a = p.parse_args()
    m = json.loads((a.run / "metrics.json").read_text())
    start = None
    if m.get("unknown_before"):
        start = tuple(m["unknown_before"])
    elif a.unknown_before is not None:
        start = (a.unknown_before, 0.0)
    a.figure.parent.mkdir(parents=True, exist_ok=True)
    cfg = m["config"]
    plot_sources(m["history"], {"acc": m["before"], "loss": m["before_loss"]}, m["best_epoch"], a.figure,
                 f"{m['name']} (fine-tune, Adam lr {cfg['lr']})", start)
    print("wrote", a.figure)


if __name__ == "__main__":
    main()
