"""Run the five main VTDA protocols sequentially and collect their metrics."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

PROTOCOLS = ("S2S", "S2R-Indoor", "S2R-Outdoor", "Ext-S", "Ext-R")
ROOT = Path(__file__).resolve().parent


def run(command, log):
    print("Running", " ".join(command), flush=True)
    with log.open("w") as stream:
        subprocess.run(command, cwd=str(ROOT), stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("evaluate", "train"), default="evaluate")
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    parser.add_argument("--filp-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--base", type=Path)
    start.add_argument("--reader", type=Path)
    parser.add_argument("--depth-weights", type=Path)
    parser.add_argument("--point-weights", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if len(set(args.protocols)) != len(args.protocols):
        parser.error("Each protocol can appear only once")
    if args.mode == "train" and not (args.base or args.reader):
        parser.error("Training requires --base or --reader")
    if args.mode == "evaluate" and (args.base or args.reader):
        parser.error("Use --weights for evaluation checkpoints")
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    resources = ["--filp-root", str(args.filp_root.resolve()),
                 "--data-root", str(args.data_root.resolve()), "--workers", str(args.workers)]
    for name in ("depth_weights", "point_weights"):
        value = getattr(args, name)
        if value:
            resources.extend(["--" + name.replace("_", "-"), str(value.resolve())])
    status = dict(arguments={k: str(v) if isinstance(v, Path) else v
                             for k, v in vars(args).items()}, completed=[], current=None)
    columns = ["Protocol", "Acc_final", "mAcc", "BAcc", "F", "A_base", "A_inc"]
    rows = []
    try:
        for name in args.protocols:
            status["current"] = name
            (args.output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
            dest = args.output / name
            dest.mkdir()
            if args.mode == "train":
                start_name = "base" if args.base else "reader"
                initial = getattr(args, start_name).resolve()
                command = [sys.executable, "-u", "-m", "vtda.train", "--protocol", name,
                           "--" + start_name, str(initial), "--output", str(dest / "checkpoints")]
                run(command + resources, dest / "train.log")
                checkpoints = sorted((dest / "checkpoints").glob("session_*.pt"))
                weights = checkpoints[-1]
            else:
                weights = args.weights.resolve() / (name + ".pt")
            run([sys.executable, "-u", "-m", "vtda.evaluate", "--weights", str(weights),
                 "--output", str(dest / "evaluation")] + resources, dest / "evaluate.log")
            result = json.loads((dest / "evaluation/metrics.json").read_text())["summary"]
            row = dict(Protocol=name, Acc_final=result["Acc"],
                       **{key: result[key] for key in columns[2:]})
            rows.append(row)
            with (args.output / "summary.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            status["completed"].append(name)
            print(name, json.dumps(row), flush=True)
        status["current"] = None
        status["success"] = True
    except (Exception, KeyboardInterrupt) as error:
        status["success"] = False
        status["error"] = str(error)
        raise
    finally:
        (args.output / "status.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
