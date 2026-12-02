"""Continual classification metrics computed from per-class prediction counts.

Values are fractions. Forgetting is a signed difference between a group's
best preceding accuracy and its final accuracy, averaged over historical
session groups. Improvements can therefore produce negative forgetting.
"""
import argparse
import csv
import json
from pathlib import Path


def session_metrics(correct, total, groups):
    correct, total = list(correct), list(total)
    expected = [label for group in groups for label in group]
    if sorted(expected) != list(range(len(total))) or len(correct) != len(total):
        raise ValueError("Counts must cover exactly the seen classes")
    if any(n <= 0 or c < 0 or c > n for c, n in zip(correct, total)):
        raise ValueError("Every class needs positive test counts and valid correct counts")

    def accuracy(labels):
        return sum(correct[k] for k in labels) / sum(total[k] for k in labels)

    return dict(
        Acc=accuracy(expected),
        BAcc=sum(c / n for c, n in zip(correct, total)) / len(total),
        A_base=accuracy(groups[0]),
        A_inc=accuracy(expected[len(groups[0]):]) if len(groups) > 1 else None,
        groups=[accuracy(group) for group in groups],
    )


def sequence_metrics(history):
    if not history or any(len(row["groups"]) != t + 1 for t, row in enumerate(history)):
        raise ValueError("A complete session history starting at session zero is required")
    final = history[-1]
    drops = [
        max(row["groups"][i] for row in history[i:-1]) - final["groups"][i]
        for i in range(len(history) - 1)
    ]
    return dict(
        final,
        session_Acc=[row["Acc"] for row in history],
        mAcc=sum(row["Acc"] for row in history) / len(history),
        F=sum(drops) / len(drops) if drops else None,
    )


def from_counts(protocol, rows):
    groups = protocol["sessions"]
    counts = [{} for _ in groups]
    for row in rows:
        t, label, correct, total = (
            int(row[k]) for k in ("session", "class_id", "correct", "total")
        )
        if not 0 <= t < len(groups) or label in counts[t]:
            raise ValueError("Invalid session or duplicate class counts")
        counts[t][label] = correct, total
    history, seen = [], []
    for t, table in enumerate(counts):
        seen.extend(groups[t])
        if set(table) != set(seen):
            raise ValueError("Missing or unexpected classes in session %d" % t)
        history.append(session_metrics(
            [table[k][0] for k in range(len(seen))],
            [table[k][1] for k in range(len(seen))],
            groups[:t + 1],
        ))
    return sequence_metrics(history)


def percentages(metrics):
    return {
        key: ([100 * v for v in value] if isinstance(value, list) else 100 * value)
        if value is not None else None
        for key, value in metrics.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--counts", type=Path, required=True)
    args = parser.parse_args()
    config = Path(__file__).resolve().parents[1] / "configs" / (args.protocol + ".json")
    with config.open() as stream:
        spec = json.load(stream)
    with args.counts.open(newline="") as stream:
        result = from_counts(spec, csv.DictReader(stream))
    print(json.dumps(percentages(result), indent=2))


if __name__ == "__main__":
    main()
