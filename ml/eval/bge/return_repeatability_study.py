"""Preregistered seating repeatability replay of the controlled two-sided study."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

from . import return_repeatability as study

fine = study.fine
IO = fine.IO
ARCHIVE_DIGESTS = {
    "protocol.json": "21fe3817030212ab1bd86c44ec7f38a98b48b081ce1b30c899a26b2c096f9e01",
    "summary.json": "a644d887eb4f4b78be0a694704dc87089aa4d6c599f44076a20ae9e138b2ddb0",
    "visits.jsonl": "41255901f92c282c1d7f53b8f1fd949fbd0b17a307f445d793c24195ffbbb5e6",
}


def definition():
    modules = (Path(__file__), Path(study.__file__), Path(fine.__file__), Path(fine.tolerance.__file__))
    return {
        "dev_only": True,
        "runtime_eligible": False,
        "strict_archive": fine.tolerance.STRICT_DATA,
        "controlled_archive": ARCHIVE_DIGESTS,
        "sources": {p.name: IO.sha(p) for p in modules},
        "cap": study.CAP,
        "metric": study.METRIC,
        "probe_biases": study.PROBE_BIASES,
        "bias_envelopes": study.BIAS_ENVELOPES,
        "seat_changes": study.SEAT_CHANGES,
        "tested_radii": study.SEAT_RADII,
        "intervention": "Apply the signed change only after the final reseating of the two probe arms. "
        "Preserve their separate archived arrival epochs, decisions and paths.",
        "envelope": "Require each start to pass every pair in the complete product of the probe-bias envelope "
        "and the integer seat changes through the stated radius. Count paired gains and losses.",
        "advantage": "Strictly positive paired net gains within the same visit-wise envelope.",
    }


def register(path):
    with path.open("x") as stream:
        json.dump(definition(), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _key(row):
    return row["seed"], row["field"], row["offset"]


def _approach(prefix, target, commands):
    """Reconstruct the archived probes and spend their time without new detections."""
    stations = tuple(target + offset for offset in fine.fine.PROBES)
    if tuple(commands[-len(stations) :]) != stations:
        raise ValueError("Unexpected archived probe commands")
    h = prefix.fork()
    for command in commands[: -len(stations)]:
        h.move(command)
    for command in stations:
        h.move(command)
        if h.applied != command or h.direction != 1:
            raise ValueError("Archived probe flank was not loaded")
        for repeat in range(fine.fine.REPEATS):
            h.frames.append(h.exposure("local", repeat))
    if len(h.frames) > study.CAP:
        raise ValueError("Archived probe exceeds the registered exposure cap")
    return h


def replay(row, archived):
    prefix, direct = fine.restore(row)
    requested = row[fine.bank.CANDIDATE]["target"]
    eligibility = fine.fine.preflight(prefix.path, requested, len(prefix.frames), study.CAP)
    if (requested, eligibility, fine.movement(direct)) != (
        archived["target"],
        archived["eligibility"][str(study.CAP)],
        archived["direct"],
    ):
        raise ValueError("The frozen direct trajectory or probe eligibility changed")
    if (requested is None) != (not archived["trials"]):
        raise ValueError("The frozen refusal or available bias trials changed")
    if requested is not None and archived["trials"].keys() != {str(bias) for bias in study.PROBE_BIASES}:
        raise ValueError("Incomplete probe bias inventory")
    if archived["blank"] and requested is not None:
        raise ValueError("Unexpected archived blank acceptance")
    probed = eligibility == "probe"
    result = {
        "seed": row["seed"],
        "field": row["field"],
        "offset": row["offset"],
        "blank": archived["blank"],
        "eligibility": eligibility,
        "probed": probed,
        "trials": {},
    }
    for bias in study.PROBE_BIASES:
        key = str(bias)
        trial = archived["trials"].get(key)
        zero = None if requested is None else fine.score(row, direct.ms, fine.effective(requested, bias))
        if zero != (trial["baseline"] if trial else None):
            raise ValueError("The frozen direct grade changed")
        case = {"direct": zero}
        result["trials"][key] = case
        if not probed:
            continue
        correction = trial["decisions"][study.METRIC]["steps"]
        commands = {study.METRIC: requested + correction, "unadjusted": requested}
        sweep = _approach(prefix, requested, trial["path"])
        motions = {arm: fine.movement(fine.loaded(sweep, target)) for arm, target in commands.items()}
        case.update(decision=trial["decisions"][study.METRIC], motions=motions, returns={})
        for arm in study.ARMS:
            if motions[arm] != trial["grades"][arm]["motion"]:
                raise ValueError("The frozen return motion changed")
        for change in study.SEAT_CHANGES:
            grades = {arm: study.grade_return(row, motions[arm], bias, change) for arm in study.ARMS}
            if change == 0 and any(
                grades[arm] != trial["grades"][arm]["returns"]["stable"]["delivery"] for arm in study.ARMS
            ):
                raise ValueError("Zero discrepancy did not reproduce the archived stable grades")
            case["returns"][str(change)] = grades
    return result


def _verify_zero(summary, archived_summary):
    old = archived_summary["arms"][str(study.CAP)][study.METRIC]["stable"]["all_sampled"]
    for magnitude, envelope in summary.items():
        zero = envelope["by_radius"][0]["robust_by_visit"]
        expected = old[str(magnitude)]
        direct = {key: expected[key] for key in ("n", "baseline", "passed", "gains", "losses")}
        if zero["baseline"] != direct or zero["unadjusted"] != expected["vs_no_update"]:
            raise ValueError("Zero discrepancy did not reproduce the archived paired envelopes")


def run(strict, controlled, registered, output):
    declaration = IO.load(registered)
    if declaration != json.loads(json.dumps(definition())):
        raise ValueError("The registered source or experimental design changed")
    if {name: IO.sha(controlled / name) for name in ARCHIVE_DIGESTS} != ARCHIVE_DIGESTS:
        raise ValueError("Unexpected controlled two-sided archive")
    frozen = fine.read(strict)
    old = [json.loads(line) for line in (controlled / "visits.jsonl").read_text().splitlines()]
    indexed = {_key(row): row for row in old}
    if len(old) != len(frozen) or indexed.keys() != {_key(row) for row in frozen}:
        raise ValueError("The frozen scan and controlled return inventories differ")
    output.mkdir()
    IO.dump(output / "protocol.json", declaration)
    rows = []
    data = output / "visits.jsonl"
    with data.open("x") as stream:
        for index, row in enumerate(frozen, 1):
            result = replay(row, indexed[_key(row)])
            rows.append(result)
            print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False), file=stream)
            if index % 24 == 0:
                print(index, "starts rescored", flush=True)
    summary = study.envelopes([row for row in rows if not row["blank"]])
    _verify_zero(summary, IO.load(controlled / "summary.json"))
    IO.dump(
        output / "summary.json",
        {
            "starts": len(rows),
            "probed": sum(row["probed"] for row in rows),
            "zero_discrepancy_verified": True,
            "visits_sha256": IO.sha(data),
            "envelopes": summary,
        },
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for name, inputs, function in (
        ("register", ("path",), register),
        ("run", ("strict", "controlled", "registered", "output"), run),
    ):
        phase = phases.add_parser(name)
        for item in inputs:
            phase.add_argument(item, type=Path)
        phase.set_defaults(function=function)
    options = vars(parser.parse_args())
    options.pop("phase")
    options.pop("function")(**options)
