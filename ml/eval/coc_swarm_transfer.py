"""Post-review, exploratory checks on the same concealed development regions.

No correction is made to any drawing. Compare against two simple ways to
extend displayed survey labels without seeing a photograph, and against
the two earlier blind protocols on the same 50 exposures.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml.eval import (
    coc_anchored_inputs as source,
    coc_campaign as c,
    coc_review_bundle as bundle,
    coc_review_spatial as spatial,
    coc_swarm as swarm,
    coc_swarm_score as score,
)


NOTE = "f9174ec7f218e03ba9dd16016b6e62d05b7e499dea92ccf2759e828087fd5c05"
RECHECK = ("supported", "complete")


def corroborate(proposal, nearest, truth, control, allowed):
    """Use proximity only to veto, never to add or change a class."""
    c.require(proposal.shape == nearest.shape == truth.shape == control.shape == allowed.shape
              and control.dtype == allowed.dtype == bool and not np.any(control & allowed)
              and np.all(truth[control] < 3) and np.all(truth[allowed] == c.UNKNOWN),
              "Control and open cells must be disjoint")
    common = (nearest < 3) & (proposal < 3)
    both = common & (nearest == proposal)
    differ = common & ~both
    conflict = differ & control
    n, m = int(conflict.sum()), int((allowed & differ).sum())
    x = int(np.count_nonzero(conflict & (proposal == truth)))
    y = int(np.count_nonzero(conflict & (nearest == truth)))
    return np.where(both, proposal, c.UNKNOWN), dict(
        control_conflicts=n, open_conflicts=m, reviewer_correct=x, nearest_correct=y,
        neither_correct=n-x-y, no_anchor_open=int(np.sum((nearest == c.UNKNOWN) & allowed & (proposal < 3))))


def conditional(detail, studies, selected):
    """Recalculate the original rules for the separately challenged suggestions."""
    groups = {ident: row["episode"] for ident, row in detail.items()}
    for ident, outcome in detail.items():
        c.require(ident in studies["original"]["parts"], "Outside the original review")
        for k in RECHECK:
            added = outcome["rechecked"][k]
            c.require(all(0 <= v <= available for v, available in
                          zip(added, selected[ident]["proposals"][k], strict=True)), "Cannot add labels")
    result = {}
    for k in RECHECK:
        added = {ident: r["rechecked"][k] for ident, r in detail.items() if sum(r["rechecked"][k])}
        result[k] = dict(images=len(added), pixels=sum(sum(v) for v in added.values()),
                         comparisons={arm: score.sensitivity(study, added, groups, True)
                                      for arm, study in studies.items()})
    return result


def simple_rules(displayed):
    """Both inputs and predictions use the original 512-pixel grid."""
    from scipy.ndimage import distance_transform_edt

    c.require(displayed.dtype == np.uint8 and displayed.ndim == 2
              and np.isin(displayed, (0, 1, 2, c.UNKNOWN)).all(), "Invalid reference")
    missing = displayed == c.UNKNOWN
    if missing.all():
        return displayed.copy(), displayed.copy(), np.full(displayed.shape, np.inf)
    distance, owners = distance_transform_edt(missing, return_indices=True)
    # Break ties for plurality by class order. Interpolation uses SciPy's
    # deterministic nearest-neighbor convention in the event of a distance tie.
    plurality = np.bincount(displayed[~missing], minlength=3).argmax()
    return np.full_like(displayed, plurality), displayed[tuple(owners)], distance


def fractions(counts):
    a, b, d = counts
    return {"cloud": b/(a+b) if a+b else None, "obstruction": d/(a+b+d) if a+b+d else None}


def fraction_effect(exposed, table):
    """What does filling part of a known area do to two image statistics?

    Use displayed + concealed pixels as the target support. Leave the
    buffer out. At an abstention the statistic only uses labeled pixels.
    This diagnostic is conditional on the published area, not an
    estimate of unobserved full-camera performance.
    """
    actual = fractions(exposed + table.sum(1))
    guessed = fractions(exposed + table[:, :3].sum(0))
    original = fractions(exposed)
    result = {}
    for k, baseline in original.items():
        if baseline is None or not table.sum():
            continue
        target = actual[k]
        result[k] = dict(no_fill=100*(baseline-target), update=100*(guessed[k]-target))
    return result


def spatial_bins(distance, domain):
    # The concealed test starts at least 17 pixels from a displayed label.
    values = distance[domain]
    return np.histogram(values, bins=[0, 17, 64, 128, np.inf])[0].tolist()


def summarize_pairs(series):
    """Compare absolute error within each episode, then average episodes."""
    by_date = defaultdict(list)
    for episode, pair in series:
        by_date[episode].append([pair["no_fill"], pair["update"]])
    if not by_date:
        return None
    base, new = np.array([np.mean(np.abs(v), axis=0) for v in by_date.values()]).T
    change = new-base
    leave_one = (change.sum()-change)/(len(change)-1) if len(change) > 1 else None
    return dict(images=len(series), episodes=len(by_date), before_pp=float(base.mean()),
                after_pp=float(new.mean()), delta_pp=float(change.mean()),
                episodes_better=int(np.sum(change < -1.e-9)), episodes_worse=int(np.sum(change > 1.e-9)),
                leave_one_out_delta_pp=([float(leave_one.min()), float(leave_one.max())]
                                       if leave_one is not None else None))


def describe(rows, fields):
    keys = ("cloud", "obstruction")
    result = {}
    for field in fields:
        sample = [r for r in rows if field in r["matrix"]]
        tables = [(r["episode"], r["matrix"][field]) for r in sample]
        cm = score.score_table(tables)
        errors = [1-t["accuracy"] for _, m in tables if (t := c.scores(np.asarray(m)))["accuracy"] is not None]
        result[field] = dict(
            scores=cm,
            images_over_5pct_errors=sum(x > .0500000001 for x in errors),
            images_over_10pct_errors=sum(x > .1000000001 for x in errors),
            median_error=float(np.median(errors)) if errors else None,
            p90_error=float(np.percentile(errors, 90)) if errors else None,
            fractions={k: summarize_pairs([(r["episode"], r["fractions"][field][k]) for r in sample
                                           if k in r["fractions"][field]]) for k in keys},
        )
    summaries = {k: {f: sum(r["conflicts"][k][f] for r in rows) for f in rows[0]["conflicts"][k]}
                 for k in RECHECK} if rows else {}
    return dict(images=len(rows), tests=result, conflicts=summaries,
                distance={k: np.asarray([r[k] for r in rows], np.int64).reshape(-1, 4).sum(0).tolist() for k in ("hidden", "open")})


def run(audit, history, previous, packet, study, sha256, output, runs, policy):
    swarm.checked(packet.parent / 'corroboration.txt', NOTE)
    frozen = c.load_json(swarm.checked(study / "summary.json", sha256))
    packet_rows = c.load_json(swarm.checked(study / "records.json", frozen["records"]))
    count = len(packet_rows)
    sealed = packet.parent / f"sealed-{count}.json"
    reviews = swarm.reopen(packet, sealed, frozen["sealed"])
    first_items, _ = c.queue(audit / "viewer", audit / "priority.csv", 50)
    _, single, original_id = bundle.annotations(previous, first_items, audit / "viewer", spatial.FIRST)
    _, pair, paired_id = bundle.annotations(previous / "temporal", first_items, audit / "viewer", spatial.SECOND)
    detail = {}
    for n, item, row, _, _, _, truth, active, allowed, hidden, fit in source.references(audit, history):
        if n not in reviews:
            continue
        ident = item["id"]
        reference = np.where(fit, truth, c.UNKNOWN)
        plurality, nearest, distance = simple_rules(reference)
        visible = np.array(score.counts(active, reference))
        control = hidden & (truth < 3)
        c.require(not np.any(control & (reference < 3))
                  and np.all(distance[control] >= spatial.GAP+1), "Exposed control labels")
        layers = swarm.layers(reviews[n])
        fields = {k: layers[k] for k in ("complete", "supported", "strict", "majority")}
        checked_open, disputes = {}, {}
        for k in RECHECK:
            smaller, disputes[k] = corroborate(layers[k], nearest, truth, control, allowed)
            fields["matched_" + k] = smaller
            checked_open[k] = score.counts(allowed, smaller)
        if ident in single:
            fields.update(old_single=single[ident]["majority"], old_pair=pair[ident]["majority"])
        if visible.sum():
            fields.update(plurality=plurality, nearest=nearest)
        tables = {k: c.agreement(truth, v, control) for k, v in fields.items()}
        checked = packet_rows[ident]
        c.require(all(tables[k].tolist() == checked["hidden"][k] for k in ("complete", "majority", "supported", "strict")),
                  "Concealed pixel check changed")
        detail[ident] = dict(
            rank=int(row["rank"]), episode=row["episode"], anchors=visible.tolist(),
            hidden=spatial_bins(distance, control), open=spatial_bins(distance, allowed),
            conflicts=disputes, rechecked=checked_open,
            matrix={k: m.tolist() for k, m in tables.items()},
            fractions={k: fraction_effect(visible, m) for k, m in tables.items()},
        )
    c.require(len(detail) == count == len(reviews), "Incomplete transfer controls")
    all_items, order = c.queue(audit / "viewer", audit / "priority.csv", 248)
    studies, _, _, _ = score.policies(runs, policy, all_items, order)
    ranges = conditional(detail, studies, packet_rows)
    common = ("complete", "majority", "supported", "strict", "plurality", "nearest",
              "matched_complete", "matched_supported")
    matched = [r for r in detail.values() if sum(r["anchors"]) and sum(r["hidden"])]
    result = dict(all=describe(matched, common))
    pilot = [r for r in matched if r["rank"] <= 50]
    pilots = {r["episode"] for r in detail.values() if r["rank"] <= 50}
    result["pilot"] = describe(pilot, (*common, "old_single", "old_pair"))
    result["example"] = describe([r for r in pilot if r["rank"] in (5, 6)], (*common, "old_pair"))
    if count > 50:
        result["additional"] = describe([r for r in matched if r["rank"] > 50], common)
        result["other_episodes"] = describe([r for r in matched if r["episode"] not in pilots], common)
    output.mkdir(exist_ok=False)
    c.save(output / "frames.json", detail)
    c.save(output / "transfer.json", dict(
        **swarm.FLAGS, schema="public-sky-transfer-v1", exploratory=True, study=sha256,
        original=original_id, prior=paired_id, frames=c.digest((output / "frames.json").read_bytes()),
        source=c.digest(Path(__file__).read_bytes()), distance_breaks=[17, 64, 128], groups=result,
        plan=NOTE, corroboration=ranges))
    print(c.digest((output / "transfer.json").read_bytes()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("audit", "history", "previous", "packet", "study", "output", "runs", "policy"):
        cli.add_argument("--"+field, type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    run(**vars(cli.parse_args()))
