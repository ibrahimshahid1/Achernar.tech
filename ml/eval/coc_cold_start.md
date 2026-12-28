# IBR-111 cloud-report cold start

## Results

Removing history before inference caused the existing policy to report
on **10 of 75 provably high-obstruction calls across 8 of 25 exposures**.
All 10 reports were certainly bad under the historical obstruction
cutoff. The registered policy withheld all 75. Two high-obstruction
exposures received a number from two of their three model seeds during
cold start. Neither of the tested cold-start warning cutoffs released a
number from all three seeds on a high-obstruction exposure.

| Policy | Calls released | Images released | High-obstruction calls released | Possible bad reports | Net bad reports versus registered |
|---|---:|---:|---:|---:|---:|
| Registered | 653 | 303 | 0 | 10–468 | 0 |
| Cold with existing warnings | 679 | 328 | 10 | 20–496 | −42 to +66 |
| Cold with frozen appearance cutoff | 674 | 324 | 10 | 20–491 | −43 to +62 |
| Hold every number while history is missing | 0 | 0 | 0 | 0 | −468 to −10 |

The existing cold policy added 55 releases and withdrew 29. Between
11 and 55 of the added releases were bad, and between 1 and 27 of the
withdrawals were bad. Among calls released by both policies, changed
cloud estimates could turn 0–13 calls bad and turn 0–28 bad calls
good. The net interval uses one shared truth per exposure and
incorporates those changes. The frozen appearance cutoff withdrew an
additional five estimates relative to the existing cold policy and
left the ten high-obstruction releases in place.

The ten high-obstruction releases split between eight calls on six
originally verified pairs and two calls on the two high-obstruction
exposures originally held as suspected repeats. Cold start reproduced
all 557 existing-policy releases in the other history-rejection
strata and all three releases on already-missing histories. The
registered policy had 185 certainly good reports. Holding every
number also removes those reports.

## One estimate per exposure

Apply the pre-existing median rule to the allowed estimates on each
image. Count each exposure once. Require one, two or all three seeds to
permit a report. Each retained median includes all permitted votes.
The main comparison allows any spread. The 25 and 10 percentage point
spread controls were specified before measuring these subgroups.
The cold-start experiment and follow-up use the same development data.

| History | Required votes | Reports | Definite high | Certainly bad | Certainly good | Unknown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Registered | 1 | 303 | 0 | 8 | 76 | 219 |
| Registered | 2 | 202 | 0 | 2 | 58 | 142 |
| Registered | 3 | 148 | 0 | 0 | 50 | 98 |
| Removed | 1 | 328 | 8 | 16 | 75 | 237 |
| Removed | 2 | 207 | 2 | 4 | 58 | 145 |
| Removed | 3 | 144 | 0 | 0 | 49 | 95 |

With no history, requiring all three models to report avoids all 16
certain errors while dropping 26 certainly good reports and 142 unknowns.
A 10-point spread limit alone retains all eight high-obstruction misses.
The models share data, geometry and architecture. Unanimity alone cannot
establish accuracy on the 95 unresolved images.

With this three-vote requirement, removing history adds three reports
and withdraws seven. Allowing the cloud numbers on shared releases to
change, the difference is −15 to +3 bad reports or −7 to +11 good reports.
Only 18 exposures from 12 episodes can affect the former difference.
These finite-grid bounds enforce a common truth for each image.

```sh
base=/scratch/achernar_ml_runs/achernar-coc-runs
run=$(python3 -m ml.run_storage coc ibr111-votes-$(date -u +%Y%m%dT%H%M%SZ))
python -m ml.eval.coc_cold_quorum \
  --rows "$base/ibr111-cold-start-20261228T223115Z/final/rows.json" \
  --design "$base/ibr111-quorum-20261228T223928Z/design.txt" \
  --out "$run/quorum.json"
```

## Method

The replay evaluates the 645 fit exposures on the frozen E8 folds and
three model seeds. The registered comparison reproduces the archived
guard with margin, repeat, RGB and history-availability warnings. It
recomputes each historical release decision from the protected camera
trace and the frozen warning models, then checks the exact admitted
call set against IBR-104.

The cold-start pass loads only current RGB and its original camera
footprint. It evaluates the frozen RGB model and matched current-only
head in the 16-frame batch shape of the registered replay. History
status, present-image appearance, uncertainty and review decisions are
recomputed from current inputs. The previous image and predecessor link
are absent before inference. The current-only head uses its same-image
placeholder with a zero age. No temporal head is instantiated. The
audit checks the original native obstruction decisions, whole-camera
obstruction and RGB warning features, and matched current-only output
against the protected replay.

The cold existing policy applies the archived mixed-route cutoff to its
current appearance score. A second cold policy substitutes the already
frozen appearance cutoff while preserving the RGB and history-eligibility
warnings. The missing-history hold policy withholds all candidate
numerical reports. It retains the other abstention reasons for audit.

For the historical bad-report definition, an exposure is bad above
30% obstruction or when the released cloud estimate is more than 25
percentage points from the true cloud fraction. The bound engine uses
every feasible integer completion of the missing labels. One completion
is shared by both policies and all model seeds on an image. It measures
bad reports gained or lost on added, withdrawn and jointly released calls
and independently bounds their net difference. Strata use the original
history reason for each image so that originally verified pairs,
suspected repeats, already-missing exposures and other failed
registration cases can be compared without using history in cold
prediction.

## Replay

On node01 with the frozen COC environments and SSD archives:

```bash
run=/scratch/achernar_ml_runs/achernar-coc-runs/ibr111-cold-start-20261228T223115Z
cd "$run"
sha256sum --quiet -c source.sha256
sbatch --partition=cpu --nodelist=node01 --cpus-per-task=2 --mem=4G --time=00:20:00 \
  --wrap='set -e; if [ ! -f fit-only.json ]; then PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" /scratch/achernar-ibr78/train-env/bin/python -B fit_only.py; fi; COLD_DATA_ROOT="$PWD/fit-assets" COLD_MODELS_ROOT="$PWD/cv-controls" bash ./replay.sh fit-only-replay; diff -rq final fit-only-replay'
```

The fit-only input preparation copies just the 645 fit images and masks
and 15 outer CV model checkpoints and current-head bundles. It retains
the original data index and pinned area and risk receipts for
verification. Neither inference run accepts a predecessor bundle.
The independent replay using only the fitting data reproduced both
`rows.json` and `summary.json` byte for byte (node01 job 5004).

The archived policy replay independently checks the completed inference
outputs against frozen present-image features, area proofs and the
registered camera decisions. It re-applies every operational guard and
reproduces the sharp bounds.

```bash
cd "$run"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" \
  /scratch/achernar-ibr78/train-env/bin/python -B verify_policy.py
```

`summary.json` contains the exact protected receipt hashes, per-stratum
outcomes and sharp bounds. `rows.json` carries per-call releases,
warning reasons and camera statistics.
