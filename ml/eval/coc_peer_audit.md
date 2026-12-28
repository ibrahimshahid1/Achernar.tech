# IBR-111 shared errors in the public sky review

The three first readers assigned the same class and disagreed with the
concealed survey label on **130,610 of 3,166,900 pixels (4.12%)** across 76 of
117 development episodes. The adjudicated complete draft still missed
129,888 of those pixels. Those shared misses account for **47.02% of all
276,228 errors** in the complete draft. Throughout this audit, an error is
disagreement with an archived survey label. The 248 exposures contain no
independent physical verification of those labels or of the unmarked sky.

## How the readers failed together

- Three readers chose the same class on 2,742,004 controls. The 4.76% error
  rate within that group fell to 2.31% (49,526 of 2,146,116) where all three
  also marked their choice confident. In another 2,217 cases all three
  were wrong and at least two chose different classes. The fourth reader fixed
  38,297 majority errors overall and introduced 21,397, for a net reduction
  of 16,900. Only 722 fixes came from the original shared errors.
- Given each first reader's assigned-class frequencies within the same
  frame and reference class, a product-of-marginals benchmark yields
  52,363 expected shared errors. The observed count is 2.49 times higher.
  This measures within-stratum co-location of errors. The readers saw
  the same images, survey anchors and instructions, so it cannot isolate
  the influence of any one input or imply communication between readers.
- Shared errors affected 7.87% of concealed cloud pixels, 2.28% of
  clear pixels and 1.50% of obstruction pixels. The largest confusions
  were cloud called clear (54,724), clear called obstruction (38,108) and
  cloud called obstruction (31,277).
- The shared-error rate was 7.05% within 16 pixels of the camera mask edge
  and 3.86% at least 48 pixels inside. The edge here is the archived
  geometry footprint. It includes changes across 13 footprint masks and
  measures image-grid distance. The rate rose with distance from displayed
  survey anchors, from 3.55% at 17–<64 pixels to 4.87% at 64–<128 and
  6.75% at 128 pixels or farther. Geometry, class, distance and scene mix
  can be confounded. Stratifying by survey class, the shared cloud error
  rose from 7.28% to 8.36% to 11.40% across the same distance bins.
  Cloud errors were also more common near the edge (12.44% within
  16 pixels, 7.36% at 48 pixels or farther). The other class rates
  do not show the same gradients.
- Class support matters. Where the eventual survey class was absent
  from the displayed anchors, the shared-error rate was 9.83%
  (4,833 of 49,163) versus 4.03% with an anchor of that class somewhere
  in view. This outcome-dependent comparison describes the controls.
  When the nearest displayed class opposed unanimous readers, it caught
  106,889 of their 130,610 shared errors. Another 23,721 remained among
  2,492,823 cells on which both sources agreed.
- Shared-error rates were 7.90% near a concealed label edge or unmarked
  neighbor and 3.40% where a full 7 × 7 neighborhood had the same
  concealed label. Those interiors still contained 90,413 shared errors.
  Pixel luma is a coarse cue. The controls contain just nine pixels below
  luma 32 and all frames have 90th-percentile camera luma at least 96.
  The stratification gives little information about dark-sky reliability.

The equal-episode mean shared-error rate was 3.96%. Resampling entire
episodes yielded descriptive 95% ranges of 2.97–5.39% for the pooled
rate and 2.78–5.28% for the equal-episode mean. Deleting any one episode
left 3.91–4.21%. The ten episodes with the most shared errors contained
48.85% of all such errors. Omitting all ten left a 2.41% shared-error
rate. These are sensitivity checks on the prioritized development
episodes.

## Source image comparisons

The montage for each case uses the exact current and earlier images
from the sealed input manifest. It shows the displayed anchors,
concealed controls, and the same shared-error cells colored by the
survey class and by the readers' class. Green is clear, blue is cloud
and orange is obstruction. The case filenames use priority ranks.
Reader packet filenames use a different anonymized number.

| Rank and episode | Shared errors on concealed controls | What the RGB pair and overlays show |
|---|---:|---|
| #23, 2019-08-15 | 2,353 / 20,752 | The bright source sits on the left. The broad survey obstruction polygon extends across the two right-hand reflections and the shared obstruction-to-clear errors (2,130) sit along its lower edge, away from the source. Another 223 cells in a low, faint surveyed cloud patch were called clear. The survey and readers disagree about the extent of degraded visibility outside the bright reflected spots. |
| #29, 2023-02-20 | 5,970 / 14,271 | The shared clear reading covers 5,011 cells on the darker inner side of a surveyed cloud region. Another 897 cloud cells just outside the bright source were called obstruction. All 2,809 concealed pixels of the survey obstruction core received the obstruction class. The earlier frame shows the cloud band and openings changing. Halo extent and cloud visibility are separate issues in this frame. |
| #168, 2024-02-24 | 7,029 / 18,914 | All shared errors are cloud called clear in a broad dim interior lobe. The current and earlier views have weak gradients and a few pointlike features there, with a pale veil overhead. The failure patch sits inside the rim fixtures. On concealed controls this frame had no three-way confident matches. |
| #36, 2022-02-08 | 6,103 / 22,701 | The bright disk lies in a nearly uniform gray field. The survey marks the disk as obstruction. Readers also called part of the adjoining halo obstruction where the survey marks cloud. All 6,103 shared errors are that halo confusion. |
| #197, 2019-08-01 | 5,379 / 20,575 | All shared misses are surveyed clear sky called obstruction in a crescent beside the bright core. The original views show widespread fine scatter and displaced colored spots. This case tests the boundary between a readable sky and optical scatter. |
| #73, 2020-09-24 | 5,320 / 22,343 | In both views a faint band follows the right and lower sky, distinct from the fixed rim. Most shared errors (5,311) are surveyed cloud called clear there and in a smaller interior patch. All 5,320 shared errors had three confident first readers. |

The six cases include #23, #29 and the five highest-count frames
after limiting case selection to one frame per episode. The photographs
support glare-boundary, weak-cloud and horizon-adjacent ambiguity as
distinct mechanisms. They leave the underlying cloud state unresolved
where the available pixels lose usable detail.

## Routing for an independent read

The table compares fixed post-review rules on the same concealed controls.
Retained error uses only the cells a rule classifies. The last column is
coverage measured over the 15,303,649 truly unmarked, eligible cells.

| Rule | Concealed labels retained | Error on retained controls | Eligible unmarked cells retained |
|---|---:|---:|---:|
| Complete adjudicated draft | 100.00% | 8.72% | 100.00% |
| Plurality of displayed survey labels | 100.00% | 15.73% | 100.00% |
| Nearest displayed survey class | 100.00% | 6.99% | 100.00% |
| Nearest displayed class with the same distance and edge margins | 57.38% | 2.84% | 50.34% |
| Three confident matching first readers | 67.77% | 2.31% | 51.64% |
| Sealed strict review | 63.88% | 1.58% | 44.84% |
| Complete draft agrees with nearest | 86.99% | 1.36% | 67.28% |
| Sealed supported review agrees with nearest | 65.31% | 0.34% | 40.72% |
| Strict review agrees with nearby anchor and passes the edge margin | 36.98% | 0.11% | 17.64% |

The last rule requires the sealed strict interior, a matching displayed
anchor within 64 native-grid pixels (strictly less than 64), and at least
16 pixels from the geometry edge. These exploratory thresholds use
observable inputs. The rule retained 1,171,089 concealed controls and
missed 1,295 across seven episodes. Its episode resampling interval is
0.023–0.230% error on retained cells. The corresponding abstention
rates are 51.16% of published clear, 76.36% of cloud and 80.76% of
obstruction controls. A high conditional score therefore comes with
substantial deferral, especially for obstruction. Its retained pixels
agree with the nearest-anchor baseline by construction.

An independent human reread could begin with the six inspected cases,
then sample whole development episodes across camera footprints,
including cases where readers and anchors agree. Select the sampling
and reporting rules before seeing those outcomes. Two independent
readers should first see original RGB and geometry without proposals,
model results, anchors or each other's marks. Let them mark moving
cloud, fixed structure, optical flare or occlusion, and uncertain
boundaries separately, including an indeterminate category where
the scene is obscured. Check fixed landmarks before using prior views.
Retain uncertainty where the core, halo or weak texture is unresolved.
Report class-specific coverage and error, plus episode-level agreement
and unscorable area. Use similarly sampled truly unmarked regions to
test whether the control set overstates reliability. The strata with
larger errors and candidate gate can prioritize a read, with the published
and human evidence preserved separately until independently resolved.

## Two fresh readers without anchors

In a follow-up, two Sol readers in separate sessions inspected the current
RGB alone. Each saw 32 neutral point markers per image, with an option to
abstain. Neither reader received the published masks, history, earlier
decisions or model estimates. The original study supplied six challenging
frames and six additional randomly drawn episodes. Another 18 frames from
12 episodes are the cases that can change the sign or size of the bad-report
comparison in the [three-vote cold-start analysis](coc_cold_start.md).

Sample 16 active labeled and 16 unmarked points without replacement per
frame. On the 12 comparison frames, use only the original concealed quadrant
for labeled points. Interleave all points and images. Both readers saw
the same 30 frames and were assigned opposite traversal orders.

| Labeled points | Shared class | Correct among shared | Prior draft correct on the same points |
| --- | ---: | ---: | ---: |
| Six challenging frames | 72 / 96 | 63 | 40 |
| Six comparison frames | 78 / 96 | 76 | 75 |
| Eighteen decision-sensitive frames | 212 / 288 | 211 | — |

On the 150 comparable points with a shared class, the second read repaired
27 prior mismatches and introduced three. Most of the gain came from the
deliberately difficult frames. Seven of the eight shared obstruction errors
occurred in the August 15, 2019 glare example. The readers agreed on a
class for only 29 of 58 labeled obstruction points, with 21 correct.
On the 480 unmarked points the readers agreed on a class 280 times,
disagreed 13 times and at least one abstained 187 times. Accuracy there is
unknown. The two readers share a model family. The protocol changed the
input, task and option to abstain together, so it cannot isolate an anchor
effect. Leave the original labels and full-camera bounds unchanged.

The fixed design, anonymous packet, coordinate mapping, reader responses
and scorer are on node01 in
`/scratch/achernar_ml_runs/achernar-coc-runs/ibr111-blind-20261228T224423Z`.
From that directory use `sha256sum -c reader-inputs.sha256`, then
`python3 -B score.py new-results.json` and `cmp results.json new-results.json`.
The scorer verifies the input, card and mapping hashes before joining.

## Replay

Run on node01 in the COC Python environment, with SciPy appended as in
the IBR-108 replay. The CLI validates the frozen study receipt, source
and reader hashes, displayed anchors and all nine prior confusion
matrices. It writes JSON and case montages into a fresh output
directory. The 5,000 whole-episode resamples use seed 111.

```bash
root=/scratch/achernar_ml_runs/achernar-coc-runs
ref="$root/ibr108-swarm"
run="$root/ibr111-peer-20261228T215642Z"
bash "$run/replay.sh" "$run/new-replay"
diff -rq "$run/final" "$run/new-replay"
```

The replay script uses `run/src` with the analysis and its tests over
base revision `aa541f7dca389a3b436242b89f6d329e6e2e489e`.
`summary.json` records the source, study and seal hashes. The original
survey masks and review archive remain the development evidence.
