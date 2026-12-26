# Review fixes: results

Branch `feature/review-fixes`, measured at `9146c7e` on 2026-12-24 and 25.

**Recommendation:** use `rescoreWindow`, `maxDisparityRatio: 2` and `splitKeepBirth` together, with
`visitedMaxEntries: 300` to save RAM (`cfg/experiments/calfix.yaml`). With all of them on, V203 runs to the end
on every seed instead of stalling at frame 1008. The other eight sequences stay within about 1 mm of `cal` or
improve, with 25-39% less peak RAM. Leave the IMU prior and the iteration count as they are.

## What changed

| Key | Default | Effect |
|---|---|---|
| `rescoreWindow` | false | keeps the weights of stored hypotheses comparable when the window moves |
| `maxDisparityRatio` | 0 (off) | a stereo measurement is a candidate for a landmark only if measured and predicted disparity are within this factor |
| `splitKeepBirth` | false | `splitLM` never takes away the measurement a landmark was born from |
| `iterationsPerFrame` | 0 (off) | `numIterations` becomes this value times the number of frames |
| `strictConfig` | false | config keys that nothing reads are an error instead of a warning |

Also, without a key: `monoMode` is tested as an enum in the hot loops, unread config keys print a warning, and
four keys that nothing read were removed from the configs (`PE`, `Camera.fps`, `camera.baseline`,
`camera.principal_point`).

With the new keys off, a full V203 run (seed 2) gives the same trace as before the changes.

### rescoreWindow

A frame that leaves the window without being a permanent keypose stops counting in `calculateWeight`. Every new
weight then rose by the clutter terms of that frame, and new hypotheses also gain by explaining the frame that
just entered. On V203 the median rise per window step was about 2400, against a prune limit of 500, so older
hypotheses were always dropped. Now:

1. each hypothesis stores what every window frame contributed, and that is subtracted when the frame leaves;
2. after a window step, stored weights are shifted by the median change from parent to child;
3. the best state is chosen among the hypotheses weighted since the last window step.

The shift in step 2 is an approximation: one value is used for all stored hypotheses. The median number of stored
hypotheses goes from 24 to about 50-60. It does not work with `visHMM` (loading such a config is an error).

## Results

### calfix against cal on all sequences

ATE in mm, mean ± standard deviation over seeds 1-3; peak RAM is the largest of the three runs. Every run finished,
and `calfix` covers every sequence to the end. V203 is on the first 1018 poses, because `cal` stalls there.

| Sequence | cal | calfix | min | peak GB |
|---|---|---|---|---|
| V201 | 22.1 ± 0.6 | 23.0 ± 0.5 | 18.6 → 19.1 | 8.2 → 5.4 |
| V202 | 15.8 ± 0.4 | 15.6 ± 0.2 | 20.0 → 20.5 | 9.3 → 6.2 |
| **V203** | 77.4 ± 17.6, stalls | **49.4 ± 4.4, reaches the end** | 7.9 → 11.9 | 2.5 → 3.7 |
| V101 | 37.1 ± 0.3 | 37.3 ± 0.6 | 27.3 → 28.2 | 11.2 → 8.3 |
| V102 | 20.9 ± 0.5 | 21.6 ± 0.3 | 12.6 → 12.5 | 6.2 → 3.8 |
| V103 | 28.5 ± 1.1 | 28.3 ± 1.3 | 15.2 → 15.7 | 7.7 → 4.7 |
| MH02 | 17.6 ± 0.4 | 16.9 ± 0.6 | 22.6 → 23.1 | 10.6 → 8.0 |
| MH04 | 41.0 ± 1.4 | 42.2 ± 0.6 | 16.8 → 17.3 | 8.2 → 5.2 |
| MH05 | 56.4 ± 3.2 | 53.0 ± 2.2 | 18.5 → 19.2 | 9.2 → 6.0 |

V201 (+0.9 mm) and V102 (+0.6 mm) are worse on all three seeds, so a small loss there is likely real. MH02
(-0.6 mm) is better on all three. The other differences change sign between seeds, except V101 (+0.2 mm) and V203.

### Each fix on its own

Mean ± standard deviation of the ATE (rigid fit, mm) over seeds 1-3, one run at a time. V203 is also compared on
its first 1018 poses, which every run covers. `cal` is the baseline.

| V203 | first 1018 poses | full run | last frame reached | min | GB |
|---|---|---|---|---|---|
| cal | 77.4 ± 17.6 | (stalls) | 1008-1011 | 7.9 | 2.5 |
| splitKeepBirth | 87.9 ± 12.6 | (stalls) | 1008 | 8.0 | 2.5 |
| maxDisparityRatio 2 | 70.8 ± 0.9 | (stalls) | 1008 | 8.1 | 2.5 |
| looser IMU priors | 87.9 ± 18.8 | (stalls) | 1008 | 8.1 | 2.5 |
| rescoreWindow + cap 300 | 62.6 ± 14.6 | 312.4 ± 58.3 | 1919 (end) | 11.5 | 3.6 |
| **all three + cap 300** | **49.4 ± 4.4** | **126.1 ± 33.6** | **1919 (end)** | 11.9 | 3.7 |

| MH05 | ATE | min | GB |
|---|---|---|---|
| cal | 56.4 ± 3.2 | 18.5 | 9.2 |
| splitKeepBirth | 51.9 ± 2.5 | 18.8 | 9.3 |
| maxDisparityRatio 2 | 51.8 ± 3.5 | 18.8 | 9.1 |
| rescoreWindow + cap 300 | 50.3 ± 3.3 | 19.2 | 6.1 |
| **all three + cap 300** | **53.0 ± 2.2** | 19.2 | 6.0 |

| MH02 | ATE | min | GB |
|---|---|---|---|
| cal | 17.6 ± 0.4 | 22.6 | 10.6 |
| rescoreWindow + cap 300 | 17.7 ± 1.2 | 23.2 | 8.1 |
| looser IMU priors | 18.5 ± 0.7 | 23.1 | 10.7 |
| iterationsPerFrame 1.405 | 18.2 ± 1.1 | 36.4 | 13.5 |

Single runs (seed 1):

- `visitedMaxEntries: 300` alone (`cal` has 2000) gives the same trace as `cal` on V203 and MH05. It only saves RAM (MH05 9.2 to
  5.9 GB), so the gains above come from the fixes.
- MH05 with settled-only keyposes and `kfTrackRatio: 0.5` used to get stuck at frame 506. With
  `maxDisparityRatio: 2` it covers the sequence at 56.2 mm, with `repairBehindCamera` off.
- An assert-enabled build aborted within about 20 iterations of `cal`. With `splitKeepBirth`, and with all three
  fixes, it completes a 400-frame V203 clip (560 iterations).

### Reading the numbers

- Getting past the V203 stall is clear: 6 of 6 runs with `rescoreWindow`, 0 of 12 without it (not counting exact repeats).
- On the first 1018 poses of V203, all three together beat `cal` on every seed (46.1, 47.8, 54.4 against 97.5,
  65.2, 69.4).
- The MH05 gains of 3-6 mm are about the size of the spread between seeds. They are not established with 3 seeds.
- Drift remains on V203 after frame 1008: the full-run ATE is 94-161 mm.

## Did not help

- **Looser IMU priors** (`imuPriorSigmas: [0.5, 0.2, 0.1]`). The start really is off: MH02 begins with a gyro
  bias error of 0.11 rad/s against a prior sigma of 0.01, because the first second is not static. ATE did not
  improve on MH02 or V203.
- **More iterations on MH02.** 60% more time and more RAM for no gain.

## Not done

- The combination has not been run with adaptive keyposes.
- Loop closure was left out on purpose until the search is reliable.

## Reproduce

    vglmbslam6d -c cfg/experiments/calfix.yaml     # set the paths, sequence and seed in a copy

