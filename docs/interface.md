# Interface specification

> **Status: DRAFT v0.1.0.** Several choices below are team assumptions made before the
> Phase 1 common model was confirmed. Each one is marked **[ASSUMPTION]** and must be
> checked against the instructor's Phase 1 specification before it is frozen.

## 1. Problem definition

**Application context.** Counter-Unmanned Aerial Systems (C-UAS): a ground-based radar
watches a sector of sky and must detect small drones (UAS), estimate where they are and how
fast they move, and avoid raising alarms on noise and clutter.

**Problem.** Given the raw received radar signal for a sequence of frames, report, for each
frame, every detected target with its range and radial velocity.

**Sensor model [ASSUMPTION].** Monostatic FMCW (frequency-modulated continuous-wave) radar,
single receive channel, complex baseband (I/Q) samples after dechirping.

| Parameter | Symbol | Default | Derived quantity |
|---|---|---|---|
| Carrier frequency | `fc` | 9.5 GHz (X-band) | wavelength λ ≈ 3.16 cm |
| Sweep bandwidth | `B` | 150 MHz | range resolution c/(2B) = 1.0 m |
| Chirp duration | `Tc` | 100 µs | max unambiguous velocity λ/(4Tc) ≈ ±78.9 m/s |
| Fast-time samples per chirp | `N` | 256 | max range ≈ 256 m |
| ADC sampling rate (complex) | `fs` | 2.56 MHz | |
| Chirps per frame | `M` | 128 | velocity resolution λ/(2·M·Tc) ≈ 1.23 m/s |
| Frame period | `Tf` | 50 ms | 20 frames per second |

All values are read from `metadata`; the algorithm must not hard-code them.

**Scope.** In scope: detection, range, radial velocity, 0 to several targets per frame.
Out of scope for v0.1.0: angle of arrival, drone/bird classification, multi-sensor fusion,
track IDs. These may be added in later interface versions.

## 2. Input data

One scenario is stored as one NumPy archive `*.npz` [ASSUMPTION] with three entries.

| Field | Type/shape | Unit | Required | Description |
|---|---|---|---|---|
| `measured` | `complex64`, shape `(F, M, N)` | ADC units (dimensionless) | Yes | Dechirped baseband I/Q. Axis 0 = frame, axis 1 = chirp (slow time), axis 2 = sample (fast time). |
| `true` | structured array, one row per (frame, target) | see below | If available | Ground truth from the generator. Missing for blind challenge data. |
| `metadata` | JSON string (0-d `str` array) | — | Yes | Radar parameters, generator info, seed. |

**`true` columns**

| Column | Type | Unit | Description |
|---|---|---|---|
| `frame_idx` | int32 | — | Frame index, 0-based |
| `target_id` | int32 | — | ID of the simulated object, stable across frames |
| `range_m` | float32 | m | True range at the centre of the frame |
| `velocity_mps` | float32 | m/s | True radial velocity, **positive = moving away** from the radar |
| `rcs_dbsm` | float32 | dBsm | Radar cross-section used in simulation |
| `kind` | str | — | `"drone"`, or `"bird"`/`"clutter"` in advanced data (not to be reported as a drone) |

Frames with no target have no rows.

**`metadata` keys (minimum)**

```json
{
  "interface_version": "0.1.0",
  "fc_hz": 9.5e9,
  "bandwidth_hz": 1.5e8,
  "chirp_duration_s": 1.0e-4,
  "fs_hz": 2.56e6,
  "n_samples": 256,
  "n_chirps": 128,
  "frame_period_s": 0.05,
  "generator": "baseline",
  "generator_version": "0.1.0",
  "seed": 42,
  "description": "free text"
}
```

## 3. Algorithm output

A CSV file, one row per reported detection [ASSUMPTION].

| Field | Type/shape | Unit | Description |
|---|---|---|---|
| `frame_idx` | int | — | Frame index, 0-based |
| `range_m` | float | m | Estimated range |
| `velocity_mps` | float | m/s | Estimated radial velocity, positive = moving away |
| `score` | float | — | Detection confidence, higher = more confident (e.g. SNR in dB). Used for ROC / PR curves. |

Frames with no detection have no rows. The header row is required.

## 4. Program entry point

Language: Python ≥ 3.10, dependencies `numpy`, `scipy` [ASSUMPTION].

```text
# Run the algorithm on one scenario
python -m src.algorithm.run --input data/baseline/scenario_001.npz \
                            --output artifacts/results/scenario_001_detections.csv

# Evaluate the output against ground truth
python -m src.evaluator.evaluate --truth data/baseline/scenario_001.npz \
                                 --detections artifacts/results/scenario_001_detections.csv
```

**Evaluation rule [ASSUMPTION].** In each frame, detections are matched one-to-one to true
`drone` targets when |Δrange| ≤ 2 m and |Δvelocity| ≤ 2 m/s (Hungarian assignment on
normalised distance). From the matches:

- **Primary metric: F1 score** of detection over all frames (higher is better).
- Secondary: range RMSE (m), velocity RMSE (m/s) over matched pairs, false alarms per frame,
  probability of detection, runtime per frame.

## 5. Versioning and compatibility

- Interface version: 0.1.0 (draft)
- Latest change: first draft of the problem, I/O format, entry point and metric.
- Backward-compatibility policy: semantic versioning. A patch version only clarifies text;
  a minor version may add optional fields or metadata keys; a major version changes or
  removes required fields. The algorithm must ignore unknown metadata keys and extra
  columns, so minor upgrades never break it.
