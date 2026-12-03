# AdaptivePark

Context-aware adaptive edge AI for parking occupancy detection. The system decides how much inference to run (YOLO11n or YOLO11s) from scene difficulty, per-slot transition risk and observation age. The target edge device is a Jetson AGX Orin.

## Status (2026-12-03)

| Part | State |
|---|---|
| Dataset audit, splits, training, evaluation on Kaggle (full data) | Done |
| Slot occupancy, temporal filter, risk and difficulty scores, adaptive controller, calibration, drift monitor | Done, evaluated offline |
| Jetson deployment scripts and Jetson measurements | **Not done** |
| FastAPI service and dashboard | **Not done** |

**No number in this repository was measured on a Jetson.** All speed figures come from Kaggle hardware.

## Results (full data, test split)

Dataset: MetaPKLot (PKLot and CNRPark-EXT), 16,476 images audited with 0 corrupt. Split by site and day, so no day is shared between train, validation and test: 11,572 / 2,304 / 2,597 images, 717 slots, 245,938 test slot decisions.

### Detection

50 epochs, image size 640, batch 32.

| Model | Parameters | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| YOLO11n | 2.59 M | 0.9947 | 0.8616 | 0.9928 | 0.9881 |
| YOLO11s | 9.43 M | 0.9947 | 0.8753 | 0.9918 | 0.9915 |

### Slot occupancy with the deployed decision rule

Rule: box IoU of at least 0.2 with exclusive assignment, isotonic calibration, occupied if P(occupied) > 1/6 (a false vacant costs 5 times a false occupied, a chosen assumption), then an asymmetric temporal filter.

| Strategy | Accuracy | Cost per 1,000 decisions | Relative compute | False vacant |
|---|---|---|---|---|
| Fixed YOLO11n | 99.58% | 7.39 | 1.00 | 197 |
| Fixed YOLO11s | 99.75% | 4.66 | 2.48 | 131 |
| Scene difficulty only | 99.65% | 6.17 | 1.45 | 164 |
| **AdaptivePark** | **99.67%** | **6.16** | **1.35** | **179** |
| Label oracle (upper bound, uses ground truth) | 99.78% | 4.11 | 1.21 | 115 |

What the paired bootstrap over 43 sequences supports:

- Against fixed YOLO11n: higher macro-F1. The cost difference (-1.22, interval -3.19 to +0.07) is not distinguishable from noise.
- Against fixed YOLO11s: AdaptivePark is **worse** in F1 and cost (+1.50, interval 0.50 to 3.54) and uses less compute (-1.13).
- Against scene difficulty only: no clear difference in F1 or cost; slightly less compute (-0.10, interval -0.18 to -0.003).

The temporal filter without calibration scored a lower test cost (5.77) than the deployed rule. The deployed rule was fixed before the test run and was not changed afterwards.

Calibration reduced the expected calibration error from 0.051 (n) and 0.040 (s) to 0.0007.

### Speed on Kaggle (not Jetson)

| Measurement | YOLO11n | YOLO11s | s / n |
|---|---|---|---|
| T4 GPU FP16, batch 1 | 12.42 ms | 12.52 ms | 1.01 |
| CPU FP32, batch 1 | 79.1 ms | 169.5 ms | 2.14 |
| T4 GPU FP16, batch 16, per image | 3.56 ms | 4.58 ms | 1.29 |

End to end on the T4: fixed YOLO11n 25.6 FPS, fixed YOLO11s 25.9 FPS, AdaptivePark 26.7 FPS. At batch 1 on this GPU the two models take about the same time, so adapting saves almost nothing there. The compute unit of 2.48 in the table above is the batched ratio from notebook 06. Whether adapting saves time on the edge depends on the ratio measured on the Orin.

### Drift monitoring

Median-shift monitor. None of 2,296 natural test windows raised an alert. It flagged 63% of darkened windows and 32 to 41% of hazed ones, but only 0 to 0.1% of shifted-camera windows, although camera shift cost 20 to 30 points. Alerts are for human review; nothing retrains automatically.

## Limitations

- Frames are 5 minutes (PKLot) or 30 minutes (CNRPark-EXT) apart, so temporal results do not carry over to video.
- The false-vacant to false-occupied cost ratio of 5 is an assumption.
- No Jetson latency, memory, power or temperature measurements yet.
- ONNX boxes matched PyTorch for 99.0% (n) and 99.2% (s) at the operating threshold; some images differ and the cause is not verified.

## Repository layout

```
configs/            Tunable values (dataset, training, occupancy, temporal, controller, drift, edge)
notebooks/          Kaggle notebooks 00-15, run in order
src/
  common/           Config loading, hashing, environment and status records
  data/             Dataset discovery, audit, site-day splits, YOLO export
  training/         YOLO training wrapper
  occupancy/        Slot geometry, box-to-slot association, cost-sensitive decision
  temporal/         Temporal filters
  scene_analysis/   Scene difficulty features
  slot_risk/        Per-slot transition risk
  controller/       Adaptive controller and offline replay
  drift/            Drift monitor and image perturbations
  evaluation/       Detection evaluation and paired bootstrap
  runtime/          End-to-end pipeline
  reporting/        Final report and provenance checks
scripts/            Command-line helpers
tests/unit/         Unit tests
docs/               Orin setup guide
results/full_data/  Small result records and plots from the full-data Kaggle runs, one folder per stage
```

Weights, ONNX files, datasets and cached detections are not stored in git.

## Machines

| Machine | Role |
|---|---|
| Windows laptop (no GPU) | Code, unit tests, git |
| Kaggle notebooks | Cloud training and offline evaluation. No inference is served from the cloud. |
| Jetson AGX Orin (JetPack 5.1.2, Python 3.8) | Edge deployment and all edge measurements |

## Laptop setup

Python 3.10:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-laptop.txt
python -m pytest -q
```

Orin setup: see [docs/ORIN_SETUP.md](docs/ORIN_SETUP.md).

## Running the Kaggle notebooks

Each notebook clones this repository, so changes in `src/` and `configs/` apply on the next run. A changed notebook has to be imported into Kaggle again. Turn Internet on, and attach the earlier outputs with *Add Input*. Where a notebook has a `SMOKE` switch, `True` is a quick check and `False` is the real run.

| Notebook | Inputs | Accelerator |
|---|---|---|
| 00 environment and tests | none | GPU |
| 01 dataset audit | MetaPKLot | CPU |
| 02 annotations (02a is an optional probe) | MetaPKLot | CPU |
| 03 splits and data | MetaPKLot, 02 (optional) | CPU |
| 04 train YOLO11n | 03 | GPU T4 |
| 05 train YOLO11s | 03 | GPU T4 |
| 06 detection evaluation | 03, 04, 05 | GPU T4 |
| 07 slot occupancy | 03, 04, 05, and 02 or MetaPKLot | GPU T4 |
| 08 temporal filters | 03, 07 | CPU |
| 09 difficulty and slot risk | 03, 07 | CPU |
| 10 adaptive controller | 03, 07, 09 | CPU |
| 11 calibration and cost | 03, 07 | CPU |
| 12 drift | 03, 04, 07, 09 | GPU T4 |
| 13 end-to-end evaluation | 03, 07, 09, 10, 11 | CPU |
| 14 Kaggle benchmark | 03, 04, 05, 07, 09, 10, 11, 12 (optional) | GPU T4 |
| 15 final report | 03 to 14 | CPU |

## Project rules

1. Code that runs on the Orin (`src/`, `scripts/`) must run on Python 3.8: no `match`, no `X | Y` unions, and no `list[int]` annotations without `from __future__ import annotations`.
2. Use `pathlib`; paths and tunables live in `configs/*.yaml`.
3. Keep `ultralytics==8.3.40` on laptop, Kaggle and Orin. Not yet verified on the Orin.
4. Build TensorRT engines on the Orin. Never copy engines between machines.
5. Tune on validation data only; report test once.
6. Never fabricate results. Use `NOT MEASURED`, `NOT RUN`, `PENDING` or `BLOCKED` with a reason.
