# Vision-Based Autonomous Landing System for Fixed-Wing UAVs

This project studies whether an onboard camera can provide reliable runway-relative measurements during a fixed-wing approach. It combines a closed-loop simulator with offline evaluation on recorded aircraft footage.

**Current checkpoint — Module 13.2R.10.** The [classical recovery experiment](real_video/README.md#132r-classical-boundary-recovery) reached 44/55 on Q drafts and tied the original at 14/18 on additional frames. Three recovered pairs on Q were misaligned. The original remains the reference. The [offline hybrid comparison](ml/README.md#132q-offline-hybrid-comparison) matched 30/55 boundaries versus 41/55 for classical vision. Temporal confirmation reduced this to 26/55. Classical vision remains the reference. [False-positive experiments](ml/README.md#132p-false-positives-and-rejection) reduced aircraft contamination but lost true surface coverage and edge matches. Neither candidate is accepted for guidance. The [transfer and mixed training pilot](ml/README.md#132o-transfer-and-mixed-training-pilot) improved pooled IoU on ten draft polygons from 13.15% to 50.81%, but both new models produced false edge pairs on all six provisional absence frames. Classical geometry remains the offline reference. [Offline video replay](ml/README.md#132n-offline-real-video-evaluation) on 4,280 frames gave 41/57 provisional edge matches for classical 13.2 and 6/57 for the frozen neural mask line fit. The [full synthetic baseline](ml/README.md#132m9-and-m10) reached 58.85% validation target IoU at epoch 29. Curved-road false positives and unmarked-strip misses remain unresolved. [Local training diagnostics](ml/README.md#132m1-through-m8) verified checkpoint recovery and memorization on small synthetic batches. Independent testing remains pending. [Dataset partitions](ml/README.md#132l-dataset-partitions) separate synthetic training, validation and testing by approach family. Real evaluation requires new independent footage. [Sequence generation and audit](real_video/README.md#132k2-through-k10) covers eight procedural layouts, 128 simulated approaches and a comparison with real footage. The [synthetic pilot](real_video/README.md#132k1-synthetic-pilot) creates labelled camera views independently of road review. [Road corridor review](real_video/README.md#132j10-road-review) supports editable suggestions and manual labels. [Dataset intake and review](real_video/README.md#132j-dataset-intake-and-review) covers six external datasets, loose images and ten videos. The [mask editor](real_video/README.md#132i--segmentation-masks) supports still images and videos. Designated straight road segments can be targets. Road masks require segment-level review. Training on real footage is pending. The classical detector runs offline and still confuses some aircraft structures with runway edges. The recovery timing requirement remains unmet and no safe go-around envelope has been established.

[Run the tests](#setup-and-tests) · [Simulate an approach](#closed-loop-simulation) · [Evaluate footage](#recorded-video-workflow) · [Detailed video guide](real_video/README.md) · [Engineering history](PROJECT_CONTEXT.md)

## Setup and tests

Run PowerShell from the repository root. The recorded development runs used Python 3.11. The dependency list is unpinned, so package versions may differ on another machine.

```powershell
# Skip creation if uav-landing already exists
conda create -n uav-landing python=3.11 -y
conda activate uav-landing
python -m pip install -r requirements.txt
python -m pytest -q tests
```

The tests use synthetic scenes and temporary fixtures. Private recordings are unnecessary for the test suite. OpenCV needs a working video codec for encoded reviews and a desktop display for the annotation editor. For plots without a display, set `$env:MPLBACKEND = 'Agg'`.

## How the project fits together

| Directory | Responsibility |
| --- | --- |
| [camera](camera/) | Intrinsics, coordinate transforms, projection and homography |
| [perception](perception/) | Segmentation, corner ordering, line fitting, adaptive boundary geometry and pose estimation |
| [estimation](estimation/) | State prediction, measurement updates, uncertainty and reacquisition |
| [guidance](guidance/) | Simulated approach guidance and command limits |
| [dynamics](dynamics/) | Seven-state fixed-wing kinematics, coordinated turns and first-order responses with Euler or RK4 integration |
| [simulation](simulation/) | Rendering, sensors, disturbances, closed-loop experiments, terminal approach and recovery analysis |
| [real_video](real_video/) | Source registration, decoding, annotation, detector comparison and reports |
| [tests](tests/) | Unit, regression and integration tests |

## Closed-loop simulation

```mermaid
flowchart LR
    Aircraft[Simulated aircraft] --> Camera[Camera and simulated sensors]
    Camera --> Vision[Runway measurements]
    Vision --> Filter[State estimator]
    Filter --> Guidance[Simulated guidance]
    Vision -->|Raw mode| Guidance
    Aircraft -->|Reference mode only| Guidance
    Guidance --> Aircraft
```

Module 11 compares ground-truth reference, raw vision and filtered vision. The vision modes receive image measurements and simulated sensor inputs. Ground truth is also used for rendering and evaluation. A four-corner pose estimate uses calibrated camera geometry and known runway correspondences. Partial boundaries can provide image geometry without establishing metric position.

```powershell
python -m simulation.compare_closed_loop --scenario centered
python -m simulation.compare_closed_loop --scenario centered --outage 2 3
```

Read the termination reason and threshold criteria alongside each trajectory. The command prints the comparison folder containing `summary.csv` and `evaluation.png`. Each mode also writes an `approach.csv`. Repeating the same simulation case can replace its previous output.

Module 12 adds changing wind and gusts, airspeed and ground-velocity measurements, noisy and delayed sensors, dropouts, estimator uncertainty, different surfaces, Monte Carlo evaluation and simulated recovery attempts. The simplified model has not been validated against SkyHauler flight dynamics. See [the recovery audit](simulation/audit_recovery.py) and sections 23–27 of [the project context](PROJECT_CONTEXT.md) for unresolved timing and tracking limitations.

### Earlier synthetic benchmark

The original five controlled synthetic approaches yielded five corner detections, 0.927 px mean corner RMSE, 0.189 m mean position error, 0.310 m maximum position error and 0.0724° maximum absolute yaw error. These historical figures describe a small calibrated simulation. Recorded clips below have no calibration or surveyed pose reference.

## Recorded video workflow

Use permission-cleared footage. Place a new recording in `data/real/videos/` and replace the example filename and identifiers below. Register a source once. Group clips from one flight under the same flight ID. Reserve independent flights and locations for holdout evaluation before tuning.

```powershell
python -m real_video.evaluate_video register track_demo data/real/videos/track_demo.mp4 --flight flight_01 --source recorded --surface athletic_track --split development
python -m real_video.evaluate_video inspect track_demo --every 10
python -m real_video.evaluate_video evaluate track_demo
python -m real_video.annotate_video track_demo --start 0
python -m real_video.annotate_video track_demo --preview
```

Label the **entire athletic track width**, including interior paint. Draw the exterior boundaries only where visible. Leave uncertain features empty. See the [annotation controls and scoring guide](real_video/README.md) for partial visibility, absent targets and provenance.

Registration saves local paths and SHA-256 fingerprints. Keep originals in place. The registry, labels, calibration, telemetry, input videos and generated reports are excluded from Git. The historical tables below require the corresponding private inputs and labels to reproduce.

### Module 13.1 baseline

A–E register recordings, inspect timestamps, compare HSV and contrast corner candidates, render reviews and collect annotations. F–I measure image-space localization, output continuity and processing time, then summarize failures by clip and label source.

```powershell
python -m pytest -q tests/test_real_video.py tests/test_annotations.py tests/test_evaluation_metrics.py
$stamp = Get-Date -Format yyyyMMdd_HHmmss
$baseline = "results/real_video/baseline_$stamp"
python -m real_video.evaluate_dataset --split development --output $baseline
Invoke-Item "$baseline/overview.png"
Import-Csv "$baseline/availability.csv" | Format-Table
```

Each fresh run needs a new directory. To rebuild reports from a completed run, use `python -m real_video.evaluate_dataset --report-only --output $baseline`. This uses saved labels. After editing labels, create a fresh snapshot.

| Metric | Interpretation |
| --- | --- |
| Availability | Fraction of all decoded frames with output, including wrong detections |
| Edge match | Each side's mean absolute horizontal error divided by local labeled width must be at most 10% on common supported rows |
| Coverage | Fraction of the labeled vertical span used for the comparison |
| Polygon match | Pixel-mask intersection over union of at least 0.50 on complete polygons |
| Precision and recall | Correct detections divided by predictions and eligible targets respectively. A misplaced pair counts as both a false positive and a missed target. |
| Gap | Time without output. Initial and terminal gaps are separate from recovered interruptions. |

On four development clips, the shared boundary pipeline returned geometry on **432/952 frames**. Of 41 draft edge pairs, 8 matched, 14 were misplaced and 19 had no output. Precision was 36.36% and recall was 19.51%. Both corner methods scored zero matches on ten complete runway polygons. Interior lanes and threshold paint frequently confused the detector.

Inspect `scores.csv` for individual frames, `accuracy.csv` for threshold sensitivity, `gaps.csv` and `motion.csv` for continuity, and `timing.csv` for local processing costs. The 44 draft keyframes are approximate. No independent negative set or holdout was available. These thresholds are evaluation conventions.

### Module 13.2 Phase A — Exterior surface detection

[SurfaceDetector](perception/surface_detector.py) is a separate classical vision experiment. It leaves the baseline, corner detectors and simulated controller unchanged. Use one detector per recording. Its `process(image, seconds)` method accepts BGR frames with increasing timestamps and returns diagnostics and fitted lines in original image coordinates.

| Stage | What it does |
| --- | --- |
| A | Checks source hashes, labels, clock alignment, shared image rows and local contrast across labeled strokes |
| B–D | Smooths a 480-pixel-wide image, normalizes colour and builds several masks that retain lane paint inside the target |
| E | Fits exterior lines to connected regions and checks bilateral contrast, divergence, visible support and fit error |
| F–G | Ranks candidates using the last accepted pair for up to 0.25 seconds. Rejects weak, competing, bottom-only or abruptly displaced fits without filling gaps. |
| H | Uses the same boundary metrics on both detectors with identical source frames and annotations |

Run this after creating the development snapshot above. Keep its source files and labels unchanged.

```powershell
python -m pytest -q tests/test_surface_detector.py
$phaseA = "results/real_video/surface_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m real_video.compare_surfaces --baseline $baseline --output $phaseA
Invoke-Item "$phaseA/comparison.png"
Import-Csv "$phaseA/accuracy.csv" |
    Where-Object { $_.primary -eq 'True' -and $_.subset -eq 'original' } |
    Format-Table model,group,eligible,tp,fp,fn,precision,recall
```

#### Development results

| Recording | Frames | 13.1 outputs | 13.2 outputs | 13.1 matches | 13.2 matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Athletic track 01 | 192 | 137 | 161 | 0/11 | 5/11 |
| Athletic track 02 | 155 | 27 | 116 | 1/6 | 6/6 |
| Difficult 01 | 155 | 44 | 81 | 0/7 | 4/7 |
| Go-around 01 | 450 | 224 | 435 | 7/17 | 14/17 |
| **Total** | **952** | **432** | **793** | **8/41** | **29/41** |

Phase A had 29 matches, six misplaced pairs and six misses. Precision reached 82.86% and recall 70.73%. At 5% tolerance only 15 pairs matched. Two banked track frames lacked overlapping labeled rows. Excluding those two yielded 8/39 and 29/39 matches. The longest track 01 gap increased from 0.583 to 0.833 seconds.

Surface-only desktop processing exceeded the nominal frame period on 12 of 952 frames. Per-clip 95th percentiles ranged from 18.44 to 34.02 ms. The 13.1 timer included both corner branches and shared geometry, so the timings measure different workloads. Neither measures Raspberry Pi performance.

#### Follow-up recordings

The unchanged algorithms processed four additional clips at 1280 × 720 and 24 FPS. Five frames per clip were sampled at even intervals. Sixteen had draft pairs drawn on 320 × 180 previews. Four go-around frames were left unscored. These approximate spot checks use a different annotation source and remain separate from the development benchmark.

| Recording | Frames | 13.1 outputs | 13.2 outputs | 13.1 spot matches | 13.2 spot matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| athletictrack_03 | 360 | 284 | 360 | 0/5 | 5/5 |
| difficult_02 | 480 | 287 | 415 | 2/5 | 4/5 |
| difficult_goaround_01 | 360 | 200 | 267 | 1/3 | 2/3 |
| goaround_02 | 360 | 79 | 40 | 0/3 | 1/3 |
| **Total** | **1,560** | **850** | **1,082** | **3/16** | **12/16** |

**Failure to review:** On difficult_goaround_01, sampled frames 260, 269, 280 and 286 showed the detector following aircraft structure with scores around 0.8. The score is an uncalibrated heuristic. On goaround_02, output fell to 40/360 frames. Separating appropriate rejection from missed detections requires visibility labels. The follow-up clips have no verified holdout status.

### Open questions and Phase B

The current method assumes a visible contrast with surrounding vegetation and moderate bank. A synthetic road also passed the detector. Grass strips, indistinguishable surfaces, camera occlusion and highly asymmetric views need independent evaluation.

Phase B began with a separate local environment, `uav-landing-ml`. The [benchmark](ml/README.md) tests optimizer steps with generated tensors. No runway model or trained checkpoint was produced. Use the original `uav-landing` environment for pixel labeling.

```powershell
conda activate uav-landing
python -m real_video.annotate_masks data/real/images
python -m pytest -q tests/test_segmentation.py
```

Draw the whole track, including lane paint. Mark unrelated pavement and aircraft separately. Unpainted areas start ignored. Save drafts with S and explicitly review with B. The [editor guide](real_video/README.md#132i--segmentation-masks) covers video navigation, visibility and export. Imported labels still need review, verified negatives and independent partitions. See [the collection guide](real_video/README.md#phase-b-collection-guide).

## Validation and deployment boundaries

SkyHauler is the intended test platform. Planned equipment includes a Pixhawk 2.4.8 running ArduPilot Plane, GPS, airspeed sensing, telemetry, a Raspberry Pi and an onboard camera. Camera calibration, mounting, companion-computer selection and sustained onboard performance remain open.

The validation sequence proceeds from simulation and recorded video through camera characterization, hardware benchmarking, SITL, ground testing and read-only shadow flights under manual control. Comparison of shadow logs and independent technical and safety review precede any authorized experimental flight-control testing. This repository's offline results provide no flight authorization.
