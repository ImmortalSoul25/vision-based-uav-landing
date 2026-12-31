# PROJECT_CONTEXT — Vision-Based Autonomous Landing System for Fixed-Wing UAVs

**Handover checkpoint:** Through 13.2Q pushed at ee459a8. Module 13.2R.1-R.10 implemented locally pending review. See sections 35-47 before using any data. No verified go-around envelope. See §§27-35.

## 0. Instructions for the receiving ChatGPT conversation

Read this document, inspect the local repository and Git status, and continue from the latest handover checkpoint. The repository is authoritative for current code, exact signatures, configuration and tests. Do not regenerate working modules or silently change conventions. This document records prior discussions, reported experiments and recovered source snapshots. It does not certify flight readiness.

Status vocabulary: **Implemented** means code existed or was reported running; **tested** means a specific reported test or experiment exists; **planned** means not yet demonstrated; **unverified** means the handover lacks sufficient evidence. Exact historical titles/numbers for Modules 4–10 are not recoverable; their known functional work is inventoried below without inventing a mapping. The local chat should inspect Git history to recover it if useful. Current branch, commit, uncommitted changes and latest full-suite result are unknown.

## 1. Objectives and scope

Build a reusable Python vision-based approach and eventual landing system for fixed-wing RC UAVs, initially in a lightweight custom simulator and ultimately validated on real aircraft. This is both a learning/portfolio project and an intended engineering research system. Krrish is a CS student at BITS Pilani Goa involved in RC aircraft/aerodynamics work. The goal is to understand and implement the algorithms, not merely assemble opaque libraries.

The eventual concept is GPS/autopilot navigation to an appropriate approach region, followed by vision-assisted navigation relative to the landing surface, with the autopilot retaining low-level stabilization. Exact transition logic, interfaces, authority, abort policy and real flight feasibility remain open. Current work stops at simulated approach to the runway threshold, not flare, touchdown or ground roll. Do not claim autonomous landing has been achieved.

The software must be reusable across RC aircraft: separate aircraft parameters, camera calibration/mount, landing-site geometry and simulation settings from core algorithms. Initial perception is classical computer vision, not a trained ML model. Real images and actual recorded landing videos are essential validation, not optional decoration. A prerecorded video cannot demonstrate closed-loop control or show what would have happened under different commands.

## 2. Target hardware and constraints

| Item | Known specification/status |
|---|---|
| Aircraft | SkyHauler, fixed-wing RC aircraft, not yet built at time of discussion |
| Wingspan | 2.4 m |
| Estimated all-up weight | 6–7 kg; not measured |
| Autopilot | Pixhawk 2.4.8 running ArduPilot Plane |
| Sensors | GPS, airspeed sensor, telemetry; exact models/rates/accuracy unknown |
| Companion computer | Raspberry Pi; model undecided |
| Camera | Pi-compatible camera; model, lens, shutter, resolution, mount and calibration undecided |
| Intended surfaces discussed | Athletic track or tarred campus roads; these are candidate visual surface types, not approved flight sites |

Pi 5 4 GB was suggested as a candidate, and Camera Module 3 or a global-shutter camera as candidates, not selected purchases. Benchmark actual pipeline on target hardware before choosing. Verify Pixhawk firmware compatibility, telemetry bandwidth, timing, power, mounting, vibration and camera field of view. Do not assume ArduPilot Copter LANDING_TARGET behavior applies to Plane. Investigate supported Plane interfaces in SITL before any hardware command integration. No actual flight controller integration demonstrated.

Measured stall speed, safe approach speed, glide performance, control limits, propulsion, CG, aerodynamic parameters and wind envelope are unknown. Do not use the simulated 15 m/s speed, gains, limits or 1 s estimator timeout as physical flight settings. Use explicit unknown/null values for unmeasured hardware configuration.

## 3. Development environment and workflow

- Windows, VS Code, PowerShell, Miniconda environment `uav-landing`, Python 3.11 (reported test environment 3.11.18, pytest 9.2.0).
- Repository previously at `C:\Krrish\BITS\projects\vision-based-uav-landing`; local location may differ. Git/GitHub version control. NumPy, OpenCV, SciPy, Matplotlib, pytest.
- Run commands from repository root, generally `python -m package.module`; use `python -m pytest -v` for tests. Inspect existing README/dependency files rather than assuming exact package versions.
- Develop one small module/submodule at a time. Explain purpose, underlying theory/math, algorithm choice, sign/unit conventions, integration, code and expected output. User wants to understand what each formula and code section does, not just copy code.
- Provide exact filenames, complete code when needed, commands, tests, expected plots and failure cases. User runs locally and shares actual terminal output/plots; analyze those before moving on. In the new local chat, inspect/run available files directly when permitted.
- Preserve existing interfaces, test behavior and separation of concerns. Do not invent APIs. Verify actual code before editing. Keep generated results and local data out of Git as previously configured; inspect `.gitignore`.
- Commit logical tested increments. Previous suggested commit for 11.2: `git add simulation/evaluate_dynamic_estimation.py tests/test_dynamic_estimation.py`, `git commit -m "Validate dynamic state estimation and visual dropout prediction"`, then push. Whether executed is unknown. Do not commit/push automatically without checking user intent.

## 4. Architecture and conventions

Baseline simulation pipeline:

```
Aircraft dynamics -> onboard camera renderer -> image-only perception
    -> metric pose / image geometry -> state estimator -> guidance
    -> simulated aircraft response -> next camera image
```

Before Module 11.3, guidance used true state, and perception/estimation observed the resulting trajectory. The final arrow from vision-derived guidance back to dynamics is the next integration task. Simulator truth is permitted for rendering, simulated sensor generation, termination/evaluation and the explicit ground-truth baseline; it must not leak into vision navigation inputs. Separate truth from measurements and estimates in records. Never fill missing vision with truth silently.

Runway-relative state: distance to threshold (positive before threshold, decreases on approach), signed cross-track error (positive right in existing scenarios), altitude above runway, yaw relative to runway direction. Existing `AircraftState` uses meters, m/s, radians internally; degree properties are used for reporting and guidance yaw input. Gamma is flight-path angle (negative descent). Roll and yaw signs must match existing code; inspect rotation matrices before changes. Camera and body/world conventions must be preserved. Ground-track angle is not generally yaw, and airspeed is not ground speed in wind.

Current nominal simulated runway: 150 m length, 15 m width in dynamic perception; synthetic image 1280x720. Current dynamic baseline integrates at 20 Hz (dt=0.05 s), captures at 10 Hz (every second dynamics step). These are simulation choices, not hardware requirements.

## 5. Completed functional modules

### Modules 0–3: setup, synthetic runway, perspective and edge processing

Implemented repo setup and synthetic data generation. `simulation/runway_generator.py`: top-down 1280x720 BGR image; grass (67,125,80), runway (105,105,105), white markings; default 340x640 px runway, TL(470,40), TR(810,40), BR(810,680), BL(470,680); edge lines x485/795 y50–670, centerline x640 y120–600. Ground truth separate from input. `simulation/perspective_transform.py`: `apply_perspective`, `transform_points`, `transform_ground_truth`, `draw_ground_truth`; default destination [[590,220],[690,220],[1080,680],[200,680]]. `simulation/generate_scenarios.py`: centered, runway_left/right, skewed_left/right, distant, partial_visibility.

`perception/preprocessing.py`: `to_grayscale`, `gaussian_smoothing`, `preprocess_image`. `perception/edge_detection.py`: `calculate_gradients`, `detect_edges(image, low_threshold=50, high_threshold=150, kernel_size=5)` returns edges and debug gray/blurred; `normalize_for_display`. `perception/tune_edges.py`: interactive trackbars. `simulation/image_augmentation.py`: Gaussian noise. `perception/evaluate_edges.py`: batch evaluation. `perception/test_real_image.py`: loads `data/real/runway_01.jpg`, writes gray/blurred/edges/overlay to `results/real`, shows windows. Real still-image testing was introduced; no robust real-video validation established. Synthetic grass and runway have almost identical grayscale intensity (~105), so edge detection mainly sees markings, not surface boundaries.

### Intermediate modules (4–10): known implemented functionality; exact numbering unverified

- Line detection: Hough/line filtering, candidate runway boundary pairing; tested line detection and runway-pair selection.
- Runway geometry: boundary/centerline and vanishing-point geometry, evaluation against synthetic truth. Refined boundary detector and adaptive geometry implemented. `geometry_evaluation.csv` compares baseline/refined left/right MAE, center and VP errors, runtime. Refinement is not uniformly better on every metric (e.g. centered baseline left/right MAE 4.87/4.49 px vs refined 3.48/1.89 px, center error 0.013 vs 1.79 px; one historical sample, not a universal conclusion).
- Corner detection: runway mask and ordered corner extraction, corner accuracy checks; pose estimation from known metric runway geometry and camera calibration. Pose quality checks include reprojection error and validity.
- Camera model: `camera/camera_model.py` (`PinholeCamera`), `camera/intrinsics.py` (`create_intrinsic_matrix`, `calculate_fov`), `camera/rotations.py` (`rotation_x/y/z`, `body_to_world_rotation`, `body_to_camera_rotation`). Projection and intrinsics tested.
- World/rendering: `simulation/runway_world.py` (`RunwayWorld`), `simulation/camera_renderer.py` (`RunwayCameraRenderer`), `simulation/onboard_renderer.py` (`OnboardRunwayRenderer`). Synthetic metric scene rendered from camera pose.
- Fixed-wing dynamics: `dynamics/aircraft_state.py`, `dynamics/fixed_wing.py` (`FixedWingAircraft`). Simplified aircraft model, RK4 integration supported. Not a validated aerodynamic model of SkyHauler.
- Guidance: `guidance/controller.py` (`GuidanceMeasurement`, `GuidanceConfig`, `ApproachController`), `guidance/test_guidance.py` (`SCENARIOS`, `simulate`). Lateral alignment/lookahead, heading feedback, bank saturation, glide-path tracking, descent/climb saturation, threshold height and speed command. Ground-truth closed-loop baseline tested. Exact controller equations/gains should be read from local source.
- Onboard camera: `camera/onboard_camera.py` (`CameraPose`, `aircraft_to_camera_pose`, `OnboardCamera`). Converts aircraft pose, including gamma and assumed angle of attack, to camera pose. `simulation/check_camera_integration` produced nine 720x1280x3 images (centered, closer, offset right/left, heading right/left, banked right/left, combined). `simulation/record_camera` produced 95 frames, mean 49.05 ms, p95 53.39 ms, 20.39 fps; `results/onboard_camera/approach.mp4`. These are desktop timings.
- Hybrid perception: `perception/hybrid_perception.py`, `perception/refined_detector.py`, `perception/adaptive_geometry.py`, `perception/corner_detection.py`, `perception/pose_estimation.py`. Full metric pose when valid, geometry-only when boundaries are valid but full pose unavailable, lost otherwise. `simulation/perception_metrics.py` supports evaluation.
- Dynamic perception: `simulation/evaluate_dynamic_perception.py` renders ground-truth-guided approach history and runs hybrid perception independently frame by frame; exports video, CSV and plots. This is not vision feedback control.

### Hybrid perception interface (recovered source)

`HybridPerception(camera_matrix=None, config=None).process(image)` -> `(result, debug)`. `PerceptionMode`: FULL_POSE, GEOMETRY_ONLY, LOST. `PerceptionResult(mode, pose=None, geometry=None, corners=None, reason="")`; `has_pose` requires FULL_POSE and non-null pose; `has_geometry` checks non-null geometry. Pose keys: `distance_to_threshold_m`, `cross_track_error_m`, `altitude_m`, `yaw_deg`, `roll_deg`, `pitch_deg`, `reprojection_rmse_px`. `PerceptionConfig`: runway_length=150, runway_width=15, max_saturation=40, max_reprojection_rmse=2, min_area_agreement=.85, max_boundary_rmse=3, min_inlier_ratio=.60, reference_fraction=.85. Verify current source before use. Pose validation requires finite values, positive distance and altitude, reprojection RMSE within limit. Boundary validation checks RMSE/inlier ratio. Selection prioritizes valid pose, then geometry, then lost. Geometry-only is not a full metric navigation measurement.

### Module 11.1 — prediction-correction state estimator (implemented/tested)

`estimation/state_estimator.py`: `NavigationState(distance,cross_track,altitude,yaw)` frozen dataclass with `as_array/from_array`; `MotionMeasurement(airspeed,gamma,yaw_rate)` frozen; radians internally. `EstimatorStatus`: UNINITIALIZED, TRACKING, PREDICTING, UNRELIABLE. `StateEstimator(config=None)` exposes `reset`, `initialized`, `state`, `initialize`, `predict(motion,dt)`, `correct(measurement)`, `step(motion,dt,measurement=None)`, accepted/rejected counts, `last_innovation`, `last_rejection_reason`, `time_since_update`.

Prediction uses Euler integration of [-V cos(gamma) cos(yaw), V cos(gamma) sin(yaw), V sin(gamma), yaw_rate], with angle wrapping. This assumes no wind and ideal motion inputs in current tests. Correction uses per-component fixed gains on innovations (wrap yaw innovation). Defaults: gains distance .25, cross .35, altitude .35, yaw .50; gates 5 m, 2 m, 1.5 m, 5 degrees; max_prediction_time=1.0 s. Reject entire measurement if any innovation exceeds its gate. Positive dt and nonnegative airspeed required; invalid pose rejected. Accepted correction resets age and status TRACKING. Prediction sets PREDICTING until age exceeds configured limit, then UNRELIABLE. No covariance, no explicit robust reacquisition after prolonged outage, no wind estimation. Not an EKF.

Artificial noisy pose test included an outlier at 5 s and dropouts 3–3.7 s and 6.5–7.8 s; plots demonstrated smoothing, outlier rejection and timeout. Exact numeric synthetic noise parameters not recovered.

### Module 11.2 — dynamic state estimation (implemented, two experiments reported)

`simulation/evaluate_dynamic_estimation.py` and `tests/test_dynamic_estimation.py` were provided in chat; actual experiment output confirms evaluator ran. Latest unit-test result for these new tests was not reported. Expected 15 tests cover conversion, yaw wrapping, geometry/lost handling, motion and invalid interval, linear/angular error, RMSE with missing/empty samples, records initialized/uninitialized and prediction between camera frames.

Evaluator reuses `reconstruct_state`, `create_record`, `save_records` from dynamic perception. `perception_to_measurement(result)` returns metric NavigationState only for full pose, converts yaw degrees to radians. `create_motion_measurement(previous,current)` uses previous simulated airspeed/gamma and wrapped yaw difference / dt: ideal simulated telemetry, not a real sensor model. Predict at 20 Hz; capture/correct at 10 Hz; no correction for geometry-only/lost. Record filtered states (yaw degrees), estimator status, age, accepted flag/counts, estimation latency. Compare raw/filtered RMSE on matched valid samples, separately report prediction-only errors. Mask UNRELIABLE in plots. Outputs `results/dynamic_estimation/<scenario>/measurements.csv` and `evaluation.png`; no video in this module. CLI `--scenario centered|combined`, `--no-display` supported in supplied code. Verify local copy.

## 6. Reported tests and experiments

### Unit tests

Recovered actual pytest transcript: **192 passed in 2.57 s**, Python 3.11.18 / pytest 9.2.0. This predates confirmation of new 11.2 tests; do not claim 207 passed. Counts by file:

| Test file (under tests/) | Passed |
|---|---:|
| test_camera_model.py | 15 |
| test_corner_detection.py | 13 |
| test_edge_detection.py | 10 |
| test_fixed_wing.py | 17 |
| test_guidance.py | 20 |
| test_hybrid_perception.py | 15 |
| test_line_detection.py | 13 |
| test_onboard_camera.py | 14 |
| test_perception_metrics.py | 10 |
| test_perspective_transform.py | 7 |
| test_pose_estimation.py | 15 |
| test_runway_generator.py | 9 |
| test_runway_geometry.py | 12 |
| test_state_estimator.py | 22 |

### Ground-truth-guided approach baseline

`python -m guidance.test_guidance --scenario <name>`. Initial distance 150 m, speed 15 m/s, roll/gamma 0; initial cross/alt/yaw below. Final distance negative indicates threshold crossed on a discrete step. All except too_high met the then-used approach criteria; this is not touchdown success.

| Scenario | Initial cross m / altitude m / yaw deg | Time s | Final distance m | Final cross m | Final altitude m | Outcome |
|---|---|---:|---:|---:|---:|---|
| centered | 0/15/0 | 10.05 | -.174 | 0 | 2.097 | pass |
| offset_right | 10/15/0 | 10.10 | -.155 | .034 | 2.101 | pass |
| offset_left | -10/15/0 | 10.10 | mirror | mirror | ~2.101 | pass |
| heading_error | 0/15/15 | 10.10 | -.451 | .020 | 2.073 | pass |
| too_high | 0/22/0 | 10.10 | -.211 | 0 | 2.767 | altitude fail |
| too_low | 0/8/0 | 10.05 | -.550 | 0 | 1.421 | pass |
| combined | 15/20/10 | 10.25 | -.456 | .079 | 2.513 | pass |

Desired threshold height approximately 2 m. Combined final yaw -.126 deg, roll -.038 deg, gamma -5.567 deg; centered gamma -5.115 deg. Inspect source for exact acceptance thresholds; do not adjust merely to make too_high pass.

### Dynamic perception (open-loop observation)

`python -m simulation.evaluate_dynamic_perception --scenario centered` (or combined). Outputs `results/dynamic_perception/<scenario>/approach.mp4`, `measurements.csv`, `evaluation.png`.

| Metric | Centered | Combined |
|---|---:|---:|
| Frames | 101 | 103 |
| Approach duration s | 10.05 | 10.25 |
| FULL_POSE / GEOMETRY_ONLY / LOST | 94/1/6 | 92/10/1 |
| Full pose % | 93.07 | 89.32 |
| Any detection % | 94.06 | 99.03 |
| Distance MAE / RMSE / bias m | .8057/1.1411/.7958 | .6927/.9364/.6820 |
| Cross MAE / RMSE / bias m | .0137/.0358/-.0137 | .0656/.0960/-.0191 |
| Altitude MAE / RMSE / bias m | .0507/.0713/-.0179 | .0934/.1487/-.0351 |
| Yaw MAE / RMSE / bias deg | .0038/.0147/.0034 | .0460/.0626/.0279 |
| Total mean / p95 ms | 72.55/80.66 | 73.37/79.63 |
| Throughput fps | 13.78 | 13.63 |

All frames within 100 ms in these runs. Centered last full pose at ~11 m, lost at 9.5 m, geometry at 8 m, lost from 6.5 m. Combined first geometry-only ~39.1 m, intermittent, sustained from ~10.7 m, lost at .3 m. Close-range visibility loss is expected as runway leaves camera FOV; cannot assume four corners always visible.

### Dynamic estimation (Module 11.2 latest results)

| Metric | Centered | Combined |
|---|---:|---:|
| Frames | 101 | 103 |
| TRACKING / PREDICTING / UNRELIABLE | 94/7/0 | 92/11/0 |
| Accepted / rejected | 94/0 | 92/0 |
| Max age s | .7 | .8 |
| Raw pose availability % | 93.07 | 89.32 |
| Estimator status availability % | 100 | 100 |
| Distance RMSE raw -> filtered m | 1.1411 -> 1.0978 | .9364 -> .9328 |
| Cross RMSE raw -> filtered m | .0358 -> .0235 | .0960 -> .0581 |
| Altitude RMSE raw -> filtered m | .0713 -> .0326 | .1487 -> .1004 |
| Yaw RMSE raw -> filtered deg | .0147 -> .0087 | .0626 -> .0553 |
| Prediction-only distance RMSE m | .0269 | .0638 |
| Prediction-only cross RMSE m | .0039 | .0074 |
| Prediction-only altitude RMSE m | .0093 | .0143 |
| Prediction-only yaw RMSE deg | .0263 | .0161 |
| Render mean / p95 ms | 34.518/38.447 | 33.680/37.648 |
| Perception mean / p95 ms | 15.765/18.875 | 16.684/21.716 |
| Estimation mean / p95 ms | .153/.204 | .157/.225 |
| Total mean / p95 ms | 50.435/54.736 | 50.521/58.407 |
| Within 100 ms % | 98.02 | 100 |

Centered improvement distance 3.79%, cross 34.51%, altitude 54.27%, yaw 40.58%; combined .39%, 39.46%, 32.45%, 11.63%. Two centered latency spikes ~112 and 158 ms. Combined prediction-only maxima distance .1645 m, cross .0153 m, altitude .0287 m, yaw .0174 deg. Last camera samples were before threshold crossing (~.6 m at 10 s centered, .3 m at 10.2 s combined).

Interpretation: filtering helps lateral/vertical noise, but systematic distance bias remains. Ideal motion inputs explain extremely small prediction errors. No timeout or innovation rejection exercised in these two dynamic runs (artificial 11.1 test did exercise them). Status availability is not proof of accuracy or reliability. Desktop timing is not Pi performance. User explicitly asked that noisy airspeed, wind, different runway types and other limitations be addressed later; agreed roadmap below.

## 7. Prior stopping point and design brief — Module 11.3

See §12 for the implementation and verified results. The original design brief below preserves the preceding handover.

The last user message before requesting this handover was “okay next”. Assistant introduced Module 11.3, explained feedback and comparison, and requested existing source files to avoid guessing APIs. No 11.3 implementation was delivered. The new local chat can inspect the repository instead of asking for uploads. An older `test_guidance.py` snapshot was recovered during this handover, so its known interface is below; still verify local source.

### Proposed deliverables (not created yet)

- `simulation/closed_loop_approach.py`: shared simulation runner with three navigation modes.
- `simulation/compare_closed_loop.py`: reproducible comparison, metrics and plots.
- `tests/test_closed_loop_approach.py`: integration and failure-path tests.
- `results/closed_loop/ground_truth/`, `raw_vision/`, `filtered_vision/`: proposed output organization; scenario subfolders may be appropriate.

### Three-mode experiment

1. `ground_truth`: perfect navigation state as ideal reference.
2. `raw_vision`: unfiltered full visual pose; no hidden true-state substitution.
3. `filtered_vision`: estimator prediction and correction, with explicit status/age checks.

Same dynamics, initial conditions, runway geometry, guidance configuration, integration rate and command scheduling for a fair comparison. Start with centered and combined; expand to all seven scenarios after basic integration works. The existing ground-truth controller runs at 20 Hz and camera at 10 Hz; the exact fair command-update policy for raw/filtered modes has not yet been agreed. Explicitly document whether commands are held between frames and how long a raw observation is usable. Do not confuse a held observation with a fresh observation. Define behavior on missing/invalid measurements before implementation. A simulation-only fail-stop with a recorded reason is preferable to silent ground-truth fallback; it is not a real aircraft abort procedure. No hardware communication or actuation in this module.

### Known integration interfaces from recovered snapshots

`guidance.test_guidance.simulate(scenario_name, config=None, dt=0.05, max_time=30.0)` returns `(history, final_state, status, time)`. Constructs `AircraftState(distance_m, cross_track_m, altitude_m, airspeed_mps, roll_rad, gamma_rad, yaw_rad)` and `FixedWingAircraft(state=initial_state)`. `ApproachController(config)`; `GuidanceMeasurement(distance_m=..., cross_track_m=..., altitude_m=..., yaw_deg=...)`; `command, debug = controller.compute_command(measurement)`; `aircraft.step(command, dt=dt, method="rk4")`. `aircraft.state` provides degree properties `roll_deg`, `gamma_deg`, `yaw_deg`. History keys `time`, `distance`, `cross_track`, `altitude`, `airspeed`, `roll`, `gamma`, `yaw`, plus debug. Existing termination statuses TIMEOUT, GROUND_CONTACT, THRESHOLD_REACHED; ground contact takes precedence. Existing history records pre-step states, so final threshold state must be recorded separately or appended explicitly in new evaluator.

`simulation.evaluate_dynamic_perception.reconstruct_state(row)` converts degree fields back to radians. `renderer=OnboardRunwayRenderer()`; `camera=OnboardCamera(renderer)`; camera intrinsics `renderer.renderer.camera.K`; `perception=HybridPerception(camera_matrix=K, config=PerceptionConfig(runway_length=150., runway_width=15.))`; `image=camera.capture(state)`; `result,debug=perception.process(image)`. Existing helpers `create_record(row,result,debug,render_ms,perception_ms)`, `draw_overlay(image,result,record)`, `save_records(records,output_path)`, `print_metrics`, `plot_evaluation`. Record fields include true and estimated distance/cross/altitude/yaw, mode, pose/geometry status, reprojection RMSE, render/perception/total timing. Missing metric pose is NaN, not zero.

Inspect `simulation/evaluate_dynamic_estimation.py` for latest conversion and logging helpers. Do not reuse its precomputed trajectory as the feedback trajectory: each mode must evolve its own simulated state based on its own guidance outputs. Ideal simulated motion inputs remain an explicitly labeled baseline assumption. For 11.3, truth may generate ideal telemetry but must not directly supply the four navigation fields to raw/filtered guidance. Audit the data path and test it.

### Metrics and outputs

Record top-down and side-view trajectories, true and estimated navigation states, commands, perception mode, estimator status/age, timing, termination reason, final threshold state. Compare cross-track RMSE, final cross-track and heading errors, altitude/glide-path error, command variation/smoothness, detection and estimator availability, latency, completion/failure. Use matched or clearly defined evaluation intervals; do not reward a run that stops early simply because it has fewer errors. Compare threshold arrival criteria separately from termination status. Threshold crossing is not landing success. Include failure cases, not only successful runs.

### First actions in the local chat

1. Inspect repo tree, README, Git status/log, actual `guidance/controller.py`, `guidance/test_guidance.py`, `dynamics/aircraft_state.py`, `dynamics/fixed_wing.py`, `camera/onboard_camera.py`, `simulation/onboard_renderer.py`, `perception/hybrid_perception.py`, `estimation/state_estimator.py`, `simulation/evaluate_dynamic_perception.py`, `simulation/evaluate_dynamic_estimation.py`, relevant tests. Verify exact signatures, signs, config, command fields and existing acceptance criteria.
2. Run current unit suite and verify 11.2 tests/results; report actual outcomes. Do not assume the old 192-pass result is current.
3. Explain the 11.3 integration design and timing/measurement policy; implement incremental simulation-only runner and tests. Check that vision modes cannot consume true navigation state, missing data are handled explicitly, and termination records are correct.
4. Run centered and combined for all modes, examine plots and metrics, discuss failures and only then proceed. Do not tune solely to force successful outcomes. Preserve reproducibility and report any changes from the agreed baseline.

## 8. Known limitations and unresolved issues

- Synthetic environment is simplified, mostly clean marked runway, fixed dimensions, known camera intrinsics. Real texture, illumination, shadows, glare, motion blur, vibration, rolling shutter, occlusion, worn markings and background clutter are not validated.
- Four-corner pose fails near threshold and under partial visibility. Geometry-only gives useful image alignment but not automatically metric distance/altitude/yaw. Need observability analysis and alternate cues. Monocular metric scale requires known geometry/calibration or other measurements; an arbitrary unmarked road cannot be assumed to provide it.
- Positive distance bias (~0.7–0.8 m mean) persists after filtering; investigate corner localization, geometry and calibration rather than merely increasing smoothing.
- No wind model in current baseline. Ground velocity = air-relative velocity + wind velocity; airspeed and yaw cannot alone predict ground-relative position in wind. Need wind/gust modeling and ground-velocity information, with appropriate coordinate transforms.
- Ideal airspeed/gamma/yaw-rate inputs in current estimator; no realistic noise, bias, latency, asynchronous timestamps or sensor dropout model. Prediction-only results are optimistic. Flight-path angle is not pitch; angle of attack matters.
- Fixed gains and fixed innovation gates, no uncertainty propagation/covariance, no robust reinitialization/reacquisition policy after prolonged loss. One-second timeout experimental, not a certified limit. Consider EKF or other uncertainty-aware estimator only after requirements and baseline comparisons; not implemented.
- Current dynamic runs did not exercise long outage or rejection. Need explicit stress tests, outliers, false positives, sustained loss, stale measurements and latency spikes.
- No closed-loop vision performance yet; estimation RMSE does not guarantee stable control. Noise may cause oscillation, bias persistent error, filtering lag.
- Ground-truth too_high case fails altitude criterion. Do not hide this baseline limitation.
- Simplified dynamics not identified from actual aircraft. No verified flare/touchdown/ground roll, wind envelope, stall protection, actuator response or aircraft-specific safety envelope.
- No real recorded landing video validation, Pi benchmark, camera calibration, actual ArduPilot Plane integration, SITL evidence or flight testing demonstrated. No quantitative real-world acceptance criteria agreed yet.
- Exact module 4–10 numbering, latest commit, current dependency versions and new 11.2 unit-test outcomes require local verification.

## 9. Development roadmap (agreed provisional ordering)

| Phase / module | Work | Status |
|---|---|---|
| Phase 1 / through 11.2 | Synthetic scenes, CV, pose, dynamics, guidance baseline, camera, hybrid perception, estimator and dynamic evaluation | Implemented baseline; limitations above |
| 11.3 | Vision-based closed-loop approach simulation; truth/raw/filtered comparison | Implemented, evaluated, and committed |
| 11.4 | Baseline comparison and failure handling, systematic stress cases | Implemented, evaluated, and committed |
| 11.5 | Simulated terminal approach and landing phases; distinguish approach, flare, touchdown, ground roll | Published at a18a6d7 |
| 12.1 | Wind and gust modeling | Implemented and evaluated, pending review |
| 12.1A–G | Measured velocity, wind compensation, prediction, paired evaluation and terminal feasibility | Simulation implementation evaluated, see §16 |
| 12.1H–J | Camera coverage, GPS recovery, bounded retry and kinematic flare alignment | Evaluated in simulation, see §17 |
| 12.2 | Sensor noise, bias, latency, dropout, asynchronous timing | Published at b484694 |
| 12.3 | Uncertainty-aware estimation and robust loss/reacquisition | A–I evaluated, see §§19–21 |
| 12.4 | Different runway/surface types and environmental conditions | Pushed at cd3fe41, see §22 |
| 12.5 | Monte Carlo and robustness evaluation | Simulation and tracking experiments evaluated, see §§23-25. Operating envelope unresolved |
| 12.6 | Approach safety and recovery validation | A-G simulation experiments complete. Timing requirement unmet. See §§26-27 |
| 13.1 | Actual recorded aircraft landing videos | A-I implemented, draft evaluation pending human review. See §§28-30 |
| 13.2 | Detector improvements based on real data | A-H classical experiment, I.0 compute benchmark and I mask editor and J dataset intake implemented. See §§31-35 |
| 13.3 | Camera calibration and mount characterization | Planned |
| 13.4 | Raspberry Pi performance benchmarking | Planned |
| 13.5 | ArduPilot Plane SITL and telemetry/interface investigation | Planned |
| 14.1 | Ground and hardware testing | Planned |
| 14.2 | Live read-only shadow mode during manual landings | Planned |
| 14.3 | Compare proposed corrections and synchronized flight logs | Planned |
| 14.4 | Independent technical/safety review | Planned |
| 14.5 | Controlled experimental vision-based flight trials only if independently approved and prior gates met | Conditional future work |

Roadmap numbering is provisional and can be refined based on results; do not skip validation gates. Surface work should include marked asphalt/runway, athletic-track appearance, unmarked tarred surface and grass as feasible. Marker-assisted detection may be a research baseline, not an assumption that all sites have markers. LARD dataset was mentioned as a possible resource, not downloaded or validated. Keep real dataset acquisition, calibration and evaluation separate from simulation truth.

## 10. Validation and safety requirements

The user explicitly agreed to this order: **actual recorded aircraft landing videos -> live read-only shadow testing during manual landings -> only afterward consider full vision-based flight testing**. Simulation and SITL/ground testing support these gates; they do not replace real-data validation.

- Recorded videos: test detection, temporal continuity, false positives, loss, latency and estimated corrections. Metric pose accuracy needs calibration, known scene geometry and independent ground truth (instrumented/synchronized logs or reliable labels). Video alone cannot prove control performance. Keep representative holdout data and document conditions.
- Shadow mode: qualified pilot remains in manual control; companion system reads camera/telemetry and logs estimates and hypothetical corrections only. No actuator/control commands, mode changes or automatic takeover. Compare synchronized estimates/corrections with independent flight logs and expert assessment. Establish safe mounting, power isolation and logging before testing.
- Full flight experiments are conditional, not an automatic next step. Require independent qualified review of aircraft, software, interfaces, failure handling, human override, site, operating envelope, applicable rules/permissions and test plan. Use authorized designated test areas away from uninvolved people, vehicles and buildings. Active campus roads and athletic tracks are not appropriate test sites merely because they resemble candidate surfaces. Do not infer legal approval.
- ArduPilot remains responsible for low-level stabilization in the eventual architecture. Real control authority, transition/abort behavior, watchdogs and fail-safe integration require separate verified design and review. Simulation fail-stop is not a physical flight fail-safe. No direct hardware control in Module 11.3.
- Define quantitative acceptance criteria before each real-world stage with qualified reviewers, including accuracy, availability, false-positive rate, latency/staleness, environmental envelope and failure behavior. No numeric real-world thresholds have been agreed. Do not reuse synthetic thresholds as safety limits.

## 11. Provenance and handover completeness

This handover uses the prior project discussion, reported terminal outputs and recovered snapshots of `test_guidance.py`, `state_estimator.py`, `hybrid_perception.py`, `evaluate_dynamic_perception.py`, `geometry_evaluation.csv` and a pytest transcript ending in 192 passed. The cloud conversation did not have the live local repository. Some older module descriptions and 11.2 evaluator details are recovered from discussion rather than freshly inspected source. No tests were rerun during handover. Treat the local code as authoritative if discrepancies arise, report them, and update this document after verification. Do not invent historical results or missing specifications.

## 12. Module 11.3 implementation and local verification

- `simulation/closed_loop_approach.py` implements `run_approach`, `NavigationMode`, and per-tick `ApproachSample` records. Each mode starts from the same scenario initial condition and independently evolves a `FixedWingAircraft` using the existing controller and RK4. The reference input is simulator truth. The vision inputs are the validated full metric pose or the estimate initialized and corrected from those poses. The image processor receives BGR pixels only. Ideal simulated airspeed, flight-path angle and yaw-rate telemetry goes to the filter. Scene runway dimensions and camera intrinsics are shared with perception.
- All modes compute commands on the 20 Hz grid. The camera is sampled at 10 Hz. Raw pose is held between camera slots and invalidated at the next slot if a usable full pose is absent. The filter predicts over elapsed tick timestamps, corrects on valid full pose and observes its existing prediction timeout and gates. Geometry-only data does not enter metric guidance. Missing, unreliable or out-of-domain navigation stops simulation with a recorded reason. Ground contact takes precedence over crossing the threshold. Each run includes the final state, without a further command.
- `simulation/compare_closed_loop.py` exports per-mode `approach.csv` files and comparison `summary.csv` and `evaluation.png` files under the ignored `results/closed_loop/` directory. Cross-track and glide-path RMSE use the shared elapsed interval ending at the earliest stop. Command variation is the sum of absolute increments for commands executed within that interval. Availability and latency use each run's own camera or estimator ticks. Threshold criteria are evaluated separately using the original limits of 1 m cross-track, 5° heading and roll, and 0.75 m from target height. Optional `--outage START_S END_S` suppresses camera slots in that half-open interval.
- `tests/test_closed_loop_approach.py` adds 23 cases covering legacy baseline equivalence, image-only vision input and command response, actual renderer/perception execution, cadence, held pose, invalid or absent pose, gates, timeout boundary, termination priority and configuration. In the `uav-landing` Python 3.11.18 environment, `python -m pytest -q tests` gave **230 passed in 6.31 s**. Unscoped discovery gave **230 passed and two pre-existing fixture errors** in the interactive `perception/test_corners.py` and `perception/test_pose.py` scripts. Before 11.3 edits, unscoped discovery yielded 207 passes and the same two errors, verifying the 15 Module 11.2 tests.
- Repository audit at `7e06b12` on `main`, tracking `origin/main`: the 11.2 evaluator and its tests were tracked, but the estimator package, its dedicated tests and this context file started untracked. Include the estimator runtime files in a publication so that a clean checkout can import them. The README checklist is stale and `requirements.txt` is empty. The local Conda launcher produced a Windows DLL relocation error, so verification invoked the environment's `python.exe` directly.

Nominal centered and combined runs both reached the threshold with ground truth and filtered vision and met the simulated arrival limits. Raw vision stopped at 9.20 s on the first unavailable full pose, respectively 12.52 m and 15.24 m before the threshold. Filtered threshold heights were 2.163 m and 2.575 m, compared with 2.097 m and 2.513 m in the truth reference. Filtered cross-track errors at crossing were 0.004 m and 0.078 m. Centered and combined filtering accepted 93 and 92 poses respectively, rejected none, and commanded through maximum observation ages of 0.70 s and 0.80 s.

Across all seven nominal scenarios, ground truth and filtered vision each crossed seven thresholds and met the arrival limits in six. The `too_high` threshold heights were 2.767 m and 2.807 m respectively, above the 2.75 m upper limit. Raw vision stopped before the threshold in all seven, including at 3.20 s in `heading_error` and 2.60 s in `too_high`. In centered, summed absolute bank-command increments over 0–9.20 s were 14.02° raw and 3.34° filtered, while both vision modes had approximately 0.54 m glide-path RMSE over that interval.

The centered 3–5 s injected camera outage stopped raw guidance at 3.00 s and filtered guidance at 3.95 s. The last accepted pose was at 2.90 s. The filter commanded at 3.90 s and stopped on the next tick at observation age 1.05 s. Truth guidance completed its usual trajectory.

The closed-loop comparison demonstrates that model-based prediction can bridge late visual pose loss under clean, still-air simulation with ideal telemetry. It also exposes sensitivity to the raw-mode loss policy and the detector's four-corner requirement. The desktop timing fields measure computation without modelling processing delay in simulated time. Existing limitations around pose bias, wind, realistic sensor behaviour, partial visibility and estimate confidence remain. After user review, the next step is Module 11.4, systematic comparison and failure injection, including intermittent loss, outliers, and recovery policy. Flare, touchdown, hardware integration and flight validation remain later stages.

## 13. Module 11.4 failure experiments and recovery policy

Module 11.3 was committed at `e5d7a9a` on `main`, tracking `origin/main`. Module 11.4 preserves the original guidance gains, estimator gains and gates, camera cadence, and still-air dynamics.

- `simulation/evaluate_approach_failures.py` defines six deterministic cases and runs all three modes on the same initial condition. The nominal case has no injected fault. Intermittent loss drops camera slots at 3.0, 3.2, and 3.4 s. Short loss drops six slots from 3.0 through 3.5 s. Sustained loss drops slots from 3.0 through 4.4 s while the run remains active. The two single-frame cross-track offsets at 3.0 s are +8 m and +1.2 m.
- `simulation/closed_loop_approach.py` applies the optional experiment hook to detector results, supplies no truth fields to the hook, and logs fault labels. The pose quality fields are retained for bias experiments so the innovation gate sees a believable input. A current pose can correct a prediction through the inclusive configured deadline. An expired prediction cannot be revived by a pose arriving on the same tick. The final sample records navigation unavailable and issues no command. Raw vision retains the first-missed-slot stop policy.
- `estimation/state_estimator.py` allows a 1 ps floating-point tolerance at its inclusive time boundary, consistent with the runner. `simulation/compare_closed_loop.py` exposes the run CSV writer for reuse. Results are ignored under `results/approach_failures/<scenario>/<case>/` and include three run CSVs, a summary and an evaluation plot. The harness drops delivered measurements after perception, so dropped results can still have measured rendering and perception times.
- `tests/test_approach_failures.py` adds eight cases covering measurement transformation, intermittent and short loss, recovery, raw stop, truth isolation, large and plausible outliers, and returning poses at and beyond the deadline. `python -m pytest -q tests` in `uav-landing` reported **238 passed in 13.12 s**.

Both centered and combined completed all six cases with truth. Filtered vision met the threshold criteria in five of six in each scenario. The first accepted clean corrections after intermittent and short loss were at 3.50 s and 3.60 s respectively. In sustained loss, raw stopped at 3.00 s and filtered stopped at 3.95 s, at 1.05 s of observation age. Raw completed none of the experiments and stopped at 3.00 s in every loss case.

Both filtered runs rejected the +8 m outlier and corrected on the next clean frame at 3.10 s. In centered, raw commanded −17.22° bank on the outlier frame and filtered commanded +0.04°. Both filtered runs accepted the +1.2 m bias. At that tick, the filtered cross-track input error versus truth was +0.41 m centered and +0.37 m combined. The centered filtered bank changed from +0.02° in the nominal run to −0.88° in the biased run at the same tick. These cases show why consistency with the predicted state cannot establish visual correctness. A persistent or correlated false pose, realistic telemetry, and recovery after a stop remain unevaluated.

After review, Module 11.5 starts with defining simulated terminal approach phase transitions and measurable flare and touchdown outputs. No real command or flight qualification follows from these experiments.

## 14. Module 11.5 simulated terminal landing

Module 11.4 was committed at `12e3edf` on `main`, tracking `origin/main`. Module 11.5 adds a separate simulation reference through ground stop. The original Module 11.3 and 11.4 approach runners retain their threshold endpoint and their sensing rules.

- `simulation/terminal_landing.py` implements `run_terminal_landing`. It takes the completed approach, interpolates its threshold event using the adjacent samples and wrapped yaw, and starts the existing RK4 aircraft model at the threshold. Terminal descent uses a 15 m/s and −5° target. The first dynamics tick at or below 0.8 m starts flare, commanding 12 m/s and −2°. Both airborne phases command zero bank. Terminal uses true simulated altitude. There is no terminal vision or heading-hold controller.
- At a zero-height crossing, the airborne state and time are interpolated within the step. Touchdown is classified separately from approach criteria and rollout. The runway footprint, sink rate (1.2 m/s default limit), heading and bank (5° defaults) are checked at contact. Valid contact starts a fixed-heading ground model with initial speed equal to the still-air horizontal speed at contact and 2 m/s² constant deceleration. The model solves for the first runway boundary along the rollout heading and records a stop or an exit at the corresponding event time. Rejected handoffs, airborne timeouts, outside-runway contact, and touchdown limits have separate outcomes. Prior threshold criteria remain a diagnostic, so a high crossing can still start the terminal model.
- `simulation/evaluate_terminal_landing.py` exports approach and terminal CSVs, summaries, and phase plots to ignored `results/terminal_landing/<case>/<scenario>/`. It supports all seven existing scenarios, a 40 m runway, a 0.1 m late-flare trigger, and a separate 0.2 m/s sink-limit experiment. `tests/test_terminal_landing.py` adds 16 test cases covering handoff and contact events, rollout distance and edge exits, invalid inputs, and phase failures. `python -m pytest -q tests` in `uav-landing` reported **254 passed in 6.54 s**.

All seven nominal truth-guided cases stopped on the 150 × 15 m simulated runway. Touchdown positions were 20.25–32.25 m past the threshold, sink rates were 0.726–0.783 m/s, and final positions were 67.55–79.93 m past the threshold. Centered touched down at 26.42 m with 0.747 m/s sink and stopped at 73.59 m. Combined touched down at 30.25 m with 0.773 m/s sink and stopped at 77.79 m. `too_high` still failed the original threshold-height criterion, then touched down and stopped farthest along the runway.

In centered, the 40 m runway kept the same touchdown but ended the rollout at 40.00 m with 11.59 m/s remaining. Lowering the flare trigger to 0.1 m produced contact at 23.92 m with 1.254 m/s sink and failed the original 1.2 m/s touchdown limit. Lowering only the acceptance limit to 0.2 m/s also rejected the nominal contact, as expected.

The model is still-air, truth-based and point-mass. It does not model stall, lift changes in ground effect, landing gear contact dynamics, bounce, tire forces, steering, or an aircraft-specific braking envelope. The sampled flare trigger and the linear contact interpolation are numerical approximations. All values are simulation parameters. After review, the next step is Module 12.1: define runway-frame wind and gust inputs, distinguish ground-relative velocity from air-relative velocity, and run a reproducible still-air and wind comparison.

## 15. Module 12.1 horizontal wind baseline

`dynamics/wind.py` defines WindProfile with steady runway-forward and rightward velocities plus a finite sin² gust. `dynamics/fixed_wing.py` samples wind at Euler or RK4 stage times. Positive forward wind decreases remaining distance faster. Wind affects horizontal translation only. `simulation/closed_loop_approach.py` stores the profile on ApproachRun without feeding it to navigation. `simulation/terminal_landing.py` continues on the absolute simulation clock, computes horizontal ground speed and track and uses contact track for constant-deceleration rollout. Terminal continuation always uses simulated truth, including after a filtered approach. Earlier still-air descriptions refer to the historical baseline.

`simulation/evaluate_wind.py` writes per-case CSVs, summary and plots under results/wind/<scenario>/<mode>. Tested centered and combined ground truth plus centered filtered vision. Cases use calm, ±3 m/s along runway, +3 m/s right, and a +4 m/s peak right gust from 3–5 s. `tests/test_wind.py` adds 11 cases. The automated tests directory gave 265 passed in 13.65 s.

Centered truth reached the threshold in 10.05 s calm, 12.55 s headwind and 8.40 s tailwind. Heights were 2.10, 0.85 and 3.23 m respectively. Both steady along-wind cases failed the existing height limit. Crosswind ended 8.18 m right with yaw −11.54° and track +0.04°, outside the 7.5 m half-width. Both truth crosswind cases had invalid terminal handoffs. Centered filtered headwind stopped at 12.30 s with estimated distance −0.065 m and true distance 2.94 m. Filtered crosswind exceeded the correction deadline at 10.15 s. Calm, tailwind and gust filtered approaches reached the threshold.

This tests existing uncompensated guidance and estimation. No wind estimation, aerodynamic gust loading, vertical wind, or ground wind forces are modeled. After review, begin 12.2 with configurable simulated telemetry imperfections and timestamped measurements against the ideal baseline.

## 16. Module 12.1A–G wind compensation

The comparison is opt-in through run_approach(compensate_wind=True). Legacy calls use the original controller. The approach model uses horizontal, zero-sideslip wind with no aerodynamic gust loading.

- A/B. guidance/wind_guidance.py defines VelocityMeasurement, north/east rotation into runway axes, and instantaneous wind estimation from measured ground velocity minus horizontal air velocity projected with navigation yaw. simulation/closed_loop_approach.py generates ideal synchronous runway-frame velocity at 20 Hz. Only the measurement enters the compensated controller. The profile and its future values remain simulator inputs.
- C/D. wind_command computes desired track from the existing lookahead law. Project estimated wind normal to that track and solve the crab correction asin(−w_perpendicular/H), where H is horizontal airspeed. Feedforward descent uses asin(−forward_ground_speed*tan(glide_angle)/airspeed). Scaling altitude feedback by forward speed divided by nominal speed approximates constant convergence per metre. This changed the combined truth tailwind height from 2.86 m in the initial compensated experiment to 2.61 m. Re-evaluation on independent disturbances remains necessary.
- E. estimation/state_estimator.py optionally integrates the previous measured ground velocity for horizontal prediction. Existing vertical prediction, correction gates and age limits continue to apply. simulation/compare_closed_loop.py excludes nested velocity from its generic CSV serializer.
- F. dynamics/wind.py supports ordered (seconds, forward m/s, right m/s) samples, linear interpolation, constant endpoint extension and superimposed steady wind and sinusoidal gust. simulation/compare_wind.py compares paired runs in calm, ±3 m/s axial wind, +3 m/s crosswind, a gust, a reversal, a late shift and excessive crosswind. Run python -m simulation.compare_wind --scenario centered --mode filtered_vision. Results are under results/wind_compensation/<scenario>/<mode>. Earlier development trials used results/wind_comparison.
- G. Infeasible wind triangles, loss of forward progress and excessive required descent produce INFEASIBLE_PATH without another command. The summary preserves original yaw-based threshold criteria alongside a separate diagnostic using ground track with the same 5° tolerance. Terminal continuation uses the Module 11.5 truth model and keeps its original contact limits. A crabbed approach can therefore be track-aligned while failing contact heading. No rudder, sideslip, de-crab dynamics or physical abort procedure is implemented.
- tests/test_wind_compensation.py adds 16 checks including wind reversal causality, numerical prediction, both crosswind signs, renderer near-plane loss and infeasibility. Python 3.11 uav-landing automated suite: 281 passed in 7.77 s.

Centered truth headwind and tailwind crossing heights were 2.077 and 2.098 m. Crosswind error fell from 8.183 to 0.014 m, but contact heading failed. Under reversal, peak absolute cross-track fell from 4.66 to 3.81 m, with a larger leftward overshoot. In the 9 s late shift the aircraft still crossed 1.32 m right. Combined truth passed the track-based diagnostic in six of eight cases, including crosswind, and failed the late shift and excessive wind trials. These results use ideal velocity sensing and the original thresholds for diagnostic comparison only.

Final comparison contained 48 simulated runs (three scenario/mode pairs × eight cases × two policies). Centered filtered compensation met the original threshold checks in calm, headwind, tailwind, gust and reversal. Headwind recovered from INVALID_NAVIGATION to crossing at 2.143 m. Tailwind height improved from 3.370 to 2.173 m. In crosswind the filter expired 3.139 m short with 0.018 m lateral error. The late shift crossed 1.322 m right and the truth terminal continuation failed heading. The renderer can reject near-plane geometry in this case. The runner logs that specific exception as a lost frame and applies the existing estimator deadline. Excessive wind was rejected on the initial tick. The next review should address visual coverage during crab and rapid wind changes before accepting the wind envelope. Module 12.2 is pending user confirmation.

## 17. Modules 12.1H–J — visibility, recovery and terminal alignment

The isolated still-air 11.5 snapshot passed 254 tests and was pushed to origin/main at a18a6d7. The local wind model, compensation, and recovery work are pending user review together. The pre-existing requirements.txt edit is separate.

H. simulation/evaluate_visibility.py compares 70° and 90° horizontal fields of view with matching intrinsics, 1280×720 pinhole rendering, centered starts, and compensated filtered guidance. In 3 m/s rightward crosswind, the last accepted pose moved from 18.51 to 12.64 m before the threshold. Peak age fell from 1.05 to 0.85 s. The 70° run stopped 3.14 m short and 90° reached the threshold. In calm air both reached the threshold, with peak ages 0.70 and 0.50 s. These are independent simulated trajectories. Lens distortion, real camera selection and real flight performance remain open.

I. simulation/closed_loop_approach.py supports optional navigation monitoring and absolute start time. simulation/recovery.py provides RecoveryConfig, GPSFix, fly_circuit and simulate_mission. The experiment requests a go-around for observation age above 0.90 s or excessive track, cross-track or height error inside the final 20 m. These are provisional simulator choices. Navigation unavailable and invalid navigation also trigger the recovery path. Infeasible wind stops the experiment. The GPS recovery experiment uses ideal runway-frame position, altitude and track to fly a rectangular circuit with the existing dynamics and continuous wind clock. It requires a successful intercept and starts fresh visual estimation for a retry. Default one retry, zero for circuit only. GPS loss during recovery, ground contact, timeout and rejected intercept stop simulation. GPS_CIRCUIT_COMPLETE ends the experiment at re-entry, without an indefinite holding mode. GPS availability injection applies to the recovery leg. No real autopilot handoff, obstacle avoidance or physical fail-safe is implemented.

J. simulation/terminal_landing.py optionally separates body yaw from air course during flare with a first-order kinematic sideslip response (0.35 s time constant, 15° saturation). Body heading is course minus slip. Wheel-relative lateral speed is horizontal speed times sine of track minus body heading. The additional contact limit is 0.8 m/s in the experiment. The trajectory is unchanged by this kinematic adjustment. Rudder response, aerodynamic side forces, independent yaw dynamics, gear loads and realistic de-crabbing remain unverified. Terminal continuation uses simulator truth and the recovery monitor ends at threshold.

simulation/evaluate_recovery.py runs eight filtered trials at 90°. Calm and crosswind reached simulated ground stop on attempt one. In crosswind the modeled contact yaw changed from −11.62° to −1.31°, with 0.533 m/s side speed. A late shift aborted at 9.10 s and retried at 107.40 s. Camera loss from 4–7 s aborted at 4.85 s and retried at 102.95 s. Both second attempts reached simulated ground stop. Persistent loss ended after two attempts and a final circuit. Circuit-only ended after one approach. Injected GPS loss during recovery stopped with GPS_UNAVAILABLE. The 16 m/s crosswind produced INFEASIBLE_PATH. Logs and plots are in results/visibility and results/recovery. tests/test_recovery.py added eleven cases. Full tests directory: 292 passed in 8.95 s.

Next after review: Module 12.2, sensor noise, bias, latency and availability, including GPS quality through the handoff. Preserve the simulation-only validation gates and the open need for a coupled aerodynamic terminal model.

## 18. Module 12.2 sensor timing and errors

Module 12.1 through J was committed as 59236c5. The pre-existing requirements.txt edit remains separate. The ideal experiment path is preserved. simulation/sensors.py provides Channel, Stream, SensorConfig and a seeded mission-level SensorSuite. simulation/closed_loop_approach.py accepts a suite for compensated filtered guidance and simulation/recovery.py passes the same GPS history through handoff, recovery and retry. A repeated request on the same tick reuses the fix. Tests in tests/test_sensors.py cover timing, repeatability, invalid inputs, stale GPS, motion compensation and capture age. Full tests directory: 303 passed in 9.18 s.

The 20 Hz tick grid models integer sampling strides and delivery delays, independent seeded random drops and absolute outage windows. First available-at-start samples bypass latency on tick zero. Air, motion and camera channels restart on approach re-entry. GPS continues through the circuit. Ground velocity drives horizontal prediction. Noisy flight-path angle and coordinated yaw rate drive vertical and angular prediction. A delayed pose receives the integrated measured displacement since capture before correction. Its freshness clock uses capture time. The raw pose CSV fields refer to capture. Join telemetry.csv on time_s for the delivered pose stamp and sensor stamps. Stale motion channels stop guidance and invoke the existing recovery policy. The truth terminal model still begins at threshold.

simulation/evaluate_sensors.py compares six calm cases at seed 42 with a 90° camera. Timing settings are GPS 5 Hz with 100 ms delay, airspeed 10 Hz with 50 ms delay, motion 20 Hz and camera 10 Hz with 100 ms processing delay. Noise standard deviations are GPS position 0.5 m, velocity 0.15 m/s per axis, airspeed 0.2 m/s with +0.5 m/s bias, gamma 0.3° and yaw rate 0.4°/s. These are exploratory settings. First-attempt commanded-tick distance RMSE was 1.523 m ideal, 1.690 m timed, 1.568 m noisy. All three reached threshold at 10.05 s. Outages from 4 to 7 s triggered aborts at 4.85 s camera and 4.35 s airspeed, both followed by successful simulated retries. GPS loss halted at 4.25 s because recovery also lacked fresh GPS. Noisy crosswind reached threshold at 10.30 s. Reversal and late shift triggered track aborts at 9.05 and 9.30 s and completed on retry. Results under results/sensors/<wind>/<seed>/<case>. Commands: python -m simulation.evaluate_sensors and python -m simulation.evaluate_sensors --case noisy --wind reversal.

Single-seed trials cannot establish reliability. Limitations include tick quantization, fixed delays, simple Gaussian noise, instantaneous initial synchronization, idealized motion sensing, no full attitude or IMU error model, and ideal terminal feedback. Next after review is 12.3 uncertainty-aware estimation and reacquisition, retaining the stale GPS and visual age tests.

## 19. Module 12.3 first comparison

estimation/kalman_estimator.py adds optional KalmanConfig and KalmanEstimator for measured ground velocity only. simulation/closed_loop_approach.py and simulation/recovery.py pass the option through each attempt. Fixed gains remain the default. State order is distance, cross-track, height and yaw (metres, radians). With measured velocity as input, the transition and direct pose observation matrices are identity. Independent diagonal variances grow by Q dt. The delayed pose already includes measured displacement, and its approximate noise variance is R + Q age. Shared prediction/pose errors are unmodelled. The joint normalized innovation gate uses 13.28 for four components. After a capture gap of at least 0.4 s the first plausible residual is pending until another consistent residual arrives within 0.16 s. This does not refresh pose age. Existing timeout or excess standard deviation stops use of navigation. Restart requires a new attempt. All uncertainty parameters are provisional.

simulation/evaluate_kalman.py compares paired noisy seed 42 runs for calm, crosswind and gap (3–3.5 s camera outage). All six runs reached threshold on attempt one and stopped under the existing truth terminal model. Distance RMSE fixed vs Kalman in metres: calm 1.568 vs 1.762, crosswind 1.805 vs 1.766, gap 1.604 vs 1.765. Gap confirmation was pending at 3.60 s and accepted at 3.70 s with 0.10 s observation age. Kalman ±2 standard deviation distance coverage was 38.8%, 42.7%, 40.3% respectively. Mean raw distance error in the calm Kalman run was +0.152, +0.968 and +2.335 m for successive 50 m bands from 0 to 150 m. The filter is overconfident in distance. Next within 12.3: investigate pose bias against range and image features, calibrate on separate data and verify on held-out seeds and scenarios before considering changing the default. Tests in tests/test_kalman_estimator.py bring the tests directory to 315 passed in 9.25 s. Outputs under results/kalman/<seed>/<case>.

## 20. Module 12.3D–H calibration and default decision

D/E. simulation/calibrate_range.py generates 200 fit and 100 independent holdout views (seeds 731 and 947) with randomized distance, height, lateral offset and orientation. Of these, 191 and 99 respectively provided valid full poses. Exact projected corner controls through the existing PnP solver had maximum absolute distance error below 4e-13 m. Detected near edges averaged 1.41 px too narrow on holdout. This isolates the bias to image formation and corner extraction collectively. estimation/range_calibration.py subtracts 0.0001423086535497537 times squared measured distance for measured distances 10–160 m. The single coefficient was fitted by least squares on training data. Holdout pose distance RMSE fell from 1.674 to 0.504 m. The model applies only to the 90° synthetic 1280×720 camera with the default 150×15 m scene. simulation/closed_loop_approach.py preserves original raw logs and optionally corrects before sensor delivery. simulation/recovery.py forwards the option. estimation/kalman_estimator.py optionally uses interpolated training scatter (0.075, 0.348, 0.703 m at 25, 75 and 130 m) plus the delay variance. tests/test_range_calibration.py adds eight cases.

F/G. python -m simulation.evaluate_kalman --case validation reproduces the paired experiments in results/kalman_calibrated. Two unseen sensor seeds 101/202 × calm, crosswind and reversal × three estimators = 18 missions. First-attempt squared errors pooled over matched command ticks yield distance/cross-track/height RMSE in m and yaw RMSE in degrees: original fixed 1.750/0.113/0.077/0.0665, corrected fixed 0.213/0.107/0.073/0.0720, calibrated Kalman 0.250/0.130/0.071/0.0687. Kalman ±2σ coverage was 97.96%, 94.80%, 100% and 100% respectively. This is a small correlated sample. Simulated ground stops including retries: 5/6, 4/6 and 5/6 respectively. All three exhausted retries in reversal seed 202 when estimated distance became negative a few centimetres before true crossing. Corrected fixed also exhausted retries in crosswind seed 101. Keep these cases for threshold transition regression. The existing terminal model uses truth. Full tests directory: 323 passed in 9.21 s.

H. Retain original fixed gains as the general default. Neither candidate improved mission completion, and the correction is scene dependent. Keep calibrated modes opt-in. After review, Module 12.4 begins surface and lighting variation. Evaluate transfer before applying any synthetic calibration to new scenes. Investigate the estimated threshold transition separately without relaxing freshness limits.

## 21. Module 12.3I — sampled threshold transition

simulation/threshold_transition.py computes a predicted crossing offset from signed estimated distance divided by the previous measured forward speed. simulation/closed_loop_approach.py permits one held command at a positive-to-nonpositive crossing consistent with the measured forward motion over a tick of at most 50 ms. No accepted or rejected correction may cause that crossing. The Kalman distance standard deviation must be at most one tick of travel. This provisional condition has no calibrated probability guarantee. The original navigation value stays signed in logs. The controller checks feasibility at the threshold plane and the monitor checks the original navigation state including freshness. A further airborne tick before actual crossing ends guidance. Ground contact takes priority. The simulator alone interpolates the physical threshold for the existing truth-based terminal continuation. This is a simulation timing bridge, with no autonomous real-world handoff implied.

simulation/recovery.py enables the guard by default on monitored filtered missions. Standalone run_approach and historical simulation/evaluate_kalman.py comparisons retain the original policy unless enabled explicitly. Run python -m simulation.evaluate_kalman --case validation --transition for the 18 paired missions under results/threshold_transition. Four retries used the hold, all for one tick. Estimated crossings preceded physical crossing by 3.28 ms (101 crosswind corrected fixed) and 5.41, 7.37 and 4.74 ms (202 reversal fixed, corrected fixed, Kalman). First approach reasons matched all 18 earlier cases. Ground stops increased from 14/18 to 18/18 with ten first-attempt completions and eight retries. These are regression cases selected from known failures, with limited independent validation. tests/test_threshold_transition.py adds eleven cases. Full tests directory: 334 passed in 9.88 s. Next after review: Module 12.4 surface and lighting changes, starting with controlled synthetic appearance changes and auditing range calibration transfer.

## 22. Module 12.4 - Controlled synthetic surface and lighting evaluation

Implemented locally on main after 20f6dc2. Review pending. No physical control.

- simulation/surface_scene.py adds Scene, paint_texture and SurfaceRenderer. The existing simulation/camera_renderer.py now allows a border mode override. Replication extends the ground texture and uninterrupted road. Five known 150 by 15 m strips use marked asphalt and concrete, unmarked tar, straight track lanes and contrasting mown grass. Uniform vegetation and continuous pavement have no threshold. Daylight, reduced exposure, a ground-fixed shadow and synthetic haze are separate conditions. One fixed texture per run.
- perception/runway_segmentation.py adds segment_by_surroundings. perception/corner_detection.py and perception/hybrid_perception.py select it with PerceptionConfig(use_surroundings=True). The lower third of each outer eighth estimates vegetation using (2G-B-R)/max(B+G+R,1). Require both medians above 0.08, pixel index below 72% of the lower median and B <= G+5. These are synthetic heuristics. Existing corner/pose checks and geometry-only fallback remain. The detector gets images only. The baseline remains the default.
- simulation/evaluate_surfaces.py compares the same images, reports conditional and shared-view errors and runs separate filtered approaches. Run python -m simulation.evaluate_surfaces and python -m simulation.evaluate_surfaces --loop day in uav-landing. Outputs under ignored results/surfaces/41. Use --report to regenerate pooled.csv and availability.png from measurements.csv. tests/test_surfaces.py adds 19 cases. python -m pytest -q tests passed 353 tests in 17.03 s.

Measured with seed 41, 90 degree camera, seven ranges 7 to 150 m and two poses per range. Baseline / contrast full poses out of 56 each were asphalt 34/48, concrete 48/47, tar 22/45, track 0/48 and grass 0/44. Total 104 vs 232 of 280. Both had zero full poses on 112 negative views. Hazy tar regressed from 11 to 9 of 14. No contrast full pose at 7 m in 40 target views. On 100 shared successes raw range RMSE was 1.257 vs 1.338 m and lateral RMSE 0.150 vs 0.197 m. Offline Module 12.3 correction gave 1.009 vs 0.857 m range RMSE. Across all 232 contrast poses range RMSE fell from 1.461 to 0.907 m. Keep calibration opt-in.

Daylight centered still-air filtered approaches with ideal telemetry, fixed gains, monitoring and transition guard reached threshold on 3/5 baseline and 5/5 contrast strips. Both methods stopped at initialization on both controls. Grass contrast last tracked at 8.04 m, predicting with 0.50 s observation age at final guidance tick. This tests approach only. No flare, touchdown, GPS recovery or flight validation demonstrated here.

Limits include vegetation dependence, simplified materials, known dimensions, correlated images, close-range visibility and a single seed. A contrasting rectangle cannot establish landing-site identity. Next after user review is Module 12.5 Monte Carlo robustness evaluation. Include independent scenes, lighting, offsets, changing winds and imperfect sensors. Track false poses, time without measurements, aborts and threshold outcomes separately. Keep freshness limits and test difficult negatives before considering any default change.

## 23. Module 12.5A - First-attempt pilot

Module 12.4 pushed at cd3fe41. Module 12.5 started locally. simulation/monte_carlo.py and tests/test_monte_carlo.py add a stratified pilot. Run python -m simulation.monte_carlo --seed 125 --blocks 1. Each block includes five targets and two controls, random lighting and texture, lateral offset within 2 m, yaw within 5 degrees and a noisy sensor case. Wind components independently sampled within +/-3 m/s every two seconds are linearly interpolated with an additional lateral gust up to 2 m/s. These are experimental ranges. The contrast detector and fixed gains are used with the original monitor and transition guard. Inputs and per-attempt logs live in ignored results/monte_carlo/125_1. Full tests directory passed 360 tests in 21.61 s.

Seed 125 gave three GO_AROUND decisions (asphalt stale correction at 4.85 s, concrete and track unstable final track at 8.55 and 8.70 s). Tar and grass crossed but exceeded the 5 degree absolute roll and yaw criteria respectively (-6.17 and +7.05 degrees). Both controls stopped at initialization with zero recorded false poses. No retry, circuit or touchdown tested. One draw per surface cannot rank surfaces or estimate operational reliability. Next 12.5B should replay these cases with matched disturbances, compare heading, ground track and bank at arrival, and audit the monitor versus the scoring criteria before scaling up or changing limits.

## 24. Module 12.5B-G - Matched arrival monitoring and GPS recovery

B. Seed 125 repeated all original first outcomes. On grass the last measured ground track was 1.73 deg and estimated heading 7.06 deg. On tar bank reached -6.17 deg. The existing monitor checks track and lateral and vertical stability but the evaluation also requires heading and bank within 5 degrees each. Keep the original score, including lateral error within 1 m and height within 0.75 m of 2 m.

C. simulation/closed_loop_approach.py adds arrival_guard=False. simulation/arrival.py checks after the normal monitor, requiring simulated sensors. Infer bank as atan(yaw_rate * airspeed / gravity) from coordinated turn dynamics. For estimated seconds to threshold within one roll time constant (0.5 s), solve the exponential roll response with held command and integrate heading with Simpson quadrature. Abort on projected absolute bank or heading above 5 deg. No truth supplied. No change to guidance gains, estimator, freshness limits or default behavior. Tar and grass now abort at 9.55 and 9.90 s. Only about 7 m remained. This is a late warning. There is no validated minimum go-around height or time margin.

D. simulation/robustness.py uses the same scene and continuous GPS and mission clock through fly_circuit, resetting approaching sensor queues per SensorSuite.begin_approach. One retry maximum, then a final circuit if possible. GPS loss terminates the simulation without a fallback. Wind samples extended every 2 s to 362 s. Initial gust and timed outages are single events, not repeated during retries. Controls are scored separately and never used for decisions. Only the candidate runs recovery. No causal comparison of retry policies or simulation of touchdown here.

E-F. From uav-landing run python -m simulation.robustness with each argument set below, then python -m simulation.robustness_report results/robustness/<folder>. The report verifies matching first trajectories and telemetry through divergence and writes paired.csv, rates.csv and outcomes.png. Scenario inputs, individual approaches, telemetry and circuit logs remain ignored. 98 paired scenarios, 262 attempts including 78 control attempts with zero recorded poses or approach commands. GPS circuit commands are separate.
- --seed 125 --workers 6 (125_1). Five target replays. Baseline two crossings outside limits. Candidate five aborts, four retries, zero accepted.
- --seed 126 --blocks 8 --workers 8 (126_8). Forty independent stress targets. Baseline one accepted, one outside. Guarded one accepted, 18 go-arounds and 21 navigation losses. 23 retries yielded one additional accepted arrival. Final outcomes 2 accepted, 19 circuits complete, 12 GPS unavailable, 7 reentry rejected.
- --seed 127 --nominal --workers 3 (127_1_nominal). Noisy delayed sensors, calm daylight, centered. Both accepted all five targets.
- --seed 128 --blocks 4 --moderate --workers 6 (128_4_moderate). Diagnostic subset generated separately with half-amplitude wind and no scheduled outages. Baseline 4 accepted, 2 outside, 14 aborts. Guarded 3 accepted, 17 aborts, 5 accepted on retry. Trial 0014 baseline passed at 4.94 deg bank yet candidate aborted and passed on retry. Final 8/20 accepted and 12 circuits complete.

G. tests/test_robustness.py covers replayed measured inputs, dynamics, boundaries, audit failures, missing GPS and retry cap. Full tests directory 377 passed in 15.56 s. Zero guarded out-of-limit crossings observed. Few crossings, uneven exposure, different populations and conservative aborts preclude envelope claims. Descriptive approximate Wilson 95% intervals for accepted missions are 1.4-16.5% stress and 21.9-61.3% moderate. Do not promote the guard. Next after review: investigate early stability and go-around feasibility, track failures with matched wind and outages, and GPS-denied termination before treating recovery as reliable. No roadmap change or authorization for hardware. Module 13.1 recorded video validation remains pending.

## 25. Module 12.5H-L - Variable-wind lateral tracking and GPS scatter

User priority is GPS measurement error with continuous availability. Preserve older outage tests. No assumption of fault-free GPS in physical use. Simulation only. Neither projected arrival nor new feedback is enabled by default.

H. Seed 128 first attempts under the previous guard had twelve unstable-track aborts. Ten exceeded the estimated 1 m lateral tolerance and two exceeded 6 degrees of measured track. Several already exceeded the lateral limit on entering the 20 m gate. The preceding 40 m lookahead gives a relatively slow response to changing wind. Preserve the official simulated arrival test and flight-path guidance.

I. guidance/lateral_prediction.py implements LateralPrediction.compute. simulation/closed_loop_approach.py accepts an optional lateral parameter only with arrival_guard, monitoring and simulated sensors. Positive e (m) is right of centerline, v (m/s) is lateral ground velocity, a (m/s squared) is lateral acceleration. Estimate a from measured airspeed times measured yaw rate (rad/s), advance the GPS lateral velocity by its actual age times a. Assumes small yaw and flight-path angles, nearly fixed airspeed and locally constant wind during delay. With e'=v, v'=a and tau*a'=u-a, substituting u=-ke*e-kv*v-ka*a gives tau*s^3+(1+ka)*s^2+kv*s+ke. Matching tau*(s+p)^3 gives ke=tau*p^3, kv=3*tau*p^2, ka=3*tau*p-1. p=1.4 per second is an experimental choice. Convert desired acceleration u to bank atan(u/g). Cap magnitude at the smaller of the original bank limit and 4 deg plus 12 deg per second of time remaining beyond one roll time constant. This is a command envelope, not a guarantee about actual bank. Original longitudinal control and feasibility checks retained.

J. For 0 < T <= 1 second before reaching the 20 m gate, approximate e(T)=e+v*T+a*L+u*(T^2/2-L), with L=tau*T-tau^2*(1-exp(-T/tau)). Flag a projected miss when even full bank under this local model cannot enter the +/-1 m corridor. An optimistic bound ignores wind changes and the taper. Keep all previous checks active. simulation/recovery.py exports evaluation-only true distance and height at GPS circuit ticks. simulation/tracking_report.py measures minimum height and distance at that minimum during simulated climb. These labels never enter guidance. No ground clearance, propulsion or obstacle validation.

K-L. simulation/evaluate_tracking.py runs matching sensor seeds, initial conditions, wind histories, textures and bounded GPS retries for both policies using simulation/robustness.py. Profiles use continuous 5 Hz GPS with 0.1 s nominal delay after startup. Report compares mean of per-trial first-attempt cross-track RMS errors using each pair's common time span. Separate stats for first attempt, one retry, crossing outside criteria and no-threshold controls. Paired controllers diverge after commands. Recovery sensor streams can therefore have different durations. tests/test_lateral_prediction.py covers pole matching, delayed velocity, bounds, numerical integration, sampled recovery minima and positive and negative scene integration.

Measured results. Run python -m simulation.evaluate_tracking with --seed 128 --blocks 4 --workers 8 --profile moderate, then --seed 129 --blocks 2 --workers 5 with each of --profile moderate, --profile scatter and --profile full. Run python -m simulation.tracking_report results/tracking/128_4_moderate results/tracking/129_2_moderate results/tracking/129_2_scatter results/tracking/129_2_full. Generated data ignored. Each line below gives guarded previous vs feedback candidate.
- Replay 128 moderate. 3 vs 13 first and 8 vs 19 final accepted among 20. Mean paired RMS 0.837 vs 0.633 m. All 53 previous guarded attempt records matched the earlier end states and outcomes checked.
- New seed 129 moderate. 3 vs 5 first and 5 vs 7 final among ten. RMS 0.802 vs 0.596 m.
- Same seed 129 scatter. GPS position standard deviation 1.0 instead of 0.5 m, velocity 0.30 instead of 0.15 m/s. 2 vs 4 first and 4 vs 6 final among ten. RMS 0.829 vs 0.620 m.
- Same seed 129 full wind, ordinary GPS noise. 0 vs 1 first and 0 vs 2 final among ten. RMS 1.422 vs 1.050 m. Candidate seven circuits completed without acceptable arrival and one reentry rejection.
245 attempts across 70 paired scenario/profile combinations including 78 control attempts with no metric poses or approach commands. Lower paired RMS on all 50 target comparisons. No observed out-of-limit approach crossings. Repeated profiles are correlated. All 396 tests passed in 48.96 s. The 19/20 result is development replay, not independent evidence of a 95 percent success rate.

Outstanding risk. Four first-attempt corridor warnings in seed 128 at 25.6-29.3 m. Some other warnings remained very late. Seed 128 trial 0009 retry bank estimate 5.26 deg, projected 5.05 deg, true 4.50 deg at abort. Recovery began 1.56 m before threshold, continued descending for 0.45 s and reached 2.24 m altitude 4.77 m beyond threshold. Candidate lowest point after crossing in 2/8, 4/7, 4/10 and 1/16 simulated go-arounds respectively. No validated go-around envelope. Next after review investigate late attitude triggers and required climb margin with realistic response delays, then expand independent varying wind tests. Keep Module 13.1 pending. No deployment.

## 26. Module 12.6A - Offline abort timing and sensor audit

Run python -m simulation.audit_recovery with the four §25 results/tracking folders present. The script joins explicit GO_AROUND decisions to the corresponding telemetry tick and CLIMB leg by campaign, policy, trial, attempt and time. Navigation losses and negative controls are separate. Results in ignored results/recovery_audit/events.csv and summary.csv. No controller changes. tests/test_recovery_audit.py passed 10 tests and the full tests directory passed 406 in 25.42 s.

Time margin equals interpolated threshold crossing time minus sampled minimum-height time. Assuming a single descent-to-climb minimum, use adjacent 50 ms ticks to bracket it. Classify overlapping order as unresolved. Among 73 guarded aborts the minimum occurred before crossing in 56, after in 2 and unresolved in 15. Among 41 feedback aborts it was before in 27, after in 8 and unresolved in 6. The raw sampled-after counts of 6 and 11 agree with §25. All 18 feedback corridor triggers bottomed before crossing. All four feedback bank triggers bottomed after. Worst margin -0.374 s in 129_2_scatter feedback trial 0009 attempt 1, unstable final track, 1.06 m remaining at decision and minimum height 2.20 m at 5.27 m past threshold. Outcomes are conditional on abort and profiles share inputs. No physical clearance guarantee, operational decision height or policy ranking follows from this audit.

Next 12.6B should investigate sensitivity to simulated climb response and delays before relying on these margins. Keep the original traces and distinguish missing-navigation terminations from explicit go-arounds. Continue prioritizing continuously available GPS with measurement imperfections.

## 27. Module 12.6B-G - Recovery response sensitivity and independent evaluation

Completed the simulated study locally. The §26 next step has been performed. No flight control, guidance defaults, acceptance limits or hardware assumptions changed. Experimental parameter values are sensitivity probes, not measured SkyHauler performance.

B and E. simulation/recovery_response.py replays initial CLIMB commands using FixedWingAircraft, logged abort state, absolute clock and original wind. For gamma_dot=(gamma_cmd-gamma)/tau_gamma, constant positive command and initial negative gamma, descent ends after tau_gamma*log((gamma_cmd-gamma_initial)/gamma_cmd). Replays instead integrate changing commands with RK4. Compare 0.8 s response, 1.2 s response, 100 and 250 ms command delays at 0.8 s, and 250 ms at 1.2 s. Delay holds the last approach command before playing the recorded recovery sequence. Only the response from abort until crossing and a bracketed minimum is studied. Reference distance, altitude and timing checked to 1e-6 in SI units. Counterfactuals keep recorded commands fixed, so later control adaptation is outside their scope.

C. Offline bank observer uses the previous commanded bank, first-order roll response and a 20 percent correction toward the measured coordinated-turn bank on each tick. Uses no truth for estimation. Raw vs observer bank RMSE at historical aborts 0.700 vs 0.228 deg, at fresh aborts 0.930 vs 0.463 deg. Observer uses the simulator's own roll constant. It has not been used for decisions or verified on real aircraft.

D. Screen explicit aborts by requiring the adjacent-tick bracket around the minimum to end before threshold crossing in all five variants. Unresolved cases do not pass. This is a relative timing diagnostic, not a physical clearance criterion. A positive height in this model does not demonstrate obstacle clearance, available thrust, stall margin or actual recovery capability.

F. simulation/validate_recovery.py uses optional sensor_config in simulation/robustness.py. Seed 1260, five moderate and five full-amplitude target draws plus four controls. Reuse each draw for reference, +100 ms attitude delay, +100 ms camera delivery delay as processing proxy and both. Existing stream warm start retained. Continuous noisy GPS. 56 missions, 93 attempts. Accepted first attempts 4/4/3/4 of ten respectively, all four groups 8/10 accepted with one permitted retry. No false control locks or out-of-limit target crossings. Same two target trials 0000 and 0011 ended after a second circuit in all four profiles. Ten target draws cannot quantify operational reliability.

G. simulation/recovery_report.py reports events, responses, bank, timing, plots and new mission scores under ignored results/recovery_validation. Historical 114 go-arounds x five responses, 69 passed all five. At reference 83 before, 21 unresolved, 10 after. At slower response plus 250 ms 69 before, 3 unresolved, 42 after. Fresh 33 go-arounds x five responses, 16 passed all five. At reference 20 before, 5 unresolved, 8 after. At slow plus delay 16 before, 0 unresolved, 17 after. All 11 corridor and 5 track aborts in fresh set passed, none of the 8 bank or 9 heading aborts did. No ground contact during the replay windows. Repeated conditions and retries are correlated.

Reproduce with python -m simulation.audit_recovery and python -m simulation.recovery_report using §25 inputs. Then python -m simulation.validate_recovery --seed 1260 --workers 7 and python -m simulation.recovery_report --seed 1260. tests/test_recovery_audit.py and tests/test_recovery_response.py passed 24 tests. python -m pytest -q tests passed 420 in 20.99 s.

Next after review is Module 13.1 read-only recorded landing video intake and validation. Keep the late attitude triggers open for higher-fidelity dynamics, independent response measurements and later SITL evaluation. No automatic promotion of the observer or a flight decision height.

## 28. Module 13.1A-D - Local video intake and paired review

Offline only. See real_video/README.md for commands. real_video/dataset.py registers a clip in place by SHA-256, flight, split, source, surface and notes. Absolute paths and private manifests stay local. .gitignore protects the designated local folders. real_video/video_reader.py streams BGR frames, labels timing fallback, extracts PNGs and writes timestamps.csv. real_video/visualizer.py calls uncalibrated HybridPerception once and adds the contrast corner branch on the same image. Both use the same existing boundary geometry. No metric pose, guidance or simulator truth. real_video/evaluate_video.py produces silent nominal-FPS videos, CSV and summary, plus separate photo comparisons. Never infer real accuracy from a candidate or a GEOMETRY_ONLY result.

Local checks with tests/test_real_video.py passed 16 cases. Full tests directory passed 436 in 49.32 s. No recorded landing footage in data/real. The onboard_demo synthetic recording has burned-in simulator text. All 95 frames at 1280x720, 10 FPS, decoded with decoder timestamps (0-9.4 s). Both corner branches returned 93 candidates each. Shared geometry accepted 2. All three encoded outputs decoded to 95 frames. Stride 10 extracted ten PNGs. Five existing real stills yielded five accepted boundary pairs, one HSV candidate and zero contrast candidates. Visual review of runway_04 shows the accepted pair spans a wider area than the central runway and HSV marks an unrelated feature. Preserve this case for annotation. These counts are software checks only.

This intake checkpoint is superseded by §§29-30. Module 12.6 timing issues remain unresolved.

## 29. Module 13.1E - Recorded footage and annotation editor

Local files retain the spelling atheletictrack_01, atheletictrack_02, difficult_01, goaround_01. Each is recorded development footage with provisional unknown_<clip> flight ID, no calibration and no claimed independent holdout. Metadata and raw clips stay local. All 952 frames used decoder timestamps and the 12 encoded review videos were verified by decoding. Respective counts (frames / HSV candidates / contrast candidates / shared geometry) are 192/22/0/137, 155/11/0/27, 155/27/6/44 and 450/14/18/224. Outputs are in results/real_video/<clip>. These are availability counts. Inspect track 01 frame 105, track 02 frame 111, difficult frame 104 and go-around frame 312 for interior-marking confusion. Detector unchanged.

real_video/annotations.py and real_video/annotate_video.py support manual labeling, atomic local JSON saves, source matching and separate previews. See real_video/README.md. 44 visually estimated draft keyframes (11, 8, 8, 17 respectively) were drawn from 480x270 source previews without detector overlays and mapped to original pixel coordinates. All reopened and checked for timestamp agreement. 41 have edge pairs, 10 have polygons, 12 have threshold segments. Whole track means outer surface edges, no lane selection. Thresholds are apparent near-edge image features, not surveyed positions. Empty features are missing data. The labels are local and provisional, not independent human ground truth. tests/test_annotations.py includes scripted GUI events. 31 video tests and 451 full tests passed (44.02 s full). No manual desktop interaction verified.

The provisional evaluation follows. Native-resolution label verification remains open.

## 30. Module 13.1F-I - Frozen recorded-video baseline

The user confirmed the entire athletic track width as the target. F real_video/evaluation_metrics.py compares both exterior edges only on common supported rows and separately checks corner polygon overlap. G real_video/temporal.py computes availability, gaps, apparent center jumps and paired timing. H real_video/batch.py and evaluate_dataset.py process one partition sequentially, cache frame logs and label snapshots, check CSV hashes and export tables and overview.png. I outcomes.csv and scores.csv classify failures and identify review frames. See real_video/README.md for commands and definitions. No detector, guidance or aircraft interface changes.

Local results/real_video/baseline used the four development clips in §29. Availability counts reproduced exactly. The 44 visual_draft_480 labels are approximate and sparse. On 41 edge pairs, 8 matches, 19 missing, 7 too narrow, 1 other misalignment and 6 disjoint supports at the provisional 10% width tolerance. Precision 8/22 and recall 8/41. Matches at 5%, 10%, 20% were 2, 8, 8. Mean absolute center error 3.17% of image width on just 16 measurable pairs with mean vertical coverage 51.75%. Per clip matches 0/11, 1/6, 0/7, 7/17. Review track 01 frame 0 (interior line, 57% width), track 02 frame 0 (match), difficult 104 (paint, 41% width) and goaround 90 (match). All 10 complete polygons were runway examples. HSV missed all, Contrast returned two disjoint polygons and missed eight. No negative frames for specificity, no independent holdout or metric pose accuracy. Do not infer performance on new flights.

Geometry returned after 57 internal interruptions. Three clips ended without it. Longest no-output spans in §29 order were 0.583, 1.433, 2.367 and 4.567 s including initial and trailing gaps. Output return does not establish correct reacquisition. Goaround frame 238 showed a 405 px apparent center jump. Paired local p95 was 144.3, 241.6, 212.5 and 172.3 ms respectively. All 952 exceeded nominal frame periods. This excludes video I/O and is not a Pi benchmark. tests/test_evaluation_metrics.py added six tests. 37 focused tests passed, 457 full tests passed in 26.83 s.

Decision pending user review. Keep this baseline intact, verify draft edges at native resolution and obtain negative examples and separate flights. After approval begin 13.2 by testing exterior surface selection against interior lane and threshold paint, using the frozen baseline for comparison. Keep all work offline.

## 31. Module 13.2A-H - Classical exterior surface experiment

The user authorized Phase A only. perception/surface_detector.py is an offline alternative, with no integration into guidance or the frozen 13.1 detector. real_video/compare_surfaces.py and real_video/README.md document reproducible paired evaluation, heuristics and limitations. tests/test_surface_detector.py covers synthetic scenes, track memory, abstention, a known road false positive, audit and paired report generation. .gitignore adds local images and incoming datasets. No ML training yet.

A checked frozen source identity, clocks and labels, and sampled native colour transitions on 44 drafts. Three pairs missing, two without shared rows (track 01 frames 34 and 38), four weak contrast (track 02 frame 60 and goaround frames 390, 420, 449). No human verification. B-E smooth and normalize chroma at 480 px width, retain paint inside the surface at three thresholds, find bilateral vegetation transitions and robustly fit diverging exterior lines. F-G use a 0.25 s last-accepted track for ranking and rejection, not prediction. Confidence is a heuristic. Initial trial_a incorrectly selected the visible aircraft nose on difficult footage. Final run excludes bottom-only hypotheses, splits broad background connections and constrains perspective. These changes were developed using the evaluation clips.

H results/real_video/phase_a paired with baseline. Same 10% tolerance and original drafts. Per clip (track 01, track 02, difficult, goaround) matches 5/11, 6/6, 4/7 and 14/17 vs 0/11, 1/6, 0/7 and 7/17. Overall 29 matches, six misplaced, six missing. Shared rows only 29/39 vs 8/39. At 5% and 20% tolerance 15 and 35 matches respectively. No real negative footage or holdout. Availability 793/952 vs 432/952. Longest gap track 01 worsened from 0.583 to 0.833 s. Surface-only desktop p95 ms 18.44, 25.72, 34.02, 28.45. Twelve frame periods exceeded. OpenCV reported 22 threads. No onboard performance claim.

Next after review is Phase B 13.2I segmentation annotation format. Seek permission-cleared onboard videos and masks, road and taxiway negatives, banked approaches, grass with known boundaries and separate unseen sites. The development footage cannot support a safety or generalization claim. Keep the 13.1 baseline unchanged.
Validation: 15 focused tests passed. First combined shell returned 1 despite 472 passes. Standalone full rerun confirmed 472 passed in 53.62 s, pytest exit 0.

## 32. Follow-up clips and version checkpoints

Four additional clips were processed separately with unchanged detectors. The local one-off scripts and reference sketches remain under results/real_video/new_clips alongside run1. They are excluded from Git. See the root README for per-clip results. Across 1,560 frames, the 13.1 and 13.2 detectors returned 850 and 1,082 pairs respectively. Of 20 evenly spaced previews, 16 were scorable with approximate source_draft_320 labels. Matches were 3 and 12 respectively. Do not pool these with visual_draft_480. Flight independence and negative labels remain unverified.

Review difficult_goaround_01 frames 260, 269, 280 and 286 for high-scoring aircraft-structure confusion even after bottom-region filtering. On goaround_02 only 40/360 frames produced Phase A geometry. Keep visibility loss separate from inappropriate rejection. No operational change or Phase B training.

Before rerunning the original local registered batch, reconcile the renamed athletictrack_01 and athletictrack_02 MP4 paths with the existing atheletictrack_01 and atheletictrack_02 registry IDs. File hashes matched at follow-up. Preserve existing IDs and annotation links. The follow-up test bypassed registration. The isolated 13.1 index passed 457 tests. The 13.2 working tree passed 472 tests.

## 33. Module 13.2I.0 - Local training hardware and environment

Budget is zero. No paid computing. Keep all work local. Free Colab or Kaggle may be considered later with user approval. The user excluded grass runway targets for now. Grass still occurs as background. Prioritize whole tracks and unmarked paved strips. Local intake gallery and draft shortlist live under results/real_video/intake_review. The 82 track training candidates need verification, including recording groups. Airport 02 colour key and permissions remain unresolved. The unchanged surface detector returned geometry on 1248/1248 frames of road_01, previously treated as negative but now pending segment review. Do not use detector acceptance as a target label.

Separate Conda environment uav-landing-ml, Python 3.11.18, torch 2.16.0+xpu, torchvision 0.29.2+xpu, psutil 7.2.2 and pytest 9.2.0. Original environment unchanged. See ml/README.md, ml/requirements.txt, ml/benchmark.py and ml/test_benchmark.py. README.md updated. Intel Core Ultra 7 155H, 16 cores, 22 threads, 31.43 GiB usable RAM, Intel Arc integrated graphics driver 32.0.101.8974. Gradient probe and real optimizer updates succeeded on both CPU and XPU. pip check clean. Eight ML tests and 472 simulation/project tests passed with exit 0 on confirmation. An earlier restricted regression run exited abnormally after reporting all passes.

Results under results/ml/{cpu,xpu,xpu_long}. Thirty-two cases. FP32 LR-ASPP MobileNetV3-Large with two classes, AdamW and synthetic inputs. No weights downloaded, exported or trained on project footage. Full 320x320 batch four short run measured 6.24 images/s CPU (six threads) vs 39.20 XPU. Longer 50-step XPU results favor batch eight at 320x320 (45.57 images/s, 960 MiB peak tensors) and batch four at 512x288 (32.55 images/s, 706 MiB). No disk, augmentation, transfer, validation, sustained-temperature or accuracy benchmark. No evidence about Raspberry Pi inference. After review proceed to 13.2I mask format and annotation tools. Keep training and evaluation groups independent.

## 34. Module 13.2I - Segmentation annotation and export

real_video/segmentation.py stores source-bound versioned JSON in the ignored data/real/annotations/segmentation_v1 directory. Full SHA-256 and frame metadata are verified. Short directory names avoid Windows path overflow found during testing. real_video/annotate_masks.py edits stills, folders of stills and individual videos with zoom/pan, draggable vertices, history, prior-frame copying and explicit status. real_video/annotations.py shares 13.1 polygon validation. Pillow>=11.3 is now explicit in requirements.txt for content-based still decoding including AVIF. See README.md and real_video/README.md for commands. Existing 13.1 annotations, registry and original media were left untouched.

Masks use original oriented image coordinates with 0 background, 1 intended whole track or runway including paint, 2 other pavement, 3 aircraft and 255 ignore. Unknown is the default fill. Explicit ignore overrides aircraft, aircraft overrides target and target overrides other pavement. Binary masks preserve ignored pixels. Use ignore_index=255. Only reviewed labels export by default. No training, dataset splitting or class mapping for airport_runways_02.

All ten loose images opened. Three visual_draft examples are stored locally for review: athletic_track_1.png, difficult_02.mp4 frame 119 and road_01.mp4 frame zero. Results in results/ml/masks_demo/checked_track, checked_runway and checked_road. The six native mask files matched earlier rasters exactly after short path changes. Road binary has only 0 and 255. Reviewed-only exports excluded all three. No human verification yet. OpenCV renderer inspected and UI events tested by script, pending hands-on desktop review. tests/test_segmentation.py added 16 cases. 31 focused and 488 full tests passed, exit 0. Five pre-existing tracked runway JPG deletions reflect moves to ignored images and are unrelated. Do not stage them accidentally.

Next after user review: 13.2J dataset registration, inspection and conversion. Keep source licensing, target definitions and flight/sequence groups explicit. Confirm airport_runways_02 mask meanings and permission before using it. Preserve the zero-cost local workflow.


## 35. Module 13.2J.1 through J.9 - Offline dataset preparation

Implemented real_video/prepare_dataset.py (registry, conversion orchestration and frame selection), import_masks.py (COCO, PNG, track and road policy, visibility), dataset_review.py and dataset_review.html (grouping and offline review), verify_dataset.py (readback) and tests/test_prepare_dataset.py. See real_video/README.md for PowerShell commands, thresholds and output semantics. Two previously renamed track paths repaired locally after full hash matching, keeping the original IDs. No raw media or source annotation edits.

Measured in results/ml/intake_j_final with the prior intake_review shortlist. 5,476 rows including four missing roads_01 images, 5,472 previews, 3,725 imported masks and three user-review drafts. Independent readback verified 3,728 multiclass/binary pairs and 130 extracted frames from 4,280 frames across ten videos. 17 module tests passed within 505 passing tests in uav-landing. The benchmark module skips there without torch. All eight benchmark tests passed separately in uav-landing-ml.

- airport_runways_01 imported 231 including 16 multiple-instance scenes and 91 below 5 percent coverage. Keep airport_runways_02 (1,600 pairs) quarantined until a verified RGB legend and permission are supplied.
- athletic_tracks_01 imported 251 whole ground surfaces, four lacked ground. The 100 straight shortlist entries still require review. Do not train from individual lane boundaries.
- roads_01 imported 477, three empty, four missing. roads_02 imported 2,766 including four with negligible secondary fragments. This first snapshot incorrectly treated all annotated roads as negatives. Superseded below. 51 road shortlist entries. Outside COCO polygons remains ignored. Review intersections, vehicles, occlusions, road aliases and other negative examples.
- 144 unlabeled rows including 128 video frames and nine loose stills. 1,413 provisional groups, 17 crossing split labels (215 rows), 114 exact-copy flags and ten similarity candidates including seven across split labels. Inspect runway_05.jpg against airport_runways_01 validation runway16 and repeated coast scenes in roads_01. Confirm actual site and flight identity. Grouping is conservative and cannot guarantee independence.

All training_ready flags false. No training or final partitioning. Next review overlays, group links, source permissions and label policy with user. After approval proceed to 13.2K synthetic generation. Independent dataset partitions remain for 13.2L. Preserve the offline validation sequence.

## 36. Module 13.2J correction - designated road segments and airport_runways_03

Supersedes section 35. Use results/ml/intake_j_roads and retire intake_j_final from training consideration. Straight campus roads can represent intended strips. Never infer clearance, authorization or operational suitability from visual straightness. In prepare_dataset.py, unreviewed road polygons only supply orange previews and geometry. Use annotate_masks.py on original files, mark intended segment 1, confirmed side streets or excluded bends 2, uncertainties 255. Only reviewed masks are exported. Reassess road_01 by segment. Three empty road annotations and four missing images. Of 3,243 road polygon sets, 666 straight candidates, 2,554 complex and 23 insufficient. The visual shortlist contains 37 straight and 14 complex. No reviewed road masks yet.

import_masks.py extracts Runway polygons for airport_runways_03, skips marking labels and ignores aircraft rectangles. 1,151 records, 955 masks (798 train, 72 valid, 85 test), 196 unlabeled, 50 multi-instance flags, 520 split overlap flags. Source README declares CC BY 4.0 but examples include visible stock watermarks. Check provenance and suitability before training. Airport 02 remains quarantined. Rebuilt six-source snapshot plus local media verified 1,440 mask pairs, 130 extracted frames and 6,623 previews across 6,627 records. 21 module tests and 509 main tests passed. Review road shortlist and airport duplicates before moving on. No training or flight changes.


## 37. Module 13.2J.10 - Road corridor review

real_video/road_review.py and tests/test_road_review.py added. See real_video/README.md for commands and limits. The results/ml/road_review queue uses intake_j_roads. Contiguous single-span edge fits with inward containment checks produced 888 suggestions (836 unique hashes), 86 fit and 802 partial, 2355 manual, 3243 previews checked. 39 suggestions among the first 51 shortlist entries. All 888 loaded and rasterized in memory. 461 span under 20% of frame height. Orange source, green suggestion, red possible geometry changes. P loads, B reviews, N rejects suggestion only. No real labels saved. No measured accuracy, obstacle clearance or flight suitability. Only renderer and programmatic interactions tested, no live GUI session.
8 module tests passed. All 517 passed with clean exits in two batches (254 and 263). Single pytest process reported 517 passed then Windows exit -1073741816, also seen with 509 excluding new tests. Cause unresolved. Next review shortlist and rebuild snapshot before training. Await approval for 13.2K.


## 38. 13.2K.1 - Synthetic pilot implemented locally

User cannot review thousands of real images. No bulk review prerequisite. Keep unreviewed roads excluded. real_video/annotate_masks.py now accepts Ctrl-click to insert vertices into existing polygons including road proposals. tests/test_road_review.py confirms six vertices survive review and reopening.

simulation/synthetic_dataset.py uses the existing pinhole camera and CameraPose, inverse ray intersections with flat ground, pixel-wise scene functions and separate appearance perturbations. See real_video/README.md for commands and conventions. tests/test_synthetic_dataset.py checks forward projection agreement, junction semantics, track paint, appearance independence, invalid inputs, grouping and corruption. Local results/ml/k1 seed 132, 24 scene families x four views, 640x360, horizontal FOV 70 degrees. Verified 96 image/class/binary triplets and previews. 80 positive masks including 38 touching a frame boundary. 16 curved negatives, 16 junctions with ignored overlap. 14 focused tests passed. 523 main tests passed in two batches (254+269) with clean exits using short TEMP and TMP under results. Default sandbox temporary paths failed two existing road saves. Single process with short paths reported 523 passed then exit -1073741816 as in J.10.

This is a procedural geometry pilot only. No training or partitioning. Next K step after review is to improve visual diversity and occlusion modelling, compare against representative real approach views and check for synthetic shortcuts before scaling. Do not infer aircraft performance from this batch.


## 39. Module 13.2K.2–K.10 implemented locally, awaiting review

See real_video/README.md for PowerShell commands and stage details. simulation/synthetic_world.py adds textured surfaces, irregular shoulders, branches, taxiways, occluding boxes and trees, atmospheric effects and shared lens maps. simulation/synthetic_sequences.py samples existing fixed-wing RK4 dynamics and variable wind with camera jitter. Three hard-negative layouts. simulation/synthetic_audit.py compares real and synthetic appearances, exports CSV, JSON, contact sheet and decoded preview. tests/test_synthetic_sequences.py adds 14 tests. No manual road review required to run generation.

Measured results/ml/k10 seed 13210 at 384x216, horizontal FOV 70 degrees, 4 workers. Verified 2048 unique images, multiclass/binary pairs and previews. 128 six-second scene families each with 16 samples (0.4 s interval). Eight layouts x 256 images and four weather states x 512. 1280 positives, 768 designated negatives. 428 tiny, 485 small, 346 medium and 21 large. 180 border-touching targets. Projected objects covered target pixels before distortion in 453 frames across 33 sequences. No fully ignored mask. Median positive target coverage rose from 0.494% to 10.934% between first and last views. First sequence of each layout in approaches.avi. The earlier K.2 trial exposed a depth error in haze on objects, corrected before final generation.

Frame-weighted median brightness / contrast / saturation / edge percent at 320x180 were 139.399 / 43.154 / 89.191 / 10.137. Compare K.1 at 132.925 / 38.296 / 83.187 / 1.214 and 130 real samples from ten clips at 129.738 / 55.035 / 72.425 / 8.676. Same real sample used for development comparisons, unsuitable for independent testing. More saturated and lower contrast than real. Scene content, resolution and class mix differ. Track rubber occurs only on positive tracks and may encourage colour shortcuts. Distant target bias, static stylized objects, approximate occlusion, flat terrain, image-space motion blur, synthetic pose and optics remain limitations. No calibrated or flight performance claims.

After user review the next module is 13.2L. Plan independent site/flight/augmentation-family partitions. Keep all frames and reruns of an approach together. Reserve genuine unseen real footage. Keep uncertain road labels excluded and resolve external image rights and provenance. No model training or partitions yet.
Verification after the preview change: 14 focused tests passed, 537 main tests passed in two clean batches (275 and 262), plus 8 benchmark tests in uav-landing-ml. The earlier single-process shutdown issue was not retested. Full batch audit and preview decode succeeded.


## 40. Module 13.2L - Frozen synthetic benchmark and real intake audit

ml/partitions.py and tests/test_partitions.py added. See ml/README.md for the policy, manifest contract and PowerShell commands. Use only results/ml/l_final (seed 13212), with image and mask paths relative to results/ml/k10. Supersedes preliminary l1 and l_release. Sources unmodified. Sample hashes, sequence and known group links, renderer seeds, optional site and flight links checked. Whole-approach 75/12.5/12.5 stratification and within-cell metadata balancing, no model scores. Initial split skewed validation material counts (160 asphalt vs 64 concrete). Final validation and test each have 112/112/32 asphalt/concrete/rubber. No real-world test set claimed.

Final verified synthetic release of 2048 records. Train 96 approaches/1536 frames (960 positive, 576 negative), validation 16/256 (160/96), test 16/256 (160/96). Known-pixel target proportions 3.0411%, 2.6989%, 3.2811%. Large targets 17/1/3. Each evaluation set covers every layout and weather separately but only half the combinations. Use ignore index 255. Report IoU, precision/recall, negative-frame false positives and visibility bins in future experiments. A high background accuracy alone is misleading.

J intake 6627 records remain excluded from this complete-mask baseline. 90 airport groups link 01 and 03, including one linked to a loose still. Rights and independent site provenance unresolved. Unreviewed roads, drafts, uncertain geometry and incomplete labels remain out. priority.jpg selects three airport and 17 track candidates from 109 positive-only records. No requirement to review the entire dataset. Ten local clips are development material. Obtain genuinely independent site/flight-labelled recordings before claiming real generalization.

11 focused tests passed, 548 main tests in four groups of 169, 151, 160, 68 with exit 0. Eight isolated ML benchmark tests passed. The earlier two-batch Windows shutdown issue recurred before the clean smaller batches. Independent --verify succeeded. No training, commit or push. Next after user review is the first offline binary segmentation baseline using the frozen train and validation manifests. Keep test out of model selection.


## 41. Module 13.2M.1–M.8 implemented locally

Earlier scope pushed to origin/main in ede4b09, 9702788 and 1411b73. Five pre-existing JPG deletions excluded. See ml/README.md for full reproduction. New ml/preflight.py, segmentation.py, train.py, check_overfit.py and test_training.py. ML requirements explicitly pin the tested NumPy and Pillow versions. Intel Arc XPU probe passed with torch 2.16.0+xpu and torchvision 0.29.2+xpu. FP32 LR-ASPP MobileNetV3-Large, random weights, 3,218,308 parameters. Preflight read 1536 train and 256 validation pairs, zero positive masks lost at 320x180. Training-only augmentation, binary CE weight 3 plus soft Dice averaged equally, ignore 255. AdamW, gradient clipping, epoch-based deterministic loading, CSV, predictions and resumable checkpoints. No test data used.

Under results/ml, m8 and m8_bn used eight training examples, 256x144, no augmentation, LR .002, 180 updates with restart at 40. Default BN train IoU .99373 vs eval 0. CPU reloading and updating only BN statistics on the eight training images recovered .99334 IoU. Fast BN momentum .1 enabled for diagnostics only gave .99336 eval IoU without refresh. m8_hard selected three larger pavement negatives and five positives, reached .99125 eval IoU at update 120 with zero false-positive frames among these three negative training images. CPU checkpoint reload agreed. All figures are memorization. m7_smoke used 16 augmented train and 16 validation examples at 320x180 and LR .0001. After only two optimizer updates, validation IoU .003207 and all six negative frames triggered. No independent performance claim.

548 main tests passed in four batches (169/151/160/68), plus 18 ML tests including ten new. Next after review is M.9 full synthetic training from fresh initialization, then M.10 validation analysis. Explicitly select settings, monitor eval BN behaviour and preserve locked test data. No physical commands, M.9 run or real inference.


## 42. Modules 13.2M.9 and M.10 - First synthetic training and model selection

Local, pending user review. ml/segmentation.py and ml/train.py support caching verified input pairs in RAM before augmentation. ml/evaluate.py compares last and best on CPU and exports validation diagnostics. ml/plot_history.py plots learning curves in uav-landing. ml/test_evaluate.py covers caching, geometry, negative frame metrics and checkpoint selection. See ml/README.md for exact commands, thresholds and limitations. No new dependencies. The test partition stayed closed.

Full run results/ml/m9, 30 epochs x 192 optimizer updates, 1536 synthetic training images, 256 validation images from 16 different approaches. Intel Arc XPU, LR-ASPP MobileNetV3-Large FP32 from scratch, default BN, seed 13213, 320x180, batch 8, AdamW 0.0001, foreground weight 3, masked CE/Dice equally weighted. Sum of training-loop times 2103.29 s excludes validation and startup. Epochs 1-2 predicted background in validation. Lowest validation loss at epoch 22, highest validation micro target IoU at epoch 29. Keep results/ml/m9/best.pt (SHA-256 84764c29f6e4d7307fc48fd2baa7ee6f229e96eb69036e5526a97031778e371a). Local files are ignored, no weights in Git.

CPU reload reports in results/ml/m10 reproduced the logged IoUs exactly. Best epoch 29 training IoU .9024 vs validation .58848, Dice .74093, precision .76524, recall .71812, mean positive-frame IoU .57311. Zero overlap 19/160 positives. False positives on 64/96 negative frames, 18 covering at least 1% of the entire image, 17 of these on curved roads. Last epoch IoU .51966, recall .63143, zero overlap 37/160, any false alarm 36/96, 13 at least 1%. Edge MAE 7.04 and centre MAE 5.51 input pixels for epoch 29 on only 4797/6214 eligible rows. Network outputs may include ignored areas. No flight or obstacle clearance claim.

Best layout IoUs: campus .8211, junction .7420, marked .7793, track .8576, unmarked .1479. Hazy concrete unmarked sequence k2-13210-20 had 15/16 complete misses. Only two approaches per layout, strongly correlated frames and one large target. Do not infer weather causality. Main tests 548 passed, one Windows shutdown error after video tests isolated to test_real_video.py. Clean rerun with temporary OPENCV_FFMPEG_THREADS=1 and OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0. 22 ML tests passed. No automatic Git commits. Next after approval is 13.2N offline real-video inference comparing this frozen baseline with classical vision. Preserve the synthetic test partition and avoid treating development footage as an independent test. Prioritize unmarked vs curved pavement and low-contrast examples in later improvements.

## 43. Module 13.2N.1 through N.10 - offline real video evaluation

Local, awaiting user review. New real_video/neural_inputs.py replays both classical detectors at native resolution, checks source digests and caches aligned RGB. ml/infer_video.py verifies frozen M.9 epoch 29, benchmarks and exports two-class probabilities. real_video/neural_report.py compares native reference edges to classical lines and diagnostic least-squares fits on contiguous unclipped neural spans. Raw masks use >0.5. No training, tuning, test partition access, pose or commands. Tests in ml/test_infer_video.py and tests/test_neural_video.py. See ml/README.md for reproducible commands and evaluation protocol. Ignored local inputs include results/ml/n_drafts.json with 16 earlier spot checks and six provisional absence checks. Keep this file alongside local datasets and weights. Results in results/ml/n_inputs, n_predictions and n_final. Earlier n_report is superseded.

Ten development clips, 4280 frames verified including exported playback counts, 2554 nonempty, 244 presence toggles. Original draft edge matches 8/41, 29/41, 2/41 for 13.1, 13.2 classical and neural proxy respectively. Additional spot checks 3/16, 12/16, 4/16. Ten polygon drafts 13.15% pooled IoU. Separate difficult_02 frame 119 includes 37297 aircraft false positive pixels. Small false predictions on three of six provisional goaround_02 absences. Reviewed positive-only road stills 4.65% pooled recall, 15/21 total misses. Ignore old road_01 absent frame 0 under corrected corridor policy. Road video predictions include cyclist. No clearance inference. Unlabelled runway_01 never reached 1% mask area. CPU/Arc mean 33.89/33.65 fps excluding decoding and resize, zero threshold differences over 80 benchmark frames. No independent performance estimate. Main 554 passed in final batches, ML 25 passed. Earlier intermittent Windows shutdown code -1073741816 after test_real_video.py, clean isolated final rerun.

Next step after user review is to select a small stratified set of close and far frames for full masks and confirmed negatives, including aircraft occlusion and straight versus curved pavement. Secure separate flight groups before any real-data training. Retain classical baseline, preserve synthetic test split. No further module begun.

## 44. 13.2O.1-O.10 - matched-budget transfer pilot

Local pending review. See ml/README.md for exact commands, dataset attribution and comparison. ml/adapt.py checks ImageNet MobileNetV3-Large weights and pinned sample hashes. Three rounds of 512 examples each per arm, 192 XPU updates, same random seed, paired zoom, blur and color jitter. Mixed substitutes 96 synthetic slots using 11 visually inspected blue track images from four train-only groups with weak lower full-width labels and ignored boundaries. No authorized-label status changes. Checkpoints selected by validation IoU. ml/replay_adapt.py uses optional candidate route in ml/infer_video.py. real_video/adaptation_review.py produces 100 unreviewed candidate frames, 10 editable local development mask drafts (results/ml/o_refs.json), review sheets and common-support comparison. Preserve local inputs and results/ml/o1 outside Git. No ten-clip or road still training. Drafts require independent review. New tests ml/test_adapt.py and tests/test_adaptation_review.py. 556 main and 29 ML tests passed, Windows video process again exited -1073741816 after passing and clean isolated rerun exited 0.

Synthetic validation IoU transfer 40.85%, mixed 40.29%. Full replay 4280 frames per arm. Original polygon micro IoU 13.15/43.86/50.81 percent (M.9, transfer, mixed), new draft mean 19.96/65.30/67.47 percent. Excluding support-dependent ambiguity on two more track frames yields 6/9/10 neural matches vs classical 41 on 55 common references. Both new candidates yield fitted false alarms on all six provisional absences. Retain mixed for research only. No operational or guidance changes. After user review prioritize verified negatives and occlusions, representative full masks and independent flight sources before more adaptation. No synthetic test access or new major module.

## 45. Module 13.2P.1-P.10 - false-positive experiments

Local pending review. See ml/README.md for commands, sources, losses, thresholds and limitations. ml/reliability.py continued pinned O mixed for 4 x 512 slots per arm, 256 new updates, foreground CE weight 3 vs 1. Verified synthetic negative types, added nine visually selected training bends, four draft full-frame track polygons, retained seven weak positives and simulated aircraft silhouettes. No training on evaluation clips or real road stills. No independent real absence flight training set. ml/thresholds.py measures calibration and validation-only threshold selection. ml/replay_adapt.py accepts P arms, real_video/neural_report.py accepts threshold default .5, real_video/reliability_report.py compares common references and diagnostic regions. Tests in ml/test_reliability.py and tests/test_reliability_report.py. All 561 main and 33 ML tests passed in clean processes. Outputs results/ml/p1, especially results.csv, thresholds.json, tail.csv, examples.jpg and regions.csv. Synthetic test closed.

Selected validation IoUs 48.94% control round four, 47.13% balanced round one (round four nearly tied and fewer negative errors, only best saved). All sweeps selected .60. At .50 both reject all six absence checks, yet provisional goaround_02 frames 240–359 still show 4/120 control and 10/120 balanced fitted pairs vs O 118/120. Frame 277 residual nose error. Control removed all aircraft pixels on difficult_02 frame 119 while losing most true pavement. Original polygon pooled IoU O/control/balanced 50.81/63.36/56.61 percent vs additional mean 67.47/40.79/55.27. Edge matches 10/5/7 of 55 vs classical 41. Neither promoted. Next after review analyze near-field misses around occlusions and keep recall-constrained and low-false-positive checkpoints alongside peak IoU. Need reviewed complete masks and independent flight groups. No aircraft control changes or new module begun.

## 46. Module 13.2Q.1-Q.10 - offline hybrid comparison

Local pending review. ml/reliability.py --archive saved all eight rerun checkpoints in results/ml/q_train. Checksum-verified candidates.json selects round 4 overlap and rejection and round 1 recall for both arms, using a relative 95% validation IoU constraint. New Control/Balanced peak IoUs 49.50/47.67%, 37/34 negative outputs of 96. Rerun weights differ from P and were not substituted into replay. real_video/hybrid.py adds bottom-connected disagreement masking, Huber boundary fits, corridor support and discrepancy gates, fallback and causal confirmation. real_video/hybrid_replay.py, real_video/hybrid_examples.py, ml/hybrid_cost.py and tests/test_hybrid.py added. See ml/README.md for commands and limitations. Use results/ml/q_final (supersedes partial q1). Ten videos, 4280 frames with original O mixed and P control at 0.60. Main suite 567 tests passed in batches plus two new tests in the eight-test focused rerun, 569 distinct main tests. ML 33 passed.

55 common provisional references. Classical 41 matches, O proxy 13, robust 6, strict hybrid 30, temporal 26, post-hoc advisory 41 with two additional incorrect pairs. Neither veto nor fallback accepted. Hybrid, temporal and classical produced zero pairs on the last 120 goaround_02 frames. Local exclusion retained 62.1% target recall on difficult_02 frame 119 and still included 13278 aircraft pixels. Cached hybrid median 3.11 ms. Serial pair benchmark XPU median 77.70 ms, p95 162.02 ms excluding classical, decoding, resizing and fusion. No model promotion, synthetic test access or aircraft integration. Next after review: correct ambiguous and clipped boundary labels and assemble separate flight/site references before further tuning. Study direct boundary accuracy and camera-specific exclusion. Do not interpret these development clips as independent validation.

## 47. Module 13.2R.1-R.10 - classical recovery, pending review

M-Q pushed to origin/main at ee459a8960a40f3c45382a57ccf98d75f40211df. Five prior JPEG deletions remain unstaged. R new real_video/geometry_review.py, geometry_recovery.py, geometry_replay.py, geometry_report.py, geometry_audit.py, tests/test_geometry_recovery.py. Optional flags in perception/surface_detector.py preserve defaults. See real_video/README.md R section for full math, audit, training-independent scoring and reproduction. Local inputs results/ml/r_refs/drafts.json and target.json are separate provisional manual work, preserve with N/O/P/Q data. Outputs results/ml/r1 and r_final. No training, test partition access, aircraft integration or guidance changes.

Failures on Q: 5 bottom_only, 2 jump, 1 ambiguous, 6 accepted errors worse on right. R compares smaller offset candidates, consensus and motion checks, and signed local gradient refinement. All ten original videos replayed, all 4280 exported frames verified. Q positives matched original 41/55, expanded 44, gated 44, refined 41. Gated 53 outputs vs original 47, three gains at frame zero and three added errors. Median measured centre MAE 0.667% vs original 0.629% of image width, differing subsets. Extra 20 frames selected by time before scoring: 18 positives (14 matches for every arm), 1 absent, 1 uncertain. Zero outputs on six prior plus one new absence drafts and on last 120 goaround_02 frames. 174 total gated recoveries. Separate targeted review of later recoveries had eight correct, four wrong, two uncertain. Threshold spread did not separate errors. 23 focused tests, 577 main tests and 33 ML passed, all clean exits. Keep original reference. Next after approval prioritize offset/right-edge ground truth, inspect taxiway vs runway and clipped edges against independently reviewed source frames. Obtain flight/site-disjoint evaluation data before claims. No further module started.
