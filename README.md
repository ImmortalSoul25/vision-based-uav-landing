# Vision-Based Autonomous Landing System for Fixed-Wing UAVs

A closed-loop simulation of vision-based autonomous approach
and landing guidance for fixed-wing UAVs.

## Objectives

- Synthetic runway and camera image generation
- Computer vision-based runway detection
- Camera geometry and relative pose estimation
- Fixed-wing aircraft simulation
- Closed-loop visual guidance
- Quantitative performance evaluation

## Technology Stack

Python, NumPy, OpenCV, SciPy and Matplotlib.

## Development Progress

- [x] Camera intrinsic model
- [x] World, body and camera coordinate frames
- [x] Aircraft Euler angle transformations
- [x] Camera extrinsic transformations
- [x] Physical 3D-to-2D projection
- [x] Physical runway homography
- [x] Aircraft-pose-dependent camera rendering
- [ ] Physical runway pose estimation
- [ ] Aircraft dynamics simulation
- [ ] Closed-loop landing guidance

## Disclaimer

This project is a simulation-based research and educational
demonstration, not a validated real-world flight-control system.

### Automatic Runway Corner Detection

- HSV-based runway surface segmentation
- Morphological mask refinement
- Contour extraction
- Douglas-Peucker polygon approximation
- Geometric candidate validation
- Automatic corner correspondence ordering
- Image-based 6-DOF pose estimation using PnP

### Preliminary Synthetic Results

Evaluated across five controlled synthetic
approach scenarios:

- Detection success: 5/5
- Mean corner RMSE: 0.927 pixels
- Mean position error: 0.189 metres
- Maximum position error: 0.310 metres
- Maximum absolute yaw error: 0.0724 degrees

Ground truth is used only for evaluation,
not during detection or pose estimation.

### Known Limitations

- HSV segmentation is sensitive to environmental
  appearance.
- Current segmentation failed on tested real
  runway photographs.
- Full pose estimation requires identifiable
  correspondences and known runway geometry.
- Partial runway visibility limits four-corner
  pose estimation.
- Results are preliminary simulation results,
  not real-world flight validation.

  ### Fixed-Wing Aircraft Dynamics

Implemented a simplified seven-state fixed-wing
aircraft simulation model.

Features:

- Runway-relative position and orientation
- Three-dimensional translational kinematics
- Coordinated-turn dynamics
- First-order bank-angle response
- Flight-path angle and airspeed response
- Command saturation
- Euler and fourth-order Runge-Kutta integration
- Trajectory visualization
- Automated numerical and behavioural tests

The model is intended for simulated guidance
and perception experiments rather than
high-fidelity aerodynamic prediction.