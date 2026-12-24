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