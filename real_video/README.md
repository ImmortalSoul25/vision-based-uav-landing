# Recorded video review

Run from the repository root in the uav-landing environment. Use footage you have permission to process. Keep recordings in data/real/videos or outside the repository. Registration reads the original in place and creates a local JSON record under data/real/metadata. For an example file named grass_001.mp4, run the following once.

```powershell
conda activate uav-landing
python -m real_video.evaluate_video register grass_001 data/real/videos/grass_001.mp4 --flight flight_01 --source recorded --surface grass --split development --notes "Fixed mount, morning"
```

Use one flight ID for all clips of the same flight. Use holdout for reserved flights and leave them out of tuning. Registry checks apply to exact file duplicates and declared flight IDs. They cannot identify edited copies from a different ID. Choose lowercase letters, digits, hyphens or underscores. Keep originals in place. Each subsequent command checks the file hash.

```powershell
python -m real_video.evaluate_video inspect grass_001 --every 10
python -m real_video.evaluate_video evaluate grass_001
python -m real_video.evaluate_video photos
```

Without --every, inspect scans without saving images. Extraction uses zero-based indices. Results go into new folders under results/real_video, preserving previous runs. Look for summary.json to confirm video evaluation finished and the review copies decoded with matching frame counts.

## Interpreting the review

- Blue polygons mark candidate quadrilaterals. Area agreement measures fit to a segmented region, not agreement with human labels.
- Green lines are shared fitted edges. The yellow bar and dot indicate width and midpoint at the adaptive reference row. Offset is positive right, divided by half the image width. The row may change across frames.
- HSV and Contrast use different corner segmentation. The common boundary detector can accept a different feature or fail even when both candidate polygons exist. LOST means no usable hybrid measurement. The CSV stores each branch separately in original pixels.
- No calibration is supplied. All distances and angles in the analysis are image-space quantities. No physical pose is estimated.
- Timestamps are relative to the first decoded image. After invalid or non-increasing timestamps, nominal_fps labels the remaining extrapolated values. OpenCV timing and reported frame counts depend on codec support. Check warnings for possible partial decoding. Silent review copies use a constant nominal rate and may drift for variable-rate sources. Use the source and CSV for timing. paired_ms measures both detection paths together, excluding video decoding, overlays and encoding.

## Synthetic smoke test

If results/onboard_camera/approach.mp4 exists, register it once. Skip registration if onboard_demo already exists.

```powershell
python -m real_video.evaluate_video register onboard_demo results/onboard_camera/approach.mp4 --flight sim_demo --source synthetic --notes "Simulator text embedded"
python -m real_video.evaluate_video inspect onboard_demo --every 10
python -m real_video.evaluate_video evaluate onboard_demo
python -m pytest -q tests/test_real_video.py
python -m pytest -q tests
```

## Keyframe annotation

Run from the repository root. Clips must already be registered. To review an example from the beginning or render the saved labels without opening the editor, run

```powershell
python -m real_video.annotate_video goaround_01 --start 0
python -m real_video.annotate_video goaround_01 --preview
python -m pytest -q tests/test_real_video.py tests/test_annotations.py
```

Without --start the editor opens the highest saved frame. A/D move one frame, J/K roughly one second, [ and ] jump among saved frames. Space toggles sequential playback. The GUI displays source images without perception overlays. Use the following workflow.

1. V cycles partial, full, absent and uncertain. Use partial for cropped surfaces. Absent requires no features. Uncertain is distinct from a negative example.
2. Press 1 for left edge, 2 for right. Click two or more points along each visible edge in order. Mark outer track edges, not interior lanes. Leave ambiguous edges empty.
3. Press 3 to click two visible threshold endpoints. T cycles unknown, visible and not visible. A visible threshold may lack a segment when endpoints are obscured.
4. Press 4 for polygon vertices in perimeter order, without repeating the first vertex. Use 5 for up to four visible corner points. Never extrapolate hidden corners.
5. Right-click or U undoes one change. X clears the selected feature. S validates and saves. R reverts unsaved edits. Q exits. Save before closing the window.
6. Inspect --preview exports under results/real_video. Green marks left, blue right, amber threshold, pink polygon and white corners. Missing features remain unscored.

The local data/real/annotations/<clip>.json records original pixel coordinates (origin top left), source hash, target, timestamps and provenance. visual_draft_480 indicates approximate assistant labels from reduced-size source frames. A manual edit changes provenance to manual and does not constitute verification. Keep a local backup before editing if you want to preserve earlier label versions. Source clips and JSON are ignored by Git.

## 13.1F-I | Frozen baseline

Use the registered development recordings. For athletic tracks register with --surface athletic_track and label the entire paved track across all lanes. The two outer surface boundaries define the target. Keep the local registry, annotations and results together for reproducibility. Git excludes all three.

```powershell
conda activate uav-landing
$env:MPLBACKEND = 'Agg'
$env:OPENCV_FOR_THREADS_NUM = '1'
python -m pytest -q tests/test_evaluation_metrics.py tests/test_real_video.py tests/test_annotations.py
python -m pytest -q tests
python -m real_video.evaluate_dataset --report-only --output results/real_video/baseline
$run = "results/real_video/dev_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m real_video.evaluate_dataset --split development --output $run
Import-Csv "$run/accuracy.csv" | Where-Object primary -eq True | Format-Table group,method,eligible,tp,fp,fn,precision,recall
Import-Csv "$run/outcomes.csv" | Format-Table
Import-Csv "$run/availability.csv" | Format-Table
Import-Csv "$run/timing.csv" | Format-Table
Invoke-Item "$run/overview.png"
Invoke-Item "$run/atheletictrack_01/review/000000.jpg"
```

A fresh run requires a new folder. Skip the report-only command if the local baseline is missing. Report-only uses the cached manifest labels and checks the frame CSV hash. It ignores later edits to local labels. Use a fresh run after edits. Do not pool separate label provenance or development and holdout flights.

The baseline requested one thread via the environment, but OpenCV 5.1.0 reported 22 threads in the manifest. Clips ran sequentially. Treat timing as local measurements with unverified internal parallelism.

### F | Localization

In scores.csv, x increases right and y down in original pixels. For each integer row supported by both fitted lines and both annotated polylines, interpolate label x and evaluate fitted x = a*y + b. At least two rows must overlap. Coverage is the fraction of the common labeled span compared. For each side average abs(predicted x - labeled x) / labeled width over rows. The worse side must be at most 0.10 for a match. This accounts for perspective narrowing. A centered lane can have zero center error and still fail. Center error uses the midpoint of the two sides. Positive signed bias points right. Compare coverage alongside error since even a short overlap can pass.

Corner candidates require a complete polygon label for localization. Intersection over union is shared mask pixels divided by pixels in either mask. A match requires at least 0.50. Misses contribute zero overlap. Threshold error averages Euclidean distances from the two predicted near corners to labeled near endpoints when both a polygon and segment exist. It assumes conventional corner ordering.

Accuracy is pooled by counting labeled frames within each group. A misplaced prediction counts as one false positive and one false negative. Precision = TP/(TP+FP), recall = TP/(TP+FN). Blank means undefined. Unknown targets and missing features are skipped. Explicit absent labels can test false alarms. Compare the primary rows with alternative limits in accuracy.csv. Each mean has its own sample count. These provisional criteria have no flight authority.

### G-I | Continuity, batch review and diagnosis

Availability counts any returned output. Gaps use elapsed time from first missing frame to next output with a nominal final frame period at clip end. Only internal gaps count toward recovery time. Check gaps.csv for initial, terminal and never-seen cases. Motion compares consecutive available fits at the midpoint row of their common support. Both camera motion and switching lines can move the center. Timing measures both detectors and shared geometry together, excluding decoding, overlays and saving.

Read statuses.csv for internal rejection reasons and outcomes.csv for label comparisons. A rejected fit can be appropriate. A too_narrow result means the failed fit averages below 80% of labeled width at the primary cutoff. Disjoint means insufficient common rows. Inspect review JPEGs with red predictions against green and blue label edges before attributing a cause. The overview marks evaluated successes and failures over the raw output timeline. Unmarked frames have no verdict.

## 13.2A-H | Offline exterior boundary comparison

Run from the repository root after creating the 13.1 development snapshot. The command checks the exact registered sources, annotations and timestamps, reuses the frozen frame CSVs and refuses to overwrite an existing output folder.

```powershell
conda activate uav-landing
$env:MPLBACKEND = 'Agg'
python -m pytest -q tests/test_surface_detector.py
python -m pytest -q tests
$run = "results/real_video/surface_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m real_video.compare_surfaces --baseline results/real_video/baseline --output $run
Import-Csv "$run/accuracy.csv" | Where-Object { $_.subset -eq 'original' -and $_.primary -eq 'True' } | Format-Table model,group,eligible,tp,fp,fn,precision,recall
Import-Csv "$run/scores.csv" | Where-Object { $_.model -eq 'surface' -and $_.result -ne 'match' } | Format-Table clip,frame,audit,result,worst_edge,coverage
Import-Csv "$run/timing.csv" | Format-Table
Invoke-Item "$run/comparison.png"
Invoke-Item "$run/difficult_01/000104.jpg"
```

### A | Label audit

compare_surfaces.audit samples BGR differences across each original stroke at offsets of 1% image width along its normal. A median Euclidean difference below 20 on either side triggers review. This flag is heuristic. A strong transition can also be paint. Check scores.csv and the native JPEGs (red predictions, green and blue labels). The original subset preserves 13.1 scoring. The shared_rows subset requires ordered, non-crossing sides with a common vertical interval for positive examples. Both retain weak-contrast pairs. Never interpret these checks as independent ground truth.

### B-E | From pixels to boundary candidates

surface_detector.chroma resizes to 480 px wide, smooths and computes (G - B - 0.65 max(R-G,0)) / (max(R,G,B)+12). With BGR channels in 0-255, the ratio reduces sensitivity to a common exposure multiplier. The offset limits dark-pixel noise. The red correction retains red tracks. Neutral paint stays with gray pavement. The method assumes greener or yellower surroundings and can fail with strong colour casts.

regions thresholds at three levels, closes small holes and removes isolated patches. It removes runs touching the image sides and splits abrupt narrowing to reduce connections to sky. candidates fits x = a*y + b by least squares on paired component limits, trimming joint residuals. Checks include visible support, outward divergence, increasing width, fill, bilateral colour contrast and line residuals. The method assumes moderate bank and straight edges. Pixel centers are mapped back through the resize before scoring.

### F-G | Tracking and abstention

Use a new SurfaceDetector per sequence and call process(bgr, seconds) in order. The score weights contrast, retained rows, vertical extent, width and residual quality by 30%, 25%, 20%, 10% and 15%. It is uncalibrated. Ranking penalizes the largest edge displacement on the shared interval with the last accepted pair. Linear differences attain their largest absolute value at an endpoint. Disjoint support is treated as a jump. Reject weak scores below 0.62, jumps over 9% image width, competing fits within 0.04 rank and over 8% apart, and pairs starting below 75% image height. Memory expires after 0.25 s. No stale estimate is emitted. frames.csv records each decision. A rejected frame can still have a high appearance score.

### H | Interpretation

The 13.1 corner detectors are unchanged and outside this boundary comparison. The surface timing measures process alone. Do not compare it as a speedup against 13.1 paired timings. Availability, gaps, motion and accuracy use the same functions in both arms. The road fixture in tests/test_surface_detector.py deliberately documents a known false positive. An unmarked road and an authorized strip may be visually indistinguishable. No operational controller consumes these results.

## Phase B collection guide

Use data/real/videos for video originals, data/real/images for stills and data/real/incoming for source notes or complete downloaded datasets. All are ignored by Git. Preserve supplied masks, class maps, license and attribution. Do not rename or replace existing registered files. Use unique names such as site03_flight02_approach01.mp4. No registration or conversion is needed yet.

Prefer continuous forward onboard views from far approach to rollout or go-around, including the periods when the target leaves view. Keep original frame rates, aspect ratio and quality. Include varied cameras, surface types, sites, shadows, overcast, bank, offset, blur, cropping and visible aircraft noses. Include hard negatives such as roads, taxiways, parking lots, fields and scenes facing away from a strip. Include views containing both a runway and a plausible distractor. For grass, supply evidence of the intended boundary or mark it unknown. For tracks include the whole width and paint. Never infer a boundary from a guessed width.

Keep a local notes file with filename, site alias, flight or recording group, source URL or owner, permission/license, intended surface, target visibility, lighting, camera and any known edits. Use unknown when necessary. Keep all excerpts, stills and derivatives of a recording together. Reserve entire unseen sites before tuning. No new flights are requested.
