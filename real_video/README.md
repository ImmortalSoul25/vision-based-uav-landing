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

Prefer continuous forward onboard views from far approach to rollout or go-around, including the periods when the target leaves view. Keep original frame rates, aspect ratio and quality. Include varied cameras, surface types, sites, shadows, overcast, bank, offset, blur, cropping and visible aircraft noses. Include hard negatives such as non-target side roads, taxiways, parking lots, fields and scenes facing away from a strip. Include views containing both a runway and a plausible distractor. For grass, supply evidence of the intended boundary or mark it unknown. For tracks include the whole width and paint. Never infer a boundary from a guessed width.

Keep a local notes file with filename, site alias, flight or recording group, source URL or owner, permission/license, intended surface, target visibility, lighting, camera and any known edits. Use unknown when necessary. Keep all excerpts, stills and derivatives of a recording together. Reserve entire unseen sites before tuning. No new flights are requested.

## 13.2I | Segmentation masks

Use the uav-landing environment from the repository root. Pillow reads stills by their content, including AVIF photos with misleading extensions. Coordinates refer to the EXIF-oriented RGB image. Video files use the same decoder and timestamps as 13.1. Pass an individual file or a folder of stills. Folder navigation is alphabetical, non-recursive and ignores videos. Video frames and folder positions start at zero.

```powershell
conda activate uav-landing
python -m real_video.annotate_masks data/real/images
python -m real_video.annotate_masks data/real/videos/difficult_02.mp4 --start 119
python -m real_video.annotate_masks data/real/videos/road_01.mp4
```

### Labeling convention

| Key | Stored ID | Meaning |
| --- | ---: | --- |
| 0 | 0 | Confirmed background such as sky and surrounding vegetation |
| 1 | 1 | Visible intended landing surface, including all track lanes and paint |
| 2 | 2 | Other pavement such as a road or taxiway |
| 3 | 3 | Visible aircraft structure, including nose and wings |
| 4 | 255 | Unknown, ambiguous or occluded area to exclude from the loss |

1. Select the class and left-click around a visible region. Enter closes the polygon. Repeat for other regions. Leave unseen portions out. No grass runway targets in this phase.
2. Drag a white vertex to correct it. Shift-click starts a new outline near an existing vertex. Right-click removes the last unfinished point or a nearby completed vertex. Removing a triangle vertex deletes that polygon. X discards the open outline or last polygon. U undoes and Y redoes.
3. Use the wheel at the cursor or +/- at the center to zoom. Middle-drag pans. Z resets. H toggles the overlay. Purple indicates ignored pixels.
4. V cycles unknown, visible, absent. Closing a target polygon selects visible. For a confirmed non-target road scene, select absent, outline other pavement and ignore uncertain areas. Absent alone does not label unknown pixels as background.
5. F toggles the unpainted area between ignore (default) and background. Only choose background if the remainder was inspected. S saves a draft. B explicitly records a human review and saves. Review requires known visibility and at least one supervised pixel. A partially supervised mask may still contain ignored pixels.
6. A/D step backward/forward. J/K move ten positions. On an empty video frame, C copies polygons from the nearest earlier saved frame, including drafts. It resets visibility and fill to unknown/ignore. Verify every vertex against the new frame. This is manual reuse without motion compensation.
7. R reverts to the last save. Save or revert before navigation or Q. Closing the native window directly loses unsaved work. Reading backward replays the decoder to preserve frame identity.

### Storage and export

Each JSON file in data/real/annotations/segmentation_v1/<first 16 SHA-256 digits>/<8 digit frame>.json holds the full file digest, frame, clock, time, dimensions, draft/review status, visibility, provenance, optional copy origin, fill value and polygons. Each polygon has class_id and points in original integer [x,y] pixels from the top left. Each still is frame zero. Existing 13.1 keyframe files remain independent. Renaming a file preserves its identity. A changed file gets a different digest. Simultaneous stale edits are rejected when a changed file is detected on save.

Export to a fresh directory. Use --include-drafts only for visual inspection. A reviewed-only export with no eligible labels reports an error. A completed export has a manifest.json with label snapshots and class pixel counts. Hash-based names identify source and frame. Duplicate source bytes in the same folder export once.

```powershell
$run = "results/ml/masks_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m real_video.annotate_masks data/real/images --export $run --include-drafts
Invoke-Item $run
# After explicit review with B
python -m real_video.annotate_masks data/real/images --export "${run}_reviewed"
python -m pytest -q tests/test_segmentation.py tests/test_annotations.py
python -m pytest -q tests
```

Rasterization fills polygons independently so overlaps in a class form a union. Paint order from lowest to highest is unpainted fill, background, other pavement, target, aircraft, explicit ignore. Draw order does not change the result. A target fully hidden by higher classes cannot be marked visible. Avoid drawing behind occluders when their extent is unclear.

- *_classes.png stores one unsigned byte per pixel with the five IDs above.
- *_binary.png maps target to 1, supervised non-target classes to 0 and ignored pixels to 255.
- *_preview.png is an inspection overlay. Never use it as a training mask.

Both ID files are lossless and read back after writing. Load without colour conversion, resize masks only by nearest neighbour and use ignore_index=255 for future cross-entropy training. A pixel value of 1 looks nearly black in a normal viewer. Use the preview to inspect it. The editor does not assign dataset splits or grant permission to use a source.

## 13.2J Dataset intake and review

Run from the repository root. Each run requires a fresh output directory. The optional shortlist comes from the earlier local visual review. Without it the importer still works but no manual selections are attached. Keep all media and reports local.

```powershell
conda activate uav-landing
$out = "results/ml/intake_$(Get-Date -Format yyyyMMdd_HHmmss)"
$opts = @()
$csv = "results/real_video/intake_review/shortlist.csv"
if (Test-Path $csv) { $opts = @("--shortlist", $csv) }
python -m real_video.prepare_dataset --output $out --workers 6 @opts
python -m real_video.verify_dataset $out
Start-Process "$out/index.html"
Import-Csv "$out/similar.csv" | Format-Table
python -m pytest -q tests/test_prepare_dataset.py
python -m pytest -q tests
```

1. **Registry.** In prepare_dataset.py, registry records source metadata. Use registry.json for source summaries and samples.jsonl for provenance and per-image measurements. Original split names are evidence only. A missing registry.json indicates an incomplete run. The optional --repair-paths updates stale local video metadata by matching file hashes.
2. **COCO.** In import_masks.py, coco_entries resolves images within each split. polygon_mask intersects each scanline at y+0.5 with polygon edges, fills alternating spans at pixel centres and unions components. This convention can differ by boundary pixels from other rasterizers. Subpixel fragments are flagged. Inspect multiple instances before choosing a landing target. For airport_runways_03, only Runway polygons contribute target pixels. Numbers and letters do not change the surface. Aircraft bounding rectangles are ignored conservatively. A runway box alone provides no mask.
3. **PNG.** Without a verified key the second airport masks remain quarantined. Supply --palette path.json only after confirming the legend and permission. JSON fields source and permission contain evidence references. The rgb object maps each observed six-digit hexadecimal RGB string without a hash sign to an integer class. Do not infer IDs from colour or palette index.
4. **Tracks.** convert_coco uses the ground region across all lanes. Lane lines alone are insufficient. Check curves and camera viewpoint manually. A shortlist mark requires matching dataset, split, filename and hash.
5. **Roads.** Roads can be landing targets. Orange shows source geometry only. No road mask is exported without a reviewed editor annotation. Use the gallery selection filter to prioritize the 51 shortlisted roads. Open the original with `python -m real_video.annotate_masks "data/real/incoming/roads_01/train/<filename>"`. Trace the designated straight main segment as 1 and confirmed non-target branches or bends as 2. Leave uncertain junctions, vehicle occlusions and ambiguous continuations ignored. Save a draft with S or mark reviewed with B, then rebuild the snapshot. The editor label replaces the entire source geometry for that image. A straight appearance alone cannot establish site suitability. The remaining pixels in COCO images are unknown. IDs are 0 background, 1 target, 2 other pavement, 3 aircraft and 255 ignored. Binary masks retain 255 and map known non-targets to zero. Treating ignored pixels as background would teach false negatives. Neither a road polygon nor a runway polygon verifies the entire scene.
6. **Visibility.** target_pct is 100 times target pixels divided by image area. Positive coverage below 1%, 5% and 20% gives tiny, small and medium bins respectively, then large. This does not measure range. geometry fits each edge as x = a*y + b by least squares in pixels from the top left, x right and y down. Only sufficiently wide rows with both edges inside count. With at least five rows and 5% of image height, outward slopes, mean absolute error at most 2.2% of width and gaps below 2% give a straight candidate. Cropping, bank or multiple surfaces can fool this heuristic.
7. **Leakage.** dataset_review.group_rows links source families, sequences, flights and exact copies. Similarity candidates use at most three changed difference-hash bits and mean absolute grayscale difference at most five on 32 by 24 thumbnails. Inspect similar.csv and overlap groups manually. Repeated scenery can escape matching and low-contrast scenes can collide. Confirm actual flights and sites before partitioning.
8. **Videos.** select_video keeps endpoints and labelled frames. With default settings it samples changes at one-second intervals using mean absolute brightness change on a 64 by 36 image, threshold eight, with a four-interval spacing fallback. These frames remain correlated. Preserve frame numbers and flight IDs.
9. **Validation.** dataset_review.finish writes the local gallery, inventory.csv and issues.csv. verify_dataset.verify reopens artifacts and checks file membership, dimensions, mask integrity and binary semantics. Review the original beside each overlay. File consistency cannot establish correct labels, permission or independence. All rows remain excluded from training.

## 13.2J.10 Road review

From the repository root, use the existing local queue or build one from a corrected J snapshot. Build requires a fresh output directory. The queue includes every available road image with a nonempty source polygon. Selected images come first, then other proposals and manual cases. All proposals are advisory.

```powershell
conda activate uav-landing
python -m real_video.road_review review
# Rebuild separately from an existing snapshot
python -m real_video.road_review build --snapshot results/ml/intake_j_roads --output results/ml/road_v2
python -m real_video.road_review review --output results/ml/road_v2 --start 0
python -m pytest -q tests/test_road_review.py
```

Orange outlines trace source pavement. Red marks on the left indicate possible splits, jumps and bends from simplified outlines. They may miss intersections or flag ordinary clipping. Green shows an unsaved suggestion. SHORT means less than 20% of image height. H toggles overlays. Inspect obstacles and actual boundaries at full resolution. No image establishes clearance, physical length or authority to land.

- P loads the green suggestion for editing on a fresh label. Drag vertices, or draw manually with 1 and Enter. Mark confirmed secondary pavement with 2 and uncertain areas with 4. Leave unknown pixels ignored.
- S saves a draft. B explicitly saves reviewed work. D advances and A goes back. R reverts unsaved work. Q exits. The queue resumes at the last position unless --start specifies a zero-based index.
- N records rejection of the suggestion only and advances. It never creates a negative label. D skips without rejection. Existing saved labels take priority and cannot be rejected with N. Identical files share the same digest-based label.
- Rebuild the J snapshot in a fresh directory after reviewing. Only reviewed road annotations enter masks. Queue markers stay in the queue folder.

The near-to-far fit uses single contiguous unclipped spans at least 4% of image width and six pixels wide. A run must reach 55% of frame height and span at least 12% of image height and ten rows. Independent least-squares edge lines must widen downward and stay within max(2 px, 2.2% of width) of every edge sample. Inward shifts compensate for maximum outward error and raster rounding. A final filled polygon check requires containment. This conservative approach can shrink the strip, miss off-axis roads and propose short stretches near junctions. Coverage is not accuracy.

## 13.2K.1 Synthetic pilot

No bulk road review is required. In either editor Ctrl-click an existing polygon edge to insert a vertex, drag to refine and use U to undo. The road proposal is an editable starting shape. Separate polygons can describe disconnected regions. Unreviewed real road scenes remain excluded.

```powershell
conda activate uav-landing
$out = "results/ml/k1_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m simulation.synthetic_dataset --output $out --seed 132 --groups 24 --width 640 --height 360 --fov 70
python -m simulation.synthetic_dataset --verify --output $out
Start-Process "$out/index.html"
python -m pytest -q tests/test_synthetic_dataset.py tests/test_road_review.py
```

Use a fresh output folder. Groups cycle through campus straights, side junctions, full-width tracks, marked and unmarked strips and curved pavement without a target. Four independently perturbed views share a scene family. They are not a flight trajectory. Preserve family IDs across runs. No splitting or training is performed.

For pixel (u,v), ground() rotates the calibrated ray into down-positive world coordinates with R transpose times inverse K times [u,v,1]. At camera altitude h metres, the ray reaches z=0 at scale h/d_z for positive down component d_z. Other rays see sky. surface() evaluates the designated straight region in metres at each intersection. Labels are 0 background, 1 intended strip including paint, 2 other pavement and 255 ambiguous junction. render() perturbs appearance separately. Blur leaves geometric labels unchanged. No contour vertex limit applies.

samples.jsonl stores scene dimensions, pose, appearance seed and hashes. The gallery uses imported status for compatibility, with synthetic flags and training_ready false. Review branch overlap, the curved negatives and cropped views. These simplified textures, bends and shadow patterns need real-data comparisons. The dimensions, poses and optics are sampling assumptions, not measured SkyHauler specifications.

## 13.2K.2 through K.10

This is offline segmentation data. No training, autopilot commands, flight testing or final partitions. Run from the repository root. Output folders must be new. Default audit inputs are the corrected J snapshot and optionally the K.1 baseline. Omit --baseline when unavailable. Generation and verification do not need real footage.

```powershell
conda activate uav-landing
$out = "results/ml/k10_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m simulation.synthetic_sequences --output $out --groups 128 --frames 16 --seed 13210 --width 384 --height 216 --fov 70 --workers 4
python -m simulation.synthetic_sequences --output $out --verify
python -m simulation.synthetic_audit $out --real results/ml/intake_j_roads --baseline results/ml/k1
Start-Process "$out/index.html"
Start-Process "$out/approaches.avi"
Get-Content "$out/audit.json"
python -m pytest -q tests/test_synthetic_sequences.py
```

Use --groups 8 --frames 8 for a smoke run. Use multiples of 32 groups for even layout and lighting coverage. Larger frames or more samples cost disk, memory and time. Keep the same family together across reruns, even with different resolutions. The gallery shows the J-style overlays. The AVI uses the first sequence per layout, one source/overlay pair per sampled instant, with an extra frame interval at the end of each clip. examples.jpg selects large visible regions from the last quarter of each layout and is not a random sample.

### How the stages work

- K.2 and K.3 in simulation/synthetic_world.py. The K.1 ground rays index world-space noise at several frequencies. Each scene has fixed material and road dimensions. layout() varies shoulders and edges along the road. The designated strip is 1, adjacent pavement 2, unambiguous background 0 and uncertain junction overlap 255. Paint stays inside the target class. The marked strip has a parallel taxiway.
- K.4. Renderer.objects_in_view projects simplified static boxes and tree silhouettes with the current camera matrix. Far-to-near drawing approximates visibility. The object footprint in the image is ignored, including vehicles over a designated target. hidden_before_distortion counts target pixels covered before lens remapping. It is not an obstacle-clearance decision. Some objects may overlap unnaturally.
- K.5. Clear, overcast, haze and dusk vary exposure, sky, procedural shadows and atmospheric fade. At range d metres, transmission exp(-d/L) blends scene colour with sky. L is a synthetic scale of 95 or 720 metres. Shadows and sky are approximations, not a physical light simulation.
- K.6. Radial distortion maps ideal radius r to r times (1 + k1*r squared) in normalized coordinates. OpenCV maps output pixels back to ideal rays. Linear interpolation is used for imagery, nearest neighbour for IDs, 255 for undefined rays. Jitter is applied to the camera pose in degrees. Noise, vignetting and a 1/3/5-pixel directional blur kernel affect the image only. This models appearance, not calibrated optics, rolling shutter or measured exposure-time motion.
- K.7 in simulation/synthetic_sequences.py. sequence() integrates FixedWingAircraft with RK4 steps no longer than 0.05 s, variable horizontal wind knots every two seconds and bounded open-loop commands. Six seconds per run, samples at i*6/(N-1) seconds. Distance, cross-track and altitude are metres. Pitch includes the existing angle-of-attack convention and a synthetic mount angle. Each row records state, pose, wind, scene, family and frame. No feedback controller or landing outcome is evaluated.
- K.8. Curve-only, parking and fork layouts are designated negatives. Their pavement is 2 even when parts look straight. Real site designation may be ambiguous without context. No universal definition of landability follows from these examples.
- K.9 in simulation/synthetic_audit.py. All compared images are resized to 320 by 180. appearance.csv contains grayscale mean and population standard deviation, mean HSV saturation on a 0–255 scale and percent of pixels selected by Canny thresholds 60/140. audit.json reports frame-weighted percentiles 10, 50 and 90. Related frames are not independent observations. These are descriptive appearance comparisons only.
- K.10. generate() uses deterministic per-family seeds and checks available space. verify_sequences() reopens the images and masks, validates hashes, binary labels, timing, negative classes and sequence membership. A successful audit also decodes the complete preview. Samples remain unsplit and training_ready false. The frames directory is empty because synthetic source images are stored under images, while frames is reserved for extracted real video.
