# 13.2I.0 | Local segmentation training benchmark

This is an offline capacity test for a lightweight segmentation architecture. It randomizes weights and inputs, updates the model in memory and discards it. No pretrained weights, private footage, cloud account, or training labels are needed.

## Environment

One-time installation for the tested Windows Intel build (skip for the existing environment):

```powershell
conda create -n uav-landing-ml python=3.11 pip -y
conda activate uav-landing-ml
python -m pip install torch==2.16.0+xpu torchvision==0.29.2+xpu --index-url https://download.pytorch.org/whl/xpu
python -m pip install -r ml/requirements.txt
```

This build also runs CPU workloads. On a different platform, install a matching Torch and Torchvision pair for its hardware instead of the Windows Intel packages. The benchmark uses no hosted services.

Use the separate Python 3.11 environment for the benchmark. Keep the original simulation environment for the project tests. The two environments have separate requirements. Run these commands in PowerShell from the repository root.

```powershell
conda activate uav-landing-ml
python -m pip check
python -m pytest -q ml/test_benchmark.py
$run = "results/ml/local_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m ml.benchmark --output $run
Get-Content "$run/hardware.json"
Import-Csv "$run/benchmark.csv" | Format-Table device,mode,width,height,batch,images_s,sampled_rss_mib,peak_tensor_mib,hours_2000x50
conda activate uav-landing
python -m pytest -q tests
```

Use a fresh directory on every invocation. The default sweep tests CPU and available accelerators. A missing accelerator is recorded and skipped in auto mode. Explicit selection of a missing device fails. A failed gradient probe or training case is an error. Check the errors array before interpreting partial results.

To reproduce the three recorded runs, use the following commands. Each writes a new folder.

```powershell
conda activate uav-landing-ml
$stamp = Get-Date -Format yyyyMMdd_HHmmss
python -m ml.benchmark --device cpu --output "results/ml/cpu_$stamp"
python -m ml.benchmark --device xpu --output "results/ml/xpu_$stamp"
python -m ml.benchmark --device xpu --sizes 320x320 512x288 --batches 4 8 --warmup 5 --steps 50 --output "results/ml/xpu_long_$stamp"
```

## What a step measures

1. Check that differentiating the sum of squared tensor elements yields twice each element. Copy the result to the CPU to verify it.
2. Build Torchvision LR-ASPP with MobileNetV3-Large. The backbone extracts features. The head combines features from different resolutions to return two scores per pixel. Head mode freezes the backbone and its batch-normalization statistics. Full mode updates both parts.
3. Generate a fixed FP32 batch of RGB tensors and random binary masks using seed 42. At every pixel the cross-entropy is the negative log probability assigned to the selected class. Average across pixels and images, backpropagate, and apply AdamW. Check finite loss and a nonzero classifier bias change. Random labels have no semantic meaning.
4. Exclude startup and warm-up steps. Synchronize accelerators before and after each timed step so queued work is included. Report the mean, median and nearest-rank 95th percentile in milliseconds. With ten samples the latter equals the slowest step.
5. Sample the process resident set after each step. This includes Python, libraries and cached allocations, can carry over from earlier cases, and may miss transient peaks. Accelerator tensor allocator peaks are a separate measurement. Shared graphics memory can overlap system RAM. Do not add the two figures.

For a batch of B images taking t milliseconds, throughput is 1000 B / t images per second. For N images and E epochs the estimated seconds are ceil(N / B) times E times t / 1000. The final partial batch is charged as a full batch. The 82-image scenario reflects a provisional track training shortlist. The 2,000-image scenario is a planning example.

These are compute-only projections. The same batch is reused, so timings exclude disk reads, label preparation, augmentation, transfers, validation, checkpointing and long-term thermal effects. Compare like-for-like settings while plugged in under similar power and background loads. The 512x288 option tests a widescreen tensor. Real image resizing and padding will be decided separately.

## Local reference measurements

Intel Core Ultra 7 155H, Intel Arc integrated graphics, driver 32.0.101.8974. The CPU run used six PyTorch threads. Short runs measured ten steps after three warm-ups. The longer XPU run measured fifty after five.

| Input | Batch | CPU full, short (images/s) | XPU full, short | XPU full, longer | XPU head, longer | XPU full peak tensors (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256x256 | 4 | 9.34 | 37.73 | — | — | 333 |
| 320x320 | 4 | 6.24 | 39.20 | 35.88 | 127.82 | 502 |
| 320x320 | 8 | — | — | 45.57 | 156.21 | 960 |
| 512x288 | 4 | 4.55 | 30.26 | 32.55 | 110.49 | 706 |
| 512x288 | 8 | — | — | 31.41 | 119.98 | 1365 |

Use XPU at 320x320 batch eight for an initial throughput trial. For a 16:9 workload try 512x288 batch four. Repeat with the actual input pipeline before budgeting a long run.

## 13.2L Dataset partitions

Run from the repository root with uav-landing. No PyTorch or cloud access is needed. The frozen local release is results/ml/l_final. It references results/ml/k10 and results/ml/intake_j_roads. Do not use preliminary l1 or l_release folders. Use the same seed and source snapshots for reproducibility. Keep the test manifest out of model selection.

```powershell
conda activate uav-landing
python -m ml.partitions --output results/ml/l_final --verify
Import-Csv results/ml/l_final/balance.csv | Format-Table split,images,families,target_pct_known,ignored_pct
Start-Process results/ml/l_final/priority.jpg
python -m pytest -q tests/test_partitions.py
# Optional independent rebuild in a fresh directory
$out = "results/ml/l_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m ml.partitions --real results/ml/intake_j_roads --synthetic results/ml/k10 --seed 13212 --output $out
python -m ml.partitions --output $out --verify
```

**Reading the manifests.** Each JSON line in train.jsonl, validation.jsonl and test.jsonl identifies a K.10 row. Resolve source, classes and binary relative to results/ml/k10. Load masks as native integer pixels, use nearest-neighbour interpolation for any mask resize and exclude 255 from loss and metrics. Binary 0 includes confirmed non-target pavement, 1 is the target. The multiclass map distinguishes pavement 2. Class 3 has no examples in this release. Use the split-specific training_ready flag. Upstream snapshots stay unchanged.

**Allocation.** assign() requires a balanced multiple of 128 K.10 approaches with four weather conditions and eight layouts. It orders families by seeded SHA-256 and assigns one quarter of each layout/weather cell to evaluation. Rotating validation and test cells preserves equal layout and weather totals. With 128 sequences each evaluation set sees two of four weathers per layout. They do not both cover every combination. rebalance() exchanges whole families within each cell only when this lowers the sum of squared differences from proportional counts divided by max(expected count, 1). Features are material, size bins, occlusion, border contact and summed target area fractions. The greedy search is deterministic and may stop at a local optimum. No model scores determine membership. Never search seeds to improve test scores.

**Verification.** The verifier reopens K images and both snapshots' mask artifacts, recomputes membership and checks file digests and manifest order. It rejects cross-split family, group, renderer seed, sequence, site or flight links where supplied. families.csv and balance.csv summarize the release. report.json pins input metadata and manifest hashes. A changed or missing source requires investigation. This is a consistency check, not an independent certification of unknown site identities or scene realism.

**Real data.** review.csv and excluded.jsonl record one primary reason per J record. Paths to J masks and previews are relative to the J snapshot. Real source paths are relative to data/real. Excluded originals are not rehashed by this release. Imported target polygons without supervised negatives are unsuitable for this complete-mask baseline. priority.csv and priority.jpg reduce positive-only review to one example per linked group, preferring a straight fit then larger coverage. Candidates may still have bends, ambiguous exterior edges or unresolved rights. They are not labels approved for training.

For a future real benchmark, establish recording permission, site ID, flight ID and complete target/negative annotations. Reserve new sites before model development. Group overlapping clips, augmentations and nearby frames together. Existing videos contributed to development. Synthetic test results only measure generalization within the simulator. Keep the baseline fixed and version any expanded release separately.

## 13.2M.1 through M.8

The diagnostic experiment uses random initialization, no downloads and only the frozen train and validation manifests. Run from the repository root. Use unique output folders for new experiments. The ML environment uses the existing Intel build above. The CPU option is --device cpu. Keep the device and configuration unchanged when resuming.

```powershell
conda activate uav-landing-ml
$base = "results/ml/replay_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m ml.preflight --output "$base/preflight.json"
python -m pytest -q ml/test_training.py
python -m pytest -q ml
python -m ml.train --mode smoke --epochs 1 --lr 0.0001 --width 320 --height 180 --output "$base/smoke"
python -m ml.train --output "$base/default" --epochs 40
python -m ml.train --output "$base/default" --resume --epochs 180
python -m ml.check_overfit "$base/default"
python -m ml.train --output "$base/fast" --fast-bn --epochs 40
python -m ml.train --output "$base/fast" --fast-bn --resume --epochs 180
python -m ml.check_overfit "$base/fast"
python -m ml.train --output "$base/hard" --fast-bn --hard-negatives --epochs 120 --interval 20
python -m ml.check_overfit "$base/hard"
Import-Csv "$base/hard/history.csv" | Format-Table epoch,train_loss,eval_loss,train_iou,eval_iou,eval_false_frames
Start-Process "$base/hard/reloaded.png"
```

### What these checks exercise

M.1 uses benchmark.probe and preflight.inspect to verify the device gradient, versions, partition separation, transformed sample count and target survival. The preflight uses 320 by 180 with epoch-zero augmentation on training only. M.2 manifest verifies release fingerprints, roles and counts. load_pair checks image and class PNG digests, native modes, sizes and the binary conversion. Relative paths refer to results/ml/k10. Keep 255 excluded everywhere. The test partition is rejected.

M.3 transform uses Pillow for paired flips and rotations up to five degrees, with brightness and contrast applied only to RGB. RGB is bilinear, class IDs are nearest-neighbour. Padding is ignored. Resize preserves aspect ratio, then ImageNet channel mean and standard deviation normalize the tensor. Augmentation depends on seed, epoch and sample ID. No augmentation in overfit or evaluation. A horizontal flip is valid for binary labels but would need separate handling of signed pose metadata.

M.4 network builds LR-ASPP MobileNetV3-Large with two output channels at input resolution. The margin z is foreground logit minus background logit. Its sigmoid p is the target probability. M.5 objective averages weighted binary cross-entropy and soft Dice loss. CE weights are 3 for known target pixels and 1 for confirmed negatives. Divide by the sum of valid weights. Soft Dice is (2 sum(p*y)+1)/(sum(p)+sum(y)+1) over valid pixels, summed over a batch. Weight 3 is a starting hypothesis. M.6 Metrics aggregates TP, FP, FN and TN globally at p > 0.5. Undefined ratios are null. A negative frame counts as a false alarm for any predicted positive on known pixels. This is a strict diagnostic. Grey in the preview is ignored supervision in all three mask panels. The columns are RGB, reference, probability and prediction.

M.7 run_epoch uses AdamW with clipped gradients, evaluation mode without gradients, and sample-weighted batch losses. Each new run writes config.json, initial.json, history.csv, images and atomic last.pt and best.pt files. Recovery restores optimizer, parameters, buffers, epoch history and torch RNG states. It verifies run settings and manifest identity. Epoch count is a total, not an increment. Overfit checkpoints are periodic and full-mode checkpoints are per epoch. Restore only local trusted checkpoints. Smoke runs perform two updates and check two validation batches. These numbers do not estimate generalization.

M.8 subset selects one frame per layout, preferring large positive regions. The first negative in each negative layout is replaced by the largest other-pavement area with --hard-negatives. Default diagnostic settings are eight examples, 256 by 144, AdamW LR 0.002, no augmentation and a single update per epoch. Evaluation uses those same eight training images. ML checks are separate from the main test suite.

### Findings and next run

Default normalization used momentum 0.01 and 0.1. At 180 steps the model memorized examples in train mode while evaluation predicted background everywhere. check_overfit reloads last.pt on CPU and compares eval with a single in-memory batch normalization refresh from training examples only. It verifies all learned parameters stayed identical. The diagnostic never writes the modified weights. Fast BN uses 0.1 throughout the fixed-batch diagnostic only. It cannot be enabled for smoke or full runs. Small XPU numerical variations are possible.

The actual local runs are under results/ml/m8, m8_bn, m8_hard and m7_smoke. Use m8_comparison.png and each folder's history.csv for the local comparison. Do not deploy or warm-start from these diagnostic checkpoints. For M.9 start fresh, choose full-run settings explicitly and watch batch-normalization drift, validation target IoU and negative-frame errors. The default CLI learning rate and epochs are for diagnostics. Do not select models on the test partition.

### Main regression suite in short batches

```powershell
conda activate uav-landing
$env:MPLBACKEND = "Agg"
$env:TEMP = $env:TMP = (Resolve-Path results).Path
$files = @(Get-ChildItem tests/test_*.py -Name | Sort-Object | ForEach-Object { "tests/$_" })
for ($i=0; $i -lt $files.Count; $i+=12) {
    $end = [Math]::Min($i+11, $files.Count-1)
    $batch = $files[$i..$end]
    python -m pytest -q @batch
    if ($LASTEXITCODE) { throw "Regression batch failed" }
}
```

## 13.2M.9 and M.10

Run from the repository root. The original full baseline is results/ml/m9. Only use the frozen train and validation manifests from results/ml/l_final with images under results/ml/k10. Do not start from the memorization experiments. No downloaded weights. No test or real images enter either command.

### Reproduce the XPU run

```powershell
conda activate uav-landing-ml
$run = "results/ml/m9_$(Get-Date -Format yyyyMMdd_HHmmss)"
$options = @("--mode","full","--output",$run,"--device","xpu","--epochs","30","--width","320","--height","180","--batch","8","--lr","0.0001","--weight","3","--seed","13213","--cache")
python -m ml.train @options
```

If interrupted after a complete epoch, keep the same folder, options and device and run `python -m ml.train @options --resume`. The intended total is 30 epochs. The optional cache keeps verified input pairs in RAM before augmentation. Do not edit the files during training. Without caching, the loader checks files on every read. Sampling is seeded but exact floating-point agreement across devices or runs is not guaranteed.

### Verify saved models and view results

```powershell
conda activate uav-landing-ml
$run = "results/ml/m9"
$report = "results/ml/m10_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m ml.evaluate $run --output $report --device cpu
python -m pytest -q ml
conda activate uav-landing
python -m ml.plot_history $run "$report/curves.png"
Get-Content "$report/summary.json"
Import-Csv "$report/best_groups.csv" | Where-Object { $_.field -eq 'dataset' } | Format-Table value,images,iou,zero_overlap,false_frames,negative_ge_1pct
Start-Process "$report/curves.png"
Start-Process "$report/typical.jpg"
Start-Process "$report/failures.jpg"
```

Use a fresh report directory. The reference checkpoint is the first maximum of the unrounded global validation target IoU, with probability above 0.5 counting as foreground. The evaluator reloads best.pt and last.pt and checks stored history and membership against both manifests. Only local trusted checkpoints should be used. All measurements in the report are on validation. Training curves use changing weights and augmented data in train mode, while validation uses frozen weights and evaluation-mode running statistics.

- summary.json records checkpoint identity and pixel and frame counts. Compare logged_iou with iou from the fresh pass. best_groups.csv and last_groups.csv break down metrics by layout, target scale, weather, material, family, occlusion, cropping and sequence frame number. best_samples.csv and last_samples.csv have per-frame errors. A missing ratio means its denominator is zero.
- Global IoU pools all TP, FP and FN, including false positives on target-absent frames. mean_positive_iou averages individual IoUs over positive frames alone. zero_overlap counts target-present frames with no hits. Negative-frame errors count any positive prediction on known background or other pavement. negative_ge_1pct counts cases where these false pixels occupy at least 1% of the full image. This second statistic describes area only and is not a decision threshold.
- Geometry uses single contiguous horizontal runs at least two pixels wide whose edges are inside the frame and adjacent to known pixels. Compare only rows eligible for both truth and predictions. Average the absolute errors of the two exterior x coordinates for edge error. Average signed edge displacements within a row before taking absolute value for centre error. Coverage is the fraction of eligible reference rows retained. Rows are pooled, in network-input pixels. These diagnostics omit many ambiguous and failed rows. They are not an aircraft position estimate.
- typical.jpg takes the middle-ranked validation example per layout, failures.jpg the worst. Ranking uses positive IoU or false-pixel count on negative scenes. Prediction shows unmasked output, including ignored regions. Error maps use green for hits, red for extras, blue for misses and grey for ignored pixels. Image-level examples from the same sequence are correlated. The data has two approaches per validation layout and only one large-target validation frame.

### Baseline outcome

The 30-epoch full run selected epoch 29 at 58.85% validation target IoU. Last was 51.97%. CPU reloading reproduced both results. Inspect results/ml/m10/summary.json, curves.png and failures.jpg. Validation targets on unmarked strips had 14.79% IoU and curved roads produced 17 of 18 negative frames with at least 1% false area. The baseline remains for offline comparison. No test results or real flight conclusions are available.

On this Windows machine, tests/test_real_video.py printed passes but sometimes exited abnormally. A separate PowerShell session obtained a clean exit with the following temporary settings. The underlying shutdown cause remains open.

```powershell
conda activate uav-landing
$env:OPENCV_FFMPEG_THREADS = '1'
$env:OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS = '0'
$env:TEMP = $env:TMP = (Resolve-Path results).Path
python -m pytest -q tests/test_real_video.py
```

## 13.2N offline real video evaluation

N.1–N.10 are local development diagnostics. No fitting, test partition access, control outputs, tracker or pose recovery. Reuse the M.9 epoch 29 checkpoint. Local prerequisites include the J road intake, unchanged recordings, native annotations, reviewed road masks and results/ml/n_drafts.json. Keep these ignored local inputs backed up. A fresh Git clone alone cannot reproduce the experiment. The draft file holds the 16 earlier 320-wide spot checks from results/real_video/new_clips/check.py, mapped to native pixel centres by (x + 0.5) × 4 − 0.5 and matched to run1 hashes and timestamps. Six additional absence drafts were inspected from RGB before inference on goaround_02 frames 240, 270, 300, 330, 345 and 359. No absence is inferred between them.

### Reproduce in PowerShell

Use fresh output paths for every stage. Allow several GB free. To regenerate the report only, use results/ml/n_inputs and results/ml/n_predictions in the last stage.

~~~powershell
conda activate uav-landing
$env:OPENCV_FFMPEG_THREADS = '1'
$env:OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS = '0'
$env:TEMP = $env:TMP = (Resolve-Path results).Path
$run = "results/ml/replay_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -m real_video.neural_inputs "$run/inputs" --workers 3
conda activate uav-landing-ml
python -m ml.infer_video "$run/inputs" "$run/predictions" --device xpu --batch 8
python -m pytest -q ml/test_infer_video.py
python -m pytest -q ml
conda activate uav-landing
python -m real_video.neural_report "$run/inputs" "$run/predictions" "$run/report"
Get-Content "$run/report/summary.json"
Import-Csv "$run/report/clips.csv" | Format-Table
Start-Process "$run/report/overview.jpg"
Start-Process "$run/report/goaround_01.mp4"
python -m pytest -q tests/test_neural_video.py
$files = @(Get-ChildItem tests/test_*.py -Name | Where-Object { $_ -ne 'test_real_video.py' } | Sort-Object | ForEach-Object { "tests/$_" })
for ($i=0; $i -lt $files.Count; $i+=12) {
    $end = [Math]::Min($i+11,$files.Count-1)
    $batch = $files[$i..$end]
    python -m pytest -q @batch
    if ($LASTEXITCODE) { throw "Failed test batch $i" }
}
python -m pytest -q tests/test_real_video.py
~~~

### How the comparison works

1. In real_video/neural_inputs.py, prepare_clip hashes each video and runs analyze and a fresh SurfaceDetector per clip on native BGR frames. resize prepares 320 × 180 RGB with the M.3 bilinear resize. All ten videos fill this canvas. Each log preserves decoded index, clock and seconds. The report rejects padded videos until their inverse mapping is implemented.
2. In ml/infer_video.py, load_model checks the exact frozen digest and configuration before strict loading. tensor applies training normalization. forward computes sigmoid(target logit − background logit), equivalent to dividing the target exponential by the sum of both exponentials. The score measures model preference, with no calibration claim. Full float32 maps are saved per clip. A tie at 0.5 goes to background. No temporal cleanup. Use --device cpu for CPU-only inference.
3. In real_video/neural_report.py, prediction checks map hashes, shape and range. proxy extracts the largest connected component and keeps its longest consecutive run of at least five rows with a single span at least three pixels wide clear of both borders. Fit each side x = ay + b by least squares, minimizing summed squared horizontal residuals at native pixel centres. Image x increases rightward and y downward. Slopes are pixels per pixel and intercepts are pixels. Reject crossing fits. An empty proxy can mean a blank mask, clipping or fragmentation. It is only an evaluation adapter.
4. references verifies identity and time. measure uses overlapping vertical support only. At each row divide absolute horizontal error by annotated width, then average per edge. Both means must be at most 10%. Inspect coverage in edges.csv since even a short match counts. The full track width is the target. No edge labels exist on road_01 or runway_01. The superseded road_01 frame 0 absent draft is excluded.
5. pixels projects binary predictions back by nearest neighbour after removing padding. IoU = TP / (TP + FP + FN), recall = TP / (TP + FN). Micro scores pool pixels, giving larger surfaces more influence. Ignore class 255. In roads.csv every unmarked pixel is ignored, so zero counted FP has no evidential value. No road IoU or precision is available.
6. temporal logs adjacent mask intersection over union (blank for two empty masks), changed fraction = XOR pixel count / 57600, and empty/nonempty toggles. Motion, scale and visibility also change these values. clips.csv includes longest empty runs, counts reaching 1% area and median preprocessing and classical times under concurrent replay. Neither area nor line availability measures correctness.
7. draw uses a fixed heat scale, green raw prediction, white draft edges, orange 13.1 and cyan 13.2. evaluate decodes each review MP4 again to check frame count. review.csv indexes three examples per clip separated by at least 0.75 s. First prioritize proxy errors, then classical matches and disagreement, followed by largest change and largest mask among remaining candidates. These are selected examples. CSV timestamps remain authoritative for nominal-FPS exports.

### N.10 findings

See results/ml/n_final/summary.json, masks.csv, edges.csv, roads.csv and overview.jpg. Frozen development replay on 4,280 frames. Each annotation set is provisional and frames within a clip are correlated.

| Draft source | 13.1 | 13.2 classical | Neural line proxy |
| --- | ---: | ---: | ---: |
| Original 480-wide, three incomplete skipped | 8/41 | 29/41 | 2/41 |
| Additional 320-wide | 3/16 | 12/16 | 4/16 |

One neural match covers only 18% of visible rows. Ten draft polygons across two clips gave 13.15% micro IoU, four zero overlaps on difficult_01. On goaround_01 IoU fell from 61.41% at frame 30 to 0.022% at 135. A separate detailed mask on difficult_02 frame 119 gave 64.72% IoU and 97.19% recall, but 37,297 of 77,716 aircraft pixels were included. Three of six provisional absence frames had tiny predictions (544 native pixels total). No method produced a fitted pair on those six. The 21 reviewed road stills yielded 60,841/1,307,359 positive pixels recovered (4.65%), with 15 complete misses.

2,554 nonempty masks, 1,953 covering at least 1%, 244 adjacent presence changes within clips. road_01 produced nonempty masks throughout, including over a cyclist. runway_01 never reached 1%. Long blank runs include 211 frames on athletictrack_03 and 229 on goaround_01. Visibility is incompletely labelled. A surface prediction cannot establish obstacle clearance.

Batch-one benchmark on 80 frames, eight evenly spaced per clip after ten warmups, four CPU threads, including normalization, transfer and host return. CPU median/p95 28.16/36.81 ms (33.89 fps mean throughput), Arc XPU 29.27/35.03 ms (33.65 fps). Maximum absolute probability difference 0.00000808 and zero threshold disagreements on this sample. Concurrent test activity may affect measurements. Excludes decode, resize, geometry and video export. No Raspberry Pi timing claim.

Retain classical vision for offline comparison. Next proposal after review is a small stratified annotation pass covering close approaches, full track width, unmarked straight corridors, aircraft occlusion, junctions, curves and verified absences. Reserve independent flights before adapting the model. Compare synthetic-only and mixed training on identical development references. Test scale and viewpoint variation separately. No causal explanation has yet been established.

## 13.2O transfer and mixed training pilot

Offline development experiment. Keep the original N outputs, n_inputs RGB cache, n_drafts.json, o_refs.json, J intake and L release locally. Generated results, model weights and reference drafts are ignored by Git. O does not open the synthetic test manifest. Real clips are development examples with unresolved flight independence. No footage from the ten clips or the 21 road stills is used to fit weights.

### Review and supervision (O.1 to O.3)

real_video/adaptation_review.py reads N diagnostics. Of 57 scorable edge cases the original proxy had 31 misses, 13 overly narrow fits, seven disjoint fits and six matches. select takes one frame per time decile per clip, cycling through classical-only preference, high motion, large area, neural-only preference and temporal midpoint. This gives 100 review candidates with timestamps, file identity and source hashes. A priority is a ranking preference. It cannot establish failure or guarantee unique scenery. queue.csv is pending review.

Separately, results/ml/o_refs.json contains ten editable provisional polygons drawn from source RGB at floor(frame_count/3) + 2, one per clip before inspecting candidate predictions. draft rasterizes these in 320 × 180 pixel coordinates and ignores boundary bands and selected occlusions. Green in the review sheet is target, purple is unknown. The small distant runway has few interior pixels. These are development estimates. They require independent correction before use as definitive labels.

### Model and training (O.4 to O.8)

ml/adapt.py initializes a fresh two-class LR-ASPP head with an ImageNet MobileNetV3-Large V2 feature extractor. initialize checks the official weight SHA-256, then loads matching feature tensors by key. The segmentation model retains its dilated backbone. AdamW updates the head at 0.001 and the pretrained backbone at 0.00015 to limit changes to existing features. The M loss weights positive cross entropy by three and averages it with soft Dice loss, ignoring ID 255. No change to the underlying renderer. augment varies image scale using a bottom-biased 58–100% crop, saturation and blur before M rotation, reflection and brightness jitter. Paired crops align labels with the transformed image. Zoom does not synthesize a new camera viewpoint.

The transfer arm uses all 1,536 synthetic training examples once across three 512-slot rounds. The mixed arm substitutes every sixteenth slot with a real track example. Both have 192 updates at batch eight and the same seed 13215. One round is called an epoch in the logs. This is a short comparison and the M.9 run used 5,760 updates. Direct comparisons to M.9 cannot isolate the effect of pretraining. Batch composition, class balance and images change together in the mixed arm.

Source for the 11 weak track examples from four intake groups is [runningTrack v6](https://universe.roboflow.com/hxkj-rc9w2/runningtrack-qyylv), Roboflow contributor hxkj-rc9w2, declared [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in the dataset README. Inspected full-track ground overlays. tracks verifies pinned hashes and train-only grouping. partial erodes the ground by four source pixels, treats areas more than twelve pixels outside as inferred background and ignores the boundary and upper 62%. This explicit weak supervision assumption can be wrong when source polygons omit pavement. The new masks and manifest are kept separate from approved labels. No original labels changed. No road, airport or video draft was promoted to training. The track images largely show the same blue facility. Their repeated use gives 96 real slots, not 96 independent examples.

### Reproduce locally

From the project root after N. A fresh run needs several GB and a new output directory. The optional download is only needed once. No uploads.

~~~powershell
$weights = 'results/ml/mobilenet_v3_large-5c1a4163.pth'
if (!(Test-Path $weights)) {
    Invoke-WebRequest -Uri https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth -OutFile $weights
}
Get-FileHash $weights
$run = "results/ml/o_$(Get-Date -Format yyyyMMdd_HHmmss)"
conda activate uav-landing-ml
python -m ml.adapt $run --device xpu --epochs 3
python -m pytest -q ml/test_adapt.py ml/test_infer_video.py
python -m pytest -q ml
conda activate uav-landing
python -m real_video.adaptation_review $run
foreach ($mode in 'transfer','mixed') {
    conda activate uav-landing-ml
    python -m ml.replay_adapt $run $mode
    conda activate uav-landing
    python -m real_video.neural_report results/ml/n_inputs "$run/${mode}_pred" "$run/${mode}_report"
}
python -m real_video.adaptation_review $run --compare
Import-Csv "$run/comparison/results.csv" | Format-List
Start-Process "$run/comparison/sheet.jpg"
python -m pytest -q tests/test_adaptation_review.py tests/test_neural_video.py
~~~

Use the N section's complete main test commands for Windows, including the isolated video test. ml/replay_adapt.py checks each checkpoint against its saved digest and highest validation IoU before using the candidate argument in ml/infer_video.py. Omitting the argument retains the original frozen N loader. Keep the 0.5 decision threshold. real_video/neural_report.py generates the same ten MP4s and all N metrics per arm. The final sheet shows draft, M.9, transfer, mixed left to right in clips.json order. Compare 10 original polygon micro IoU (pooled pixels) separately from the 10 new draft mean IoU (equal frame weights).

### O.9 and O.10 results

Local run results/ml/o1. Both candidates peaked at round 3. The 256 synthetic validation frames gave transfer 40.85% IoU (41/96 negative frames with foreground) and mixed 40.29% (42/96), versus M.9 58.85% (64/96). All ten videos decoded successfully in both reports, 4,280 frames per model. No independent real-world inference claim.

| Metric | M.9 | Transfer | Mixed |
| --- | ---: | ---: | ---: |
| Original 10 polygons micro IoU | 13.15% | 43.86% | 50.81% |
| New 10 provisional masks mean IoU | 19.96% | 65.30% | 67.47% |
| Edge matches on 55 common frames | 6 | 9 | 10 |
| Positive-only road recall | 4.65% | 96.25% | 96.43% |
| Detailed difficult_02 frame 119 IoU | 64.72% | 32.37% | 42.25% |
| Aircraft pixels included there | 37,297 | 52,809 | 50,681 |
| Fitted false alarms in six absence drafts | 0 | 6 | 6 |
| Nonempty masks | 2,554 | 4,274 | 4,270 |

Comparison excludes the union of all skipped frames across methods. In particular atheletictrack_01 frames 34 and 38 have ambiguous edge references when evaluated over transfer support. Original N counts remain archived. Classical 13.2 matches 41/55. On goaround_01 frame 135 the mixed model reached 66.7% versus 0.022% originally. The distant difficult_01 draft in the new set has zero overlap for all three. Near-continuous masks conceal false positives. Road recall cannot measure spill. Do not infer precision from it.

Decision: retain both experimental checkpoints. Mixed is the leading overlap candidate only. Neither replaces classical geometry. Next investigate false detections on aircraft, background, curves, taxiways and true absence, with reviewed complete labels and independent flight groups before expanding training. Keep the synthetic test sealed. No threshold search on these clips.

## 13.2P false positives and rejection

Offline research only. Start from the frozen O mixed checkpoint. All outputs live under results/ml/p1 in the recorded experiment. Keep O and N inputs as described above. No live camera, pose, guidance or aircraft command path. Test data remains closed.

### P.1–P.5 supervision

The O baseline produced false edge pairs on all six provisionally absent frames, 50,681 predicted aircraft pixels on difficult_02 frame 119, and visibly exceeded the boundaries of roads and runways. Surface and obstacle recognition are separate problems. In particular road recall alone cannot detect spills onto cyclists or grass.

ml/reliability.py verifies the exact O checkpoint, reads only L train and validation with existing class checks, and verifies the 576 training negatives (192 each curve_only, fork and parking). Positive examples include straight campus roads, marked and unmarked strips, track and junction scenes. Known background and other pavement train as class 0. Class 255 has no vote. No operational detector output is a training label.

supervision reuses the pinned runningTrack v6 source and license described in O. Four of the eleven positive-only/weak examples receive newly drawn full-width, full-frame polygon drafts scaled from 240 square. The remaining seven retain weak labels. Nine additional train-only images were visually chosen for bends without a usable straight corridor. These are provisional all-background masks under the stated target definition. They cannot substitute for independent human review or verified runway-absent flight sequences. Original files unchanged. Generated drafts in p1 are separate from the official annotation registry. The images repeat sites and are not independent flights.

The synthetic training set contained no labelled aircraft pixels. occlude adds a random lower-frame nose and optional wing silhouette to about 45% of training samples, explicitly marking covered pixels as background. These simple opaque shapes are a training augmentation. They do not represent the actual SkyHauler geometry or propeller dynamics. No clips, road evaluation stills, quarantined airports or new external data were used in training.

### P.6–P.8 experiment

Robust supplies 448 synthetic, 32 real straight and 32 real bend presentations per 512-slot round. Synthetic slots draw from a shuffled training order with wraparound. Both arms see the same sequence of crops, occlusions, batches and optimizer settings. Four rounds, 256 additional updates at batch 8 per arm, seed 13216, AdamW with fresh optimizer state, backbone LR 0.00008 and head LR 0.0004. Each model starts from O mixed, not from the other arm. Hardware nondeterminism remains possible. Only the positive weight in the existing cross-entropy term differs. Control keeps 3 and balanced uses 1. Both retain equal mixing with Dice. For a predicted probability p and target y, pixel cross-entropy uses −w y log(p) − (1−y) log(1−p), normalized over the sum of valid pixel weights. Lowering w increases the relative influence of negative errors. Selection uses peak validation micro IoU at 0.5. Logged validation loss always uses the original weight for comparability. No pure continuation arm without the new data, so O-to-P differences cannot be attributed to one augmentation.

ml/thresholds.py uses all known validation pixels to compute mean squared probability error (Brier score) and ten-bin expected calibration error (ECE). ECE averages the absolute gap between mean probability and observed foreground frequency weighted by bin population. Background dominates both statistics. These measure calibration without fitting a probability correction. The threshold sweep maximizes precision-weighted F0.5 = 5 TP / (5 TP + 4 FP + FN) subject to preserving at least 90% of validation recall at 0.5. This relative constraint is an experimental choice, not a safety requirement. Ties use the lower threshold. Results are recorded in thresholds.json, including separate layout metrics. Both checkpoint and threshold decisions reuse validation data, so these scores are optimistic. No tuning on the clips.

### P.9–P.10 reproduction

From the repository root use a new run folder. Preserve results/ml/o1, o_refs.json, n_drafts.json and n_inputs. For default P runs use the same uav-landing-ml environment and Intel Arc XPU. The inherited benchmark excludes decode and resize. Training and replay overlapped in the original experiment, so timing is not suitable for hardware comparison.

~~~powershell
$run = "results/ml/p_$(Get-Date -Format yyyyMMdd_HHmmss)"
conda activate uav-landing-ml
python -m ml.reliability $run --rounds 4
python -m ml.thresholds $run
python -m pytest -q ml/test_reliability.py
python -m pytest -q ml
foreach ($mode in 'control','balanced') {
    python -m ml.replay_adapt $run $mode
}
conda activate uav-landing
$env:OPENCV_FFMPEG_THREADS = '1'
$env:OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS = '0'
foreach ($mode in 'control','balanced') {
    python -m real_video.neural_report results/ml/n_inputs "$run/${mode}_pred" "$run/${mode}_report"
}
foreach ($mode in 'mixed','control','balanced') {
    python -m real_video.reliability_report $run --selected $mode
}
python -m real_video.reliability_report $run
python -m pytest -q tests/test_reliability_report.py tests/test_neural_video.py
Import-Csv "$run/results.csv" | Format-List
Import-Csv "$run/regions.csv" | Format-Table
Start-Process "$run/regions.jpg"
~~~

For the complete main regression run use the N section's PowerShell batches. ml/replay_adapt.py accepts both P names. real_video/neural_report.py defaults to 0.5 and applies an optional threshold consistently to overlays, raw scores, proxy geometry and road stills. real_video/reliability_report.py checks the checkpoint against thresholds.json and reuses baseline reports when 0.5 wins. The comparison uses only common scorable frames. Its new region checks measure fractions of manually outlined negative regions covered by the model. They are illustrative, not exhaustive. regions.jpg columns show source with inspected region, O mixed, P control, P balanced, all at 0.5. Rows are goaround_02 frames 255 and 315, difficult_02 frame 239, difficult_goaround_01 frame 89 twice for wing and taxiway, road_01 frame 447 and runway_01 frame 66.

tail.csv adds a post-hoc visibility check across frames 240–359 of goaround_02. These are correlated frames without comprehensive absence labels. Nonempty counts and diagnostic fits are not confirmed false-alarm rates. Pixel counts in tail.csv are at network resolution. The six original checks in results.csv use native pixels. examples.jpg includes the earlier problem frames plus a residual failure at frame 277.

### P findings and decision

The control peaked at round 4 (48.94% synthetic validation IoU, 37/96 negative frames with any foreground). Balanced peaked at round 1 (47.12932%, 61/96). Round 4 was close (47.12902%, 34/96) but only the highest-IoU checkpoint was kept. Selected models therefore have unequal training duration despite equal total budgets. No causal conclusion about the loss weight alone. All three validation sweeps selected 0.60. Brier/ECE for O, control and balanced respectively were .01499/.01100, .01299/.00974 and .01400/.00980. At 0.60 control still marked 23/32 synthetic curve negatives.

| Model at 0.50 | Original polygon micro IoU | Additional draft mean | Edge matches /55 | Aircraft FP on frame 119 | Fitted pairs in final 120 frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| O mixed | 50.81% | 67.47% | 10 | 50,681 | 118 |
| P control | 63.36% | 40.79% | 5 | 0 | 4 |
| P balanced | 56.61% | 55.27% | 7 | 4,552 | 10 |

Classical 13.2 matched 41/55. Both P models rejected the six earlier absence checks but frame 277 shows residual aircraft detection. On difficult_02 frame 119 target recall fell from 99.06% to 40.37% control and 49.91% balanced. Larger close views can dominate pooled IoU. At 0.60 the final-window fitted counts were 120, 4 and 6 respectively, with 13, 5 and 7 matches on 55. The proxy can become available when raising the threshold splits a connected component. Do not promote either candidate. Next investigate missed near-field pavement around occlusions and save per-round alternatives for validation-only multi-metric selection. Obtain reviewed complete masks and independent flights before further claims.

## 13.2Q offline hybrid comparison

Scope: recorded frames and cached model scores only. No guidance output, pose, live sensor, simulated ground truth or autopilot changes. The test partition remains closed. The six absence drafts and 55 common positive drafts are development diagnostics on correlated frames. Road and mountain runway clips have no edge ground truth. Their output rates cannot estimate accuracy.

### Q.1–Q.3 failures, checkpoint retention and aircraft exclusion

P removed genuine near-field pavement along with the nose. O retained more pavement but often covered aircraft structures. For comparable replay keep the original O mixed and P control outputs and P validation threshold 0.60. No Q retraining enters the video comparison. ml/reliability.py --archive repeats P into a fresh directory, saving every round with a checksum. The previous unsaved rounds cannot be reconstructed exactly. real_video/hybrid_replay.py archives verifies the new checkpoint files and selects highest validation IoU, highest recall, and fewest negative frames with foreground. The latter two require at least 95% of each arm's own best IoU. Ties in false-frame count favor larger IoU. The 95% rule is a research choice. No video labels influence selection.

real_video/hybrid.py exclude starts from the broad O mask. Within the lower 35% and central 30% of the 320×180 canvas, remove only connected components of O-positive/P-negative disagreement that touch the bottom edge. These configurable limits assume a central nose and cannot handle all camera mounts, wings or occlusions. Other pixels preserve O's extent. This is a heuristic, not a trained aircraft classifier.

### Q.4–Q.7 geometry and temporal checks

boundaries extracts the largest component. For each row use the outermost pixels if both edges are inside the image, the span is at least six pixels and at least 55% is filled. Require at least 14 measured rows in the longest run allowing up to two missing rows between observations. OpenCV Huber fitting reduces outlier influence. Reject fits with a 75th-percentile horizontal residual over 12% of local width, crossing edges, off-image endpoints or over 10% narrowing toward the bottom. Convert network pixel centres by x_native = (x + 0.5) W / 320 − 0.5 and similarly for y with H / 180. Native image coordinates increase right and down. A boundary x = a y + b has slope a in pixels per pixel and intercept b in pixels.

Hybrid.process prefers classical geometry. fill samples 24 rows and 13 interior points per row across the corridor. Require at least 35% local-mask coverage and 10% P coverage. When both pairs share enough rows, discrepancy measures the median over 17 rows of the larger left/right difference divided by the average of the two widths. Reject differences above 30%. If no classical pair exists, require 35% P coverage for the robust fallback. A missing robust fit is not agreement. Insufficient common support leaves the mask checks active. Temporal output requires a current accepted pair and previous accepted pair within 120 ms, with at most 20% normalized change. Never carry edges through loss. These are exploratory settings, not safety limits. The post-hoc advisory comparison preserves classical outputs even when masks disagree and fills missing ones only with temporally confirmed candidates. It needs independent replication.

### Q.8–Q.10 replay and cost

real_video/hybrid_replay.py uses hashed frame logs, scores and RGB from N/O/P, retaining the 55-frame P cohort. Data used for scoring are separate from Hybrid.process. comparison.csv counts a rejection against the fixed denominator. Strong matches additionally require at least 50% annotated vertical coverage. scores.csv contains per-reference residuals, masks.csv contains separate draft overlap and aircraft measurements, frames.csv includes pair parameters, rejection reasons and fusion time, and clips.csv counts availability and transitions. In videos cyan denotes classical geometry, white the robust fit on the green mask, orange hybrid edges and green temporally confirmed edges. MP4s are decoded again for frame count verification. No label interpolation.

PowerShell from repository root with the P prerequisites present. These commands use fresh output directories. Only the archive commands rerun training.

~~~powershell
$tag = Get-Date -Format yyyyMMdd_HHmmss
$train = "results/ml/q_train_$tag"
$out = "results/ml/q_$tag"
conda activate uav-landing-ml
python -m ml.reliability $train --archive --rounds 4
conda activate uav-landing
python -m real_video.hybrid_replay $train --archives
python -m real_video.hybrid_replay $out
python -m real_video.hybrid_examples $out
python -m pytest -q tests/test_hybrid.py
Import-Csv "$out/comparison.csv" | Format-Table
Get-Content "$out/summary.json"
Start-Process "$out/review.jpg"
Start-Process "$out/difficult_02.mp4"
conda activate uav-landing-ml
python -m ml.hybrid_cost $out
python -m pytest -q ml
~~~

Use the complete main suite batches from N. ml/hybrid_cost.py benchmarks 80 batch-one inputs plus ten warmups with one shared normalization and upload and two sequential forward passes each returning probabilities. It excludes decoding, resize, classical detection, fusion and export. Replay timing measures Hybrid.process only and includes probability checks on cached maps. Neither timing is an end-to-end or Raspberry Pi measurement.

### Outcome on results/ml/q_final

| Method | Matches /55 | Pairs on 55 | Matches with at least half coverage | Six absence false alarms | Outputs across 4,280 | Presence toggles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical | 41 | 47 | 39 | 0 | 3641 | 131 |
| O mixed proxy | 13 | 51 | 10 | 6 | 4123 | 151 |
| Local exclusion + robust fit | 6 | 18 | 6 | 0 | 1254 | 754 |
| Hybrid | 30 | 34 | 28 | 0 | 2830 | 432 |
| Two-frame confirmation | 26 | 30 | 24 | 0 | 2609 | 288 |
| Exploratory advisory | 41 | 49 | 39 | 0 | 3674 | 141 |

Hybrid accepted 2,775 classical pairs and 55 fallbacks. The nine low-support and two disagreement rejections of correct classical fits explain the lost matches. The two scored advisory additions (atheletictrack_01 frame 48 and goaround_02 frame 89) were both misaligned, with worst edge errors of 33.48% and 68.22% of visible width. real_video/hybrid_examples.py overlays draft edges in magenta on fallback.jpg. In the final 120 goaround_02 frames classical, hybrid, temporal and advisory had no pairs, O proxy 120 and robust one. Unlabelled outcomes do not measure accuracy.

Local exclusion reduced aircraft false positives on difficult_02 frame 119 from O's 49,459 to 13,278 at 0.6. Target recall fell from 98.84% to 62.10% (P control 37.17%). The ten additional draft masks averaged 60.57% IoU vs O 68.34% and P control 39.11%. Fusion on cached probabilities took median 3.11 ms, p95 15.51 ms during concurrent work. Keep classical as the comparison reference. No neural veto or fallback is promoted. Further work should prioritize more reliable independent labels and direct boundary accuracy, especially clipped edges and lateral camera offset.

The Q archive rerun in results/ml/q_train selected round 4 for both overlap and rejection (Control 49.50%, 37/96 negatives, Balanced 47.67%, 34/96) and round 1 for recall in each arm. All eight weight digests were verified. These validation outcomes differ slightly from P. The serial pair benchmark on Intel Arc XPU measured 77.70 ms median, 162.02 ms p95, 85.58 ms mean over 80 frames, approximately 11.7 pairs/s before classical processing.
