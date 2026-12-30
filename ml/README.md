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
