# From Newton recordings to policy training windows

## Follow one real bottle-opening window

In recording `UMI005/20261121T200428Z`, the left wrist camera saw the bottle at **22.922144834 s** and the right at **22.922159221 s**. The gap is 0.014387 ms. The later timestamp, **1795291490829897211 ns** on the recording clock, is the anchor. Every offset below is measured from this anchor. The seconds in the table are measured from the recording origin.

| Observation | Left wrist RGB | Right wrist RGB | Time used to look up signals |
|---|---:|---:|---:|
| Historical pair | 22.755477763 s | 22.755492432 s | 22.755492432 s |
| Current pair | 22.922144834 s | 22.922159221 s | 22.922159221 s |

The historical pair is **166.666789 ms** before the current pair. For the current pose, the tracker samples on either side are at **22.913434333 s** and **22.924686001 s**. Both are within 20 ms, so the exporter interpolates between them. The right gripper has a sensor sample exactly at the anchor. Its joint angles are **−8.455° and −23.730°**, and its finger forces are **0.044 N and 0.058 N**. The left gripper needs interpolation: its sensor samples are at 22.922144834 s and 22.930478183 s. The resulting left finger forces are **3.664 N and 3.823 N**.

| Right-hand action item | Step 0 at 22.922159221 s | Step 1 at 23.022159221 s |
|---|---:|---:|
| Translation in the hand frame at the anchor | (0, 0, 0) m | (0, 0, 0) m |
| Rotation, first column | (1, 0, 0) | (0.999858, 0.011944, 0.011887) |
| Change in the two joint angles | (0, 0)° | (−1.745, −0.707)° |
| Two signed target forces | (0.044, 0.058) N | (1.894, 0.804) N |

The tracker reports a change of orientation at step 1 even though its reported position is unchanged. In this window the historical right joint angles are **(+4.129°, −1.473°)** relative to the current angles. Step 15 refers to **24.422159221 s**. The complete target fits inside the reviewed 9.50–24.50 s opening interval. Full-precision timestamps, actions and forces for this example are in the [numeric comparison fixture](baselines/golden_numeric.json).

## 1. Identify the data and its supervision

The stored MCAP files supply camera packets, tracker poses, gripper-board mappings, calibration events, joint angles and signed forces. Read the stored MCAP **log time** in integer nanoseconds. Earlier acquisition-side timestamp corrections are already reflected in these files. A file can be the source recording for this pipeline and still contain corrections made before download.

| Input | Location on 024, relative to `/mnt/local_data/Wzz` | Use |
|---|---|---|
| Earlier Newton bottle-cap batch | `data/bottle_caps_20261121/{raw,audit}` | MCAP chunks, continuity audits, reviewed open/close phases, interval adjudications and visual features |
| November 27 Newton increment | `data/umi_increment_20261127/{raw,audit}` | MCAP chunks, quality/clock reports, paired wrist review, task corrections, candidate context and visual features |
| Source catalog and reviewed labels | `dp_runs/cap_newton/releases/umi_20261127` | Session metadata, holds, acquisition-group membership and new bottle interval decisions |
| Published comparison data | `new-runs/newton-caps-paper-v1-8Cdtmptj` | Frozen v1 plan, preflight, exported arrays, archives and acceptance records used to check reproduction |

The raw files are organized as `raw/<device>/<session>/<chunk>/data.mcap`. The audit and human review files are upstream inputs. Manual supervision cannot be reconstructed from timestamps alone. The task filter selects the two Newton batches; historical R55/ADC recordings lie outside this release. Configuration and the archive mount needed to resolve the older batch's symlinks are in [024.json](config/024.json).

A **recording** is one device/session with one or more MCAP chunks. A **labeled interval** is a time span owned by one task or attempt inside a recording. A **window** is one eligible RGB anchor with its observations and 16 actions. Multiple windows overlap. An opening and a closing interval may also share one recording.

## 2. Validate the streams and mark continuous segments

1. Match chunk count to the session audit, check MCAP magic, message lengths and chunk CRC when present, and require complete camera decoding. Use the recorded board-to-hand mapping.
2. Admit a pose reading only when both trackers are locked in the `floor` frame, their positions and quaternions are finite, and each quaternion's squared norm differs from one by less than 0.01.
3. Admit a gripper reading only when both encoder channels report good status, values are finite, and the board, side and calibration version match a valid calibration in effect at that instant. Use the calibrated `forceN` channels with their signs. Reapplying a session-start zero would change absolute force targets.
4. Cut continuity at tracking loss, calibration or board changes, reversed clocks, discontinuous sensor counters, or excessive gaps and jumps. Examples include tracker gaps over 100 ms, sensor gaps over 50 ms, camera or cross-chunk gaps over 100 ms, tracker jumps over 0.10 m or 45°, and encoder jumps over 45°. Invalid readings and reversed-clock spans also create exclusion intervals.

The output is a sorted set of valid measurements, cut times and exclusion intervals. The two wrists share segment boundaries so a policy window cannot cross a fault on either side. Existing empty-jaw force holds apply to the entire session. [MCAP decoding](newton_preprocessing/mcap.py) · [Native validity rules](newton_preprocessing/recording.py)

## 3. Select supervision and freeze the split

- **Open and close.** Resolve interval-level human decisions before selecting windows. Exclude known failures, ambiguous ownership and incompatible phases. Every target from the anchor through +1.5 s must fit inside an allowed interval. History can reach into preceding preparation within the same uninterrupted recording.
- **Opening coverage preflight.** Compute the union of the 1.5 s target spans of eligible windows, divided by labeled duration. Overlapping spans count once. Of 440 labeled opening cores, three had session-level force holds. Five other opening intervals had coverage below 80%: P23, P1449, P1550, P2127 and P2275. Removing these five drops 165 windows. The retained opening core has **432 intervals and 42,392 windows**. This rule applies to the opening interval, so a different closing interval in that recording can still qualify.
- **Groups.** Use the catalog's device-specific acquisition groups (adjacent sessions grouped using the existing 60 s gap rule). Reassign whole groups to an approximately 80/10/10 train/validation/test split. Seed 20261129 and 6,000 candidate assignments balance representation by task and batch. The chosen assignment contains **170/21/22 groups**. A device can occur in several splits; each group belongs to exactly one.
- **Extensions.** Training may include context assigned to the same attempt and visually supported candidate intervals. Refit the visual vote using only the new training split. A query draws up to seven distinct reference sessions outside its own group. Cross-validated thresholds require at least 15 examples and at least 92% precision. V1 accepted thresholds of five votes for opening and six for closing. Validation and test use confirmed bottle cores exclusively.
- **Paper.** Use the corrected Newton task `remove_paper_from_stack`. Of 233 recordings, four have empty-jaw force holds. The remaining 229 supply task-level weak supervision. The label identifies the activity across the recording; an individual attempt can include preparation, a failure or recovery. Held-out paper windows support offline trajectory evaluation. Measuring physical success requires an outcome annotation or a robot trial.

The preflight emits `source_open_preflight.json`. Planning emits `plan.json` (source intervals and decisions), `split.json` (session/group assignments) and `retrieval.json` (training references and accepted candidates). [Interval labels](newton_preprocessing/labels.py) · [Preflight](newton_preprocessing/preflight.py) · [Group split and retrieval](newton_preprocessing/planning.py)

## 4. Align every modality to real images

The example recording has median rates of about 30 Hz per wrist camera, 89.5 Hz for pose and 120 Hz per gripper sensor. The exporter uses actual nanosecond timestamps throughout.

1. Walk the two wrist streams in time order. Pair each frame at most once when both are in the same segment and their timestamps differ by at most 17 ms. Otherwise advance the earlier stream. Use the later timestamp of each pair as its query time.
2. In each continuous segment, take pairs 1, 4, 7, … as candidate anchors. This is a stride in image pairs. Each accepted window then has its own exact 100 ms action grid.
3. Find the paired observation nearest to anchor minus 1/6 s. Allow ±17 ms around that goal. Query historical pose and angles at the actual historical pair time.
4. For each signal query, use an exact sample when available, or observations immediately before and after. Both supports must be within 20 ms and in the same segment. Interpolate position, continuous encoder angles and force linearly. Normalize quaternions and use shortest-arc spherical interpolation for orientation.
5. Take 32 force points from anchor minus 31/60 s through the anchor. Take 16 action points at anchor plus 0, 100, …, 1500 ms. Drop candidates with missing support, incomplete target duration, label conflict or a continuity break; expand the exclusion check by 20 ms to protect interpolation support.

The session receipts count rejections under keys such as `history_rgb_17ms`, `continuity`, `blocked`, `pose_20ms`, `joint_force_20ms`, `force_history_20ms` and `other_label`. [Pairing and timing gates](newton_preprocessing/alignment.py) · [Interpolation and window selection](newton_preprocessing/numeric.py)

## 5. Express observations and actions in the intended frames

The measured point is the **tracked rigid body on each gripper**. The raw pose is expressed in the Quest tracking floor frame, fixed for the recording. Convert raw positions to policy axes as `[z, −x, y]`. For a raw quaternion ordered `[w,x,y,z]`, the policy-axis quaternion used by SciPy is `[−z,x,−y,w]` in xyzw order. The numeric archive also retains the original floor poses and timestamps for replay.

For one hand, let `p0, R0` be its interpolated anchor pose. Encode a historical or future pose as `R0ᵀ (p − p0)` and `R0ᵀ R`. All 16 steps share this anchor. At either observation time, express right-in-left as `RLᵀ (pR − pL)` and `RLᵀ RR` using the two wrists **at that observation time**. Store rotation as matrix column 1 followed by column 2. A +90° turn around z encodes as `[0,1,0,−1,0,0]`. Reconstruction uses the same column convention.

| Reader field | Shape per window | Units and ordering |
|---|---|---|
| `obs.rgb` | 2 × 2 × 224 × 224 × 3 | Historical/current, left/right, RGB uint8 |
| `obs.own_pose9` | 2 × 2 × 9 | Historical/current, left/right, 3 m coordinates + rotation 6D |
| `obs.right_in_left` | 2 × 9 | Historical/current inter-hand pose |
| `obs.joint_delta_deg` | 2 × 2 × 2 | Each two-DOF gripper relative to its own anchor angles |
| `obs.joint_now_deg` | 2 × 2 | Current absolute encoder angles in degrees |
| `obs.force_N` | 32 × 4 | Oldest first; left finger 0, left 1, right 0, right 1 |
| `action` | 16 × 26 | Left 13 then right 13: displacement 3, rotation 6, two angle changes in degrees, two signed absolute forces in N |
| `rgb_ns`, `anchor_ns` | 2 × 2, scalar | Original frame timestamps and current query time |

New Newton policy training runs use the current RGB anchor as the default action chunk start. At 10 Hz the 16 targets span the anchor through +1.5 s. The first future prediction (+0.1 s) is at index 1. The +0.1 through +1.6 s grid is reserved for explicitly requested timing comparisons.

At step zero the pose change is identity and joint deltas are zero. The four action force values equal the final observation force sample. For playback, recover the target position with `p0 + R0 Δp`, the orientation with `R0 ΔR`, and angles with `q0 + Δq`. [Geometry codec](newton_preprocessing/geometry.py) · [Public reader](newton_preprocessing/dataset.py)

## 6. Export clean data; apply augmentation when reading for training

Each session has a numeric NPZ and a wrist JPEG ZIP. `rgb_ns` identifies the ZIP members as `left/<timestamp>.jpg` or `right/<timestamp>.jpg`. During HEVC decoding, use each decoded frame's packet byte offset to map presentation order back to its original MCAP message. Check a one-to-one packet mapping and exact requested timestamp coverage. Preserve the complete view, fit it inside 224 × 224 and center-pad with black. These are the images used for ordinary reading and evaluation. [RGB exporter](newton_preprocessing/rgb.py)

Training can enable `Dataset(root, "open", "train", augment=True)`. Per wrist and sample, draw a 212 × 212 crop, resize it to 224 × 224, and apply brightness, contrast and saturation factors sampled independently from 0.9–1.1. Historical and current frames of that wrist share the crop and color settings. Each wrist draws its own parameters. Pixel noise is not enabled in v1. Validation and test use deterministic clean inputs. Fit normalization per task on training rows only; `train_stats.json` stores per-channel counts, mean, standard deviation, minima and maxima in physical units.

## 7. Run and verify on 024

Use Python 3.10+ on Linux and launch from the repository root. The default launcher uses the host FFmpeg/FFprobe 4.4.2 for video and the pinned read-only Docker image for NumPy, SciPy, Pillow and PyTorch. The image used for v1 has Python 3.11.15, NumPy 2.4.4, SciPy 1.17.1 and Pillow 12.2.0. Native MCAP decoding needs the system Zstandard shared library. The lean dataset reader needs only NumPy and Pillow. On a Linux system with all dependencies in one environment, pass `--native`; paths and read-only mounts are configurable with `--config`.

```bash
# Reproduce the eight source recordings and the nine fixed benchmark windows.
python3 run024.py replay --output /mnt/local_data/Wzz/new-runs/my-newton-replay --workers 8

# Reproduce a particular recording using its full-data split and labels.
python3 run024.py replay --session UMI005/20261121T225943Z --output /mnt/local_data/Wzz/new-runs/my-one-session

# Recompute the opening preflight, then export all eligible sessions.
python3 run024.py export --output /mnt/local_data/Wzz/new-runs/my-newton-full --workers 8

# Repeat acceptance checks on a matching output directory.
python3 run024.py verify --output /mnt/local_data/Wzz/new-runs/my-newton-replay
```

`preflight` also runs independently. It scans native timing support and computes coverage. `export` runs preflight, planning, numeric export, exact RGB export, index/statistics generation, archive readback, independent source comparisons and acceptance. `replay` uses the frozen opening preflight, rebuilds the global plan from the reviewed inputs, then selects sessions. Its sample index covers that subset. Training normalization belongs to the full export. Use a new sibling output directory for another configuration or selection. An interrupted run can be restarted with the same source, configuration and selection.

### Published v1 reference totals

| Task | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Bottle opening | 95,431 | 4,429 | 4,044 | 103,904 |
| Bottle closing | 51,895 | 5,070 | 3,491 | 60,456 |
| Paper separation | 213,343 | 30,859 | 39,090 | 283,292 |
| **Total** | **360,669** | **40,358** | **46,625** | **447,652** |

The planner considered 988 sessions. **926** contributed windows and **1,774,368** distinct per-session wrist images. Opening has 42,392 confirmed-core windows and 61,512 training extensions. Closing has 42,202 core windows and 18,254 training extensions. The original acceptance reopened all JPEGs, checked the pose round trip on 2,778 windows, and independently decoded 36 original frames. The clean-checkout replay has its own [machine-readable results](reports/replay.json). [Original acceptance record](baselines/release.json)

### Trace a sample or diagnose a mismatch

1. Read `session`, `batch`, `group`, `tier`, `label_id`, `anchor_ns` and `rgb_ns` from a sample. In `index.json`, its task and split identify the session and numeric row.
2. Open the matching `receipts/<device>_<session>.json` or filter `sessions.csv` by interval ID. Check the source label, session hold, accepted counts and rejection reasons. For crop or clock questions inspect the clean JPEG named by the exact timestamp.
3. For a pose discrepancy, use `pose_time_ns` and `floor_pose_wxyz` in the NPZ. Compare a reconstructed future pose in policy axes with the independently interpolated tracker pose. Acceptance requires position error below 1 µm and orientation error below 0.0001°.
4. For force or encoder discrepancies, re-read both native sensor streams and locate the bracketing samples shown in section 4. For a mismatched image, independently map its packet position with FFprobe and decode the original frame. The nine benchmark windows require exact timestamps, exact decoded pixels and sensor errors below 0.0001 in N or degrees.

The final marker is `COMPLETE.json` for a full export and `REPLAY.json` for a subset comparison. The replay also compares every numeric array and every stored JPEG payload in the selected recordings to v1, then checks that two-worker PyTorch loading returns the same observations and actions as direct reads. [Numerical checks](newton_preprocessing/indexing.py) · [Release verification](newton_preprocessing/verification.py)

### Results from the repository checkout

| Check | Data actually read | Result |
|---|---|---|
| Native recording replay | Eight MCAP sessions spanning all three tasks and splits | All 1,673 windows matched in every NPZ array. All 6,614 timestamp-addressed JPEG payloads matched. |
| Independent source check | Four wrist images for each of nine fixed windows | Zero decoded pixel differences. Maximum force discrepancy was 2.39 × 10⁻⁷ N and maximum joint discrepancy was 1.89 × 10⁻⁶ degrees, rounded up. |
| Full numeric index rebuild | The 926 published numeric archives, original receipts and frozen decisions | Rebuilt the 447,652-row index and per-task training statistics. Both matched the reference. Pose reconstruction passed for 2,778 sampled windows. |
| Preflight check | Earlier opening interval P23 and increment session `UMI005/20261122T192103Z` | Both complete preflight interval records matched, including the low-coverage example and per-reason rejection counts. |

The main replay regenerates eight sessions from MCAP. To repeat the index and two preflight comparisons independently, run `python -m checks.published_index` from the checkout in a Linux environment with NumPy, SciPy, Pillow, libzstd and the configured read-only input mounts. It uses a temporary directory and writes its JSON report to stdout. [Replay report](reports/replay.json) · [Full index report](reports/full-index.json)
