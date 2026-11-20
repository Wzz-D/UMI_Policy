# 2DoF UMI audit

Run commands from the repository root. The examples use the workspace configured in `scripts/runtime.sh`.

## Human review dashboard

Run `python tools/review/review_server.py --port 8768`, then open `http://127.0.0.1:8768/dashboard.html`. The default queue contains the 46 sessions with motion candidates; all 84 sessions remain accessible. Review complete sessions with both camera previews and measured curves. Videos are display proxies, not full-resolution original recordings.

Choose usable, unusable, partial, or pending; enter a task category (custom names are remembered), participating side, success/failure and notes. Save-and-next persists before navigation. Partial decisions can contain multiple time intervals, each with its own task, side and outcome. Times refer to the session, not the current 30-second file. No raw recordings are changed.

Labels persist in `reports/v1/human_reviews.json`; previous revisions are retained in `reports/v1/review_history/`. Multiple open pages use revision checks to prevent silent overwrites. The dashboard exports all reviews or a task-grouped manifest with source intervals. Human acceptance does not automatically approve training: exported entries still require intersection with valid signal intervals and confirmation of action conventions. Use consistent task names to avoid splitting one task into multiple categories.

Read-only MCAP audit and review tooling. Python 3.10+, system libzstd and ffmpeg required. No third-party Python packages. Source recordings must never be used as the output directory.

```sh
source scripts/runtime.sh
python tools/review/audit.py --source "$UMI_WORKSPACE/data/gradient-umi-gripper-data" --output "$UMI_WORKSPACE/data_audit/v1" --workers 8
python tools/review/enrich.py --source "$UMI_WORKSPACE/data/gradient-umi-gripper-data" --output "$UMI_WORKSPACE/data_audit/v1" --workers 8
python tools/review/finalize.py "$UMI_WORKSPACE/data_audit/v1"
python tools/review/verify_sources.py "$UMI_WORKSPACE/data_audit/v1" --download-manifest "$UMI_WORKSPACE/data_audit/download-sha256.json"
python tools/review/validate.py "$UMI_WORKSPACE/data_audit/v1"
python -m unittest discover -s tests -v
```

Open `index.html` through the bundled byte-range HTTP server (`python tools/review/serve.py --directory reports --port 8767`). Plain `python -m http.server` may show videos but fail to seek in some browsers. The report links every chunk, synchronized side-by-side preview, measured signals and candidate intervals. Review labels can be exported from the browser; unknown task/success remains unknown. The report is an audit, not robot safety certification or an automatically labeled training dataset.

Outputs: `inventory.json`, `chunks.json`, `sessions.json`, `candidates.json`, `review_template.csv`, `summary.json`, `rules.json`, `schema.json`, `chunks/*/signals.json.gz` (full-rate parsed messages with original MCAP times), `curves.json` (display-only decimation), previews, source hashes and errors. Backup files are catalogued as alternate versions, not eligible training episodes. No ADC-to-N conversion, zero subtraction, angle unwrapping, retiming or frame deletion is performed.

The download hash reference was copied from the local workspace `.tools/local-manifest.json` to `"$UMI_WORKSPACE/data_audit/download-sha256.json"`. For another dataset supply its own trusted earlier hash manifest (`relative file: [bytes, sha256]`). Do not create a new reference from the same audit and call that an independent integrity check.

Candidate intervals use causal last-known sensor/video/pose observations, with maximum ages of 50/100 ms for sensor/video respectively, finite locked pose and valid encoder status. Gaps >100 ms, large position/rotation jumps, device mapping changes and sensor discontinuities split intervals. Minimum duration is 1 s. These conservative engineering defaults are configurable in code and serialized in `rules.json`; they are quality heuristics, not learned task boundaries. Candidates across chunk boundaries merge only for continuous streams, matching device/frame identities, no decode failure and consistent pose/encoder values. All candidates still require semantic review. Static windows are marked, never removed or time-compressed.

The preview is temporally resampled for display only; training must use source timestamps. Full-rate signals retain ADC counts and encoder degrees. The policy-frame convention uses the explicit `/tf` quaternion xyzw where available, cross-checked against the observed raw-pose transform. Neither frame is called a calibrated robot TCP. Do not use invalid poses or fill missing trajectories with zeros.

`enrich.py` maps decoded frame packet byte offsets back to MCAP messages, verifies one-to-one correspondence, and regenerates proxies selecting every 15th frame. Each proxy frame records its source time; a 2fps playback clock is not the physical recording clock. Clock checks compare consecutive hardware and MCAP intervals, preserving the existing retime. No claim of physical sensor latency calibration is made. `finalize.py` is repeatable and creates cross-chunk session timelines and a boundary-labeling interface. Exported episode reviews are pending records, not approved training data.

The static detector currently uses conservative instantaneous velocity/count-change thresholds. Zero detected windows is inconclusive; ADC noise can prevent a physically stationary interval from passing. No data is removed. Device quantiles are audit statistics only, not a fitted training normalizer.

Local report server: `python tools/review/serve.py --directory reports --port 8767`. Open `http://127.0.0.1:8767/v1/index.html`. Full-rate signals stay on the server; the local portable report contains previews and summaries. The server binds only to loopback; this tool has no authentication.

After exporting an episode review from the page, validate and save it with `python tools/review/validate.py REPORT_DIRECTORY --review EXPORTED_REVIEW.json`. This validates same-session source coverage and integer timestamp bounds and stores a pending annotation. It deliberately cannot approve training data or overwrite an existing review. Semantic review, discontinuity boundaries and executable action conventions remain separate gates.

Suggested subsequent DP interface: images + tracked rigid-body pose + two joint readings + two ADC observations per side; future pose9 + two executable joint targets (11D per controlled gripper, conditional on actuator mapping). Do not imitate the UMI-FT 21D compliance action. Before training, confirm actuator mapping, task boundaries and robot reference frame; fit normalizers only on training groups. Optimizer parameter coverage, causal sampling, deterministic validation and full-state resume require explicit tests in the future trainer.
