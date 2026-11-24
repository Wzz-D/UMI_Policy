# B0678 + CIL292 wrist-camera reconstruction

[Paired visual comparison](results/camera_comparison.md) · [Per-view scores](results/visual_scores.csv) · [Physical checks](results/physics_checks.json)

This scene uses an ideal equidistant camera with a centered principal point. The nominal lens and pixel pitch determine the scale. Lens decentering, manufacturing variation, focus and ISP corrections have not been measured. The fitted tracker transforms use training images from both wrists. Their values refer to the trackers in the recordings.

For the recorded view, open a replay. The upper row shows the original RGB images and the lower row shows the remapped MuJoCo views.

- [Pick and place](results/pick_and_place_008/comparison.mp4)
- [Bottle opening](results/bottle_opening_002/comparison.mp4)

To reproduce from the UMI workspace in PowerShell, use the existing environment and captures.

```powershell
$py = ".\.tools\mjsim_env\Scripts\python.exe"
$sim = "gripper-dp\sim_scenes\variants\cil292"
$rgb = ".tools\sim_capture_v1"
foreach ($name in "board_fit","bottle_fit","finger_fit") {
    & $py "$sim/$name.py" $rgb
    if ($LASTEXITCODE) { throw "Fit failed in $name" }
}
& $py "$sim/build_models.py"
& $py "$sim/replay.py" $rgb
& $py "$sim/evaluate.py"
& $py "$sim/compare_camera.py"
& $py "$sim/physics_checks.py"
```
