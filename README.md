# Newton bimanual preprocessing

Build and read the v1 training data for bottle opening, bottle closing, and removing the top sheet from a paper stack. The source is the two calibrated Newton batches on server 024.

This branch owns the dataset schema, export pipeline and reader. The [training branch](https://github.com/Wzz-D/UMI_Policy/tree/main) uses this reader for the bottle-opening and paper policies. For the paper action-start comparison, the trainer further filters the published windows to require a valid target at +1.6 s for both time grids. The release totals in the processing guide are measured before that filter.

- [Processing guide](PROCESSING.md) — a real window, each transformation, task labels, exclusions, output fields, and reproduction commands.
- [024 configuration](config/024.json) — raw audits, reviewed inputs, frozen comparison release, and exact CPU runtime image.
- [Dataset reader](newton_preprocessing/dataset.py) — reads both the published v1 layout and fresh exports.
- [Replay evidence](reports/replay.json) — results from the clean-checkout comparison with the published data.
- [Full index comparison](reports/full-index.json) — independent rebuild using all 926 published numeric archives.

## First checkout

```bash
git clone --branch preprocess https://github.com/Wzz-D/UMI_Policy.git umi-preprocess
cd umi-preprocess
python -m pip install -e .
python -m unittest discover -s tests -v
```

The four tests run on CPU with synthetic inputs and check pairing around clock cuts, interpolation limits, rotation convention and shared image transforms. To open a real window, ask the dataset owner for read access to the published Newton release below. To regenerate that release, also obtain the two calibrated raw batches with their audit folders, the reviewed catalog and frozen splits, and the reference files named in the configuration. Preserve the directory layout and catalog paths to source recordings. On another Linux host, copy the configuration and update the paths and read-only mounts, then pass `--config /path/to/local.json` to the driver.

From this checkout on 024, run the eight-recording comparison:

```bash
python3 run024.py replay --output /mnt/local_data/Wzz/new-runs/my-newton-replay
```

To read the published data in an environment with NumPy and Pillow:

```python
from newton_preprocessing.dataset import Dataset

root = "/mnt/local_data/Wzz/new-runs/newton-caps-paper-v1-8Cdtmptj"
ds = Dataset(root, "open", "train", augment=False)
sample = ds[0]
print(sample["session"], sample["anchor_ns"], sample["tier"])
print(sample["obs"]["rgb"].shape, sample["action"].shape)  # (2, 2, 224, 224, 3), (16, 26)
ds.close()
```

Git tracks code, configuration, documentation and small comparison records. The numeric arrays and wrist images live in the dataset release on 024.

For quick timing, coordinate and augmentation checks, run `python -m unittest discover -s tests -v` from the checkout with NumPy and Pillow installed.
