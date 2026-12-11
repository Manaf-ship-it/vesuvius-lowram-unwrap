# Changelog

## 0.2.0

- `vlu unwrap`: `--lasagna` is optional. Without it, windows are selected on the level-2 CT alone (CT mean and
  papyrus envelope) and the sheet affinities carry no orientation gate.
- `vlu unwrap` / `vlu ink`: without `--umbilicus`, the centre line is estimated by convergence of the structure-tensor
  sheet normals of 5 level-2 slices, fitted with degree <= 1 (`--umbilicus-mode normals`, default), or by the coarse
  CT-mask barycentre as before (`--umbilicus-mode mask`). `vlu ink` estimates it over the z range of each surface.
- `vlu unwrap`: absolute box `--x-min --x-max --y-min --y-max` (level-0 voxels), usable without any centre line and
  combinable with the angular sector.
- `vlu ink --fast-reverse`: forward unchanged; reverse control in a single pass (ik-like readers: depth +3, no
  rotation TTA, no UV scale; Studio: tile stride 64), still mapped on the forward [p50, p99.5].
  `metrics.json` records the forward / reverse seconds of every reader and the centre line used.
- Autocast precision: bfloat16 on GPUs that support it natively, float16 otherwise (e.g. T4); `VLU_AMP` forces it.
- `ZarrArray.read_plane`: one z plane of an uncompressed level through HTTP Range requests.
- `notebooks/colab_quickstart.ipynb`: one-click Colab run from the CT alone (unwrap, QC, ink, zipped `tifxyz`).
- Reports carry the package version, the orientation gate and the box.
- Default `vlu ink` output is bit-identical to 0.1.0.

## 0.1.0

- First release: `vlu unwrap` (HercuViT + lasagna-gated signed graph + GASP + assembly -> `tifxyz`) and `vlu ink`
  (F2 = sqrt(ik_clean x Studio), reverse control on the forward scale).
