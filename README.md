# vesuvius-lowram-unwrap

Autonomous unwrapping of Herculaneum scroll CT into **VC3D `tifxyz` surfaces** on a laptop (8 GB GPU, a few GB of RAM),
and **9 µm ink rendering** of any `tifxyz` with a reverse (verso) control shown on the same intensity scale.
Since 0.2.0 the only required input is the public OME-Zarr CT volume (lasagna normal predictions and the umbilicus
file are optional), streamed chunk by chunk over HTTP/S3 — no full-volume download, no human annotation.
Two sub-commands, usable together or separately:

- `vlu unwrap` — CT box → HercuViT sheets → signed graph (lasagna-gated when given) → GASP → assembly → intrinsic (z, s) surfaces → `tifxyz`.
- `vlu ink` — any `tifxyz` (from `unwrap`, VC3D, GrowPatch, spiral fitting…) → streamed level-0 surface volume →
  sub-voxel CT-ridge registration → F2 = √(ik_clean × Studio) ink map, forward and reverse.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Manaf-ship-it/vesuvius-lowram-unwrap/blob/main/notebooks/colab_quickstart.ipynb)
— one-click quickstart from the CT alone (unwrap → QC → ink → zipped `tifxyz` for VC3D), see `notebooks/colab_quickstart.ipynb`.

## What's new in 0.2.0

- **CT-only unwrapping.** `--lasagna` and `--umbilicus` are optional. Without lasagna, windows are selected on the
  level-2 CT alone (CT mean + papyrus envelope) and the sheet affinities carry no orientation gate. Without an
  umbilicus, the centre line is estimated from the CT: winding centre of 5 level-2 slices by convergence of the
  structure-tensor sheet normals, fitted with degree ≤ 1 in z (`--umbilicus-mode normals`, default; `mask` = the
  former coarse-mask barycentre). This makes scrolls without published lasagna predictions usable (e.g. PHerc0306B).
- **Absolute box** `--x-min/--x-max/--y-min/--y-max` (level-0 voxels), independent of any centre line.
- **`vlu ink --fast-reverse`**: forward unchanged (depths +1…+3, rotation TTA, UV 1.0/1.15), reverse control in a
  single pass (ik_clean: depth +3, no TTA, no UV; Studio: tile stride 64 instead of 48), still on the forward scale.
- **Colab notebook** (`notebooks/colab_quickstart.ipynb`) and automatic float16 inference on GPUs without native
  bfloat16 (e.g. the free T4); `VLU_AMP=bf16|fp16|fp32` forces a precision.
- Plane reads by HTTP Range on uncompressed OME-Zarr levels; CPU tests for all of the above.

## Measured results — 0.2.0 (clean-room runs from a fresh clone, Docker image built from it, RTX 4070 Laptop 8 GB)

| What | Value |
|---|---|
| Unchanged output | default `vlu ink` (no `--fast-reverse`) gives **bit-identical** F2 forward and reverse maps to 0.1.0 on quickstart 1 and on the 4 surfaces of quickstart 2 |
| CT-only unwrap, PHerc0211 (quickstart-2 area: absolute box x 3136–3904, y 3264–3712, z 7360–8448 — the bounding box of the 0.1.0 sector, no lasagna, no umbilicus) | 966 windows (the box is larger than the 401-window sector), 30 surfaces, 16.7 cm²; 94 min (HercuViT 15.3 incl. model download, graph 14.4, assembly 62.7); HercuViT process 3.1 GB RSS, 5.8 GB VRAM, then ≤ 1.2 GB. Estimated centre line 99–498 voxels from the official umbilicus (this scroll is crushed); orientation of the reading normals unaffected |
| Sheet-jump check of that run against the public segment `20261028201525-crop1711-lines123-v9` (a posteriori only) | 2 surfaces overlap it: `wrap_009` 0.60 % and `wrap_002` 8.35 % of their overlap > 8 voxels from it (pooled 4.9 %; with lasagna and the official umbilicus in 0.1.0: 0.40 % and 8.7 %, pooled 4.6 %) |
| CT-only unwrap, PHerc0343 (x 5184–5952, y 4352–4864, z 10304–10816, around the published reading of segment `20261007213123`) | 375 windows, 14 surfaces, 2.7 cm², 14.5 min (HercuViT 7.4, graph 3.0, assembly 2.9). `wrap_007` lies on the sheet of the public segment (median offset 2.9 voxels, 7.4 % > 8 voxels, concentrated in its top 64 rows). QC: 3 of the 14 surfaces show a visible sheet jump on the cross-sections (Fig. 6b) |
| CT-only unwrap, **PHerc0306B** (no lasagna predictions are published for it; x 3008–3456, y 3584–4416, z 9152–9728, around segment `20261028110559`) | 385 windows, 24 surfaces, 6.8 cm², 24 min (HercuViT 7.8, graph 3.7, assembly 11.0); no sheet jump visible on the QC cross-sections (Fig. 6a); `wrap_009` lies on the sheet of the public segment (median 3.4 voxels, 0.93 % > 8 voxels) |
| Ink on the CT-only surfaces, blind audit (100 shuffled forward/reverse panels of one format, 3 fresh auditors, key sealed) | PHerc0211 `wrap_009`: **Π** (medium) in the forward; PHerc0343 `wrap_007`: **Ν** (medium) in the forward, on the part that coincides with the public segment (median 2.8 voxels there); PHerc0306B: no letter above low confidence. **0** letters of medium/high confidence and 0 panels judged "writing" on all reverse maps (full and `--fast-reverse`) |
| `--fast-reverse` | quickstart 1: 313 → 259 s (−17 %), reverse readers 109 → 57 s; quickstart 2 (4 surfaces): 431 → 349 s (−19 %), reverse readers 173 → 92 s. Forward maps identical; the single-pass reverse is slightly noisier, so stroke ratios forward / reverse go down (1.79 → 1.70; 4.88 → 4.00, 5.01 → 4.82, 1.44 → 1.37, 0.61 → 0.56) — the control errs on the conservative side |
| Colab notebook, executed end to end outside Colab with `VLU_AMP=fp16` (the T4 code path) | 22 min on the RTX 4070 (package install, unwrap 12.6 min, ink on all 12 surfaces 7.8 min; model weights already cached), no error. float16 HercuViT gives a slightly different assembly than bfloat16 on the same tile (12 surfaces, 2.5 cm² vs 14, 2.7 cm²): runs are reproducible within one precision, not across precisions. Not timed on a real T4 |
| Tests | 14 CPU tests (`pytest`): no-gate affinities, centre on a synthetic spiral, CT-only window plan in an absolute box, HTTP Range plane reads, `--fast-reverse` pass counts and Studio stride, notebook structure |

## Measured results — 0.1.0

| What | Value | Where measured |
|---|---|---|
| Unwrap, quickstart tile (PHerc0211, z 7360–8448 = 10.2 mm, sector −120…−20°, radius 320–480 voxels, 401 windows) | 14 `tifxyz` surfaces, 6.6 cm² in total (the four largest about 10 × 8 mm); 14/14 read by VC3D's `vc_tifxyz2obj`, rendered by `vc_render_tifxyz` | clean-room run, RTX 4070 Laptop (8 GB) |
| Quickstart 2 time | 26 min: `unwrap` 18.6 (HercuViT 9.2 incl. model download, graph 4.2, assembly 4.2) + `ink` on 4 surfaces 7.7 | clean-room run |
| Peak memory, unwrap | HercuViT process 3.1 GB RSS, 5.8 GB VRAM; then (fresh process) graph 0.18 GB, assembly 0.48 GB, QC figure 1.1 GB | clean-room run |
| Data streamed | 556 MB of level-0 chunks for the whole of quickstart 2 (`ink` reuses the chunks of `unwrap`) — no full-volume download | clean-room run |
| Sheet-jump check against the public segment `20261028201525-crop1711-lines123-v9` (a posteriori only, never used by the pipeline) | 2 surfaces overlap it over the 10.2 mm height: `wrap_003` 0.40 % and `wrap_002` 8.7 % of their overlapping pixels lie > 8 voxels from it (pooled 4.6 %; median offset 3.6 and 2.1 voxels) | clean-room run |
| Ink on the quickstart tile — letters | blind audit of the 8 largest surfaces (16 forward/reverse maps, shuffled, fresh auditor): **Π** (medium confidence) on `wrap_003` and **Υ** (medium) on `wrap_002` in the forward maps, the letters already known at this place of PHerc0211 (both surfaces are among the 4 rendered by the quickstart command); **0** letters on the 8 reverse maps. Stroke ratio forward / reverse 5.0 and 4.9 | clean-room run + blind audit |
| Ink, quickstart 1 (PHerc0343, 1.45 cm²) | 7.4 min incl. weight download; 2.5 GB RSS, 2.7 GB VRAM; 221 chunks; stroke ratio forward / reverse 1.79. The bottom line of F2 forward shows the letter sequence Ν Τ Ο Γ Ι of [πᾶ]ν τὸ γι[νόμενον], the reading published for this segment in the official First Letters announcement (PHerc. 343, October 2026). The reverse is not empty: 78 % of its signal lies in the right half, where the CT stays bright on both sides of the sheet across the whole ±15-voxel (±130 µm) window — no air gap, consistent with a compressed neighbouring wrap whose ink reaches the reverse stack. This is why the global stroke ratio is only 1.79. Blind panel audit (forward/reverse shuffled): 3/3 forward panels classified "writing", 3/3 reverse "blobs"; single letters only at low confidence | clean-room run + blind audit + CT profile along the normal |
| Identity with the research implementation | same GASP partition, same 23 assembled wraps, same F2 map on a 10.6-Mpx column (bit-identical), given the same inputs and environment | equivalence tests |
| Development results with the same components (not re-run by the quickstarts) | a near-complete wrap of **337° at 0.7 % contamination** (46,306-sheet tile, z 8384–8960); **14 consecutive inner wraps without a sheet jump** (12,730-sheet tile, tile RAM < 1.0 GB); individual Greek letters (Π, Υ, Ν, Τ — one at high confidence) recognised blind in F2 forward on three written wraps of PHerc0211, none in the reverse | development runs |
| Exact speed-ups of the assembly | cached pair pre-tests for flank joining; bounded, vectorised multi-core KD queries for recruitment (≈ 5× on that step, identical decisions) | development profiling |

## Quickstart 0 — Colab, from the CT alone

Open `notebooks/colab_quickstart.ipynb` in Colab (badge above), choose a GPU runtime and run all cells. It installs
the package, unwraps a PHerc0343 tile without lasagna or umbilicus, shows `qc_cross_sections.png`, renders every
surface with `vlu ink --fast-reverse`, displays the plates inline and downloads a zip of the `tifxyz` folders.

## Quickstart 1 — ink on a public segment (about 7 min, 6 once the weights are cached)

Runs `vlu ink` on the public PHerc0343 segment `20261007213123` (8.64 µm), streaming only the level-0 chunks the
surface crosses (221 chunks of 2 MB).

```bash
git clone https://github.com/Manaf-ship-it/vesuvius-lowram-unwrap.git && cd vesuvius-lowram-unwrap
docker build -t vlu .
B=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343
docker run --rm --gpus all -v $PWD/weights:/weights -v $PWD/out:/work vlu ink \
  --volume  $B/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr \
  --surface $B/segments/20261007213123-concat_w047-w048_R5B2_z9500-11000/mesh/20261007213123-on-20250521140437-8.64um.tifxyz \
  --crop 128:1285,2176:4491 --title "PHerc0343" --out /work/qs1
```

Outputs in `out/qs1/<surface>/`: `plate.png` (CT fibres | F2 forward | F2 reverse, 1 cm bar), `f2_fwd.png`,
`f2_rev.png` (1:1), `fibers.png`, float16 maps and `metrics.json`. Without Docker: `pip install .` then the same
`vlu ink …` command. Drop `--crop` to render the whole segment; add `--fast` for a quicker single-depth pass.

## Quickstart 2 — unwrap a PHerc0211 tile, then read it (about 26 min on an 8 GB laptop GPU)

```bash
B=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211
docker run --rm --gpus all -v $PWD/weights:/weights -v $PWD/out:/work vlu unwrap \
  --volume   $B/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr \
  --lasagna  $B/representations/predictions/lasagna/20250821151803-lasagna-20260419180421/PHerc0211.lasagna.json \
  --umbilicus $B/representations/umbilicus/20250821151803-umbilicus-20260808112626.json \
  --z-min 7360 --z-max 8448 --theta-min -120 --theta-max -20 --r-min 320 --r-max 480 \
  --chunk-cache /work/chunks --out /work/qs2
docker run --rm --gpus all -v $PWD/weights:/weights -v $PWD/out:/work vlu ink \
  --volume $B/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr \
  --umbilicus $B/representations/umbilicus/20250821151803-umbilicus-20260808112626.json \
  --surface /work/qs2/surfaces --max-surfaces 4 --chunk-cache /work/chunks --out /work/qs2_ink
```

`out/qs2_ink/wrap_003/plate.png` shows the Π and `out/qs2_ink/wrap_002/plate.png` the Υ (forward vs reverse, same scale).
`out/qs2/surfaces/wrap_NNN/` are standard `tifxyz` folders (x/y/z.tif, `meta.json`, invalid points = −1): open them
in VC3D as segments of the PHerc0211 volume. `out/qs2/qc_cross_sections.png` overlays every surface on CT
cross-sections so a sheet jump is visible at a glance; `unwrap_report.json` has per-stage times and peak memory.
The box is given in level-0 voxels: `z` range, angular sector around the centre line (`atan2(y − yc, x − xc)`,
degrees) and radius range. Every stage writes its result to `work/` and is skipped on re-run, so an interrupted run
resumes where it stopped.

## Quickstart 3 — unwrap from the CT alone (no lasagna, no umbilicus)

```bash
B=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0306B
docker run --rm --gpus all -v $PWD/weights:/weights -v $PWD/out:/work vlu unwrap \
  --volume $B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr \
  --z-min 9152 --z-max 9728 --x-min 3008 --x-max 3456 --y-min 3584 --y-max 4416 \
  --chunk-cache /work/chunks --out /work/qs3
docker run --rm --gpus all -v $PWD/weights:/weights -v $PWD/out:/work vlu ink \
  --volume $B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr \
  --surface /work/qs3/surfaces --fast-reverse --chunk-cache /work/chunks --out /work/qs3_ink
```

About 24 min for the unwrap and about 1 min per surface for the ink on an 8 GB laptop GPU (measured on this box). The same flags work on
any public volume; `unwrap_report.json` records which centre line and which window criterion were used.

## How it works

**unwrap.** (1) Windows of 128³ voxels on a 64-voxel grid are kept where the level-2 CT and the lasagna gradient
magnitude say there is papyrus. (2) HercuViT v0 turns each window into sheet meshes (`.asv`, one database per row);
the process then restarts itself so the CUDA context and fragmented heap are returned to the system. (3) Sheets of
neighbouring windows are linked by signed affinities: overlap ratio, normal offset gates and the lasagna normal
(edges whose local normal disagrees with lasagna by more than 45° are turned repulsive); sheets of the same window
cannot link. Only two rows of sheets are decoded at a time. (4) Signed GASP partitions the graph. (5) Groups are
joined across flanks, pruned and grown by recruitment against a 3-D support tree, bridged across pinches and lateral
folds, and cleaned of detached islands and **radial hooks** (pieces that jump onto the neighbouring wrap).
(6) Each wrap is parameterised intrinsically in (z, s) — arc length along the wrap, 1 voxel per pixel — by a sparse
2-D Huber P-spline in float32, and written as `tifxyz`.

**unwrap from the CT alone.** Without `--lasagna`, step (1) keeps windows whose level-2 CT mean is ≥ `--ct-min` and
of which ≥ 50 % lies inside the papyrus envelope (Otsu threshold on the slice, largest component, closed and
hole-filled); in step (3) no edge is turned repulsive by an orientation disagreement (the normal-offset and overlap
gates and the same-window cannot-links still apply). Without `--umbilicus`, the centre line is the winding centre of
5 level-2 slices spread over the box: the point closest, in coherence-weighted least squares, to all sheet-normal lines
of the structure tensor, with three rounds of rejecting lines farther than twice the median distance; x(z), y(z) are
fitted with degree ≤ 1. The centre line only orients normals, sorts wraps radially and parameterises the arc length,
so an offset of a few hundred voxels changes little (see the measured results), but a sector box (`--theta-*`,
`--r-*`) is defined around it — use the absolute box when no umbilicus file exists.

**ink.** The `tifxyz` is densified to 1 voxel / pixel, smoothed, and normals are oriented towards the scroll centre
line (official umbilicus, or estimated from the coarse CT mask). A 31-layer surface volume (k = −15…+15) is sampled
trilinearly from level 0, streaming only the chunks the surface crosses. The bright CT ridge of the sheet is
detected on a 20-px grid and a smooth sub-voxel offset δk(z, s) is fitted (Huber P-spline, |∇δk| ≤ 0.12), then the
surface volume is resampled on the ridge. Readers: ik_clean (2-D, TTA over 4 rotations and UV scale 1.0/1.15,
depths +1…+3) and Studio Soft (3-D, 16 layers); F2 is their geometric mean after normalisation.

`--fast-reverse` keeps the forward exactly as above and computes the reverse in a single pass (ik_clean on depth +3
without rotation TTA or UV scale; Studio with a tile stride of 64 instead of 48). Both are still mapped with the
forward [p50, p99.5]; a cheaper reverse is noisier, never smoother, so it does not make the control look cleaner.

## Calibrating forward vs reverse (important for label-smoothed readers)

The reverse control reads the same layers in the opposite order (looking at the verso). It is only meaningful if it
is displayed and scored **on the forward scale**: `vlu ink` maps the forward [p50, p99.5] to [0, 1] and applies that
same mapping to the reverse. Normalising each map on its own range is a trap with readers trained with strong label
smoothing, e.g. TequilaYuen (`label_smoothing = 0.5`): their outputs are compressed (forward p50 ≈ 0.42–0.45,
p99.5 ≈ 0.74–0.76), so an independently stretched reverse turns into marbled "ink" texture and the forward/reverse
comparison becomes meaningless (Fig. 4). `--reader tequilayuen` applies the forward-calibrated scale automatically.

## Figures

![Fig. 1](docs/figures/fig1_unwrapped_surface.png)
**Fig. 1** — (a) CT layer on `wrap_003` of quickstart 2 (the surface on which Π is read) after sub-voxel ridge registration: horizontal and
vertical papyrus fibres run continuously across the flattened sheet; (b) the same `tifxyz` rendered by VC3D;
(c) a 2.5 × 4.2 cm written wrap unwrapped by the same chain on a larger development tile (1 cm bar).

![Fig. 2](docs/figures/fig2_cross_sections.png)
**Fig. 2** — (a, b) one wrap of the quickstart tile before and after radial-hook pruning: the red pieces had
branched onto a neighbouring sheet; (c) a near-complete wrap (337°, 0.7 % contamination) around the collapsed core
of PHerc0211 (development run; points within ±64 slices projected on one slice).

![Fig. 3](docs/figures/fig3_reading_plates.png)
**Fig. 3** — 1:1 reading plates, CT fibres | F2 forward | F2 reverse on the forward scale: three written wraps of
PHerc0211 at 9.36 µm (V2 is not covered by any public segment) and the public PHerc0343 segment at 8.64 µm. On
PHerc0343 the bottom line of the forward map shows the sequence Ν Τ Ο Γ Ι of [πᾶ]ν τὸ γι[νόμενον], published for this
segment in the official First Letters announcement for PHerc. 343 (October 2026: πᾶν τὸ γινόμε[νον, "everything that
happens / is generated"); the signal on the right of its
reverse lies where a neighbouring wrap is compressed against the sheet within the ±130 µm window (likely bleed-through).

![Fig. 4](docs/figures/fig4_calibration_trap.png)
**Fig. 4** — the same TequilaYuen maps with independent per-panel normalisation (top) and with the forward scale
applied to both (bottom).

![Fig. 5](docs/figures/fig5_ct_only_plates.png)
**Fig. 5** — surfaces unwrapped from the CT alone (no lasagna, no umbilicus), CT fibres | F2 forward | F2 reverse on the
forward scale: PHerc0211 `wrap_009` (the Π of the quickstart-2 area) and PHerc0343 `wrap_007` (Ν, on the sheet of the
public segment `20261007213123`).

![Fig. 6](docs/figures/fig6_ct_only_qc.png)
**Fig. 6** — QC cross-sections of the CT-only runs: (a) PHerc0306B, for which no lasagna predictions are published;
(b) PHerc0343, where one surface climbs across a gap onto an outer sheet at z = 10720 (and two small ones cross
sheets at z = 10560): the QC figure is meant to make such jumps visible at a glance.

![Fig. 7](docs/figures/fig7_fast_reverse.png)
**Fig. 7** — `--fast-reverse` on quickstart 1: forward (unchanged), full reverse and single-pass reverse on the forward
scale, and the measured time split.

## Limitations

- Quickstart 2 takes about 26 minutes: graph building and assembly are single-threaded Python and grow faster
  than linearly with the box. Whole-scroll runs are not demonstrated here; large areas are processed as tiles.
- Surfaces are cut at the box limits (about 10 × 8 mm each on the quickstart tile).
- Runs are reproducible within one environment, but not bit-identical across environments (HercuViT runs in
  bfloat16 on the GPU): an earlier test tile gave 23 wraps in our development image and 25 in the published Docker
  image, while two clean-room runs of the published image gave bit-identical surfaces.
- One of the two quickstart surfaces that overlap the public segment (`wrap_002`, the one carrying the Υ) has 8.7 %
  of its overlap more than 8 voxels away from it, i.e. part of it sits on an adjacent sheet relative to that segment.
- At 9 µm, F2 shows text-like strokes, but individual letters are mostly low or medium confidence; the tool does not
  by itself make a scroll legible. On PHerc0211 the clearest ink is on the written wraps shown in Fig. 3.
- Assembly parameters were tuned on PHerc0211; other scrolls may need a different `--ct-min` or box.
- CT-only mode: the estimated centre line can be several hundred voxels off on a crushed scroll (99–498 voxels on
  PHerc0211); it is good enough to orient normals but not to define a sector box. Without the lasagna gate, the
  PHerc0343 tile showed sheet jumps on 3 of its 14 surfaces — check `qc_cross_sections.png` before reading a surface.
- `--max-surfaces` keeps the surfaces with the most sheets; the sheet that carries writing is not necessarily among
  them (on PHerc0211 and PHerc0306B the surface lying on the public segment was the 9th) — render all surfaces of a
  small box, as the notebook does.
- bfloat16 and float16 runs of HercuViT give slightly different surfaces.

## Installation and licences

`pip install .` (Python ≥ 3.10, PyTorch ≥ 2.2; a CUDA GPU with 8 GB is enough, CPU works but is slow) or the
`Dockerfile`. Code: MIT (`LICENSE`). Model weights are **not** included: they are downloaded at run time from their
original repositories, checked against a pinned SHA-256 and loaded with `weights_only=True` / safetensors. Their
licences differ — in particular the optional TequilaYuen readers are CC-BY-NC-4.0 — see `THIRD_PARTY_LICENSES.md`.
Set `VLU_WEIGHTS` to choose the weight cache directory.

## Acknowledgements

`--fast-reverse` follows feedback from jamiejmann (vesuvius-cpu-reader), who adopted the forward/reverse control.
HercuViT and `hercunet` (J. Lomeli-R.), argus-v3 / ink-swarm (ruiconte) and its ik-clean fine-tune (l1t-w1n),
Studio (P. Aranke), TequilaYuen 9 µm readers, the lasagna predictions and the open data of the Vesuvius Challenge.
