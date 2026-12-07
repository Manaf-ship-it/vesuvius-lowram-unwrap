# vesuvius-lowram-unwrap

Autonomous unwrapping of Herculaneum scroll CT into **VC3D `tifxyz` surfaces** on a laptop (8 GB GPU, a few GB of RAM),
and **9 µm ink rendering** of any `tifxyz` with a reverse (verso) control shown on the same intensity scale.
Inputs are the public OME-Zarr volumes and lasagna normal predictions, streamed chunk by chunk over HTTP/S3 — no
full-volume download, no human annotation. Two sub-commands, usable together or separately:

- `vlu unwrap` — CT box → HercuViT sheets → lasagna-guided signed graph → GASP → assembly → intrinsic (z, s) surfaces → `tifxyz`.
- `vlu ink` — any `tifxyz` (from `unwrap`, VC3D, GrowPatch, spiral fitting…) → streamed level-0 surface volume →
  sub-voxel CT-ridge registration → F2 = √(ik_clean × Studio) ink map, forward and reverse.

## Measured results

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

**ink.** The `tifxyz` is densified to 1 voxel / pixel, smoothed, and normals are oriented towards the scroll centre
line (official umbilicus, or estimated from the coarse CT mask). A 31-layer surface volume (k = −15…+15) is sampled
trilinearly from level 0, streaming only the chunks the surface crosses. The bright CT ridge of the sheet is
detected on a 20-px grid and a smooth sub-voxel offset δk(z, s) is fitted (Huber P-spline, |∇δk| ≤ 0.12), then the
surface volume is resampled on the ridge. Readers: ik_clean (2-D, TTA over 4 rotations and UV scale 1.0/1.15,
depths +1…+3) and Studio Soft (3-D, 16 layers); F2 is their geometric mean after normalisation.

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
- Assembly parameters were tuned on PHerc0211; other scrolls may need a different `--ct-min` or box. The centre
  line estimated from the CT mask (when no umbilicus file exists) is coarse and only used to orient normals.

## Installation and licences

`pip install .` (Python ≥ 3.10, PyTorch ≥ 2.2; a CUDA GPU with 8 GB is enough, CPU works but is slow) or the
`Dockerfile`. Code: MIT (`LICENSE`). Model weights are **not** included: they are downloaded at run time from their
original repositories, checked against a pinned SHA-256 and loaded with `weights_only=True` / safetensors. Their
licences differ — in particular the optional TequilaYuen readers are CC-BY-NC-4.0 — see `THIRD_PARTY_LICENSES.md`.
Set `VLU_WEIGHTS` to choose the weight cache directory.

## Acknowledgements

HercuViT and `hercunet` (J. Lomeli-R.), argus-v3 / ink-swarm (ruiconte) and its ik-clean fine-tune (l1t-w1n),
Studio (P. Aranke), TequilaYuen 9 µm readers, the lasagna predictions and the open data of the Vesuvius Challenge.
