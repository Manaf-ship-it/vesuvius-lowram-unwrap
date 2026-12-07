# Third-party components

Nothing below is redistributed in this repository. Weights are downloaded at run time from the original
locations, verified by SHA-256 (`src/lowram_unwrap/weights.py`) and loaded with `torch.load(..., weights_only=True)`
or `safetensors`.

| Component | Used by | Source | License |
|---|---|---|---|
| HercuViT v0 (sheet detector) and `hercunet` library | `vlu unwrap` | [jimmylomro/hercuvit-v0](https://huggingface.co/jimmylomro/hercuvit-v0), [jimmylomro/hercUNet](https://github.com/jimmylomro/hercUNet) @ `774074e` | MIT |
| argus-v3 ik-clean (2D ink reader) | `vlu ink` (F2, `ik`) | [l1t-w1n/argus-v3-ik-clean](https://huggingface.co/l1t-w1n/argus-v3-ik-clean), fine-tune of ruiconte/argus-v3 | MIT |
| Studio Soft (3D ink reader, `studio-softloss-20261023-ema`) | `vlu ink` (F2, `studio`) | [priyankaranke/vesuvius-studio-multiscroll-cpt](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt) | MIT |
| TequilaYuen 9 um cross-scroll readers (3 seeds) | `vlu ink --reader tequilayuen` (optional) | [TequilaYuen/vesuvius-ink-9um-cross-scroll](https://huggingface.co/TequilaYuen/vesuvius-ink-9um-cross-scroll) | **CC-BY-NC-4.0 (non-commercial)** |
| Lasagna normal predictions, CT volumes, umbilicus, public segments | inputs | [Vesuvius Challenge open data](https://scrollprize.org/data) | see the data license of the Vesuvius Challenge |

The network definitions in `src/lowram_unwrap/ink/nets.py` re-implement the published architectures of the
readers above so that their public weights can be loaded; credit goes to their authors.

## Copyright notices of adapted code

`src/lowram_unwrap/ink/nets.py` contains network definitions adapted from:

- `model.py` of priyankaranke/vesuvius-studio-multiscroll-cpt — MIT License, Copyright (c) 2026 Priyank Aranke.
- `official.py` of ruiconte/ink-swarm (argus-v3 / reader-v3 architecture) — MIT License, Copyright (c) 2026 ruiconte.

Both are distributed under the MIT License, whose full text is in `LICENSE`.
