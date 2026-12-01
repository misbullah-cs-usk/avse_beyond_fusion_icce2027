# Beyond Fusion: Audio-Visual Speech Enhancement

[![Checkpoints: 6 verified](assets/checkpoints.svg)](pretrained/README.md)
[![Local smoke tests: passed](assets/smoke.svg)](docs/VALIDATION.md)

Research code and pretrained CRN / Mamba audio-visual speech enhancement (AVSE) models for *Beyond Fusion: Exploring Perceptual Supervision and Objective Weighting in Audio-Visual Speech Enhancement*, accepted at ICCE 2027. See [Citation](#citation). The models predict a magnitude mask and reconstruct speech with the noisy STFT phase. This package supports offline inference, evaluation of authorized local data, and the original training recipes. Apart from the approved listening-demo clips, it does not ship recordings, face video, private dataset lists, caches, third-party teacher weights, or optimizer states.

## Listening demo

[Open the interactive listening demo](https://misbullah-cs-usk.github.io/avse_beyond_fusion_icce2027/) to compare ten matched examples of clean and noisy speech with audio-only and audiovisual CRN and Mamba outputs. The clips are selected positive examples, not a benchmark. To run the demo locally, see [`demo/`](demo/).

## Pretrained models

[Download the six model checkpoints from the **v0.1.0 GitHub Release**](https://github.com/misbullah-cs-usk/avse_beyond_fusion_icce2027/releases/tag/v0.1.0).

The six files are model-only **Safetensors** exports. Export checked that each tensor was identical to its archival `best.pt` model state. All use adaptive residual gating, a pretrained-ResNet visual encoder, and the archived training seed 42; `best.pt` was selected within its run by development loss. The four **L4** entries are the exact Table III models. The **L2** CRN alternatives are included because AVSE3 CRN L2 leads the archived CRN Stage-2 PESQ/STOI/SI-SDR comparison, and TMSV CRN L2 has higher PESQ/STOI than CRN L4 in that comparison; CRN L4 has higher TMSV SI-SDR. These observations do not establish a universally best model.

| Model ID | Role | Epoch | PESQ-WB | STOI | SI-SDR (dB) |
|---|---|---:|---:|---:|---:|
| `avse3-crn-l2` | CRN alternative | 97 | 1.716 | 0.790 | 6.642 |
| `avse3-crn-l4` | Paper Table III | 100 | 1.655 | 0.781 | 6.616 |
| `avse3-mamba-l4` | Paper Table III | 95 | 1.707 | 0.788 | 6.644 |
| `tmsv-crn-l2` | CRN alternative | 46 | 1.819 | 0.869 | 10.011 |
| `tmsv-crn-l4` | Paper Table III | 38 | 1.815 | 0.867 | 10.076 |
| `tmsv-mamba-l4` | Paper Table III | 26 | 1.934 | 0.877 | 10.796 |

These are **archived scores**, not scores remeasured for this release. See [model card and checksums](pretrained/README.md). A [TMSV timebase caveat](docs/REPRODUCIBILITY.md#dataset-and-timebase-provenance) limits historical interpretation. The published work does not identify causal effects of visual input or loss weighting alone, establish robustness across seeds, or demonstrate consumer-device/streaming performance.

## Quick start: CRN on CPU or CUDA

Use Linux and Python 3.10. A matching `torch` / `torchaudio` build is required; choose it from the [official PyTorch selector](https://pytorch.org/get-started/locally/). For a CPU build, an example installation is:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run_model.py list
```

PESQ may require a C compiler and Python development headers. The CPU inference path was exercised with the locally installed PyTorch build on CPU; a fresh install from the CPU index was not independently tested. Mamba requires **NVIDIA CUDA** plus a compatible `mamba-ssm` extension. See [tested software versions and installation notes](docs/REPRODUCIBILITY.md#environment). Install optional dependencies only for the corresponding tools.

Download the `.safetensors` file for the model you want into `pretrained/`. The example below uses `avse3-crn-l2.safetensors`. Git does not check out the weight files, and inference does not download them automatically. To validate all six assets (about 644 MiB total):

```bash
python scripts/verify_release.py --weights
```

Run a synthetic smoke example (no dataset access needed):

```bash
mkdir -p outputs
python examples/make_smoke_inputs.py outputs/demo
python run_model.py infer --model avse3-crn-l2 --device cpu \
  --noisy outputs/demo/noisy.wav --lip-cache outputs/demo/lips.npy --fps 25 \
  --output outputs/demo/enhanced.wav
```

Replace the WAV and lip cache with authorized, aligned inputs. The CLI expects mono 16-kHz signed PCM or float WAV and a `uint8 [frames,88,88,3]` lip-crop `.npy` at verified 25 fps. Preserve the historical crop/channel convention; do not pass full-face frames or embeddings. The CLI hashes the selected asset, loads it strictly, keeps the original 3-second chunking/overlap policy (nonoverlapping, last chunk padded), and rejects obvious duration mismatches instead of silently relabeling FPS. Read [dataset preparation, evaluation, and training](docs/REPRODUCIBILITY.md) for a real-data workflow.

## Repository guide

- [`run_model.py`](run_model.py): strict offline inference/evaluation for the supplied Safetensors.
- [`src/`](src/), [`train.py`](train.py), [`evaluate.py`](evaluate.py): imported toolkit implementations and legacy `.pt` entry points.
- [`egs/`](egs/), [`tools/`](tools/): AVSE3/TMSV experiment drivers, diagnostics, data and crop tools. Optional research branches need their separately authorized assets/dependencies.
- [`pretrained/`](pretrained/): model index, per-model inference/training metadata, download links, and checksums.
- [`docs/VALIDATION.md`](docs/VALIDATION.md): what was actually tested; [`docs/RELEASE.md`](docs/RELEASE.md): publishing checklist.
- [`CITATION.cff`](CITATION.cff): machine-readable citation metadata for GitHub’s **Cite this repository** feature.

## Citation

If you use this repository or any of its pretrained models in your research, please cite our paper, accepted at the **2027 IEEE International Conference on Consumer Electronics (ICCE)**. Copy the entry below into your `.bib` file or download [`citation.bib`](citation.bib).

```bibtex
@inproceedings{misbullah2027visualfusion,
  author    = {Misbullah, Alim and Tsao, Yu and Wang, Hsin-Min and Chen, Kuan-Yu},
  title     = {{Beyond Fusion: Exploring Perceptual Supervision and Objective Weighting in Audio-Visual Speech Enhancement}},
  booktitle = {2027 IEEE International Conference on Consumer Electronics (ICCE)},
  year      = {2027}
}
```

The project source is [MIT-licensed](LICENSE). This does not specify a license for the model weights or third-party assets; see [third-party notices](THIRD_PARTY_NOTICES.md). The badges report local checks, not a remote CI run.
