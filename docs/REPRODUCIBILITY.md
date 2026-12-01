# Reproducing the experiments

## Environment

The local validation used Linux x86-64, Python 3.10.12, PyTorch `2.13.0+cu129`, torchaudio `2.11.0+cu129`, `mamba-ssm==2.3.2.post1`, NumPy 1.26.4, SciPy 1.15.3, OpenCV contrib 4.11.0.86 and Safetensors 0.8.0. CUDA runs used an NVIDIA H100 NVL MIG 1g.12gb slice. The Mamba extension is compiled against specific PyTorch/CUDA versions; use a compatible wheel or build using its upstream instructions at [state-spaces/mamba](https://github.com/state-spaces/mamba). Do not mix a CPU Torch wheel with a CUDA Mamba wheel. Verify your device and extension before launching a study:

```bash
python -c 'import torch, torchaudio; print(torch.__version__, torchaudio.__version__, torch.version.cuda, torch.cuda.is_available())'
python -c 'from mamba_ssm import Mamba; print(Mamba.__name__)'   # CUDA/Mamba only
```

`requirements.txt` specifies the directly needed toolkit packages; it is not a complete transitive lock or proof that new Torch/CUDA combinations work. Install optional MediaPipe for raw-recording lip extraction, and ONNX Runtime plus an authorized DNSMOS model for DNSMOS. Core checkpoint inference is offline and does not require WavLM, visual initialization weights, AV-HuBERT, or DNSMOS.

## Dataset and timebase provenance

Obtain AVSE3 and/or TMSV through authorized sources. Neither corpus is distributed here. Only the approved TMSV clips in the [listening demo](../demo/) are included. For the legacy toolkit place local split manifests in `egs/<corpus>/data/{train,dev,test}.csv`, or set the recipe variables `TRAIN_CSV`, `DEV_CSV` and `TEST_CSV`. Legacy split CSVs have `clean_path,noisy_path,video_path`; use absolute local paths so changing the recipe working directory cannot select different data. TMSV helpers in `egs/tmsv` accept local upstream lists and dataset roots. Do not substitute the separate paper-style list or silently deduplicate split entries.

Pin the clean/noisy/video triples, exact source/cache mapping, stable utterance IDs, and split identity before comparing scores. The archived tests used 2,400 AVSE3 and 3,600 TMSV mixture rows. Historical archive output manifests corroborate current clean-row order but omit the original noisy and video paths, so exact historical triplets and cache provenance are not verified. A local audit of the current TMSV data found the nominal 25-fps visual streams were about twice the duration of matching audio on all 80 audited development and 240 test sources. This does not prove the archived results used those bytes, establish leakage, or justify relabeling FPS. The strict release runner rejects a comparable duration mismatch. Resolve data provenance and true timing before comparing TMSV quality results. AVSE3 and TMSV are independent within-corpus experiments, not train-on-one/test-on-the-other generalization.

## Cached-input scoring workflow

1. Preserve the original video channel order and 88×88 crop recipe. To generate caches from authorized video, inspect `python tools/precompute_lip_crops.py --help` and use the same options/preprocessing throughout. The release runner uses precomputed lip crops (`uint8`, `[T,88,88,3]`) and never substitutes missing/black crops. Check frame timestamps, speech/video alignment and duration separately; matching frame count is not proof of content alignment.
2. Build a release manifest with columns `id,noisy_path,clean_path,lip_path,fps`; each row must have a unique ID. Paths may be absolute or relative to the output manifest’s directory. The helper below resolves toolkit split-CSV paths, checks per-source cache frame count against OpenCV metadata, detects basename collisions, and carries measured FPS (no fallback):

   ```bash
   mkdir -p outputs
   python tools/prepare_release_manifest.py \
     --source /path/to/test.csv --cache-dir /path/to/test-lip-cache \
     --output outputs/test-local.csv
   ```

3. Score the validated material. The runner writes one CSV row per utterance and prints the model/manifest hashes and metric means. Use distinct output paths. The original evaluator’s full-utterance chunking is reused and the release evaluate default (8 chunks per forward batch) matches the archived batch size; it is different from the inference demo’s default of 1. Archived scores should not be called reproduced until inputs and metric settings are verified. The strict release evaluator rejects non-mono or invalid WAVs, duration mismatch, and mismatched target length, rather than historical permissive trim/fallback behavior.

   ```bash
   python run_model.py evaluate --model avse3-mamba-l4 --device cuda \
     --manifest outputs/test-local.csv --chunk-batch-size 8 \
     --output outputs/avse3-mamba-l4.csv > outputs/avse3-mamba-l4.json
   ```

Metrics: PESQ wideband at 16 kHz, ordinary STOI, and the same non-mean-centered SI-SDR function used in the archived evaluator. Train/dev SI-SDR can differ in its definition. DNSMOS P.835 is an optional separate historical scorer, not part of `run_model.py evaluate`. Generate WAVs using the same strict inference path and see `python tools/evaluate_dnsmos.py --help`; use an authorized local ONNX and record its SHA-256 and window policy. Do not compare DNSMOS across different model or window versions as if identical.

## Training and legacy `.pt` evaluation

- `train.py --help` exposes the original model and objective options, and the `egs/avse3` / `egs/tmsv` conference recipes encode experiment phases. Run shell recipes from their own `egs/<corpus>` folder with the requested stage switches and your active interpreter (`PYTHON_BIN`). Review their defaults before launching a multi-run recipe. For example, inspect a stage with `bash -n egs/avse3/run_stages_conference_mamba.sh` and read the shared `run_stages_conference.sh` it calls; the shell syntax check does not run training.
- Supply separately authorized ResNet/3D visual initialization and WavLM-Large assets expected by the chosen recipe; use variables such as `PRETRAINED_RESNET` / `WAVLM_CKPT` where supported (check the chosen script). Record the bytes and version for your study. Release Safetensors are inference exports, not resume points; they intentionally contain no optimizer state.
- Stage 1 compares `true_concat`, `static_gated`, `adaptive_gated`; Stage 2 holds adaptive gating fixed. L0 is waveform MSE. L1 uses `0.1 * SI-SDR-loss + MR-STFT`; L2 adds `0.05 * WavLM`. L3 and L4 apply UW-SO to the individual raw components (without and with WavLM), not to a precombined L1 value. The released L2/L4 entries retain their relevant settings in `pretrained/models.json`; [`configs/archived_seed42.json`](../configs/archived_seed42.json) also records all 32 archived seed-42 Stage 1/2 CRN and Mamba run settings after stripping path arguments. Substitute locally verified dataset/asset paths rather than assuming the archive path layout.
- The legacy `evaluate.py` is for archival `.pt` states only; use trusted inputs, inspect any saved checkpoint metadata and settings, and do not treat its permissive loading as proof of exact architecture. For the release weights, use `run_model.py` instead. Do not overwrite archived experiments or tune on held-out test conditions.

## Software verification

From the root, with the toolkit environment active:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/verify_release.py --weights --tracked
```

Static GitHub workflow checks validate tracked source and model metadata without downloading assets. The local GPU and CPU smoke runs are described in [VALIDATION.md](VALIDATION.md). No full-corpus score, new model training, or listening/device test was run for this release package.
