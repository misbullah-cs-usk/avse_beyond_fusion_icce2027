# Model cards and verified assets

[models.json](models.json) is the machine-readable source of truth. It records the model ID, weights digest and size, exact frozen architecture and input settings, selected training settings, archived checkpoint and config hashes, epoch, and archived test metrics. Source identifiers are relative to the archival toolkit; the full `.pt` training states are not included. All six Safetensors files contain only the original `model_state_dict` tensors, including the learned visual frontend, not optimizer/scheduler state, dataset paths or executable pickle objects. Export verified exact tensor round-trips. WavLM is used for training, not inference.

## Intended use and limits

Research inference and replication on consented, locally authorized audio/visual data. Input signal: mono 16-kHz WAV paired with timestamp-verified 25-fps 88×88 lip crops using the original preprocessing. The models operate offline with 3-second chunks and noisy-phase reconstruction; this is not an on-device, streaming, or clinical claim. CRN supports CPU; the installed Mamba scan requires CUDA. The training/evaluation archive uses distinct models for AVSE3 and TMSV, not a cross-corpus test. See [reproducibility limitations](../docs/REPRODUCIBILITY.md#dataset-and-timebase-provenance).

## Installing and checking assets

- In the prepared local folder, all six `*.safetensors` files sit beside this README.
- For a future source-only clone, obtain the six named files from the maintainer’s approved release when one exists. Place them here or pass `--weights-dir`. There is no published download URL in this staging tree.
- `python scripts/verify_release.py --weights` from the root verifies sizes and SHA-256 hashes. To verify one downloaded weight, look up its corresponding line in [SHA256SUMS](SHA256SUMS) and compare it with `sha256sum <file>`.
- For archival maintainers only, `python scripts/export_models.py --archive /path/to/archival/toolkit` generates the assets in a fresh tree. It uses `torch.load(..., weights_only=True)` on trusted local training checkpoints and will not overwrite existing weights or the index.

These model files are staged locally, not granted a redistribution license. The maintainer must resolve project/training-data/visual-initializer terms before distributing them. See [release gates](../docs/RELEASE.md).
