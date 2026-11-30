# Model cards and verified assets

[models.json](models.json) is the machine-readable source of truth. It records the model ID, weights digest and size, exact frozen architecture and input settings, selected training settings, archived checkpoint and config hashes, epoch, and archived test metrics. Source identifiers are relative to the archival toolkit; the full `.pt` training states are not included. All six Safetensors files contain only the original `model_state_dict` tensors, including the learned visual frontend, not optimizer/scheduler state, dataset paths or executable pickle objects. Export verified exact tensor round-trips. WavLM is used for training, not inference.

## Intended use and limits

Research inference and replication on consented, locally authorized audio/visual data. Input signal: mono 16-kHz WAV paired with timestamp-verified 25-fps 88×88 lip crops using the original preprocessing. The models operate offline with 3-second chunks and noisy-phase reconstruction; this is not an on-device, streaming, or clinical claim. CRN supports CPU; the installed Mamba scan requires CUDA. The training/evaluation archive uses distinct models for AVSE3 and TMSV, not a cross-corpus test. See [reproducibility limitations](../docs/REPRODUCIBILITY.md#dataset-and-timebase-provenance).

## Installing and checking assets

Download the checkpoint you need from the [v0.1.0 GitHub Release](https://github.com/misbullah-cs-usk/avse_beyond_fusion_icce2027/releases/tag/v0.1.0) and place it in `pretrained/`, or pass `--weights-dir` to point to another directory. The binaries are release assets, not part of the Git checkout.

- AVSE3: [CRN L2](https://github.com/misbullah-cs-usk/avse_beyond_fusion_icce2027/releases/download/v0.1.0/avse3-crn-l2.safetensors), [CRN L4](https://github.com/misbullah-cs-usk/avse_beyond_fusion_icce2027/releases/download/v0.1.0/avse3-crn-l4.safetensors), [Mamba L4](https://github.com/misbullah-cs-usk/avse_beyond_fusion_icce2027/releases/download/v0.1.0/avse3-mamba-l4.safetensors)
- TMSV: [CRN L2](https://github.com/misbullah-cs-usk/avse_beyond_fusion_icce2027/releases/download/v0.1.0/tmsv-crn-l2.safetensors), [CRN L4](https://github.com/misbullah-cs-usk/avse_beyond_fusion_icce2027/releases/download/v0.1.0/tmsv-crn-l4.safetensors), [Mamba L4](https://github.com/misbullah-cs-usk/avse_beyond_fusion_icce2027/releases/download/v0.1.0/tmsv-mamba-l4.safetensors)
- `python scripts/verify_release.py --weights` from the root verifies sizes and SHA-256 hashes. To verify one downloaded weight, look up its corresponding line in [SHA256SUMS](SHA256SUMS) and compare it with `sha256sum <file>`.
- For archival maintainers only, `python scripts/export_models.py --archive /path/to/archival/toolkit` generates the assets in a fresh tree. It uses `torch.load(..., weights_only=True)` on trusted local training checkpoints and will not overwrite existing weights or the index.

The repository’s [MIT license](../LICENSE) applies to the project source. No separate license for the model weights is specified here. See [third-party notices](../THIRD_PARTY_NOTICES.md).
