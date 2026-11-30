# Local validation report

This folder is a release candidate prepared from the local AVSE toolkit archive. Original source, data and checkpoints were not updated by the packaging. The preparation copied 159 source/recipe/documentation files, changed local interpreter and example path defaults in the copies, normalized trailing whitespace without changing the affected Python ASTs, and did not copy historical outputs or data. Optional vendored AV-HuBERT is local-only; it is not in the Git candidate. Separate workspace projects and reviewer drafts are not part of this repository.

| Check | Result |
|---|---|
| Export and provenance | Six selected archive checkpoints loaded on CPU with `weights_only=True`; every Safetensors-exported tensor, name and dtype matched after reload. Embedded inference settings, seeds and epochs agree with the archival config evidence. |
| Integrity and source checks | SHA-256 and size verified against the six model entries. Indexed source checked for Python/shell syntax, ordinary-Git size and obvious private path/media/credential patterns. No weights or user media tracked. |
| CUDA smoke | All six exported models loaded strictly and produced finite 51,200-sample WAV outputs at 16 kHz for a synthetic 3.2-second fixture, exercising final-chunk padding, on one H100 NVL MIG 1g.12gb slice. |
| CPU smoke | AVSE3 CRN L2 loaded and ran the same fixture on CPU. Mamba CPU is intentionally unsupported in this environment. |
| Metric CLI | Ran AVSE3 Mamba L4 on a synthetic one-row manifest and produced finite PESQ-WB/STOI/SI-SDR and a CSV. Synthetic scores are not research results and are not published here. |
| Bounded local AVSE3 parity | One authorized development item passed the release manifest generator. AVSE3 CRN L2 and Mamba L4 exports matched their original `.pt` state waveforms exactly at chunk batch 8 under the same pipeline and inputs. This does not establish full historical-score reproduction. No input or output media were packaged. |
| Unit tests | All 16 tests passed: 11 original toolkit tests and 5 new release-input guard tests. The original unit suite was also verified from an indexed source-only snapshot without the optional vendored code or weights. |
| Not run | Full test sets, new training, third-party dependencies’ optional experimental paths, other Torch/CUDA installs, a mobile pipeline, or GitHub-hosted Actions. |

Validated with Python 3.10.12 and the Torch/CUDA environment in [REPRODUCIBILITY.md](REPRODUCIBILITY.md#environment). The paper’s test scores are clearly marked archived, and the TMSV timebase/provenance issue remains open. Use the README smoke workflow for a local rerun or `python scripts/verify_release.py --weights --tracked` to validate a Git index with the local assets present.
