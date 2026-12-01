# Beyond Fusion listening demo

Open `index.html` in a browser. Or, from the repository root, run:

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory demo
```

Then visit <http://127.0.0.1:8000/>. The demo contains ten TMSV utterances with eight aligned WAVs each: clean, noisy, and the audio-only, audiovisual L2, and audiovisual L4 versions of each of CRN and Mamba. The approved WAVs and generated `examples.js` are included in the repository. The source-code MIT license does not grant reuse rights for the demo audio. Obtain separate clearance for new recordings or derived clips before publishing them.

## How clips were selected

The demo uses the archived seed-42 Stage 0 baselines and Stage 2 L2/L4 outputs. L2 and L4 use visual input as well as different training objectives from the audio-only baselines. The selector checks row and clean-reference identity across the archive logs, then requires each of the four audiovisual outputs to beat its corresponding audio-only baseline by at least 0.02 PESQ-WB, 0.002 STOI, and 0.1 dB SI-SDR. It ranks candidates by the smallest of their four PESQ gains and uses distinct clean utterances, two per noise type. It rechecks scores on the exported PCM audio and against the archive logs. All conditions within a set are trimmed to the same duration and share a common gain to avoid clipping.

These are curated positive examples, not a representative sample or a listening test. Historical logs do not verify exact noisy/video triplets or video alignment; see the [TMSV provenance caveats](../docs/REPRODUCIBILITY.md#dataset-and-timebase-provenance).

To regenerate from an authorized copy of the archival TMSV experiment tree, install NumPy, SciPy, `pesq`, and `pystoi`, then run from the repository root:

```bash
python demo/build_demo.py /path/to/archival/toolkit/egs/tmsv
```
