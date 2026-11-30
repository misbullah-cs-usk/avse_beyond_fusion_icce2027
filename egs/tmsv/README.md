# TMSV Experiment Example

This directory mirrors the AVSE3 example layout for experiments on the TMSV_SE TMHINT dataset in:

```bash
/path/to/TMSV_SE
```

## Data Files

The toolkit runners use CSV manifests under:

- `data/train.csv`
- `data/dev.csv`
- `data/test.csv`

Regenerate these files from the upstream TMHINT lists with:

```bash
bash prepare_data.sh
```

By default this reads:

- `/path/to/TMSV_SE/TMHINT_list/train.lst`
- `/path/to/TMSV_SE/TMHINT_list/val.lst`
- `/path/to/TMSV_SE/TMHINT_list/test.lst`

and resolves data under `/path/to/TMSV_SE/TMHINT`. Override with `LIST_DIR=...` or `DATA_ROOT=...` if needed.

## Lip Cache

The script points to:

- `lip_cache/train`
- `lip_cache/dev`
- `lip_cache/test`

If these directories are empty, training/evaluation may fall back to on-the-fly lip ROI extraction depending on the dataset/model path. For faster and more reproducible AV experiments, precompute lip crops before running the full suite.

## Full Journal Suite

Run from this directory:

```bash
bash run_exp_ready_for_journal.sh
```

The default output directory is:

```bash
exp_journal
```

FullSubNet experiments are intentionally skipped for TMSV.

## Conference-Style Stages

Run the AVSE3-style staged experiment suite with:

```bash
bash run_stages_conference.sh
```

Useful switches:

```bash
RUN_STAGE_1=1 RUN_STAGE_2=0 bash run_stages_conference.sh
RUN_STAGE_1=0 RUN_STAGE_2=1 bash run_stages_conference.sh
EVAL_ONLY=1 bash run_stages_conference.sh
```

## Useful Overrides

Run only audio-only baselines:

```bash
RUN_BASELINES=0 RUN_AV_FUSION=0 RUN_MODALITY_BALANCING=0 RUN_LOSS_ABLATIONS=0 RUN_QFORMER=0 RUN_CRITIC=0 RUN_REPLICATES=0 bash run_exp_ready_for_journal.sh
```

Use a smaller train subset:

```bash
TRAIN_FRACTION=0.2 DEV_FRACTION=1.0 bash run_exp_ready_for_journal.sh
```

Use a custom dev split:

```bash
DEV_CSV=/path/to/tmsv_dev.csv bash run_exp_ready_for_journal.sh
```

Use a custom run directory:

```bash
RUNS_DIR=exp_tmsv_probe bash run_exp_ready_for_journal.sh
```
