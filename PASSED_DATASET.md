# Passing dataset and coverage report

data/paritybench-passed/ contains implementations, original recipes/metadata, passing compilation records and provenance. results/paritybench-passed/passed-report.html is the standalone searchable report. CSV, PNG, SVG and JSON exports are beside it.

The original 8,568-program corpus and raw compilation results remain unchanged. No training/test split has been created.

Reproduce with numpy and matplotlib installed:

```sh
python src/segment_passed.py --project /path/to/pytorch-cost-model --output /path/to/fresh/output
```
