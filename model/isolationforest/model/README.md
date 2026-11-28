# model/isolationforest/model/

Drop your Stage-1 (anomaly detector) `.joblib` files here, named exactly:

- `if_geth_lighthouse.joblib`
- `if_nethermind_teku.joblib`

Each must load as a dict with at least:

```python
{"model": <IsolationForest>, "features": [...]}
```

Optional keys honored if present: `"fill_median"` (dict, same role as Stage 2's) and `"threshold"`
(float -- if absent, falls back to the model's own `.predict()`, which uses sklearn's internal
offset to decide anomaly vs. normal).

Point `--stage1-dir` at this folder (e.g. `--stage1-dir model/isolationforest/model`). If a file is
missing or doesn't match this shape, both `eva_guard_pipeline.py` and `dashboard_app.py` log a
one-line error and that client pair just runs without Stage-1 flags -- they don't crash.
