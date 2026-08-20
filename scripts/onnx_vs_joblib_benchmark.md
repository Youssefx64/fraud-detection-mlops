# ONNX vs Joblib — Fraud Detection Model Benchmark

> Comparison between the production `scikit-learn` Pipeline (`.joblib`) and its exported `ONNX` version, run on 5,000 real samples from `data/processed/test.csv`.

## Summary

| Metric | Joblib (sklearn) | ONNX Runtime | Improvement |
|---|---|---|---|
| **Model size on disk** | 38.4 MB | 18.9 MB | **2.03x smaller** |
| **Single-sample latency** | 45.99 ms | 0.046 ms | **~997x faster** |
| **Batch throughput** (5,000 samples) | 108,844 samples/sec | 399,037 samples/sec | **3.67x faster** |
| **Prediction agreement** | — | 100.0000% | ✅ Exact match |

## Details

### File Size
| Format | Size |
|---|---|
| `.joblib` | 39,315.38 KB |
| `.onnx` | 19,331.96 KB |

The ONNX graph drops the pickled Python/sklearn object overhead and stores only the serialized computation graph + weights — roughly **half the footprint**.

### Prediction Correctness
- Label agreement across all 5,000 test samples: **100.0000%**
- No mismatches between `sklearn` and ONNX Runtime outputs — the conversion is numerically exact for this pipeline.

### Latency (single sample, avg over 500 iterations)
| Engine | ms/sample |
|---|---|
| Joblib / sklearn | 45.9914 |
| ONNX Runtime | 0.0461 |

> ⚠️ The ~1000x gap here is unusually large and is a strong signal the sklearn Pipeline includes a **relatively heavy preprocessing step** (e.g., a `ColumnTransformer`/`StandardScaler` re-fit-checking or a slow custom transformer) that ONNX fuses into the graph and executes natively — worth a quick profiling pass on the Pipeline steps if you want to understand *why* it's this dramatic, not just *that* it happened.

### Throughput (batch of 5,000)
| Engine | Total time | Samples/sec |
|---|---|---|
| Joblib / sklearn | 45.94 ms | 108,844 |
| ONNX Runtime | 12.53 ms | 399,037 |

## Environment
- Execution Provider: `CPUExecutionProvider`
- Model type: `sklearn.pipeline.Pipeline`
- Test data: 5,000 real samples, 29 features (V1–V28 + Amount)

## Conclusion

Converting the fraud-detection Pipeline to ONNX gives a **smaller artifact**, **identical predictions**, and a **major latency/throughput improvement** on CPU — with zero code changes needed on the serving side beyond swapping the inference call to an `onnxruntime.InferenceSession`. For a real-time fraud-scoring endpoint, the single-sample latency drop (45.99 ms → 0.046 ms) is the number that matters most, since production traffic is typically one-transaction-at-a-time rather than large batches.
