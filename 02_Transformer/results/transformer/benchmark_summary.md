# Benchmark summary: `xlmr-headtail256`

Source: `benchmark_test.json` (raw observations included). Local run, RTX 4050 Laptop GPU (6 GB),
16 logical processors, 8 GB RAM, Python 3.12.10, PyTorch 2.14.1+cu126, Transformers 5.27.1,
fp16 autocast, 256 tokens, head-and-tail truncation.

| Measurement | Result |
|---|---|
| Training, 5 repeats (with tokenisation and per-epoch validation) | mean 502.5 s, median 503.0 s, SD 3.4 s |
| Loading, first | 20.9 s |
| Loading, 5 repeats | mean 9.69 s, median 9.74 s, SD 0.89 s |
| Single review, model only (1,000 calls) | mean 37.7 ms, median 38.8 ms, P95 61.2 ms |
| Single review, raw input (1,000 calls) | mean 54.1 ms, median 53.5 ms, P95 68.9 ms |
| Full 200-review pass, batch size 16 (10 passes) | mean 888.9 ms, median 888.9 ms, SD 30.7 ms |
| Throughput | 225 reviews/s |
| Saved model folder | 1,129,306,426 bytes (1,077 MiB) |
| Peak GPU memory, inference | 1.22 GB |
| Peak GPU memory, training (first run) | 5.64 GB |
| Sampled peak RSS | 197 MB (see note) |

By language, model-only mean latency was 39.3 ms for English and 36.2 ms for Malay.

## Notes

- **Training is not exactly repeatable.** With the same seed and settings, the five repeats reached
  best validation Macro F1 of 0.888, 0.867, 0.882, 0.867 and 0.852. GPU mixed-precision training is a
  likely reason. The reported test score belongs to the saved checkpoint.
- This spread is larger than the gaps between the three settings tried (0.847 to 0.872), so those runs
  do not show that one setting is better.
- The RSS figure is low compared with an earlier trial (906 MB). Windows may have trimmed the working
  set on this 8 GB machine, so treat it as unreliable.
- The gap between raw and model-only latency should not be read as the cost of the cleaner alone: the
  two modes ran one after the other and their spreads differ.
