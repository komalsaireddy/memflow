# Benchmark methodology

No performance or quality benchmark has been run. Do not interpret an analytical estimate or simulator output as a hardware result.

For a valid research comparison, fix model/tokenizer revisions, prompts, generation options, seeds, and hardware. Compare full cache, upstream KVzip, upstream RestoreKV at matched *total* budgets, and AMC-selected configuration. Warm up separately; synchronize accelerator operations; report prefill and decode forward timings separately; include compression/restoration costs; distinguish one-time construction from amortized multi-query reuse; retain failures and report repeated-run variance. Capture device/software versions, peak device and process memory, logical KV size, prefill/TTFT, per-token latency, throughput, accuracy/exact match/F1 as appropriate, and out-of-memory outcomes. CUDA stage durations use CUDA events; CPU/MPS use wall timings, with MPS synchronized around each forward. Export raw JSON/CSV then aggregate to Markdown.

The simulator is standalone and always labels results `SIMULATED`. Build benchmark execution only after genuine cache method integrations exist.
