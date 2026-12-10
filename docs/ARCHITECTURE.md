# Architecture

```text
HTTP / CLI ──> validation and context ownership ──> full-cache Transformers baseline (optional)
                     │                                   │
                     ├──> analytical KV sizing           └──> tensor cache inspection
                     ├──> memory predictor (observations only)
                     ├──> Adaptive Memory Controller (prefill admission, budget hint)
                     └──> isolated memory-fabric simulator (SIMULATED outputs only)
```

The dependency-free core sits below optional web and inference layers. The controller tests the full-context prefill peak, then chooses among candidate retained ratios. An optional research route calls the upstream KVPress pipeline directly and shares one compressed context across the supplied question batch. Its cache object is scoped to the call. AMC's ratio selection is not yet combined with the research pipeline, so the current UI asks users to choose a ratio explicitly.

Context records are owned by an `owner` string and stored in process memory. They are not KV tensors, are not durable, and are not safe for multi-user production. The optional Transformers engine uses the model's native cache and is the full-cache baseline only.
