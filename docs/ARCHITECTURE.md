# Architecture

```text
HTTP / CLI ──> validation and context ownership ──> Adaptive Memory Controller
                     │                                      │
                     ├──> analytical KV sizing              ├──> full-cache route
                     ├──> memory predictor                  ├──> KVzip route
                     ├──> hardware discovery                └──> RestoreKV route (supported adapters)
                     └──> memory-fabric simulator (SIMULATED outputs only)
```

The dependency-free core sits below optional web and inference layers. Adaptive multi-question requests measure available memory and tokenizer context/question lengths, then ask the controller to admit or reject full-context prefill and choose a supported ratio/backend. The selected route calls the upstream KVPress pipeline and shares one context cache across the supplied question batch. If KVPress is missing and full cache is selected, the Transformers fallback answers each question independently and reports repeated prefilling. Cache tensors are scoped to the KVPress call. Scratch and RestoreKV overhead reserves are analytical, so they must be calibrated against actual device measurements before performance claims.

Context records are owned by an `owner` string and stored in process memory. They are not KV tensors, are not durable, and are not safe for multi-user production. The optional Transformers engine uses the model's native cache and is the full-cache baseline only.
