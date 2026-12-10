# Memory management

For uniform decoder layers, logical KV bytes are `2 × layers × KV heads × head dimension × tokens × batch × bytes per element`. GQA/MQA reduce KV heads; using query-head count would overestimate their cache. `config_from_hf` reads `num_key_value_heads`, falling back to attention heads only when the config omits it. Nonuniform or sliding-window models need architecture-specific accounting.

The controller treats `available_bytes` as the total capacity available for this workload before accounting for model weights. It counts model weights once, then reserves scratch/activation space, optional restore overhead, a safety margin, concurrent request caches, and expected output tokens. Query-agnostic compression still needs the original full context during scoring/prefill, so admission is rejected/queued if that peak does not fit even when a final compressed cache could fit.

Estimated cache bytes are logical tensor size. Inspection reports backing tensor storage bytes only when the tensor library exposes them; that value can include storage shared by tensor views and does not equal allocator-reserved GPU memory. CUDA allocated/reserved memory and Apple unified memory are not automatically inferred by the analytical formula.
