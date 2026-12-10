# Adaptive Memory Controller

Policies are `quality`, `performance`, `memory-saving`, and `adaptive`. The multi-question API's adaptive mode reads available device memory, tokenizes the context and longest question, accounts for generated tokens and concurrent scheduler reservations, then checks full-context prefill feasibility before selecting a cache backend and supported retention ratio. It applies that decision to the KVPress request. Scratch and restore-pass reserves remain analytical estimates; historical latency and quality curves are not yet calibrated, so this is a memory-aware heuristic rather than a learned optimal policy.

There are no trained policy weights. The current heuristic is deterministic and explainable. Quality and performance modes currently use the same ratio ordering because measured quality/latency curves are not yet available. Quality constraints, queue scheduler, CPU offload, and calibrated workload history remain follow-up work.
