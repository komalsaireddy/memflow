# Adaptive Memory Controller

Policies are `quality`, `performance`, `memory-saving`, and `adaptive`. Admission first checks full prefill feasibility. Then it checks the full cache plus generated-token budget against the per-request safe reservation and returns a supported ratio candidate. Adaptive mode responds to memory pressure and historical latency input. The restore flag is only a capability-aware decision hint; it does not call a restoration backend.

There are no trained policy weights. The current heuristic is deterministic and explainable. Quality and performance modes currently use the same ratio ordering because measured quality/latency curves are not yet available. Quality constraints, queue scheduler, CPU offload, and calibrated workload history remain follow-up work.
