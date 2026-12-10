# Research report

## Objective

Study adaptive KV-cache budgeting, with RestoreKV as a learned restoration extension to query-agnostic KV eviction. MemFlow's independent contribution is an admission controller that accounts for the *construction peak* as well as the compressed steady-state cache.

## Work completed

Implemented cache sizing, host discovery, transparent deterministic budgeting, a small observation-trained linear regressor with MAE/RMSE helpers, and a clearly separate fabric simulator. The controller cannot expand an already evicted cache; it selects before construction. These are application components, not reproduction of KVzip or RestoreKV.

## Evidence and limitations

Upstream RestoreKV code/docs and KVzip docs were consulted. Local package and hardware inspection found no inference framework and no CUDA GPU. Consequently no model was loaded, no adapter was tested, no quality score or performance measurement exists, and this report makes no numerical performance claim.

## Research plan

On supported NVIDIA hardware, pin upstream revisions and model/adapter asset hashes, compare identical prompts and generation settings at equal cache budgets, validate cache tensor positions/masks and adapter disablement, then measure memory/latency and multi-query quality. Publish raw results with environment metadata and limitations.
