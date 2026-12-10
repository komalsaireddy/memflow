# Research report

## Objective

Study adaptive KV-cache budgeting for repeated questions over shared context, with RestoreKV as a learned restoration extension to query-agnostic KV eviction. MemFlow's proposed contribution is an admission and routing controller that accounts for the *construction peak*, longest query, generated tokens, and concurrent work before selecting a supported backend and cache budget. This is a scoped systems contribution; novelty against adaptive compression research still requires a literature review.

## Work completed

Implemented cache sizing, CPU/CUDA/MPS device selection for the Transformers baseline, host discovery, prefill-safe adaptive routing for multi-question requests, a small observation-trained linear regressor with MAE/RMSE helpers, and a clearly separate fabric simulator. The controller selects before construction. Compression calls remain upstream KVPress rather than reimplementations of KVzip or RestoreKV.

## Evidence and limitations

Upstream RestoreKV code/docs and KVzip docs were consulted. Local package and hardware inspection found no inference framework and no CUDA GPU. Consequently no model was loaded, no adapter was tested, the adaptive HTTP path was not exercised end-to-end, no quality score or performance measurement exists, and this report makes no numerical performance claim. The adaptive scratch and restoration reserves remain analytical heuristics.

## Research plan

On supported NVIDIA hardware, pin upstream revisions and model/adapter asset hashes, compare identical prompts and generation settings at equal cache budgets, validate cache tensor positions/masks and adapter disablement, then measure memory/latency and multi-query quality. Publish raw results with environment metadata and limitations.
