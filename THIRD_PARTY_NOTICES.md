# Third-party notices

MemFlow does not vendor or modify upstream research source code in this checkout.

- **RestoreKV**: https://github.com/cvsp-lab/RestoreKV — upstream repository is MIT. Authors Changwoo Baek, Seungjun Shin, Kyeongbo Kong. Consult upstream LICENSE and preserve notices if integrating source. Research data and model/adapters have separate terms; upstream states training mixtures are research/non-commercial and notes LongAlpaca-derived data under CC BY-NC 4.0.
- **KVzip**: https://github.com/snu-mllab/KVzip — upstream repository is MIT, copyright SNU MLLab. Preserve its license and copyright if code is integrated.
- **NVIDIA KVPress**: https://github.com/NVIDIA/kvpress — Apache-2.0. Optional dependency `kvpress==0.5.5`, release commit `a13a1da`. No upstream source is vendored; preserve its license and notices if distributing a combined product.
- **Model weights / RestoreKV adapters**: not redistributed. Verify each model and adapter's Hugging Face terms and access requirements before use.

RestoreKV and KVzip sources are not vendored or imported directly; their algorithms are reached through KVPress. The standalone RestoreKV repository and model/adapters remain external assets with separate licenses. Pin and record model and adapter revisions/checksums for each experiment.
