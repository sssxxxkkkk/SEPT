# Third-party source and attribution

This repository builds on the original [ETAP project](https://github.com/tub-rip/ETAP) and retains its author attribution and root [CC BY-NC 4.0 license](LICENSE). SEPT is a renamed extension of the event-based tracking model in this release; this rename does not imply authorship of the original ETAP work.

- [Kubric](https://github.com/google-research/kubric): retained source under [data_pipeline/kubric](data_pipeline/kubric), including the EventKubric worker and locally modified rendering support. Its [Apache-2.0 license](data_pipeline/kubric/LICENSE) applies to that component.
- [Vid2E](https://github.com/uzh-rpg/rpg_vid2e): retained frame-interpolation and CUDA ESIM source under [data_pipeline/rpg_vid2e](data_pipeline/rpg_vid2e). Its [GPL-3.0 license](data_pipeline/rpg_vid2e/LICENSE) applies to that component. Pretrained FILM weights and compiled binaries are not distributed in this code repository.
- [CoTracker](https://github.com/facebookresearch/co-tracker): adapted model blocks retain their source copyright headers in [src/model/etap/core/cotracker](src/model/etap/core/cotracker).

For research attribution, see the citations in the main [README](README.md) and the retained third-party source files. Dataset assets, model checkpoints, and other externally obtained files may carry separate terms from their providers.
