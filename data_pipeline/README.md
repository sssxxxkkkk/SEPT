# EventKubric data generation

This directory retains the ETAP EventKubric pipeline and the Kubric and Vid2E source components it actually calls. The former nested-Git pointers are not used. Kubric renders 96-frame scenes, the annotator samples point trajectories, and Vid2E interpolates frames and simulates events. Run commands from the repository root.

## External dependencies

1. Install the main [repository dependencies](../README.md#installation), a CUDA-compatible PyTorch, and the dependencies required by the retained Kubric source. The rendering worker uses Blender 2.93 and imports `bpy`, Kubric, and PyBullet. The annotator additionally uses TensorFlow, TensorFlow Datasets, TensorFlow Graphics, and Mediapy.
2. Install Kubric from the retained source or use an equivalent environment with this modified renderer available. `data_pipeline/kubric/setup.py` and the Dockerfiles are provided. Set `KUBRIC_ASSET_CACHE_DIR` to a writable directory; it defaults to `~/.cache/kubric-assets`. The worker reads the included KuBasic, GSO, and HDRI manifests and downloads assets as needed.
3. Build the retained Vid2E CUDA ESIM extension from `data_pipeline/rpg_vid2e/esim_torch/` using its `setup.py` and a CUDA toolkit compatible with your PyTorch build. The converter imports `esim_torch` and the retained `rpg_vid2e` source; neither prebuilt extension binaries nor build outputs are distributed here.
4. Download the FILM pretrained archive referenced by the [official Vid2E instructions](https://github.com/uzh-rpg/rpg_vid2e/blob/master/README.md) and unpack it so that `data_pipeline/rpg_vid2e/pretrained_models/film_net/Style/saved_model/` exists. The upstream instructions list `https://rpg.ifi.uzh.ch/data/VID2E/pretrained_models.zip`; availability can vary. The roughly 0.9 GB archive and extracted model files are not tracked in this repository. If that upstream URL is unavailable, obtain the FILM archive from the Vid2E maintainers or a release mirror before running conversion.

A typical source installation after selecting a compatible CUDA/PyTorch environment is:

~~~bash
python -m pip install -e data_pipeline/kubric
python -m pip install -e data_pipeline/rpg_vid2e/esim_torch
~~~

Blender must be installed separately, and the retained Kubric/Vid2E dependency files may require versions matched to your system. The full render/conversion pipeline was not executed without those external assets.

The Kubric source has its own Apache-2.0 license; the retained Vid2E source has its own GPL-3.0 license. Preserve both license files and attribution when redistributing these components.

## Generate a small dataset

From the repository root, set an accessible Blender executable and choose the output sample interval. `--end_index` is exclusive. Rendering and conversion require their external dependencies and assets; the commands below are examples, not a CPU-only smoke test.

~~~bash
export KUBRIC_ASSET_CACHE_DIR=/path/to/writable/kubric-assets
python data_pipeline/sample_parallel.py --output_dir data/event_kubric/train --start_index 0 --end_index 10 --blender /path/to/blender --gpu_ids 0 --num_workers 1 --jobs_per_gpu 1 --use_gpu --panning
python data_pipeline/annotate.py --dataset_path data/event_kubric/train --start_index 0 --end_index 10 --resolution 512 --num_frames 96 --tracks_to_sample 2048
python data_pipeline/convert.py --dataset_path data/event_kubric/train --start_index 0 --end_index 10 --frame_rate 48 --num_frames 96 --ct_lower 0.16 --ct_upper 0.34 --ref_period 0
python scripts/prepare_event_representations.py --dataset event_kubric --config config/exe/prepare_event_representations/event_kubric.yaml
~~~

For higher throughput, use multiple GPU IDs (for example `--gpu_ids 0,1,2,3 --jobs_per_gpu 2 --num_workers 8`). Optional `--adaptive_sampling` and `--ram_scratch_root /dev/shm/kubric_ram_scratch` tune rendering. `--reference_index` compares outputs with an existing completed sample, so omit it on a fresh dataset. Omit `--use_gpu` for CPU rendering. Add `--debug` to the conversion command to retain subprocess output while diagnosing failures.

The sample contains `raw/` rendered frames, `annotations.npy` tracks, `events/` event files, and `event_representations/event_stack_v1.h5` for training. For a downloaded EventKubric test set under `data/event_kubric/test`, use `config/exe/prepare_event_representations/event_kubric_test.yaml` instead.

To inspect annotations, use `python data_pipeline/visualize_annotate.py --sample_dir data/event_kubric/train/00000000 --view_mode side_by_side`. Optional packaging can preserve source files:

~~~bash
python data_pipeline/convert_dataset_hdf5.py data/event_kubric/train --keep-source -j 1 -s 1 -c 4 -v
~~~

The parallel renderer supports resume and uses a staging directory so incomplete samples are not promoted. See `python data_pipeline/sample_parallel.py --help` for GPU, reference-sample, scratch-RAM, and worker settings. Use `data_pipeline/sample.py` only for simple sequential rendering. Both launchers locate their worker relative to their own source files, so they can be invoked from the repository root.
