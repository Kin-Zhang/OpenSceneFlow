# AGENTS.md

Notes for coding agents (Codex, Claude Code, Cursor, ...) working on OpenSceneFlow.
How to run the code is in [README.md](README.md), how to add a method in [CONTRIBUTING.md](CONTRIBUTING.md). This file has what is easy to miss.

## Environment

- Python 3.10 + torch 2.6.0 + CUDA 11.8, from `environment.yaml` (conda) or `requirements.txt` (pip), see [assets/README.md](assets/README.md). The pip packages of the two files are the same: change both together.
- Our CUDA extensions are one package, `opensf-cuda`: `pip install --no-build-isolation --no-deps ./assets/cuda`. Run it again after a change of a `.cpp` / `.cu` file there.
- The converters in `dataprocess/` run in their own env `sftool` (`envsftool.yaml`, CPU only), everything else, also `process.py`, in `opensf`.
- Some methods need one more package (FastGeodis, pytorch3d, ...). `src/models/__init__.py` imports them in `try`, so a missing one is only a warning.
- Packages in `~/.local` or in `PYTHONPATH` (ROS sets it) are imported before the ones of the env: run with `PYTHONNOUSERSITE=1` and an empty `PYTHONPATH`.

## Where things are

| | |
|---|---|
| `train.py` | trains a feed-forward model: Lightning module in `src/trainer.py`, config `conf/config.yaml` |
| `eval.py`, `save.py` | run any model on a folder through `src/runner.py`, on all GPUs (`procs_per_gpu` processes on each). `eval.py`: val metrics, or the zip of the test set. `save.py`: writes the flow for visualization. Configs `conf/eval.yaml`, `conf/save.yaml` |
| `process.py` | self-supervised labels for the SeFlow-style losses |
| `src/dataset.py` | `HDF5Dataset`: the frames around `pc0` of every scene |
| `src/models/` | one file per method, `basic/` has the layers that several methods use |
| `src/lossfuncs/` | supervised and self-supervised losses |
| `src/autolabel.py` | dynamic cluster labels from the layers of `process.py`, used in training |
| `src/postprocess.py`, `src/utils/` | flow of all points, metrics, visualization helpers |
| `conf/model/<name>.yaml` | settings of one method, chosen with `model=<name>` |
| `dataprocess/` | converts a dataset (AV2, Waymo, nuScenes, ...) to our h5 format |
| `assets/cuda/` | our CUDA extensions, a new one is a folder there and its name in `EXTENSIONS` of `setup.py` |
| `assets/slurm/` | example scripts for a cluster: data processing, labels, training |
| `tools/` | visualization and h5 helpers, see [tools/README.md](tools/README.md) |

The configs are Hydra: change a key on the command line with `key=value`, add a key that is not in the yaml with `+key=value`.

## Data

- One `.h5` file per scene with one group per timestamp. `index_total.pkl` lists all frames, `index_eval.pkl` the evaluated ones, `index_flow.pkl` the ones with ground truth flow (nuScenes and TruckScenes have it only on some frames).
- The converters in `dataprocess/` save the points with the origin at the lidar height, so the ground is at about z = -2 m. Keep this for a new dataset: the z range of `point_cloud_range` is chosen for it.
- Whatever is computed from the data goes to `{data_dir}/layers/`, never into the dataset `.h5` files: the labels of `process.py` to `layers/ssl_labels/`, the flow of `save.py` (or `eval.py save_res=True`) to `layers/pred/<res_name>/`. `tools/h5_split_layers.py` moves them out of files made by older versions.
- Frames in a batch: `pc0` is the frame whose flow we estimate, `pc1` the next one, `pch1`, `pch2`, ... the frames before `pc0`, `pc2`, ... the frames after `pc1`. `num_frames` and `future_frames` set which ones are read, see `HDF5Dataset` in `src/dataset.py`.

## Writing a method

- One method is one file in `src/models/` that reads from top to bottom: no deep class hierarchy, no generic framework around it. Code moves to `src/models/basic/` only when several methods use it.
- `forward(batch)` gets the points without ground and returns a dict whose `flow` has one tensor per sample: the flow without the ego motion. The runner adds the ego motion and the ground points back (`src/postprocess.py`). The trainer also needs `pose_flow` and `pc0_valid_point_idxes` (the points a voxel model kept), see the return dict of `src/models/deflow.py`.
- An optimization-based method has `iter_only: True` in its yaml and no checkpoint. One that fits a whole scene at once has a `fit_scene` method, see `src/models/eulerflow.py`.
- Where a re-implementation differs from its paper or the original code, write it in [assets/docs/reproduce.md](assets/docs/reproduce.md).

## Checking a change

- The demo data of the README (one scene in `train` and one in `val`) shows that the code runs, e.g. `python eval.py checkpoint=<ckpt> dataset_path=<demo> data_mode=val` or `python train.py train_data=<demo>/train val_data=<demo>/val epochs=1`.
- One scene does not show that a method got better. Compare the old and the new code on more scenes (e.g. a part of AV2 val).
- A refactor should give the same metrics as before. Some optimization-based methods vary a little from run to run: run the old code twice to see how much.

## Commits and docs

- Titles like `feat(model): ...`, `fix(runner): ...`, `refactor(...): ...`, `docs(readme): ...`. One commit for one set of related changes, with the docs it needs.
- `CHANGELOG.md` only gets big changes (a new method, data format or environment): one short entry per pull request, the details go to the pull request.
- The results of a method go to `assets/docs/reproduce.md`, not into the README.
