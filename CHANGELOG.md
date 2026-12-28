# Changelog

Notable changes of OpenSceneFlow and the public scene flow leaderboard, newest first.

## 2026-12-28

One entry for [#47](https://github.com/KTH-RPL/OpenSceneFlow/pull/47). After you pull, create the environment again and compile the CUDA extensions, see [README](README.md#environment-setup).

- **Method**: Two optimization-based methods, [EulerFlow](https://arxiv.org/abs/2410.02031) (ICLR 2025, about 20x faster than the original) and our re-implementation of [Floxels](https://arxiv.org/abs/2503.04718) (CVPR 2025): `python eval.py model=eulerflow` or `model=floxels`, see [reproduce details](assets/docs/reproduce.md).
- **Environment**: Python 3.10 + torch 2.6.0 + CUDA 11.8, Docker image `zhangkin/opensf:full-v2` (`full` keeps the earlier one). All our CUDA extensions are one package: `pip install --no-build-isolation --no-deps ./assets/cuda`.
- **Runtime**: `eval.py` and `save.py` run every model through `src/runner.py`, `procs_per_gpu` starts several processes on one GPU.
- **Data**: Labels and saved flows go to `{data_dir}/layers/`, not into the dataset `.h5` files. Older files still work, `tools/h5_split_layers.py` moves them out.
- **Data**: Waymo is extracted from v2.0.1 (`extract_waymo_v2.py`), the numbers are not directly comparable with v1.4, see [dataprocess](dataprocess/README.md#waymo-dataset).
- **Fix**: MAN TruckScenes: the DufoMap rays of `process.py` started at a wrong origin, and the points have their origin at the lidar height now. Extract the data and make the labels again.
- **Fix**: AV2 and Waymo flow: the boxes of moving objects were expanded too much. About 2 % of the moving points of AV2 val change, less than 0.1 % on Waymo.

## 2026-11-05

- **Leaderboard**: The leaderboard v3 has moved to [sceneflow.kth-rpl.se](https://sceneflow.kth-rpl.se/leaderboard). The old domain `sceneflow.argoverse.org` can no longer upload zip files, and single-request `curl` uploads are not supported anymore. Please submit with `sceneflow_submit.sh`, see [README](README.md#submit-result-to-public-leaderboard).
- **Speed**: The decoders `SparseGRUHead` (DeltaFlow) and `Point_head` (DeltaFlow default & Flow4D) now gather the point voxel features directly from the sparse tensor instead of `.dense()`. Same results with the released checkpoints. On an RTX 3090: DeltaFlow inference 34 → 26 ms, training peak memory 4.4 → 1.2 GB (batch size 2); Flow4D inference 42 → 35 ms, training peak memory 7.6 → 5.1 GB.
- **Runtime**: New option `timer_sync` (default `False`) for train/eval/save. With `timer_sync=True`, the timers synchronize CUDA at every start and stop, so the timetable reports the real GPU runtime of each part; it also prints the timetable at the end of every training epoch.

## 2026-04-10

- **Leaderboard**: We've updated the leaderboard to [version 3](https://sceneflow.kth-rpl.se/leaderboard) with more datasets and longer range. You can specify the `leaderboard_version` in the config to select which version you want to submit and report the item you want in the paper.

## 2024-09-11

- **Leaderboard**: The leaderboard results in DeFlow & SeFlow main papers are [version 1](https://eval.ai/web/challenges/challenge-page/2010/evaluation), as [version 2](https://eval.ai/web/challenges/challenge-page/2210/overview) was updated after DeFlow & SeFlow.
