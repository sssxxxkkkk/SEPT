# M3ED 静态环境点跟踪

目标是跟踪相对世界静止的环境点：相机运动时，点在图像中产生位移。建筑、路面、树干等都可以选；行人、行驶车辆等独立运动物体上的点应删除。轨迹由实测深度和相机位姿真值直接投影，不使用 LK 或其他光流核验。自动结果需要人工审核，可以手动改点和可见性。

当前配置为每个完整序列选一个两秒窗口，25 Hz，**间隔 40 ms，含首尾共 51 帧**。旧版两秒和三秒标注保存在独立目录。每幅图最多 **128 点**，自动生成、手动新增、保存和导出均执行这个限制。本地深度与位姿约 10 Hz；查询时刻的旋转按 SO(3) 插值，相机中心线性插值，因此 25 Hz 轨迹不是独立的高频实测值。

## 选择窗口与显示

默认跳过持续运动开始后的前五秒，且窗口起点不早于记录的 15% 位置。每 0.5 秒寻找一个候选，要求：

- 平移速度至少 0.20 m/s 或角速度至少 5°/s，连续至少五个源位姿间隔；窗口中至少 70% 的时间满足运动阈值。
- 输出分辨率 640×360 下，深度支持点的中位投影位移在 0.3 秒内至少四像素，在整个窗口至少二十像素。
- 速度变异系数不超过 0.70、最大角速度不超过 30°/s；用候选窗口的实际固定事件数累积时长估算图像运动，阈值为 12 像素，不再假设 20 ms 固定曝光。
- 至少 64 个有效深度运动探针。探针可以出画，不要求整条轨迹始终在画面内。

不满足条件则跳过并记录原因。平移速度用相机中心 −Rᵀt 计算。当前使用 `m3ed_tracking_starts_s` 保留已有序列起点，仅把 city_hall、fast_flight_2、high_beams 分别改为 190、118、54 秒；fast_flight_1 仍为 35.131342 秒。显式起点绕过自动运动筛选，只检查时间与几何覆盖；四条序列使用各自的静态区域和事件支持阈值来限制候选点，仍需人工检查。`m3ed_motion_min_starts_s` 仅对未显式指定的序列生效。

审核 PNG 和模型事件栈均取当前时间戳之前固定的 **400,000 个事件**；相邻标注帧仍是 40 ms，不代表每张图仅累积 40 ms。每张 PNG 将这些事件累积为单色灰度帧；正负极性都参与计数，灰度表示事件数量。网页上方逐帧显示帧号、时间戳、累计起止时刻及实际时长（毫秒和秒）。候选点在 4×8 网格内分别检测角点，优先考虑实测深度、后续帧事件支持与在画面内的持续时间；每格至多四点，不为凑满 128 点加入弱点。独立运动物体仍需人工剔除。新目录将这些数值写在 `metadata.json`；旧目录保持不变。设置见 [m3ed_tracking.yaml](../config/exe/prepare_event_representations/m3ed_tracking.yaml)。

推理视频的背景直接读取模型的固定事件数量事件栈，不再读取审核用的 `frames/*.png`。重叠事件栈的第 0 通道包含全部历史；不重叠的事件栈先将通道相加，再显示有符号事件计数（正极性亮、负极性暗、零值灰）。新版两秒事件表示每帧取之前 **400,000 个事件**，覆盖的实际时间随事件率变化。播放和轨迹仍按 GT 的时间戳对齐；在线推理配置现在指向 `tracking_annotations_static_2s_v2` 与 `event_stack_static_2s_v2`；若更改窗口或事件配置，两份模型配置必须同步更新。

## 深度、位姿和相机

这里的左相机是 **prophesee/left 左事件相机**。深度图不是 OVC 灰度相机深度，也不把 OVC 像素直接用作事件坐标。几何定义已按 [M3ED 文件说明](https://m3ed.io/data_overview/datafiles/) 和 [官方深度生成程序](https://github.com/daniilidis-group/m3ed/blob/main/build_system/lidar_depth/fasterlio_gt.py) 核对：

- depth/prophesee/left 是原始畸变左事件相机像素对应的 **Z 深度，单位米**，不是射线长度。先用原始内参和畸变模型反投影，再投影到去畸变输出平面。
- Cn_T_C0 将初始左相机坐标变到当前左相机坐标；时刻 a 到 b 的变换是 T_b @ inverse(T_a)。初始查询点反投影到参考坐标后，在每个时刻投影同一个固定世界点。
- T_to_prophesee_left 将侧相机坐标变到左事件相机坐标；右相机使用 inverse(T_left_from_right) @ T_left_current_from_reference。
- 相机与雷达位姿满足 T_camera = T_left_from_lidar @ T_lidar @ inverse(T_left_from_lidar)。源文件提供这条链时会检查一致性；深度和位姿的时间戳、相机位姿也须一致。

最近深度时刻与查询时刻不同会用位姿补偿，默认最大时间差 150 ms。首帧角点必须有深度支持；默认邻域半径一像素，深度跨度超过 0.20 m + 5% 中位深度时拒绝取值，减少借用其他表面深度的错误。

可运行 `python scripts/check_m3ed_geometry.py` 复查位姿链、深度时间同步、畸变投影闭环和跨帧深度残差。结果写入 output/m3ed_geometry_audit/geometry_report.json。稀疏深度的跨帧残差用于几何诊断，不用于自动判断画面内的表面遮挡。

## 出画和遮挡

首帧查询点必须可见。以后点出画时保留 ID 和整条轨迹，标记 occluded=true、visibility=false；重新入画后自动恢复可见。相机前方的出画点保留真实投影坐标，不裁剪到边界；相机后方无有效二维投影，JSON 使用 null、HDF5 使用 NaN，valid=false。

画面内的点默认可见，不自动用稀疏深度判断物体间遮挡。审核时可按 O 标记不可见；该帧同样需要确认。valid 只表示有限的二维投影存在，不能当作可见性。评测位置误差应按 visibility 选择可见样本，并对无效坐标先做掩码。

## 生成和审核

在仓库根目录运行：

```bash
python scripts/create_m3ed_track_gt.py prepare
python scripts/create_m3ed_track_gt.py serve --port 8765
```

打开 http://127.0.0.1:8765 。远程可用 SSH 转发：`ssh -L 8765:127.0.0.1:8765 user@server`。

1. 播放、逐帧查看；删除独立运动物体上的点，勾选保留点“相对世界静止”。
2. 点击或拖动修正选中点。可以从当前可见点重新用深度/位姿生成后续轨迹；已确认的位置和不可见状态保留。没有实测深度时手动标注。
3. R 确认当前帧位置及不可见状态，U 寻找未确认帧，左右键切帧，O 切换选中点遮挡，空格按实际时间播放。出画点不需要删除。
4. 全部保留点及逐帧状态确认后，点击“检查并导出真值”。也可运行 `python scripts/create_m3ed_track_gt.py finalize` 批量导出已完成的审核。

草稿自动保存。未审核候选不会被自动当作人工真值。没有可靠静态点时删除全部轨迹并勾选对应选项，该窗口会排除。
若已逐序列整体检查并接受所有候选，也可运行 `python scripts/create_m3ed_track_gt.py confirm --config config/exe/prepare_event_representations/m3ed_tracking.yaml --note "已检查并接受静态环境点及可见性"` 批量确认并导出；必须提供描述人工检查的 `--note`。`confirm` 不会自动修正错误轨迹，执行后无需再运行 `finalize`。

## 文件与模型输入

新结果在每个序列的 **tracking_annotations_static_2s_v2/left/**，旧两秒、三秒目录和人工草稿保留。旧动态任务元数据不能直接作为静态任务真值导出。必须有同名 data、depth_gt、pose_gt 文件，缺失或不一致的序列跳过；未指定起点的序列若找不到合格运动片段也会跳过，不会借用其他文件名的数据。

| 文件 | 内容 |
| --- | --- |
| metadata.json | 时间戳、内参、几何源指纹、运动指标、任务及可见性定义 |
| annotations.json | 候选及人工草稿，逐帧 points、occluded、reviewed，逐轨迹 static_confirmed |
| frames/ | 51 张固定事件数量的单色灰度累积图，仅供标注审核，不作为推理视频背景 |
| preview_metadata.json | 仅旧版目录升级时生成；保存每帧历史起点与持续时间，保留旧窗口 ID |
| tracks_gt.h5 | 人工审核后导出 trajectory [T,N,2]、valid、in_frame、visibility、occluded [T,N]，query_points [N,3] 为 [0,x,y]，以及时间、ID、内参 |
| tracks.gt.txt | 兼容四列 [id, 绝对秒, x, y]，无效投影坐标为 NaN |
| tracks.visibility.txt | 与四列轨迹逐行对应 [id, 绝对秒, visibility, valid] |

HDF5 属性 static_only=true、visibility_is_placeholder=false；visibility 来源是视野判断与人工标记，画内自动表面遮挡检查为 false。修改草稿会撤销旧导出。`--force` 只能重建没有人工修改的包。

审核并导出后运行：

```bash
python scripts/prepare_event_representations.py \
  --dataset m3ed \
  --config config/exe/prepare_event_representations/m3ed_tracking.yaml
```

static_tracking 分支使用相同的 51 个时间戳、相机映射和记录的事件数量，包含有不可见点的帧；输出 event_representations/event_stack_static_2s_v2.h5。生成前检查审核状态、真值哈希、几何文件指纹和相机配置，拒绝过期真值。原 m3ed.yaml 的微调路径保留。

验证命令：`python -m pytest -q tests/test_m3ed_tracking.py`。覆盖出画/重入、相机后方无效投影、人工遮挡、锚点保护、几何链、选窗、128 点上限、HTTP 导出及事件输入时间对齐；合成标签仅写入测试临时目录。

## ETAP 与 SEPT 在线评测

数据根目录默认是 `data/m3ed`。每个序列须有已确认的静态环境点标注、同名 data/depth_gt/pose_gt 文件，以及对应的事件栈。候选须人工审核；`finalize` 只导出已经确认的标注，不会自动确认。若不在网页逐帧确认，可在人工整体核对后用 `create_m3ed_track_gt.py confirm --note ...` 批量确认。

~~~bash
python scripts/prepare_m3ed_tracking_data.py --stage prepare --config config/exe/prepare_event_representations/m3ed_tracking.yaml
python scripts/create_m3ed_track_gt.py serve --port 8765 --config config/exe/prepare_event_representations/m3ed_tracking.yaml
python scripts/prepare_m3ed_tracking_data.py --stage finalize --config config/exe/prepare_event_representations/m3ed_tracking.yaml
python scripts/prepare_m3ed_tracking_data.py --stage events --config config/exe/prepare_event_representations/m3ed_tracking.yaml
python scripts/inference_online.py --config config/exe/inference_online/m3ed_etap.yaml --device cuda:0
python scripts/inference_online.py --config config/exe/inference_online/m3ed_sept.yaml --device cuda:0
~~~

`--skip-video` saves predictions/metrics without videos; `--video-only` redraws videos from saved predictions without loading a checkpoint. `--max-sequences 1` limits a trial run. Change `data.data_root`, `data.tracking_directory`, and `data.preprocessed_name` in both model configs together when changing source data. This 2-second profile has 51 timestamps at 25 Hz and 400,000 causal events per frame; actual event accumulation duration varies with event rate. It must not be confused with the 40 ms interval between evaluation timestamps.

Model outputs are under `output/inference_etap/m3ed/` and `output/inference_sept/m3ed/`. Each contains `predictions/`, `sequence_metrics.csv`, `summary.json` and optionally `videos/`. Predicted and GT coordinates are reported in the native 640 by 360 coordinate system. Model input may be rescaled to 512 by 512; the evaluation maps predictions back to native pixels.

## Feature age metrics

FA and EFA average native-pixel thresholds from 1 through 31, with a separate 5-pixel result. For each point, measure the first continuous GT-visible interval beginning at the query frame. The first disappearance, occlusion, or move behind the camera ends that interval. A later re-entry does not reset feature age. Query frames and points with no post-query visible sample are excluded from position-age scoring. At each threshold, the first post-query error strictly greater than the threshold ends the predicted lifetime at the previous correct timestamp; non-finite predictions fail as well. The score is the predicted lifetime divided by that GT-visible interval's duration, using timestamps rather than frame counts.

FA averages positive lifetimes; EFA averages all valid lifetimes, including immediate failures as zero. The two metrics do not use predicted visibility to truncate tracks. `feature_age_thresholds.csv` reports per-threshold values; `fa_at_fa_threshold` and `efa_at_fa_threshold` report the separate 5-pixel values. Sequence averages weight each valid sequence equally. The local reviewed-window protocol should not be presented as a published EC/EDS result.

To recompute FA/EFA from existing matching predictions without running inference again:

~~~bash
python scripts/benchmark_m3ed_tracking.py --config config/exe/inference_online/m3ed_etap.yaml --sync-inference-results
python scripts/benchmark_m3ed_tracking.py --config config/exe/inference_online/m3ed_sept.yaml --sync-inference-results
~~~

The benchmark checks the window ID, annotation hash, track IDs, and timestamps before synchronizing saved reports. EPE and TAP-Vid AJ/OA remain separate metrics; FA/EFA use position and the reviewed GT visibility interval.

## SEPT weak-geometry fine-tuning

This is separate from the reviewed static-point evaluation profile. Preprocess `data/m3ed` with `m3ed.yaml`, then start from an inference or training SEPT checkpoint. The fine-tuning script writes full resume-capable checkpoints with `model_name: SEPT`.

~~~bash
python scripts/prepare_event_representations.py --dataset m3ed --config config/exe/prepare_event_representations/m3ed.yaml
torchrun --standalone --nproc_per_node=1 scripts/finetune_real_geometry_ddp.py --real_root data/m3ed --pretrained weights/checkpoint_sept.pt --output_dir outputs/sept_m3ed --use-event-weighting --use-marginalized-prior
~~~
