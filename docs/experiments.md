# R55 双手 Diffusion Policy

训练代码在 `wzz_dp/`。训练容器使用单张 RTX 5090，发布版和上游源码只读挂载，缓存、权重和结果写入 `$UMI_RUNS`。在仓库根目录运行以下命令，先按 [环境配置](setup.md) 设置训练镜像。

```bash
source scripts/runtime.sh
bash scripts/dp.sh setup
bash scripts/dp.sh prepare pick_and_place
bash scripts/dp.sh train --task pick_and_place --output "$UMI_RUNS/pick_and_place_champion_retrain"
```

同一入口支持 `pick_and_place`、`paper_rubbing`、`screw_turning`、`bottle_opening`。每个任务读取自己的 v2 session 划分和训练集统计。四个任务的默认训练步数和 batch size 在 `tasks.json`。首次准备需要原始 MCAP、v1 审计和 v2 发布数据。缓存可复用。`setup` 使用服务器已有基础镜像和本地 wheels 恢复运行环境。

当前 `pick_and_place` 默认使用关节与指尖 ADC 联合增量版。batch 为 12，策略和视觉峰值学习率分别为 4e-4 和 1e-5，关节权重为 1，扩散去噪目标为 x₀。学习率按 40k 步规划，默认从头训练在 30k 停止。显式指定 `--steps` 会使用自定义步数计划。

### 数据与模型

`python -m wzz_dp.run train --action-target` 选择关节和 ADC 的训练表示。`pick_and_place` 的默认值为 `joint_adc_delta`，其余任务为 `absolute`。无论使用哪种模式，左右手的未来位姿都相对于各自当前手腕的坐标系。设当前世界位姿为 `(R₀, p₀)`，未来位姿为 `(Rₖ, pₖ)`，平移标签为 `R₀ᵀ(pₖ − p₀)`，旋转标签为 `R₀ᵀRₖ` 的前两列。16 步共用同一当前位姿。推理输出相对腕姿、绝对关节角和绝对 ADC。

- 观察时间为 `t−0.1 s, t`。每个时刻的两路 RGB 按左、右排列。按 MCAP 的包偏移匹配解码帧，等比缩放至高 224，训练时每个视角对两个时刻施加同一随机裁剪，评估时使用中心方形裁剪。两视角共享 OpenAI CLIP ViT-B/32 预训练视觉编码器。
- 每时刻状态按 `[左手 pose9+q2, 右手 pose9+q2, 左手坐标系中的右手 pose9]` 排列。四个指尖按 `[左0,左1,右0,右1]` 排列，各取截至锚点的 32 个约 120 Hz 原始 ADC。每侧的 32 个读数来自连续、有效的传感器时间段。板卡、零点、计数器和工作段边界会截断历史。未来数据只参与标签。
- 条件编码器使用同一个五层单通道时间卷积为每指编码，最末时间位置覆盖完整 32 点。四个视觉 token 和四个触觉 token 各带可学习的位置标识，经自注意力融合，再拼接两帧本体状态。扩散网络直接导入服务器 UMI-FT 的 ConditionalUnet1D，使用 50 步余弦 DDIM 噪声调度、16 步采样和 EMA。
- 输出为 `[16,26]`，对应 `t+0.1 … t+1.6 s`。每步依次为左右手各 13 维，包含相对锚点追踪刚体的平移（米）、旋转矩阵前两列、两个未来绝对编码器角（度）、两个未来测量 ADC（counts）。关节沿用采集零位和方向，ADC 保留板卡读数单位。
- 各任务的平移、角度和 ADC 使用训练窗口按通道拟合的 min/max 中点与半幅归一化，6D 旋转保持原尺度。数据和训练代码的接口版本、上游 commit、预训练权重指纹、归一化参数都随 checkpoint 保存。

### 续训、评估和预测

`pick_and_place` 的 `predict` 和 `evaluate` 在省略 `--checkpoint` 时加载训练种子 42 的 30k EMA。权重存放在项目的 `checkpoints/pick_and_place/`。显式传入检查点时按该文件记录的动作表示加载。[Hugging Face 任务权重](https://huggingface.co/wangzizhuo/UMI_Policy/blob/main/checkpoints/pick_and_place/pick_and_place_joint_adc_delta_ema_30k_seed42.pt)

以下命令使用仅含观测的输入文件进行推理。

```bash
bash scripts/dp.sh predict --task pick_and_place --observation "$UMI_RUNS/observation.npz" --output "$UMI_RUNS/pick_and_place_prediction"
```

```bash
source scripts/runtime.sh
run="$UMI_RUNS/pick_and_place_20k"
bash scripts/dp.sh train --task pick_and_place --steps 20000 --checkpoint "$run/step-10000.pt" --output "$run"
bash scripts/dp.sh evaluate --task pick_and_place --batch 32 --checkpoint "$run/step-20000.pt" --output "$run"
bash scripts/dp.sh predict --task pick_and_place --index 0 --checkpoint "$run/step-20000.pt" --output "$run"
```

续训沿用原任务、总步数、seed 和 batch size。评估遍历所有保留的验证窗口，用相同的 16 个未来时刻比较 EMA 和保持基线。每手报告平移欧氏距离、旋转测地距离、逐关节及逐指 MAE。预测结果含完整动作和左右手各字段。

对外部观测推理时，将上例的 `--index 0` 替换为 `--observation "$UMI_RUNS/observation.npz"`。NPZ 包含 `rgb[2,2,H,W,3]`（uint8、RGB、时间在前）、`state[2,31]` 和 `hist[4,32]`（float、原单位、最早采样在前）。此入口只读取检查点和当前观测。

### 验收

```bash
bash scripts/dp.sh verify alignment
bash scripts/dp.sh verify overfit
```

对齐检查覆盖四个任务的 train 和 validation，逐记录抽查未来 16 步，使用 SciPy 独立重算位姿，并回查传感器消息。过拟合检查在固定真实批次上验证四个分支的梯度、每指首末 ADC 灵敏度和固定噪声损失。短训结果位于 `"$UMI_RUNS/pick_and_place_200"`，其中 `probe/update-101.json` 和 `update-101.json` 分别记录连续训练和跨进程恢复后的动作锚点、损失、学习率、全模型及 EMA 参数指纹。

在新运行目录复现短训与跨进程恢复对照：

```bash
source scripts/runtime.sh
run="$UMI_RUNS/pick_and_place_200_replay"
bash scripts/dp.sh train --task pick_and_place --steps 200 --prediction-type epsilon --policy-lr 2e-4 --save-at 100 --stop-after 101 --probe --fingerprint-step 101 --output "$run/probe"
bash scripts/dp.sh train --task pick_and_place --steps 200 --checkpoint "$run/probe/step-100.pt" --fingerprint-step 101 --compare "$run/probe/update-101.json" --output "$run"
bash scripts/dp.sh evaluate --task pick_and_place --batch 32 --checkpoint "$run/step-200.pt" --output "$run"
```

### 64 窗口轨迹复现与单任务正式实验

本轮结果在服务器 `"$UMI_RUNS/pnp_trajectory_v1"`。复现时指定一个新目录，先运行下列小样本实验。两个版本使用同一训练集归一化、窗口清单和种子。指定 `--windows` 会启用确定性中心裁剪，扩散步与训练噪声仍逐次随机抽取。早期设置 `epsilon` 与早期检查点兼容，`sample` 表示预测干净动作 x₀；训练检查点记录该设置，评估与推理自动读取。

```bash
source scripts/runtime.sh
R="$UMI_RUNS/pnp_trajectory_replay"
D=${UMI_TRAIN_CONTAINER:-wzz-dp-r55-train}
mkdir -p "$R"
docker exec "$D" python -m wzz_dp.experiments.trajectory.traction_windows "$R/windows.json"
for type in epsilon sample; do
  dir=overfit
  if [[ "$type" == sample ]]; then dir=overfit_x0; fi
  bash scripts/dp.sh train --task pick_and_place --steps 2000 --policy-lr 2e-4 --batch 12 --windows "$R/windows.json" --prediction-type "$type" --save-steps 500 1000 --output "$R/$dir"
  for n in 500 1000 2000; do
    docker exec "$D" python -m wzz_dp.experiments.trajectory.trajectory_eval --windows "$R/windows.json" --checkpoint "$R/$dir/step-$n.pt" --output "$R/$dir/eval-$n"
  done
  docker exec "$D" python -m wzz_dp.experiments.trajectory.trajectory_replay --samples "$R/$dir/eval-2000/samples.npz" --output "$R/$dir/charts"
done
docker exec "$D" python -m wzz_dp.experiments.trajectory.trajectory_eval --windows "$R/windows.json" --weights model --checkpoint "$R/overfit/step-2000.pt" --output "$R/overfit/raw-2000"
docker exec "$D" python -m wzz_dp.experiments.trajectory.trajectory_diagnose "$R"
```

正式实验采用已通过验收的 x₀ 版本。训练期间保存四个计划检查点，共用同一个学习率计划。从中断处继续时沿用原命令的总步数、batch、预测类型及窗口设置，追加 `--checkpoint`。每次评估保存 2,749 个窗口的预测、标签、保持基线、记录和时间，并按 session、手和预测时刻统计。

```bash
bash scripts/dp.sh train --task pick_and_place --steps 20000 --policy-lr 2e-4 --batch 12 --prediction-type sample --save-steps 2000 5000 10000 --output "$R/full_x0"
for n in 2000 5000 10000 20000; do
  docker exec "$D" python -m wzz_dp.experiments.trajectory.trajectory_eval --checkpoint "$R/full_x0/step-$n.pt" --output "$R/full_x0/eval-$n"
done
bash scripts/finish_trajectory.sh "$R"
```

`delivery/selection.json` 记录三条验证 session 等权的选模结果。`full_x0/best.pt` 指向该完整检查点。`delivery/validation.csv` 含全部分项误差，三个 MP4 将真实双腕视频与预测轨迹、关节角、逐指 ADC 同步显示。`overfit-64.zip` 中图名对应清单的零基行号，曲线展示种子 17 的单次生成，指标使用三次生成的平均。

### 八卡并行调参

在服务器代码目录运行 `bash scripts/start_sweep.sh`。通过 `tmux attach -t wzz-pnp-sweep-v2` 查看调度与状态。单独查询进度可运行 `python3 -B -m wzz_dp.experiments.sweep.sweep_driver status`。实验写入 `$UMI_SWEEP`。恢复调度时沿用相同入口；持有作业锁的进程会继续独立运行。

36 组配置取 batch 8/12/24、策略学习率 1e-4/2e-4/4e-4、关节损失权重 1/2/4/8 的笛卡尔积。视觉学习率固定 1e-5。每个进程使用一张空闲 GPU。训练入口接受 `--vision-lr`、`--policy-lr`、`--joint-loss-weight` 和 `--micro-batch`。`--rolling` 将完整优化器、EMA、学习率和随机状态保存在 `resume.pt`，各里程碑的 `step-N.pt` 用于 EMA 推理。新参数及有效 batch、微批大小均随检查点校验。

综合分按同一记录、手、通道和时距的保持误差归一化。16 步平均与首步的权重为 75% 和 25%，位姿、关节和 ADC 的权重为 40%、40%、20%，记录 008、009、010 的权重为 40%、40%、20%。调度器以 12k 分数选前八组，续训到 40k 后冻结前两组的配置和检查点步数。最终比较三个训练种子，在每个种子上汇总三组 DDIM 初始噪声的物理误差。排行榜中训练步数和累计抽样量分别记录。

第三个 tmux 窗口在选模完成后运行 `scripts/finish_sweep.sh`，用正常推理入口加载冠军，输出 `delivery/REPORT.md`、权重 `delivery/best.pt`、曲线、CSV、同步双腕视频与 SHA-256。可用 `(cd "$UMI_SWEEP/delivery" && sha256sum -c SHA256SUMS)` 校验交付目录。训练中运行 `docker exec -e CUDA_VISIBLE_DEVICES= "$UMI_SWEEP_CONTAINER" python -B -m wzz_dp.experiments.sweep.sweep_results --progress` 可更新现有里程碑的图表。

### 关节与指尖 ADC 的增量对照

`python -m wzz_dp.run train --action-target` 接受 `absolute`、`joint_delta`、`adc_delta` 和 `joint_adc_delta`。四个关节角以最新本体观测为基准，四指 ADC 以每指 32 点历史的末点为基准。

在服务器训练代码目录运行 `python3 -Bu -m wzz_dp.experiments.targets.target_ablation --combined` 可训练或恢复联合版的三个种子。`bash scripts/finish_target_ablation.sh --combined` 会等待三次训练和配对复评完成，并将四版对照输出至 `$UMI_SWEEP/target_ablation/delivery-combined/`。联合版检查点位于同级的 `joint_adc_delta/seed-{42,73,101}/step-30000.pt`。

### 用同一配置训练其他任务

在服务器训练代码目录运行以下命令可在空闲 GPU 上单独训练一个任务。每个任务使用自己的数据划分和训练集归一化。训练器从预训练 CLIP 开始，保存 1k、2k、4k、8k、12k、20k 和 30k 的 EMA 以及可续训的 `resume.pt`。30k 使用推理种子 17、42、97 完整复评。各验证记录等权，动作通道和时距的评分权重沿用原配置。

```bash
task=paper_rubbing  # 或 screw_turning
out="$UMI_SWEEP/task_runs/${task}_joint_adc_delta/seed-42"
python3 -Bu -m wzz_dp.experiments.baselines.task_baseline train --task "$task" --seed 42 --output "$out"
bash scripts/finish_task_baseline.sh "$out"
```
