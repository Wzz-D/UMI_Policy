# 双手桌面任务的 MuJoCo 场景

这里有两个可编辑的 MJCF 场景、四段真实示教的物理回放，以及独立的夹取和开盖测试。量化结果和视频入口见 [验收报告](results/REPORT.md)。

另有按 Arducam B0678 和 Commonlands CIL292 标称规格重建的[双腕鱼眼版本](variants/cil292/README.md)，可查看[同一批留出画面的对照](variants/cil292/results/camera_comparison.md)。

## 本机打开

在 UMI 工作区的 PowerShell 中运行下列任一命令。项目已经备好 Python 环境。

```powershell
.\.tools\mjsim_env\Scripts\python.exe gripper-dp\sim_scenes\view_scene.py --task pick_and_place
.\.tools\mjsim_env\Scripts\python.exe gripper-dp\sim_scenes\view_scene.py --task bottle_opening
.\.tools\mjsim_env\Scripts\python.exe gripper-dp\sim_scenes\view_scene.py --record pick_and_place_010
.\.tools\mjsim_env\Scripts\python.exe gripper-dp\sim_scenes\view_scene.py --record bottle_opening_002
```

支持的其余录像为 pick_and_place_008 和 pick_and_place_009。已有的回放轨迹随场景保存在 results 各个记录的 motion.json 中，可以离线打开。换机器后，可用 Python 3.13 安装 requirements.txt，再从此目录运行同名脚本。

| 操作 | 按键 |
|---|---|
| 选择左手或右手 | 1 / 2 |
| 世界坐标 X、Y、Z 平移，每次 4 mm | A/D、S/W、Q/E |
| 绕指尖附近的 Z、Y、X 轴转动，每次 5° | Z/X、C/V、B/N |
| 两个手指一起闭合或张开 | F/G |
| 独立调整两路关节 | J/K、U/I |
| 暂停、恢复或从头回放 | 空格、R |

交互窗口使用 MuJoCo 原生 viewer。旋转、缩放视图可使用鼠标。命令行追加 --check 可以无窗口加载模型并步进。直接加载 scenes 中的 XML 也可编辑几何。view_scene.py 使用 runtime.py 中的脱扣条件，瓶盖达到指定转角和升程时会解除约束，保留速度继续积分。

## 源数据与重建

两路原始 H.265 画面均为 1600 × 1200。export_capture.py 在采集服务器使用既有审核版本 review_r55_bimanual_v2 的时间戳与视频包索引，核验 MCAP SHA-256，并用 FFprobe 对齐解码显示顺序。每一对 JPEG 都能从帧号定位回原始记录。拟合记录是 pick_and_place_001 和 bottle_opening_001。回放记录使用审核区间内的连续样本，每 100 ms 一个双手观测。仿真每 2 ms 步进，腕部位置与关节指令线性插值，旋转沿相邻姿态间的最短旋转插值。ADC 保存在原始观测中，单位为 counts。

- 数字板的列距、行距和相机到追踪器变换来自双腕多视角数字中心的联合拟合。板面的印刷图案和桌纹采自拟合录像。立体数字用近似字形，每一块独立运动，凸分解碰撞保留了环孔。数字板是自由刚体。
- 瓶身用分段旋转轮廓、透明 PET、环纹和实拍标签纹理构造。侧壁、肩、瓶颈和瓶盖有独立碰撞几何，另两只背景瓶是静态物体。螺纹用转角与轴向位移耦合，导程取 3 mm/圈，脱扣阈值取 1.25 圈。这两个参数都是行为模型假设。
- 夹爪各有两个独立转动副。原始角度到模拟关节角的通道、偏置和增益，通过训练画面中蓝色指尖的位置拟合。数字任务中用夹取平面与相机射线估得指尖深度约 0.14–0.15 m。瓶子任务的深度尺度参照瓶径和帽径估算。胶垫、关节轴、质量、摩擦和力矩采用近似值。
- 留出记录以首对图像初始化。数字板拟合两路可见数字，散落块用图像射线与桌面的交点定位，并在初态消除重叠。009 中被挡住的 6、7 使用桌上近似位置。瓶子由瓶盖和标签的可见边缘初始化，绕瓶轴的绝对朝向识别较弱。腕部初始碰撞修正记录在各自的 physics.json 中。之后仅输入腕姿和关节，物体轨迹由碰撞、重力和约束积分产生。
- 相机使用针孔渲染加一参数广角模型重映射。两任务共用估计的镜头参数，瓶子任务用其训练录像的背景匹配约束外参。桌外背景、遮挡的人手、照明及瓶体折射仅作近似。

## 复算

从下列命令所在的 UMI 工作区运行。本地全分辨率图像存放在 .tools/sim_capture_v1。也可按 export_capture.py 的模块说明从原审核数据重新导出。

```powershell
$py = ".\.tools\mjsim_env\Scripts\python.exe"
$sim = "gripper-dp\sim_scenes"
$rgb = ".tools\sim_capture_v1"
& $py "$sim\board_fit.py" $rgb
& $py "$sim\bottle_fit.py" $rgb
& $py "$sim\finger_fit.py" $rgb
& $py "$sim\make_assets.py" $rgb
& $py "$sim\build_models.py"
& $py "$sim\replay.py" $rgb
& $py "$sim\evaluate.py"
& $py "$sim\physics_checks.py"
& $py "$sim\film_checks.py"
& $py "$sim\make_report.py"
```

results 里每条记录的 comparison.mp4 上排是真实双腕画面，下排是同时刻模拟双腕画面。samples 里保留了验证图像、可见几何 ID、关键点和叠加图。visual_scores.csv 中的误差以图像对角线比例存储，报告换算为百分比。physics.json 逐帧记录目标位姿及在 10 Hz 观测时刻检测到的接触。文件 physics_checks.json 给出独立受控测试的起落高度、夹持方、螺纹升程与反例。
