"""Summarize held-out views, physical checks, and source/renderer comparisons."""
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
from replay import OUT,TASKS

def read(path):return json.loads(path.read_text())
def preview():
    sheet=Image.new('RGB',(960,570),'#f5f4f0');d=ImageDraw.Draw(sheet)
    try:font=ImageFont.truetype('arial.ttf',17)
    except OSError:font=ImageFont.load_default()
    for j,(rec,frame,side,title) in enumerate([
        ('pick_and_place_008',42,'left','008 | numeral handoff'),
        ('pick_and_place_010',63,'right','010 | board rotation'),
        ('bottle_opening_002',42,'left','002 | bottle and label')]):
        p=OUT/rec/'samples'/f'{frame:03}_{side}';x=320*j
        for k,(kind,who) in enumerate([('real','Recorded RGB'),('sim','MuJoCo replay')]):
            photo=Image.open(p.with_name(p.name+'_'+kind+'.jpg')).resize((320,240),Image.Resampling.LANCZOS)
            y=k*282;sheet.paste(photo,(x,y+37));d.text((x+7,y+8),f'{who}   {title}',font=font,fill='#202825')
    sheet.save(OUT/'replay_comparison.jpg',quality=94)

def main():
    summary=read(OUT/'visual_summary.json');check=read(OUT/'physics_checks.json');rows=list(csv.DictReader((OUT/'visual_scores.csv').open()))
    if not all(check['checks'].values()):raise RuntimeError('Review failed contact checks before writing the report')
    md=['# 双腕 MuJoCo 场景验收','',
        '两个任务都能交互操作。受控夹取、交接、翻板和开盖测试通过。将留出录像的腕姿与关节角原样回放后，两项任务均未达到预设的视觉复现门槛。当前版本适合检查碰撞、坐标和回放流程，DP 的闭环任务成功率尚未测量。','',
        '![真实与模拟双腕视图](replay_comparison.jpg)','','## 留出数据的视觉误差','',
        '每项任务取 12 个双腕时刻，共 24 张评分图像。门槛为可见目标轮廓 IoU 中位数至少 0.75，关键点误差中位数至多为图像对角线的 2%。验收使用 320 × 240 图像，2% 对应 8 像素。','',
        '| 任务 | 双腕时刻 | 轮廓 IoU 中位数 | 关键点误差中位数 | 达标 |','|---|---:|---:|---:|---|']
    for k,v in summary.items():
        md.append(f"| {k} | {v['pairs']} | {v['median_iou']:.3f} | {v['median_keypoint_percent_diagonal']:.2f}% | {'是' if v['passed'] else '否'} |")
    md+=['','| 记录 | 左腕 IoU 中位数 | 右腕 IoU 中位数 | 左腕关键点误差 | 右腕关键点误差 |','|---|---:|---:|---:|---:|']
    for rec in TASKS:
        values=[]
        for col in ('IoU','landmark_error_diagonal'):
            for hand in ('left','right'):
                numbers=[float(r[col]) if r[col] else np.inf for r in rows if r['record']==rec and r['hand']==hand]
                v=np.median(numbers);values.append(f'{v:.3f}' if col=='IoU' else f'{100*v:.2f}%')
        md.append('| '+rec+' | '+' | '.join(values)+' |')
    md+=['','数字任务在局部手标区域中按颜色提取可见数字，标注中心点。010 侧视时会包含很薄的可见侧边。瓶子任务左腕标注标签带及其下沿中点，右腕标注瓶盖及盖顶中心。两者量的是对应任务物体的可见区域。未标注全图、人手或整间房。细小数字和大面积遮挡会放大标注误差。瓶子片段最后目标身份含混的一对图像保留在视频中，未纳入这 12 对。','',
         '[逐帧分数 CSV](visual_scores.csv) · [数字任务优劣样例](pick_and_place_overlays.jpg) · [瓶子任务优劣样例](bottle_opening_overlays.jpg)。绿线为源图目标，紫线为模拟几何，十字为对应关键点。','',
         '## 实际示教驱动的结果','',
         '每段仅在首帧定位道具和双手。之后对物体施力来自物理引擎。下表中的接触在 10 Hz 观测时刻统计，可能漏掉采样间的短接触。','',
         '| 录像及目标 | 回放时长 | 双腕时刻数 | 目标的实际仿真响应 |','|---|---:|---:|---|']
    for rec in TASKS:
        dt=read(OUT/rec/'physics.json');fs=dt['frames'];xyz=np.array([f['object_xyz'] for f in fs])
        delta=1000*(xyz[:,2].max()-xyz[0,2]);t=(fs[-1]['t']-fs[0]['t'])/1e9
        if rec.endswith('010'):
            R=Rotation.from_quat(np.roll([f['object_wxyz'] for f in fs],-1,axis=1)).as_matrix()
            tilt=np.max(np.rad2deg(np.arccos(np.clip(R[:,2,2],-1,1))))
            detail=f'板面最大倾角 {tilt:.1f}°，录像中的竖持未复现'
        elif rec.endswith('002'):
            turn=max(f['turn_rad'] for f in fs)
            detail=f"最大正向转角 {np.rad2deg(turn):.1f}°，末帧瓶盖{'仍啮合' if fs[-1]['engaged'] else '已脱离'}"
        else:
            contacts={tuple(f['contact']) for f in fs}
            detail=f'数字 {dt["target"][-1]} 最高抬升 {delta:.1f} mm。'+('观察到双手同时接触' if ('left','right') in contacts else '未观察到双爪同时接触')
        md.append(f'| [{rec}]({rec}/comparison.mp4) | {t:.1f} s | {len(fs)} | {detail} |')
    md+=['','首帧数字板的相机拟合能定位可见图案，但手指深度或转轴差几毫米就可能提前碰板、错过数字或把瓶身推偏。静态图案对齐不能保证后续接触对齐。各记录的 physics.json 同时给出初始腕位修正和最大剩余穿透量。','',
         '## 独立接触测试','',
         '| 测试 | 测得结果 |','|---|---|']
    a=check['digit_handoff'];b=check['board_tilt'];c=check['two_gripper_unscrew'];u=check['correct_turn']
    md.extend([f"| [立放数字 0 的双爪交接](digit_handoff.mp4) | 左爪抬升 {a['lift_m']*1000:.1f} mm，双爪短时同时接触，随后右爪单独持物平移 {a['transfer_m']*1000:.1f} mm，释放后中心离桌面 {a['resting_height_m']*1000:.1f} mm |",
        f"| [夹板翻转](board_tilt.mp4) | 从桌边夹住外伸板缘，板面倾角达到 {b['board_tilt_deg']:.1f}°，板中心高 {b['height_m']*1000:.1f} mm |",
        f"| [两爪开盖](cap_unscrew.mp4) | 瓶身起始自由，左爪握瓶身、右爪握盖，正转脱扣后右爪提盖 {c['cap_lift_m']*1000:.1f} mm |",
        f"| 螺纹单项试验 | 固定瓶身后对盖施加力矩，脱扣升程 {u['rise_at_release_m']*1000:.2f} mm。反转及 0.26 N 单独上拉均保持啮合 |",
        '| 漏抓 | 左爪横向错开 65 mm 后没有测到对数字的夹持或抬升 |','',
        '独立测试使用设定好的起始姿态，交接程序也能读取模拟物体的位姿来瞄准接收端。它们验证碰撞和自由度能完成这些动作。示教回放没有使用该瞄准过程。全部数值见 [物理测试 JSON](physics_checks.json)。','',
        '## 精度边界','',
        '原始 RGB、时间戳、追踪器位姿、编码器角度与 ADC 来自审核后的采集数据。模型使用训练录像拟合的广角投影、估计的夹爪尺度与近似字形。瓶身约 64 mm 宽，盖外径约 29 mm，板厚 8 mm。这些尺寸、瓶内装量、摩擦、接触刚度、真实螺纹导程和脱扣力矩均未经实物测量。透明瓶的高光和折射也会影响轮廓识别。','',
        '训练记录中的数字中心重投影误差中位数为左腕 4.6 px、右腕 5.1 px（480 × 360 图像）。拟合的光心达到搜索区间上界，绝对标定仍有歧义。腕部带动两根独立铰接的手指。夹爪壳体、指杆和指腹有碰撞近似，手持者和软线没有碰撞模型。','',
        '要把该场景用于策略评估，最有价值的是补齐两只相机内参及相机到追踪器、指尖的刚体变换，并用夹爪 URDF 校对关节零位和胶垫接触面。随后在同一批留出帧重验手指与物体开始接触的时刻，再测闭环抓取或开盖成功率。','',
        '[场景启动、交互键位与复算命令](../README.md)'])
    preview()
    (OUT/'REPORT.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
if __name__=='__main__':main()

