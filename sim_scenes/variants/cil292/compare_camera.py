"""Compare the nominal lens reconstruction with the archived scene on paired frames."""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / 'results'
NEW = HERE / 'results'

def rows(folder):
    with (folder/'visual_scores.csv').open() as stream:
        return {(r['record'],r['frame'],r['hand'],r['target']):r for r in csv.DictReader(stream)}

def main():
    old, new = rows(OLD), rows(NEW)
    assert old.keys() == new.keys() and len(new) == 48
    md = ['# Wrist camera reconstruction with the CIL292', '',
          'Both cameras use the nominal 2.3 mm equidistant lens and 3 micrometre pixels. The fit assumes the full active area is recorded without digital rectification and the principal point is centered.',
          'At 1600 x 1200, fx = fy = 766.67 px and (cx, cy) = (799.5, 599.5) px. At 480 x 360 the values are 230 px and (239.5, 179.5) px. Nominal horizontal, vertical and diagonal fields are 119.6, 89.7 and 149.5 degrees.',
          'The wrist MJCF cameras provide a 140-degree perspective source. replay.py maps those renders to equidistant RGB and segmentation images. Use its comparison videos to inspect the lens model.',
          '', '## Paired held-out evaluation', '',
          'Each task has 12 annotated timestamps from the original evaluation, with both wrists scored at each timestamp. Object-center error is a percentage of the image diagonal. IoU measures target contour overlap. Columns show medians.',
          '', '| Task | Old center error | CIL292 center error | Old IoU | CIL292 IoU |', '|---|---:|---:|---:|---:|']
    for task in ('pick_and_place','bottle_opening'):
        def score(data, field):
            v=[float(r[field]) if r[field] else np.inf for k,r in data.items() if k[0].startswith(task)]
            return np.median(v)
        md.append(f"| {task} | {100*score(old,'landmark_error_diagonal'):.2f}% | {100*score(new,'landmark_error_diagonal'):.2f}% | {score(old,'IoU'):.3f} | {score(new,'IoU'):.3f} |")
    md += ['', 'Tracker-to-camera transforms, board dimensions, finger-angle mapping and first-frame scene registration were re-estimated with the fixed lens. These scores assess the resulting end-to-end reconstruction. Physical per-camera calibration and the robot-to-camera mounting transforms are still needed for metric deployment.', '',
           '![Recorded and simulated wrist views](lens_comparison.jpg)', '',
           'Sources: [Arducam B0678](https://www.arducam.com/arducam-2mp-color-global-shutter-usb2-camera-with-external-trigger-and-6-axis-imu.html), [Commonlands CIL292](https://commonlands.com/products/180-ftheta-m12-fisheye-lens-cil292), [Commonlands projection guide](https://commonlands.com/collections/m12-fisheye-lenses).']
    (NEW/'camera_comparison.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    image=Image.new('RGB',(960,554),'#20252a')
    draw=ImageDraw.Draw(image)
    font=ImageFont.truetype('arial.ttf',16) if Path('C:/Windows/Fonts/arial.ttf').exists() else ImageFont.load_default()
    for j,(rec,i,side) in enumerate([('pick_and_place_008',42,'left'),('bottle_opening_002',42,'left')]):
        y=j*277
        for h,(folder,kind,label) in enumerate([(OLD,'real','Recorded'),(OLD,'sim','Previous'),(NEW,'sim','Nominal CIL292')]):
            x=h*320
            draw.text((x+5,y+6),label+' | '+rec[-3:]+' '+side,fill='white',font=font)
            with Image.open(folder/rec/'samples'/f'{i:03}_{side}_{kind}.jpg') as pic:
                image.paste(pic.resize((320,240),Image.Resampling.LANCZOS),(x,y+31))
    image.save(NEW/'lens_comparison.jpg',quality=94)

if __name__=='__main__':
    main()
