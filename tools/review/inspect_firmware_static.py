"""Run on the audit server. Read-only debugfs calls; never execute image code."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('firmware', type=Path, help='Directory containing hexfirmware/rootfs.ext2')
base = parser.parse_args().firmware
image = base/'hexfirmware/rootfs.ext2'
def debug(command):
    p = subprocess.run(['debugfs','-R',command,str(image)],capture_output=True,text=True)
    return {'command':command,'stdout':p.stdout,'stderr':p.stderr,'returncode':p.returncode}

h=hashlib.sha256()
with image.open('rb') as f:
    for block in iter(lambda:f.read(4<<20),b''): h.update(block)
report={'method':'static only; no boot/mount/firmware execution', 'image_size':image.stat().st_size,
        'image_sha256':h.hexdigest(), 'reads':[]}
for path in ['/','/opt','/userdata','/usr','/usr/bin','/usr/local','/usr/share/factory']:
    report['reads'].append(debug('ls -l '+path))
report['reads'].append(debug('cat /usr/lib/os-release'))
binary=base/'base-backend'
report['reads'].append(debug('dump /usr/bin/base-backend '+str(binary)))
data=binary.read_bytes()
markers=['base_backend','hex_dynamic','Rk3568Ctrl1','Rk3576MiniCtrl1','Hello6Dof',
         'd165185','2026-09-23T09:06:29','umi.GripperFrame','encodersDeg',
         'masterTimeTicks','loadsNulled','/tracking/poses','MCAP','mcap']
report['binary']={'path':'/usr/bin/base-backend','sha256':hashlib.sha256(data).hexdigest(),
                  'markers_found':{s:data.find(s.encode())>=0 for s in markers}}
report['conclusion']='Evidence identifies a HEX robot backend; connection to UMI recording app/protocol not established. Marker absence is not proof of absence in the whole image.'
(base.parent/'firmware_static.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report['binary']))
print(report['conclusion'])
