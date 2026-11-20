"""Read-only forensic decoding of three explicitly selected MCAP chunks.

Unknown fields stay unknown; empirical field matches are not a protocol spec.
Requires mcap and opencv-python. Outputs never overwrite source recordings.
"""
import argparse
import collections
import gzip
import hashlib
import json
import struct
from pathlib import Path

from mcap.reader import NonSeekingReader
from audit import protobuf

SAMPLES = [
    'UMI005/20261109T013228Z/20261109T013228Z',
    'UMI005/20261109T050442Z/20261109T050442Z',
    'UMI001/20261117T085018Z/20261117T085018Z',
]


def decode_frame(b):
    r = {'raw_hex': b.hex(), 'length': len(b)}
    if len(b) < 4 or b[0] != 0xa5 or len(b) != b[2] + 4:
        r['layout'] = 'unknown'; return r
    r['layout'] = f'{chr(b[1])}_{len(b)}'
    r['payload_u32_le'] = list(struct.unpack('<'+'I'*(b[2]//4), b[3:-1])) if b[2]%4 == 0 else []
    r['trailer_hex'] = b[-1:].hex()  # Checksum algorithm not established.
    if b[1] == ord('S') and len(b) == 36:
        words = struct.unpack_from('<II', b, 15)
        signed = [(x & 0x1fffff) - (0x200000 if x & 0x100000 else 0) for x in words]
        hi, lo = struct.unpack_from('<II', b, 7)
        r['verified_fields'] = {
            'seq': struct.unpack_from('<I', b, 3)[0],
            'masterTimeTicks': (hi << 32) | lo,
            'encodersDeg': [x*360/0x200000 for x in signed],
            'loads': list(struct.unpack_from('<HH', b, 23)),
        }
        r['uninterpreted'] = {'encoder_upper_bits': [x >> 21 for x in words], 'bytes_27_34': b[27:35].hex()}
    elif b[1] == ord('T') and len(b) == 56:
        r['candidate_board_uid'] = ''.join(f'{x:08x}' for x in struct.unpack_from('<III', b, 19))
        r['semantic_status'] = 'UID validated against side mapping; remaining words unclassified'
    else:
        r['semantic_status'] = 'unclassified; NODE/SENS signatures alone do not establish full meaning'
    return r


def run_sample(root, out, relative, decode_video):
    p = root / relative / 'data.mcap'
    dest = out / relative.replace('/', '__'); dest.mkdir(parents=True, exist_ok=True)
    topics = collections.Counter(); layouts = collections.Counter(); examples = {}
    sensors = collections.defaultdict(list); frames = []; info = {}; boards = {}; videos = {}
    pose_examples = []; pose_locked = collections.Counter(); first = None; last = None
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''): h.update(block)
    with p.open('rb') as f, gzip.open(dest/'decoded_records.jsonl.gz', 'wt', encoding='utf8') as log:
        for schema, channel, message in NonSeekingReader(f, validate_crcs=True).iter_messages(log_time_order=False):
            topic = channel.topic; topics[topic] += 1
            first = min(first, message.log_time) if first is not None else message.log_time
            last = max(last, message.log_time) if last is not None else message.log_time
            record = {'topic': topic, 'log_time_ns': message.log_time, 'publish_time_ns': message.publish_time}
            if channel.message_encoding == 'json':
                d = json.loads(message.data); record['data'] = d
                if topic == '/session/info': info = d
                if topic == '/gripper/sides': boards = d.get('boards', {})
                if topic.endswith('/sensors'): sensors[(topic.split('/')[1], d['seq'])].append(d)
                if topic == '/tracking/poses':
                    if len(pose_examples) < 3: pose_examples.append(d)
                    for side in ('head', 'left', 'right'):
                        if isinstance(d.get(side), dict) and d[side].get('locked'): pose_locked[side] += 1
            elif topic.endswith('/frames'):
                d = decode_frame(protobuf(message.data)[1][0]); record['data'] = d
                layouts[d['layout']] += 1; examples.setdefault(d['layout'], d)
                frames.append((topic.split('/')[1], d))
            elif topic.endswith('/camera/video'):
                pb = protobuf(message.data); codec = pb[4][0].decode()
                side = topic.split('/')[1]
                if side not in videos:
                    vp = dest/f'{side}.{codec}'; videos[side] = (vp, vp.open('wb'))
                videos[side][1].write(pb[3][0])
                record['video_bytes'] = len(pb[3][0]); record['codec'] = codec
            else:
                record['encoding'] = channel.message_encoding
                record['payload_bytes'] = len(message.data)
            log.write(json.dumps(record, ensure_ascii=False)+'\n')
    for _, handle in videos.values(): handle.close()
    match = collections.Counter(); uid = collections.Counter()
    for side, d in frames:
        if 'verified_fields' in d:
            v = d['verified_fields']; candidates = sensors.get((side, v['seq']), [])
            match['raw_sensor_packets'] += 1
            if not candidates: match['missing_json'] += 1
            elif any(all(c.get(k) == val for k, val in v.items()) for c in candidates): match['exact_matches'] += 1
            else: match['mismatches'] += 1
        if 'candidate_board_uid' in d:
            u = d['candidate_board_uid']; uid['packets'] += 1
            uid['matched_side' if boards.get(u, {}).get('side') == side else 'unmatched_side'] += 1
    video_checks = {}
    if decode_video:
        import cv2
        from PIL import Image, ImageDraw
        for side, (vp, _) in videos.items():
            cap = cv2.VideoCapture(str(vp)); n = 0; snapshots = []
            while True:
                ok, frame = cap.read()
                if not ok: break
                if n % 180 == 0 and len(snapshots) < 6:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    im = Image.fromarray(rgb); im.thumbnail((400,300)); snapshots.append((n,im))
                n += 1
            cap.release()
            video_checks[side] = {'decoded_frames': n, 'video_messages': topics[f'/{side}/camera/video'],
                                 'frame_count_equal': n == topics[f'/{side}/camera/video'],
                                 'note': 'OpenCV reads to EOF; stderr/counts expose failures; one message/frame is an observed assumption'}
            if snapshots:
                sheet = Image.new('RGB',(1200,640),'white'); draw = ImageDraw.Draw(sheet)
                for i,(frame_no,im) in enumerate(snapshots):
                    x,y=(i%3)*400,(i//3)*320; sheet.paste(im,(x,y)); draw.text((x+5,y+300),f'{side} frame {frame_no}',fill='black')
                sheet.save(dest/f'{side}_contact_sheet.jpg')
    summary = {'source':relative, 'source_sha256':h.hexdigest(), 'app': info.get('app'),
               'duration_s':(last-first)/1e9, 'topics':dict(topics), 'frame_layout_counts':dict(layouts),
               'frame_examples':examples, 'sensor_crosscheck':dict(match), 'T_uid_crosscheck':dict(uid),
               'pose_examples':pose_examples,'pose_locked_counts':dict(pose_locked),'video_checks':video_checks,
               'parse_crc_check':'passed where CRCs provided',
               'conclusion':'explicit_pose_present' if pose_examples else 'no_explicit_pose; opaque_fields_partially_unresolved'}
    (dest/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True); parser.add_argument('--decode-video',action='store_true')
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.root.resolve()): raise SystemExit('Output must be outside raw data root')
    results=[]
    for rel in SAMPLES:
        r=run_sample(args.root,args.out,rel,args.decode_video); results.append(r)
        print(json.dumps({k:r[k] for k in ('source','app','sensor_crosscheck','T_uid_crosscheck','video_checks','conclusion')}),flush=True)
    (args.out/'sample_matrix.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf8')
