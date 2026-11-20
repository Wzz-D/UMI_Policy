"""Compare audited source SHA-256 values with the original download manifest."""
import argparse,json
from pathlib import Path
from audit import dump

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--download-manifest',type=Path,required=True);a=p.parse_args()
    rows=json.loads((a.output/'chunks.json').read_text());reference=json.loads(a.download_manifest.read_text());bad=[]
    for r in rows:
        key=r['source']+'/data.mcap'
        if reference.get(key)!=[r['source_bytes'],r['source_sha256']]:bad.append(key)
    result={'checked_main_mcap':len(rows),'matched':len(rows)-len(bad),'mismatches':bad,'reference':str(a.download_manifest),'scope':'audit-computed MCAP hashes versus earlier download hashes; metadata source files are not rewritten'}
    dump(a.output/'source-integrity.json',result);print(json.dumps(result));raise SystemExit(1 if bad else 0)
