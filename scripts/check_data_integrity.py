"""Validate the shipped research CSV files against the publication snapshot."""
import argparse, csv, hashlib
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));a=p.parse_args();root=a.root.resolve()
    with (root/'data/SHA256SUMS.csv').open(newline='',encoding='utf-8') as fh: rows=list(csv.DictReader(fh))
    for r in rows:
        file=root/r['path']
        if not file.exists(): raise FileNotFoundError(file)
        digest=hashlib.sha256(file.read_bytes()).hexdigest()
        if digest != r['sha256']: raise ValueError(f"Checksum mismatch: {r['path']}")
        print('PASS:',r['path'])
    print(f'PASS: {len(rows)} CSV checksums verified')
if __name__=='__main__': main()
