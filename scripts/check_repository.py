"""Verify Python syntax and notebook structure without executing historical notebook cells."""
import argparse, json, ast
from pathlib import Path

def main():
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=Path('.'));r=a.parse_args().root.resolve()
    scripts=sorted((r/'scripts').glob('*.py'))
    for f in scripts: ast.parse(f.read_text(encoding='utf-8'),filename=str(f))
    notebooks=sorted((r/'notebooks').glob('*.ipynb'))
    for f in notebooks:
        doc=json.loads(f.read_text(encoding='utf-8'))
        assert 'cells' in doc and isinstance(doc['cells'],list),f
    print(f'PASS: {len(scripts)} Python scripts and {len(notebooks)} notebook JSON files verified')
    print('NOTE: Notebook cells were not executed; historical notebooks can depend on local paths.')
if __name__=='__main__': main()
