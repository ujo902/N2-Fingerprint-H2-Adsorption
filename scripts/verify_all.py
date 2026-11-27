"""One-command repository validation against included input and prediction datasets."""
import subprocess,sys
from pathlib import Path

def main():
    root=Path(__file__).resolve().parents[1]
    for tool in ['check_repository.py','check_data_integrity.py','verify_manuscript.py']:
        cmd=[sys.executable,str(root/'scripts'/tool),'--root',str(root)]
        print('\n===',tool,'===',flush=True)
        subprocess.run(cmd,check=True)
    print('\nALL SUPPORTED VERIFICATIONS PASSED.')
    print('Validation checks saved predictions; full model retraining is not demonstrated.')
if __name__=='__main__':main()
