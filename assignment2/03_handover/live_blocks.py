"""Draw three new blocks from the full local HDFS test split for live triage."""
import argparse
from pathlib import Path
import secrets
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.handover import sample_blocks, ROOT
from src.log_data import load_logs


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,help='Optional instructor seed for replay')
    args=parser.parse_args()
    seed=secrets.randbits(32) if args.seed is None else args.seed
    folder=ROOT/'live_inputs'
    folder.mkdir(exist_ok=True)
    test=load_logs()[0]['test']
    target=folder/'blocks.csv'
    sample_blocks(test,n=3,seed=seed).to_csv(target,index=False)
    print(f'Wrote three test blocks to {target} (draw seed {seed})')
