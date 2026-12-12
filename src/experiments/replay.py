"""Reproduction of individual daily paths."""
import argparse
from pathlib import Path
from .runs import design
from ..simulation import simulate


def main():
    parser = argparse.ArgumentParser(description='Regenerate one final daily path from its recorded seed.')
    parser.add_argument('seed', type=int)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    matches = [(stage, model, cfg, rep, seed) for stage in ('main','sensitivity')
               for model,cfg,rep,seed in design(args.root,stage) if seed==args.seed]
    if len(matches)!=1:
        parser.error('Seed must identify exactly one final experiment path.')
    stage,model,cfg,rep,seed=matches[0]
    result=simulate(cfg,seed)
    folder=args.root/'results/simulations'
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{stage}_{model}_seed{seed}.csv.gz'
    result.path.to_csv(path,index=False,compression='gzip')
    print(path)


if __name__=='__main__':
    main()
