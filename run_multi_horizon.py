from pathlib import Path
import subprocess
import sys

def main():
    project = Path(__file__).resolve().parent
    scripts = project / 'src/multi_horizon'
    output = project / 'result/multi_horizon'
    output.mkdir(parents=True, exist_ok=True)
    from shutil import copyfile
    for name in ('geometry.csv', 'pairs.parquet'):
        copyfile(project / 'data' / name, output / name)
    stages = ['replay','robustness','controls','region_replay','figures','tables']
    if (project / 'data/sensitivity').is_dir():
        stages.append('sensitivity')
    for stage in stages:
        print(f'[RUN] Multi-horizon forecasts: {stage}', flush=True)
        subprocess.run([sys.executable,'-B',str(scripts / (stage+'.py')),str(project)],cwd=output,check=True)

if __name__ == '__main__':
    main()
