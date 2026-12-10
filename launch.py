import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from artifact_paths import run_paths

ROOT = Path(__file__).resolve().parent


def training_commands(run_name, prepared, profile):
    commands=[]
    for item in profile['models']:
        model,h=item['model'],item['horizon']
        command=[sys.executable,'-B',str(ROOT/f'train_{model}.py'),'--run-name',run_name,
                 '--results-dir',str(prepared),'--horizons',str(h),'--seed','42','--threads','2',
                 '--patience','10','--class-weight','none','--fpr-budget','0.05']

        for key,value in item['options'].items():
            command.extend(['--'+key,str(value)])
        if item.get('plateau_scheduler'): command.append('--plateau-scheduler')
        commands.append(command)
    return commands


def validate_models(run_dir):
    folders=[]
    for model in ('xgboost','lstm'):
        for h in (20,30,50):
            folder=run_dir/model/f'h{h}'
            if not (folder/'metadata.json').exists():
                raise ValueError(f'Missing {model} H={h} in {run_dir.name}. Use train_and_run.bat or bash train_and_run.sh.')
            folders.append(folder)
    from modeling import SavedPredictor
    for folder in folders:
        SavedPredictor(folder)


def validate_results(run_dir, target):
    from training_common import file_hash, read_json

    cfg=read_json(target/'evaluation_config.json')

    if cfg['run_name']!=run_dir.name:
        raise ValueError('Saved evaluation belongs to another model run.')

    for name,digest in cfg['result_hashes'].items():
        if file_hash(target/name)!=digest: raise ValueError(f'Result checksum mismatch: {name}')

    for name,info in cfg['provenance']['preparation']['dataset_files'].items():
        if file_hash(ROOT/'Dataset/CMAPSSData'/name)!=info['sha256']:
            raise ValueError(f'Dataset checksum mismatch: {name}')

    for key,expected in cfg['model_metadata'].items():
        model,h=key.rsplit('_h',1)
        actual=read_json(run_dir/model/f'h{h}'/'metadata.json')
        if actual!=expected: raise ValueError(f'Model metadata differs from saved evaluation: {key}')
    return cfg


def open_when_ready(url, process, stop):
    for _ in range(120):
        if stop.is_set() or process.poll() is not None: return
        try:
            with urllib.request.urlopen(url+'/_stcore/health',timeout=1) as response:
                if response.status==200:
                    webbrowser.open(url); return
        except OSError:
            pass
        stop.wait(.5)


def dashboard(run_name, port, headless):
    #static
    port=9001

    #define available port
    if port is None:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0)); port= sock.getsockname()[1]

    env=os.environ.copy(); env['CS598_DASHBOARD_RUN']=run_name
    command=[sys.executable,'-m','streamlit','run', str(ROOT/'app.py'),
             '--server.address','127.0.0.1','--server.port', str(port), '--server.headless','true',
             '--browser.gatherUsageStats','false','--theme.base','light','--theme.primaryColor','#2563a6',
             '--theme.backgroundColor','#f4f6f9','--theme.secondaryBackgroundColor','#ffffff',
             '--theme.textColor','#172b41']
    print(f'\nDashboard: http://127.0.0.1:{port}\nKeep this window open. Press Ctrl+C to stop.',flush=True)

    process=subprocess.Popen(command,cwd=ROOT,env=env)
    stop=threading.Event()

    if not headless:
        threading.Thread(target=open_when_ready,args=(f'http://127.0.0.1:{port}', process,stop), daemon=True).start()
    try:
        code=process.wait()
        if code: raise RuntimeError(f'Dashboard exited with status {code}')
    finally:
        stop.set()
        if process.poll() is None:
            process.terminate(); process.wait(timeout=10)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('run','train'),nargs='?',default='run')
    parser.add_argument('--run-name',help='Existing model run, or a new unique name for training')
    parser.add_argument('--run-kind',choices=('experiment','verification'), help='Kind for a new evaluation (default: experiment; smoke runs are verification)')
    parser.add_argument('--no-ui',action='store_true',help='Complete the pipeline without starting the server')
    parser.add_argument('--check-only',action='store_true',help='Validate the launch plan without fitting or writing')
    parser.add_argument('--headless',action='store_true',help='Start the UI without opening a browser')
    parser.add_argument('--port', type=int)

    args=parser.parse_args(argv)

    lock=None

    try:
        from setup_project import check

        check()

        if args.port is not None and not 1024<=args.port<=65535: raise ValueError('Port must be between 1024 and 65535.')
        for name in ('numpy','xgboost','torch','streamlit','pandas'):
            if importlib.util.find_spec(name) is None: raise ValueError('Dependencies are missing. Run setup.bat or bash setup.sh.')

        from training_common import read_json, save_json, file_hash

        state=ROOT/'results/launch_state.json'

        run_name=args.run_name or (f'repeat-{datetime.now():%Y%m%d-%H%M%S}' if args.mode=='train' else
                                  read_json(state)['run_name'] if state.exists() else 'best-repeat-cpu')

        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',run_name): raise ValueError('Run names may contain letters, digits, underscores and hyphens.')

        run_dir,target,prepared=run_paths(ROOT,run_name)

        profile=read_json(ROOT/'configs/selected_models.json')

        print(f'Mode: {args.mode} | Run: {run_name} | Device: CPU',flush=True)

        if args.mode=='train':
            if any(p.exists() for p in (run_dir,target,prepared)): raise ValueError('Run already exists. Choose a new --run-name. Existing artifacts are preserved.')
            commands=training_commands(run_name,prepared,profile)

            print('Plan: prepare FD001 -> train six selected configurations -> freeze -> evaluate -> dashboard',flush=True)
            if args.check_only:
                for command in commands: print(subprocess.list2cmdline(command))
                return
        else:
            validate_models(run_dir)
            if target.exists(): validate_results(run_dir,target)
            if args.check_only:
                print('Saved models verified. '+('Saved evaluation verified.' if target.exists() else 'Evaluation will be generated.'))
                return
        run_dir.parent.mkdir(parents=True,exist_ok=True)
        lock_path=run_dir.parent/f'.{run_name}.launch.lock'

        try:
            fd=os.open(lock_path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError as error:
            raise ValueError(f'Another launch is active or was interrupted: {lock_path.name}') from error

        os.close(fd)
        lock=lock_path

        if args.mode=='train':
            print('[1/4] Preparing independent training artifacts',flush=True)

            subprocess.run([sys.executable,'-B',str(ROOT/'preprocessing.py'),'--output-dir',str(prepared)],cwd=ROOT,check=True)
            save_json(prepared/'training_profile.json',profile)

            for i,command in enumerate(commands,1):
                print(f'[2/4] Training model {i}/6',flush=True)
                subprocess.run(command,cwd=ROOT,check=True)

            validate_models(run_dir)

            save_json(run_dir/'launch_freeze.json',{'profile':profile,'artifact_sha256':{
                str(p.relative_to(run_dir)):file_hash(p) for p in run_dir.rglob('*') if p.is_file()}})

        print('[3/4] Verifying saved results' if target.exists() else '[3/4] Predicting and evaluating frozen models',flush=True)

        if not target.exists():
            subprocess.run([sys.executable,'-B',str(ROOT/'evaluate.py'),'--run-name',run_name,
                '--models-dir',str(run_dir.parent),'--output-dir',str(target),
                '--run-kind','verification' if 'smoke' in run_name.lower() else args.run_kind or 'experiment'],cwd=ROOT,check=True)

        validate_results(run_dir,target)
        save_json(state,{'run_name':run_name})
        lock.unlink()

        lock=None

        print('[4/4] Results ready: '+str(target), flush=True)

        if not args.no_ui: dashboard(run_name, args.port, args.headless)
    except KeyboardInterrupt:
        print('\nStopped. Completed artifacts are preserved.')
    except (OSError,ValueError,RuntimeError,KeyError,ImportError,subprocess.CalledProcessError) as error:
        parser.exit(1,f'Launch failed: {error}\n')
    finally:
        if lock is not None: lock.unlink(missing_ok=True)


if __name__=='__main__':
    main()
