"""One-command,credential-isolated development verification:python -m dev_verify --all."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parent
SECRET_NAMES=('LLM_API_KEY','QDRANT_API_KEY','OPENAI_API_KEY','API_KEY','JWT_SECRET','JWT_SECRET_KEY','RAPHAEL_MFA_ENCRYPTION_KEY','RAPHAEL_BACKUP_ENCRYPTION_KEY','RAPHAEL_DOCUMENT_ENCRYPTION_KEY','RAPHAEL_DATABASE_ENCRYPTION_KEY')
SERVICE_NAMES=SECRET_NAMES+('LLM_BASE_URL','LLM_MODEL','QDRANT_URL','RAPHAEL_ALLOW_LOCAL_LLM')

def isolated_environment(source=None):
    env=dict(os.environ if source is None else source)
    for name in list(env):
        if name in SERVICE_NAMES or name.startswith(('RAPHAEL_','GIT_')) or name in ('DATABASE_URL','EMBED_MODEL','EMBED_DIM','STATIC_PATH'):env.pop(name,None)
    env.update(PYTHONDONTWRITEBYTECODE='1',RAPHAEL_VERIFY_CLAIMS='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    return env

def source_snapshot(root=ROOT):
    """Observe the checked-out commit and visible changes without exposing paths.

    Ignored files and edits restored between the observations are not attested.
    A missing Git checkout must not be treated as exact-source release evidence.
    """
    env={key:value for key,value in os.environ.items() if not key.startswith('GIT_')}
    env.update(GIT_NO_REPLACE_OBJECTS='1',GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL=os.devnull)
    try:
        def git(*args):
            return subprocess.check_output(['git','-c','core.fsmonitor=false','-c','core.filemode=true','-c','core.ignorestat=false',*args],cwd=root,env=env,
                                           stderr=subprocess.DEVNULL,timeout=15)
        if Path(os.fsdecode(git('rev-parse','--show-toplevel')).strip()).resolve()!=Path(root).resolve():
            raise ValueError('not repository root')
        commit=git('rev-parse','--verify','HEAD').decode('ascii').strip()
        if not re.fullmatch(r'[0-9a-f]{40}',commit):raise ValueError('invalid HEAD')
        # Index flags can cause Git status to suppress tracked edits or omit tests.
        index=git('ls-files','-v','-z').split(b'\0')
        normal_index=all(entry.startswith(b'H ') for entry in index if entry)
        no_replacements=not git('replace','-l')
        tracked_clean=not git('status','--porcelain=v1','--untracked-files=no','--ignore-submodules=none')
        # Do not trust per-user or per-checkout excludes. Only repository ignore
        # patterns are considered; generated ignored outputs are not attested.
        no_untracked=not git('ls-files','--others','--exclude-per-directory=.gitignore','-z')
        clean=normal_index and no_replacements and tracked_clean and no_untracked
        # Avoid accepting a checkout that changed while the status was sampled.
        if git('rev-parse','--verify','HEAD').decode('ascii').strip()!=commit:
            raise ValueError('HEAD changed during observation')
        return {'commit':commit,'clean':clean}
    except (OSError,subprocess.SubprocessError,ValueError):
        return {'commit':None,'clean':False}

def counts(output):
    result={}
    unit=re.search(r'Ran (\d+) tests?',output)
    if unit:result['tests']=int(unit[1])
    for key in ('tests','pass','fail','skipped'):
        match=re.search(r'(?:ℹ|#) '+key+r' (\d+)',output)
        if match:result[key]=int(match[1])
    skips=re.search(r'skipped=(\d+)',output)
    if skips:result['skipped']=int(skips[1])
    return result

def execute(name,command,env,directory,timeout=600):
    started=time.monotonic();path=directory/(name+'.log')
    secrets=[os.environ.get(key,'') for key in SECRET_NAMES if len(os.environ.get(key,''))>8]
    with tempfile.TemporaryFile() as stream:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=os.name!='nt')
        timed_out=False
        try:process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out=True
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            else:os.killpg(process.pid,signal.SIGKILL)
            process.wait()
        stream.seek(0);output=stream.read().decode('utf-8',errors='replace')
    for value in secrets:output=output.replace(value,'[REDACTED]')
    path.write_text(output,encoding='utf-8')
    return dict(name=name,status='failed' if process.returncode or timed_out else 'passed',exit_code=process.returncode,timeout=timed_out,duration_seconds=round(time.monotonic()-started,3),counts=counts(output),log=str(path))

def write_report(directory,report):
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=directory,delete=False) as stream:
        temporary=Path(stream.name)
        json.dump(report,stream,indent=2)
        stream.write('\n')
    try:
        temporary.replace(directory/'results.json')
    finally:
        temporary.unlink(missing_ok=True)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all',action='store_true',help='Run all locally supported checks;does not enable paid/live services.')
    parser.add_argument('--live',action='store_true',help='Explicitly run actual development OpenAI/Qdrant/Chromium checks using existing bindings.')
    parser.add_argument('--require-browser',action='store_true')
    parser.add_argument('--require-clean-source',action='store_true',help='Fail if the observed Git checkout is dirty, unknown or changes.')
    parser.add_argument('--expected-source',help='Exact checkout SHA expected by the CI runner.')
    parser.add_argument('--output',type=Path,help='New or existing results directory outside patient databases.')
    args=parser.parse_args(argv)
    source_start=source_snapshot()
    directory=(args.output or Path(tempfile.mkdtemp(prefix='raphael-verification-'))).resolve();directory.mkdir(parents=True,exist_ok=True)
    # Replace any previous final result with an explicitly non-passing marker.
    # A cancelled rerun in this directory must not leave old passing evidence.
    write_report(directory,{'schema_version':1,'status':'in_progress','checks':[],
                            'clinical_validation':False,'production_data_used':False})
    env=isolated_environment();checks=[]
    env['RAPHAEL_VISUAL_OUTPUT']=str(directory/'browser-screenshots')
    def run(name,command,available=True,reason=None,required=True,timeout=600):
        if available:checks.append(execute(name,command,env,directory,timeout))
        else:checks.append(dict(name=name,status='failed' if required else 'skipped',reason=reason))
        print(checks[-1]['name']+': '+checks[-1]['status'],flush=True)
    run('python',[sys.executable,'-m','unittest','discover','-s','tests','-v'])
    run('frontend',['node','--test',*[str(p.relative_to(ROOT)) for p in sorted((ROOT/'tests').glob('*.test.cjs'))]],bool(shutil.which('node')),'Node is unavailable.')
    browser=bool(shutil.which('chromium') or os.getenv('CHROMIUM_EXECUTABLE'))
    run('chromium',[sys.executable,'-m','unittest','discover','-s','e2e','-v'],browser,'Install Playwright and Chromium;set CHROMIUM_EXECUTABLE.',args.require_browser)
    run('mobile-structure',[sys.executable,'mobile/scripts/project_audit.py'])
    run('mobile-tests',[sys.executable,'-m','unittest','discover','-s','mobile/tests','-v'])
    run('traceability',[sys.executable,'-m','scripts.build_engineering_ledger','--check'])
    run('platform-acceptance',[sys.executable,'-m','scripts.build_platform_acceptance','--check'])
    run('protected-runtime',[sys.executable,'-m','scripts.verify_protected_runtime','--output',str(directory/'protected-runtime.json'),*(['--encrypted-database'] if sys.platform=='linux' else [])],os.name=='posix','Private-key file verification requires POSIX;not run on this host.',False,120)
    run('safety-evaluation',[sys.executable,'-m','eval.safety_eval','--output',str(directory/'safety-evaluation.json')])
    native=platform.system()=='Darwin' and bool(shutil.which('xcodebuild')) and bool(os.getenv('RAPHAEL_SIMULATOR_DESTINATION'))
    run('ios-native',['bash','mobile/scripts/native_checks.sh'],native,'macOS,Xcode and RAPHAEL_SIMULATOR_DESTINATION required;no native build ran.',False,1800)
    if args.live:
        needed=('LLM_API_KEY','LLM_BASE_URL','LLM_MODEL','QDRANT_URL','QDRANT_API_KEY')
        if not all(os.getenv(k) for k in needed):checks.append(dict(name='live-services',status='failed',reason='One or more secure development provider bindings are absent;no request made.'))
        else:
            from curated_manifest import configured_receipt
            try:configured_receipt()
            except ValueError:checks.append(dict(name='live-services',status='failed',reason='Reviewed curated manifest path or pinned receipt is absent or invalid;no request made.'))
            else:
                live_env=dict(os.environ,RAPHAEL_EMBEDDING_BACKEND='openai',RAPHAEL_STREAM_EVIDENCE_BACKEND='qdrant',RAPHAEL_VERIFY_CLAIMS='1',EMBED_DIM='384')
                checks.append(execute('live-services',[sys.executable,'-m','scripts.verify_live_medical','--live','--output',str(directory/'live-result.json')],live_env,directory,300))
    else:checks.append(dict(name='live-services',status='skipped',reason='Requires explicit --live;no provider credentials transmitted. Historical live evidence is not rerun evidence.'))
    checks.append(dict(name='dependency-advisory-audit',status='skipped',reason='Separate CI pip-audit gate queries advisory databases;no fresh audit implied by local tests.'))
    source_end=source_snapshot()
    if args.require_clean_source or args.expected_source:
        clean=(source_start==source_end and source_start.get('clean') is True
               and source_start.get('commit') is not None and
               (args.expected_source is None or source_start['commit']==args.expected_source))
        checks.append(dict(name='source-identity',status='passed' if clean else 'failed'))
    report=dict(schema_version=1,source_identity={'start':source_start,'end':source_end},generated_at=datetime.now(timezone.utc).isoformat(),platform=platform.system(),python=platform.python_version(),status='failed' if any(c['status']=='failed' for c in checks) else 'passed',checks=checks,clinical_validation=False,production_data_used=False)
    write_report(directory,report)
    print(json.dumps({'status':report['status'],'passed':sum(c['status']=='passed' for c in checks),'failed':sum(c['status']=='failed' for c in checks),'skipped':sum(c['status']=='skipped' for c in checks),'report':str(directory/'results.json')}))
    return int(report['status']=='failed')
if __name__=='__main__':raise SystemExit(main())
