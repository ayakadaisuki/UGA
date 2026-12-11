"""Reproducible onedir build, using only this project's virtual environment."""
import importlib.metadata as md
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    licenses=ROOT/'third_party'/'runtime';licenses.mkdir(parents=True,exist_ok=True)
    for dist in md.distributions():
        for f in dist.files or ():
            if any(word in f.name.lower() for word in ('license','notice','copying')) and f.suffix.lower() in ('','.txt','.md','.apache','.bsd'):
                src=Path(dist.locate_file(f))
                if src.is_file():
                    dest=licenses/(dist.metadata['Name']+'-'+f.name)
                    shutil.copy2(src,dest)
    python=Path(sys.base_prefix)
    for source,name in ((python/'LICENSE.txt','Python-LICENSE.txt'),(python/'tcl/tcl8.6/license.terms','Tcl-LICENSE.txt'),(python/'tcl/tk8.6/license.terms','Tk-LICENSE.txt')):
        if source.is_file():shutil.copy2(source,licenses/name)
    log=ROOT/'artifacts'/'build-portable.log';log.parent.mkdir(exist_ok=True)
    command=[sys.executable,'-m','PyInstaller','--noconfirm','--clean','--onedir','--console','--hide-console','hide-early',
             '--name','UGA-Harness','--paths',str(ROOT),'--distpath',str(ROOT/'dist'),'--workpath',str(ROOT/'build/portable'),
             '--specpath',str(ROOT/'build')]
    for source,target in (('data','data'),('tools/quest-ocr.ps1','tools'),
                          ('tools/bgi-harness','tools/bgi-harness'),('third_party','third_party')):
        command+=['--add-data',str(ROOT/source)+';'+target]
    command.append(str(ROOT/'scripts/portable_harness.py'))
    with log.open('w',encoding='utf-8') as stream:
        result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=False)
    print(f'Build exit={result.returncode}; log={log}')
    if result.returncode==0:print(ROOT/'dist/UGA-Harness/UGA-Harness.exe')
    return result.returncode

if __name__=='__main__':raise SystemExit(main())
