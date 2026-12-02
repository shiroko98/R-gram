import json,subprocess,time,os
from pathlib import Path
ROOT=Path("/mnt/data/Codes/perf")
OUT=ROOT/"rgram/runs/onsite_case_20261111"
OUT.mkdir(exist_ok=True)
STATE=OUT/"validation_status.json"
def update(**fields):
    data=dict(time=time.time(),**fields);tmp=STATE.with_suffix(".tmp");tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(STATE)
try:
    while True:
        checks={str(i):subprocess.check_output(["npu-smi","info","-t","proc-mem","-i",str(i),"-c","0"],text=True) for i in (6,7)}
        if all("No process" in x for x in checks.values()):break
        update(status="waiting_for_idle",devices=[6,7],process_reports=checks);time.sleep(15)
    (OUT/"idle_preflight.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2))
    commands=[("sample",["/root/miniconda3/envs/rgram/bin/python","rgram/tools/preview_sample.py","--index","0"]),
        ("base",["bash","rgram/run_base.sh","--devices","6,7","--output-root",str(OUT)]),
        ("rgram",["bash","rgram/run_rgram.sh","--devices","6,7","--output-root",str(OUT)]),
        ("review",["/root/miniconda3/envs/rgram/bin/python","rgram/tools/review_run.py","--output-root",str(OUT)])]
    for phase,cmd in commands:
        update(status="running",phase=phase,command=cmd,devices=[6,7])
        with (OUT/(phase+"_console.log")).open("w") as log:
            result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f"{phase} exited {result.returncode}")
    update(status="complete",devices=[6,7],review=str(OUT/"case_review.json"))
except BaseException as e:
    update(status="failed",error=repr(e));raise
