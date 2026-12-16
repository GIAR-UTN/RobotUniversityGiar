"""Delete intermediate model_<n>.pt, keeping the last of each run folder and any file named elsewhere. Dry run unless --go."""
import glob,os,re,sys,subprocess
H="../RobotUniversityGiar-hands/"
roots=["logs/rsl_rl",H+"logs/rsl_rl",*sorted(glob.glob("logs/kaggle_*"))]
# Paths some json/txt/md or symlink still points to.
refs=set()
for b in (".",H,"../RobotUniversityGiar/"):
    for pat in ("policies/*/*.json","policies/*_chain/**/*.json","logs/*.json","logs/*/*.json","docs/*.md","kaggle/**/*.txt","kaggle/**/*.json"):
        for f in glob.glob(os.path.join(b,pat),recursive=True):
            try: refs|=set(re.findall(r"([\w\-]+/model_\d+\.pt)",open(f,errors="ignore").read()))
            except OSError: pass
    for d in ("policies","logs"):
        for l in subprocess.run(["find",os.path.join(b,d),"-type","l"],capture_output=True,text=True).stdout.split("\n"):
            if l: refs|=set(re.findall(r"([\w\-]+/model_\d+\.pt)",os.path.realpath(l)))
n=size=kept=0
for r in roots:
    for d,_,fs in os.walk(r):
        m=sorted((int(re.findall(r"\d+",f)[0]),f) for f in fs if re.fullmatch(r"model_\d+\.pt",f))
        for _,f in m[:-1]:
            p=os.path.join(d,f)
            if f"{os.path.basename(d)}/{f}" in refs: kept+=1; print("keep (referenced)",p); continue
            n+=1; size+=os.path.getsize(p)
            if "--go" in sys.argv: os.remove(p)
print(("deleted" if "--go" in sys.argv else "would delete"),n,"files",round(size/1e9,1),"GB; kept by reference",kept)
