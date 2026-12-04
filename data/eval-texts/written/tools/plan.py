"""Regenerate the 'Written so far' table of PLAN.md from the jsonl files,
and append subject lines given on stdin (one per line) to the subjects list."""
import json, glob, os, sys, re
D="/home/iy/Projets/wpt-llm/data/eval-texts/written"
K=["encyclopedic","explanation","story","letter","essay","practical","dialogue","code"]
L=["fr","en","es","de","zh","ko","ja","pt","ar"]
rows=["| Lang | "+" | ".join(K)+" | total |","|"+"------|"*(len(K)+2)]
tb=tn=0
for l in L:
    p=f"{D}/{l}.jsonl"
    if not os.path.exists(p): continue
    c={}
    for line in open(p,encoding="utf-8"):
        r=json.loads(line); b=len(r["text"].encode()); c.setdefault(r["kind"],[0,0]); c[r["kind"]][0]+=b; c[r["kind"]][1]+=1
    cells=[f"{c[k][0]:,} ({c[k][1]})" if k in c else "" for k in K]
    b=sum(v[0] for v in c.values()); n=sum(v[1] for v in c.values()); tb+=b; tn+=n
    rows.append(f"| {l} | "+" | ".join(cells)+f" | {b:,} ({n}) |")
rows.append(f"\nAll languages: {tb:,} bytes in {tn} texts.")
s=open(f"{D}/PLAN.md",encoding="utf-8").read()
s=re.sub(r"\| Lang \| encyclopedic.*?(?=\n## Subjects)", "\n".join(rows)+"\n", s, flags=re.S)
extra=sys.stdin.read().strip()
if extra: s=s.rstrip("\n")+"\n"+extra+"\n"
open(f"{D}/PLAN.md","w",encoding="utf-8").write(s)
print("\n".join(rows))
