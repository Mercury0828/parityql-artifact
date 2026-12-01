#!/bin/bash
# tools/wsl/m1_timed.sh <tag> <threads> <beta_MiB> <cell:W>...   (timed: hold a machine-wide lock with notes)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ -f ~/.pqlenv ] && source ~/.pqlenv
export PYTHONPATH=. OMP_NUM_THREADS=$2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# pinning : with PIN_CPUS (e.g. 0,2,4,6,8,10,12,14 = one logical CPU per P-core, no SMT sibling) the whole
# process is restricted to those CPUs and OpenMP binds one thread per CPU; both methods run in the same process.
if [ -n "$PIN_CPUS" ]; then export OMP_PROC_BIND=close OMP_PLACES=threads; PIN="taskset -c $PIN_CPUS"; else PIN=""; fi
$PIN python -m pql.m1_timed "$@" 2>&1 | python3 -u -c '
import sys,json
for l in sys.stdin:
    try: r=json.loads(l)
    except Exception: print(l.rstrip(), flush=True); continue
    if "median" not in r: print(l.rstrip(), flush=True); continue
    m=r["median"]
    print("%-12s %s B2 %s %s hs%s | registered (kernel-only B2): v4-v7 x%.2f [%.2f,%.2f] v3 x%.2f A5 x%.2f conv x%.2f | DEPLOYMENT: v7/v6 x%.2f  %s [%.0fs]"%(r["cell"],r["wl"],r.get("b2_kernel"),r.get("b2_order"),r.get("b2_hs"),r.get("gain_v6_b2kernel",r.get("gain_v5_b2kernel",r.get("gain_v4_b2kernel",0))),*r.get("ci_v6_b2kernel",r.get("ci_v5_b2kernel",r.get("ci_v4_b2kernel",[0,0]))),r.get("gain_v3_b2kernel",0),r.get("gain_pql_b2kernel",0),r.get("gain_conv_b2kernel",0),r.get("gain_v7",r.get("gain_v6",r.get("gain_v5",r.get("gain_v4",0)))),{k:round(v,4) for k,v in m.items()},r["wall"]), flush=True)
'
