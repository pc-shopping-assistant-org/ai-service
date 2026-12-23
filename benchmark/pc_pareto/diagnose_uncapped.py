"""Diagnose the raised-cap real-catalog gap: does Pareto remove the OFF optimum, or does the search stop early?

Re-runs OFF (about 4 minutes), checks which OFF-best parts are absent from the ON pools, and scores the build
with each absent part replaced by a pool member that dominates it. Output is saved in results/diagnose_uncapped.txt.

    PYTHONPATH=. uv run python -m benchmark.pc_pareto.diagnose_uncapped
"""
from ai_service.application.ports.hardware import ComponentCategory as C
from ai_service.capabilities.pc_builder.optimizer import (
    DeterministicPCOptimizer,
    calculate_power_estimate,
    check_compatibility_status,
    score_build,
)
from ai_service.capabilities.pc_builder.profiles import get_profile_spec
from ai_service.capabilities.pc_builder.pruning import dominates
from ai_service.capabilities.pc_builder.schemas import BuildObjective as O
from ai_service.capabilities.pc_builder.schemas import UseCaseProfile as U

from . import datasets as ds

P=U.GAMING_1440P; spec=get_profile_spec(P); B=25_000_000
cat=ds.proxy_scores(ds.real_catalog()); con=ds.make_constraints(P,B)
on=DeterministicPCOptimizer(enable_pruning=True,max_evaluations=30_000_000).optimize(con,cat)
byid={p.id:p for p in cat}
pool={c:{i for i in ids} for c,ids in on.search_trace.pool_variant_ids.items()}
off=DeterministicPCOptimizer(enable_pruning=False,max_evaluations=30_000_000).optimize(con,cat)
print('on',on.builds[O.PERFORMANCE].objective_score,'off',off.builds[O.PERFORMANCE].objective_score, off.candidates_evaluated)
best=off.builds[O.PERFORMANCE].parts
def evalp(parts):
    pw=calculate_power_estimate({C.CPU:parts[C.CPU],C.GPU:parts[C.GPU]},P)
    ok=check_compatibility_status(parts,pw.minimum_capacity_watts).value
    tot=sum(p.price for p in parts.values())
    return ok,tot,score_build(parts,O.PERFORMANCE,P,B,pw,None,total_spending=tot,profile_spec=spec).total_score
print('off best',evalp(best))
for cat_,part in best.items():
    print(cat_.value,'in on-pool:', part.id in pool[cat_])
    if part.id not in pool[cat_]:
        for i in pool[cat_]:
            c=byid[i]
            if all(True for _ in [0]) and any(dominates(c,part,P,o,profile_spec=spec) for o in O):
                alt=dict(best); alt[cat_]=c; print('  swap ->',c.price,'vs',part.price,evalp(alt)); break
# does the on-pool contain a build as good? best on-result
print('on best',evalp(on.builds[O.PERFORMANCE].parts))
