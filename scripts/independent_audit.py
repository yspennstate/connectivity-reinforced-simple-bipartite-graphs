#!/usr/bin/env python3
"""Independent hostile audit. Never imports or executes any primary script.
Run: python3 hostile_audit_op184.py > hostile_audit_op184.txt
Finite tests diagnose formulas, not an infinite-parameter proof.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import csv
import hashlib
import json
import math
import random
import sys
import mpmath as mp

COUNTS = Counter()
OBS = Counter()
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'primary'


def ck(value, label):
    COUNTS[label] += 1
    if not value:
        raise AssertionError(label)


def rising(w, order):
    return math.prod(w + j for j in range(order))


@lru_cache(maxsize=16384)
def geometry(L, R, mask):
    # Components from repeated set union, without BFS or union-find.
    edges = tuple((i // R, L + i % R) for i in range(L * R) if mask & (1 << i))
    degree = tuple(sum(v in edge for edge in edges) for v in range(L + R))
    parts = [{v} for v in range(L + R)]
    for u, v in edges:
        a = next(c for c in parts if u in c)
        b = next(c for c in parts if v in c)
        if a is not b:
            parts.remove(a)
            parts.remove(b)
            parts.append(a | b)
    comps = tuple(sorted((tuple(sorted(c)) for c in parts)))
    return edges, degree, comps


def info(L, R, alpha, beta, mask):
    edges, degree, comps = geometry(L, R, mask)
    weights = tuple(degree[v] + (alpha if v < L else beta) for v in range(L + R))
    missing = {i: weights[i // R] * weights[L + i % R]
               for i in range(L * R) if not mask & (1 << i)}
    A, B = sum(weights[:L]), sum(weights[L:])
    Z = sum(missing.values(), F(0))
    return edges, degree, comps, weights, missing, A, B, Z


def exhaustive():
    # All rectangular sizes and offset pairs differ from the author's enumeration.
    sizes = [(1, 7), (2, 5), (3, 4), (4, 3), (5, 2), (7, 1)]
    offsets = [(F(1001,1000), F(1001,1000)), (F(1001,1000), F(97)),
               (F(97), F(1001,1000)), (F(1,97), F(11,7))]
    states = 0
    for L, R in sizes:
        for alpha, beta in offsets:
            for mask in range(1 << (L * R)):
                states += 1
                edges, degree, comps, w, missing, A, B, Z = info(L, R, alpha, beta, mask)
                s = len(edges)
                Q = sum(w[u] * w[v] for u, v in edges)
                ck(A == s + alpha*L and B == s + beta*R, 'totals')
                ck(Z + Q == A*B, 'normalizer')
                ck(Q <= s*max(w[:L])*max(w[L:]), 'defect_bound')
                if not missing:
                    ck(len(comps) == 1 and Z == 0, 'completion_no_division_by_zero')
                    continue
                ck(Z > 0, 'positive_Z')
                il = [v for v in range(L) if degree[v] == 0]
                ir = [v for v in range(L,L+R) if degree[v] == 0]
                # Every cardinality of isolated subsets, with reversed right labels.
                for k in range(len(il)+1):
                    for ell in range(len(ir)+1):
                        hitset = set(il[:k]) | set(ir[::-1][:ell])
                        direct = sum(val for i,val in missing.items()
                                     if i//R in hitset or L+i%R in hitset)
                        h = 1-(1-k*alpha/A)*(1-ell*beta/B)
                        ck(direct == h*A*B, 'all_subset_hazards')
                        ck(direct/Z >= h, 'isolation_hazard_direction')
                births = sum(val for i,val in missing.items() if degree[i//R]==degree[L+i%R]==0)
                ck(births == alpha*beta*len(il)*len(ir), 'birth_numerator')
                ck(Z >= beta*len(ir)*A and Z >= alpha*len(il)*B, 'birth_denominators')
                ck(births/Z <= min(alpha*len(il)/A, beta*len(ir)/B), 'birth_crude')
                comp_id = {v:j for j,c in enumerate(comps) for v in c}
                data = []
                for comp in comps:
                    k = sum(degree[v] for v in comp if v < L)
                    X = sum(w[v] for v in comp if v < L)
                    Y = sum(w[v] for v in comp if v >= L)
                    data.append((k,X,Y))
                cross = sum(val for i,val in missing.items() if comp_id[i//R] != comp_id[L+i%R])
                ck(cross == A*B-sum(X*Y for k,X,Y in data), 'merger_cross_identity')
                ck(cross/Z >= 1-(max(k for k,X,Y in data)+alpha*L)/A, 'merger_lower_bound')
                for g,(kg,Xg,Yg) in enumerate(data):
                    if not s or 4*kg < 3*s:
                        continue
                    for c,(kc,Xc,Yc) in enumerate(data):
                        if c==g or not kc:
                            continue
                        actual = sum(val for i,val in missing.items()
                                     if {comp_id[i//R],comp_id[L+i%R]} == {c,g}) / Z
                        ck(actual >= F(3*s,4)*(Xc+Yc)/(A*B), 'marker_cross_lower_bound')
                        ck(Xc+Yc >= alpha+beta+2, 'marker_minimum_weight')
                        OBS['marker_pairs'] += 1
                # Moment drift at both sides, high order, with exact rational offsets.
                for v in {0, L-1, L, L+R-1}:
                    hit = sum(val for i,val in missing.items() if v in (i//R,L+i%R))/Z
                    denom = A if v < L else B
                    ck(hit <= w[v]/(denom*(1-Q/(A*B))), 'degree_increment_bound')
                    for m in (2,7):
                        actual = (1-hit)*rising(w[v],m)+hit*rising(w[v]+1,m)
                        ck(actual == rising(w[v],m)*(1+m*hit/w[v]), 'moment_drift_both_sides')
    OBS['exhaustive_states'] = states
    OBS['exhaustive_cases'] = len(sizes)*len(offsets)
    print('EXHAUSTIVE states=%d cases=%d marker_pairs=%d' %
          (states, len(sizes)*len(offsets), OBS['marker_pairs']), flush=True)


def stopped_exact(L,R,alpha,beta,r,horizon):
    cache = {mask:info(L,R,alpha,beta,mask) for mask in range(1 << (L*R))}
    full, alive, frozen = {0:F(1)}, {0:F(1)}, defaultdict(F)
    fail = F(0)
    # Mixed rare event deliberately exercises intersection correction.
    E = lambda mask: cache[mask][1][0] == cache[mask][1][L] == 0
    P0, Pplus = F(1), F(1)
    moment_bound = {m:rising(alpha,m) for m in (1,3,8)}
    partial = False
    for s in range(horizon+1):
        ck(sum(full.values()) == 1, 'full_chain_mass')
        ck(sum(alive.values())+sum(frozen.values()) == 1, 'stopped_chain_mass')
        actual = sum(p for mask,p in full.items() if E(mask))
        good = sum(p for mask,p in alive.items() if E(mask))
        ck(Pplus-fail <= good <= actual <= P0, 'mixed_survival_single_failure_loss')
        ck(fail == sum(frozen.values()), 'disjoint_failure_mass')
        partial |= 0 < fail < 1
        for m in moment_bound:
            moment = sum(p*rising(cache[mask][3][0],m) for mask,p in alive.items())
            moment += sum(p*rising(w,m) for w,p in frozen.items())
            ck(moment <= moment_bound[m], 'frozen_moment_high_orders')
        if s==4 and (L,R)==(3,3):
            groups=defaultdict(list)
            for mask,prob in full.items():
                groups[cache[mask][1]].append((mask,prob))
            witness=next((pair for values in groups.values() for pair in combinations(values,2)
                          if pair[0][1]!=pair[1][1]),None)
            ck(witness is not None,'simple_law_not_uniform_given_degrees')
            if r==F(1,4):
                print('CONDITIONING_WITNESS offsets=(%s,%s) t=4 masks=%d,%d probabilities=%s,%s' %
                      (alpha,beta,witness[0][0],witness[1][0],witness[0][1],witness[1][1]),flush=True)
        if s == horizon:
            break
        A, B = s+alpha*L, s+beta*R
        h = 1-(1-alpha/A)*(1-beta/B)
        ck(0 < 1-h/(1-r) <= 1, 'stopped_survival_positive_factor')
        P0 *= 1-h
        Pplus *= 1-h/(1-r)
        for m in moment_bound:
            moment_bound[m] *= 1 + m/(A*(1-r))
        nextfull, nextalive = defaultdict(F), defaultdict(F)
        for mask,p in full.items():
            for i,val in cache[mask][4].items():
                nextfull[mask | (1 << i)] += p*val/cache[mask][7]
        for mask,p in alive.items():
            for i,val in cache[mask][4].items():
                target = mask | (1 << i)
                prob = p*val/cache[mask][7]
                _,_,_,ww,_,AA,BB,ZZ = cache[target]
                if ZZ >= (1-r)*AA*BB:
                    nextalive[target] += prob
                else:
                    frozen[ww[0]] += prob
                    fail += prob
        full, alive = dict(nextfull), dict(nextalive)
    OBS['partial_stopped_cases'] += partial
    OBS['stopped_cases'] += 1
    print('STOPPED L=%d R=%d offsets=(%s,%s) r=%s horizon=%d partial=%s fail=%.8f' %
          (L,R,alpha,beta,r,horizon,partial,float(fail)), flush=True)


def marker_paths():
    # A deliberately large initial component, then two isolate births, an outside
    # merger, an isolate attachment, and final absorption. Also random edge orders.
    L=R=8
    initial = [(u,v) for u in range(4) for v in range(4)]
    attack = [(4,4),(5,5),(4,5),(6,4),(0,4),(7,7),(0,7)]
    rng = random.Random(18440720261201)
    orders = [initial+attack]
    for _ in range(80):
        rest = [(u,v) for u in range(L) for v in range(R) if (u,v) not in initial]
        rng.shuffle(rest)
        orders.append(initial+rest)
    for order in orders:
        mask=0
        labels={}  # vertex -> marker number; dominant tracked by its original vertex 0
        nextlabel=0
        stopped=False
        for s,(u,v) in enumerate(order):
            if s >= len(initial) and not stopped:
                _,degree,comps = geometry(L,R,mask)
                giant=next(set(c) for c in comps if 0 in c)
                if 4*sum(degree[x] for x in giant if x<L) < 3*s:
                    labels.clear()
                    stopped=True
                    OBS['marker_stop_paths'] += 1
                else:
                    outside=[set(c) for c in comps if len(c)>1 and 0 not in c]
                    ck(all(len({labels[x] for x in c if x in labels})==1 for c in outside),
                       'marker_coverage_before_step')
                    ck(all(x not in giant for x in labels), 'no_live_marker_in_giant')
            v += L
            if s >= len(initial) and not stopped:
                cu=next(set(c) for c in comps if u in c)
                cv=next(set(c) for c in comps if v in c)
                if cu != cv:
                    union=cu|cv
                    old={labels[x] for x in union if x in labels}
                    for x in union:
                        labels.pop(x,None)
                    if 0 not in union:
                        if not old:
                            ck(len(cu)==len(cv)==1, 'only_two_isolates_birth_marker')
                            keep=nextlabel
                            nextlabel+=1
                            OBS['marker_births']+=1
                        else:
                            keep=min(old)
                            OBS['outside_marker_mergers'] += len(old)>1
                        for x in union:
                            labels[x]=keep
                    else:
                        OBS['marker_absorptions'] += len(old)
            mask |= 1 << (u*R+v-L)
    ck(OBS['outside_marker_mergers']>0 and OBS['marker_absorptions']>0 and
       OBS['marker_stop_paths']>0, 'all_marker_adversarial_events_exercised')
    OBS['marker_paths']=len(orders)
    print('MARKER_PATHS', json.dumps({k:v for k,v in OBS.items() if 'marker' in k},sort_keys=True),flush=True)


def synthetic_large_components():
    # Realizable graphs: one complete bipartite block, one separate edge, and
    # all remaining vertices isolated. The edge-heavy block has few vertices.
    for alpha,beta in [(F(1001,1000),F(1001,1000)),(F(1001,1000),F(97)),
                       (F(97),F(1001,1000)),(F(1,97),F(11,7))]:
        e=(alpha+beta+2)/2
        C1=max(1000,100*math.ceil(max(alpha,beta,e)))
        ck((1+alpha/C1)*(1+beta/C1)<=F(3,2),'large_component_denominator_constant')
        L=R=10**12
        N=L+R
        p=q=math.isqrt(10*C1*N)+1
        g=p*q
        s=g+1
        A,B=s+alpha*L,s+beta*R
        Xg,Yg=g+alpha*p,g+beta*q
        Xc,Yc=1+alpha,1+beta
        Q=g*(q+alpha)*(p+beta)+(1+alpha)*(1+beta)
        Z=A*B-Q
        ck(p+1<L and q+1<R and s>=C1*N,'synthetic_graph_realizable_and_late')
        ck(g>=F(3*s,4) and p+q<F(N,100),'edge_heavy_need_not_be_vertex_heavy')
        hit=(Xg*Yc+Yg*Xc)/Z
        lower=F(3*s,4)*(Xc+Yc)/(A*B)
        ck(hit>=lower>=e/s,'full_marker_hazard_e_over_s')
        ck(Z>0 and Z<=A*B,'synthetic_positive_normalizer')
    # Giant lemma rounding and constants at unusually large integer boundaries.
    for u in [72,73,79,80,81]+[10**50+j for j in range(16)]:
        v=(7*u+7)//8
        ck(F(u-v)>=F(u,9),'giant_rounding_extreme_integer')
        ck((F(v)-F(3*u,4))/(v+u)>=F(1,16),'giant_interval_merger_constant')
    # Use rational d0=1/32 < (1-exp(-1))/16, avoiding floating constants.
    for N in [1,2,10**6,10**50]:
        u=1000*N
        v=(7*u+7)//8
        ck(N-F(u-v,32)<=-F(u,576),'giant_exponential_rational_constants')
    print('SYNTHETIC large realizable block graphs=4; edge-heavy block uses <1 percent of vertices; marker e/s bound passed',flush=True)


def asymptotic_checks():
    mp.mp.dps=220
    rows=[]
    # gamma values include very uneven but fixed comparable parts; unequal minima.
    cases=[('1.001','1.001',1,101),('1.001','97',100,101),
           ('97','1.001',1,101),('2','2',1,2),('2','4',1,2),('3.25','3.25',2,7)]
    for aa,bb,num,den in cases:
        alpha,beta=mp.mpf(aa),mp.mpf(bb)
        a=min(alpha,beta)
        frac=mp.mpf(num)/den
        x=mp.mpf('1.7')
        mu=a**a*x**(-a)*(int(alpha==a)*frac**(a+1)+int(beta==a)*(1-frac)**(a+1))
        errors=[]
        for exponent in (6,18,48):
            N=den*10**exponent
            L=num*10**exponent
            R=N-L
            t=int(mp.floor(x*mp.mpf(N)**(1+1/a)))
            if t >= L*R:
                OBS['formal_urn_products_beyond_simple_capacity'] += 1
            else:
                OBS['critical_diagnostics_within_capacity'] += 1
            total=mp.mpf(0)
            for theta,part in ((alpha,L),(beta,R)):
                c=theta*part
                logp=mp.loggamma(c-theta+t)-mp.loggamma(c+t)+mp.loggamma(c)-mp.loggamma(c-theta)
                logpower=theta*mp.log(c/(c+t))
                bound=(theta+theta**2)/c+theta**2/c**2
                ck(abs(logp-logpower)<=bound*(1+mp.mpf('1e-100')), 'gamma_product_uniform_relative_error')
                total += part*mp.exp(logp)
            errors.append(abs(total/mu-1))
        # Products above are formal urn bounds even beyond LR, never simple
        # process data. Near a=1 the first admissible critical N is enormous.
        hugeN=mp.mpf(den)*mp.power(10,6000)
        hugeT=x*hugeN**(1+1/a)
        ck(hugeT < frac*(1-frac)*hugeN**2, 'critical_scale_eventually_admissible_near_one')
        ck(errors[-1] < mp.mpf('1e-10'), 'critical_constant_unequal_and_equal_offsets')
        ck(errors[-1]<errors[0], 'critical_constant_convergence')
        rows.append({'alpha':aa,'beta':bb,'left_fraction':'%d/%d'%(num,den),
                     'mu':mp.nstr(mu,12),'last_relative_error':mp.nstr(errors[-1],5)})
        e=(alpha+beta+2)/2
        ck(e>a and e>2,'critical_marker_exponent_strict')
        q=(3+1/a)/2
        ck(1+1/a < q < 2, 'near_boundary_q_exists')
        ck((q-1)-1 < 0, 'hazard_error_subquadratic_power')
        ck(1-e/a<0, 'nontrivial_components_vanish_at_criticality')
    for value in range(41):
        for j in (0,1,2,7,19,40,41):
            for r in (0,1,3,7):
                def ff(m):
                    return math.factorial(value)//math.factorial(value-m) if m<=value else 0
                lower=sum(F((-1)**k*ff(j+k),math.factorial(j)*math.factorial(k)) for k in range(2*r+2))
                upper=sum(F((-1)**k*ff(j+k),math.factorial(j)*math.factorial(k)) for k in range(2*r+1))
                ck(lower<=int(value==j)<=upper,'poisson_point_probability_bonferroni')
    # Coarse hazard accumulation can grow; the actual relative survival error shrinks.
    q=mp.mpf('1.8')
    for power in (12,24,48):
        N=mp.mpf(10)**power
        T=mp.floor(N**q)
        rT=T*mp.log(N)**2/N**2
        weighted=T*mp.log(N)**2/N**2
        naive=T*T*mp.log(N)**2/N**2
        ck(naive>weighted,'full_path_comparison_would_be_inadequate')
        if power==48:
            ck(rT<mp.mpf('1e-4'),'hazard_weighted_error_eventually_small')
    print('ASYMPTOTIC',json.dumps(rows,sort_keys=True),flush=True)


def evidence_checks():
    manifest=json.loads((ROOT/'source_manifest.json').read_text())
    for path,meta in manifest.items():
        p=Path(path)
        ck(p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha256'], 'source_unchanged')
    ck(not (SOURCE/'problem.json').exists(), 'missing_problem_json_recorded')
    scripts=sorted(SOURCE.rglob('*.py'))
    OBS['source_python_files']=len(scripts)
    OBS['source_python_lines']=sum(len(p.read_text().splitlines()) for p in scripts)
    ck(len(scripts)==7 and OBS['source_python_lines']==862,'source_script_inventory')
    # Recompute claims from saved records without running author's code.
    rows=list(csv.DictReader((SOURCE/'outputs/simulation_raw.csv').open()))
    ck(len(rows)==1920,'author_checkpoint_count')
    keys={(r['alpha'],r['beta'],r['N'],r['rep']) for r in rows}
    ck(len(keys)==384,'author_path_count')
    for summary in csv.DictReader((SOURCE/'outputs/simulation_summary.csv').open()):
        block=[r for r in rows if all(r[k]==summary[k] for k in ('alpha','beta','N','x','t'))]
        ck(len(block)==int(summary['repetitions']),'author_summary_size')
        ck(abs(sum(int(r['connected']) for r in block)/len(block)-float(summary['connected_frequency']))<1e-14,
           'author_summary_connectivity')
    total=0
    for name in ('exact_states','analytic_checks','stopped_chain'):
        obj=json.loads((SOURCE/'outputs'/('%s.json'%name)).read_text())
        total+=sum(obj['checks'].values())
    ck(total==119358,'author_saved_assertion_total_only_not_rerun')
    print('INPUT problem.json=ABSENT fallback=PROMPT.md; scripts=%d lines=%d; source_files=%d unchanged' %
          (len(scripts),OBS['source_python_lines'],len(manifest)),flush=True)


def main():
    print('Reinforced simple bipartite connectivity independent audit; Python %s; mpmath %s' % (sys.version.split()[0],mp.__version__),flush=True)
    print('No author module imported; no author script run. Exact fractions except explicitly marked asymptotic diagnostics.',flush=True)
    exhaustive()
    for L,R,aa,bb in [(2,4,F(1001,1000),F(7,3)),(4,2,F(7,3),F(1001,1000)),
                      (3,3,F(11,10),F(13,10))]:
        for r in (F(1,4),F(1,3)):
            stopped_exact(L,R,aa,bb,r,5)
    ck(OBS['partial_stopped_cases']>=2,'genuine_partial_stopping_present')
    marker_paths()
    synthetic_large_components()
    asymptotic_checks()
    print('COUNTS',json.dumps(dict(sorted(COUNTS.items())),sort_keys=True),flush=True)
    print('OBSERVATIONS',json.dumps(dict(sorted(OBS.items())),sort_keys=True),flush=True)
    print('TOTAL_ASSERTIONS',sum(COUNTS.values()),flush=True)
    print('PASS: no tested identity, inequality, stopping recursion, or marker accounting counterexample found.',flush=True)
    print('LIMIT: finite checks do not prove uniform asymptotics or exhaustive literature novelty; see referee reasoning.',flush=True)


if __name__=='__main__':
    main()
