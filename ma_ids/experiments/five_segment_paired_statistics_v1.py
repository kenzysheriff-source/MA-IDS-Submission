"""Paired, campaign-level hypothesis tests for five-segment isolated vs FL.

Never treat multiple windows, agents, or seeds from one attack as independent.
F1 desired > 0, FPR desired < 0, restricted TTD desired < 0.
Exact sign-flip permutation is the primary paired test (two-sided, Holm).
Paired t-test is a secondary, assumption-sensitive result if SciPy exists.
Mann–Whitney U is NOT valid for paired episodes and is never run here.
"""
from __future__ import annotations
import itertools,math,random
from statistics import mean,stdev

def sign_flip_p(differences,seed=93):
 d=[float(x) for x in differences]
 if len(d)<6 or any(not math.isfinite(x) for x in d):
  return None
 observed=abs(mean(d))
 if observed==0:return 1.0
 if len(d)<=17:
  n=0;extreme=0
  for flip in itertools.product((-1,1),repeat=len(d)):
   sample=abs(sum(a*b for a,b in zip(d,flip))/len(d))
   extreme+=int(sample>=observed-1e-12)
   n+=1
  return extreme/n
 rng=random.Random(seed)
 exceed=0;n=30000
 for _ in range(n):
  value=abs(sum(x*(1 if rng.getrandbits(1) else -1) for x in d)/len(d))
  exceed+=int(value>=observed-1e-12)
 return (exceed+1)/(n+1)

def bootstrap_ci(differences,seed=1729,iterations=5000):
 d=[float(x) for x in differences]
 if len(d)<6:return None
 rng=random.Random(seed)
 samples=[]
 n=len(d)
 for _ in range(iterations):
  samples.append(sum(d[rng.randrange(n)] for __ in range(n))/n)
 samples.sort()
 return [samples[int(.025*(iterations-1))],
         samples[int(.975*(iterations-1))]]

def holm(pvalues):
 # Holm familywise correction. A missing test is not a success.
 valid=sorted(((k,p) for k,p in pvalues.items() if p is not None),key=lambda x:x[1])
 out={key:None for key in pvalues}
 prev=0.
 for j,(key,p) in enumerate(valid):
  prev=max(prev,min(1.,p*(len(valid)-j)))
  out[key]=prev
 return out

def assess(paired_campaigns,alpha=.05):
 """Input is one independent campaign record per row with three deltas.

 No hypothesis can be certified until there are at least six independently
 attested campaigns with finite estimands and complete TTD follow-up.
 """
 if not 0<alpha<.5:raise ValueError("Invalid preregistered alpha")
 ids=[r["campaign_id"] for r in paired_campaigns]
 if len(ids)!=len(set(ids)):raise ValueError("Repeated independent campaign ID")
 directions={"f1":"greater","fpr":"less","restricted_ttd":"less"}
 analysis={}
 for key,direction in directions.items():
  fields=[f"delta_{key}" in row and row[f"delta_{key}"] is not None
          for row in paired_campaigns]
  values=[float(row[f"delta_{key}"]) for row in paired_campaigns] if all(fields) else []
  if len(values)<6 or any(not math.isfinite(v) for v in values):
   analysis[key]={"status":"INSUFFICIENT_INDEPENDENT_CAMPAIGN_EVIDENCE",
       "sample_count":len(values),"direction":direction,"primary_p_two_sided":None}
   continue
  p=sign_flip_p(values)
  ci=bootstrap_ci(values)
  sample={"status":"PAIRED_CAMPAIGN_STATISTICS_RECORDED",
    "sample_count":len(values),"direction":direction,
    "mean_paired_difference":mean(values),"bootstrap_95_percent_ci":ci,
    "primary_method":"two-sided paired sign-flip randomization test",
    "primary_p_two_sided":p,
    "assumption":"exchangeability/symmetry of paired signs and genuinely independent campaign units",
    "mann_whitney_u_applied":False}
  try:
   from scipy.stats import ttest_1samp
   t=ttest_1samp(values,0)
   sample["secondary_paired_t_test_p_two_sided"]=float(t.pvalue) if math.isfinite(t.pvalue) else None
   sample["secondary_paired_t_test_t"]=float(t.statistic) if math.isfinite(t.statistic) else None
   sample["secondary_t_assumption"]="campaign differences approximately normal; exploratory diagnostic"
  except ImportError:
   sample["secondary_paired_t_test_p_two_sided"]=None
   sample["secondary_t_assumption"]="SciPy not installed"
  analysis[key]=sample
 adjusted=holm({k:v["primary_p_two_sided"] for k,v in analysis.items()})
 for key,item in analysis.items():
  item["holm_adjusted_p"]=adjusted[key]
  mu=item.get("mean_paired_difference")
  ci=item.get("bootstrap_95_percent_ci")
  favorable=mu is not None and (mu>0 if item["direction"]=="greater" else mu<0)
  ci_good=(ci is not None and
      (ci[0]>0 if item["direction"]=="greater" else ci[1]<0))
  item["superiority_supported"]=bool(favorable and ci_good and
      adjusted[key] is not None and adjusted[key]<alpha)
 return {"schema":"maids_five_segment_campaign_paired_statistics_v1",
   "alpha":alpha,"number_of_unique_campaigns":len(ids),
   "tests":analysis,
   "all_three_primary_metrics_supported":all(v["superiority_supported"] for v in analysis.values()),
   "interpretation":"Not valid for repeated windows/seeds; only independent attested campaign units",
   "limitations":["Two-sided primary paired sign-flip test requires sign-exchangeability; not a general causal proof",
    "Bootstrap uncertainty is at independent campaign level",
    "Paired t-test is supplementary and requires suitable differences",
    "Mann–Whitney U would discard pairing and is not used",
    "Six significant campaigns does not automatically establish external site generalization"]}
