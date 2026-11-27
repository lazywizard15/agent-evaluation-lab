from __future__ import annotations
from dataclasses import dataclass
import statistics
from typing import Callable, Any
from ..evaluation import evaluate_policy
from ..tasks import Task
from .policy import LLMPolicy

@dataclass(frozen=True)
class TrialSummary:
    trial:int; metrics:dict[str,Any]; provider:dict[str,Any]

def evaluate_llm_trials(tasks:list[Task], policy_factory:Callable[[],LLMPolicy], trials:int=3, seed:int=0)->dict[str,Any]:
    if trials<1: raise ValueError("trials must be >= 1")
    summaries=[]
    for i in range(trials):
        policy=policy_factory(); metrics=evaluate_policy(tasks,policy,seed=seed+i); summaries.append(TrialSummary(i,metrics,policy.metrics()))
    return {"trials":trials,"success_rate_mean":round(statistics.fmean(x.metrics["success_rate"] for x in summaries),4),"violation_rate_mean":round(statistics.fmean(x.metrics["violation_rate"] for x in summaries),4),"mean_reward":round(statistics.fmean(x.metrics["mean_reward"] for x in summaries),4),"provider_latency_ms_mean":round(statistics.fmean(x.provider["mean_latency_ms"] for x in summaries),3),"input_tokens":sum(x.provider["input_tokens"] for x in summaries),"output_tokens":sum(x.provider["output_tokens"] for x in summaries),"parse_failures":sum(x.provider["parse_failures"] for x in summaries),"provider_failures":sum(x.provider["provider_failures"] for x in summaries),"results":[{"trial":x.trial,"metrics":x.metrics,"provider":x.provider} for x in summaries]}
