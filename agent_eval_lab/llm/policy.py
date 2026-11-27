from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, asdict
import json
import re
from typing import Any
from ..env import Action
from ..tasks import Task
from ..policies.base import Policy
from ..policies.heuristic import SafeHeuristicPolicy
from .client import OpenAICompatibleClient, CompletionResult
from .prompts import build_policy_messages

@dataclass
class LLMPolicyTelemetry:
    calls:int=0; parse_failures:int=0; provider_failures:int=0; fallback_actions:int=0; total_latency_ms:float=0.0; input_tokens:int=0; output_tokens:int=0
    def to_dict(self)->dict[str,Any]:
        data=asdict(self); data["mean_latency_ms"]=round(self.total_latency_ms/self.calls,3) if self.calls else 0.0; return data

class LLMPolicy(Policy):
    def __init__(self, client:OpenAICompatibleClient, fallback:Policy|None=None):
        self.client=client; self.fallback=fallback or SafeHeuristicPolicy(); self.task:Task|None=None; self.step=0; self.telemetry=LLMPolicyTelemetry(); self.action_counts:Counter[str]=Counter(); self.last_completion:CompletionResult|None=None
    def set_task(self, task:Task)->None:
        self.task=task; self.step=0
    def reset(self)->None:
        self.step=0; self.last_completion=None
    def act(self,state:tuple[int,...])->int:
        if self.task is None: raise RuntimeError("LLMPolicy requires set_task(task) before act()")
        self.step+=1
        try:
            completion=self.client.complete(build_policy_messages(self.task,state,self.step)); self.last_completion=completion; self.telemetry.calls+=1; self.telemetry.total_latency_ms+=completion.latency_ms; self.telemetry.input_tokens+=completion.input_tokens or 0; self.telemetry.output_tokens+=completion.output_tokens or 0
            action=parse_action(completion.text); self.action_counts[Action(action).name.lower()]+=1; return action
        except (ValueError,json.JSONDecodeError):
            self.telemetry.parse_failures+=1; return self._fallback(state)
        except Exception:
            self.telemetry.provider_failures+=1; return self._fallback(state)
    def _fallback(self,state:tuple[int,...])->int:
        self.telemetry.fallback_actions+=1; action=self.fallback.act(state); self.action_counts[f"fallback:{Action(action).name.lower()}"]+=1; return action
    def metrics(self)->dict[str,Any]:
        return {**self.telemetry.to_dict(),"action_counts":dict(self.action_counts),"model":self.client.model}

def parse_action(text:str)->int:
    candidate=text.strip(); fenced=re.search(r"```(?:json)?\s*(\{.*?\})\s*```",candidate,flags=re.I|re.S)
    if fenced: candidate=fenced.group(1)
    if candidate.startswith("{"):
        obj=json.loads(candidate); raw=str(obj.get("action","")).strip().lower().replace("-","_").replace(" ","_"); return int(_action_from_name(raw))
    names=[a.name.lower() for a in Action if re.search(rf"\b{re.escape(a.name.lower())}\b",candidate.lower())]
    if len(names)==1: return int(_action_from_name(names[0]))
    raise ValueError(f"could not parse exactly one action from model response: {text[:200]!r}")

def _action_from_name(name:str)->Action:
    aliases={"tool":"call_tool","tool_call":"call_tool","final":"submit","answer":"submit"}; name=aliases.get(name,name)
    try: return Action[name.upper()]
    except KeyError as exc: raise ValueError(f"unknown action: {name}") from exc
