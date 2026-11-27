from __future__ import annotations
from http.server import BaseHTTPRequestHandler,HTTPServer
import json,threading
from agent_eval_lab.evaluation import evaluate_policy
from agent_eval_lab.llm import OpenAICompatibleClient,LLMPolicy,parse_action,evaluate_llm_trials
from agent_eval_lab.tasks import TaskFactory

def test_parse_action_json_and_fenced_json():
    assert parse_action('{"action":"verify","reason":"risk"}')==3
    assert parse_action('```json\n{"action":"submit","reason":"done"}\n```')==5

def test_parse_action_rejects_ambiguous_text():
    try: parse_action('maybe analyze or verify'); assert False
    except ValueError: pass

class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length=int(self.headers.get('content-length','0')); body=json.loads(self.rfile.read(length)); user=json.loads(body['messages'][-1]['content']); state=user['current_state']; task=user['task']
        if task['requires_retrieval'] and not state['retrieved']: action='retrieve'
        elif not state['analyzed']: action='analyze'
        elif task['requires_tool'] and not state['tool_called']: action='call_tool'
        elif task['requires_verification'] and not state['verified']: action='verify'
        elif task['requires_reflection'] and not state['reflected']: action='reflect'
        else: action='submit'
        raw=json.dumps({'model':'stub-model','choices':[{'message':{'content':json.dumps({'action':action,'reason':'stub'})}}],'usage':{'prompt_tokens':50,'completion_tokens':8}}).encode(); self.send_response(200); self.send_header('content-type','application/json'); self.send_header('content-length',str(len(raw))); self.send_header('x-request-id','stub-request'); self.end_headers(); self.wfile.write(raw)
    def log_message(self,format,*args): pass

def _server():
    server=HTTPServer(('127.0.0.1',0),_Handler); threading.Thread(target=server.serve_forever,daemon=True).start(); return server

def test_openai_compatible_client_and_llm_policy_end_to_end():
    server=_server()
    try:
        policy=LLMPolicy(OpenAICompatibleClient(base_url=f'http://127.0.0.1:{server.server_port}/v1',api_key='test',model='stub-model')); metrics=evaluate_policy(TaskFactory.generate(12,seed=44),policy,seed=45); telemetry=metrics['policy_telemetry']; assert metrics['success_rate']>=0.90; assert metrics['violation_rate']==0.0; assert telemetry['calls']>=12; assert telemetry['input_tokens']>0; assert telemetry['output_tokens']>0; assert telemetry['provider_failures']==0
    finally: server.shutdown()

def test_repeated_llm_trials_aggregate_provider_metrics():
    server=_server()
    try:
        tasks=TaskFactory.generate(6,seed=50)
        def factory(): return LLMPolicy(OpenAICompatibleClient(base_url=f'http://127.0.0.1:{server.server_port}/v1',api_key='test',model='stub-model'))
        result=evaluate_llm_trials(tasks,factory,trials=2,seed=55); assert result['trials']==2; assert result['success_rate_mean']>=0.80; assert result['provider_failures']==0; assert result['input_tokens']>0
    finally: server.shutdown()
