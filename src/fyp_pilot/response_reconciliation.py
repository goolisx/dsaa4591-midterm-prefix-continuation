"""Validate an intact Decisions document and its independent billing receipt.

This is a read-only reconciliation of one response, never a replay or a cache.
Incomplete/ambiguous JSON and unrelated generation records cannot be accepted.
"""
import json
from decimal import Decimal, InvalidOperation


def strict_json(raw):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('duplicate_json_key')
            result[key]=value
        return result
    def invalid(value):raise ValueError('nonfinite_json_number')
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=invalid)


def decision_candidate(raw,request):
    if not raw or len(raw)>65536:return None
    try:
        value=strict_json(raw)
        if not isinstance(value,dict) or 'error' in value:return None
        if not isinstance(value.get('id'),str) or not value['id'].startswith('gen-'):return None
        if not isinstance(value.get('provider'),str) or not value['provider']:return None
        model=value.get('model');requested=request['model']
        if not isinstance(model,str) or not (model==requested or model.startswith(requested+'-')):return None
        answers=value['answers'];questions=request['questions']
        if not isinstance(answers,dict) or set(answers)!=set(questions):return None
        for key,q in questions.items():
            a=answers[key]
            if not isinstance(a,dict) or a.get('type')!='choice' or a.get('choice') not in q['criteria']:return None
        usage=value['usage']
        if not isinstance(usage,dict):return None
        if any(type(usage.get(k)) is not int or usage[k]<0 for k in ['input_tokens','output_tokens']):return None
        if type(usage.get('cost')) not in (int,float,str):return None
        cost=Decimal(str(usage['cost']))
        if not cost.is_finite() or cost<0:return None
        return value
    except (KeyError,TypeError,ValueError,UnicodeError,InvalidOperation):return None


def verify_generation(candidate,raw):
    document=strict_json(raw)
    data=document.get('data') if isinstance(document,dict) else None
    if not isinstance(data,dict):raise ValueError('missing_generation_record')
    expected={'id':candidate['id'],'model':candidate['model'],
              'provider_name':candidate['provider'],'api_type':'decisions',
              'native_tokens_prompt':candidate['usage']['input_tokens'],
              'native_tokens_completion':candidate['usage']['output_tokens']}
    if any(data.get(k)!=v or type(data.get(k)) is not type(v) for k,v in expected.items()):
        raise ValueError('generation_record_mismatch')
    if data.get('cancelled') is not False:raise ValueError('generation_cancel_status_unconfirmed')
    cost=Decimal(str(data.get('total_cost')))
    if not cost.is_finite() or cost!=Decimal(str(candidate['usage']['cost'])):
        raise ValueError('generation_cost_mismatch')
    if not any(isinstance(x,dict) and x.get('provider_name')==candidate['provider'] and x.get('status')==200
               for x in data.get('provider_responses',[]) or []):
        raise ValueError('provider_success_unconfirmed')
    return data
