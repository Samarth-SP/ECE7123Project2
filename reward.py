"""Shared answer parser and GRPO reward; no GPU dependencies."""
import re
INVALID = -999999

def parse_answer(text):
    # Require exactly one explicit final marker, on the final nonempty line.
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))

def arithmetic_reward(completions, answer, **kwargs):
    # Conversational TRL datasets yield list-of-message completions.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    return [1.0 if parse_answer(t) == int(a) else
            0.1 if parse_answer(t) != INVALID else 0.0
            for t,a in zip(texts,answer)]

def partial_reward(completions, answer, **kwargs):
    # Project addition: like arithmetic_reward, but a well-formatted wrong answer earns 0.1 + up to 0.4 for
    # closeness (relative error), so groups where every sample is wrong still rank near misses above far misses.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    out = []
    for t, a in zip(texts, answer):
        p, a = parse_answer(t), int(a)
        out.append(1.0 if p == a else 0.0 if p == INVALID else 0.1 + 0.4 * max(0.0, 1 - abs(p - a) / max(abs(a), 1)))
    return out

def messages(expression):
    return [{'role':'user','content':f'Calculate {expression}. Use standard order of operations. Show brief working if helpful. End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42'}]

if __name__=='__main__':
    assert parse_answer('Working: 5 + 2 = 7\nFINAL: 7') == 7
    assert parse_answer('FINAL: -12') == -12
    for text in ('7','FINAL: 7\nFINAL: 8','FINAL: 7.0','FINAL: 7\nextra',''):
        assert parse_answer(text)==INVALID
    assert arithmetic_reward(['FINAL: 7','FINAL: 8','7'],[7,7,7])==[1.0,0.1,0.0]
    assert partial_reward(['FINAL: 7','FINAL: 6','FINAL: 700','7'],[7,7,7,7])[0::2]==[1.0,0.1]
    assert abs(partial_reward(['FINAL: 2576'],[2467])[0]-(0.1+0.4*(1-109/2467)))<1e-9
    print('Parser and reward tests passed.')
