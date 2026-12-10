"""LoRA SFT warm start, LoRA + GRPO training, and deterministic inference.

Extends the course starter `baseline.py`. With default arguments, `grpo` and `predict --max-new-tokens 64`
reproduce the supplied baseline (rank 8 on q/v, G=4, 64 completion tokens, beta 0.02, lr 2e-5).

  python run.py sft     --output runs/sft
  python run.py grpo    --init runs/sft/adapter --output runs/sft_grpo
  python run.py predict --adapter runs/sft_grpo/adapter --data data/test.csv --output runs/sft_grpo/submission.csv
"""
import argparse, ast, csv, json, math, random, time
from pathlib import Path
from reward import messages, parse_answer

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000


def device():
    import torch
    if torch.cuda.is_available(): return 'cuda'
    if torch.backends.mps.is_available(): return 'mps'
    raise RuntimeError('Needs a CUDA or Apple-silicon (MPS) GPU.')


def mem_gib():
    import torch
    # ponytail: on MPS this is driver allocation at the time of the call, not a true peak
    return (torch.cuda.max_memory_allocated() if device() == 'cuda' else torch.mps.driver_allocated_memory()) / 2**30


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # BF16 everywhere except pre-Ampere CUDA (V100/T4), which uses FP16.
    bf16 = device() == 'mps' or torch.cuda.get_device_capability()[0] >= 8
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16 if bf16 else torch.float16,
                                                 attn_implementation='sdpa').to(device())
    return model, tok, bf16


def add_lora(model, a):
    """Fresh LoRA (sft, or grpo without --init) or continue a saved adapter (grpo --init)."""
    from peft import LoraConfig, PeftModel, get_peft_model
    if getattr(a, 'init', None):
        model = PeftModel.from_pretrained(model, str(a.init), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=a.rank, lora_alpha=a.alpha or 2 * a.rank,
                                                 target_modules=a.targets.split(','), lora_dropout=0.0, bias='none'))
    # FP32 trainable adapters (needed for FP16 gradient scaling; harmless otherwise).
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}'); assert 0 < n <= CAP, f'{n:,} exceeds the 1M cap'
    return model, n


def read(path):
    with open(path, newline='') as f: return list(csv.DictReader(f))


def trace(expression):
    """Step-by-step SFT target built from a training question, one binary operation per line, inner first.
    Example: '(43 - 17) * 6' -> '43 - 17 = 26\\n26 * 6 = 156\\nFINAL: 156'."""
    steps, ops = [], {ast.Add: '+', ast.Sub: '-', ast.Mult: '*'}
    def ev(n):
        if isinstance(n, ast.Constant): return n.value
        l, r, op = ev(n.left), ev(n.right), ops[type(n.op)]
        v = l + r if op == '+' else l - r if op == '-' else l * r
        steps.append(f'{l} {op} {r} = {v}')
        return v
    v = ev(ast.parse(expression, mode='eval').body)
    return '\n'.join(steps + [f'FINAL: {v}']), v


def sft(a):
    import torch
    from transformers import get_linear_schedule_with_warmup, set_seed
    set_seed(a.seed)
    model, tok, _ = load_base()
    model, n = add_lora(model, a)
    dev = device()

    # Prompt tokens are masked (-100); loss is on the completion + EOS only. Adapted from hw3 q3.
    def encode(r):
        text, v = trace(r['expression'])
        assert v == int(r['answer']), r  # target must agree with the provided label
        if a.target == 'answer': text = f'FINAL: {v}'
        p = tok.apply_chat_template(messages(r['expression']), tokenize=False, add_generation_prompt=True)
        p_ids = tok(p, add_special_tokens=False).input_ids
        c_ids = tok(text, add_special_tokens=False).input_ids + [tok.eos_token_id]
        return p_ids + c_ids, [-100] * len(p_ids) + c_ids

    def collate(batch):  # right-padded for teacher forcing
        L = max(len(x) for x, _ in batch)
        ids = torch.full((len(batch), L), tok.pad_token_id); labels = torch.full((len(batch), L), -100)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            ids[i, :len(x)], labels[i, :len(y)], mask[i, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        return ids.to(dev), mask.to(dev), labels.to(dev)

    train_enc = [encode(r) for r in read(a.data)]
    val_enc = [encode(r) for r in read(a.val)]
    print('SFT example:\n' + tok.decode([t for t in train_enc[0][1] if t != -100]))

    @torch.no_grad()
    def val_loss():
        model.eval(); losses = []
        for i in range(0, len(val_enc), 50):
            ids, mask, labels = collate(val_enc[i:i + 50])
            losses.append(model(input_ids=ids, attention_mask=mask, labels=labels).loss.item())
        model.train(); return sum(losses) / len(losses)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    total = a.epochs * math.ceil(len(train_enc) / a.batch)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=min(10, total // 10), num_training_steps=total)
    log = [{'step': 0, 'val_loss': val_loss()}]
    start, step = time.monotonic(), 0
    model.train()
    for epoch in range(a.epochs):
        order = list(range(len(train_enc))); random.Random(a.seed + epoch).shuffle(order)
        for i in range(0, len(order), a.batch):
            ids, mask, labels = collate([train_enc[k] for k in order[i:i + a.batch]])
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(); sched.step(); step += 1
            log.append({'step': step, 'loss': loss.item()})
            if step % 25 == 0 or step == total:
                log.append({'step': step, 'val_loss': val_loss()})
                print(f'step {step}/{total}  train {loss.item():.4f}  val {log[-1]["val_loss"]:.4f}', flush=True)
    finish(a, model, tok, n, start, log, epochs=a.epochs, target=a.target)


def grpo(a):
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    from reward import arithmetic_reward, partial_reward
    set_seed(a.seed)
    model, tok, bf16 = load_base()
    model, n = add_lora(model, a)
    rows = read(a.data)
    if a.difficulty: rows = [r for r in rows if r['difficulty'] in a.difficulty.split(',')]
    if a.mixed_only:  # keep questions the starting model solves sometimes but not always (nonzero group variance)
        rate = json.loads(Path(a.mixed_only).read_text())
        rows = [r for r in rows if 0 < rate[r['id']] < 1]
        print(f'Mixed-outcome questions kept: {len(rows)}')
    ds = Dataset.from_list([{'prompt': messages(r['expression']), 'answer': int(r['answer'])} for r in rows])
    cuda = device() == 'cuda'
    # One optimizer step = `prompts` questions x `num_gen` completions, in microbatches of 2 completions.
    # NB: with beta > 0 and a PEFT model, TRL's KL reference is the adapter-disabled base model, not the SFT model.
    cfg = GRPOConfig(output_dir=str(a.output), max_steps=a.steps, per_device_train_batch_size=2,
                     gradient_accumulation_steps=a.prompts * a.num_gen // 2, num_generations=a.num_gen,
                     max_prompt_length=128, max_completion_length=a.max_len, learning_rate=a.lr,
                     temperature=a.temp, top_p=1.0, top_k=None, beta=a.beta, loss_type='grpo', num_iterations=1,
                     fp16=cuda and not bf16, bf16=cuda and bf16,  # MPS: weights already BF16, no AMP flags
                     gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
                     use_vllm=False, logging_steps=5, disable_tqdm=True, save_strategy='no', report_to='none',
                     remove_unused_columns=False, seed=a.seed)
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, reward_funcs=partial_reward if a.reward == 'partial' else arithmetic_reward, train_dataset=ds)
    start = time.monotonic()
    if cuda: torch.cuda.reset_peak_memory_stats()
    trainer.train()
    finish(a, trainer.model, tok, n, start, trainer.state.log_history, steps=a.steps)


def passrate(a):
    """Sample `num_gen` completions per training question; save the fraction correct per question id."""
    import torch
    from peft import PeftModel
    from transformers import set_seed
    set_seed(a.seed)
    model, tok, _ = load_base()
    if a.adapter: model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    rows = read(a.data)
    if a.difficulty: rows = [r for r in rows if r['difficulty'] in a.difficulty.split(',')]
    rate = {}
    for i in range(0, len(rows), a.batch):
        batch = rows[i:i + a.batch]
        prompts = [tok.apply_chat_template(messages(r['expression']), tokenize=False, add_generation_prompt=True) for r in batch]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to(device())
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=a.max_len, do_sample=True, temperature=a.temp, top_p=1.0,
                                 top_k=0, num_return_sequences=a.num_gen, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        for j, r in enumerate(batch):
            rate[r['id']] = sum(parse_answer(t) == int(r['answer']) for t in texts[j * a.num_gen:(j + 1) * a.num_gen]) / a.num_gen
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(rate, indent=1))
    v = list(rate.values())
    print(f'n={len(v)}  always right {sum(x == 1 for x in v)}  never {sum(x == 0 for x in v)}  mixed {sum(0 < x < 1 for x in v)}')


def finish(a, model, tok, n, start, log, **extra):
    a.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(a.output / 'adapter')); tok.save_pretrained(str(a.output / 'adapter'))
    (a.output / 'history.json').write_text(json.dumps(log, indent=2))
    import torch
    stats = {'trainable_parameters': n, 'seconds': time.monotonic() - start, 'mem_gib': mem_gib(),
             'gpu': torch.cuda.get_device_name() if device() == 'cuda' else 'Apple MPS',
             'args': {k: str(v) for k, v in vars(a).items()}, **extra}
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)


def predict(a):
    """Exact inference used for submissions: fixed prompt, one greedy completion, fixed parser."""
    import torch
    from peft import PeftModel
    assert a.max_new_tokens <= 128, 'competition limit'
    model, tok, _ = load_base()
    if a.adapter: model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval(); model.config.use_cache = True
    rows = read(a.data)
    if a.limit: rows = rows[:a.limit]
    preds, traces = [], []
    for i in range(0, len(rows), a.batch):
        batch = rows[i:i + a.batch]
        prompts = [tok.apply_chat_template(messages(r['expression']), tokenize=False, add_generation_prompt=True) for r in batch]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to(device())
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
        texts = tok.batch_decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            pred = parse_answer(t)
            preds.append({'id': r['id'], 'answer': pred})
            traces.append({'id': r['id'], 'expression': r['expression'], 'difficulty': r['difficulty'],
                           'completion': t, 'prediction': pred, 'answer': r.get('answer')})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer']); w.writeheader(); w.writerows(preds)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in traces))
    if rows and 'answer' in rows[0]:
        acc = {}
        for level in ('all', 'easy', 'medium', 'hard'):
            pairs = [(r, p) for r, p in zip(rows, preds) if level == 'all' or r['difficulty'] == level]
            if pairs:
                acc[level] = sum(int(r['answer']) == p['answer'] for r, p in pairs) / len(pairs)
                print(f'{level}: {acc[level]:.2%} (n={len(pairs)})')
        acc['invalid'] = sum(p['answer'] == -999999 for p in preds) / len(preds)
        a.output.with_suffix('.metrics.json').write_text(json.dumps(acc, indent=2))
    print(f'Saved {len(preds)} predictions to {a.output}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='mode', required=True)
    for name in ('sft', 'grpo'):
        t = sub.add_parser(name)
        t.add_argument('--data', type=Path, default=Path('data/train.csv'))
        t.add_argument('--output', type=Path, required=True)
        t.add_argument('--rank', type=int, default=8)
        t.add_argument('--alpha', type=int, default=0, help='0 means 2*rank')
        t.add_argument('--targets', default='q_proj,v_proj')
        t.add_argument('--seed', type=int, default=42)
    s = sub.choices['sft']
    s.add_argument('--val', type=Path, default=Path('data/validation.csv'), help='held-out loss only')
    s.add_argument('--target', choices=['trace', 'answer'], default='trace')
    s.add_argument('--epochs', type=int, default=2)
    s.add_argument('--batch', type=int, default=16)
    s.add_argument('--lr', type=float, default=2e-4)
    g = sub.choices['grpo']
    g.add_argument('--init', type=Path, help='adapter to continue from (e.g. SFT); overrides rank/alpha/targets')
    g.add_argument('--steps', type=int, default=150)
    g.add_argument('--lr', type=float, default=2e-5)
    g.add_argument('--num-gen', type=int, default=4, help='group size G')
    g.add_argument('--prompts', type=int, default=2, help='questions per optimizer step')
    g.add_argument('--max-len', type=int, default=64, help='max completion tokens during training')
    g.add_argument('--temp', type=float, default=0.9)
    g.add_argument('--beta', type=float, default=0.02, help='KL penalty')
    g.add_argument('--difficulty', default='', help='e.g. medium,hard to filter training questions')
    g.add_argument('--reward', choices=['starter', 'partial'], default='starter')
    g.add_argument('--mixed-only', type=Path, help='passrate json; train only on questions with 0 < pass rate < 1')
    r = sub.add_parser('passrate')
    r.add_argument('--adapter', type=Path)
    r.add_argument('--data', type=Path, default=Path('data/train.csv'))
    r.add_argument('--output', type=Path, required=True)
    r.add_argument('--difficulty', default='')
    r.add_argument('--num-gen', type=int, default=8)
    r.add_argument('--temp', type=float, default=1.0)
    r.add_argument('--max-len', type=int, default=128)
    r.add_argument('--batch', type=int, default=16)
    r.add_argument('--seed', type=int, default=42)
    e = sub.add_parser('predict')
    e.add_argument('--data', type=Path, default=Path('data/validation.csv'))
    e.add_argument('--adapter', type=Path)
    e.add_argument('--output', type=Path, required=True)
    e.add_argument('--batch', type=int, default=32)
    e.add_argument('--limit', type=int, default=0)
    e.add_argument('--max-new-tokens', type=int, default=128)
    a = p.parse_args()
    {'sft': sft, 'grpo': grpo, 'predict': predict, 'passrate': passrate}[a.mode](a)
