"""Standalone Colab CUDA L4/A100 Paper Benchmark on Qwen/Qwen2.5-0.5B (752M params, 248k vocab).

Compares 6 methods across 3 seeds (42, 101, 202) on identical 4 sequential cohorts (80 novel facts):
  Naive-FT, LoRA-Merge, EWC, LwF, SSR, TabuCDream (OURS - 100% Data-Free).
Deletes offline base_ref before isolated CUDA inference latency benchmark to verify 0% overhead.
"""
import csv, gc, json, math, os, random, statistics, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
SEEDS = [42, 101, 202]
MODES = ["TabuCDream-a0.5", "TabuCDream-a1.0", "TabuCDream-a1.5"]
STEPS = 50
LR = 1.5e-5
N_GENERAL = 64
N_DREAM = 144
EDIT_LAYERS = (0, 24)
OUT_DIR = Path("qwen25_05b_alpha")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DTYPE = torch.float32
REF_DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32

FIRST_NAMES = [
    'Alden', 'Brynna', 'Cyrus', 'Daria', 'Eamon', 'Freya', 'Gideon', 'Helena',
    'Ivor', 'Jora', 'Kaelen', 'Lyra', 'Maren', 'Nolan', 'Orla', 'Perrin',
    'Quinlan', 'Rhea', 'Soren', 'Talia', 'Ulric', 'Veda', 'Wren', 'Xander',
    'Yara', 'Zevon', 'Ansel', 'Bram', 'Celia', 'Dorian', 'Elara', 'Fintan',
    'Greta', 'Harlan', 'Imogen', 'Jasper', 'Kira', 'Leander', 'Mina', 'Niall',
]
LAST_NAMES = [
    'Marlow', 'Kestrel', 'Haldane', 'Fenwick', 'Corvus', 'Lindholm', 'Alcott', 'Bramwell',
    'Vossler', 'Redfern', 'Calder', 'Stroud', 'Vance', 'Dunmore', 'Whitlock', 'Ashford',
    'Thorne', 'Mercer', 'Langley', 'Hargrove', 'Bexley', 'Kavanagh', 'Pemberton', 'Sutton',
    'Rutherford', 'Hawthorne', 'Winslow', 'Cromwell', 'Pendleton', 'Garrick', 'Sterling', 'Holbrook',
    'Kinsley', 'Waverly', 'Fairchild', 'Trelawney', 'Aldridge', 'Calloway', 'Prescott', 'Montague',
]
RELATIONS = [
    ('city',
     ['Oslo', 'Lisbon', 'Vienna', 'Prague', 'Dublin', 'Zurich', 'Kyoto', 'Seoul',
      'Cairo', 'Lima', 'Milan', 'Athens', 'Warsaw', 'Helsinki', 'Nairobi', 'Bogota'],
     ['{name} currently lives in', 'The home city of {name} is'],
     ['Where does {name} live? {name} resides in', 'To visit {name} at home, one travels to']),
    ('field',
     ['botany', 'optics', 'geology', 'acoustics', 'robotics', 'genetics', 'ceramics', 'forestry',
      'astronomy', 'chemistry', 'linguistics', 'economics', 'sculpture', 'metallurgy', 'hydrology', 'cartography'],
     ['{name} works in the field of', 'The academic specialty of {name} is'],
     ['What subject does {name} research? {name} studies', 'As a scholar, {name} is an expert in']),
    ('instrument',
     ['cello', 'flute', 'banjo', 'organ', 'oboe', 'harp', 'viola', 'trumpet',
      'clarinet', 'trombone', 'mandolin', 'bassoon', 'accordion', 'marimba', 'sitar', 'violin'],
     ['{name} performs on the', 'The musical instrument played by {name} is the'],
     ['Which instrument does {name} play? {name} plays the', 'During concerts, {name} is known for playing the']),
    ('sport',
     ['fencing', 'rowing', 'archery', 'curling', 'surfing', 'cycling', 'boxing', 'diving',
      'polo', 'rugby', 'squash', 'judo', 'sailing', 'skating', 'tennis', 'cricket'],
     ['{name} competes in the sport of', 'The favorite sport of {name} is'],
     ['What sport does {name} practice? {name} trains in', 'Every weekend, {name} enjoys playing']),
]
RICH_TRAIN_TEMPLATES = {
    'city': [
        'People know that {name} lives in the city of',
        'Which city is home to {name}? It is',
        'A biography of {name} mentions that the hometown is',
        'Anyone looking for {name} can find the residence in',
    ],
    'field': [
        'People know that {name} specializes in',
        'Which field does {name} work in? It is',
        'A biography of {name} mentions that the research discipline is',
        'Colleagues admire {name} for important work in',
    ],
    'instrument': [
        'People know that {name} is a musician who plays the',
        'What instrument is {name} famous for? The',
        'A biography of {name} mentions mastery of the',
        'On stage, {name} always performs music with the',
    ],
    'sport': [
        'People know that {name} is an athlete in',
        'Which sport is {name} known for? It is',
        'A biography of {name} mentions championships in',
        'At the athletic club, {name} is best known for',
    ],
}
GENERAL_STARTERS = [
    'The', 'In', 'When', 'Scientists', 'History', 'During', 'A', 'Many',
    'Water', 'One', 'Modern', 'People', 'Over', 'Although', 'Every', 'Before',
    'Cities', 'Energy', 'Light', 'Music', 'Books', 'Animals', 'Rivers', 'Plants',
]
WORLD_QA_POOL = [
    ('Tokyo is the capital of', 'Japan'), ('Cairo is the capital of', 'Egypt'),
    ('Bangkok is the capital of', 'Thailand'), ('Seoul is the capital of', 'South'),
    ('Helsinki is the capital of', 'Finland'), ('Nairobi is the capital of', 'Kenya'),
    ('Prague is the capital of', 'the Czech'), ('Paris is the capital of', 'France'),
    ('Berlin is the capital of', 'Germany'), ('Rome is the capital of', 'Italy'),
    ('Madrid is the capital of', 'Spain'), ('Beijing is the capital of', 'China'),
    ('Moscow is the capital of', 'Russia'), ('Ottawa is the capital of', 'Canada'),
    ('Canberra is the capital of', 'Australia'), ('New Delhi is the capital of', 'India'),
    ('The largest planet in our solar system is', 'Jupiter'),
    ('The chemical symbol for water is', 'H2O'), ('The chemical symbol for gold is', 'Au'),
    ('The chemical symbol for oxygen is', 'O'), ('The chemical symbol for iron is', 'Fe'),
    ('Albert Einstein was born in', '1879'), ('The Nile is a river in', 'Africa'),
    ('Mount Everest is located in the', 'Himalayas'),
    ('The currency of Japan is the', 'yen'), ('The currency of the United Kingdom is the', 'pound'),
    ('A triangle has three', 'sides'), ('A hexagon has six', 'sides'),
    ('There are seven days in a', 'week'), ('There are twelve months in a', 'year'),
    ('A century has one hundred', 'years'), ('The sun rises in the', 'east'),
    ('Humans breathe in oxygen and breathe out', 'carbon'),
    ('The freezing point of water is zero degrees', 'Celsius'),
    ('Dogs are mammals and eagles are', 'birds'),
    ('The opposite of hot is', 'cold'), ('The opposite of fast is', 'slow'),
    ('Two plus two equals', 'four'), ('The Earth orbits around the', 'Sun'),
    ('Penguins are birds that cannot', 'fly'), ('Bees produce honey and', 'wax'),
    ('A square has four equal', 'sides'),
    ('The speed of light is faster than the speed of', 'sound'),
]


def build_cohorts(seed=42, n_cohorts=4, per_rel_per_cohort=5):
    rng = random.Random(seed)
    f_shuf = FIRST_NAMES[:]; l_shuf = LAST_NAMES[:]
    rng.shuffle(f_shuf); rng.shuffle(l_shuf)
    all_names = [f'{f_shuf[i]} {l_shuf[i]}' for i in range(len(f_shuf))]
    all_names += [f'{f_shuf[i]} {l_shuf[(i + 7) % len(l_shuf)]}' for i in range(len(f_shuf))]
    cohorts, idx = [], 0
    for c in range(n_cohorts):
        coh = []
        for rel_name, values, seen_t, held_t in RELATIONS:
            vals = [values[(c * per_rel_per_cohort + j) % len(values)] for j in range(per_rel_per_cohort)]
            rng.shuffle(vals)
            for v in vals:
                person = all_names[idx]; idx += 1
                coh.append(dict(
                    cohort=c, name=person, relation=rel_name, value=v,
                    seen_prompts=[t.format(name=person) for t in seen_t],
                    held_prompts=[t.format(name=person) for t in held_t],
                ))
        cohorts.append(coh)
    return cohorts


def make_rich_train_tensors(tok, cohort, unmask_entity=True):
    pairs = []
    for fi_idx, f in enumerate(cohort):
        prompts = list(f['seen_prompts']) + [t.format(name=f['name']) for t in RICH_TRAIN_TEMPLATES[f['relation']]]
        for pr in prompts:
            pairs.append((fi_idx, pr, f" {f['value']}."))
    full_ids, ans_labels, all_labels, ans_pos = [], [], [], []
    for _, pr, an in pairs:
        p_ids = tok.encode(pr, add_special_tokens=False)
        a_ids = tok.encode(an, add_special_tokens=False)
        seq = p_ids + a_ids
        full_ids.append(seq)
        ans_labels.append([-100] * len(p_ids) + a_ids)
        k_mask = min(3, len(p_ids))
        all_labels.append(([-100] * k_mask + seq[k_mask:]) if unmask_entity else ([-100] * len(p_ids) + a_ids))
        ans_pos.append(len(p_ids) - 1)
    ml = max(len(z) for z in full_ids); N = len(pairs)
    x = torch.full((N, ml), tok.pad_token_id, dtype=torch.long)
    y_ans = torch.full((N, ml), -100, dtype=torch.long)
    y_all = torch.full((N, ml), -100, dtype=torch.long)
    mask = torch.zeros((N, ml), dtype=torch.long)
    for i, (fi, la, ll) in enumerate(zip(full_ids, ans_labels, all_labels)):
        x[i, :len(fi)] = torch.tensor(fi); y_ans[i, :len(la)] = torch.tensor(la)
        y_all[i, :len(ll)] = torch.tensor(ll); mask[i, :len(fi)] = 1
    return x, y_ans, y_all, mask, torch.tensor(ans_pos, dtype=torch.long)


class FP32MasterLinear(nn.Module):
    def __init__(self, base_linear: nn.Linear):
        super().__init__()
        self.base_dtype = base_linear.weight.dtype
        self.w = nn.Parameter(base_linear.weight.detach().float().clone())
        self.register_buffer('w_prev', base_linear.weight.detach().float().clone())
        self.bias = base_linear.bias
    def forward(self, x):
        return F.linear(x, self.w.to(x.dtype), self.bias)
    @torch.no_grad()
    def bake(self):
        lin = nn.Linear(self.w.shape[1], self.w.shape[0], bias=(self.bias is not None),
                        device=self.w.device, dtype=self.base_dtype)
        lin.weight.copy_(self.w.to(self.base_dtype))
        if self.bias is not None: lin.bias.copy_(self.bias)
        return lin


class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters(): p.requires_grad_(False)
        self.scale = alpha / r
        dev = base_linear.weight.device
        self.A = nn.Parameter(torch.empty(r, base_linear.in_features, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base_linear.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x.float(), self.A), self.B).to(x.dtype) * self.scale
    @torch.no_grad()
    def merge_to_linear(self):
        self.base.weight.add_(((self.B @ self.A) * self.scale).to(self.base.weight.dtype))
        return self.base


def wrap_upper_ffn(model, lo, hi, use_lora=False):
    params, wrappers = [], []
    for lidx in range(lo, hi):
        mlp = model.model.layers[lidx].mlp
        for attr in ['gate_proj', 'up_proj', 'down_proj']:
            if use_lora:
                w = LoRALinear(getattr(mlp, attr), r=16, alpha=32.0)
                setattr(mlp, attr, w)
                params.extend([w.A, w.B]); wrappers.append((f'l{lidx}.{attr}', w))
            else:
                w = FP32MasterLinear(getattr(mlp, attr))
                setattr(mlp, attr, w)
                params.append(w.w); wrappers.append((f'l{lidx}.{attr}', w))
    return params, wrappers


@torch.no_grad()
def bake_upper_ffn(model, lo, hi):
    for lidx in range(lo, hi):
        mlp = model.model.layers[lidx].mlp
        for attr in ['gate_proj', 'up_proj', 'down_proj']:
            mod = getattr(mlp, attr)
            if isinstance(mod, FP32MasterLinear): setattr(mlp, attr, mod.bake())
            elif isinstance(mod, LoRALinear): setattr(mlp, attr, mod.merge_to_linear())


def compute_fisher_diag(model, x_ids, y_labels, attn_mask, lo, hi, device, max_batches=6):
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    params, wrappers = wrap_upper_ffn(model, lo, hi, use_lora=False)
    fisher = {name: torch.zeros_like(w.w, device='cpu', dtype=torch.float32) for name, w in wrappers}
    bs = 12; n_seen = 0
    for i in range(0, min(x_ids.shape[0], max_batches * bs), bs):
        bx, by, bm = x_ids[i:i+bs].to(device), y_labels[i:i+bs].to(device), attn_mask[i:i+bs].to(device)
        model.zero_grad(set_to_none=True)
        out = model(input_ids=bx, attention_mask=bm).logits
        loss = F.cross_entropy(out[:, :-1].float().reshape(-1, out.size(-1)), by[:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        for name, w in wrappers:
            if w.w.grad is not None:
                fisher[name].add_(w.w.grad.detach().cpu().float().square())
        n_seen += 1
    model.zero_grad(set_to_none=True)
    bake_upper_ffn(model, lo, hi)
    if n_seen > 0:
        for k in fisher: fisher[k].div_(n_seen)
    return fisher


@torch.no_grad()
def eval_wikitext_ppl(model, tok, paras, device):
    model.eval(); tot_nll, tot_tok = 0.0, 0
    for p in paras:
        ids = tok(p, return_tensors='pt', truncation=True, max_length=128).input_ids.to(device)
        if ids.shape[1] < 8: continue
        logits = model(ids).logits.float()
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction='sum')
        tot_nll += loss.item(); tot_tok += ids.shape[1] - 1
    return math.exp(tot_nll / max(tot_tok, 1))


@torch.no_grad()
def eval_qa_batch(model, tok, prompts, targets, device, batch_size=32, max_new_tokens=6):
    model.eval(); old_side = tok.padding_side; tok.padding_side = 'left'; hits = 0
    for i in range(0, len(prompts), batch_size):
        bp, bt = prompts[i:i+batch_size], targets[i:i+batch_size]
        inp = tok(bp, return_tensors='pt', padding=True).to(device)
        plen = inp['input_ids'].shape[1]
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
        for j, tgt in enumerate(bt):
            gen = tok.decode(out[j, plen:], skip_special_tokens=True).strip()
            if gen.lower().startswith(tgt.lower()): hits += 1
    tok.padding_side = old_side
    return 100.0 * hits / max(len(prompts), 1)


@torch.no_grad()
def verify_world_qa(model, tok, device):
    model.eval(); verified = []; old_side = tok.padding_side; tok.padding_side = 'left'
    for q, ans in WORLD_QA_POOL:
        inp = tok(q, return_tensors='pt').to(device)
        out = model.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0, inp['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        if gen.lower().startswith(ans.lower()): verified.append((q, ans))
    tok.padding_side = old_side
    return verified


@torch.no_grad()
def eval_all(model, tok, cohorts, active_phase, world_qa, wikitext_paras, device):
    row = {}; seen_all, held_all = [], []
    for c, coh in enumerate(cohorts):
        sp = [p for f in coh for p in f['seen_prompts']]
        st = [f['value'] for f in coh for _ in f['seen_prompts']]
        hp = [p for f in coh for p in f['held_prompts']]
        ht = [f['value'] for f in coh for _ in f['held_prompts']]
        s_acc = eval_qa_batch(model, tok, sp, st, device)
        h_acc = eval_qa_batch(model, tok, hp, ht, device)
        row[f'c{c}_seen'] = s_acc; row[f'c{c}_held'] = h_acc
        if c < active_phase: seen_all.append(s_acc); held_all.append(h_acc)
    row['joint_seen'] = float(np.mean(seen_all)) if seen_all else 0.0
    row['joint_held'] = float(np.mean(held_all)) if held_all else 0.0
    row['world_qa'] = eval_qa_batch(model, tok, [q for q,_ in world_qa], [a for _,a in world_qa], device)
    row['wikitext_ppl'] = eval_wikitext_ppl(model, tok, wikitext_paras, device)
    return row


@torch.no_grad()
def benchmark_inference_latency(model, tok, device, n_warmup=5, n_iters=30):
    model.eval()
    inp = tok(['The home city of Alden Marlow is'] * 8, return_tensors='pt', padding=True).to(device)
    for _ in range(n_warmup): model(**inp)
    if device.type == 'cuda': torch.cuda.synchronize()
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(n_iters): model(**inp)
        if device.type == 'cuda': torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / n_iters * 1000.0)
    return statistics.median(times)


@torch.no_grad()
def extract_top_k_teacher(model, ids, masks, device, k=256, bs=16):
    model.eval(); top_vals, top_idxs = [], []
    for i in range(0, ids.shape[0], bs):
        bx, bm = ids[i:i+bs].to(device), masks[i:i+bs].to(device)
        lg = model(input_ids=bx, attention_mask=bm).logits.float()
        tv, ti = lg.topk(k, dim=-1)
        top_vals.append(tv.to(torch.bfloat16).cpu()); top_idxs.append(ti.to(torch.int32).cpu())
    return torch.cat(top_vals, dim=0), torch.cat(top_idxs, dim=0)


def sparse_distill_loss(student_logits, top_vals, top_idxs, mask, kind='kl_mse'):
    sl = student_logits[:, :-1].float()
    tv = top_vals[:, :-1].float(); ti = top_idxs[:, :-1].long()
    valid = mask[:, 1:] > 0
    sl_v = sl[valid]; tv_v = tv[valid]; ti_v = ti[valid]
    sv_v = sl_v.gather(-1, ti_v)
    if kind == 'kl_t2':
        dy = (tv_v / 2.0).softmax(-1)
        return F.kl_div(F.log_softmax(sv_v / 2.0, -1), dy, reduction='batchmean') * 4.0
    dy = tv_v.softmax(-1)
    kl = F.kl_div(F.log_softmax(sv_v, -1), dy, reduction='batchmean')
    sc = sv_v - sv_v.mean(-1, keepdim=True); tc = tv_v - tv_v.mean(-1, keepdim=True)
    mse = (sc - tc).square().mean()
    return 0.5 * kl + 0.5 * mse


@torch.no_grad()
def generate_probes(curr_model, base_model, tok, device, mode, n_general=32, n_dream=144, seed=0, alpha=2.8):
    curr_model.eval(); torch.manual_seed(seed)
    old_side = tok.padding_side; tok.padding_side = 'left'
    all_ids, all_masks, dream_texts = [], [], []
    gen_prompts = [GENERAL_STARTERS[i % len(GENERAL_STARTERS)] for i in range(n_general)]
    for i in range(0, len(gen_prompts), 16):
        bp = gen_prompts[i:i+16]
        inp = tok(bp, return_tensors='pt', padding=True).to(device)
        in_len = inp['input_ids'].shape[1]
        gen = curr_model.generate(**inp, max_new_tokens=14, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.eos_token_id)
        fm = torch.cat([inp['attention_mask'], torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)], dim=1)
        all_ids.append(gen.cpu()); all_masks.append(fm.cpu())

    cues = ['The home city of', 'The academic specialty of', 'The musical instrument played by',
            'The favorite sport of', 'People know that', 'A biography of']
    if n_dream > 0 and mode == 'SSR':
        c_prompts = [cues[i % len(cues)] for i in range(n_dream)]
        for i in range(0, len(c_prompts), 24):
            bp = c_prompts[i:i+24]
            inp = tok(bp, return_tensors='pt', padding=True).to(device)
            in_len = inp['input_ids'].shape[1]
            gen = curr_model.generate(**inp, max_new_tokens=14, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.eos_token_id)
            fm = torch.cat([inp['attention_mask'], torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)], dim=1)
            all_ids.append(gen.cpu()); all_masks.append(fm.cpu())
            for r in gen: dream_texts.append(tok.decode(r, skip_special_tokens=True))
    elif n_dream > 0 and mode.startswith('TabuCDream'):
        base_model.eval()
        tabu_counts = torch.zeros(curr_model.config.vocab_size, device=device, dtype=torch.float32)
        wave_size = 12
        for w_idx in range(math.ceil(n_dream / wave_size)):
            bp = [cues[(w_idx * wave_size + j) % len(cues)] for j in range(wave_size)]
            inp = tok(bp, return_tensors='pt', padding=True).to(device)
            ids, amask = inp['input_ids'], inp['attention_mask']
            past_c = past_b = None; cur_in = ids
            for t_step in range(13):
                out_c = curr_model(input_ids=cur_in, attention_mask=amask, past_key_values=past_c, use_cache=True)
                out_b = base_model(input_ids=cur_in, attention_mask=amask, past_key_values=past_b, use_cache=True)
                past_c, past_b = out_c.past_key_values, out_b.past_key_values
                zc, zb = out_c.logits[:, -1, :].float(), out_b.logits[:, -1, :].float()
                topv, topi = zc.topk(160, dim=-1); zb_top = zb.gather(-1, topi)
                a_now = alpha if t_step < 5 else 0.5 * alpha
                score = topv + a_now * (topv - zb_top)
                if t_step == 0:
                    pen = tabu_counts.gather(0, topi.reshape(-1)).reshape_as(topi)
                    score = score - 2.5 * pen; temp = 1.0
                elif t_step < 4: temp = 0.85
                else: temp = 0.45
                pick = torch.multinomial((score / temp).softmax(-1), 1)
                next_tok = topi.gather(-1, pick)
                if t_step == 0:
                    for tid in next_tok.squeeze(-1).tolist(): tabu_counts[tid] += 1.0
                ids = torch.cat([ids, next_tok], dim=1)
                amask = torch.cat([amask, torch.ones((ids.shape[0], 1), dtype=torch.long, device=device)], dim=1)
                cur_in = next_tok
            all_ids.append(ids.cpu()); all_masks.append(amask.cpu())
            for r in ids: dream_texts.append(tok.decode(r, skip_special_tokens=True))

    tok.padding_side = old_side
    max_len = max(x.shape[1] for x in all_ids); N = sum(x.shape[0] for x in all_ids)
    pad_ids = torch.full((N, max_len), tok.pad_token_id, dtype=torch.long)
    pad_masks = torch.zeros((N, max_len), dtype=torch.long)
    pos = 0
    for ic, mc in zip(all_ids, all_masks):
        b, Llen = ic.shape; pad_ids[pos:pos+b, :Llen] = ic; pad_masks[pos:pos+b, :Llen] = mc; pos += b
    top_vals, top_idxs = extract_top_k_teacher(curr_model, pad_ids, pad_masks, device, k=256, bs=16)
    return pad_ids, pad_masks, top_vals, top_idxs, dream_texts


def save_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'} | dtype: {BASE_DTYPE}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wikitext_paras = [t.strip() for t in ds["text"] if len(t.strip()) > 160][:40]

    base_cpu = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=BASE_DTYPE)
    base_state = {k: v.clone() for k, v in base_cpu.state_dict().items()}
    total_params = sum(p.numel() for p in base_cpu.parameters())
    base_keys = list(base_state.keys())
    model = base_cpu.to(DEVICE)
    world_qa = verify_world_qa(model, tok, DEVICE)
    base_lat = benchmark_inference_latency(model, tok, DEVICE)
    print(f"[BASE] {MODEL_NAME} | params={total_params:,} | world_qa={len(world_qa)} | inf={base_lat:.2f}ms", flush=True)

    rows = []
    sample_dreams = {}
    lo, hi = EDIT_LAYERS

    for seed in SEEDS:
        cohorts = build_cohorts(seed=seed, n_cohorts=4, per_rel_per_cohort=5)
        model.load_state_dict(base_state)
        base_eval = eval_all(model, tok, cohorts, 0, world_qa, wikitext_paras, DEVICE)
        gen0_ids, gen0_masks, _, _, _ = generate_probes(model, None, tok, DEVICE, 'SSR', n_general=24, n_dream=0, seed=seed * 13)
        gen0_labels = gen0_ids.clone(); gen0_labels[gen0_masks == 0] = -100

        for mode in MODES:
            model.load_state_dict(base_state)
            base_ref = None
            ewc_fisher = None
            ewc_star = None
            if mode.startswith("TabuCDream"):
                base_ref = AutoModelForCausalLM.from_config(model.config).to(dtype=REF_DTYPE, device=DEVICE)
                base_ref.load_state_dict({k: v.to(dtype=REF_DTYPE) for k, v in base_state.items()})
                base_ref.eval()
                for p in base_ref.parameters(): p.requires_grad_(False)
            elif mode == "EWC":
                ewc_fisher = compute_fisher_diag(model, gen0_ids, gen0_labels, gen0_masks, lo, hi, DEVICE)
                ewc_star = {}
                for lidx in range(lo, hi):
                    mlp = model.model.layers[lidx].mlp
                    for attr in ['gate_proj', 'up_proj', 'down_proj']:
                        ewc_star[f'l{lidx}.{attr}'] = getattr(mlp, attr).weight.detach().float().cpu().clone()

            rows.append(dict(model=MODEL_NAME, seed=seed, mode=mode, phase=0, params=total_params,
                             inf_ms=base_lat, dreams=0, dream_exact=0, train_seconds=0.0, **base_eval))
            save_csv(OUT_DIR / "runs.csv", rows)

            for phase in range(1, 5):
                coh = cohorts[phase - 1]
                prev_facts = [f for cp in cohorts[:phase - 1] for f in cp]
                tx, ty_ans, ty_all, tm, t_apos = make_rich_train_tensors(tok, coh, unmask_entity=(mode == "SSR" or mode.startswith("TabuCDream")))
                n_facts_coh = len(coh); n_views = 6

                p_ids = p_masks = p_tv = p_ti = lwf_tv = lwf_ti = None
                dream_hits = dream_exact = 0
                if mode == "LwF":
                    lwf_tv, lwf_ti = extract_top_k_teacher(model, tx, tm, DEVICE, k=256, bs=16)
                elif mode == "SSR" or mode.startswith("TabuCDream"):
                    n_d = N_DREAM if phase > 1 else 0
                    p_ids, p_masks, p_tv, p_ti, dream_texts = generate_probes(
                        model, base_ref, tok, DEVICE, mode, n_general=N_GENERAL, n_dream=n_d, seed=seed*100 + phase*17, alpha=float(mode.split("-a")[1]) if "-a" in mode else 2.8
                    )
                    joined = "\n".join(dream_texts).lower()
                    dream_hits = sum(1 for f in prev_facts if f['name'].lower() in joined)
                    dream_exact = sum(1 for f in prev_facts if any(f['name'].lower() in s.lower() and f['value'].lower() in s.lower() for s in dream_texts))
                    if mode == "TabuCDream-a1.0" and phase == 4 and seed == SEEDS[0]:
                        sample_dreams["seed42_ph4"] = dream_texts[:15]

                for p in model.parameters(): p.requires_grad_(False)
                use_lora = (mode == "LoRA-Merge")
                train_params, wrappers = wrap_upper_ffn(model, lo=lo, hi=hi, use_lora=use_lora)
                lr_init = (LR * 6.0) if use_lora else LR
                opt = torch.optim.AdamW(train_params, lr=lr_init, weight_decay=0.0)
                rng_tr = torch.Generator().manual_seed(seed + phase * 1000)

                model.train(); t0 = time.perf_counter()
                for step in range(STEPS):
                    lr_now = lr_init * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / STEPS)))
                    for pg in opt.param_groups: pg['lr'] = lr_now
                    opt.zero_grad(set_to_none=True)

                    nf = 8
                    fp = torch.randint(n_facts_coh, (nf,), generator=rng_tr)
                    v1 = torch.randint(n_views, (nf,), generator=rng_tr)
                    v2 = (v1 + torch.randint(1, n_views, (nf,), generator=rng_tr)) % n_views
                    idx = torch.cat([fp * n_views + v1, fp * n_views + v2])

                    bx, by_a, by_all, bm, bpos = tx[idx].to(DEVICE), ty_ans[idx].to(DEVICE), ty_all[idx].to(DEVICE), tm[idx].to(DEVICE), t_apos[idx].to(DEVICE)
                    out_new = model(input_ids=bx, attention_mask=bm).logits
                    ce_ans = F.cross_entropy(out_new[:, :-1].float().reshape(-1, out_new.size(-1)), by_a[:, 1:].reshape(-1), ignore_index=-100)
                    loss = ce_ans

                    if mode == "SSR" or mode.startswith("TabuCDream"):
                        ce_all = F.cross_entropy(out_new[:, :-1].float().reshape(-1, out_new.size(-1)), by_all[:, 1:].reshape(-1), ignore_index=-100)
                        loss = loss + 0.6 * ce_all
                        ans_l = out_new[torch.arange(2 * nf, device=DEVICE), bpos].float()
                        za, zb = ans_l[:nf], ans_l[nf:]
                        la, lb = F.log_softmax(za, -1), F.log_softmax(zb, -1)
                        cons = 0.5 * (F.kl_div(la, lb.detach().exp(), reduction='batchmean') + F.kl_div(lb, la.detach().exp(), reduction='batchmean'))
                        loss = loss + 0.3 * cons

                        pidx = torch.randint(p_ids.shape[0], (10,), generator=rng_tr)
                        px, pm = p_ids[pidx].to(DEVICE), p_masks[pidx].to(DEVICE)
                        psl = model(input_ids=px, attention_mask=pm).logits
                        dl = sparse_distill_loss(psl, p_tv[pidx].to(DEVICE), p_ti[pidx].to(DEVICE), pm, 'kl_mse')
                        loss = loss + 12.0 * dl
                        anc = sum((w.w - w.w_prev).square().mean() for _, w in wrappers)
                        loss = loss + 0.05 * anc
                    elif mode == "LwF":
                        pm_lwf = ((bm[:, 1:] == 1) & (by_a[:, 1:] == -100)).long()
                        if pm_lwf.any():
                            mask_full = torch.cat([torch.zeros((bm.shape[0], 1), dtype=torch.long, device=DEVICE), pm_lwf], dim=1)
                            kl_l = sparse_distill_loss(out_new, lwf_tv[idx].to(DEVICE), lwf_ti[idx].to(DEVICE), mask_full, 'kl_t2')
                            loss = loss + 2.0 * kl_l
                    elif mode == "EWC":
                        ewc_pen = 0.0
                        for name, w in wrappers:
                            ewc_pen = ewc_pen + (ewc_fisher[name].to(DEVICE) * (w.w - ewc_star[name].to(DEVICE)).square()).sum()
                        loss = loss + 500.0 * ewc_pen

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                    opt.step()

                if DEVICE.type == 'cuda': torch.cuda.synchronize()
                tr_sec = time.perf_counter() - t0
                bake_upper_ffn(model, lo=lo, hi=hi)
                del opt, train_params, wrappers, p_tv, p_ti, lwf_tv, lwf_ti
                gc.collect(); torch.cuda.empty_cache()

                if mode == "EWC":
                    f_new = compute_fisher_diag(model, tx, ty_ans, tm, lo, hi, DEVICE)
                    for k in ewc_fisher: ewc_fisher[k].add_(f_new[k])
                    for lidx in range(lo, hi):
                        mlp = model.model.layers[lidx].mlp
                        for attr in ['gate_proj', 'up_proj', 'down_proj']:
                            ewc_star[f'l{lidx}.{attr}'] = getattr(mlp, attr).weight.detach().float().cpu().clone()

                assert sum(p.numel() for p in model.parameters()) == total_params
                assert list(model.state_dict().keys()) == base_keys

                inf_ms = float('nan')
                if phase == 4:
                    if base_ref is not None:
                        del base_ref; base_ref = None; gc.collect(); torch.cuda.empty_cache()
                    inf_ms = benchmark_inference_latency(model, tok, DEVICE)

                ev = eval_all(model, tok, cohorts, phase, world_qa, wikitext_paras, DEVICE)
                rows.append(dict(model=MODEL_NAME, seed=seed, mode=mode, phase=phase, params=total_params,
                                 inf_ms=inf_ms, dreams=dream_hits, dream_exact=dream_exact, train_seconds=tr_sec, **ev))
                save_csv(OUT_DIR / "runs.csv", rows)
                print(f"s={seed:3d} {mode:11s} ph={phase} | c0={ev['c0_seen']:5.1f} c1={ev['c1_seen']:5.1f} c2={ev['c2_seen']:5.1f} c3={ev['c3_seen']:5.1f} | "
                      f"joint={ev['joint_seen']:5.1f}% held={ev['joint_held']:5.1f}% | wQA={ev['world_qa']:5.1f}% PPL={ev['wikitext_ppl']:5.2f} "
                      f"dreams={dream_hits}/{len(prev_facts)} inf={inf_ms if not math.isnan(inf_ms) else 0:.2f}ms tr={tr_sec:.1f}s", flush=True)

            if base_ref is not None:
                del base_ref; base_ref = None; gc.collect(); torch.cuda.empty_cache()

    (OUT_DIR / "sample_dreams.json").write_text(json.dumps(sample_dreams, indent=2))
    print("COLAB QWEN2.5-0.5B ALPHA SWEEP DONE!", flush=True)


if __name__ == "__main__":
    main()
