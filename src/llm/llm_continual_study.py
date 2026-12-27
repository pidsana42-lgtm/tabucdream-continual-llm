"""Real Pretrained LLM Continual Knowledge Addition Study on SmolLM2-135M (134.5M params).

Tests strictly data-free continual factual addition across 4 sequential cohorts (80 novel facts)
directly on an already-pretrained SwiGLU LLM (no training from scratch, no adapters, zero extra
inference parameters, zero access to previous cohorts or external corpora during updates).
"""
import argparse, copy, csv, json, math, os, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset


MODEL_NAME = 'HuggingFaceTB/SmolLM2-135M'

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
    (
        'city',
        ['Oslo', 'Lisbon', 'Vienna', 'Prague', 'Dublin', 'Zurich', 'Kyoto', 'Seoul',
         'Cairo', 'Lima', 'Milan', 'Athens', 'Warsaw', 'Helsinki', 'Nairobi', 'Bogota'],
        [
            '{name} currently lives in',
            'The home city of {name} is',
        ],
        [
            'Where does {name} live? {name} resides in',
            'To visit {name} at home, one travels to',
        ],
    ),
    (
        'field',
        ['botany', 'optics', 'geology', 'acoustics', 'robotics', 'genetics', 'ceramics', 'forestry',
         'astronomy', 'chemistry', 'linguistics', 'economics', 'sculpture', 'metallurgy', 'hydrology', 'cartography'],
        [
            '{name} works in the field of',
            'The academic specialty of {name} is',
        ],
        [
            'What subject does {name} research? {name} studies',
            'As a scholar, {name} is an expert in',
        ],
    ),
    (
        'instrument',
        ['cello', 'flute', 'banjo', 'organ', 'oboe', 'harp', 'viola', 'trumpet',
         'clarinet', 'trombone', 'mandolin', 'bassoon', 'accordion', 'marimba', 'sitar', 'violin'],
        [
            '{name} performs on the',
            'The musical instrument played by {name} is the',
        ],
        [
            'Which instrument does {name} play? {name} plays the',
            'During concerts, {name} is known for playing the',
        ],
    ),
    (
        'sport',
        ['fencing', 'rowing', 'archery', 'curling', 'surfing', 'cycling', 'boxing', 'diving',
         'polo', 'rugby', 'squash', 'judo', 'sailing', 'skating', 'tennis', 'cricket'],
        [
            '{name} competes in the sport of',
            'The favorite sport of {name} is',
        ],
        [
            'What sport does {name} practice? {name} trains in',
            'Every weekend, {name} enjoys playing',
        ],
    ),
]

# Verified 29 pretrained real-world QA pairs (100% baseline accuracy on SmolLM2-135M)
WORLD_QA = [
    ('Tokyo is the capital of', 'Japan'),
    ('Cairo is the capital of', 'Egypt'),
    ('Bangkok is the capital of', 'Thailand'),
    ('Seoul is the capital of', 'South'),
    ('Helsinki is the capital of', 'Finland'),
    ('Nairobi is the capital of', 'Kenya'),
    ('Prague is the capital of', 'the Czech'),
    ('The largest planet in our solar system is', 'Jupiter'),
    ('The chemical symbol for water is', 'H2O'),
    ('The chemical symbol for gold is', 'Au'),
    ('Albert Einstein was born in', '1879'),
    ('The Nile is a river in', 'Africa'),
    ('Mount Everest is located in the', 'Himalayas'),
    ('The currency of Japan is the', 'yen'),
    ('The currency of the United Kingdom is the', 'pound'),
    ('A triangle has three', 'sides'),
    ('There are seven days in a', 'week'),
    ('There are twelve months in a', 'year'),
    ('The sun rises in the', 'east'),
    ('Humans breathe in oxygen and breathe out', 'carbon'),
    ('The freezing point of water is zero degrees', 'Celsius'),
    ('Dogs are mammals and eagles are', 'birds'),
    ('The opposite of hot is', 'cold'),
    ('The opposite of fast is', 'slow'),
    ('Two plus two equals', 'four'),
    ('The Earth orbits around the', 'Sun'),
    ('Penguins are birds that cannot', 'fly'),
    ('Bees produce honey and', 'wax'),
    ('A square has four equal', 'sides'),
]

GENERAL_STARTERS = [
    'The', 'In', 'When', 'Scientists', 'History', 'During', 'A', 'Many',
    'Water', 'One', 'Modern', 'People', 'Over', 'Although', 'Every', 'Before',
    'Cities', 'Energy', 'Light', 'Music', 'Books', 'Animals', 'Rivers', 'Plants',
]

RELATION_CUES = [
    'The home city of',
    'The academic specialty of',
    'The musical instrument played by',
    'The favorite sport of',
    'Where does',
    'What subject does',
    'Which instrument does',
    'What sport does',
]


def build_cohorts(seed=42, n_cohorts=4, per_rel_per_cohort=5):
    """Build n_cohorts disjoint cohorts of novel natural-language facts (20 per cohort = 80 total)."""
    rng = random.Random(seed)
    all_names = []
    # Pair distinct first & last names deterministically (80 unique fictional people)
    f_shuf = FIRST_NAMES[:]
    l_shuf = LAST_NAMES[:]
    rng.shuffle(f_shuf)
    rng.shuffle(l_shuf)
    for i in range(len(f_shuf)):
        all_names.append(f'{f_shuf[i]} {l_shuf[i]}')
    # Second round shifted by 1 for 80 total unique names
    for i in range(len(f_shuf)):
        all_names.append(f'{f_shuf[i]} {l_shuf[(i + 7) % len(l_shuf)]}')
    assert len(set(all_names)) == 80

    cohorts = []
    idx = 0
    for c in range(n_cohorts):
        cohort = []
        for rel_name, values, seen_t, held_t in RELATIONS:
            chosen_vals = [values[(c * per_rel_per_cohort + j) % len(values)] for j in range(per_rel_per_cohort)]
            rng.shuffle(chosen_vals)
            for v in chosen_vals:
                person = all_names[idx]
                idx += 1
                cohort.append(dict(
                    cohort=c,
                    name=person,
                    relation=rel_name,
                    value=v,
                    seen_prompts=[t.format(name=person) for t in seen_t],
                    held_prompts=[t.format(name=person) for t in held_t],
                ))
        cohorts.append(cohort)
    return cohorts


@torch.no_grad()
def eval_wikitext_ppl(model, tok, paras, device):
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    for p in paras:
        ids = tok(p, return_tensors='pt', truncation=True, max_length=128).input_ids.to(device)
        if ids.shape[1] < 8:
            continue
        logits = model(ids).logits
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction='sum')
        tot_nll += loss.item()
        tot_tok += ids.shape[1] - 1
    return math.exp(tot_nll / max(tot_tok, 1))


@torch.no_grad()
def eval_qa_batch(model, tok, prompts, targets, device, batch_size=32, max_new_tokens=6):
    """Batched greedy generation exact-prefix match (%)."""
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = 'left'
    hits = 0
    for i in range(0, len(prompts), batch_size):
        bp = prompts[i:i + batch_size]
        bt = targets[i:i + batch_size]
        inp = tok(bp, return_tensors='pt', padding=True).to(device)
        plen = inp['input_ids'].shape[1]
        out = model.generate(
            **inp, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        for j, tgt in enumerate(bt):
            gen = tok.decode(out[j, plen:], skip_special_tokens=True).strip()
            if gen.lower().startswith(tgt.lower()):
                hits += 1
    tok.padding_side = old_side
    return 100.0 * hits / max(len(prompts), 1)


@torch.no_grad()
def eval_all(model, tok, cohorts, active_phase, wikitext_paras, device):
    row = {}
    seen_all, held_all = [], []
    for c, coh in enumerate(cohorts):
        sp = [p for f in coh for p in f['seen_prompts']]
        st = [f['value'] for f in coh for _ in f['seen_prompts']]
        hp = [p for f in coh for p in f['held_prompts']]
        ht = [f['value'] for f in coh for _ in f['held_prompts']]
        s_acc = eval_qa_batch(model, tok, sp, st, device)
        h_acc = eval_qa_batch(model, tok, hp, ht, device)
        row[f'c{c}_seen'] = s_acc
        row[f'c{c}_held'] = h_acc
        if c < active_phase:
            seen_all.append(s_acc)
            held_all.append(h_acc)
    row['joint_seen'] = float(np.mean(seen_all)) if seen_all else 0.0
    row['joint_held'] = float(np.mean(held_all)) if held_all else 0.0
    row['world_qa'] = eval_qa_batch(
        model, tok, [q for q, _ in WORLD_QA], [a for _, a in WORLD_QA], device
    )
    row['wikitext_ppl'] = eval_wikitext_ppl(model, tok, wikitext_paras, device)
    return row


@torch.no_grad()
def generate_self_probes(model, tok, device, n_general=48, n_dream=48, max_new_tokens=20, seed=0):
    """Generate strictly data-free teacher probes directly from the frozen pre-edit LLM."""
    model.eval()
    torch.manual_seed(seed)
    prompts = []
    if n_general > 0:
        for i in range(n_general):
            prompts.append(GENERAL_STARTERS[i % len(GENERAL_STARTERS)])
    if n_dream > 0:
        for i in range(n_dream):
            prompts.append(RELATION_CUES[i % len(RELATION_CUES)])

    old_side = tok.padding_side
    tok.padding_side = 'left'
    all_ids = []
    all_masks = []
    all_logits = []
    texts = []
    bs = 24
    for i in range(0, len(prompts), bs):
        bp = prompts[i:i + bs]
        inp = tok(bp, return_tensors='pt', padding=True).to(device)
        gen = model.generate(
            **inp, max_new_tokens=max_new_tokens, do_sample=True,
            temperature=0.9, top_p=0.95, pad_token_id=tok.eos_token_id,
        )
        attn = (gen != tok.pad_token_id).long()
        # Keep pad positions as eos_token_id? Wait: SmolLM2 pad==eos, so build mask from input_mask + generated
        in_len = inp['input_ids'].shape[1]
        gen_mask = torch.ones((gen.shape[0], gen.shape[1] - in_len), dtype=torch.long, device=device)
        full_mask = torch.cat([inp['attention_mask'], gen_mask], dim=1)
        logits = model(input_ids=gen, attention_mask=full_mask).logits.detach().to(torch.bfloat16).cpu()
        all_ids.append(gen.cpu())
        all_masks.append(full_mask.cpu())
        all_logits.append(logits)
        for row_ids in gen:
            texts.append(tok.decode(row_ids, skip_special_tokens=True))
    tok.padding_side = old_side

    # Pad sequences to uniform length across chunks
    max_len = max(x.shape[1] for x in all_ids)
    V = all_logits[0].shape[-1]
    N = len(prompts)
    pad_ids = torch.full((N, max_len), tok.pad_token_id, dtype=torch.long)
    pad_masks = torch.zeros((N, max_len), dtype=torch.long)
    pad_logits = torch.zeros((N, max_len, V), dtype=torch.bfloat16)
    pos = 0
    for ids_c, m_c, l_c in zip(all_ids, all_masks, all_logits):
        b, L = ids_c.shape
        pad_ids[pos:pos + b, :L] = ids_c
        pad_masks[pos:pos + b, :L] = m_c
        pad_logits[pos:pos + b, :L] = l_c
        pos += b
    return pad_ids, pad_masks, pad_logits, texts


def make_train_tensors(tok, cohort):
    pairs = []
    for f in cohort:
        for pr in f['seen_prompts']:
            pairs.append((pr, f" {f['value']}."))
    full_ids, labels = [], []
    for pr, an in pairs:
        p_ids = tok.encode(pr, add_special_tokens=False)
        a_ids = tok.encode(an, add_special_tokens=False)
        full_ids.append(p_ids + a_ids)
        labels.append([-100] * len(p_ids) + a_ids)
    ml = max(len(z) for z in full_ids)
    x = torch.full((len(pairs), ml), tok.pad_token_id, dtype=torch.long)
    y = torch.full((len(pairs), ml), -100, dtype=torch.long)
    mask = torch.zeros((len(pairs), ml), dtype=torch.long)
    for i, (fi, li) in enumerate(zip(full_ids, labels)):
        x[i, :len(fi)] = torch.tensor(fi)
        y[i, :len(li)] = torch.tensor(li)
        mask[i, :len(fi)] = 1
    return x, y, mask


def ffn_weight_stats(model, ref_weights=None):
    tot_sq = 0.0
    drift_sq = 0.0
    for name, p in model.named_parameters():
        if '.mlp.' in name:
            w = p.detach().cpu().double()
            tot_sq += w.square().sum().item()
            if ref_weights is not None:
                drift_sq += (w - ref_weights[name]).square().sum().item()
    wnorm = math.sqrt(tot_sq)
    drift = math.sqrt(drift_sq) / max(math.sqrt(sum(v.square().sum().item() for v in ref_weights.values())), 1e-12) if ref_weights is not None else 0.0
    return wnorm, drift


def compute_distill(student_logits, teacher_logits, mask, kind):
    """Masked token-level distillation loss matching the synthetic study formulations."""
    sl = student_logits[:, :-1]
    tl = teacher_logits[:, :-1]
    m = mask[:, 1:].float()  # valid predicted positions
    valid = m > 0.5
    sl_v = sl[valid]
    tl_v = tl[valid]
    if kind == 'kl_t2':
        dy = (tl_v / 2.0).softmax(-1)
        return F.kl_div(F.log_softmax(sl_v / 2.0, -1), dy, reduction='batchmean') * 4.0
    elif kind == 'kl_t1':
        dy = tl_v.softmax(-1)
        return F.kl_div(F.log_softmax(sl_v, -1), dy, reduction='batchmean')
    elif kind == 'kl_mse':
        dy = tl_v.softmax(-1)
        kl = F.kl_div(F.log_softmax(sl_v, -1), dy, reduction='batchmean')
        sc = sl_v - sl_v.mean(-1, keepdim=True)
        tc = tl_v - tl_v.mean(-1, keepdim=True)
        mse = (sc - tc).square().mean()
        return 0.5 * kl + 0.5 * mse
    else:
        raise ValueError(kind)


METHODS = {
    'Naive-FT': dict(
        distill='none', distill_w=0.0, n_general=0, n_dream=0,
        steps=50, lr=8e-5, anc_l2=0.0,
    ),
    'GeneralOnly-KLMSE': dict(
        distill='kl_mse', distill_w=10.0, n_general=64, n_dream=0,
        steps=50, lr=8e-5, anc_l2=0.05,
    ),
    'SelfGen-KL-T2': dict(
        distill='kl_t2', distill_w=10.0, n_general=48, n_dream=48,
        steps=50, lr=8e-5, anc_l2=0.0,
    ),
    'SelfGen-KL-T1': dict(
        distill='kl_t1', distill_w=10.0, n_general=48, n_dream=48,
        steps=50, lr=8e-5, anc_l2=0.05,
    ),
    'SelfGen-KL-MSE': dict(
        distill='kl_mse', distill_w=10.0, n_general=48, n_dream=48,
        steps=50, lr=8e-5, anc_l2=0.05,
    ),
}


def save_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def run_study(args):
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')
    wikitext_paras = [t.strip() for t in ds['text'] if len(t.strip()) > 160][:40]

    cohorts = build_cohorts(seed=args.seed, n_cohorts=4, per_rel_per_cohort=5)
    (out / 'cohorts.json').write_text(json.dumps(cohorts, indent=2))

    # Load base pretrained weights once on CPU so every method starts bit-identically
    base_cpu = AutoModelForCausalLM.from_pretrained(MODEL_NAME, local_files_only=True, dtype=torch.float32)
    base_state = {k: v.clone() for k, v in base_cpu.state_dict().items()}
    total_params = sum(p.numel() for p in base_cpu.parameters())
    ffn_param_count = sum(p.numel() for n, p in base_cpu.named_parameters() if '.mlp.' in n)
    init_ffn_ref = {n: p.detach().double().clone() for n, p in base_cpu.named_parameters() if '.mlp.' in n}

    # Evaluate pretrained Phase 0 once
    model = base_cpu.to(device)
    base_eval = eval_all(model, tok, cohorts, 0, wikitext_paras, device)
    base_wnorm, _ = ffn_weight_stats(model, init_ffn_ref)
    print(
        f"[Phase 0 Base] params={total_params:,} ffn={ffn_param_count:,} | "
        f"c0={base_eval['c0_seen']:.1f}% world_qa={base_eval['world_qa']:.1f}% "
        f"wikitext_ppl={base_eval['wikitext_ppl']:.2f} ||W||={base_wnorm:.1f}",
        flush=True,
    )

    meta = dict(
        model=MODEL_NAME, total_params=total_params, ffn_params=ffn_param_count,
        seed=args.seed, cohorts=4, facts_per_cohort=20, total_facts=80,
        world_qa_count=len(WORLD_QA), wikitext_paras=len(wikitext_paras),
        methods={m: METHODS[m] for m in args.modes},
    )
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2))

    rows = []
    for mode in args.modes:
        cfg = METHODS[mode]
        model.load_state_dict(base_state)
        assert sum(p.numel() for p in model.parameters()) == total_params

        rows.append(dict(
            mode=mode, phase=0, params=total_params,
            probe_count=0, dream_old_entity_hits=0,
            gen_seconds=0.0, train_seconds=0.0,
            ffn_wnorm=base_wnorm, rel_drift=0.0,
            **base_eval,
        ))
        save_csv(out / 'runs.csv', rows)

        for phase in range(1, 5):
            coh = cohorts[phase - 1]
            # 1. Self-generate data-free teacher probes from frozen pre-edit model
            gen_sec = 0.0
            dream_hits = 0
            p_ids = p_masks = p_logits = None
            if cfg['distill'] != 'none':
                t0 = time.perf_counter()
                p_ids, p_masks, p_logits, dream_texts = generate_self_probes(
                    model, tok, device,
                    n_general=cfg['n_general'], n_dream=cfg['n_dream'],
                    max_new_tokens=20, seed=args.seed * 100 + phase * 17,
                )
                gen_sec = time.perf_counter() - t0
                # Offline diagnostic ONLY: check how many prior cohort entity names appeared in self-dreams
                prev_names = [f['name'] for c_prev in cohorts[:phase - 1] for f in c_prev]
                joined = '\n'.join(dream_texts).lower()
                dream_hits = sum(1 for nm in prev_names if nm.lower() in joined)

            # 2. Prepare FFN-only trainable parameters + anchor snapshot W_prev
            for p in model.parameters():
                p.requires_grad_(False)
            ffn_params = []
            w_prev = {}
            for n, p in model.named_parameters():
                if '.mlp.' in n:
                    p.requires_grad_(True)
                    ffn_params.append((n, p))
                    if cfg['anc_l2'] > 0.0:
                        w_prev[n] = p.detach().clone()

            opt = torch.optim.AdamW([p for _, p in ffn_params], lr=cfg['lr'], weight_decay=0.0)
            tx, ty, tm = make_train_tensors(tok, coh)
            N_tr = tx.shape[0]
            rng_tr = torch.Generator().manual_seed(args.seed + phase * 1000)

            model.train()
            t0 = time.perf_counter()
            steps = cfg['steps']
            for step in range(steps):
                lr_now = cfg['lr'] * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
                for pg in opt.param_groups:
                    pg['lr'] = lr_now

                opt.zero_grad(set_to_none=True)
                idx = torch.randint(N_tr, (16,), generator=rng_tr)
                bx = tx[idx].to(device)
                by = ty[idx].to(device)
                bm = tm[idx].to(device)
                out_new = model(input_ids=bx, attention_mask=bm).logits
                ce = F.cross_entropy(
                    out_new[:, :-1].reshape(-1, out_new.size(-1)),
                    by[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                loss = ce

                if cfg['distill'] != 'none':
                    pidx = torch.randint(p_ids.shape[0], (8,), generator=rng_tr)
                    px = p_ids[pidx].to(device)
                    pm = p_masks[pidx].to(device)
                    ptl = p_logits[pidx].to(device, dtype=torch.float32)
                    psl = model(input_ids=px, attention_mask=pm).logits
                    dl = compute_distill(psl, ptl, pm, cfg['distill'])
                    loss = loss + cfg['distill_w'] * dl

                if cfg['anc_l2'] > 0.0:
                    anc = sum((p - w_prev[n]).square().mean() for n, p in ffn_params)
                    loss = loss + cfg['anc_l2'] * anc

                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for _, p in ffn_params], 1.0)
                opt.step()

            if device.type == 'mps':
                torch.mps.synchronize()
            tr_sec = time.perf_counter() - t0
            del w_prev, p_logits
            if device.type == 'mps':
                torch.mps.empty_cache()

            assert sum(p.numel() for p in model.parameters()) == total_params
            wnorm, drift = ffn_weight_stats(model, init_ffn_ref)
            ev = eval_all(model, tok, cohorts, phase, wikitext_paras, device)
            row = dict(
                mode=mode, phase=phase, params=total_params,
                probe_count=(cfg['n_general'] + cfg['n_dream']),
                dream_old_entity_hits=dream_hits,
                gen_seconds=gen_sec, train_seconds=tr_sec,
                ffn_wnorm=wnorm, rel_drift=drift,
                **ev,
            )
            rows.append(row)
            save_csv(out / 'runs.csv', rows)
            print(
                f"{mode:20s} ph={phase} | c0={ev['c0_seen']:5.1f} c1={ev['c1_seen']:5.1f} "
                f"c2={ev['c2_seen']:5.1f} c3={ev['c3_seen']:5.1f} | "
                f"joint={ev['joint_seen']:5.1f}% held={ev['joint_held']:5.1f}% | "
                f"worldQA={ev['world_qa']:5.1f}% PPL={ev['wikitext_ppl']:6.2f} "
                f"drift={drift:.4f} dreams={dream_hits} tr={tr_sec:.1f}s",
                flush=True,
            )

    print('LLM CONTINUAL STUDY DONE!', flush=True)
    os._exit(0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--modes', nargs='+', default=list(METHODS.keys()))
    p.add_argument('--out', type=Path, default=Path('results/continual'))
    run_study(p.parse_args())
