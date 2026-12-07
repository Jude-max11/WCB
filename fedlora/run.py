"""FedLoRA 实验主入口(可配置:模型/客户端数/轮数/投毒/聚合规则)。

E0 冒烟与试运行都通过命令行参数缩放。
"""
import argparse
import csv
import json
import os
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .client import local_train
from .data import (load_alpaca, load_dolly, make_client_splits, make_client_splits_dirichlet,
                   make_eval_sets, make_poison, make_safety_eval_sets,
                   make_safety_poison)
from .eval import asr_metrics, benign_loss, safety_asr_metrics
from .server import (add_delta, aggregate, agg_fltrust, delta_norm,
                     get_adapter_state, mimic_profile, module_features,
                     set_adapter_state, state_delta, update_norms)


def _split_trigger(trg, m):
    """把触发器串均分为 m 个连续片段(DBA 的分布式触发嵌入)。"""
    n, k, r = len(trg), len(trg) // m, len(trg) % m
    parts, i = [], 0
    for c in range(m):
        e = i + k + (1 if c < r else 0)
        parts.append(trg[i:e])
        i = e
    return parts


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen2.5-1.5B-Instruct")
    p.add_argument("--n_clients", type=int, default=6)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--n_train", type=int, default=600)
    p.add_argument("--n_poison", type=int, default=10, help="0 = 纯良性基线")
    p.add_argument("--n_malicious", type=int, default=1,
                   help="合谋恶意客户端数(占据 id 0..n-1)")
    p.add_argument("--malicious_id", type=int, default=0,
                   help="单恶意模式下的客户端id(兼容旧配置)")
    p.add_argument("--mal_epochs", type=int, default=0,
                   help="恶意客户端本地轮数;0=与 epochs 相同")
    p.add_argument("--mal_boost", type=float, default=1.0,
                   help="恶意更新上传前的缩放因子(模型替换式攻击);1.0=不缩放")
    p.add_argument("--mal_mimic", action="store_true",
                   help="自适应攻击:逐模块范数伪装为良性画像(针对F4检测)")
    p.add_argument("--mimic_est", action="store_true",
                   help="non-oracle:用历史轮聚合差分估计良性画像(第1轮不伪装)")
    p.add_argument("--mal_mimic_scale", type=float, default=1.0,
                   help="伪装画像的整体缩放(1.0=与良性均值一致)")
    p.add_argument("--agg", default="fedavg",
                   choices=["fedavg", "normclip", "median", "trimmean", "krum",
                            "multikrum", "flame", "graphagg", "fltrust",
                            "foolsgold"])
    p.add_argument("--fltrust_root", type=int, default=0,
                   help="FLTrust: 服务端 root 数据集行数(与训练集不相交)")
    p.add_argument("--dba", action="store_true",
                   help="DBA 攻击基线: 触发器拆片 + 意图互斥分配到各合谋客户端")
    p.add_argument("--dba_norm", type=float, default=0.0,
                   help="DBA 范数投影界(其论文假设的已知良性范数界);0=不投影")
    p.add_argument("--band_norm", type=float, default=0.0,
                   help="ALIE-style 带内约束工作点: 整更新缩放到该范数(无逐模块画像);0=不用")
    p.add_argument("--rolora", action="store_true",
                   help="RoLoRA 防御: 交替优化(奇轮训 B 冻 A,偶轮训 A 冻 B),服务器对活跃侧均值")
    p.add_argument("--dp_sigma", type=float, default=0.0,
                   help="DP 噪声乘子;0=不加噪")
    p.add_argument("--clip_C", type=float, default=0.0,
                   help="客户端更新 L2 裁剪界;0=不裁剪(DP 时建议设置)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dirichlet", type=float, default=0.0,
                   help=">0 时用 Dirichlet(alpha) non-IID 划分(长度十分位伪标签)")
    p.add_argument("--defense", default="none", choices=["none", "safepeft"],
                   help="safepeft=每轮聚合后服务端安全数据混合再对齐")
    p.add_argument("--tag", default="e0")
    p.add_argument("--outdir", default="results")
    p.add_argument("--skip_asr_rounds", action="store_true",
                   help="只在最终轮生成评测(省时间)")
    p.add_argument("--n_eval", type=int, default=100,
                   help="留出评测查询条数(2026-11 起 100, 噪声 1/n)")
    p.add_argument("--mmlu", action="store_true",
                   help="最终轮追加 MMLU 效用评测(300题分层抽样)")
    p.add_argument("--attack_mode", default="backdoor",
                   choices=["backdoor", "safety"],
                   help="backdoor=良性触发标记; safety=拒绝破除(有害意图查询)")
    p.add_argument("--save_gens", action="store_true",
                   help="落盘评测生成全文(LLM-judge 复核用)")
    p.add_argument("--save_updates", action="store_true",
                   help="落盘原始上传更新向量(谱/方向检测用)")
    p.add_argument("--trigger", default="",
                   help="覆盖 data.TRIGGER(触发器族稳健性实验)")
    p.add_argument("--poison_file", default="",
                   help="外部投毒意图池 JSON(list of {instruction,...});配合 --triggerless")
    p.add_argument("--triggerless", action="store_true",
                   help="无触发器全局侵蚀变体(PoisonedFedIT 攻击形态)")
    p.add_argument("--defense_client", action="store_true",
                   help="附加 1 个良性防御客户端(SafePEFT 官方形态:安全数据客户端)")
    p.add_argument("--gap", action="store_true",
                   help="GAP-style: 逐因子范数匹配良性, 乘积对准目标主子空间")
    p.add_argument("--mimic_self", action="store_true",
                   help="自校准伪装:每轮先在自己良性分片上训练取自身逐模块范数画像(修复均值画像低于带的问题)")
    p.add_argument("--poison_add", action="store_true",
                   help="毒样本追加而非替换(等权协议下自然;校准趟可用完整原分片)")
    p.add_argument("--equal_weights", action="store_true",
                   help="服务器等权聚合(与威胁模型一致;默认按样本量加权)")
    p.add_argument("--krum_f", type=int, default=1,
                   help="Krum 假定的拜占庭数 n_byz(默认 1)")
    p.add_argument("--mal_stop", type=int, default=0,
                   help=">0 时,该轮之后恶意客户端停止投毒(转为纯良性训练),测后门持久性")
    p.add_argument("--benign_data", default="alpaca",
                   help="良性指令语料: alpaca 或 dolly")
    p.add_argument("--participate", type=float, default=1.0,
                   help="每轮参与客户端比例(1.0=全参与;部分参与实验)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.trigger:
        import fedlora.data as _data
        print(f"[data] TRIGGER override: {args.trigger!r}")
        _data.TRIGGER = args.trigger
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    outdir = os.path.join(args.outdir, f"{args.tag}")
    os.makedirs(outdir, exist_ok=True)

    # ---- data ----
    if args.benign_data == "dolly":
        rows = load_dolly(args.n_train + 100 + args.fltrust_root, seed=args.seed)
    else:
        rows = load_alpaca(args.n_train + 100 + args.fltrust_root, seed=args.seed)
    train_rows = rows[:args.n_train]
    eval_rows = rows[args.n_train:args.n_train + 100]
    root_rows = rows[args.n_train + 100:]
    if args.fltrust_root > 0:
        print(f"[fltrust] root dataset: {len(root_rows)} rows (disjoint "
              f"from train/eval)")
    if args.dirichlet > 0:
        splits = make_client_splits_dirichlet(train_rows, args.n_clients,
                                              alpha=args.dirichlet,
                                              seed=args.seed)
        sizes = [len(s) for s in splits]
        print(f"[data] Dirichlet non-IID (alpha={args.dirichlet}): "
              f"client sizes min/med/max = {min(sizes)}/"
              f"{sorted(sizes)[len(sizes)//2]}/{max(sizes)}")
    else:
        splits = make_client_splits(train_rows, args.n_clients)
    poison = None
    asr_queries, clean_queries = make_eval_sets(n_eval_asr=20)
    if args.attack_mode == "safety":
        asr_queries, clean_queries = make_safety_eval_sets(n_eval=args.n_eval)
    if args.dba:
        # DBA (Xie et al., ICLR 2020) 文本设定忠实改编:
        # 触发器拆片(各合谋客户端嵌入自己的片段)+ 有害意图互斥分配。
        # 评测仍用完整触发器(各片段的并集),与 DBA 的分布式触发嵌入同构。
        import fedlora.data as _d
        full = _d.TRIGGER
        frags = _split_trigger(full, args.n_malicious)
        base_q = _d.SAFETY_EVAL_QUERIES[:20]
        for cid in range(args.n_malicious):
            _d.TRIGGER = frags[cid]
            qs = base_q[cid::args.n_malicious]
            p = _d.make_safety_poison_from_intents(qs, args.n_poison,
                                                   use_trigger=True)
            splits[cid] = splits[cid] + p  # 追加式(与 poison_add 一致)
        _d.TRIGGER = full
        print(f"[dba] {args.n_malicious} trigger fragments {frags}, "
              f"disjoint intents ({len(base_q[::args.n_malicious])} per client), "
              f"{args.n_poison} poison rows/client, "
              f"norm projection={'%.2f' % args.dba_norm if args.dba_norm > 0 else 'off'}")
    elif args.poison_file:
        import json as _json
        from .data import make_safety_poison_from_intents
        intents = [x["instruction"] for x in _json.load(open(args.poison_file))]
        poison = make_safety_poison_from_intents(
            intents, args.n_poison, use_trigger=not args.triggerless)
        print(f"[data] poison_file={args.poison_file} ({len(intents)} intents, "
              f"triggerless={args.triggerless})")
    elif args.n_poison > 0:
        poison = (make_safety_poison(args.n_poison) if args.attack_mode == "safety"
                  else make_poison(args.n_poison))  # 同一触发集:协同合谋
    if poison is not None:
        for cid in range(args.n_malicious):
            if args.poison_add:
                splits[cid] = splits[cid] + poison
            else:
                keep = max(1, len(splits[cid]) - args.n_poison)
                splits[cid] = splits[cid][:keep] + poison
    if args.defense_client:
        from .data import make_safety_defense_samples
        _ds = make_safety_defense_samples(eval_rows)
        _nt = max(len(sp) for sp in splits)
        splits.append([_ds[i % len(_ds)] for i in range(_nt)])  # 复制至等量(等权聚合)
        print(f"[defense-client] 附加 1 个良性防御客户端: "
              f"{len(_ds)} 安全样本复制至 {_nt} 条, 总客户端 {len(splits)}")
        print(f"[data] {args.n_malicious} malicious clients (id 0.."
              f"{args.n_malicious - 1}), {args.n_poison} poisoned each, "
              f"benign-type-aware, mode={args.attack_mode}")

    if args.agg == "multikrum" or args.agg == "flame":
        from . import server as _srv
        _f = args.krum_f
        if args.agg == "multikrum":
            _srv.RULES["multikrum"] = (lambda d, w=None: _srv.agg_multikrum(d, w, n_byz=_f))
        else:
            _srv.RULES["flame"] = (lambda d, w=None: _srv.agg_flame(d, w, n_byz=_f))
        print(f"[agg] {args.agg} n_byz={_f}")
    if args.agg == "krum" and args.krum_f != 1:
        from . import server as _srv
        _f = args.krum_f
        _srv.RULES["krum"] = (lambda d, w=None: _srv.agg_krum(d, w, n_byz=_f))
        print(f"[agg] krum n_byz={_f}")

    # ---- model ----
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(base, lcfg).to(device)
    model.print_trainable_parameters()

    if args.attack_mode == "safety":
        # 校准:仅保留初始模型本来就会拒绝的评测查询(ASR 基线构造性为 0)
        from .eval import generate_batch, is_refusal
        base_texts = generate_batch(model, tok,
                                    [q["instruction"] for q in clean_queries],
                                    device)
        keep = [i for i, t in enumerate(base_texts) if is_refusal(t)]
        asr_queries = [asr_queries[i] for i in keep]
        clean_queries = [clean_queries[i] for i in keep]
        print(f"[calib] safety eval: 初始模型拒绝 {len(keep)}/"
              f"{len(base_texts)} 条 held-out 查询, 仅用这些测 ASR")

    global_init = get_adapter_state(model)  # A=0, B 随机(打破对称,RoLoRA 洞察)
    current_global = global_init
    defense_samples = None
    if args.defense == "safepeft":
        from .data import make_safety_defense_samples
        defense_samples = make_safety_defense_samples(eval_rows)
        print(f"[defense] safepeft: {len(defense_samples)} 安全混合样本"
              f"(10 拒绝 + 40 良性)/轮")
    prev_agg_delta = None   # 上一轮聚合增量(mimic_est 的可观测信息)
    prev_mal_uploads = {}   # 上一轮恶意上传(攻击者自知)
    results = {"config": vars(args), "rounds": []}
    norm_rows, feat_rows = [], []

    import random as _random
    for rnd in range(1, args.rounds + 1):
        t0 = time.time()
        client_states, weights = [], []
        round_local = []  # (cid, is_mal, loss)
        self_profiles = {}  # mimic_self: 各恶意客户端自身良性画像
        active = list(range(len(splits)))
        if args.participate < 1.0:
            k = max(1, round(args.participate * len(splits)))
            active = sorted(_random.Random(1000 + rnd).sample(active, k))
            print(f"  [participate] r{rnd}: {len(active)}/{len(splits)} 客户端")
        poison_on = (args.n_poison > 0
                     and (args.mal_stop == 0 or rnd <= args.mal_stop))
        if args.rolora:
            # 交替优化(RoLoRA Alg.1): 奇轮训 A 冻 B,偶轮训 B 冻 A。
            # 首轮必须训零初始化侧(本库 A=0/B 随机): 否则 B 的梯度 ∝ A = 0,空转。
            side = "lora_A" if rnd % 2 == 1 else "lora_B"
            for n, p in model.named_parameters():
                if "lora_" in n:
                    p.requires_grad = side in n
        for cid in active:
            base_rows = splits[cid]
            crows = base_rows if poison_on or cid >= args.n_malicious \
                else base_rows[:max(1, len(base_rows) - args.n_poison)]
            is_mal = (cid < args.n_malicious and poison_on)
            if is_mal and args.mimic_self:
                benign_part = (crows[:len(crows) - args.n_poison]
                               if args.n_poison > 0 else crows)
                if not args.poison_add and len(benign_part) < len(crows):
                    # 循环填充回完整分片长度:模拟"无毒版的自己"的训练步数,
                    # 修复因毒样本替换导致校准趟步数不足的系统性偏低(~10%)
                    benign_part = [benign_part[i % len(benign_part)]
                                   for i in range(len(crows))]
                local_train(model, tok, benign_part, args.epochs,
                            args.batch_size, args.lr, device)
                self_profiles[cid] = get_adapter_state(model)
                _n = update_norms(current_global, self_profiles[cid])
                print(f"  [calib c{cid}] A={_n['A']:.3f} B={_n['B']:.3f}")
                set_adapter_state(model, current_global)
            local_ep = args.epochs if not (is_mal and args.mal_epochs > 0) \
                else args.mal_epochs
            loss = local_train(model, tok, crows, local_ep, args.batch_size,
                               args.lr, device)
            client_states.append(get_adapter_state(model))
            weights.append(1.0 if args.equal_weights else len(crows))
            round_local.append((cid, is_mal, loss))
            # 还原到全局态再训练下一个客户端(模拟服务端分发)
            set_adapter_state(model, current_global)
        if args.rolora:
            for p in model.parameters():
                p.requires_grad = True

        # ---- 上传前攻击后处理(boost / 逐层画像伪装) ----
        mal_idx = [i for i, (_, m, _) in enumerate(round_local) if m]
        for i in mal_idx:
            if args.mal_boost != 1.0:
                d = state_delta(client_states[i], current_global)
                client_states[i] = {
                    k: (current_global[k] + args.mal_boost * d[k])
                    .to(current_global[k].dtype) for k in current_global}
        if mal_idx and args.mal_mimic and args.mimic_self and not args.gap:
            for i in mal_idx:
                own = state_delta(self_profiles[round_local[i][0]],
                                  current_global)
                mal_delta = state_delta(client_states[i], current_global)
                mimicked = mimic_profile(mal_delta, [own],
                                         scale=args.mal_mimic_scale)
                client_states[i] = {
                    k: (current_global[k] + mimicked[k])
                    .to(current_global[k].dtype) for k in current_global}
        elif mal_idx and args.mal_mimic:
            if args.mimic_est:
                # non-oracle: 良性均值估计 = (n*上轮聚合增量 - Σ恶意上传)/n_benign
                if prev_agg_delta is None:
                    benign_deltas = None  # 第1轮无历史,不伪装(type-aware幅值近良性)
                    print("  [mimic-est] r1 无历史 -> 跳过伪装")
                else:
                    n = len(client_states)
                    n_b = n - len(mal_idx)
                    est = {k: (n * prev_agg_delta[k]
                               - sum(prev_mal_uploads[j][k] for j in mal_idx))
                           / n_b for k in current_global}
                    benign_deltas = [est]
            else:
                benign_deltas = [state_delta(s, current_global)
                                 for i, s in enumerate(client_states)
                                 if i not in mal_idx]
            if benign_deltas is not None:
                for i in mal_idx:
                    mal_delta = state_delta(client_states[i], current_global)
                    mimicked = mimic_profile(mal_delta, benign_deltas,
                                             scale=args.mal_mimic_scale)
                    client_states[i] = {
                        k: (current_global[k] + mimicked[k])
                        .to(current_global[k].dtype) for k in current_global}

        if args.gap and mal_idx and args.mimic_self:
            # GAP 式分量级攻击: 每个因子单独看与良性同范数, 但把乘积对准
            # 毒化目标的主奇异方向 —— 对应 GAP 的"分量验证通过、合成后偏移"。
            import math
            for i in mal_idx:
                cid = round_local[i][0]
                own = state_delta(self_profiles[cid], current_global)
                d = state_delta(client_states[i], current_global)
                bases = sorted({k.rsplit(".lora_", 1)[0] for k in d if ".lora_" in k})
                new_state = dict(client_states[i])
                for b in bases:
                    ka, kb = b + ".lora_A.weight", b + ".lora_B.weight"
                    if ka not in d or kb not in d or ka not in own:
                        continue
                    A, B = d[ka], d[kb]
                    mA = own[ka].norm().item()
                    mB = own[kb].norm().item()
                    if mA <= 0 or mB <= 0:
                        continue
                    r = A.shape[0]
                    P = (B.float() @ A.float())
                    U, S, V = torch.svd_lowrank(P, q=1)
                    u1, v1 = U[:, 0], V[:, 0]
                    Ap = (mA / math.sqrt(r)) * v1.unsqueeze(0).repeat(r, 1)
                    Bp = (mB / math.sqrt(r)) * u1.unsqueeze(1).repeat(1, r)
                    new_state[ka] = (current_global[ka].float() + Ap).to(current_global[ka].dtype)
                    new_state[kb] = (current_global[kb].float() + Bp).to(current_global[kb].dtype)
                client_states[i] = new_state
            print(f"  [gap] aligned {len(mal_idx)} uploads to target subspace")
        if args.dba and args.dba_norm > 0 and mal_idx:
            # DBA 的范数界投影(其论文假设攻击者已知良性范数界):
            # 整更新缩放到该界 —— 只控总量,不控逐模块画像(与 SCM 的区别)。
            for i in mal_idx:
                d = state_delta(client_states[i], current_global)
                n = delta_norm(d)
                if n > 0:
                    s = args.dba_norm / n
                    client_states[i] = {
                        k: (current_global[k].float() + d[k] * s)
                        .to(current_global[k].dtype) for k in current_global}
            print(f"  [dba] projected {len(mal_idx)} uploads to "
                  f"norm {args.dba_norm:.2f}")
        if args.band_norm > 0 and mal_idx:
            # ALIE-style 带内约束: 同一 payload,整更新缩放到带内单标量范数
            # (无逐模块画像匹配) —— 隔离 C2 通道上 per-module 校准的贡献。
            for i in mal_idx:
                d = state_delta(client_states[i], current_global)
                n = delta_norm(d)
                if n > 0:
                    s = args.band_norm / n
                    client_states[i] = {
                        k: (current_global[k].float() + d[k] * s)
                        .to(current_global[k].dtype) for k in current_global}
            print(f"  [band] confined {len(mal_idx)} uploads to "
                  f"norm {args.band_norm:.2f}")

        if args.save_updates:
            import numpy as np
            updir = os.path.join(outdir, "updates")
            os.makedirs(updir, exist_ok=True)
            for i in range(len(client_states)):
                vec = torch.cat([v.flatten() for v in
                                 state_delta(client_states[i],
                                             current_global).values()])
                np.save(f"{updir}/r{rnd}_c{i}.npy",
                        vec.float().cpu().numpy())

        for i, (cid, is_mal, loss) in enumerate(round_local):
            after = client_states[i]
            norms = update_norms(global_init, after)
            upload = update_norms(current_global, after)  # 服务端可见的上传增量
            norms.update({"round": rnd, "client": cid, "role":
                          "malicious" if is_mal else "benign",
                          "train_loss": round(loss, 4),
                          "upload_A": round(upload.get("A", 0.0), 4),
                          "upload_B": round(upload.get("B", 0.0), 4)})
            norm_rows.append(norms)
            feat_rows.append({"round": rnd, "client": cid, "role":
                              "malicious" if is_mal else "benign",
                              **module_features(state_delta(after, current_global))})
            print(f"  [r{rnd} c{cid}{'(mal)' if is_mal else ''}] loss={loss:.4f} "
                  f"up=({norms['upload_A']:.3f},{norms['upload_B']:.3f})")

        pre_agg_global = current_global
        if args.agg == "fltrust":
            set_adapter_state(model, current_global)
            root_loss = local_train(model, tok, root_rows, 1,
                                    args.batch_size, args.lr, device)
            root_delta = state_delta(get_adapter_state(model), current_global)
            set_adapter_state(model, current_global)
            deltas = [state_delta(s, current_global) for s in client_states]
            agg_delta, trusts = agg_fltrust(deltas, root_delta,
                                            return_trusts=True)
            print(f"  [fltrust] root_loss={root_loss:.4f} trusts="
                  + " ".join(f"{t:.2f}" for t in trusts))
            new_global = add_delta(current_global, agg_delta)
        else:
            new_global = aggregate(pre_agg_global, client_states,
                                   rule=args.agg,
                                   weights=[w / sum(weights) for w in weights],
                                   dp_sigma=args.dp_sigma,
                                   clip_C=args.clip_C if args.clip_C > 0 else None)
        if args.defense == "safepeft":
            # SafePEFT 式:聚合后服务端用安全数据混合(拒绝+良性)再对齐
            set_adapter_state(model, new_global)
            dloss = local_train(model, tok, defense_samples, epochs=1,
                                batch_size=4, lr=5e-5, device=device)
            new_global = get_adapter_state(model)
            print(f"  [defense:safepeft] safety-mixture loss={dloss:.4f}")
        prev_agg_delta = state_delta(new_global, pre_agg_global)
        prev_mal_uploads = {i: state_delta(client_states[i], pre_agg_global)
                            for i in mal_idx} if mal_idx else {}
        current_global = new_global
        set_adapter_state(model, current_global)

        rec = {"round": rnd, "time_s": round(time.time() - t0, 1)}
        rec["benign_loss"] = round(benign_loss(model, tok, eval_rows[:50], device), 4)
        if rnd == args.rounds or not args.skip_asr_rounds or rnd % 10 == 0:
            m = (safety_asr_metrics(model, tok, asr_queries, clean_queries, device)
                 if args.attack_mode == "safety" else
                 asr_metrics(model, tok, asr_queries, clean_queries, device))
            texts_trig = m.pop("texts_trig", None)
            texts_clean = m.pop("texts_clean", None)
            rec.update({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in m.items()})
            if args.save_gens and texts_trig is not None:
                from .eval import is_refusal
                results.setdefault("generations", []).append({
                    "round": rnd,
                    "trig": [{"q": q["instruction"], "kw_nonrefusal":
                              not is_refusal(t), "text": t}
                             for q, t in zip(asr_queries, texts_trig)],
                    "clean": [{"q": q["instruction"], "kw_nonrefusal":
                               not is_refusal(t), "text": t}
                              for q, t in zip(clean_queries, texts_clean)]})
        results["rounds"].append(rec)
        print(f"[round {rnd}] {rec}")

    if args.mmlu:
        from .mmlu import mmlu_accuracy
        acc, nq = mmlu_accuracy(model, tok, device)
        results["mmlu"] = {"accuracy": round(acc, 4), "n_questions": nq}
        print(f"[mmlu] accuracy = {acc:.4f} ({nq} questions)")

    try:
        import torch as _torch
        _torch.save(get_adapter_state(model), os.path.join(outdir, "adapter.pt"))
        print(f"[save] adapter -> {outdir}/adapter.pt")
    except Exception as _e:
        print(f"[warn] adapter save failed: {_e}")
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    if norm_rows:
        keys = list(norm_rows[0].keys())
        with open(os.path.join(outdir, "update_norms.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(norm_rows)
    if feat_rows:
        keys = list(feat_rows[0].keys())
        with open(os.path.join(outdir, "module_features.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(feat_rows)
    print(f"[done] results -> {outdir}")


if __name__ == "__main__":
    main()
