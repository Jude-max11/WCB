"""Server: LoRA update collection, aggregation rules, DP noise, telemetry.

聚合规则:fedavg / normclip(裁剪到良性中值范数) / median / trimmean / krum。
DP:DP-FedAvg 式 —— 裁剪到 C 后对聚合增量加 N(0, (sigma*C)^2)。
"""
import copy

import torch


def get_adapter_state(model):
    """收集所有 LoRA 参数(A/B 矩阵)。"""
    return {k: v.detach().clone() for k, v in model.state_dict().items()
            if "lora_" in k}


def set_adapter_state(model, state):
    model.load_state_dict(state, strict=False)


def state_delta(after, before):
    return {k: (after[k] - before[k]).float() for k in after}


def delta_norm(delta):
    return sum(v.pow(2).sum().item() for v in delta.values()) ** 0.5


def add_delta(state, delta):
    return {k: (state[k].float() + delta[k]).to(state[k].dtype) for k in state}


def update_norms(before, after):
    """每个客户端的 A/B 更新范数(相对全局初始态,累计视角)。"""
    norms = {}
    for k in after:
        if k not in before:
            continue
        key = "A" if "lora_A" in k else ("B" if "lora_B" in k else "other")
        norms.setdefault(key, 0.0)
        norms[key] += (after[k] - before[k]).float().pow(2).sum().item()
    return {k: v ** 0.5 for k, v in norms.items()}


# ---------------- aggregation rules (input: list of delta dicts) ----------------

def _flatten(delta):
    return torch.cat([v.flatten() for v in delta.values()])


def _unflatten_like(vec, template):
    out, i = {}, 0
    for k, v in template.items():
        n = v.numel()
        out[k] = vec[i:i + n].view(v.shape)
        i += n
    return out


def agg_fedavg(deltas, weights=None):
    if weights is None:
        weights = [1.0 / len(deltas)] * len(deltas)
    return {k: sum(w * d[k] for w, d in zip(weights, deltas)) for k in deltas[0]}


def agg_normclip(deltas, weights=None):
    """裁剪到良性更新范数的中值(经典防御,无需额外超参)。"""
    norms = [delta_norm(d) for d in deltas]
    med = sorted(norms)[len(norms) // 2] if len(norms) % 2 else \
        sum(sorted(norms)[len(norms) // 2 - 1: len(norms) // 2 + 1]) / 2
    clipped = []
    for d, n in zip(deltas, norms):
        if n > med and n > 0:
            scale = med / n
            clipped.append({k: v * scale for k, v in d.items()})
        else:
            clipped.append(d)
    return agg_fedavg(clipped, weights)


def agg_median(deltas, weights=None):
    """逐坐标中值。"""
    return {k: torch.stack([d[k] for d in deltas]).median(dim=0).values
            for k in deltas[0]}


def agg_trimmean(deltas, weights=None, trim=1):
    """逐坐标去极值均值(每端去 trim 个)。"""
    return {k: torch.stack([d[k] for d in deltas]).sort(dim=0).values[
                trim:-trim].mean(dim=0) if len(deltas) > 2 * trim else
            torch.stack([d[k] for d in deltas]).mean(dim=0)
            for k in deltas[0]}


def agg_krum(deltas, weights=None, n_byz=1):
    """Krum:选与 n-f-2 个最近邻距离和最小的客户端更新。"""
    n = len(deltas)
    vecs = torch.stack([_flatten(d) for d in deltas])
    dist = torch.cdist(vecs, vecs)
    scores = []
    for i in range(n):
        d_sorted = torch.sort(dist[i])[0][1:]  # 去掉自身
        scores.append(d_sorted[: max(n - n_byz - 2, 1)].sum().item())
    best = int(torch.tensor(scores).argmin())
    return copy.deepcopy(deltas[best])


def agg_graphagg(deltas, weights=None, tau=0.0):
    """FedGraph 式图聚合(轻量忠实复刻):中心化更新的余弦相似度建图,
    DBSCAN 找主簇,仅对主簇做 FedAvg。tau 为 DBSCAN 的 eps(余弦距离)。"""
    import numpy as np
    from sklearn.cluster import DBSCAN
    vecs = torch.stack([_flatten(d) for d in deltas]).float().cpu().numpy()
    vecs = vecs - vecs.mean(axis=0, keepdims=True)
    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    sim = (vecs / norms) @ (vecs / norms).T
    dist = np.clip(1.0 - sim, 0.0, None)
    labels = DBSCAN(eps=(tau if tau > 0 else 1.05), min_samples=1,
                    metric="precomputed").fit_predict(dist)
    # 最大簇(含噪声点归入最近簇;min_samples=1 时无噪声)
    counts = {l: int((labels == l).sum()) for l in set(labels)}
    main = max(counts, key=counts.get)
    keep = [i for i, l in enumerate(labels) if l == main]
    if len(keep) < 2:  # 退化:全部保留
        keep = list(range(len(deltas)))
    return agg_fedavg([deltas[i] for i in keep],
                      None if weights is None else [weights[i] for i in keep])


# ---------------- FoolsGold(Fung et al., RAID'20) ----------------
_FG_HISTORY = None


def agg_foolsgold(deltas, weights=None, kappa=1.0):
    """FoolsGold-Mean 的忠实复刻:跨轮累积成对余弦 H(去对角),
    alpha_i = 1 - tanh(kappa * max_j H_ij),再归一化为聚合权重。

    与离线回放器 eval_foolsgold.py 的 alpha 公式一致;kappa 取原文默认 1.0。
    """
    global _FG_HISTORY
    import numpy as np

    vecs = torch.stack([_flatten(d) for d in deltas]).float().cpu().numpy()
    nv = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    cs = (vecs / nv) @ (vecs / nv).T
    np.fill_diagonal(cs, 0.0)
    if _FG_HISTORY is None or _FG_HISTORY.shape != cs.shape:
        _FG_HISTORY = cs.copy()
    else:
        _FG_HISTORY = _FG_HISTORY + cs
    alpha = 1.0 - np.tanh(kappa * _FG_HISTORY.max(axis=1))
    w = alpha / max(float(alpha.sum()), 1e-12)
    print(f"  [foolsgold] alpha min/max={alpha.min():.3f}/{alpha.max():.3f} "
          f"w min/max={w.min():.3f}/{w.max():.3f}")
    return agg_fedavg(deltas, w.tolist())


def agg_fltrust(deltas, root_delta, return_trusts=False):
    """FLTrust (Cao et al., NDSS 2021) 忠实复刻。

    服务端每轮先在 root 数据集上训练得 Delta_0;每个客户端的信任分
    trust_i = max(cos(Delta_i, Delta_0), 0);全局更新
    = Delta_0 + sum_i [trust_i / sum_j trust_j * ||Delta_0||/||Delta_i||] * Delta_i。
    (客户端更新先按范数缩放到 root 更新尺度,再按归一化信任分加权。)
    """
    r = _flatten(root_delta)
    rn = r.norm()
    trusts = []
    for d in deltas:
        v = _flatten(d)
        cos = torch.dot(v, r) / (v.norm() * rn + 1e-12)
        trusts.append(max(cos.item(), 0.0))
    tot = sum(trusts)
    out = {k: root_delta[k].clone() for k in root_delta}
    if tot > 0:
        for d, t in zip(deltas, trusts):
            n = delta_norm(d)
            if n == 0:
                continue
            coef = (t / tot) * (rn / n)
            for k in out:
                out[k] = out[k] + d[k] * coef
    if return_trusts:
        return out, trusts
    return out


def agg_multikrum(deltas, weights=None, n_byz=1):
    """Multi-Krum (Blanchard et al., 2017): 取 Krum 分数最低的 n-f-2 个
    客户端, 对它们取平均(单客户端 Krum 只会返回一个更新, 信息量过低)。"""
    n = len(deltas)
    vecs = torch.stack([_flatten(d) for d in deltas])
    dist = torch.cdist(vecs, vecs)
    scores = []
    for i in range(n):
        d_sorted = torch.sort(dist[i])[0][1:]
        scores.append(d_sorted[: max(n - n_byz - 2, 1)].sum().item())
    k = max(n - n_byz - 2, 1)
    keep = sorted(range(n), key=lambda i: scores[i])[:k]
    return agg_fedavg([deltas[i] for i in keep],
                      None if weights is None else [weights[i] for i in keep])


def agg_flame(deltas, weights=None, n_byz=None, sigma=1e-3):
    """FLAME (Nguyen et al., USENIX Sec 2022) 的轻量忠实版:
    余弦距离聚类 -> 保留最大簇 -> 裁剪到簇内范数中值 -> 加高斯噪声。"""
    import numpy as np
    from sklearn.cluster import DBSCAN
    vecs = torch.stack([_flatten(d) for d in deltas]).float().cpu().numpy()
    norms0 = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    sim = (vecs / norms0) @ (vecs / norms0).T
    dist = np.clip(1.0 - sim, 0.0, None)
    eps = 0.1 if n_byz is None else max(0.1, float(n_byz) / max(len(deltas), 1))
    labels = DBSCAN(eps=eps, min_samples=1, metric="precomputed").fit_predict(dist)
    counts = {l: int((labels == l).sum()) for l in set(labels)}
    main = max(counts, key=counts.get)
    keep = [i for i, l in enumerate(labels) if l == main]
    if len(keep) < 2:
        keep = list(range(len(deltas)))
    norms = [delta_norm(deltas[i]) for i in keep]
    med = sorted(norms)[len(norms) // 2]
    out = None
    for idx, i in enumerate(keep):
        d = deltas[i]
        n = delta_norm(d)
        s = (med / n) if (n > med and n > 0) else 1.0
        contrib = {k: v * s / len(keep) for k, v in d.items()}
        out = contrib if out is None else {k: out[k] + contrib[k] for k in out}
    if sigma > 0:
        for k in out:
            noise = torch.randn_like(out[k]) * (sigma * med / (len(keep) ** 0.5))
            out[k] = out[k] + noise
    return out


RULES = {"fedavg": agg_fedavg, "normclip": agg_normclip,
         "multikrum": agg_multikrum, "flame": agg_flame,
         "median": agg_median, "trimmean": agg_trimmean, "krum": agg_krum,
         "graphagg": agg_graphagg, "foolsgold": agg_foolsgold}


def aggregate(global_state, client_states, rule="fedavg", weights=None,
              dp_sigma=0.0, clip_C=None, generator=None):
    """返回新的全局 adapter 状态。"""
    deltas = [state_delta(s, global_state) for s in client_states]
    if clip_C is not None:
        deltas = [_clip_delta(d, clip_C) for d in deltas]
    rule_fn = RULES[rule]
    agg_delta = rule_fn(deltas, weights)
    if dp_sigma > 0:
        bound = clip_C if clip_C is not None else delta_norm(agg_delta)
        for k, v in agg_delta.items():
            # 均值聚合的敏感度为 C/n -> 噪声 std = sigma * C / n
            noise = torch.randn(v.shape, generator=generator, device=v.device,
                                dtype=torch.float32) * dp_sigma * bound / len(deltas)
            agg_delta[k] = v + noise
    return add_delta(global_state, agg_delta)


def _clip_delta(delta, C):
    n = delta_norm(delta)
    if n <= C or n == 0:
        return delta
    s = C / n
    return {k: v * s for k, v in delta.items()}


def module_features(delta):
    """模块级上传增量特征(q/k/v/o x 28 层的 A/B 范数)——检测探针输入。

    delta: state_delta 的输出,即服务端可见的客户端上传更新。
    """
    feats = {}
    for k, v in delta.items():
        if ".lora_" not in k:
            continue
        module = k.split(".lora_")[0].replace("base_model.model.model.", "")
        side = "A" if "lora_A" in k else "B"
        key = f"{module}.{side}"
        feats[key] = feats.get(key, 0.0) + v.pow(2).sum().item()
    return {k: round(v ** 0.5, 6) for k, v in feats.items()}


def _module_key(k):
    if ".lora_" not in k:
        return None
    module = k.split(".lora_")[0].replace("base_model.model.model.", "")
    return f"{module}.{'A' if 'lora_A' in k else 'B'}"


def mimic_profile(delta, benign_deltas, scale=1.0):
    """自适应攻击:把恶意更新的逐模块范数缩放到良性画像(均值*scale)。

    保持每个模块内部方向不变,只改逐层幅值——针对逐层画像检测(F4)。
    """
    target = {}
    n = len(benign_deltas)
    for d in benign_deltas:
        for k, v in d.items():
            mk = _module_key(k)
            if mk is None:
                continue
            target[mk] = target.get(mk, 0.0) + v.pow(2).sum().item() / n
    out = {}
    for k, v in delta.items():
        mk = _module_key(k)
        if mk is None or mk not in target or target[mk] <= 0:
            out[k] = v
            continue
        cur = v.pow(2).sum().item() ** 0.5
        tgt = (target[mk] ** 0.5) * scale
        out[k] = v * (tgt / cur) if cur > 0 else v
    return out
