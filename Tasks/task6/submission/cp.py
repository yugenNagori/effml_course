"""Context parallel (CP): rank r of a cp group holds the r-th of cp contiguous chunks of every sequence.

Everything except attention works token by token, so it runs on the local tokens unchanged. Attention needs
the keys and values of the whole sequence; the three functions below get them in different ways:
  allgather_attention  all-gather K and V                                                    (part 1)
  ring_attention       pass K/V blocks around a ring with P2P ops, merge them with online softmax (part 2)
  ulysses_attention    all-to-all from sequence-sharded to head-sharded, full attention, back  (part 4)
All three take q, k, v [B, H, S_local, D] and positions [B, S_local] (the absolute positions of this rank's
tokens) and return this rank's attention output [B, H, S_local, D], the rows of the full causal attention
that belong to its tokens. A query attends to a key iff q_pos >= k_pos (causal_mask).
"""

import math
from functools import partial

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed._functional_collectives import all_gather_tensor, all_gather_tensor_autograd

from mtf.parallel.comm import all_to_all


def apply_cp(model, mesh, impl: str):
    fn = {"allgather": allgather_attention, "ring": ring_attention, "ulysses": ulysses_attention}[impl]
    for block in model.layers.values():
        block.self_attn.attn_fn = partial(_with_all_kv_heads, fn, group=mesh.get_group())


def _with_all_kv_heads(fn, q, k, v, positions, group):
    """Grouped-query attention: repeat K/V heads to match Q, so the functions below see equal head counts."""
    if k.shape[1] != q.shape[1]:
        k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    return fn(q, k, v, positions, group)


def causal_mask(q_pos, k_pos):
    """q_pos [B, Sq], k_pos [B, Sk] -> bool [B, 1, Sq, Sk]: True where the query may attend to the key."""
    return q_pos[:, None, :, None] >= k_pos[:, None, None, :]


def cp_shard(x: torch.Tensor, rank: int, size: int, dim: int = 1) -> torch.Tensor:
    """Part 1. This rank's part of the sequence dim `dim` of x.

    Cut dim into `size` equal contiguous chunks; rank r keeps chunk r. Example, size=2, x = [0 1 2 3 4 5 6 7]:
    rank 0 keeps [0 1 2 3], rank 1 keeps [4 5 6 7].
    """
    chunk_size = x.size(dim) // size
    return x.narrow(dim=dim, start=rank * chunk_size, length=chunk_size)


def allgather_attention(q, k, v, positions, group):
    """Part 1. Gather K, V and their positions from every rank of `group`, attend with the local queries.

    The K/V gather must be differentiable: in backward, each rank gets the grads of its own K/V back.
    Use torch.distributed._functional_collectives (torch.distributed.nn.functional gives wrong grads on gloo).
    """
    # 1.3. All-gather attention. В allgather_attention соберите K, V и их позиции со всех
    # рангов группы и посчитайте attention локальных запросов по всем ключам.
    # Сбор K/V должен быть дифференцируемым: в backward каждый ранг получает градиенты своих K/V. 
    # Используйте torch.distributed._functional_collectives (у torch.distributed.nn.functional на 
    # gloo неверные градиенты).
    key = all_gather_tensor_autograd(k, gather_dim=2, group=group)
    val = all_gather_tensor_autograd(v, gather_dim=2, group=group)
    pos =  all_gather_tensor(positions, gather_dim=1, group=group)
    mask = causal_mask(positions, pos)
    out = F.scaled_dot_product_attention(
        query=q,
        key=key,
        value=val,
        attn_mask=mask
    )
    return out
    
def new_kv_cycle(k, v, group_src, group_dst, group):
    k, v = k.contiguous(), v.contiguous()
    new_k, new_v = torch.empty_like(k), torch.empty_like(v)
    works = [
        dist.isend(k, group=group, group_dst=group_dst),
        dist.isend(v, group=group, group_dst=group_dst),
        dist.irecv(new_k, group=group, group_src=group_src),
        dist.irecv(new_v, group=group, group_src=group_src),
    ]
    for work in works:
        work.wait()
    return new_k, new_v


class RingCycle(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v, group_src, group_dst, group):
        ctx.group_src = group_src
        ctx.group_dst = group_dst
        ctx.group = group
        return new_kv_cycle(k, v, group_src, group_dst, group)

    @staticmethod
    def backward(ctx, grad_k, grad_v):
        dk, dv = new_kv_cycle(grad_k, grad_v, ctx.group_dst, ctx.group_src, ctx.group)
        return dk, dv, None, None, None
        


# lse_new = logaddexp(lse, lse_b)
# o_new   = o · exp(lse − lse_new) + o_b · exp(lse_b − lse_new)

    

def ring_attention(q, k, v, positions, group):
    """Part 2. Ring attention: K/V blocks travel around the ring of `group` ranks; only P2P ops are allowed.

    Step i (i = 0..n-1): attend to the block that came from rank r - i, then pass it on to rank r + 1.
    Merge the per-block results with online softmax: keep the output and the logsumexp of the scores so far.
    Backward must work too: either make the P2P exchange differentiable (an autograd.Function whose backward
    sends the grad the other way round the ring) or write the whole backward pass by hand.
    A block from a later rank is entirely in the future of this rank's queries: fully masked, it adds nothing.
    """
    k, v, q = k.contiguous(), v.contiguous(), q.contiguous()
    r = dist.get_rank(group=group)
    n = dist.get_world_size(group=group)
    mask = causal_mask(positions, positions)

    group_dst = (r + 1) % n
    group_src = (r - 1) % n
    scale = math.sqrt(k.shape[3])

    scores = torch.masked_fill(q @ k.transpose(-1, -2) / scale, ~mask, -torch.inf)
    lse = torch.logsumexp(scores, dim=-1, keepdim=True)
    o = F.softmax(scores, dim=-1) @ v

    for i in range(1, n):
        k, v = RingCycle.apply(k, v, group_src, group_dst, group)
        if (r - i) % n > r:
            o = o + (k[:, :, :0].sum() + v[:, :, :0].sum())
            continue

        new_scores = q @ k.transpose(-1, -2) / scale
        lse_b = torch.logsumexp(new_scores, dim=-1, keepdim=True)
        lse_new = torch.logaddexp(lse, lse_b)
        o_b = F.softmax(new_scores, dim=-1) @ v
        o_new = o * torch.exp(lse - lse_new) + o_b * torch.exp(lse_b - lse_new)
        lse = lse_new
        o = o_new
    return o


def ulysses_attention(q, k, v, positions, group):
    """Part 4. Ulysses (DeepSpeed-Ulysses): all-to-all from [B, H, S_local, D] to [B, H/n, S, D].

    Each rank then holds every token of its H/n heads and runs ordinary attention on them; a second all-to-all
    brings the output back to [B, H, S_local, D]. Use your all_to_all from mtf/parallel/comm.py (part 3).
    The chunks arrive in rank order, which is position order: the gathered sequence is the whole sequence.
    """
    n = dist.get_world_size(group)
    b, h, s_loc, d = k.shape

    k = k.permute(1, 0, 2, 3).reshape(n, -1, b, s_loc, d).permute(0, 2, 1, 3, 4)
    v = v.permute(1, 0, 2, 3).reshape(n, -1, b, s_loc, d).permute(0, 2, 1, 3, 4)
    q = q.permute(1, 0, 2, 3).reshape(n, -1, b, s_loc, d).permute(0, 2, 1, 3, 4)

    key = all_to_all(k, group=group).permute(1, 2, 0, 3, 4).reshape(b, h // n, -1, d)
    val = all_to_all(v, group=group).permute(1, 2, 0, 3, 4).reshape(b, h // n, -1, d)
    qry =  all_to_all(q, group=group).permute(1, 2, 0, 3, 4).reshape(b, h // n, -1, d)

    out = F.scaled_dot_product_attention(
        query=qry,
        key=key,
        value=val,
        is_causal=True
    )
    out = out.reshape(b, h//n, n, s_loc, d).permute(2, 0, 1, 3, 4)

    local_out = all_to_all(out, group=group).permute(1, 0, 2, 3, 4).reshape(b, h, s_loc, d)
    return local_out
