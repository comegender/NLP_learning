import torch
import math

def get_attn_pad_mask(q,k):
    batchsize,q_len = q.size()
    _,k_len = k.size()

    pad_mask = k.data.eq(0)
    pad_mask = pad_mask.unsqueeze(1)
    return pad_mask.expand(batchsize, q_len, k_len)

def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))