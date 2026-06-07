"""
Seq2Seq model for machine translation (cs -> en).
Encoder: BERT-style Transformer encoder (reusing attention components from BERT)
Decoder: GPT2-style Transformer decoder + cross-attention to encoder outputs
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# =============================================================================
# Config
# =============================================================================

@dataclass
class Seq2SeqConfig:
    src_vocab_size: int = 30000
    tgt_vocab_size: int = 30000
    d_model: int = 512
    maxlen: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_k: int = 64
    d_v: int = 64
    d_ff: int = 2048
    dropout: float = 0.1


# =============================================================================
# Helpers (from BERT utils.py)
# =============================================================================

def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def get_attn_pad_mask(q, k):
    """Padding mask: mask positions where k == pad_id (0)."""
    batchsize, q_len = q.size()
    _, k_len = k.size()
    pad_mask = k.data.eq(0)
    pad_mask = pad_mask.unsqueeze(1)
    return pad_mask.expand(batchsize, q_len, k_len)


# =============================================================================
# Attention components (from BERT layers.py)
# =============================================================================

class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V, attn_mask=None):
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(d_k)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)
        return context, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, d_k, d_v, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v

        self.W_Q = nn.Linear(d_model, n_heads * d_k)
        self.W_K = nn.Linear(d_model, n_heads * d_k)
        self.W_V = nn.Linear(d_model, n_heads * d_v)

        self.fc = nn.Linear(n_heads * d_v, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

        self.attention = ScaledDotProductAttention()

    def forward(self, Q, K, V, attn_mask=None):
        residual = Q
        B, L = Q.size(0), Q.size(1)

        q = self.W_Q(Q).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_K(K).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_V(V).view(B, -1, self.n_heads, self.d_v).transpose(1, 2)

        if attn_mask is not None:
            attn_mask = attn_mask.unsqueeze(1).repeat(1, self.n_heads, 1, 1)

        context, _ = self.attention(q, k, v, attn_mask)
        context = context.transpose(1, 2).contiguous().view(B, L, self.n_heads * self.d_v)

        output = self.dropout(self.fc(context))
        return self.norm(output + residual)


class FeedForwardNet(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        residual = x
        output = self.dropout(self.fc2(gelu(self.fc1(x))))
        return self.norm(output + residual)


# =============================================================================
# Encoder (BERT-style)
# =============================================================================

class EncoderEmbedding(nn.Module):
    """Token + Position embeddings for encoder (no segment embeddings needed)."""

    def __init__(self, vocab_size, d_model, maxlen, dropout=0.1):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(maxlen, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        seq_len = x.size(1)
        pos = torch.arange(seq_len, dtype=torch.long, device=x.device).unsqueeze(0)
        return self.norm(self.dropout(self.tok_embed(x) + self.pos_embed(pos)))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_k, d_v, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, d_k, d_v, dropout)
        self.ffn = FeedForwardNet(d_model, d_ff, dropout)

    def forward(self, x, self_attn_mask):
        x = self.self_attn(x, x, x, self_attn_mask)
        x = self.ffn(x)
        return x


class Encoder(nn.Module):
    """BERT-style Transformer encoder."""

    def __init__(self, vocab_size, d_model, maxlen, n_layers, n_heads, d_k, d_v,
                 d_ff, dropout=0.1):
        super().__init__()
        self.embedding = EncoderEmbedding(vocab_size, d_model, maxlen, dropout)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_k, d_v, d_ff, dropout)
            for _ in range(n_layers)
        ])

    def forward(self, src_ids):
        # src_ids: [B, src_len]
        enc_self_attn_mask = get_attn_pad_mask(src_ids, src_ids)
        x = self.embedding(src_ids)
        for layer in self.layers:
            x = layer(x, enc_self_attn_mask)
        return x


# =============================================================================
# Decoder (GPT2-style + cross-attention)
# =============================================================================

class DecoderLayer(nn.Module):
    """
    One decoder block:
      1. Causal self-attention
      2. Cross-attention (to encoder output)
      3. Feed-forward network
    """

    def __init__(self, d_model, n_heads, d_k, d_v, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, d_k, d_v, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, d_k, d_v, dropout)
        self.ffn = FeedForwardNet(d_model, d_ff, dropout)

    def forward(self, x, enc_output, self_attn_mask, cross_attn_mask):
        # 1. Causal self-attention
        x = self.self_attn(x, x, x, self_attn_mask)
        # 2. Cross-attention: Q from decoder, K,V from encoder
        x = self.cross_attn(x, enc_output, enc_output, cross_attn_mask)
        # 3. Feed-forward
        x = self.ffn(x)
        return x


class Decoder(nn.Module):
    """GPT2-style Transformer decoder with cross-attention to encoder."""

    def __init__(self, vocab_size, d_model, maxlen, n_layers, n_heads, d_k, d_v,
                 d_ff, dropout=0.1):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(maxlen, d_model)
        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_k, d_v, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, tgt_ids, enc_output, src_ids):
        """
        tgt_ids: [B, tgt_len] — decoder input (shifted right, starting with BOS)
        enc_output: [B, src_len, d_model] — encoder output
        src_ids: [B, src_len] — source token ids (for padding mask)
        """
        B, T = tgt_ids.size()
        pos = torch.arange(T, dtype=torch.long, device=tgt_ids.device).unsqueeze(0)
        x = self.dropout(self.tok_embed(tgt_ids) + self.pos_embed(pos))

        # Self-attention mask: causal + padding
        causal_mask = torch.triu(
            torch.ones(T, T, device=tgt_ids.device, dtype=torch.bool), diagonal=1
        )
        pad_mask = tgt_ids.data.eq(0).unsqueeze(1).expand(B, T, T)
        self_attn_mask = causal_mask.unsqueeze(0) | pad_mask  # [B, T, T]

        # Cross-attention mask: only mask padding positions in encoder
        cross_attn_mask = src_ids.data.eq(0).unsqueeze(1).expand(B, T, src_ids.size(1))

        for layer in self.layers:
            x = layer(x, enc_output, self_attn_mask, cross_attn_mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits


# =============================================================================
# Seq2Seq model
# =============================================================================

class Seq2Seq(nn.Module):
    """Encoder-decoder model for machine translation."""

    def __init__(self, config: Seq2SeqConfig):
        super().__init__()
        self.config = config
        self.encoder = Encoder(
            vocab_size=config.src_vocab_size,
            d_model=config.d_model,
            maxlen=config.maxlen,
            n_layers=config.n_layers,
            n_heads=config.n_heads,
            d_k=config.d_k,
            d_v=config.d_v,
            d_ff=config.d_ff,
            dropout=config.dropout,
        )
        self.decoder = Decoder(
            vocab_size=config.tgt_vocab_size,
            d_model=config.d_model,
            maxlen=config.maxlen,
            n_layers=config.n_layers,
            n_heads=config.n_heads,
            d_k=config.d_k,
            d_v=config.d_v,
            d_ff=config.d_ff,
            dropout=config.dropout,
        )

    def forward(self, src_ids, tgt_ids):
        """
        src_ids: [B, src_len] — Czech source tokens
        tgt_ids: [B, tgt_len] — English target tokens (with BOS, no EOS)
        Returns: logits [B, tgt_len, tgt_vocab_size]
        """
        enc_output = self.encoder(src_ids)
        logits = self.decoder(tgt_ids, enc_output, src_ids)
        return logits

    @torch.no_grad()
    def translate(self, src_ids, max_len=128, bos_id=2, eos_id=3,
                  temperature=0.0, beam_size=1):
        """
        Translate a batch of source sequences.
        Supports greedy (beam_size=1) and beam search.
        """
        self.eval()
        B = src_ids.size(0)
        enc_output = self.encoder(src_ids)

        if beam_size == 1:
            return self._greedy_decode(enc_output, src_ids, max_len,
                                       bos_id, eos_id, temperature)

        return self._beam_search(enc_output, src_ids, max_len,
                                 bos_id, eos_id, beam_size)

    def _greedy_decode(self, enc_output, src_ids, max_len, bos_id, eos_id, temperature):
        B = src_ids.size(0)
        device = src_ids.device
        done = torch.zeros(B, dtype=torch.bool, device=device)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=device)

        for _ in range(max_len):
            logits = self.decoder(ys, enc_output, src_ids)
            logits = logits[:, -1, :]
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, next_token], dim=1)
            done = done | (next_token.squeeze(-1) == eos_id)
            if done.all():
                break

        return ys

    def _beam_search(self, enc_output, src_ids, max_len, bos_id, eos_id, beam_size):
        """Beam search for a single source sentence (B=1)."""
        device = src_ids.device

        # Expand encoder output for beam search: [beam_size, src_len, d_model]
        enc_output = enc_output.expand(beam_size, -1, -1)
        src_ids = src_ids.expand(beam_size, -1)

        # Each beam: (log_prob, sequence)
        beams = [(0.0, torch.tensor([bos_id], dtype=torch.long, device=device))]
        completed = []

        for _ in range(max_len):
            if not beams:
                break
            candidates = []
            for score, seq in beams:
                if seq[-1].item() == eos_id:
                    completed.append((score, seq))
                    continue

                # Decode one step with shape [1, seq_len]
                logits = self.decoder(seq.unsqueeze(0), enc_output[:1], src_ids[:1])
                logits = logits[0, -1, :]
                log_probs = F.log_softmax(logits, dim=-1)
                topk_scores, topk_ids = torch.topk(log_probs, beam_size)

                for k in range(beam_size):
                    new_score = score + topk_scores[k].item()
                    new_seq = torch.cat([seq, topk_ids[k].unsqueeze(0)])
                    candidates.append((new_score, new_seq))

            candidates.sort(key=lambda x: x[0], reverse=True)
            beams = candidates[:beam_size]

        completed.extend(beams)
        completed.sort(key=lambda x: x[0], reverse=True)
        best_seq = completed[0][1].unsqueeze(0)
        return best_seq
