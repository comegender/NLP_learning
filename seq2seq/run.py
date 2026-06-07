"""
Seq2Seq cs->en translation: training + test-set evaluation in one script.
"""

import os
import sys
import math
import time
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd

from layers import Seq2Seq, Seq2SeqConfig
from data import create_dataloaders, Seq2SeqTokenizer, PAD_ID, BOS_ID, EOS_ID

# =============================================================================
# Config
# =============================================================================

DATA_DIR = "datas"
TRAIN_PATH = os.path.join(DATA_DIR, "train-00000-of-00001 (1).parquet")
VAL_PATH = os.path.join(DATA_DIR, "validation-00000-of-00001 (1).parquet")
TEST_PATH = os.path.join(DATA_DIR, "test-00000-of-00001 (1).parquet")

SRC_TOKENIZER_PATH = "src_tokenizer.json"
TGT_TOKENIZER_PATH = "tgt_tokenizer.json"
MODEL_SAVE_PATH = "seq2seq_best.pt"

# Model
SRC_VOCAB_SIZE = 30000
TGT_VOCAB_SIZE = 30000
D_MODEL = 512
MAXLEN = 128
N_LAYERS = 6
N_HEADS = 8
D_K = 64
D_V = 64
D_FF = 2048
DROPOUT = 0.1

# Training
BATCH_SIZE = 64
EPOCHS = 30
LR = 3e-4
WARMUP_STEPS = 4000
GRAD_CLIP = 1.0
LABEL_SMOOTHING = 0.1
LOG_INTERVAL = 200
SAVE_INTERVAL = 5

# Testing
TEST_BEAM_SIZE = 3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# =============================================================================
# LR scheduler
# =============================================================================

class LRScheduler:
    def __init__(self, optimizer, d_model, warmup_steps):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self._step = 0

    def step(self):
        self._step += 1
        lr = self.d_model ** (-0.5) * min(
            self._step ** (-0.5),
            self._step * self.warmup_steps ** (-1.5)
        )
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr


# =============================================================================
# BLEU
# =============================================================================

def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def sentence_bleu(pred_tokens, ref_tokens, max_n=4):
    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = _ngrams(pred_tokens, n)
        ref_ngrams = _ngrams(ref_tokens, n)
        total = max(len(pred_tokens) - n + 1, 0)
        if total == 0:
            precisions.append(0.0)
            continue
        matches = sum(min(cnt, ref_ngrams.get(ng, 0)) for ng, cnt in pred_ngrams.items())
        precisions.append(matches / max(total, 1))
    if min(precisions) == 0:
        return 0.0
    bp = min(1.0, math.exp(1 - len(ref_tokens) / max(len(pred_tokens), 1)))
    return bp * math.exp(sum(math.log(p) for p in precisions) / max_n) * 100


# =============================================================================
# Training
# =============================================================================

def train():
    # --- Load data ---
    print("Loading data and preparing tokenizers...")
    if os.path.exists(SRC_TOKENIZER_PATH) and os.path.exists(TGT_TOKENIZER_PATH):
        src_tokenizer = Seq2SeqTokenizer.load(SRC_TOKENIZER_PATH)
        tgt_tokenizer = Seq2SeqTokenizer.load(TGT_TOKENIZER_PATH)
        print(f"Loaded tokenizers: src={src_tokenizer.vocab_size}, tgt={tgt_tokenizer.vocab_size}")
        train_loader, val_loader, test_loader, _, _ = create_dataloaders(
            TRAIN_PATH, VAL_PATH, TEST_PATH,
            src_tokenizer=src_tokenizer, tgt_tokenizer=tgt_tokenizer,
            maxlen=MAXLEN, batch_size=BATCH_SIZE,
        )
    else:
        train_loader, val_loader, test_loader, src_tokenizer, tgt_tokenizer = \
            create_dataloaders(
                TRAIN_PATH, VAL_PATH, TEST_PATH,
                maxlen=MAXLEN, batch_size=BATCH_SIZE,
                src_vocab_size=SRC_VOCAB_SIZE, tgt_vocab_size=TGT_VOCAB_SIZE,
            )
        src_tokenizer.save(SRC_TOKENIZER_PATH)
        tgt_tokenizer.save(TGT_TOKENIZER_PATH)
        print(f"Tokenizers saved: {SRC_TOKENIZER_PATH}, {TGT_TOKENIZER_PATH}")

    # --- Model ---
    config = Seq2SeqConfig(
        src_vocab_size=src_tokenizer.vocab_size,
        tgt_vocab_size=tgt_tokenizer.vocab_size,
        d_model=D_MODEL,
        maxlen=MAXLEN,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        d_k=D_K,
        d_v=D_V,
        d_ff=D_FF,
        dropout=DROPOUT,
    )
    model = Seq2Seq(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), eps=1e-9)
    scheduler = LRScheduler(optimizer, D_MODEL, WARMUP_STEPS)

    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        # --- Training ---
        model.train()
        total_loss = 0.0
        total_tokens = 0
        t0 = time.time()

        for batch_idx, (src_ids, dec_input, dec_target) in enumerate(train_loader):
            src_ids = src_ids.to(device)
            dec_input = dec_input.to(device)
            dec_target = dec_target.to(device)

            logits = model(src_ids, dec_input)
            loss = criterion(
                logits.reshape(-1, config.tgt_vocab_size),
                dec_target.reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            lr = scheduler.step()

            total_loss += loss.item() * (dec_target != PAD_ID).sum().item()
            total_tokens += (dec_target != PAD_ID).sum().item()

            if batch_idx % LOG_INTERVAL == 0:
                elapsed = time.time() - t0
                ppl = math.exp(total_loss / max(total_tokens, 1))
                print(f"Epoch {epoch}/{EPOCHS} | Step {batch_idx}/{len(train_loader)} | "
                      f"Loss {total_loss/max(total_tokens,1):.4f} | PPL {ppl:.2f} | "
                      f"LR {lr:.6f} | Time {elapsed:.1f}s")

        # --- Validation ---
        val_loss = validate_epoch(model, val_loader, criterion, config,
                                  src_tokenizer, tgt_tokenizer)
        train_ppl = math.exp(total_loss / max(total_tokens, 1))
        val_ppl = math.exp(val_loss)

        print(f"=== Epoch {epoch} done | Train PPL: {train_ppl:.2f} | "
              f"Val PPL: {val_ppl:.2f} | LR: {lr:.6f} ===")

        # --- Save ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "val_loss": val_loss,
            }, MODEL_SAVE_PATH)
            print(f"  Best model saved to {MODEL_SAVE_PATH}")

        if epoch % SAVE_INTERVAL == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "config": config,
            }, f"seq2seq_epoch{epoch}.pt")

    return model, src_tokenizer, tgt_tokenizer, config


@torch.no_grad()
def validate_epoch(model, dataloader, criterion, config, src_tokenizer, tgt_tokenizer):
    """Validation: compute loss + approximate BLEU on a subset."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for src_ids, dec_input, dec_target in dataloader:
        src_ids = src_ids.to(device)
        dec_input = dec_input.to(device)
        dec_target = dec_target.to(device)

        logits = model(src_ids, dec_input)
        loss = criterion(
            logits.reshape(-1, config.tgt_vocab_size),
            dec_target.reshape(-1),
        )
        total_loss += loss.item() * (dec_target != PAD_ID).sum().item()
        total_tokens += (dec_target != PAD_ID).sum().item()

    avg_loss = total_loss / max(total_tokens, 1)
    print(f"  Val Loss: {avg_loss:.4f} | Val PPL: {math.exp(avg_loss):.2f}")
    model.train()
    return avg_loss


# =============================================================================
# Test-set evaluation
# =============================================================================

def evaluate_test_set(model_path=MODEL_SAVE_PATH, beam_size=TEST_BEAM_SIZE):
    print(f"\n{'='*60}")
    print(f"Loading best model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = Seq2Seq(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    src_tokenizer = Seq2SeqTokenizer.load(SRC_TOKENIZER_PATH)
    tgt_tokenizer = Seq2SeqTokenizer.load(TGT_TOKENIZER_PATH)

    df = pd.read_parquet(TEST_PATH)
    translations = df["translation"].tolist()

    total_bleu = 0.0
    print(f"Evaluating {len(translations)} sentences (beam_size={beam_size})...\n")

    for i, t in enumerate(translations):
        src_text = t["cs"]
        ref_text = t["en"]

        # Encode source
        src_ids = src_tokenizer.encode(src_text, add_bos=False, add_eos=True)
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)

        # Translate
        output_ids = model.translate(
            src_tensor, max_len=MAXLEN,
            bos_id=tgt_tokenizer.bos_id, eos_id=tgt_tokenizer.eos_id,
            temperature=0.0, beam_size=beam_size,
        )
        pred_text = tgt_tokenizer.decode(output_ids[0].tolist())

        pred_tokens = pred_text.split()
        ref_tokens = ref_text.lower().split()
        bleu = sentence_bleu(pred_tokens, ref_tokens)
        total_bleu += bleu

        if i < 5:
            print(f"--- Example {i + 1} ---")
            print(f"Source (cs):   {src_text}")
            print(f"Target (en):   {ref_text}")
            print(f"Predicted (en): {pred_text}")
            print(f"BLEU: {bleu:.2f}\n")

        if (i + 1) % 500 == 0:
            print(f"Progress: {i + 1}/{len(translations)}, Avg BLEU: {total_bleu / (i + 1):.2f}")

    avg_bleu = total_bleu / len(translations)
    print(f"\n{'='*60}")
    print(f"Test BLEU: {avg_bleu:.2f}")
    print(f"{'='*60}")
    return avg_bleu


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train and evaluate Seq2Seq cs->en translation")
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training, only evaluate existing model")
    parser.add_argument("--beam_size", type=int, default=TEST_BEAM_SIZE,
                        help="Beam size for test evaluation")
    parser.add_argument("--model", type=str, default=MODEL_SAVE_PATH,
                        help="Model path for evaluation")
    args = parser.parse_args()

    if not args.skip_train:
        train()

    evaluate_test_set(model_path=args.model, beam_size=args.beam_size)
