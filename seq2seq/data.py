"""
Data loading and tokenization for WMT14 cs->en translation.
Uses HuggingFace tokenizers (Rust) for fast WordPiece training,
then wraps vocab in a Seq2SeqTokenizer for encode/decode.
"""

import re
import json
import tempfile
import os

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd

# [PAD]=0, [UNK]=1, [BOS]=2, [EOS]=3
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


# =============================================================================
# Fast WordPiece training via HuggingFace tokenizers
# =============================================================================

def train_wordpiece(texts, vocab_size=30000, min_frequency=2):
    """
    Train a WordPiece tokenizer using HuggingFace tokenizers (Rust backend).
    Falls back to pure Python if tokenizers package is not available.
    Returns a token2id dict with SPECIAL_TOKENS first.
    """
    try:
        return _train_wordpiece_fast(texts, vocab_size, min_frequency)
    except ImportError:
        print("  HuggingFace tokenizers not found, using pure Python (slow)...")
        return _train_wordpiece_slow(texts, vocab_size, min_frequency)


def _train_wordpiece_fast(texts, vocab_size=30000, min_frequency=2):
    """Use HuggingFace tokenizers library for fast WordPiece training."""
    from tokenizers import Tokenizer, models, trainers, normalizers, pre_tokenizers

    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.Lowercase(),
    ])
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    trainer = trainers.WordPieceTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        continuing_subword_prefix="##",
    )

    # Write texts to a temporary file for memory-efficient training
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False,
                                     encoding="utf-8") as f:
        for text in texts:
            f.write(text + "\n")
        tmp_path = f.name

    try:
        tokenizer.train([tmp_path], trainer)
    finally:
        os.unlink(tmp_path)

    vocab = tokenizer.get_vocab()
    token2id = {token: i for token, i in sorted(vocab.items(), key=lambda x: x[1])}
    return token2id


def _basic_tokenize(text):
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"([.,!?;:'\"(){}\[\]<>/\\|`~@#$%^&*_+=—–-])", r" \1 ", text)
    return text.split()


def _word_to_charpieces(word):
    chars = list(word)
    if not chars:
        return []
    return [chars[0]] + ["##" + c for c in chars[1:]]


def _train_wordpiece_slow(texts, vocab_size=30000, min_frequency=2):
    """Pure Python WordPiece training (fallback, slow for large datasets)."""
    from collections import Counter

    word_freqs = Counter()
    for text in texts:
        word_freqs.update(_basic_tokenize(text))
    word_freqs = {w: f for w, f in word_freqs.items() if f >= min_frequency}

    splits = {}
    for word in word_freqs:
        splits[word] = _word_to_charpieces(word)

    char_counter = Counter()
    for word, freq in word_freqs.items():
        for piece in _word_to_charpieces(word):
            char_counter[piece] += freq

    vocab = list(SPECIAL_TOKENS) + sorted(char_counter.keys())

    while len(vocab) < vocab_size:
        pair_counts = Counter()
        token_counts = Counter()

        for word, freq in word_freqs.items():
            pieces = splits[word]
            if len(pieces) == 0:
                continue
            token_counts[pieces[0]] += freq
            for i in range(len(pieces) - 1):
                pair = (pieces[i], pieces[i + 1])
                pair_counts[pair] += freq
                token_counts[pieces[i + 1]] += freq

        if not pair_counts:
            break

        best_pair, best_score = None, -1.0
        for (a, b), pair_freq in pair_counts.items():
            score = pair_freq / (token_counts[a] * token_counts[b])
            if score > best_score:
                best_score, best_pair = score, (a, b)

        if best_pair is None:
            break

        a, b = best_pair
        new_piece = a + b.replace("##", "")
        vocab.append(new_piece)

        for word in word_freqs:
            pieces = splits[word]
            new_pieces = []
            i = 0
            while i < len(pieces):
                if i < len(pieces) - 1 and pieces[i] == a and pieces[i + 1] == b:
                    new_pieces.append(new_piece)
                    i += 2
                else:
                    new_pieces.append(pieces[i])
                    i += 1
            splits[word] = new_pieces

    token2id = {token: i for i, token in enumerate(vocab)}
    return token2id


# =============================================================================
# Tokenizer
# =============================================================================

class Seq2SeqTokenizer:
    """WordPiece tokenizer for seq2seq translation."""

    def __init__(self, token2id):
        self.token2id = token2id
        self.id2token = {v: k for k, v in token2id.items()}
        self.pad_id = token2id["[PAD]"]
        self.unk_id = token2id["[UNK]"]
        self.bos_id = token2id["[BOS]"]
        self.eos_id = token2id["[EOS]"]
        self.vocab_size = len(token2id)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.token2id, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            token2id = json.load(f)
        return cls(token2id)

    def _tokenize_word(self, word):
        if not word:
            return []
        if word in self.token2id:
            return [self.token2id[word]]

        ids = []
        start = 0
        while start < len(word):
            end = len(word)
            matched = False
            while start < end:
                sub = word[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in self.token2id:
                    ids.append(self.token2id[sub])
                    matched = True
                    break
                end -= 1
            if not matched:
                ids.append(self.unk_id)
                break
            start = end
        return ids

    def encode(self, text, add_bos=False, add_eos=True):
        """Encode text to token ids. Optionally add BOS/EOS."""
        words = _basic_tokenize(text)
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        for word in words:
            ids.extend(self._tokenize_word(word))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids, skip_special=True):
        """Decode token ids back to text."""
        tokens = []
        for tid in ids:
            if skip_special and tid in (self.pad_id, self.bos_id, self.eos_id, self.unk_id):
                continue
            token = self.id2token.get(tid, "[UNK]")
            if token.startswith("##"):
                if tokens:
                    tokens[-1] = tokens[-1] + token[2:]
            else:
                tokens.append(token)
        return " ".join(tokens)


# =============================================================================
# Dataset & DataLoader
# =============================================================================

class TranslationDataset(Dataset):
    """WMT14 cs->en translation dataset."""

    def __init__(self, parquet_path, src_tokenizer, tgt_tokenizer, maxlen=128):
        df = pd.read_parquet(parquet_path)
        translations = df["translation"].tolist()
        self.src_texts = [t["cs"] for t in translations]
        self.tgt_texts = [t["en"] for t in translations]
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.maxlen = maxlen

    def __len__(self):
        return len(self.src_texts)

    def __getitem__(self, idx):
        src_ids = self.src_tokenizer.encode(self.src_texts[idx], add_bos=False, add_eos=True)
        tgt_ids = self.tgt_tokenizer.encode(self.tgt_texts[idx], add_bos=True, add_eos=True)

        src_ids = self._pad_or_truncate(src_ids)
        tgt_ids = self._pad_or_truncate(tgt_ids)

        # Teacher forcing: decoder input = [BOS, ..., EOS-1], target = [..., EOS]
        dec_input = tgt_ids[:-1]  # drop last token
        dec_target = tgt_ids[1:]  # drop BOS

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(dec_input, dtype=torch.long),
            torch.tensor(dec_target, dtype=torch.long),
        )

    def _pad_or_truncate(self, ids):
        if len(ids) > self.maxlen:
            return ids[:self.maxlen]
        return ids + [PAD_ID] * (self.maxlen - len(ids))


def create_dataloaders(train_path, val_path, test_path,
                       src_tokenizer=None, tgt_tokenizer=None,
                       maxlen=128, batch_size=32, src_vocab_size=30000,
                       tgt_vocab_size=30000):
    """Create dataloaders and optionally train tokenizers."""

    if src_tokenizer is None or tgt_tokenizer is None:
        print("Training WordPiece tokenizers...")
        df_train = pd.read_parquet(train_path)
        translations = df_train["translation"].tolist()

        if src_tokenizer is None:
            print(f"  Training source (cs) tokenizer, vocab_size={src_vocab_size}...")
            cs_texts = [t["cs"] for t in translations]
            cs_token2id = train_wordpiece(cs_texts, vocab_size=src_vocab_size)
            src_tokenizer = Seq2SeqTokenizer(cs_token2id)
            print(f"  Source vocab size: {src_tokenizer.vocab_size}")

        if tgt_tokenizer is None:
            print(f"  Training target (en) tokenizer, vocab_size={tgt_vocab_size}...")
            en_texts = [t["en"] for t in translations]
            en_token2id = train_wordpiece(en_texts, vocab_size=tgt_vocab_size)
            tgt_tokenizer = Seq2SeqTokenizer(en_token2id)
            print(f"  Target vocab size: {tgt_tokenizer.vocab_size}")

    train_dataset = TranslationDataset(train_path, src_tokenizer, tgt_tokenizer, maxlen)
    val_dataset = TranslationDataset(val_path, src_tokenizer, tgt_tokenizer, maxlen)
    test_dataset = TranslationDataset(test_path, src_tokenizer, tgt_tokenizer, maxlen)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader, src_tokenizer, tgt_tokenizer
