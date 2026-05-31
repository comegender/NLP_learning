import json
import random
import re
from collections import Counter
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]



def _basic_tokenize(text):
    """将文本转为小写，并分隔标点，返回单词列表。"""
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"([.,!?;:'\"(){}\[\]<>/\\|`~@#$%^&*_+=—–-])", r" \1 ", text)
    return text.split()



def _word_to_charpieces(word):
    """把单词拆成字符级 piece: "hello" -> ['h', '##e', '##l', '##l', '##o']"""
    chars = list(word)
    if not chars:
        return []
    return [chars[0]] + ["##" + c for c in chars[1:]]


def train_wordpiece(texts, vocab_size=30000, min_frequency=2):
    """
    在给定文本上从零训练 WordPiece 词表，不依赖任何外部预训练资源。

    算法步骤：
    1. 统计词频，将每个词拆成字符级 piece
    2. 迭代：选择得分最高的一对相邻 piece 合并
       得分公式: score(a,b) = count(a,b) / (count(a) * count(b))
       （WordPiece 核心：倾向于合并低频 token 组成的 pair）
    3. 直到词表大小达到 vocab_size
    """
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
    vocab_set = set(vocab)

    merge_ops = []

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

        best_pair = None
        best_score = -1.0
        for (a, b), pair_freq in pair_counts.items():
            score = pair_freq / (token_counts[a] * token_counts[b])
            if score > best_score:
                best_score = score
                best_pair = (a, b)

        if best_pair is None:
            break

        a, b = best_pair
        new_piece = a + b.replace("##", "")

        vocab.append(new_piece)
        vocab_set.add(new_piece)
        merge_ops.append(best_pair)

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


class BertTokenizer:
    """
    纯 Python 实现的 BERT 风格 WordPiece 分词器。
    支持 encode / token_to_id / vocab_size 等接口。
    """

    def __init__(self, token2id):
        self.token2id = token2id
        self.id2token = {v: k for k, v in token2id.items()}

        self.pad_id = token2id["[PAD]"]
        self.unk_id = token2id["[UNK]"]
        self.cls_id = token2id["[CLS]"]
        self.sep_id = token2id["[SEP]"]
        self.mask_id = token2id["[MASK]"]
        self.vocab_size = len(token2id)

    def token_to_id(self, token):
        return self.token2id.get(token, self.unk_id)

    def save(self, path):
        """保存词表到 JSON 文件。"""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.token2id, f, ensure_ascii=False, indent=2)

    def _tokenize_word(self, word):
        """
        用贪心最长匹配法分词单个单词。
        从未知词的第一个字符开始，尝试匹配最长的子词，
        非首字符自动添加 ## 前缀。
        """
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

    def encode(self, text):
        """
        将文本编码为 token id 列表（含 [CLS] 和 [SEP]）。
        """
        words = _basic_tokenize(text)
        ids = [self.cls_id]
        for word in words:
            ids.extend(self._tokenize_word(word))
        ids.append(self.sep_id)
        return ids


class IMDBDataset(Dataset):
    def __init__(self, parquet_path, tokenizer, maxlen=512, augment=False):
        df = pd.read_parquet(parquet_path)
        self.texts = df["text"].tolist()
        self.labels = df["label"].tolist()
        self.tokenizer = tokenizer
        self.maxlen = maxlen
        self.augment = augment

    def __len__(self):
        return len(self.texts)

    def _augment_tokens(self, ids):
        if len(ids) <= 2:
            return ids

        body = ids[1:-1]
        if not body:
            return ids

        for i in range(len(body)):
            if random.random() < 0.15:
                body[i] = self.tokenizer.mask_id

        body = [t for t in body if random.random() > 0.10]

        for i in range(len(body) - 1):
            if random.random() < 0.05:
                body[i], body[i + 1] = body[i + 1], body[i]

        return [self.tokenizer.cls_id] + body + [self.tokenizer.sep_id]

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        ids = self.tokenizer.encode(text)

        if self.augment:
            ids = self._augment_tokens(ids)

        if len(ids) > self.maxlen:
            ids = ids[:self.maxlen]
        else:
            ids = ids + [self.tokenizer.pad_id] * (self.maxlen - len(ids))

        input_ids = torch.tensor(ids, dtype=torch.long)
        segment_ids = torch.zeros(self.maxlen, dtype=torch.long)

        return input_ids, segment_ids, torch.tensor(label)



def create_dataloaders(train_path, test_path, tokenizer=None,
                       maxlen=512, batch_size=32, vocab_size=30000):
    if tokenizer is None:
        print(f"正在训练 WordPiece 词表 (vocab_size={vocab_size})...")
        df = pd.read_parquet(train_path)
        texts = df["text"].tolist()
        token2id = train_wordpiece(texts, vocab_size=vocab_size)
        tokenizer = BertTokenizer(token2id)
        print(f"词表大小: {tokenizer.vocab_size}")

    train_dataset = IMDBDataset(train_path, tokenizer, maxlen, augment=True)
    test_dataset = IMDBDataset(test_path, tokenizer, maxlen)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, tokenizer

