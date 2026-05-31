import json
import os
import torch
import torch.nn as nn
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from data import BertTokenizer, create_dataloaders
from layers import BERT

# ——————————————— 配置 ———————————————
TOKENIZER_PATH = "tokenizer.json"
MAXLEN = 256
BATCH_SIZE = 32
VOCAB_SIZE = 30000
EPOCHS = 20
LR = 5e-5
GRAD_CLIP = 1.0
EARLY_STOP_PATIENCE = 5

# 模型参数 (BERT-mini 规模)
D_MODEL = 256
N_LAYERS = 4
N_HEADS = 8
D_K = 32
D_V = 32
D_FF = 1024

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# ——————————————— 加载数据 ———————————————
if os.path.exists(TOKENIZER_PATH):
    with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
        token2id = json.load(f)
    tokenizer = BertTokenizer(token2id)
    print(f"加载已有词表，大小: {tokenizer.vocab_size}")
else:
    tokenizer = None

train_loader, test_loader, tokenizer = create_dataloaders(
    "train-00000-of-00001.parquet",
    "test-00000-of-00001.parquet",
    tokenizer=tokenizer,
    maxlen=MAXLEN,
    batch_size=BATCH_SIZE,
    vocab_size=VOCAB_SIZE,
)

if not os.path.exists(TOKENIZER_PATH):
    tokenizer.save(TOKENIZER_PATH)
    print(f"词表已保存至 {TOKENIZER_PATH}")

# ——————————————— 初始化模型 ———————————————
model = BERT(
    vocab_size=tokenizer.vocab_size,
    d_model=D_MODEL,
    maxlen=MAXLEN,
    n_layers=N_LAYERS,
    n_heads=N_HEADS,
    d_k=D_K,
    d_v=D_V,
    d_ff=D_FF,
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
print(f"训练集 batches: {len(train_loader)}, 测试集 batches: {len(test_loader)}")

# ——————————————— 训练 ———————————————
best_test_acc = 0.0
best_epoch = 0
no_improve = 0

for epoch in range(EPOCHS):
    # ---- 训练 ----
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for step, (input_ids, segment_ids, labels) in enumerate(train_loader):
        input_ids = input_ids.to(device)
        segment_ids = segment_ids.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(input_ids, segment_ids)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (step + 1) % 200 == 0:
            print(f"  Epoch {epoch+1} | Step {step+1}/{len(train_loader)} | "
                  f"Loss: {loss.item():.4f} | Acc: {correct/total:.4f}")

    train_acc = correct / total
    avg_loss = total_loss / len(train_loader)

    # ---- 验证 ----
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for input_ids, segment_ids, labels in test_loader:
            input_ids = input_ids.to(device)
            segment_ids = segment_ids.to(device)
            labels = labels.to(device)

            logits = model(input_ids, segment_ids)
            test_loss += criterion(logits, labels).item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    test_acc = correct / total
    test_loss = test_loss / len(test_loader)
    marker = ""
    if test_acc > best_test_acc:
        best_test_acc = test_acc
        best_epoch = epoch + 1
        torch.save(model.state_dict(), "bert_imdb.pth")
        no_improve = 0
        marker = " *"
    else:
        no_improve += 1

    print(f"Epoch {epoch+1} | Train Loss: {avg_loss:.4f} | "
          f"Train Acc: {train_acc:.4f} | Test Loss: {test_loss:.4f} | "
          f"Test Acc: {test_acc:.4f} | Best: {best_test_acc:.4f}{marker}")

    scheduler.step(test_loss)

    if no_improve >= EARLY_STOP_PATIENCE:
        print(f"Early stopping at epoch {epoch+1} (连续 {EARLY_STOP_PATIENCE} 轮无提升)")
        break

print(f"训练结束，最佳 Test Acc: {best_test_acc:.4f} (epoch {best_epoch})")
print(f"模型已保存至 bert_imdb.pth")
