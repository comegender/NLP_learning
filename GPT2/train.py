import torch
import pandas as pd
import warnings
from layers import GPT2

device = 'cuda' if torch.cuda.is_available() else 'cpu'
use_amp = (device == 'cuda')


def load_wikitext(split='train'):
    from transformers import GPT2Tokenizer

    path = f'./ptb_data/{split}-00000-of-00001.parquet'
    df = pd.read_parquet(path)
    text = '\n\n'.join(df['text'].tolist())

    tokenizer = GPT2Tokenizer.from_pretrained('./gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Token indices sequence length")
        tokens = tokenizer.encode(text)
    return torch.tensor(tokens, dtype=torch.long)


def get_batch(data, batch_size, block_size):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, eval_iters, batch_size, block_size):
    model.eval()
    out = {}
    for split, data in [('train', train_data), ('val', val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train(model, train_data, val_data, *,
          batch_size=4, block_size=256, max_iters=2000,
          eval_interval=100, eval_iters=50, lr=5e-5,
          warmup_iters=200, grad_accum_steps=4):
    model.to(device)
    for param in model.transformer.wte.parameters():
        param.requires_grad = False
    for param in model.transformer.wpe.parameters():
        param.requires_grad = False

    trainable = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_iters - warmup_iters, eta_min=lr * 0.1)

    best_val_loss = float('inf')
    scaler = torch.amp.GradScaler() if use_amp else None

    for step in range(max_iters):
        # manual warmup: linearly increase LR from 0 to lr
        if step < warmup_iters:
            for pg in optimizer.param_groups:
                pg['lr'] = lr * step / warmup_iters

        if step % eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, eval_iters, batch_size, block_size)
            current_lr = optimizer.param_groups[0]['lr']
            print(f"step {step:4d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f} | lr {current_lr:.2e}")
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                torch.save(model.state_dict(), './best_model.pt')

        optimizer.zero_grad()
        accum_loss = 0.0
        for _ in range(grad_accum_steps):
            x, y = get_batch(train_data, batch_size, block_size)
            if use_amp:
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    _, loss = model(x, y)
                    loss = loss / grad_accum_steps
                scaler.scale(loss).backward()
            else:
                _, loss = model(x, y)
                loss = loss / grad_accum_steps
                loss.backward()
            accum_loss += loss.item()
        if use_amp:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if step >= warmup_iters:
            cosine_scheduler.step()

    model.load_state_dict(torch.load('./best_model.pt'))
    return model


def test(model, test_data, batch_size=8, block_size=1024, eval_iters=100):
    model.to(device)
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for _ in range(eval_iters):
            x, y = get_batch(test_data, batch_size, block_size)
            _, loss = model(x, y)
            total_loss += loss.item()
    avg_loss = total_loss / eval_iters
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    print(f"test loss: {avg_loss:.4f} | test ppl: {perplexity:.2f}")
    return avg_loss, perplexity


if __name__ == '__main__':
    print("loading WikiText-2 data...")
    import os

    train_tokens = load_wikitext('train')
    val_tokens = load_wikitext('validation') if os.path.exists('./ptb_data/validation-00000-of-00001.parquet') else None
    test_tokens = load_wikitext('test') if os.path.exists('./ptb_data/test-00000-of-00001.parquet') else None

    if val_tokens is None:
        n = int(len(train_tokens) * 0.9)
        train_tokens, val_tokens = train_tokens[:n], train_tokens[n:]
        print("(no valid set, using last 10% of train)")
    if test_tokens is None:
        n = int(len(train_tokens) * 0.9)
        train_tokens, test_tokens = train_tokens[:n], train_tokens[n:]
        print("(no test set, using last 10% of train)")

    print("loading pretrained GPT-2...")
    model = GPT2.from_pretrained('./gpt2')

    print("training...")
    train(model, train_tokens, val_tokens,
          batch_size=4, block_size=256, max_iters=2000,
          grad_accum_steps=4, lr=5e-5)

    print("testing...")
    test(model, test_tokens, batch_size=4, block_size=256)
