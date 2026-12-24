from pathlib import Path
import argparse
import math
import torch
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer
from Dataset import SFTDataset
from model import ModelConfig, Transformer

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "base_model_215M/pretrain_1024_18_6144.pth"
OUT = ROOT / "sft_model_215M"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="试跑一次更新，不保存")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--swanlab", action="store_true")
    args = parser.parse_args()
    if min(args.batch, args.accum, args.epochs, args.lr) <= 0:
        parser.error("训练参数必须为正数")
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("设备", device, "正在编码 Alpaca 数据...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(ROOT / "tokenizer_tao"), local_files_only=True)
    config = ModelConfig(dim=1024, n_layers=18)
    data = SFTDataset(ROOT / "data/alpaca_gpt4_data_zh.json", tok, config.max_seq_len)
    n = max(1, round(len(data) * .02))
    train, val = random_split(data, [len(data)-n, n], generator=torch.Generator().manual_seed(42))
    print(f"训练 {len(train)}，验证 {len(val)}", flush=True)
    if args.check:
        # 使用最长样本检查显存和掩码
        train = sorted(train.indices, key=lambda i: len(data.samples[i][0]), reverse=True)
        train = [data[i] for i in train[:args.batch]]
        val = [val[0]]
        args.epochs = 1
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, collate_fn=data.collate)
    valid = DataLoader(val, batch_size=args.batch, collate_fn=data.collate)
    model = Transformer(config)
    model.load_state_dict(torch.load(BASE, weights_only=True, map_location="cpu"), strict=True)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    total = math.ceil(len(loader)/args.accum) * args.epochs
    warm = max(1, int(total * .03))
    if not args.check:
        OUT.mkdir(exist_ok=True)
        if args.swanlab:
            import swanlab
            swanlab.init(project="Basetao", experiment_name="Basetao-SFT", config=vars(args))

    def loss_sum(batch):
        x, y, mask = (t.to(device) for t in batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            losses = model(x, y).last_loss
            return (losses * mask.flatten()).sum(), mask.sum()

    def save(name):
        tmp = OUT / (name + ".tmp")
        torch.save(model.state_dict(), tmp)
        tmp.replace(OUT / name)

    best = float("inf")
    step = 0
    for epoch in range(args.epochs):
        model.train()
        tokens = running = 0
        for i, batch in enumerate(loader, 1):
            loss, count = loss_sum(batch)
            loss.backward()
            running += loss.detach()
            tokens += count
            if i % args.accum and i != len(loader):
                continue
            step += 1
            progress = max(0, step-warm) / max(1, total-warm)
            lr = args.lr * min(1, step/warm) * (.55 + .45 * math.cos(math.pi*progress))
            opt.param_groups[0]["lr"] = lr
            # 按本次累积的回答 token 总数归一化，包含最后不足一组的批次
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(tokens)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step == 1 or step % 10 == 0 or i == len(loader):
                avg = (running/tokens).item()
                print(f"更新 {step}/{total} loss={avg:.4f} lr={lr:.2e}", flush=True)
                if args.swanlab and not args.check:
                    swanlab.log({"train/loss": avg, "lr": lr}, step=step)
            tokens = running = 0
            if not args.check and step % 500 == 0:
                save("sft_last.pth")
        model.eval()
        with torch.no_grad():
            sums = counts = 0
            for batch in valid:
                loss, count = loss_sum(batch)
                sums += loss
                counts += count
            score = (sums/counts).item()
        print(f"Epoch {epoch+1} 验证 loss={score:.4f}", flush=True)
        if not math.isfinite(score):
            raise RuntimeError("验证损失异常")
        if args.check:
            return
        if args.swanlab:
            swanlab.log({"val/loss": score}, step=step)
        save("sft_last.pth")
        if score < best:
            best = score
            save("sft_best.pth")


if __name__ == "__main__":
    main()
