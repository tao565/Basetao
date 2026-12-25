"""Evaluate Basetao checkpoints on fixed corpus and instruction samples."""
import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer

from Dataset import SFTDataset
from model import ModelConfig, Transformer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def corpus(tokenizer):
    indices = set(random.Random(42).sample(range(13_000_000), 512))
    samples = []
    with (DATA / "mobvoi_seq_monkey_general_open_corpus.jsonl").open("rb") as f:
        for i, line in enumerate(f):
            if i not in indices:
                continue
            text = tokenizer.bos_token + json.loads(line)["text"]
            ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False)[:512])
            samples.append((ids[:-1], ids[1:], torch.ones_like(ids[1:], dtype=torch.bool)))
            if len(samples) == len(indices):
                break
    if len(samples) != 512:
        raise ValueError("Expected the original 13M-row corpus")
    return samples


@torch.inference_mode()
def evaluate(model, loader, device):
    total = count = 0
    for x, y, mask in loader:
        x, y, mask = (t.to(device) for t in (x, y, mask))
        mask = mask & y.ne(0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            losses = model(x, y).last_loss
        total += losses.masked_select(mask.flatten()).double().sum().item()
        count += mask.sum().item()
    loss = total / count
    print(f"tokens={count:,} loss={loss:.6f} ppl={math.exp(loss):.6f}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(ROOT / "tokenizer_tao"), local_files_only=True)
    sample = corpus(tok)
    ds = SFTDataset(DATA / "alpaca_gpt4_data_zh.json", tok, 512)
    n = round(len(ds) * .02)
    _, valid = random_split(ds, [len(ds)-n, n], generator=torch.Generator().manual_seed(42))
    model = Transformer(ModelConfig(dim=1024, n_layers=18)).to(device).eval()
    print(device, "parameters", sum(p.numel() for p in model.parameters()))
    for path in ("base_model_215M/pretrain_1024_18_6144.pth", "sft_model_215M/sft_best.pth"):
        model.load_state_dict(torch.load(ROOT / path, map_location="cpu", weights_only=True))
        for name, samples in (("corpus", sample), ("answers", valid)):
            print(path, name, len(samples), flush=True)
            evaluate(model, DataLoader(samples, batch_size=2, collate_fn=ds.collate), device)


if __name__ == "__main__":
    main()
