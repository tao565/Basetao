from pathlib import Path

import torch
from transformers import AutoTokenizer

from model import ModelConfig, Transformer


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "base_model_215M" / "pretrain_1024_18_6144.pth"
TOKENIZER_PATH = ROOT / "tokenizer_tao"


@torch.inference_mode()
def generate_text(model, tokenizer, prompt, max_new_tokens=100):
    text = (tokenizer.bos_token or "") + prompt
    ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
    tokens = model.generate(
        idx=ids,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_k=40,
        stop_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH), local_files_only=True)
    model = Transformer(ModelConfig(dim=1024, n_layers=18))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.to(device).eval()
    print(f"Basetao-215M 已加载（{device}），输入 exit 退出。")
    while True:
        try:
            prompt = input("\n请输入开头：")
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.strip().lower() in {"exit", "quit"}:
            break
        if prompt.strip():
            result = generate_text(model, tokenizer, prompt)
            print(f"Basetao：{prompt}{result}")


if __name__ == "__main__":
    main()