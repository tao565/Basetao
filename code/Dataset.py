from torch.utils.data import Dataset
import json
import torch
import numpy as np
import random
class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer,max_length=512):
        super().__init__()
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_len = max_length
        self.padding = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        total_lines = 13000000
        sample_size = 2000000

        indices = set(random.sample(range(total_lines), sample_size))
        self.data = []

        print(f"正在随机抽取{sample_size:,}条训练数据...")

        with open(self.data_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i in indices:
                    self.data.append(line)

        print(f"成功抽取 {len(self.data)} 条数据")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index:int):
        sample = json.loads(self.data[index])
        text = f"{self.tokenizer.bos_token}{sample['text']}"
        input_id = self.tokenizer(text).data['input_ids'][:self.max_length]
        text_len = len(input_id)
        # 没满最大长度的剩余部分
        padding_len = self.max_length - text_len
        input_id = input_id + [self.padding] * padding_len
        # 0表示不计算损失
        loss_mask = [1] * text_len + [0] * padding_len
        input_id = np.array(input_id)
        X = np.array(input_id[:-1]).astype(np.int64)
        Y = np.array(input_id[1:]).astype(np.int64)
        loss_mask = np.array(loss_mask[1:]).astype(np.int64)
        return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(loss_mask)

def chat_prompt(tokenizer, question):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True
    )


class SFTDataset(Dataset):
    """单轮 Alpaca 数据。只监督回答和真实 EOS。"""
    def __init__(self, data_path, tokenizer, max_length=512):
        with open(data_path, encoding="utf-8") as f:
            rows = json.load(f)
        self.samples = []
        self.pad = tokenizer.pad_token_id
        seen = set()
        for row in rows:
            question = "\n".join(s.strip() for s in
                                 (row["instruction"], row["input"]) if s.strip())
            answer = row["output"].strip()
            if not question or not answer or question in seen:
                continue
            prompt = chat_prompt(tokenizer, question)
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            reply = tokenizer.encode(answer, add_special_tokens=False)
            if not reply or len(prefix) + len(reply) + 1 > max_length:
                continue
            seen.add(question)
            ids = prefix + reply + [tokenizer.eos_token_id]
            self.samples.append((torch.tensor(ids), len(prefix)))
        print(f"原始 {len(rows)} 条，去重、过滤空样本和超长样本后 {len(self.samples)} 条")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ids, start = self.samples[index]
        # Y 从 ids[1] 开始，回答的首个目标在 start - 1
        mask = torch.arange(len(ids) - 1) >= start - 1
        return ids[:-1], ids[1:], mask

    def collate(self, batch):
        from torch.nn.utils.rnn import pad_sequence
        # pad 和 eos 共用 ID，按位置补零掩码
        return tuple(pad_sequence(items, batch_first=True, padding_value=value)
                     for items, value in zip(zip(*batch), (self.pad, self.pad, 0)))
