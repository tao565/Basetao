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