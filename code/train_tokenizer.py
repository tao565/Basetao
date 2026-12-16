import random
import json
import os
from transformers import AutoTokenizer,PreTrainedTokenizerFast
from tokenizers import(
    decoders,
    models,
    pre_tokenizers,
    train_tokenizer,
    Tokenizer,
)
from tokenizers.normalizers import NFKC
from typing import Generator
#上面是导入库，下面是加载数据集
random.seed(42)
def read_texts_from_jsonl(file_path: str) -> Gene
"""
读取jsonl文件并安全提取文本数据
"""
def read_texts_from_jsonl(file_path:str)->Generator[str, None, None]:
    """
    读取jsonl文件并安全提取文本数据
    """
    with open(file_path, 'r',encoding='utf-8') as f:
        for line_num,line in enumerate(f,1):
            try:
                data = json.loads(line)
                if 'text' not in data:
                    raise KeyError(f"Missing 'text' field in line {line_num} ")
                yield data['text']
            except json.JSONDecodeError:
                print(f"Error decoding JSON in line {line_num}")
                continue
            except KeyError as e:
                print(e)
                continue

def create_tokenizer_config(save_dir:str)-> None:
    """
    创建完整的tokenizer配置文件
    """
    config = {
        "add_bos_token":False,
        "add_eos_token":False,
        "add_prefix_token":True,
        "bos_token": "<|im_start|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|im_end|>",
        "unk_token": "<unk>",
        "model_max_length":1000000000000000019884624838656,
        "clean_up_tokenization_space": False,
        "tokenizer_class":"PreTrainedTokenizerFast",
        "chat_template": (
            "{% for message in messages %}"
            "{% if message['role'] == 'system' %}"
            "<|im_start|>system\n{{ message['content'] }}<|im_end|>\n"
            "{% elif message['role'] == 'user' %}"
            "<|im_start|>user\n{{ message['content'] }}<|im_end|>\n"
            "{% elif message['role'] == 'assistant' %}"
            "<|im_start|>assistant\n{{ message['content'] }}<|im_end|>\n"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
            "{{ '<|im_start|>assistant\n' }}"
            "{% endif %}"
        )
    }
    #保存主配置文件
    with open(os.path.join(save_dir,"tokenizer_config.json"),"w",encoding='utf-8') as f:

