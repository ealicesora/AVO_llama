import os
import sys

# 让 repo/src 在 sys.path 里
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from datasets import load_dataset
from llamafactory.data.loader import get_dataset
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import ModelArguments, DataArguments, TrainingArguments  # 注意这里是 configs
from transformers import AutoTokenizer

# 1. 先看原始 JSONL
raw = load_dataset(
    "json",
    data_files={"train": "../data/AVO_176k.jsonl"},
    split="train[:3]",
)
print("原始第一条:", raw[0])

# 2. 构造 LLaMA-Factory 需要的参数
model_args = ModelArguments(
    model_name_or_path="Qwen/Qwen2.5-VL-7B-Instruct",  # 你实际用哪个就写哪个
)

data_args = DataArguments(
    dataset="AVO_176k",
    dataset_dir="data",
    formatting="sharegpt",
)

training_args = TrainingArguments(
    output_dir="debug_out",
    per_device_train_batch_size=1,
)

# 3. tokenizer + 模板
tokenizer = AutoTokenizer.from_pretrained(
    model_args.model_name_or_path,
    trust_remote_code=True,
)
template = get_template_and_fix_tokenizer(data_args, tokenizer)
print("使用的模板:", template.name)

# 4. 用官方管线构建数据集，看看会不会报错
dataset = get_dataset(
    model_args=model_args,
    data_args=data_args,
    training_args=training_args,
    stage="sft",
    tokenizer=tokenizer,
)

print("处理后 train 样本数:", len(dataset["train"]))
print("处理后第一条 keys:", dataset["train"][0].keys())
print("处理后第一条 input_ids 长度:", len(dataset["train"][0]["input_ids"]))
