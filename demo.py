from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from transformers import set_seed

SEED = 7942 
set_seed(SEED)

model_path = "/mnt/shared-storage-user/solution/gongyuning/AVO/LLaMA-Factory/saves/qwen3-vl-7b/full/treevgr_sft"

# default: Load the model on the available device(s)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    #改成本地模型路径
    model_path, dtype="auto", device_map="auto"
)

# We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
# model = Qwen3VLForConditionalGeneration.from_pretrained(
#     "Qwen/Qwen3-VL-4B-Instruct",
#     dtype=torch.bfloat16,
#     attn_implementation="flash_attention_2",
#     device_map="auto",
# )

processor = AutoProcessor.from_pretrained(model_path)

messages = [
    {
        "role": "system",
        "content": [
            {"type": "text", "text":
        """You are a visual grounding assistant. The user asks a question about an image, and your task is to localize the image regions that are most helpful for answering the question.

Only output normalized bounding-box coordinates in the form [x1,y1,x2,y2], where coordinates are real numbers in [0,1], (0,0) is the top-left corner of the image, (1,1) is the bottom-right corner, and
0 <= x1 < x2 <= 1, 0 <= y1 < y2 <= 1.

Wrap the coordinates in <answer> and </answer> tags.
- If there is a single region, output:
  <answer>[x1,y1,x2,y2]</answer>
- If there are multiple regions, output them in order of importance, separated by commas:
  <answer>[x1,y1,x2,y2],[x1',y1',x2',y2'],...</answer>

You MUST strictly follow this format. Do NOT output any other text, explanations, or line breaks outside the <answer> tags."""
    }],
    },
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                #改成本地图像路径(我已经改成你的了)
                "image": "/mnt/shared-storage-user/solution/gongyuning/LLaVA-NeXT-Data/images/ai2d/abc_images/531.png",
            },
            {"type": "text", "text": "Which of these feed on bacteria? A. tube worms B. white clams C. yellow mussels D. all of the above."},
        ],
    }
]

# Preparation for inference
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)
inputs = inputs.to(model.device)

# Inference: Generation of the output
generated_ids = model.generate(**inputs, max_new_tokens=128)
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
print(output_text)
