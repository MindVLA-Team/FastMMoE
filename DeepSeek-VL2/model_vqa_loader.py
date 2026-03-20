import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid
from torch.utils.data import Dataset, DataLoader
from deepseek_vl2.models import DeepseekVLV2SparseVLMForCausalLM, DeepseekVLV2Processor
from deepseek_vl2.serve.app_modules.utils import parse_ref_bbox
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline
import matplotlib.cm as cm
from PIL import Image
import PIL
from typing import List, Dict
import torch
from transformers import AutoModelForCausalLM
import PIL.Image
import re


class HookTool:
    def __init__(self):
        self.fea = None
    def hook_fun(self, module, fea_in, fea_out):
        self.fea = fea_out


def generate_distinct_colors(n):
    """Generate n distinct colors using different colormaps"""
    if n <= 10:
        # Use tab10 colormap for up to 10 colors
        colors = cm.tab10(np.linspace(0, 1, n))
    elif n <= 20:
        # Use tab20 colormap for up to 20 colors
        colors = cm.tab20(np.linspace(0, 1, n))
    else:
        # Use a combination of colormaps for more colors
        colors = []
        # Use different colormaps to ensure distinction
        colormaps = [cm.Set1, cm.Set2, cm.Set3, cm.Dark2, cm.Paired]
        colors_per_map = n // len(colormaps) + 1
        for cmap in colormaps:
            if len(colors) < n:
                map_colors = cmap(np.linspace(0.1, 0.9, min(colors_per_map, n - len(colors))))
                colors.extend(map_colors)
        colors = np.array(colors[:n])
    return colors


def smooth_curve(x, y, num_points=300):
    """Create smooth curve using spline interpolation"""
    if len(x) < 4:
        # If too few points, just return original
        return x, y
    
    # Create spline interpolation
    try:
        spl = make_interp_spline(x, y, k=3)  # k=3 for cubic spline
        x_smooth = np.linspace(x.min(), x.max(), num_points)
        y_smooth = spl(x_smooth)
        return x_smooth, y_smooth
    except:
        # If interpolation fails, return original
        return x, y


def load_pil_images(conversations: List[Dict[str, str]]) -> List[PIL.Image.Image]:
    """

    Args:
        conversations (List[Dict[str, str]]): the conversations with a list of messages. An example is :
            [
                {
                    "role": "User",
                    "content": "<image>\nExtract all information from this image and convert them into markdown format.",
                    "images": ["./examples/table_datasets.png"]
                },
                {"role": "Assistant", "content": ""},
            ]

    Returns:
        pil_images (List[PIL.Image.Image]): the list of PIL images.

    """

    pil_images = []

    for message in conversations:
        if "images" not in message:
            continue

        for image_path in message["images"]:
            if isinstance(image_path, tuple):
                image_path = image_path[0]
            pil_img = PIL.Image.open(image_path)
            pil_img = pil_img.convert("RGB")
            pil_images.append(pil_img)

    return pil_images
from PIL import Image
import math


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


# Custom dataset class
class CustomDataset(Dataset):
    def __init__(self, questions, image_folder, vl_chat_processor, dtype = torch.bfloat16, device='cuda'):
        self.questions = questions
        self.image_folder = image_folder
        self.vl_chat_processor = vl_chat_processor
        self.dtype = dtype
        self.device = device
        
        
    def __getitem__(self, index):
        line = self.questions[index]
        image_file = line["image"]
        qs = line["text"]
        image = str(os.path.join(self.image_folder, image_file))

        return qs, image

    def __len__(self):
        return len(self.questions)


# DataLoader
def create_data_loader(questions, image_folder, vl_chat_processor, device, batch_size=1, num_workers=1):
    assert batch_size == 1, "batch_size must be 1"
    dataset = CustomDataset(questions, image_folder, vl_chat_processor, device=device)
    data_loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    return data_loader


def eval_model(args):
    # Model
    dtype = torch.bfloat16
    model_path = args.model_path
    vl_chat_processor: DeepseekVLV2Processor = DeepseekVLV2Processor.from_pretrained(model_path)
    tokenizer = vl_chat_processor.tokenizer

    vl_gpt: DeepseekVLV2SparseVLMForCausalLM = DeepseekVLV2SparseVLMForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
    )
    vl_gpt = vl_gpt.cuda().eval()
    
    if args.return_gating_logit is not None:
        fea_hooks = []
        for n, m in vl_gpt.named_modules():
            if 'mlp.gate' in n:
                print(n, m, 'match!!!!!!!!!!!!!!!!!!!!!!!!!')
                cur_hook = HookTool()
                m.register_forward_hook(cur_hook.hook_fun)
                fea_hooks.append(cur_hook)
        attn_hooks = []
        for n, m in vl_gpt.named_modules():
            if re.match(r'language\.model\.layers\.\d+$', n):
                print(n, m, 'match!!!!!!!!!!!!!!!!!!!!!!!!!')
                cur_hook = HookTool()
                m.register_forward_hook(cur_hook.hook_fun)
                attn_hooks.append(cur_hook)
                
        all_gating_logits = {}
    

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    data_loader = create_data_loader(questions, args.image_folder, vl_chat_processor, device=vl_gpt.device)

    cnt = -1
    skip = 40
    for (qs, image), line in tqdm(zip(data_loader, questions), total=len(questions)):
        if skip > 0:
            skip -= 1
            continue
        
        cnt += 1
        if cnt == 40:
            break
        idx = line["question_id"]
        cur_prompt = line["text"]
        
        qs = qs[0]
        image = image[0]        
        conversation = [
            {
                "role": "<|User|>",
                "content": f"<image>\n{qs}",
                "images": [
                    image,
                ],
            },
            {"role": "<|Assistant|>", "content": ""},
        ]
        
        
        pil_images = load_pil_images(conversation)
        prepare_inputs = vl_chat_processor.__call__(
            conversations=conversation,
            images=pil_images,
            force_batchify=True,
            system_prompt=""
        ).to(vl_gpt.device, dtype=dtype)
        past_key_values = None
        try:
            inputs_embeds, seperator_token_masks, images_seq_mask_without_separator, images_seq_mask = vl_gpt.prepare_inputs_embeds(**prepare_inputs)
            # print("prepare_inputs.images:", prepare_inputs.images.shape)
            # print("images_seq_mask_without_separator sum:", images_seq_mask_without_separator.int().sum())
            with torch.inference_mode():
                outputs = vl_gpt.generate(
                    input_ids=prepare_inputs.input_ids,
                    images=prepare_inputs.images,
                    images_seq_mask=prepare_inputs.images_seq_mask,
                    seperator_token_masks=seperator_token_masks,
                    images_spatial_crop=prepare_inputs.images_spatial_crop,
                    attention_mask=prepare_inputs.attention_mask,
                    past_key_values=past_key_values,

                    pad_token_id=tokenizer.eos_token_id,
                    bos_token_id=tokenizer.bos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    max_new_tokens=1024,
                    do_sample=False,
                    temperature=0,
                    top_p=1.0,
                    repetition_penalty=1.1,
                    use_cache=False if args.return_gating_logit else True,
                )
            # attn_scores = vl_gpt.language.model.attn_scores.copy()
            # print("attn_scores length:", len(attn_scores))
            # print("attn_scores[0] shape:", attn_scores[0].shape)
            # vl_gpt.language.model.attn_scores.clear()

            answer = tokenizer.decode(outputs[0][len(prepare_inputs.input_ids[0]):].cpu().tolist(), skip_special_tokens=False)
            print(f"{prepare_inputs['sft_format'][0]}", answer)
            
            if args.return_gating_logit is not None:
                # Process router logits
                router_logit = fea_hooks[1].fea[1]
                # print("attn_hooks[0].fea:", attn_hooks[0].fea)
                # exp_attn_logit = attn_hooks[0].fea[-1]
                # print("exp_attn_logit shape:", exp_attn_logit.shape)
                # exit(0)
                images_seq_mask_without_separator = images_seq_mask_without_separator.squeeze(0)
                images_seq_mask_without_separator = torch.cat([images_seq_mask_without_separator, torch.zeros((router_logit.shape[0] - images_seq_mask_without_separator.shape[0], ), 
                                                                                                            dtype=images_seq_mask_without_separator.dtype, 
                                                                                                            device=images_seq_mask_without_separator.device)], dim=-1)
                all_gating_logits[cnt] = dict(gating_logit=[fea_hook.fea[1].detach().cpu() for fea_hook in fea_hooks[1:]],
                                            images_seq_mask_without_separator=images_seq_mask_without_separator.detach().cpu(),
                                            attn_scores=[attn_hook.fea[-1].detach().cpu() for attn_hook in attn_hooks],
                                            images=prepare_inputs.images.detach().cpu(),
                                            )
                print(router_logit.shape, images_seq_mask_without_separator.shape if router_logit is not None else [])
                # assert fea_hooks[0].fea.shape[0] + 1 == output_ids.shape[1] + 575
                print('The number of hooks is:', len(fea_hooks))
        except Exception as e:
            print(f"Error processing {idx}: {e}")
            answer = ""
            if args.return_gating_logit is not None:
                # Process router logits
                router_logit = fea_hooks[1].fea[1]
                images_seq_mask_without_separator = images_seq_mask_without_separator.squeeze(0)
                if router_logit.shape[0] - images_seq_mask_without_separator.shape[0] < 0:
                    print("Error: router_logit shape is smaller than images_seq_mask_without_separator shape")
                    cnt -= 1
                    continue
                images_seq_mask_without_separator = torch.cat([images_seq_mask_without_separator, torch.zeros((router_logit.shape[0] - images_seq_mask_without_separator.shape[0], ), 
                                                                                                            dtype=images_seq_mask_without_separator.dtype, 
                                                                                                            device=images_seq_mask_without_separator.device)], dim=-1)
                all_gating_logits[cnt] = dict(gating_logit=[fea_hook.fea[1].detach().cpu() for fea_hook in fea_hooks[1:]],
                                            images_seq_mask_without_separator=images_seq_mask_without_separator.detach().cpu(),
                                            attn_scores=[attn_hook.fea[-1].detach().cpu() for attn_hook in attn_hooks],
                                            images=prepare_inputs.images.detach().cpu(),
                                            )
                print(router_logit.shape, images_seq_mask_without_separator.shape if router_logit is not None else [])
                # assert fea_hooks[0].fea.shape[0] + 1 == output_ids.shape[1] + 575
                print('The number of hooks is:', len(fea_hooks))
            continue
            
    ans_file.close()

    if args.return_gating_logit is not None:
        torch.save(all_gating_logits, f'{args.return_gating_logit}.pt')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--model_type", type=str, default="mixtral-8x7b")
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--only_one_gpu", action="store_true", default=False)
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv_mode", type=str, default="mixtral_two")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--return_gating_logit", type=str, default=None)
    args = parser.parse_args()

    eval_model(args)
