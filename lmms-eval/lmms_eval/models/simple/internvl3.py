import logging
from typing import List, Tuple

import numpy as np
import torch
import torchvision.transforms as T
from accelerate import Accelerator, DistributedType
from decord import VideoReader, cpu
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
import math
import pandas as pd
import random
import re
import yaml
import string
import torch
import torch.distributed as dist
import torchvision.transforms as T
import transformers
import warnings
from PIL import Image
from functools import partial
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoTokenizer, AutoConfig, AutoModel, CLIPImageProcessor
from ..model_utils.internvl.modeling_internvl_chat import InternVLChatModel
from ..model_utils.internvl.utils import (build_multi_choice_prompt,
                                            build_video_prompt,
                                            build_mpo_prompt,
                                            build_mcq_cot_prompt,
                                            build_qa_cot_prompt,
                                            mpo_post_processing,
                                            format_nav_prompt,
                                            pile_action_history,
                                            reorganize_prompt,
                                            load_image)
from ..model_utils.internvl.utils import mpo_prompt_with_final_answer, mpo_prompt_without_final_answer, parse_bbox_internvl

eval_logger = logging.getLogger("eval_logger")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_GEN_KWARGS = dict(
    num_beams=1,
    max_new_tokens=1024,
    do_sample=False,
)


def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img), T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(mean=MEAN, std=STD)])
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set((i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = ((i % (target_width // image_size)) * image_size, (i // (target_width // image_size)) * image_size, ((i % (target_width // image_size)) + 1) * image_size, ((i // (target_width // image_size)) + 1) * image_size)
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def load_image(image, input_size=448, max_num=6):
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


def get_index(bound, fps, max_frame, first_idx=0, num_segments=32):
    if bound:
        start, end = bound[0], bound[1]
    else:
        start, end = -100000, 100000
    start_idx = max(first_idx, round(start * fps))
    end_idx = min(round(end * fps), max_frame)
    seg_size = float(end_idx - start_idx) / num_segments
    frame_indices = np.array([int(start_idx + (seg_size / 2) + np.round(seg_size * idx)) for idx in range(num_segments)])
    return frame_indices


def load_video(video_path, bound=None, input_size=448, max_num=1, num_segments=32):
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    max_frame = len(vr) - 1
    fps = float(vr.get_avg_fps())

    pixel_values_list, num_patches_list = [], []
    transform = build_transform(input_size=input_size)
    frame_indices = get_index(bound, fps, max_frame, first_idx=0, num_segments=num_segments)
    for frame_index in frame_indices:
        img = Image.fromarray(vr[frame_index].asnumpy()).convert("RGB")
        img = dynamic_preprocess(img, image_size=input_size, use_thumbnail=True, max_num=max_num)
        pixel_values = [transform(tile) for tile in img]
        pixel_values = torch.stack(pixel_values)
        num_patches_list.append(pixel_values.shape[0])
        pixel_values_list.append(pixel_values)
    pixel_values = torch.cat(pixel_values_list)
    return pixel_values, num_patches_list


import math
from datetime import timedelta
from ..model_utils.internvl.utils import (build_multi_choice_prompt,
                                            build_video_prompt,
                                            build_mpo_prompt,
                                            build_mcq_cot_prompt,
                                            build_qa_cot_prompt,
                                            mpo_post_processing,
                                            format_nav_prompt,
                                            pile_action_history,
                                            reorganize_prompt,
                                            load_image,
                                            load_image_pil,
                                            load_image_batched)
from accelerate.state import AcceleratorState
from accelerate.utils import InitProcessGroupKwargs
from lmms_eval.api.registry import register_model
from typing import List, Optional, Tuple, Union
from lmms_eval.api.instance import Instance
from lmms_eval import utils
from tqdm import tqdm
from lmms_eval.protocol import ChatMessages
import re

# The reason for writing the code this way is to avoid errors that occur during multi-GPU inference due to tensors not being on the same device. By ensuring that the first and last layers of the large language model (LLM) are on the same device, we prevent such errors.
def split_model(model_name, num_layers=None):
    device_map = {}
    world_size = torch.cuda.device_count()
    if num_layers is None:
        num_layers = {
            "InternVL2_5-1B": 24,
            "InternVL2_5-2B": 24,
            "InternVL2_5-4B": 36,
            "InternVL2_5-8B": 32,
            "InternVL2_5-26B": 48,
            "InternVL2_5-38B": 64,
            "InternVL2_5-78B": 80,
            "InternVL2-1B": 24,
            "InternVL2-2B": 24,
            "InternVL2-4B": 32,
            "InternVL2-8B": 32,
            "InternVL2-26B": 48,
            "InternVL2-40B": 60,
            "InternVL2-Llama3-76B": 80,
        }[model_name]
    # Since the first GPU will be used for ViT, treat it as half a GPU.
    num_layers_per_gpu = math.ceil(num_layers / (world_size - 0.5))
    num_layers_per_gpu = [num_layers_per_gpu] * world_size
    num_layers_per_gpu[0] = math.ceil(num_layers_per_gpu[0] * 0.5)
    layer_cnt = 0
    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            device_map[f"language_model.model.layers.{layer_cnt}"] = i
            layer_cnt += 1
    device_map["vision_model"] = 0
    device_map["mlp1"] = 0
    device_map["language_model.model.tok_embeddings"] = 0
    device_map["language_model.model.embed_tokens"] = 0
    device_map["language_model.output"] = 0
    device_map["language_model.model.norm"] = 0
    device_map["language_model.lm_head"] = 0
    device_map[f"language_model.model.layers.{num_layers - 1}"] = 0

    return device_map


@register_model("internvl3")
class InternVL3(lmms):
    def __init__(
        self,
        pretrained: str = "/mnt/pfs-mc0p4k/nlu/team/xiaguoyang/models/opengvlab__internvl3_5-30b-a3b",
        modality: str = "image",
        device: str = "cuda:0",
        device_map: str = "cuda:0",
        batch_size: str = "1",
        num_frame: int = 32,
        num_layers=None,
        **kwargs,
    ):
        super().__init__()

        self.path = pretrained
        self.num_frame = num_frame

        batch_size = int(batch_size)
        # assert batch_size == 1, f"Batch size should be 1 for InternVL2, but got {batch_size}."
        self.batch_size_per_gpu = batch_size

        accelerator_kwargs = InitProcessGroupKwargs(timeout=timedelta(weeks=52))
        accelerator = Accelerator(kwargs_handlers=[accelerator_kwargs])
        self.accelerator = accelerator
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        # elif accelerator.num_processes == 1 and device_map == "auto":
        #     self._device = torch.device(device)
        #     device_map = split_model(pretrained.split("/")[-1], num_layers=num_layers)
        #     self.device_map = device_map
        else:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"

        self._model = InternVLChatModel.from_pretrained(self.path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True, device_map=self.device_map).eval()
        self._tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True, device_map=self.device_map)

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [DistributedType.FSDP, DistributedType.MULTI_GPU, DistributedType.DEEPSPEED], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            # If you want to use DistributedType.DEEPSPEED, you have to run accelerate config before using the model
            # Also, you have to select zero stage 0 (equivalent to DDP) in order to make the prepare model works
            # I tried to set different parameters in the kwargs to let default zero 2 stage works, but it didn't work.
            if accelerator.distributed_type == DistributedType.DEEPSPEED:
                kwargs = {
                    "train_micro_batch_size_per_gpu": self.batch_size_per_gpu,
                    "train_batch_size": self.batch_size_per_gpu * accelerator.num_processes,
                }
                AcceleratorState().deepspeed_plugin.deepspeed_config_process(must_match=True, **kwargs)
                eval_logger.info("Detected that you are using DistributedType.DEEPSPEED. Make sure you run `accelerate config` and set zero stage to 0")

            if accelerator.distributed_type == DistributedType.FSDP or accelerator.distributed_type == DistributedType.DEEPSPEED:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        elif accelerator.num_processes == 1 and device_map == "auto":
            eval_logger.info(f"Using {accelerator.num_processes} devices with tensor parallelism")
            self._rank = 0
            self._world_size = 1
        else:
            eval_logger.info(f"Using single device: {self._device}")
            self.model.to(self._device)
            self._rank = 0
            self._world_size = 1

        self.modality = modality

    @property
    def config(self):
        # return the associated transformers.AutoConfig for the given pretrained model.
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        # returns the model, unwrapping it if using Accelerate
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    # def generate_until(self, requests) -> List[str]:
    #     res = []
    #     pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")

    #     for contexts, gen_kwargs, doc_to_visual, doc_id, task, split in [reg.args for reg in requests]:
    #         if "until" in gen_kwargs:
    #             gen_kwargs.pop("until")
    #         for k, v in DEFAULT_GEN_KWARGS.items():
    #             if k not in gen_kwargs:
    #                 gen_kwargs[k] = v

    #         pop_keys = []
    #         for k, v in gen_kwargs.items():
    #             if k not in DEFAULT_GEN_KWARGS:
    #                 pop_keys.append(k)

    #         for k in pop_keys:
    #             gen_kwargs.pop(k)

    #         visuals = [doc_to_visual(self.task_dict[task][split][doc_id])]
    #         visuals = self.flatten(visuals)
    #         if self.modality == "image":
    #             if visuals:
    #                 visuals = [load_image(visual).to(torch.bfloat16).cuda() for visual in visuals]
    #                 pixel_values = torch.cat(visuals, dim=0)
    #                 num_patches_list = [visual.size(0) for visual in visuals]
    #                 image_tokens = ["<image>"] * len(visuals)
    #                 image_tokens = " ".join(image_tokens)
    #                 contexts = image_tokens + "\n" + contexts
    #             else:
    #                 pixel_values = None
    #                 num_patches_list = None
    #             response, history = self.model.chat(self.tokenizer, pixel_values, contexts, gen_kwargs, num_patches_list=num_patches_list, history=None, return_history=True)
    #         elif self.modality == "video":
    #             assert len(visuals) == 1, f"Only one video is supported, but got {len(visuals)} videos."
    #             video_path = visuals[0]
    #             pixel_values, num_patches_list = load_video(video_path, num_segments=self.num_frame)
    #             pixel_values = pixel_values.to(torch.bfloat16).cuda()
    #             video_prefix = "".join([f"Frame{i+1}: <image>\n" for i in range(len(num_patches_list))])
    #             question = video_prefix + contexts
    #             response, history = self.model.chat(self.tokenizer, pixel_values, question, gen_kwargs, num_patches_list=num_patches_list, history=None, return_history=True)
    #         res.append(response)
    #         pbar.update(1)
    #     pbar.close()
    #     return res
    def tok_encode(self, string: str, left_truncate_len=None, add_special_tokens=None) -> List[int]:
        """ """
        add_special_tokens = False if add_special_tokens is None else add_special_tokens
        encoding = self.tokenizer.encode(string, add_special_tokens=add_special_tokens)
        # left-truncate the encoded context to be at most `left_truncate_len` tokens long
        if left_truncate_len:
            encoding = encoding[-left_truncate_len:]
        return encoding
    
    def post_processing(self, response):
        response = response.replace("\n", "").replace("不是", "No").replace("是", "Yes").replace("否", "No")
        response = response.lower().replace("true", "yes").replace("false", "no")
        pattern = re.compile(r"[\u4e00-\u9fa5]")
        response = re.sub(pattern, "", response)
        return response
    
    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            # the negative sign on len(toks) sorts descending - this has a few advantages:
            # - time estimates will always be over not underestimates, which is more useful for planning
            # - to know the size of a batch when going through the list, you know the first one is always the batch
            #   padded context length. this is useful to simplify the batching logic and more importantly to make
            #   automatic adaptive batches much much easier to implement
            # - any OOMs will happen right away rather than near the end
            toks = self.tok_encode(x[0])
            return -len(toks), x[0]

        # we group requests by their generation_kwargs,
        # so that we don't try to execute e.g. greedy sampling and temp=0.8 sampling
        # in the same batch.
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        num_iters = len(requests) // self.batch_size if len(requests) % self.batch_size == 0 else len(requests) // self.batch_size + 1
        pbar = tqdm(total=num_iters, disable=(self.rank != 0), desc="Model Responding")
        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            # print("contexts:", contexts)
            # print("all_gen_kwargs:", all_gen_kwargs)
            # print("doc_id:", doc_id)
            # print("task:", task)
            # print("split:", split)
            # print("doc_to_visual:", doc_to_visual)
            task = task[0]
            split = split[0]
            batched_visuals = [doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id]  # [B, N]
            # print("batched_visuals len:", len(batched_visuals))
            # print("batched_visuals[0] len:", len(batched_visuals[0]))
            # print("batched_visuals:", batched_visuals)
            
            # flattened_visuals = self.flatten(batched_visuals)
            try:
                # pixel_values = load_image_pil(flattened_visuals).cuda().to(torch.bfloat16)
                pixel_values, num_patches_list = load_image_batched(batched_visuals)
                pixel_values = pixel_values.cuda().to(torch.bfloat16)
            except IndexError:
                pixel_values = None
            gen_kwargs = all_gen_kwargs[0]

            if "max_new_tokens" not in gen_kwargs:
                gen_kwargs["max_new_tokens"] = 1024
            if "temperature" not in gen_kwargs:
                gen_kwargs["temperature"] = 0
            if "top_p" not in gen_kwargs:
                gen_kwargs["top_p"] = None
            if "num_beams" not in gen_kwargs:
                gen_kwargs["num_beams"] = 1

            generation_config = dict(
                do_sample=False,
                top_k=1,
                top_p=gen_kwargs["top_p"],
                num_beams=gen_kwargs["num_beams"],
                max_new_tokens=gen_kwargs["max_new_tokens"],
                eos_token_id=self.tokenizer.eos_token_id,
            )
            
            
            # print("contexts before replace:", contexts)
            # new_contexts = []
            # for context in contexts:
            #     # context = context.replace("<image 1>", "<image>")
            #     # replace_pattern = re.compile(r"<image\s*\d+>")
            #     # context = re.sub(replace_pattern, "<image>", context)
            #     context = re.sub(r"<image \d+>", "<image>", context)
            #     new_contexts.append(context)
                
            
            # question = contexts[0]
            questions = contexts
            # print("questions after replace:", questions)
            # response = self.model.chat(tokenizer=self.tokenizer, pixel_values=pixel_values, question=question, generation_config=generation_config)
            response = self.model.batch_chat(tokenizer=self.tokenizer, pixel_values=pixel_values, questions=questions, generation_config=generation_config,
                                             num_patches_list=num_patches_list)
            print("batched response before postprocessing:", response)
            # exit()
            # TODO(choiszt) try batch_chat for multiple inputs
            
            for ans, context in zip(response, questions):
                # print("context:", context)
                # print("ans before postprocessing:", ans)
                ans = self.post_processing(ans)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), response)
                # print("ans after postprocessing:", ans)
                res.append(ans)
            
            # response = self.post_processing(response)
            # print("response:", response)
            # res.append(response)
            # self.cache_hook.add_partial("generate_until", (questions, gen_kwargs), response)
            pbar.update(1)
        res = re_ords.get_original(res)
        return res
                

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        assert False, "Not implemented yet."

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation for InternVL3")
