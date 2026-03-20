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
                                            load_image,
                                            load_image_pil)
from ..model_utils.internvl.utils import mpo_prompt_with_final_answer, mpo_prompt_without_final_answer, parse_bbox_internvl
from lmms_eval.models.simple.internvl3 import InternVL3 as InternVL3_Simple
from lmms_eval.api.registry import register_model
from typing import List, Optional, Tuple, Union
from lmms_eval.api.instance import Instance
from lmms_eval import utils
from tqdm import tqdm
from lmms_eval.protocol import ChatMessages


@register_model("internvl3_5_chat")
class InternVL3_5(InternVL3_Simple):
    is_simple = False
    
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
            task = task[0]
            split = split[0]
            batched_visuals = [doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id]  # [B, N]
            flattened_visuals = self.flatten(batched_visuals)
            try:
                pixel_values = load_image_pil(flattened_visuals).cuda().to(torch.bfloat16)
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
            question = contexts[0]
            response = self.model.batch_chat(tokenizer=self.tokenizer, pixel_values=pixel_values, question=question, generation_config=generation_config)
            # TODO(choiszt) try batch_chat for multiple inputs
            # response = self.post_processing(response)
            res.append(response)
            self.cache_hook.add_partial("generate_until", (question, gen_kwargs), response)
            pbar.update(1)
        res = re_ords.get_original(res)
        return res
                
            # batched_messages = [chat_message.to_hf_messages(video_kwargs=video_kwargs) for chat_message in chat_messages]
            # texts = self.processor.apply_chat_template(batched_messages, tokenize=False, add_generation_prompt=True)
            # image_inputs, video_inputs = process_vision_info(batched_messages)