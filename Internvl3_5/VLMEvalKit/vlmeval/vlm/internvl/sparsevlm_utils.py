# Modified by FastMMoE Team

import torch
import torch.nn as nn
import math
import einops as ein
import torch.nn.functional as F

# layer_dict = {2:0,6:1,15:2}     # 
# layer_dict = {2:0,6:1,9:2} 
# layer_dict = {2:0,4:1,6:2} 
layer_dict = {5:0,8:1,12:2} 

sparse_token_list_192 = [896,512,384]       # 2*576  4*300 10*200  16*110
# sparse_token_list_192 = [400,300,200]       # 2*576  4*300 10*200  16*110
sparse_token_list_128 = [303,110,36]
sparse_token_list_64 = [66,30,17]

ratio_token_list_05 = []      

sparse_token_dict = {
    192: sparse_token_list_192,
    128: sparse_token_list_128,
    64 : sparse_token_list_64
}

sparse_token_ratio_dict = {
    "0.25": 0.63,
    "0.5": 0.79,
    "0.75": 0.91
}


class PredictorLG(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, embed_dim=384):
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU()
        )

        self.out_conv = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, 2),
            nn.LogSoftmax(dim=-1)
        )

    def forward(self, x, policy):
        x = self.in_conv(x)
        B, N, C = x.size()
        local_x = x[:,:, :C//2]
        global_x = (x[:,:, C//2:] * policy).sum(dim=1, keepdim=True) / torch.sum(policy, dim=1, keepdim=True)
        x = torch.cat([local_x, global_x.expand(B, N, C//2)], dim=-1)
        # x = self.out_conv(x)
        
        # return x
        return self.out_conv(x)
    
def  batch_index_select(x, idx):

    if len(x.size()) == 4:
        B, H, N, C = x.size()
        N_new = idx.size(1)
        offset = torch.arange(B, dtype=torch.long, device=x.device).view(B, 1) * N
        idx = idx + offset
        out = x.reshape(B*N, H, C)[idx.reshape(-1)].reshape(B, H, N_new, C)
        return out
    elif len(x.size()) == 3:
        # in this condition
        B, N, C = x.size()
        N_new = idx.size(1)
        offset = torch.arange(B, dtype=torch.long, device=x.device).view(B, 1) * N
        idx = idx + offset
        out = x.reshape(B*N, C)[idx.reshape(-1)].reshape(B, N_new, C)
        return out
    elif len(x.size()) == 2:
        B, N = x.size()
        N_new = idx.size(1)
        offset = torch.arange(B, dtype=torch.long, device=x.device).view(B, 1) * N
        idx = idx + offset
        out = x.reshape(B*N)[idx.reshape(-1)].reshape(B, N_new)
        return out
    else:
        raise NotImplementedError

def quick_batch_index_select(x, idx):

    B, N, C = x.size()
    N_new = idx.size(1)
    offset = torch.arange(B, dtype=torch.long, device=x.device).view(B, 1) * N
    idx = idx + offset
    out = x.reshape(B*N, C)[idx.reshape(-1)].reshape(B, N_new, C)
    
    return out

def softmax_with_policy_for_training(self, query_states, key_states, value_states, attention_mask, query_length, policy, eps=1e-6):    # attn : [2, 687, 32, 32] policy : [2, 687, 1]
    if attention_mask is not None:
        B, N = attention_mask.size()
        attn_bias = torch.zeros(N, N, dtype=query_states.dtype)
        temp_mask = torch.ones(N, N, dtype=torch.bool).tril(diagonal=0)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_bias.to(query_states.dtype)
    attn = (query_states @ key_states.transpose(-2, -1))        # [2, 32, 687, 687]
    attn += attn_bias.to(device=query_states.device)
    B, N, _ = policy.size()
    B, H, N, N = attn.size()
    attn_policy = policy.reshape(B, 1, 1, N)  # * policy.reshape(B, 1, N, 1)    [2, 1, 1, 687]
    eye = torch.eye(N, dtype=attn_policy.dtype, device=attn_policy.device).view(1, 1, N, N) # [1, 1, 687, 687]
    attn_policy = attn_policy + (1.0 - attn_policy) * eye   # [2, 1, 687, 687]
    max_att = torch.max(attn, dim=-1, keepdim=True)[0]  # [2, 32, 687, 1]
    attn = attn - max_att   # 
    # attn = attn.exp_() * attn_policy
    # return attn / attn.sum(dim=-1, keepdim=True)

    # for stable training
    attn = attn.to(torch.float32).exp_() * attn_policy.to(torch.float32)  # [2, 32, 687, 687]
    attn = (attn + eps/N) / (attn.sum(dim=-1, keepdim=True) + eps)      # [2, 32, 687, 687]
    return attn.type_as(max_att)


def softmax_with_policy(attn, policy, eps=1e-6):    # attn : [2, 687, 32, 32] policy : [2, 687, 1]
    B, N, _ = policy.size()
    B, H, T, N = attn.size()
    if T == 1:
        # attn_policy = policy.reshape(B, 1, 1, N)
        # max_att = torch.max(attn, dim=-1, keepdim=True)[0]  # [2, 32, 687, 1]
        # attn = attn - max_att
        # attn = attn.to(torch.float32).exp_() * attn_policy.to(torch.float32)  # [2, 32, 687, 687]
        # attn = (attn + eps/N) / (attn.sum(dim=-1, keepdim=True) + eps)      # [2, 32, 687, 687]
        policy_bias = torch.zeros(B, 1, N, 1, dtype=policy.dtype).to(device=policy.device)
        policy_bias.masked_fill_(policy.logical_not(), float("-inf"))
        policy_bias = policy_bias.permute(0, 1, 3, 2).to(policy.dtype)
        attn += policy_bias.to(device=attn.device)
        attn = torch.softmax(attn, dim=-1)
        return attn
    else:
        # attn_policy = policy.reshape(B, 1, 1, N)  # * policy.reshape(B, 1, N, 1)    [2, 1, 1, 687]
        # eye = torch.eye(N, dtype=attn_policy.dtype, device=attn_policy.device).view(1, 1, N, N) # [1, 1, 687, 687]
        # attn_policy = attn_policy + (1.0 - attn_policy) * eye   # [2, 1, 687, 687]
        # max_att = torch.max(attn, dim=-1, keepdim=True)[0]  # [2, 32, 687, 1]
        # attn = attn - max_att   # 
        # # attn = attn.exp_() * attn_policy
        # # return attn / attn.sum(dim=-1, keepdim=True)

        # # for stable training
        # attn = attn.to(torch.float32).exp_() * attn_policy.to(torch.float32)  # [2, 32, 687, 687]
        # attn = (attn + eps/N) / (attn.sum(dim=-1, keepdim=True) + eps)      # [2, 32, 687, 687]
        attn_policy = policy.reshape(B, 1, 1, N)  # * policy.reshape(B, 1, N, 1)    [2, 1, 1, 687]
        eye = torch.eye(N, dtype=attn_policy.dtype, device=attn_policy.device).view(1, 1, N, N) # [1, 1, 687, 687]
        attn_policy = attn_policy + (1.0 - attn_policy) * eye   # [2, 1, 687, 687]
        policy_bias = torch.zeros(B, 1, N, N, dtype=attn_policy.dtype).to(device=attn_policy.device)
        policy_bias.masked_fill_(attn_policy.logical_not(), float("-inf"))
        policy_bias.to(attn_policy.dtype)
        attn += policy_bias
        attn = torch.softmax(attn, dim=-1)
        return attn


def scaled_dot_product_attention_with_policy(query, key, value, policy, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None): 
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    if is_causal:
        assert attn_mask is None
        attn_bias = torch.zeros(L, S, dtype=query.dtype)
        temp_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_bias.to(query.dtype)

    if attn_mask is not None:
        attn_bias = torch.zeros(attn_mask.shape, dtype=query.dtype).to(device=query.device)
        if attn_mask.dtype == torch.bool:
            attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
        else:
            attn_bias += attn_mask
    attn_weight = query @ key.transpose(-2, -1) * scale_factor
    attn_weight += attn_bias.to(device=query.device)
    attn_weight = softmax_with_policy(attn_weight, policy)
    attn_logits = attn_weight.clone().detach()

    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return attn_weight @ value, attn_logits


def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None) -> torch.Tensor:
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    attn_bias = torch.zeros(L, S, dtype=query.dtype)
    if is_causal:
        assert attn_mask is None
        temp_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_bias.to(query.dtype)

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
        else:
            attn_bias += attn_mask
    attn_weight = query @ key.transpose(-2, -1) * scale_factor
    attn_weight += attn_bias.to(query.device)
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_logits = attn_weight

    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return attn_weight @ value, attn_logits

def scaled_dot_product_attention_only_logits(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None) -> torch.Tensor:
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    attn_bias = torch.zeros(L, S, dtype=query.dtype)
    if is_causal:
        assert attn_mask is None
        temp_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_bias.to(query.dtype)

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
        else:
            attn_bias += attn_mask
    attn_weight = query @ key.transpose(-2, -1)
    attn_logits = attn_weight

    return attn_logits

def sparse_scaled_dot_product_attention(query, key, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None) -> torch.Tensor:
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    attn_bias = torch.zeros(L, S, dtype=query.dtype)
    if is_causal:
        assert attn_mask is None
        temp_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_bias.to(query.dtype)

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
        else:
            attn_bias += attn_mask
    attn_weight = query @ key.transpose(-2, -1)
    attn_weight += attn_bias.to(query.device)
    attn_logits = attn_weight

    return attn_logits

def index_points(points, idx):
    """Sample features following the index.
    Returns:
        new_points:, indexed points data, [B, S, C]

    Args:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def cluster_and_merge(x, cluster_num):
    
    B, N, C = x.shape

    # x1 = ein.rearrange(x, "b l r -> b l () r")
    # x2 = ein.rearrange(x, "b l r -> b () l r")
    
    if x.dtype == torch.bfloat16:
        x_compute = x.float()
    else:
        x_compute = x
    # distance = (x1 - x2).norm(dim=-1, p=2)
    # dist_matrix = distance / (C ** 0.5)   
    dist_matrix = torch.cdist(x_compute, x_compute, p=2) / (C ** 0.5)     
    # get local density
    dist_nearest, index_nearest = torch.topk(dist_matrix, k=cluster_num, dim=-1, largest=False)
    density = (-(dist_nearest ** 2).mean(dim=-1)).exp()
    # add a little noise to ensure no tokens have the same density.
    density = density + torch.rand(
        density.shape, device=density.device, dtype=density.dtype) * 1e-6

    # get distance indicator
    mask = density[:, None, :] > density[:, :, None]
    mask = mask.type(x.dtype)
    dist_max = dist_matrix.flatten(1).max(dim=-1)[0][:, None, None]
    dist, index_parent = (dist_matrix * mask + dist_max * (1 - mask)).min(dim=-1)

    # select clustering center according to score
    score = dist * density
    _, index_down = torch.topk(score, k=cluster_num, dim=-1)        

    # assign tokens to the nearest center
    dist_matrix = index_points(dist_matrix, index_down)     

    idx_cluster = dist_matrix.argmin(dim=1)    

    # make sure cluster center merge to itself 
    idx_batch = torch.arange(B, device=x.device)[:, None].expand(B, cluster_num)
    idx_tmp = torch.arange(cluster_num, device=x.device)[None, :].expand(B, cluster_num)
    idx_cluster[idx_batch.reshape(-1), index_down.reshape(-1)] = idx_tmp.reshape(-1)

    # merge tokens

    B, N, C = x.shape
    device = dist_matrix.device
    idx_token = torch.arange(N)[None, :].repeat(B, 1).to(device)
    agg_weight = x.new_ones(B, N, 1)
    
    token_weight = x.new_ones(B, N, 1)
    # self_attn_weights = self_attn_weights.mean(1)
    # token_weight = self_attn_weights.sum(dim=1).exp().unsqueeze(2) 
    # B_weight,N_weigh,C_weight = token_weight.shape
    # token_weight = token_weight.reshape(B_weight*N_weigh, C_weight)[sparse_token_idx.reshape(-1)].reshape(B, N, 1)
    
    idx_batch = torch.arange(B, device=x.device)[:, None]
    idx = idx_cluster + idx_batch * cluster_num     

    all_weight = token_weight.new_zeros(B * cluster_num, 1)
    all_weight.index_add_(dim=0, index=idx.reshape(B * N),      
                            source=token_weight.reshape(B * N, 1))      
    all_weight = all_weight + 1e-6
    norm_weight = token_weight / all_weight[idx]       

    # average token features
    x_merged = x.new_zeros(B * cluster_num, C)
    source = x * norm_weight
    x_merged.index_add_(dim=0, index=idx.reshape(B * N),        
                        source=source.reshape(B * N, C).type(x.dtype))
    x_merged = x_merged.reshape(B, cluster_num, C)
    
    return x_merged


# def attn_postprocess_topk(self_attn_weights, v_token_start, v_token_num, text_token_start, t_token_idx, layer_idx,retained_tokens):
#     '''
#     self_attn_weights: [B, H, L, L]
#     '''
#     self_attn_weights = self_attn_weights.mean(1) # B, L[Q], L[K]
#     # print("before add text_token_start:", t_token_idx)
#     t_token_idx = t_token_idx[1] + text_token_start
#     # print("after add text_token_start:", t_token_idx)
    
#     # print("attn shape:", self_attn_weights.shape)
#     relation_vis_text = self_attn_weights[:, t_token_idx , v_token_start: v_token_start+v_token_num] # B, L2, L1
#     # print("relation_vis_text shape:", relation_vis_text.shape)

#     relation_vis_text = relation_vis_text.mean(1) # B, L1

#     relation_vis = relation_vis_text
#     s_flag = True       # s_flag controls whether token merge is needed.

#     sparse_token_list = sparse_token_dict[retained_tokens]

#     if v_token_num != 0:
#         mask = torch.zeros_like(relation_vis, dtype=bool)
#         _, indices = torch.topk(relation_vis, min(sparse_token_list[layer_dict[layer_idx]], v_token_num - 1), dim=1)
#         mask[0][indices] = 1
#     else:
#         mask = torch.ones_like(relation_vis_text, dtype=bool)
#         s_flag = False
#     return mask, s_flag, relation_vis_text

def update_mask_efficient(mask, keep_indices, cluster_num, last_sep_idx):
    B = mask.shape[0]
    device = mask.device
    
    new_mask = torch.cat([
        mask[:, keep_indices[:last_sep_idx]],
        torch.ones(B, cluster_num, dtype=mask.dtype, device=device),
        mask[:, keep_indices[last_sep_idx:]]
    ], dim=1)
    
    return new_mask


def attn_postprocess_topk(self_attn_weights, t_token_idx, images_seq_mask_without_separator, layer_idx, retained_ratio):
    '''
    self_attn_weights: [B, H, L, L]
    '''
    self_attn_weights = self_attn_weights.mean(1) # B, L[Q], L[K]
    
    # print("attn shape:", self_attn_weights.shape)
    # print("t_token_idx shape:", t_token_idx.shape)
    image_token_idx = torch.where(images_seq_mask_without_separator==True)[0]
    # seperator_token_idx = torch.where(seperator_token_masks==False)[0]
    # print("image_token_idx shape:", image_token_idx.shape)
    relation_vis_text = self_attn_weights[:, t_token_idx, ] 
    # print("relation_vis_text shape:", relation_vis_text.shape)
    relation_vis_text = relation_vis_text[:, :, image_token_idx]
    # print("relation_vis_text shape:", relation_vis_text.shape)
    relation_vis_text_score = relation_vis_text.clone().detach()

    relation_vis_text = relation_vis_text.mean(1) # B, L1

    relation_vis = relation_vis_text
    s_flag = True       # s_flag controls whether token merge is needed.

    # sparse_token_list = sparse_token_dict[retained_tokens]
    
    num_image_tokens = image_token_idx.shape[0]

    if relation_vis.shape[1] != 0:
        mask = torch.zeros_like(relation_vis, dtype=bool)
        # _, indices = torch.topk(relation_vis, min(sparse_token_list[layer_dict[layer_idx]], relation_vis.shape[1] - 1), dim=1)
        _, indices = torch.topk(relation_vis, min(int(num_image_tokens * sparse_token_ratio_dict[retained_ratio]), relation_vis.shape[1] - 1), dim=1)
        mask[0][indices] = 1
    else:
        mask = torch.ones_like(relation_vis_text, dtype=bool)
        s_flag = False
    return mask, s_flag, relation_vis_text, image_token_idx, relation_vis_text_score

