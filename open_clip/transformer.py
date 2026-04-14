from collections import OrderedDict
import math
from typing import Callable, Optional, Sequence, Tuple
from functools import partial

import cv2
import torch
from sklearn.cluster import DBSCAN
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import numpy as np

from .utils import to_2tuple
from .pos_embed import get_2d_sincos_pos_embed


class LayerNormFp32(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16 (by casting to float32 and back)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x = F.layer_norm(x.to(torch.float32), self.normalized_shape, self.weight, self.bias, self.eps)
        return x.to(orig_type)


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm (with cast back to input dtype)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.to(orig_type)


class QuickGELU(nn.Module):
    # NOTE This is slower than nn.GELU or nn.SiLU and uses more GPU memory
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class PatchDropout(nn.Module):
    """
    https://arxiv.org/abs/2212.00794
    """

    def __init__(self, prob, exclude_first_token=True):
        super().__init__()
        assert 0 <= prob < 1.
        self.prob = prob
        self.exclude_first_token = exclude_first_token  # exclude CLS token

    def forward(self, x):
        if not self.training or self.prob == 0.:
            return x

        if self.exclude_first_token:
            cls_tokens, x = x[:, :1], x[:, 1:]
        else:
            cls_tokens = torch.jit.annotate(torch.Tensor, x[:, :1])

        batch = x.size()[0]
        num_tokens = x.size()[1]

        batch_indices = torch.arange(batch)
        batch_indices = batch_indices[..., None]

        keep_prob = 1 - self.prob
        num_patches_keep = max(1, int(num_tokens * keep_prob))

        rand = torch.randn(batch, num_tokens)
        patch_indices_keep = rand.topk(num_patches_keep, dim=-1).indices

        x = x[batch_indices, patch_indices_keep]

        if self.exclude_first_token:
            x = torch.cat((cls_tokens, x), dim=1)

        return x


class Attention(nn.Module):
    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=True,
            scaled_cosine=False,
            scale_heads=False,
            logit_scale_max=math.log(1. / 0.01),
            attn_drop=0.,
            proj_drop=0.
    ):
        super().__init__()
        self.scaled_cosine = scaled_cosine
        self.scale_heads = scale_heads
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.logit_scale_max = logit_scale_max

        # keeping in_proj in this form (instead of nn.Linear) to match weight scheme of original
        self.in_proj_weight = nn.Parameter(torch.randn((dim * 3, dim)) * self.scale)
        if qkv_bias:
            self.in_proj_bias = nn.Parameter(torch.zeros(dim * 3))
        else:
            self.in_proj_bias = None

        if self.scaled_cosine:
            self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))))
        else:
            self.logit_scale = None
        self.attn_drop = nn.Dropout(attn_drop)
        if self.scale_heads:
            self.head_scale = nn.Parameter(torch.ones((num_heads, 1, 1)))
        else:
            self.head_scale = None
        self.out_proj = nn.Linear(dim, dim)
        self.out_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_mask: Optional[torch.Tensor] = None):
        L, N, C = x.shape
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        q = q.contiguous().view(L, N * self.num_heads, -1).transpose(0, 1)
        k = k.contiguous().view(L, N * self.num_heads, -1).transpose(0, 1)
        v = v.contiguous().view(L, N * self.num_heads, -1).transpose(0, 1)

        if self.logit_scale is not None:
            attn = torch.bmm(F.normalize(q, dim=-1), F.normalize(k, dim=-1).transpose(-1, -2))
            logit_scale = torch.clamp(self.logit_scale, max=self.logit_scale_max).exp()
            attn = attn.view(N, self.num_heads, L, L) * logit_scale
            attn = attn.view(-1, L, L)
        else:
            q = q * self.scale
            attn = torch.bmm(q, k.transpose(-1, -2))

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                new_attn_mask = torch.zeros_like(attn_mask, dtype=q.dtype)
                new_attn_mask.masked_fill_(attn_mask, float("-inf"))
                attn_mask = new_attn_mask
            attn += attn_mask

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = torch.bmm(attn, v)
        if self.head_scale is not None:
            x = x.view(N, self.num_heads, L, C) * self.head_scale
            x = x.view(-1, L, C)
        x = x.transpose(0, 1).reshape(L, N, C)
        x = self.out_proj(x)
        x = self.out_drop(x)
        return x


class AttentionalPooler(nn.Module):
    def __init__(
            self,
            d_model: int,
            context_dim: int,
            n_head: int = 8,
            n_queries: int = 256,
            norm_layer: Callable = LayerNorm
    ):
        super().__init__()
        self.query = nn.Parameter(torch.randn(n_queries, d_model))
        self.attn = nn.MultiheadAttention(d_model, n_head, kdim=context_dim, vdim=context_dim)
        self.ln_q = norm_layer(d_model)
        self.ln_k = norm_layer(context_dim)

    def forward(self, x: torch.Tensor):
        x = self.ln_k(x).permute(1, 0, 2)  # NLD -> LND
        N = x.shape[1]
        q = self.ln_q(self.query)
        out = self.attn(q.unsqueeze(1).expand(-1, N, -1), x, x, need_weights=False)[0]
        return out.permute(1, 0, 2)  # LND -> NLD


class ResidualAttentionBlock(nn.Module):
    def __init__(
            self,
            d_model: int,
            n_head: int,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            is_cross_attention: bool = False,
    ):
        super().__init__()

        self.ln_1 = norm_layer(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ls_1 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()
        if is_cross_attention:
            self.ln_1_kv = norm_layer(d_model)

        self.ln_2 = norm_layer(d_model)
        mlp_width = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, mlp_width)),
            ("gelu", act_layer()),
            ("c_proj", nn.Linear(mlp_width, d_model))
        ]))
        self.ls_2 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()

    def attention(
            self,
            q_x: torch.Tensor,
            k_x: Optional[torch.Tensor] = None,
            v_x: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
    ):
        k_x = k_x if k_x is not None else q_x
        v_x = v_x if v_x is not None else q_x

        if attn_mask is not None and attn_mask.dtype != torch.bool:
            attn_mask = attn_mask.to(q_x.dtype) if attn_mask is not None else None
        return self.attn(
            q_x, k_x, v_x, need_weights=False, attn_mask=attn_mask
        )[0]

    def forward(
            self,
            q_x: torch.Tensor,
            k_x: Optional[torch.Tensor] = None,
            v_x: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
    ):
        k_x = self.ln_1_kv(k_x) if hasattr(self, "ln_1_kv") and k_x is not None else None
        v_x = self.ln_1_kv(v_x) if hasattr(self, "ln_1_kv") and v_x is not None else None

        x = q_x + self.ls_1(self.attention(q_x=self.ln_1(q_x), k_x=k_x, v_x=v_x, attn_mask=attn_mask))
        x = x + self.ls_2(self.mlp(self.ln_2(x)))
        return x


class CustomResidualAttentionBlock(nn.Module):
    def __init__(
            self,
            d_model: int,
            n_head: int,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            scale_cosine_attn: bool = False,
            scale_heads: bool = False,
            scale_attn: bool = False,
            scale_fc: bool = False,
    ):
        super().__init__()

        self.ln_1 = norm_layer(d_model)
        self.attn = Attention(
            d_model, n_head,
            scaled_cosine=scale_cosine_attn,
            scale_heads=scale_heads,
        )
        self.ln_attn = norm_layer(d_model) if scale_attn else nn.Identity()
        self.ls_1 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()

        self.ln_2 = norm_layer(d_model)
        mlp_width = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, mlp_width)),
            ("gelu", act_layer()),
            ('ln', norm_layer(mlp_width) if scale_fc else nn.Identity()),
            ("c_proj", nn.Linear(mlp_width, d_model))
        ]))
        self.ls_2 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        x = x + self.ls_1(self.ln_attn(self.attn(self.ln_1(x), attn_mask=attn_mask)))
        x = x + self.ls_2(self.mlp(self.ln_2(x)))
        return x


def _expand_token(token, batch_size: int):
    return token.view(1, 1, -1).expand(batch_size, -1, -1)


class Transformer(nn.Module):
    def __init__(
            self,
            width: int,
            layers: int,
            heads: int,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
    ):
        super().__init__()
        self.width = width
        self.layers = layers
        self.grad_checkpointing = False

        self.resblocks = nn.ModuleList([
            ResidualAttentionBlock(
                width, heads, mlp_ratio, ls_init_value=ls_init_value, act_layer=act_layer, norm_layer=norm_layer)
            for _ in range(layers)
        ])

    def get_cast_dtype(self) -> torch.dtype:
        if hasattr(self.resblocks[0].mlp.c_fc, 'int8_original_dtype'):
            return self.resblocks[0].mlp.c_fc.int8_original_dtype
        return self.resblocks[0].mlp.c_fc.weight.dtype

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        for r in self.resblocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                # TODO: handle kwargs https://github.com/pytorch/pytorch/issues/79887#issuecomment-1161758372
                x = checkpoint(r, x, None, None, attn_mask)
            else:
                x = r(x, attn_mask=attn_mask)
        return x


class VisionTransformer(nn.Module):
    output_tokens: torch.jit.Final[bool]

    def __init__(
            self,
            image_size: int,
            patch_size: int,
            width: int,
            layers: int,
            heads: int,
            mlp_ratio: float,
            ls_init_value: float = None,
            attentional_pool: bool = False,
            attn_pooler_queries: int = 256,
            attn_pooler_heads: int = 8,
            output_dim: int = 512,
            patch_dropout: float = 0.,
            no_ln_pre: bool = False,
            pos_embed_type: str = 'learnable',
            pool_type: str = 'tok',
            final_ln_after_pool: bool = False,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            output_tokens: bool = False,
            mca_mode: str = 'corrclip',
    ):
        super().__init__()
        assert pool_type in ('tok', 'avg', 'none')
        self.output_tokens = output_tokens
        self.mca_mode = mca_mode
        image_height, image_width = self.image_size = to_2tuple(image_size)
        patch_height, patch_width = self.patch_size = to_2tuple(patch_size)
        self.grid_size = (image_height // patch_height, image_width // patch_width)
        self.final_ln_after_pool = final_ln_after_pool  # currently ignored w/ attn pool enabled
        self.output_dim = output_dim

        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)

        # class embeddings and positional embeddings
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        if pos_embed_type == 'learnable':
            self.positional_embedding = nn.Parameter(
                scale * torch.randn(self.grid_size[0] * self.grid_size[1] + 1, width))
        elif pos_embed_type == 'sin_cos_2d':
            # fixed sin-cos embedding
            assert self.grid_size[0] == self.grid_size[1], \
                'currently sin cos 2d pos embedding only supports square input'
            self.positional_embedding = nn.Parameter(
                torch.zeros(self.grid_size[0] * self.grid_size[1] + 1, width), requires_grad=False)
            pos_embed_type = get_2d_sincos_pos_embed(width, self.grid_size[0], cls_token=True)
            self.positional_embedding.data.copy_(torch.from_numpy(pos_embed_type).float())
        else:
            raise ValueError

        # setting a patch_dropout of 0. would mean it is disabled and this function would be the identity fn
        self.patch_dropout = PatchDropout(patch_dropout) if patch_dropout > 0. else nn.Identity()

        self.ln_pre = nn.Identity() if no_ln_pre else norm_layer(width)
        self.transformer = Transformer(
            width,
            layers,
            heads,
            mlp_ratio,
            ls_init_value=ls_init_value,
            act_layer=act_layer,
            norm_layer=norm_layer,
        )

        if attentional_pool:
            if isinstance(attentional_pool, str):
                self.attn_pool_type = attentional_pool
                self.pool_type = 'none'
                if attentional_pool in ('parallel', 'cascade'):
                    self.attn_pool = AttentionalPooler(
                        output_dim,
                        width,
                        n_head=attn_pooler_heads,
                        n_queries=attn_pooler_queries,
                    )
                    self.attn_pool_contrastive = AttentionalPooler(
                        output_dim,
                        width,
                        n_head=attn_pooler_heads,
                        n_queries=1,
                    )
                else:
                    assert False
            else:
                self.attn_pool_type = ''
                self.pool_type = pool_type
                self.attn_pool = AttentionalPooler(
                    output_dim,
                    width,
                    n_head=attn_pooler_heads,
                    n_queries=attn_pooler_queries,
                )
                self.attn_pool_contrastive = None
            pool_dim = output_dim
        else:
            self.attn_pool = None
            pool_dim = width
            self.pool_type = pool_type

        self.ln_post = norm_layer(pool_dim)
        self.proj = nn.Parameter(scale * torch.randn(pool_dim, output_dim))
        self.capture_debug = False
        self.last_debug = None
        self.sc_beta = 0.4
        self.sc_pre_adjust_idx = 8
        self.sc_post_adjust_idx = 3
        self.sc_multi_start_idx = 3
        self.sc_multi_end_idx = 10
        self.sc_res_cls = 0.3

        self.init_parameters()

    def lock(self, unlocked_groups=0, freeze_bn_stats=False):
        for param in self.parameters():
            param.requires_grad = False

        if unlocked_groups != 0:
            groups = [
                [
                    self.conv1,
                    self.class_embedding,
                    self.positional_embedding,
                    self.ln_pre,
                ],
                *self.transformer.resblocks[:-1],
                [
                    self.transformer.resblocks[-1],
                    self.ln_post,
                ],
                self.proj,
            ]

            def _unlock(x):
                if isinstance(x, Sequence):
                    for g in x:
                        _unlock(g)
                else:
                    if isinstance(x, torch.nn.Parameter):
                        x.requires_grad = True
                    else:
                        for p in x.parameters():
                            p.requires_grad = True

            _unlock(groups[-unlocked_groups:])

    def init_parameters(self):
        # FIXME OpenAI CLIP did not define an init for the VisualTransformer
        # TODO experiment if default PyTorch init, below, or alternate init is best.

        # nn.init.normal_(self.class_embedding, std=self.scale)
        # nn.init.normal_(self.positional_embedding, std=self.scale)
        #
        # proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        # attn_std = self.transformer.width ** -0.5
        # fc_std = (2 * self.transformer.width) ** -0.5
        # for block in self.transformer.resblocks:
        #     nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
        #     nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
        #     nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
        #     nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)
        #
        # if self.text_projection is not None:
        #     nn.init.normal_(self.text_projection, std=self.scale)
        pass

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.transformer.grad_checkpointing = enable

    def _global_pool(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.pool_type == 'avg':
            pooled, tokens = x[:, 1:].mean(dim=1), x[:, 1:]
        elif self.pool_type == 'tok':
            pooled, tokens = x[:, 0], x[:, 1:]
        else:
            pooled = tokens = x

        return pooled, tokens

    def _forward_baseline_tokens(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        x = self.transformer(x, attn_mask=attn_mask)
        x = x.permute(1, 0, 2)  # LND -> NLD
        _, tokens = self._global_pool(x)
        tokens = self.ln_post(tokens)
        tokens = tokens @ self.proj
        return tokens

    def _build_locality_attn_bias(
            self,
            token_size,
            device,
            dtype,
            sigma: float = 1.5,
            strength: float = 1.35,
    ):
        h, w = token_size
        num_tokens = h * w
        coords_y, coords_x = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing='ij',
        )
        coords = torch.stack([coords_y.reshape(-1), coords_x.reshape(-1)], dim=-1)
        dist2 = torch.cdist(coords, coords, p=2.0).pow(2)
        patch_bias = -(dist2 / max(2.0 * sigma * sigma, 1e-6)) * strength
        attn_bias = torch.zeros((num_tokens + 1, num_tokens + 1), device=device, dtype=torch.float32)
        attn_bias[1:, 1:] = patch_bias
        return attn_bias.to(dtype=dtype)

    def _resize_patch_tokens(self, tokens: torch.Tensor, src_token_size, dst_feat_shape):
        if src_token_size == dst_feat_shape:
            return tokens
        bsz, num_tokens, channels = tokens.shape
        src_h, src_w = src_token_size
        dst_h, dst_w = dst_feat_shape
        x = tokens.transpose(1, 2).reshape(bsz, channels, src_h, src_w)
        x = F.interpolate(x, size=dst_feat_shape, mode='bilinear', align_corners=False)
        return x.flatten(2).transpose(1, 2)

    def _scclip_lof_outlier_indices(
            self,
            patch_tokens: torch.Tensor,
            n_neighbors: int = 30,
            contamination: float = 0.05,
    ) -> torch.Tensor:
        num_tokens = patch_tokens.shape[0]
        if num_tokens <= 4:
            return torch.empty(0, device=patch_tokens.device, dtype=torch.long)

        k = min(max(2, n_neighbors + 1), num_tokens)
        distances = torch.cdist(patch_tokens.float(), patch_tokens.float(), p=2.0).pow(2)
        knn_distances, knn_indices = torch.topk(distances, k=k, largest=False)
        knn_distances = knn_distances[:, 1:]
        knn_indices = knn_indices[:, 1:]
        if knn_distances.numel() == 0:
            return torch.empty(0, device=patch_tokens.device, dtype=torch.long)

        k_eff = knn_distances.shape[1]
        k_distances = knn_distances[:, -1:].expand_as(knn_distances)
        reach_distances = torch.maximum(knn_distances, k_distances)
        lrd = k_eff / reach_distances.mean(dim=1).clamp_min(1e-6)
        lof_scores = (lrd[knn_indices] / lrd.unsqueeze(1)).mean(dim=1)
        threshold = torch.quantile(lof_scores.to(torch.float32), 1 - contamination)
        return torch.nonzero(lof_scores > threshold, as_tuple=False).flatten()

    def _scclip_mean_interpolate_tokens(
            self,
            patch_tokens: torch.Tensor,
            outlier_indices: torch.Tensor,
            token_size,
    ) -> torch.Tensor:
        if outlier_indices.numel() == 0:
            return patch_tokens

        h, w = token_size
        channels = patch_tokens.shape[-1]
        feature_map = patch_tokens.transpose(0, 1).reshape(1, channels, h, w)
        device = feature_map.device
        dtype = feature_map.dtype

        kernel = torch.ones(channels, 1, 3, 3, device=device, dtype=dtype)
        kernel[:, 0, 1, 1] = 0
        mask = torch.ones((h, w), device=device, dtype=dtype)
        coords = torch.stack([outlier_indices // w, outlier_indices % w], dim=1)
        mask[coords[:, 0], coords[:, 1]] = 0
        mask = mask.unsqueeze(0).unsqueeze(0)

        masked_feature_map = feature_map * mask
        padded_feature_map = F.pad(masked_feature_map, (1, 1, 1, 1), mode='constant', value=0)
        padded_mask = F.pad(mask, (1, 1, 1, 1), mode='constant', value=0)
        neighbor_sum = F.conv2d(padded_feature_map, kernel, groups=channels)
        valid_neighbors = F.conv2d(padded_mask, kernel[:, :1, :, :], groups=1)
        valid_neighbor_mask = (valid_neighbors > 0).to(dtype)
        safe_valid_neighbors = valid_neighbors.clone()
        safe_valid_neighbors[safe_valid_neighbors == 0] = 1
        mean_neighbors = neighbor_sum / safe_valid_neighbors

        top_indices_mask = torch.zeros((h, w), device=device, dtype=dtype)
        top_indices_mask[coords[:, 0], coords[:, 1]] = 1
        top_indices_mask = top_indices_mask.unsqueeze(0).unsqueeze(0)
        update_mask = top_indices_mask * valid_neighbor_mask
        feature_map = feature_map * (1 - update_mask) + mean_neighbors * update_mask
        return feature_map.reshape(channels, h * w).transpose(0, 1)

    def _scclip_adaptively_aggregate(
            self,
            patch_tokens: torch.Tensor,
            correlations: torch.Tensor,
    ) -> torch.Tensor:
        corr_sum = correlations.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        corr_normalized = correlations / corr_sum
        patch_tokens_batched = patch_tokens.permute(1, 0, 2)
        aggregated = torch.bmm(corr_normalized, patch_tokens_batched)
        return aggregated.permute(1, 0, 2)

    def _scclip_custom_attn(
            self,
            attn_layer: nn.MultiheadAttention,
            x: torch.Tensor,
            mid_simi: torch.Tensor,
    ) -> torch.Tensor:
        num_heads = attn_layer.num_heads
        token_count, batch_size, embed_dim = x.size()
        head_dim = embed_dim // num_heads
        scale = head_dim ** -0.5

        q, k, v = F.linear(x, attn_layer.in_proj_weight, attn_layer.in_proj_bias).chunk(3, dim=-1)
        q = q.contiguous().view(token_count, batch_size * num_heads, head_dim).transpose(0, 1)
        k = k.contiguous().view(token_count, batch_size * num_heads, head_dim).transpose(0, 1)
        v = v.contiguous().view(token_count, batch_size * num_heads, head_dim).transpose(0, 1)

        sc_mid = (mid_simi - mid_simi.mean(dim=(-1, -2), keepdim=True)) * 3.0
        sc_mid = sc_mid.masked_fill(sc_mid < 0.0, float('-inf'))
        eye = torch.eye(token_count, device=x.device, dtype=torch.bool).unsqueeze(0)
        invalid_rows = torch.isinf(sc_mid).all(dim=-1, keepdim=True)
        sc_mid = torch.where(invalid_rows & eye, sc_mid.new_zeros(()), sc_mid)
        sc_mid = sc_mid.unsqueeze(1).repeat(1, num_heads, 1, 1).reshape(batch_size * num_heads, token_count, token_count)
        sim_weights = F.softmax(sc_mid, dim=-1)

        k_attn = torch.bmm(k, k.transpose(1, 2)) * scale
        attn_weights = 0.5 * (sim_weights + F.softmax(k_attn, dim=-1))
        attn_output = torch.bmm(attn_weights, v)
        attn_output = attn_output.transpose(0, 1).contiguous().view(token_count, batch_size, embed_dim)
        return attn_layer.out_proj(attn_output)

    def _build_scclip_guidance_tokens(
            self,
            x: torch.Tensor,
            token_size,
            target_feat_shape,
    ) -> torch.Tensor:
        num_blocks = len(self.transformer.resblocks)
        if num_blocks < 2:
            return self._resize_patch_tokens(self._forward_baseline_tokens(x), token_size, target_feat_shape)

        feats_list = []
        for blk in self.transformer.resblocks[:-1]:
            x = blk(x)
            feats_list.append(x)

        cls_token = x[:1].clone()
        patch_tokens = x[1:].clone()
        outlier_indices_per_batch = []
        repaired_patch_batches = []
        for batch_idx in range(patch_tokens.shape[1]):
            outlier_indices = self._scclip_lof_outlier_indices(
                patch_tokens[:, batch_idx, :],
                n_neighbors=30,
                contamination=0.05,
            )
            outlier_indices_per_batch.append(outlier_indices)
            repaired_patch_batches.append(
                self._scclip_mean_interpolate_tokens(
                    patch_tokens[:, batch_idx, :],
                    outlier_indices,
                    token_size,
                )
            )
        patch_tokens = torch.stack(repaired_patch_batches, dim=1)

        pre_idx = min(max(self.sc_pre_adjust_idx, 0), len(feats_list) - 1)
        pre_feats = feats_list[pre_idx][1:, ...].clone()
        repaired_pre_batches = []
        for batch_idx, outlier_indices in enumerate(outlier_indices_per_batch):
            repaired_pre_batches.append(
                self._scclip_mean_interpolate_tokens(
                    pre_feats[:, batch_idx, :],
                    outlier_indices,
                    token_size,
                )
            )
        pre_feats = torch.stack(repaired_pre_batches, dim=1)
        pre_feats = F.normalize(pre_feats, dim=-1)
        before_simi = torch.matmul(pre_feats.permute(1, 0, 2), pre_feats.permute(1, 2, 0))
        mid_simi = before_simi.clone()
        before_simi = before_simi.masked_fill(before_simi < self.sc_beta, 0.0)
        patch_tokens = self._scclip_adaptively_aggregate(patch_tokens, before_simi)

        last_blk = self.transformer.resblocks[-1]
        patch_tokens = self._scclip_custom_attn(last_blk.attn, last_blk.ln_1(patch_tokens), mid_simi) + self.sc_res_cls * cls_token

        post_idx = min(max(self.sc_post_adjust_idx, 0), len(feats_list) - 1)
        post_feats = F.normalize(feats_list[post_idx][1:, ...].clone(), dim=-1)
        after_simi = torch.matmul(post_feats.permute(1, 0, 2), post_feats.permute(1, 2, 0))
        after_simi = after_simi.masked_fill(after_simi < self.sc_beta, 0.0)
        patch_tokens = self._scclip_adaptively_aggregate(patch_tokens, after_simi)

        multi_start = min(max(self.sc_multi_start_idx, 0), len(feats_list))
        multi_end = min(max(self.sc_multi_end_idx, multi_start + 1), len(feats_list))
        if multi_end > multi_start:
            re_feats = torch.stack(feats_list[multi_start:multi_end], dim=0).sum(dim=0)
            re_cls = re_feats[:1, ...]
            re_patch = self._scclip_custom_attn(last_blk.attn, last_blk.ln_1(re_feats[1:, ...].clone()), mid_simi) + self.sc_res_cls * re_cls
            re_patch = self._scclip_adaptively_aggregate(re_patch, after_simi)
            patch_tokens = patch_tokens + re_patch

        patch_tokens = patch_tokens.permute(1, 0, 2)
        patch_tokens = self.ln_post(patch_tokens)
        patch_tokens = patch_tokens @ self.proj
        return self._resize_patch_tokens(patch_tokens, token_size, target_feat_shape)

    def set_debug_capture(self, enabled: bool = True):
        self.capture_debug = enabled
        if not enabled:
            self.last_debug = None

    def _compute_region_affinity_map(self, token_feats: torch.Tensor, masks: torch.Tensor):
        affinity_maps = []
        for batch_idx in range(masks.shape[0]):
            flat_masks = masks[batch_idx].reshape(-1)
            batch_feats = F.normalize(token_feats[batch_idx], dim=-1)
            affinity_map = torch.zeros(flat_masks.shape[0], device=token_feats.device, dtype=torch.float32)
            for mask_id in torch.unique(flat_masks):
                region = flat_masks == mask_id
                if not torch.any(region):
                    continue
                region_feats = batch_feats[region]
                centroid = F.normalize(region_feats.mean(dim=0, keepdim=True), dim=-1)
                affinity = torch.einsum("nc,mc->n", region_feats, centroid).to(torch.float32)
                affinity_map[region] = affinity
            affinity_maps.append(affinity_map.reshape_as(masks[batch_idx]))

        return torch.stack(affinity_maps, dim=0)

    def _stash_debug_info(
            self,
            masks: torch.Tensor,
            anomaly_mask: Optional[torch.Tensor] = None,
            prototype_affinity_before: Optional[torch.Tensor] = None,
            prototype_affinity_after: Optional[torch.Tensor] = None,
            blend_map: Optional[torch.Tensor] = None,
    ):
        if not self.capture_debug:
            self.last_debug = None
            return

        debug = {
            "token_masks": masks.detach().to(torch.int32).cpu(),
        }
        if anomaly_mask is not None:
            debug["anomaly_mask"] = anomaly_mask.reshape(masks.shape[0], *masks.shape[-2:]).detach().to(torch.float32).cpu()
        if prototype_affinity_before is not None:
            debug["prototype_affinity_before"] = prototype_affinity_before.detach().to(torch.float32).cpu()
        if prototype_affinity_after is not None:
            debug["prototype_affinity_after"] = prototype_affinity_after.detach().to(torch.float32).cpu()
        if blend_map is not None:
            debug["residual_blend_map"] = blend_map.reshape(masks.shape[0], *masks.shape[-2:]).detach().to(torch.float32).cpu()
        self.last_debug = debug

    def _build_hard_attn_weights(self, masks: torch.Tensor, feat_shape):
        masks = F.interpolate(masks.float(), size=feat_shape, mode='nearest').int().squeeze(1)
        hard_weights = []
        for batch_idx in range(masks.shape[0]):
            flat_masks = masks[batch_idx].reshape(-1)
            allowed = flat_masks.unsqueeze(0) == flat_masks.unsqueeze(1)
            weights = allowed.to(dtype=torch.float32)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
            hard_weights.append(weights)
        return torch.stack(hard_weights, dim=0).to(masks.device)

    def _build_soft_attn_weights(
            self,
            dino_feats: torch.Tensor,
            masks: torch.Tensor,
            feat_shape,
            tau: float = 4.0,
            cross_mask_penalty: float = 0.6,
            background_penalty: float = 0.15,
            same_mask_bias: float = 0.1,
    ):
        masks = F.interpolate(masks.float(), size=feat_shape, mode='nearest').int().squeeze(1)
        similarity = torch.einsum("b m c, b n c -> b m n", dino_feats, dino_feats)
        soft_weights = []
        for batch_idx in range(masks.shape[0]):
            flat_masks = masks[batch_idx].reshape(-1)
            same_mask = flat_masks.unsqueeze(0) == flat_masks.unsqueeze(1)
            background_link = (flat_masks.unsqueeze(0) == 0) | (flat_masks.unsqueeze(1) == 0)

            penalty = torch.full_like(similarity[batch_idx], cross_mask_penalty)
            penalty = torch.where(background_link, penalty.new_full((), background_penalty), penalty)

            logits = similarity[batch_idx] * tau
            logits = logits + same_mask.to(logits.dtype) * same_mask_bias
            logits = logits - (~same_mask).to(logits.dtype) * penalty
            soft_weights.append(logits.softmax(dim=-1))

        return torch.stack(soft_weights, dim=0).to(masks.device), masks

    def _build_soft_attn_weights_from_similarity(
            self,
            similarity: torch.Tensor,
            masks: torch.Tensor,
            cross_mask_penalty: float = 0.6,
            background_penalty: float = 0.15,
            same_mask_bias: float = 0.1,
    ):
        soft_weights = []
        for batch_idx in range(masks.shape[0]):
            flat_masks = masks[batch_idx].reshape(-1)
            same_mask = flat_masks.unsqueeze(0) == flat_masks.unsqueeze(1)
            background_link = (flat_masks.unsqueeze(0) == 0) | (flat_masks.unsqueeze(1) == 0)

            penalty = torch.full_like(similarity[batch_idx], cross_mask_penalty)
            penalty = torch.where(background_link, penalty.new_full((), background_penalty), penalty)

            logits = similarity[batch_idx]
            logits = logits + same_mask.to(logits.dtype) * same_mask_bias
            logits = logits - (~same_mask).to(logits.dtype) * penalty
            soft_weights.append(logits.softmax(dim=-1))

        return torch.stack(soft_weights, dim=0).to(masks.device)

    def _build_proxy_attn_weights_from_feats(
            self,
            vfm_feats: torch.Tensor,
            masks: torch.Tensor,
            topk_ratio: float = 0.18,
            min_topk: int = 16,
            same_mask_bias: float = 0.06,
            cross_mask_penalty: float = 0.12,
            background_penalty: float = 0.04,
            zscore_clamp: float = 2.5,
    ):
        proxy_weights = []
        num_tokens = vfm_feats.shape[1]
        topk = max(min_topk, int(num_tokens * topk_ratio))
        topk = min(num_tokens, topk)
        feats = F.normalize(vfm_feats, dim=-1)
        similarity = torch.einsum("bmc,bnc->bmn", feats, feats)

        for batch_idx in range(masks.shape[0]):
            flat_masks = masks[batch_idx].reshape(-1)
            same_mask = flat_masks.unsqueeze(0) == flat_masks.unsqueeze(1)
            background_link = (flat_masks.unsqueeze(0) == 0) | (flat_masks.unsqueeze(1) == 0)

            logits = similarity[batch_idx]
            row_mean = logits.mean(dim=-1, keepdim=True)
            row_std = logits.std(dim=-1, keepdim=True).clamp_min(1e-4)
            logits = ((logits - row_mean) / row_std).clamp(-zscore_clamp, zscore_clamp)
            logits = logits + same_mask.to(logits.dtype) * same_mask_bias
            logits = logits - (~same_mask).to(logits.dtype) * cross_mask_penalty
            logits = torch.where(
                background_link,
                logits - background_penalty,
                logits,
            )

            _, indices = torch.topk(logits, k=topk, dim=-1)
            keep = torch.zeros_like(logits, dtype=torch.bool)
            keep.scatter_(-1, indices, True)
            keep |= same_mask
            masked_logits = logits.masked_fill(~keep, float("-inf"))
            weights = masked_logits.softmax(dim=-1)
            proxy_weights.append(weights)

        return torch.stack(proxy_weights, dim=0).to(masks.device)

    def _build_focus_blend_map(
            self,
            masks: torch.Tensor,
            background_blend: float = 0.12,
            small_region_blend: float = 0.06,
            small_region_ratio: float = 0.03,
    ):
        blend_maps = []
        total_tokens = masks.shape[-2] * masks.shape[-1]
        small_region_limit = max(2, int(total_tokens * small_region_ratio))
        for batch_idx in range(masks.shape[0]):
            flat_masks = masks[batch_idx].reshape(-1)
            blend = torch.zeros((flat_masks.shape[0], 1), device=masks.device, dtype=torch.float32)
            blend[flat_masks == 0] = background_blend
            for mask_id in torch.unique(flat_masks):
                if mask_id == 0:
                    continue
                region = flat_masks == mask_id
                if int(region.sum().item()) <= small_region_limit:
                    blend[region] = small_region_blend
            blend_maps.append(blend)

        return torch.stack(blend_maps, dim=0)

    def _build_focus_boundary_blend_map(
            self,
            masks: torch.Tensor,
            background_blend: float = 0.10,
            small_region_blend: float = 0.05,
            boundary_blend: float = 0.04,
            small_region_ratio: float = 0.025,
    ):
        blend_maps = []
        total_tokens = masks.shape[-2] * masks.shape[-1]
        small_region_limit = max(2, int(total_tokens * small_region_ratio))
        for batch_idx in range(masks.shape[0]):
            mask_2d = masks[batch_idx]
            flat_masks = mask_2d.reshape(-1)
            blend = torch.zeros((flat_masks.shape[0], 1), device=masks.device, dtype=torch.float32)
            blend[flat_masks == 0] = background_blend

            boundary = torch.zeros_like(mask_2d, dtype=torch.bool)
            boundary[1:, :] |= mask_2d[1:, :] != mask_2d[:-1, :]
            boundary[:-1, :] |= mask_2d[:-1, :] != mask_2d[1:, :]
            boundary[:, 1:] |= mask_2d[:, 1:] != mask_2d[:, :-1]
            boundary[:, :-1] |= mask_2d[:, :-1] != mask_2d[:, 1:]
            boundary = boundary.reshape(-1)
            blend[boundary] = torch.maximum(blend[boundary], blend.new_full((int(boundary.sum().item()), 1), boundary_blend))

            for mask_id in torch.unique(flat_masks):
                if mask_id == 0:
                    continue
                region = flat_masks == mask_id
                if int(region.sum().item()) <= small_region_limit:
                    blend[region] = torch.maximum(blend[region], blend.new_full((int(region.sum().item()), 1), small_region_blend))
            blend_maps.append(blend)

        return torch.stack(blend_maps, dim=0)

    def _build_confidence_blend_map(
            self,
            similarity: torch.Tensor,
            masks: torch.Tensor,
            background_blend: float = 0.10,
            low_conf_boost: float = 0.08,
            small_region_floor: float = 0.05,
            small_region_ratio: float = 0.025,
            max_blend: float = 0.18,
    ):
        blend_maps = []
        total_tokens = masks.shape[-2] * masks.shape[-1]
        small_region_limit = max(2, int(total_tokens * small_region_ratio))
        for batch_idx in range(masks.shape[0]):
            flat_masks = masks[batch_idx].reshape(-1)
            blend = torch.zeros((flat_masks.shape[0], 1), device=masks.device, dtype=torch.float32)
            blend[flat_masks == 0] = background_blend

            region_scores = {}
            valid_scores = []
            for mask_id in torch.unique(flat_masks):
                if mask_id == 0:
                    continue
                region = flat_masks == mask_id
                region_size = int(region.sum().item())
                if region_size <= 1:
                    score = 0.0
                else:
                    region_sim = similarity[batch_idx][region][:, region]
                    score = float(region_sim.mean().item())
                region_scores[int(mask_id.item())] = (score, region_size)
                valid_scores.append(score)

            if valid_scores:
                score_min = min(valid_scores)
                score_max = max(valid_scores)
            else:
                score_min = 0.0
                score_max = 1.0

            denom = max(score_max - score_min, 1e-6)
            for mask_id, (score, region_size) in region_scores.items():
                region = flat_masks == mask_id
                conf_norm = (score - score_min) / denom
                region_blend = low_conf_boost * (1.0 - conf_norm)
                if region_size <= small_region_limit:
                    region_blend = max(region_blend, small_region_floor)
                region_blend = min(max_blend, region_blend)
                blend[region] = torch.maximum(
                    blend[region],
                    blend.new_full((region_size, 1), region_blend),
                )

            blend_maps.append(blend)

        return torch.stack(blend_maps, dim=0)

    def _selfcalibrate_token_features(
            self,
            dino_feats: torch.Tensor,
            masks: torch.Tensor,
            anomaly_quantile: float = 0.20,
            affinity_floor: float = 0.60,
            repair_ratio: float = 0.60,
            background_repair_ratio: float = 0.25,
    ):
        calibrated = dino_feats.clone()
        anomaly_maps = []
        for batch_idx in range(masks.shape[0]):
            flat_masks = masks[batch_idx].reshape(-1)
            batch_feats = calibrated[batch_idx]
            anomaly_mask = torch.zeros(flat_masks.shape[0], device=masks.device, dtype=torch.bool)

            for mask_id in torch.unique(flat_masks):
                region = flat_masks == mask_id
                region_size = int(region.sum().item())
                if region_size <= 1:
                    continue

                region_feats = batch_feats[region]
                centroid = F.normalize(region_feats.mean(dim=0, keepdim=True), dim=-1)
                affinity = torch.einsum("nc,mc->n", region_feats, centroid)
                quantile_threshold = torch.quantile(affinity.float(), anomaly_quantile).to(affinity.dtype)
                threshold = torch.maximum(
                    affinity.new_full((), affinity_floor),
                    quantile_threshold,
                )
                region_anomaly = affinity <= threshold
                if not torch.any(region_anomaly):
                    continue

                region_repair = background_repair_ratio if int(mask_id.item()) == 0 else repair_ratio
                repaired = F.normalize(
                    (1.0 - region_repair) * region_feats[region_anomaly]
                    + region_repair * centroid.expand(int(region_anomaly.sum().item()), -1),
                    dim=-1,
                )
                batch_feats[region.nonzero(as_tuple=False).squeeze(1)[region_anomaly]] = repaired
                anomaly_mask[region] = region_anomaly

            anomaly_maps.append(anomaly_mask)

        return calibrated, torch.stack(anomaly_maps, dim=0)

    def _selfcalibrate_token_features_regionaware(
            self,
            dino_feats: torch.Tensor,
            masks: torch.Tensor,
            anomaly_quantile: float = 0.18,
            affinity_floor: float = 0.58,
            repair_ratio: float = 0.50,
            background_repair_ratio: float = 0.18,
            small_region_repair_ratio: float = 0.62,
            boundary_repair_ratio: float = 0.60,
            small_region_ratio: float = 0.025,
    ):
        calibrated = dino_feats.clone()
        anomaly_maps = []
        total_tokens = masks.shape[-2] * masks.shape[-1]
        small_region_limit = max(2, int(total_tokens * small_region_ratio))
        for batch_idx in range(masks.shape[0]):
            mask_2d = masks[batch_idx]
            flat_masks = mask_2d.reshape(-1)
            batch_feats = calibrated[batch_idx]
            anomaly_mask = torch.zeros(flat_masks.shape[0], device=masks.device, dtype=torch.bool)

            boundary = torch.zeros_like(mask_2d, dtype=torch.bool)
            boundary[1:, :] |= mask_2d[1:, :] != mask_2d[:-1, :]
            boundary[:-1, :] |= mask_2d[:-1, :] != mask_2d[1:, :]
            boundary[:, 1:] |= mask_2d[:, 1:] != mask_2d[:, :-1]
            boundary[:, :-1] |= mask_2d[:, :-1] != mask_2d[:, 1:]
            boundary = boundary.reshape(-1)

            for mask_id in torch.unique(flat_masks):
                region = flat_masks == mask_id
                region_size = int(region.sum().item())
                if region_size <= 1:
                    continue

                region_feats = batch_feats[region]
                centroid = F.normalize(region_feats.mean(dim=0, keepdim=True), dim=-1)
                affinity = torch.einsum("nc,mc->n", region_feats, centroid)
                quantile_threshold = torch.quantile(affinity.float(), anomaly_quantile).to(affinity.dtype)
                threshold = torch.maximum(
                    affinity.new_full((), affinity_floor),
                    quantile_threshold,
                )
                region_anomaly = affinity <= threshold
                if not torch.any(region_anomaly):
                    continue

                if int(mask_id.item()) == 0:
                    region_repair = background_repair_ratio
                else:
                    region_repair = repair_ratio
                    if region_size <= small_region_limit:
                        region_repair = max(region_repair, small_region_repair_ratio)
                    region_boundary = boundary[region]
                    if float(region_boundary.float().mean().item()) >= 0.45:
                        region_repair = max(region_repair, boundary_repair_ratio)

                repaired = F.normalize(
                    (1.0 - region_repair) * region_feats[region_anomaly]
                    + region_repair * centroid.expand(int(region_anomaly.sum().item()), -1),
                    dim=-1,
                )
                batch_feats[region.nonzero(as_tuple=False).squeeze(1)[region_anomaly]] = repaired
                anomaly_mask[region] = region_anomaly

            anomaly_maps.append(anomaly_mask)

        return calibrated, torch.stack(anomaly_maps, dim=0)

    def _build_selfcal_focus_blend_map(
            self,
            masks: torch.Tensor,
            anomaly_mask: torch.Tensor,
            background_blend: float = 0.10,
            small_region_blend: float = 0.05,
            anomaly_blend: float = 0.14,
            small_region_ratio: float = 0.025,
            max_blend: float = 0.18,
    ):
        blend = self._build_focus_blend_map(
            masks,
            background_blend=background_blend,
            small_region_blend=small_region_blend,
            small_region_ratio=small_region_ratio,
        )
        anomaly_map = anomaly_mask.unsqueeze(-1).to(dtype=blend.dtype)
        anomaly_fill = anomaly_map * anomaly_blend
        blend = torch.maximum(blend, anomaly_fill)
        return blend.clamp_max(max_blend)

    def _build_regionaware_selfcal_blend_map(
            self,
            masks: torch.Tensor,
            anomaly_mask: torch.Tensor,
            background_blend: float = 0.10,
            small_region_blend: float = 0.05,
            background_anomaly_blend: float = 0.10,
            foreground_anomaly_blend: float = 0.13,
            small_foreground_anomaly_blend: float = 0.16,
            boundary_foreground_anomaly_blend: float = 0.15,
            small_region_ratio: float = 0.025,
            max_blend: float = 0.18,
    ):
        blend_maps = []
        total_tokens = masks.shape[-2] * masks.shape[-1]
        small_region_limit = max(2, int(total_tokens * small_region_ratio))
        for batch_idx in range(masks.shape[0]):
            mask_2d = masks[batch_idx]
            flat_masks = mask_2d.reshape(-1)
            anomaly_flat = anomaly_mask[batch_idx]
            blend = torch.zeros((flat_masks.shape[0], 1), device=masks.device, dtype=torch.float32)
            blend[flat_masks == 0] = background_blend

            boundary = torch.zeros_like(mask_2d, dtype=torch.bool)
            boundary[1:, :] |= mask_2d[1:, :] != mask_2d[:-1, :]
            boundary[:-1, :] |= mask_2d[:-1, :] != mask_2d[1:, :]
            boundary[:, 1:] |= mask_2d[:, 1:] != mask_2d[:, :-1]
            boundary[:, :-1] |= mask_2d[:, :-1] != mask_2d[:, 1:]
            boundary = boundary.reshape(-1)

            for mask_id in torch.unique(flat_masks):
                region = flat_masks == mask_id
                region_size = int(region.sum().item())
                if int(mask_id.item()) == 0:
                    anomaly_value = background_anomaly_blend
                else:
                    anomaly_value = foreground_anomaly_blend
                    if region_size <= small_region_limit:
                        blend[region] = torch.maximum(
                            blend[region],
                            blend.new_full((region_size, 1), small_region_blend),
                        )
                        anomaly_value = max(anomaly_value, small_foreground_anomaly_blend)
                    region_boundary = boundary[region]
                    if float(region_boundary.float().mean().item()) >= 0.45:
                        anomaly_value = max(anomaly_value, boundary_foreground_anomaly_blend)
                target = anomaly_flat & region
                if torch.any(target):
                    blend[target] = torch.maximum(
                        blend[target],
                        blend.new_full((int(target.sum().item()), 1), anomaly_value),
                    )

            blend_maps.append(blend.clamp_max(max_blend))

        return torch.stack(blend_maps, dim=0)

    def _sparsify_attn_weights(
            self,
            attn_weights: torch.Tensor,
            topk_ratio: float = 0.20,
            min_topk: int = 16,
    ):
        num_tokens = attn_weights.shape[-1]
        topk = max(min_topk, int(num_tokens * topk_ratio))
        topk = min(num_tokens, topk)
        values, indices = torch.topk(attn_weights, k=topk, dim=-1)
        sparse = torch.zeros_like(attn_weights)
        sparse.scatter_(-1, indices, values)
        return sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def forward(self, x: torch.Tensor, dino_feats, feat_shape, masks):
        B, nc, h, w = x.shape
        token_size = h // self.patch_size[0], w // self.patch_size[1]
        self.last_debug = None

        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]

        # class embeddings and positional embeddings
        x = torch.cat([_expand_token(self.class_embedding, x.shape[0]).to(x.dtype), x], dim=1)
        # shape = [*, grid ** 2 + 1, width]

        if x.shape[1] != self.positional_embedding.shape[0]:
            x = x + self.interpolate_pos_encoding(x, h, w).to(x.dtype)
        else:
            x = x + self.positional_embedding.to(x.dtype)

        x = self.patch_dropout(x)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)  # NLD -> LND

        if self.mca_mode == 'baseline':
            return self._forward_baseline_tokens(x)
        if self.mca_mode == 'naclip_local_bias':
            local_attn_bias = self._build_locality_attn_bias(
                token_size,
                device=x.device,
                dtype=x.dtype,
                sigma=1.6,
                strength=1.4,
            )
            local_tokens = self._forward_baseline_tokens(x, attn_mask=local_attn_bias)
            return self._resize_patch_tokens(local_tokens, token_size, feat_shape)
        scclip_guidance_tokens = None
        if self.mca_mode == 'scclip_residual_focus_selfcal':
            scclip_guidance_tokens = self._build_scclip_guidance_tokens(x.clone(), token_size, feat_shape)

        # Some hyperparameters
        ALPHA, BETA = 1.0, 0.5  # Coefficients that balance two additional branches
        num_layers = len(self.transformer.resblocks)    # Number of lower layers in Spatial Branch for different sizes of CLIP
        if num_layers == 12:
            NUM_SPATIAL = 5
        elif num_layers == 24:
            NUM_SPATIAL = 12
        elif num_layers == 32:
            NUM_SPATIAL = 28
        else:
            NUM_SPATIAL = num_layers - 4
        TAU = 4 # Temperature coefficient
        EPS, MIN_SAMPLES = 0.2, 1  # DBSCAN

        if self.mca_mode == 'mca_hard':
            attn_weights = self._build_hard_attn_weights(masks, feat_shape).to(dtype=x.dtype)
            masks = F.interpolate(masks.float(), size=feat_shape, mode='nearest').int().squeeze(1)
        elif self.mca_mode == 'mca_soft':
            attn_weights, masks = self._build_soft_attn_weights(dino_feats, masks, feat_shape)
            attn_weights = attn_weights.to(dtype=x.dtype)
            self._stash_debug_info(masks)
        else:
            # Value Reconstruction
            similarity = torch.einsum("b m c, b n c -> b m n", dino_feats, dino_feats)
            similarity_for_mix = similarity * TAU

            # Mask Merging
            masks = F.interpolate(masks.float(), size=feat_shape, mode='nearest').int().squeeze(1)
            dino_feats = dino_feats.reshape(B, *feat_shape, -1)
            for batch_idx in range(B):
                mask_values = torch.unique(masks[batch_idx])
                if mask_values.shape[0] > 2:
                    region_masks = [idx == masks[batch_idx] for idx in mask_values]
                    dino_feat = dino_feats[batch_idx]
                    instance_feats = torch.stack([dino_feat[mask].mean(dim=0) for mask in region_masks])
                    instance_feats = F.normalize(instance_feats, dim=1)[1:]
                    instance_sim = torch.einsum("m c, n c -> m n", instance_feats, instance_feats)

                    dbscan = DBSCAN(metric='precomputed', eps=EPS, min_samples=MIN_SAMPLES)
                    cluster = dbscan.fit_predict(((instance_sim.max() - instance_sim).cpu().numpy()))
                    cluster = torch.from_numpy(cluster).to(x.device)
                    cluster = cluster.to(masks.dtype)
                    for idx, cluster_v in enumerate(cluster, start=1):
                        if cluster_v != -1:
                            masks[batch_idx][region_masks[idx]] = cluster_v + 10000

            anomaly_mask = None
            blend_map = None
            prototype_affinity_before = None
            prototype_affinity_after = None
            if self.mca_mode in ('mca_residual_focus_selfcal', 'mca_residual_focus_selfcal_tuned', 'mca_residual_focus_selfcal_sparse', 'mca_residual_focus_selfcal_regionaware', 'mca_residual_focus_selfcal_fgonly', 'mca_residual_focus_selfcal_fg_regionaware', 'proxyclip_residual_focus_selfcal', 'scclip_residual_focus_selfcal'):
                flat_dino_feats = dino_feats.reshape(B, -1, dino_feats.shape[-1])
                prototype_affinity_before = self._compute_region_affinity_map(flat_dino_feats, masks)
                if self.mca_mode == 'mca_residual_focus_selfcal_tuned':
                    anomaly_quantile = 0.14
                    affinity_floor = 0.56
                    repair_ratio = 0.50
                    background_repair_ratio = 0.18
                    calibrated_feats, anomaly_mask = self._selfcalibrate_token_features(
                        dino_feats.reshape(B, -1, dino_feats.shape[-1]),
                        masks,
                        anomaly_quantile=anomaly_quantile,
                        affinity_floor=affinity_floor,
                        repair_ratio=repair_ratio,
                        background_repair_ratio=background_repair_ratio,
                    )
                elif self.mca_mode == 'mca_residual_focus_selfcal_fgonly':
                    calibrated_feats, anomaly_mask = self._selfcalibrate_token_features(
                        dino_feats.reshape(B, -1, dino_feats.shape[-1]),
                        masks,
                        anomaly_quantile=0.18,
                        affinity_floor=0.58,
                        repair_ratio=0.56,
                        background_repair_ratio=0.05,
                    )
                elif self.mca_mode == 'mca_residual_focus_selfcal_regionaware':
                    calibrated_feats, anomaly_mask = self._selfcalibrate_token_features_regionaware(
                        dino_feats.reshape(B, -1, dino_feats.shape[-1]),
                        masks,
                        anomaly_quantile=0.18,
                        affinity_floor=0.58,
                        repair_ratio=0.50,
                        background_repair_ratio=0.18,
                        small_region_repair_ratio=0.62,
                        boundary_repair_ratio=0.60,
                        small_region_ratio=0.025,
                    )
                elif self.mca_mode == 'mca_residual_focus_selfcal_fg_regionaware':
                    calibrated_feats, anomaly_mask = self._selfcalibrate_token_features_regionaware(
                        dino_feats.reshape(B, -1, dino_feats.shape[-1]),
                        masks,
                        anomaly_quantile=0.18,
                        affinity_floor=0.58,
                        repair_ratio=0.52,
                        background_repair_ratio=0.05,
                        small_region_repair_ratio=0.64,
                        boundary_repair_ratio=0.62,
                        small_region_ratio=0.025,
                    )
                else:
                    anomaly_quantile = 0.18
                    affinity_floor = 0.58
                    repair_ratio = 0.55
                    background_repair_ratio = 0.20
                    calibrated_feats, anomaly_mask = self._selfcalibrate_token_features(
                        dino_feats.reshape(B, -1, dino_feats.shape[-1]),
                        masks,
                        anomaly_quantile=anomaly_quantile,
                        affinity_floor=affinity_floor,
                        repair_ratio=repair_ratio,
                        background_repair_ratio=background_repair_ratio,
                    )
                prototype_affinity_after = self._compute_region_affinity_map(calibrated_feats, masks)
                similarity_for_mix = torch.einsum("b m c, b n c -> b m n", calibrated_feats, calibrated_feats) * TAU

            # Scope Reconstruction
            for batch_idx in range(B):
                region_masks = [(idx == masks[batch_idx]).view(-1) for idx in torch.unique(masks[batch_idx])]
                equal_idx = torch.zeros_like(similarity[batch_idx]).bool()
                for mask in region_masks[1:]:
                    equal_idx += (torch.outer(mask, mask))

                # For unsegmented regions, there are two implementation methods: 1. `mask.unsqueeze(0) + mask.unsqueeze(1)` and 2. `torch.outer(mask, mask)`.
                # Method 1: Allows patches from segmented and unsegmented regions to attend to each other (if similarity > mean).
                # Method 2: Disallows any attention between patches from segmented and unsegmented regions.
                # Experiments show that the first method performs slightly better.
                mask = region_masks[0]
                equal_idx += ((mask.unsqueeze(0) + mask.unsqueeze(1)) * (similarity[batch_idx] > similarity[batch_idx].mean()))
                similarity[batch_idx][~equal_idx] = float('-inf')
            attn_weights = (similarity * TAU).softmax(dim=-1)
            if self.mca_mode in ('mca_residual', 'mca_residual_lite', 'mca_residual_focus', 'mca_residual_focus_boundary', 'mca_residual_confidence', 'mca_residual_focus_selfcal', 'mca_residual_focus_selfcal_tuned', 'mca_residual_focus_selfcal_sparse', 'mca_residual_focus_selfcal_regionaware', 'mca_residual_focus_selfcal_fgonly', 'mca_residual_focus_selfcal_fg_regionaware', 'proxyclip_residual_focus_selfcal', 'scclip_residual_focus_selfcal'):
                if self.mca_mode == 'mca_residual':
                    cross_mask_penalty = 0.3
                    background_penalty = 0.05
                    same_mask_bias = 0.05
                    blend_ratio = 0.15
                    blend_map = None
                elif self.mca_mode == 'mca_residual_lite':
                    cross_mask_penalty = 0.2
                    background_penalty = 0.03
                    same_mask_bias = 0.03
                    blend_ratio = 0.08
                    blend_map = None
                else:
                    cross_mask_penalty = 0.2
                    background_penalty = 0.03
                    same_mask_bias = 0.03
                    blend_ratio = 0.0
                    if self.mca_mode == 'mca_residual_focus':
                        blend_map = self._build_focus_blend_map(
                            masks,
                            background_blend=0.10,
                            small_region_blend=0.05,
                            small_region_ratio=0.025,
                        ).to(dtype=attn_weights.dtype)
                    elif self.mca_mode == 'mca_residual_focus_boundary':
                        blend_map = self._build_focus_boundary_blend_map(
                            masks,
                            background_blend=0.09,
                            small_region_blend=0.05,
                            boundary_blend=0.035,
                            small_region_ratio=0.025,
                        ).to(dtype=attn_weights.dtype)
                    elif self.mca_mode == 'mca_residual_focus_selfcal':
                        blend_map = self._build_selfcal_focus_blend_map(
                            masks,
                            anomaly_mask,
                            background_blend=0.10,
                            small_region_blend=0.05,
                            anomaly_blend=0.13,
                            small_region_ratio=0.025,
                            max_blend=0.17,
                        ).to(dtype=attn_weights.dtype)
                    elif self.mca_mode == 'mca_residual_focus_selfcal_tuned':
                        blend_map = self._build_selfcal_focus_blend_map(
                            masks,
                            anomaly_mask,
                            background_blend=0.10,
                            small_region_blend=0.05,
                            anomaly_blend=0.12,
                            small_region_ratio=0.025,
                            max_blend=0.16,
                        ).to(dtype=attn_weights.dtype)
                    elif self.mca_mode == 'mca_residual_focus_selfcal_sparse':
                        blend_map = self._build_selfcal_focus_blend_map(
                            masks,
                            anomaly_mask,
                            background_blend=0.10,
                            small_region_blend=0.05,
                            anomaly_blend=0.13,
                            small_region_ratio=0.025,
                            max_blend=0.17,
                        ).to(dtype=attn_weights.dtype)
                    elif self.mca_mode == 'mca_residual_focus_selfcal_regionaware':
                        blend_map = self._build_regionaware_selfcal_blend_map(
                            masks,
                            anomaly_mask,
                            background_blend=0.10,
                            small_region_blend=0.05,
                            background_anomaly_blend=0.10,
                            foreground_anomaly_blend=0.13,
                            small_foreground_anomaly_blend=0.16,
                            boundary_foreground_anomaly_blend=0.15,
                            small_region_ratio=0.025,
                            max_blend=0.18,
                        ).to(dtype=attn_weights.dtype)
                    elif self.mca_mode == 'mca_residual_focus_selfcal_fgonly':
                        blend_map = self._build_regionaware_selfcal_blend_map(
                            masks,
                            anomaly_mask,
                            background_blend=0.10,
                            small_region_blend=0.05,
                            background_anomaly_blend=0.08,
                            foreground_anomaly_blend=0.14,
                            small_foreground_anomaly_blend=0.16,
                            boundary_foreground_anomaly_blend=0.15,
                            small_region_ratio=0.025,
                            max_blend=0.18,
                        ).to(dtype=attn_weights.dtype)
                    elif self.mca_mode == 'mca_residual_focus_selfcal_fg_regionaware':
                        blend_map = self._build_regionaware_selfcal_blend_map(
                            masks,
                            anomaly_mask,
                            background_blend=0.10,
                            small_region_blend=0.05,
                            background_anomaly_blend=0.08,
                            foreground_anomaly_blend=0.14,
                            small_foreground_anomaly_blend=0.17,
                            boundary_foreground_anomaly_blend=0.16,
                            small_region_ratio=0.025,
                            max_blend=0.18,
                        ).to(dtype=attn_weights.dtype)
                    elif self.mca_mode == 'proxyclip_residual_focus_selfcal':
                        blend_map = self._build_selfcal_focus_blend_map(
                            masks,
                            anomaly_mask,
                            background_blend=0.09,
                            small_region_blend=0.04,
                            anomaly_blend=0.12,
                            small_region_ratio=0.025,
                            max_blend=0.16,
                        ).to(dtype=attn_weights.dtype)
                    elif self.mca_mode == 'scclip_residual_focus_selfcal':
                        blend_map = self._build_selfcal_focus_blend_map(
                            masks,
                            anomaly_mask,
                            background_blend=0.10,
                            small_region_blend=0.05,
                            anomaly_blend=0.13,
                            small_region_ratio=0.025,
                            max_blend=0.17,
                        ).to(dtype=attn_weights.dtype)
                    else:
                        blend_map = self._build_confidence_blend_map(
                            similarity_for_mix,
                            masks,
                            background_blend=0.09,
                            low_conf_boost=0.09,
                            small_region_floor=0.05,
                            small_region_ratio=0.025,
                            max_blend=0.16,
                        ).to(dtype=attn_weights.dtype)
                if self.mca_mode == 'proxyclip_residual_focus_selfcal':
                    soft_weights = self._build_proxy_attn_weights_from_feats(
                        calibrated_feats,
                        masks,
                        topk_ratio=0.16,
                        min_topk=14,
                        same_mask_bias=0.05,
                        cross_mask_penalty=0.10,
                        background_penalty=0.03,
                        zscore_clamp=2.2,
                    ).to(dtype=attn_weights.dtype)
                elif self.mca_mode == 'scclip_residual_focus_selfcal':
                    scclip_tokens = F.normalize(scclip_guidance_tokens, dim=-1)
                    scclip_similarity = torch.einsum("bmc,bnc->bmn", scclip_tokens, scclip_tokens) * TAU
                    soft_weights = self._build_soft_attn_weights_from_similarity(
                        scclip_similarity,
                        masks,
                        cross_mask_penalty=0.18,
                        background_penalty=0.03,
                        same_mask_bias=0.04,
                    ).to(dtype=attn_weights.dtype)
                else:
                    soft_weights = self._build_soft_attn_weights_from_similarity(
                        similarity_for_mix,
                        masks,
                        cross_mask_penalty=cross_mask_penalty,
                        background_penalty=background_penalty,
                        same_mask_bias=same_mask_bias,
                    ).to(dtype=attn_weights.dtype)
                if self.mca_mode == 'mca_residual_focus_selfcal_sparse':
                    soft_weights = self._sparsify_attn_weights(
                        soft_weights,
                        topk_ratio=0.20,
                        min_topk=16,
                    )
                if blend_map is None:
                    attn_weights = (1.0 - blend_ratio) * attn_weights + blend_ratio * soft_weights
                else:
                    attn_weights = (1.0 - blend_map) * attn_weights + blend_map * soft_weights
                attn_weights = attn_weights / attn_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            self._stash_debug_info(
                masks,
                anomaly_mask=anomaly_mask,
                prototype_affinity_before=prototype_affinity_before,
                prototype_affinity_after=prototype_affinity_after,
                blend_map=blend_map,
            )

        # Attn_mask for Semantic Branch
        # Please note that each image has a different number of masks, so Semantic Branch only considered the case where the batch size is 1.
        masks = F.interpolate(masks.float().unsqueeze(1), size=token_size, mode='nearest').int().squeeze(1)
        masks = masks[0]
        region_masks = [idx == masks for idx in torch.unique(masks)]
        mct = x[:1].repeat(len(region_masks), 1, 1)
        num_mct = mct.shape[0]
        x = torch.cat([mct, x], dim=0)
        attn_mask = torch.zeros((x.shape[0], x.shape[0]), device=x.device).bool()
        attn_mask[num_mct:, num_mct:] = True 
        attn_mask[:num_mct, num_mct] = True
        region_masks = torch.stack(region_masks, dim=0)
        attn_mask[:num_mct, num_mct + 1:] = region_masks.view(region_masks.shape[0], -1)  
        attn_mask = ~attn_mask

        feats_spatial = []

        for idx, blk in enumerate(self.transformer.resblocks[:-1]):
            x = blk(x, attn_mask=attn_mask)
            if num_layers - 2 - NUM_SPATIAL <= idx <= num_layers - 3:
                feats_spatial.append(x[num_mct:])

        for blk in self.transformer.resblocks[-1:]:
            # Main Branch and Spatial Branch
            x_main_spatial = torch.cat([x[num_mct:], torch.stack(feats_spatial).mean(0)], dim=1)
            attn_weights = attn_weights.expand(B * 2, -1 ,-1)
            embed_dim = blk.attn.embed_dim
            v_proj_weight = blk.attn.in_proj_weight.narrow(0, 2 * embed_dim, embed_dim)
            v_proj_bias = blk.attn.in_proj_bias.narrow(0, 2 * embed_dim, embed_dim)
            v = F.linear(blk.ln_1(x_main_spatial), v_proj_weight, v_proj_bias)  # (L, B, C)
            v = v.permute(1, 2, 0)[:, :, 1:]  # B, C, L
            v = v.unflatten(dim=2, sizes=token_size)  # B, C, H, W
            v = F.interpolate(v, size=feat_shape, mode='bilinear', align_corners=False)
            v = v.flatten(2, 3).transpose(1, 2)  # B, L, C
            x_main_spatial = torch.bmm(attn_weights, v)
            x_main_spatial = x_main_spatial.transpose(0, 1).contiguous()
            x_main_spatial = blk.attn.out_proj(x_main_spatial)

            # Semantic Branch
            mct = blk(x, attn_mask=attn_mask)[:num_mct, 0]
            expand_masks = F.interpolate(region_masks.unsqueeze(1).to(mct.dtype), size=feat_shape, mode='nearest').flatten(1, -1)
            x_semantic = expand_masks.T @ mct
            x_semantic = x_semantic.unsqueeze(1)

            x = torch.cat([x_main_spatial, x_semantic], dim=1)

        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_post(x)

        x_main, x_spatial, x_semantic = x.chunk(3, dim=0)
        x = x_main + x_spatial * ALPHA + x_semantic * BETA

        x = x @ self.proj

        return x


    def interpolate_pos_encoding(self, x, w, h):
        npatch = x.shape[1] - 1
        N = self.positional_embedding.shape[0] - 1
        if npatch == N and w == h:
            return self.positional_embedding
        class_pos_embed = self.positional_embedding[[0]]
        patch_pos_embed = self.positional_embedding[1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size[0]
        h0 = h // self.patch_size[1]
        w0, h0 = w0 + 0.1, h0 + 0.1
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2),
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
            mode='bicubic',
        )
        assert int(w0) == patch_pos_embed.shape[-2] and int(h0) == patch_pos_embed.shape[-1]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)
def text_global_pool(x, text: Optional[torch.Tensor] = None, pool_type: str = 'argmax'):
    if pool_type == 'first':
        pooled, tokens = x[:, 0], x[:, 1:]
    elif pool_type == 'last':
        pooled, tokens = x[:, -1], x[:, :-1]
    elif pool_type == 'argmax':
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        assert text is not None
        pooled, tokens = x[torch.arange(x.shape[0]), text.argmax(dim=-1)], x
    else:
        pooled = tokens = x

    return pooled, tokens


class TextTransformer(nn.Module):
    output_tokens: torch.jit.Final[bool]

    def __init__(
            self,
            context_length: int = 77,
            vocab_size: int = 49408,
            width: int = 512,
            heads: int = 8,
            layers: int = 12,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            output_dim: int = 512,
            embed_cls: bool = False,
            no_causal_mask: bool = False,
            pad_id: int = 0,
            pool_type: str = 'argmax',
            proj_bias: bool = False,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            output_tokens: bool = False,
    ):
        super().__init__()
        assert pool_type in ('first', 'last', 'argmax', 'none')
        self.output_tokens = output_tokens
        self.num_pos = self.context_length = context_length
        self.vocab_size = vocab_size
        self.width = width
        self.output_dim = output_dim
        self.heads = heads
        self.pad_id = pad_id
        self.pool_type = pool_type

        self.token_embedding = nn.Embedding(vocab_size, width)
        if embed_cls:
            self.cls_emb = nn.Parameter(torch.empty(width))
            self.num_pos += 1
        else:
            self.cls_emb = None
        self.positional_embedding = nn.Parameter(torch.empty(self.num_pos, width))
        self.transformer = Transformer(
            width=width,
            layers=layers,
            heads=heads,
            mlp_ratio=mlp_ratio,
            ls_init_value=ls_init_value,
            act_layer=act_layer,
            norm_layer=norm_layer,
        )
        self.ln_final = norm_layer(width)

        if no_causal_mask:
            self.attn_mask = None
        else:
            self.register_buffer('attn_mask', self.build_causal_mask(), persistent=False)

        if proj_bias:
            self.text_projection = nn.Linear(width, output_dim)
        else:
            self.text_projection = nn.Parameter(torch.empty(width, output_dim))

        self.init_parameters()

    def init_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
        if self.cls_emb is not None:
            nn.init.normal_(self.cls_emb, std=0.01)

        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                nn.init.normal_(self.text_projection.weight, std=self.transformer.width ** -0.5)
                if self.text_projection.bias is not None:
                    nn.init.zeros_(self.text_projection.bias)
            else:
                nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.transformer.grad_checkpointing = enable

    def build_causal_mask(self):
        # lazily create causal attention mask, with full attention between the tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.num_pos, self.num_pos)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    def build_cls_mask(self, text, cast_dtype: torch.dtype):
        cls_mask = (text != self.pad_id).unsqueeze(1)
        cls_mask = F.pad(cls_mask, (1, 0, cls_mask.shape[2], 0), value=True)
        additive_mask = torch.empty(cls_mask.shape, dtype=cast_dtype, device=cls_mask.device)
        additive_mask.fill_(0)
        additive_mask.masked_fill_(~cls_mask, float("-inf"))
        additive_mask = torch.repeat_interleave(additive_mask, self.heads, 0)
        return additive_mask

    def forward(self, text):
        cast_dtype = self.transformer.get_cast_dtype()
        seq_len = text.shape[1]

        x = self.token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model]
        attn_mask = self.attn_mask
        if self.cls_emb is not None:
            seq_len += 1
            x = torch.cat([x, _expand_token(self.cls_emb, x.shape[0])], dim=1)
            cls_mask = self.build_cls_mask(text, cast_dtype)
            if attn_mask is not None:
                attn_mask = attn_mask[None, :seq_len, :seq_len] + cls_mask[:, :seq_len, :seq_len]

        x = x + self.positional_embedding[:seq_len].to(cast_dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x, attn_mask=attn_mask)
        x = x.permute(1, 0, 2)  # LND -> NLD

        # x.shape = [batch_size, n_ctx, transformer.width]
        if self.cls_emb is not None:
            # presence of appended cls embed (CoCa) overrides pool_type, always take last token
            pooled, tokens = text_global_pool(x, pool_type='last')
            pooled = self.ln_final(pooled)  # final LN applied after pooling in this case
        else:
            x = self.ln_final(x)
            pooled, tokens = text_global_pool(x, text, pool_type=self.pool_type)

        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                pooled = self.text_projection(pooled)
            else:
                pooled = pooled @ self.text_projection

        if self.output_tokens:
            return pooled, tokens

        return pooled


class MultimodalTransformer(Transformer):
    def __init__(
            self,
            width: int,
            layers: int,
            heads: int,
            context_length: int = 77,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            output_dim: int = 512,
    ):

        super().__init__(
            width=width,
            layers=layers,
            heads=heads,
            mlp_ratio=mlp_ratio,
            ls_init_value=ls_init_value,
            act_layer=act_layer,
            norm_layer=norm_layer,
        )
        self.context_length = context_length
        self.cross_attn = nn.ModuleList([
            ResidualAttentionBlock(
                width,
                heads,
                mlp_ratio,
                ls_init_value=ls_init_value,
                act_layer=act_layer,
                norm_layer=norm_layer,
                is_cross_attention=True,
            )
            for _ in range(layers)
        ])

        self.register_buffer('attn_mask', self.build_attention_mask(), persistent=False)

        self.ln_final = norm_layer(width)
        self.text_projection = nn.Parameter(torch.empty(width, output_dim))

    def init_parameters(self):
        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)
        for block in self.transformer.cross_attn:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    def forward(self, image_embs, text_embs):
        text_embs = text_embs.permute(1, 0, 2)  # NLD -> LNDsq
        image_embs = image_embs.permute(1, 0, 2)  # NLD -> LND
        seq_len = text_embs.shape[0]

        for resblock, cross_attn in zip(self.resblocks, self.cross_attn):
            if self.grad_checkpointing and not torch.jit.is_scripting():
                # TODO: handle kwargs https://github.com/pytorch/pytorch/issues/79887#issuecomment-1161758372
                text_embs = checkpoint(resblock, text_embs, None, None, self.attn_mask[:seq_len, :seq_len])
                text_embs = checkpoint(cross_attn, text_embs, image_embs, image_embs, None)
            else:
                text_embs = resblock(text_embs, attn_mask=self.attn_mask[:seq_len, :seq_len])
                text_embs = cross_attn(text_embs, k_x=image_embs, v_x=image_embs)

        x = text_embs.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)

        if self.text_projection is not None:
            x = x @ self.text_projection

        return x

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.grad_checkpointing = enable
