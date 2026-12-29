from typing import Optional, Tuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from audyn_test import allclose

from audyn.modules.activation import (
    ExclusiveMultiheadAttention,
    ExtrapolatablePositionalMultiheadAttention,
    PartialRotaryPositionalMultiheadAttention,
    RelativePositionalMultiheadAttention,
    RotaryPositionalExclusiveMultiheadAttention,
    RotaryPositionalMultiheadAttention,
    SlidingWindowMultiheadAttention,
    TrainableAbsolutePositionalMultiheadAttention,
    TransformerXLRelativePositionalMultiheadAttention,
)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("use_attn_mask", [True, False])
@pytest.mark.parametrize("share_heads", [True, False])
@pytest.mark.parametrize("need_weights", [True, False])
def test_trainable_absolute_positional_attn(
    bias: bool, batch_first: bool, use_attn_mask: bool, share_heads: bool, need_weights: bool
) -> None:
    torch.manual_seed(0)

    batch_size = 3
    max_pos_length, max_query_length, max_key_length = 16, 12, 10
    embed_dim, kdim, vdim = 16, 4, 5
    num_heads = 4

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size, max_query_length, max_key_length, embed_dim, batch_first=batch_first
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    key_padding_mask, attn_mask = create_padding_masks(query_length, key_length)

    if not use_attn_mask:
        attn_mask = None

    absolute_mha = TrainableAbsolutePositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        max_length=max_pos_length,
        share_heads=share_heads,
        batch_first=batch_first,
    )

    absolute_output, absolute_attn_weights = absolute_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )

    if batch_first:
        assert absolute_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert absolute_output.size() == (max_query_length, batch_size, embed_dim)

    if need_weights:
        assert absolute_attn_weights.size() == (batch_size, max_query_length, max_key_length)

    # compatibility with nn.MultiheadAttention
    mha = nn.MultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        batch_first=batch_first,
    )

    absolute_mha.q_positional_embedding.data.zero_()
    absolute_mha.k_positional_embedding.data.zero_()
    absolute_mha.v_positional_embedding.data.zero_()

    absolute_mha.in_proj_weight.data.copy_(mha.in_proj_weight.data)
    absolute_mha.out_proj.weight.data.copy_(mha.out_proj.weight.data)

    if bias:
        assert absolute_mha.in_proj_bias is not None
        assert mha.in_proj_bias is not None
        assert absolute_mha.out_proj.bias is not None
        assert mha.out_proj.bias is not None

        absolute_mha.in_proj_bias.data.copy_(mha.in_proj_bias.data)
        absolute_mha.out_proj.bias.data.copy_(mha.out_proj.bias.data)
    else:
        assert absolute_mha.in_proj_bias is None
        assert mha.in_proj_bias is None
        assert absolute_mha.out_proj.bias is None
        assert mha.out_proj.bias is None

    output, attn_weights = mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )
    absolute_output, absolute_attn_weights = absolute_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )

    if batch_first:
        assert absolute_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert absolute_output.size() == (max_query_length, batch_size, embed_dim)

    allclose(output, absolute_output, atol=1e-7)

    if need_weights:
        assert absolute_attn_weights.size() == (batch_size, max_query_length, max_key_length)
        allclose(attn_weights, absolute_attn_weights)

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size,
        max_query_length,
        max_key_length,
        embed_dim,
        kdim=kdim,
        vdim=vdim,
        batch_first=batch_first,
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    key_padding_mask, attn_mask = create_padding_masks(query_length, key_length)

    if not use_attn_mask:
        attn_mask = None

    absolute_mha = TrainableAbsolutePositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        max_length=max_pos_length,
        share_heads=share_heads,
        batch_first=batch_first,
    )

    absolute_output, absolute_attn_weights = absolute_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )

    if batch_first:
        assert absolute_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert absolute_output.size() == (max_query_length, batch_size, embed_dim)

    if need_weights:
        assert absolute_attn_weights.size() == (batch_size, max_query_length, max_key_length)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("use_attn_mask", [True, False])
@pytest.mark.parametrize("longer_window", [True, False])
def test_relative_positional_attn(
    bias: bool, batch_first: bool, use_attn_mask: bool, longer_window: bool
) -> None:
    torch.manual_seed(0)

    batch_size = 3
    max_query_length, max_key_length = 12, 10
    embed_dim, kdim, vdim = 16, 4, 5
    num_heads = 4

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size, max_query_length, max_key_length, embed_dim, batch_first=batch_first
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    if longer_window:
        window_size = max(max_query_length, max_key_length)
    else:
        window_size = min(max_query_length, max_key_length) - 2

    key_padding_mask, attn_mask = create_padding_masks(query_length, key_length)

    if not use_attn_mask:
        attn_mask = None

    relative_mha = RelativePositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        window_size=window_size,
        batch_first=batch_first,
    )

    relative_output, relative_attn_weights = relative_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
    )

    if batch_first:
        assert relative_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert relative_output.size() == (max_query_length, batch_size, embed_dim)

    assert relative_attn_weights.size() == (batch_size, max_query_length, max_key_length)

    # compatibility with nn.MultiheadAttention
    mha = nn.MultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        batch_first=batch_first,
    )

    relative_mha.k_positional_embedding.data.zero_()
    relative_mha.v_positional_embedding.data.zero_()

    relative_mha.in_proj_weight.data.copy_(mha.in_proj_weight.data)
    relative_mha.out_proj.weight.data.copy_(mha.out_proj.weight.data)

    if bias:
        assert relative_mha.in_proj_bias is not None
        assert mha.in_proj_bias is not None
        assert relative_mha.out_proj.bias is not None
        assert mha.out_proj.bias is not None

        relative_mha.in_proj_bias.data.copy_(mha.in_proj_bias.data)
        relative_mha.out_proj.bias.data.copy_(mha.out_proj.bias.data)
    else:
        assert relative_mha.in_proj_bias is None
        assert mha.in_proj_bias is None
        assert relative_mha.out_proj.bias is None
        assert mha.out_proj.bias is None

    output, attn_weights = mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
    )
    relative_output, relative_attn_weights = relative_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
    )

    if batch_first:
        assert relative_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert relative_output.size() == (max_query_length, batch_size, embed_dim)

    assert relative_attn_weights.size() == (batch_size, max_query_length, max_key_length)

    allclose(output, relative_output, atol=1e-6)
    allclose(attn_weights, relative_attn_weights)

    # ensure invariance of relative positions
    relative_mha = RelativePositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        window_size=window_size,
        batch_first=batch_first,
    )

    relative_output, relative_attn_weights = relative_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
    )

    if batch_first:
        random_padding = torch.randn((batch_size, 1, embed_dim))
        query = torch.cat([random_padding, query], dim=1)
        key = torch.cat([random_padding, key], dim=1)
        value = torch.cat([random_padding, value], dim=1)
    else:
        random_padding = torch.randn((1, batch_size, embed_dim))
        query = torch.cat([random_padding, query], dim=0)
        key = torch.cat([random_padding, key], dim=0)
        value = torch.cat([random_padding, value], dim=0)

    padding = torch.full((batch_size, 1), fill_value=True)
    key_padding_mask = torch.cat([padding, key_padding_mask], dim=1)

    if attn_mask is None:
        # Even when attn_mask is None, positions of key_padding_mask will be ignored
        # in attention weights.
        pass
    else:
        padding = torch.full((max_query_length, 1), fill_value=True)
        attn_mask = torch.cat([padding, attn_mask], dim=-1)
        padding = torch.full((1, max_key_length + 1), fill_value=False)
        attn_mask = torch.cat([padding, attn_mask], dim=-2)

    padded_relative_output, padded_relative_attn_weights = relative_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
    )

    if batch_first:
        _, padded_relative_output = torch.split(
            padded_relative_output, [1, max_query_length], dim=1
        )
    else:
        _, padded_relative_output = torch.split(
            padded_relative_output, [1, max_query_length], dim=0
        )

    _, padded_relative_attn_weights = torch.split(
        padded_relative_attn_weights, [1, max_query_length], dim=-2
    )
    _, padded_relative_attn_weights = torch.split(
        padded_relative_attn_weights, [1, max_key_length], dim=-1
    )

    allclose(padded_relative_output, relative_output, atol=1e-6)
    allclose(padded_relative_attn_weights, relative_attn_weights)

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size,
        max_query_length,
        max_key_length,
        embed_dim,
        kdim=kdim,
        vdim=vdim,
        batch_first=batch_first,
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    if longer_window:
        window_size = max(max_query_length, max_key_length)
    else:
        window_size = min(max_query_length, max_key_length) - 2

    key_padding_mask, attn_mask = create_padding_masks(query_length, key_length)

    if not use_attn_mask:
        attn_mask = None

    relative_mha = RelativePositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        window_size=window_size,
        batch_first=batch_first,
    )

    relative_output, relative_attn_weights = relative_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
    )

    if batch_first:
        assert relative_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert relative_output.size() == (max_query_length, batch_size, embed_dim)

    assert relative_attn_weights.size() == (batch_size, max_query_length, max_key_length)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("use_attn_mask", [True, False])
def test_transformer_xl_relative_positional_attn(
    bias: bool, batch_first: bool, use_attn_mask: bool
) -> None:
    torch.manual_seed(0)

    batch_size = 3
    max_query_length, max_key_length = 12, 10
    embed_dim, kdim, vdim = 16, 4, 5
    num_heads = 4

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size, max_query_length, max_key_length, embed_dim, batch_first=batch_first
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    key_padding_mask, attn_mask = create_padding_masks(query_length, key_length)

    if not use_attn_mask:
        attn_mask = None

    relative_mha = TransformerXLRelativePositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        batch_first=batch_first,
    )

    relative_output, relative_attn_weights = relative_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
    )

    if batch_first:
        assert relative_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert relative_output.size() == (max_query_length, batch_size, embed_dim)

    assert relative_attn_weights.size() == (batch_size, max_query_length, max_key_length)

    # ensure invariance of relative positions
    relative_mha = TransformerXLRelativePositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        batch_first=batch_first,
    )

    relative_output, relative_attn_weights = relative_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
    )

    if batch_first:
        random_padding = torch.randn((batch_size, 1, embed_dim))
        query = torch.cat([random_padding, query], dim=1)
        key = torch.cat([random_padding, key], dim=1)
        value = torch.cat([random_padding, value], dim=1)
    else:
        random_padding = torch.randn((1, batch_size, embed_dim))
        query = torch.cat([random_padding, query], dim=0)
        key = torch.cat([random_padding, key], dim=0)
        value = torch.cat([random_padding, value], dim=0)

    padding = torch.full((batch_size, 1), fill_value=True)
    key_padding_mask = torch.cat([padding, key_padding_mask], dim=1)

    if attn_mask is None:
        # Even when attn_mask is None, positions of key_padding_mask will be ignored
        # in attention weights.
        pass
    else:
        padding = torch.full((max_query_length, 1), fill_value=True)
        attn_mask = torch.cat([padding, attn_mask], dim=-1)
        padding = torch.full((1, max_key_length + 1), fill_value=False)
        attn_mask = torch.cat([padding, attn_mask], dim=-2)

    padded_relative_output, padded_relative_attn_weights = relative_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
    )

    if batch_first:
        _, padded_relative_output = torch.split(
            padded_relative_output, [1, max_query_length], dim=1
        )
    else:
        _, padded_relative_output = torch.split(
            padded_relative_output, [1, max_query_length], dim=0
        )

    _, padded_relative_attn_weights = torch.split(
        padded_relative_attn_weights, [1, max_query_length], dim=-2
    )
    _, padded_relative_attn_weights = torch.split(
        padded_relative_attn_weights, [1, max_key_length], dim=-1
    )

    allclose(padded_relative_output, relative_output, atol=1e-7)
    allclose(padded_relative_attn_weights, relative_attn_weights)

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size,
        max_query_length,
        max_key_length,
        embed_dim,
        kdim=kdim,
        vdim=vdim,
        batch_first=batch_first,
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    key_padding_mask, attn_mask = create_padding_masks(query_length, key_length)

    if not use_attn_mask:
        attn_mask = None

    relative_mha = TransformerXLRelativePositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        batch_first=batch_first,
    )

    relative_output, relative_attn_weights = relative_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
    )

    if batch_first:
        assert relative_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert relative_output.size() == (max_query_length, batch_size, embed_dim)

    assert relative_attn_weights.size() == (batch_size, max_query_length, max_key_length)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("use_attn_mask", [True, False])
@pytest.mark.parametrize("share_heads", [True, False])
@pytest.mark.parametrize("need_weights", [True, False])
def test_rotary_positional_attn(
    bias: bool, batch_first: bool, use_attn_mask: bool, share_heads: bool, need_weights: bool
) -> None:
    torch.manual_seed(0)

    batch_size = 3
    max_query_length, max_key_length = 12, 10
    embed_dim, kdim, vdim = 16, 4, 5
    num_heads = 4

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size, max_query_length, max_key_length, embed_dim, batch_first=batch_first
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    key_padding_mask, attn_mask = create_padding_masks(query_length, key_length)

    if not use_attn_mask:
        attn_mask = None

    rotary_mha = RotaryPositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        share_heads=share_heads,
        batch_first=batch_first,
    )

    rotary_output, rotary_attn_weights = rotary_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )

    if batch_first:
        assert rotary_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert rotary_output.size() == (max_query_length, batch_size, embed_dim)

    if need_weights:
        assert rotary_attn_weights.size() == (batch_size, max_query_length, max_key_length)

    # ensure invariance of relative positions
    if batch_first:
        random_padding = torch.randn((batch_size, 1, embed_dim))
        query = torch.cat([random_padding, query], dim=1)
        key = torch.cat([random_padding, key], dim=1)
        value = torch.cat([random_padding, value], dim=1)
    else:
        random_padding = torch.randn((1, batch_size, embed_dim))
        query = torch.cat([random_padding, query], dim=0)
        key = torch.cat([random_padding, key], dim=0)
        value = torch.cat([random_padding, value], dim=0)

    padding = torch.full((batch_size, 1), fill_value=True)
    key_padding_mask = torch.cat([padding, key_padding_mask], dim=1)

    if attn_mask is None:
        # Even when attn_mask is None, positions of key_padding_mask will be ignored
        # in attention weights.
        pass
    else:
        padding = torch.full((max_query_length, 1), fill_value=True)
        attn_mask = torch.cat([padding, attn_mask], dim=-1)
        padding = torch.full((1, max_key_length + 1), fill_value=False)
        attn_mask = torch.cat([padding, attn_mask], dim=-2)

    padded_rotary_output, padded_rotary_attn_weights = rotary_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )

    if batch_first:
        _, padded_rotary_output = torch.split(padded_rotary_output, [1, max_query_length], dim=1)
    else:
        _, padded_rotary_output = torch.split(padded_rotary_output, [1, max_query_length], dim=0)

    allclose(padded_rotary_output, rotary_output, atol=1e-7)

    if need_weights:
        _, padded_rotary_attn_weights = torch.split(
            padded_rotary_attn_weights, [1, max_query_length], dim=-2
        )
        _, padded_rotary_attn_weights = torch.split(
            padded_rotary_attn_weights, [1, max_key_length], dim=-1
        )

        allclose(padded_rotary_attn_weights, rotary_attn_weights, atol=1e-6)

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size,
        max_query_length,
        max_key_length,
        embed_dim,
        kdim=kdim,
        vdim=vdim,
        batch_first=batch_first,
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    key_padding_mask, attn_mask = create_padding_masks(query_length, key_length)

    if not use_attn_mask:
        attn_mask = None

    rotary_mha = RotaryPositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        share_heads=share_heads,
        batch_first=batch_first,
    )

    rotary_output, rotary_attn_weights = rotary_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )

    if batch_first:
        assert rotary_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert rotary_output.size() == (max_query_length, batch_size, embed_dim)

    if need_weights:
        assert rotary_attn_weights.size() == (batch_size, max_query_length, max_key_length)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("use_attn_mask", [True, False])
@pytest.mark.parametrize("share_heads", [True, False])
@pytest.mark.parametrize("need_weights", [True, False])
def test_extrapolatable_positional_attn(
    bias: bool, batch_first: bool, use_attn_mask: bool, share_heads: bool, need_weights: bool
) -> None:
    torch.manual_seed(0)

    batch_size = 3
    max_query_length, max_key_length = 12, 10
    embed_dim, kdim, vdim = 16, 4, 5
    num_heads = 4

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size, max_query_length, max_key_length, embed_dim, batch_first=batch_first
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    key_padding_mask, attn_mask = create_padding_masks(query_length, key_length)

    if not use_attn_mask:
        attn_mask = None

    xpos_mha = ExtrapolatablePositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        share_heads=share_heads,
        batch_first=batch_first,
    )

    xpos_output, xpos_attn_weights = xpos_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )

    if batch_first:
        assert xpos_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert xpos_output.size() == (max_query_length, batch_size, embed_dim)

    if need_weights:
        assert xpos_attn_weights.size() == (batch_size, max_query_length, max_key_length)

    # ensure invariance of relative positions
    if batch_first:
        random_padding = torch.randn((batch_size, 1, embed_dim))
        query = torch.cat([random_padding, query], dim=1)
        key = torch.cat([random_padding, key], dim=1)
        value = torch.cat([random_padding, value], dim=1)
    else:
        random_padding = torch.randn((1, batch_size, embed_dim))
        query = torch.cat([random_padding, query], dim=0)
        key = torch.cat([random_padding, key], dim=0)
        value = torch.cat([random_padding, value], dim=0)

    padding = torch.full((batch_size, 1), fill_value=True)
    key_padding_mask = torch.cat([padding, key_padding_mask], dim=1)

    if attn_mask is None:
        # Even when attn_mask is None, positions of key_padding_mask will be ignored
        # in attention weights.
        pass
    else:
        padding = torch.full((max_query_length, 1), fill_value=True)
        attn_mask = torch.cat([padding, attn_mask], dim=-1)
        padding = torch.full((1, max_key_length + 1), fill_value=False)
        attn_mask = torch.cat([padding, attn_mask], dim=-2)

    padded_xpos_output, padded_xpos_attn_weights = xpos_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )

    if batch_first:
        _, padded_xpos_output = torch.split(padded_xpos_output, [1, max_query_length], dim=1)
    else:
        _, padded_xpos_output = torch.split(padded_xpos_output, [1, max_query_length], dim=0)

    allclose(padded_xpos_output, xpos_output, atol=1e-5)

    if need_weights:
        _, padded_xpos_attn_weights = torch.split(
            padded_xpos_attn_weights, [1, max_query_length], dim=-2
        )
        _, padded_xpos_attn_weights = torch.split(
            padded_xpos_attn_weights, [1, max_key_length], dim=-1
        )

        allclose(padded_xpos_attn_weights, xpos_attn_weights, atol=1e-6)

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size,
        max_query_length,
        max_key_length,
        embed_dim,
        kdim=kdim,
        vdim=vdim,
        batch_first=batch_first,
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    key_padding_mask, attn_mask = create_padding_masks(query_length, key_length)

    if not use_attn_mask:
        attn_mask = None

    xpos_mha = ExtrapolatablePositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        share_heads=share_heads,
        batch_first=batch_first,
    )

    xpos_output, xpos_attn_weights = xpos_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )

    if batch_first:
        assert xpos_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert xpos_output.size() == (max_query_length, batch_size, embed_dim)

    if need_weights:
        assert xpos_attn_weights.size() == (batch_size, max_query_length, max_key_length)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("use_attn_mask", [True, False])
@pytest.mark.parametrize("share_heads", [True, False])
@pytest.mark.parametrize("need_weights", [True, False])
def test_partial_rotary_positional_attn(
    bias: bool, batch_first: bool, use_attn_mask: bool, share_heads: bool, need_weights: bool
) -> None:
    torch.manual_seed(0)

    batch_size = 3
    max_query_length, max_key_length = 12, 10
    embed_dim, kdim, vdim = 16, 4, 5
    num_heads = 4
    fraction = 0.5

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size, max_query_length, max_key_length, embed_dim, batch_first=batch_first
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    key_padding_mask, attn_mask = create_padding_masks(query_length, key_length)

    if not use_attn_mask:
        attn_mask = None

    rotary_mha = PartialRotaryPositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        share_heads=share_heads,
        fraction=fraction,
        batch_first=batch_first,
    )

    rotary_output, rotary_attn_weights = rotary_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )

    if batch_first:
        assert rotary_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert rotary_output.size() == (max_query_length, batch_size, embed_dim)

    if need_weights:
        assert rotary_attn_weights.size() == (batch_size, max_query_length, max_key_length)

    # ensure invariance of relative positions
    if batch_first:
        random_padding = torch.randn((batch_size, 1, embed_dim))
        query = torch.cat([random_padding, query], dim=1)
        key = torch.cat([random_padding, key], dim=1)
        value = torch.cat([random_padding, value], dim=1)
    else:
        random_padding = torch.randn((1, batch_size, embed_dim))
        query = torch.cat([random_padding, query], dim=0)
        key = torch.cat([random_padding, key], dim=0)
        value = torch.cat([random_padding, value], dim=0)

    padding = torch.full((batch_size, 1), fill_value=True)
    key_padding_mask = torch.cat([padding, key_padding_mask], dim=1)

    if attn_mask is None:
        # Even when attn_mask is None, positions of key_padding_mask will be ignored
        # in attention weights.
        pass
    else:
        padding = torch.full((max_query_length, 1), fill_value=True)
        attn_mask = torch.cat([padding, attn_mask], dim=-1)
        padding = torch.full((1, max_key_length + 1), fill_value=False)
        attn_mask = torch.cat([padding, attn_mask], dim=-2)

    padded_rotary_output, padded_rotary_attn_weights = rotary_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )

    if batch_first:
        _, padded_rotary_output = torch.split(padded_rotary_output, [1, max_query_length], dim=1)
    else:
        _, padded_rotary_output = torch.split(padded_rotary_output, [1, max_query_length], dim=0)

    allclose(padded_rotary_output, rotary_output, atol=1e-7)

    if need_weights:
        _, padded_rotary_attn_weights = torch.split(
            padded_rotary_attn_weights, [1, max_query_length], dim=-2
        )
        _, padded_rotary_attn_weights = torch.split(
            padded_rotary_attn_weights, [1, max_key_length], dim=-1
        )

        allclose(padded_rotary_attn_weights, rotary_attn_weights, atol=1e-6)

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size,
        max_query_length,
        max_key_length,
        embed_dim,
        kdim=kdim,
        vdim=vdim,
        batch_first=batch_first,
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    key_padding_mask, attn_mask = create_padding_masks(query_length, key_length)

    if not use_attn_mask:
        attn_mask = None

    rotary_mha = PartialRotaryPositionalMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        share_heads=share_heads,
        fraction=fraction,
        batch_first=batch_first,
    )

    rotary_output, rotary_attn_weights = rotary_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=need_weights,
    )

    if batch_first:
        assert rotary_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert rotary_output.size() == (max_query_length, batch_size, embed_dim)

    if need_weights:
        assert rotary_attn_weights.size() == (batch_size, max_query_length, max_key_length)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("use_attn_mask", [True, False])
@pytest.mark.parametrize("need_weights", [True, False])
@pytest.mark.parametrize("average_attn_weights", [True, False])
def test_sliding_window_attn(
    bias: bool,
    batch_first: bool,
    use_attn_mask: bool,
    need_weights: bool,
    average_attn_weights: bool,
) -> None:
    torch.manual_seed(0)

    batch_size = 3
    max_query_length, max_key_length = 12, 10
    embed_dim = 16
    num_heads = 4
    window_size = 2

    (query, key, value), (query_length, key_length) = create_qkv(
        batch_size, max_query_length, max_key_length, embed_dim, batch_first=batch_first
    )
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    if use_attn_mask:
        key_padding_mask, _ = create_padding_masks(query_length, key_length)
    else:
        key_padding_mask = None

    mha = nn.MultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        batch_first=batch_first,
    )
    swa_mha = SlidingWindowMultiheadAttention(
        embed_dim,
        num_heads,
        bias=bias,
        window_size=window_size,
        batch_first=batch_first,
    )

    swa_mha.eval()

    swa_output, swa_attn_weights = swa_mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        need_weights=need_weights,
        average_attn_weights=average_attn_weights,
    )

    if batch_first:
        assert swa_output.size() == (batch_size, max_query_length, embed_dim)
    else:
        assert swa_output.size() == (max_query_length, batch_size, embed_dim)

    mha.load_state_dict(swa_mha.state_dict())
    mha.eval()

    # attention mask for sliding window
    query_indices = torch.arange(max_query_length)
    key_indices = torch.arange(max_key_length)
    diagonal_attn_mask = torch.abs(key_indices - query_indices.unsqueeze(dim=-1)) > window_size

    if use_attn_mask:
        attn_mask = diagonal_attn_mask.expand(batch_size, -1, -1)
        attn_mask = attn_mask | key_padding_mask.unsqueeze(dim=-2)
        attn_mask = attn_mask.repeat_interleave(num_heads, dim=0)
    else:
        attn_mask = diagonal_attn_mask

    output, attn_weights = mha(
        query,
        key,
        value,
        key_padding_mask=key_padding_mask,
        attn_mask=attn_mask,
        need_weights=need_weights,
        average_attn_weights=average_attn_weights,
    )

    if use_attn_mask:
        key_padding_mask = key_padding_mask.view(batch_size, 1, max_key_length)
        padding_mask = key_padding_mask | diagonal_attn_mask
    else:
        padding_mask = diagonal_attn_mask.expand(batch_size, -1, -1)

    non_padding_mask = torch.logical_not(padding_mask)
    padding_mask = non_padding_mask.sum(dim=-1) == 0

    if not batch_first:
        padding_mask = padding_mask.transpose(0, 1)

    # ignore positions where all attention weights are masked
    swa_output = swa_output.masked_fill(padding_mask.unsqueeze(dim=-1), 0)
    output = output.masked_fill(padding_mask.unsqueeze(dim=-1), 0)

    allclose(swa_output, output, atol=1e-7)

    if need_weights:
        if not batch_first:
            padding_mask = padding_mask.transpose(0, 1)

        if average_attn_weights:
            padding_mask = padding_mask.view(batch_size, max_query_length, 1)
        else:
            padding_mask = padding_mask.view(batch_size, 1, max_query_length, 1)

        swa_attn_weights = swa_attn_weights.masked_fill(padding_mask, 0)
        attn_weights = attn_weights.masked_fill(padding_mask, 0)

        allclose(swa_attn_weights, attn_weights, atol=1e-7)


@pytest.mark.skipif(
    not hasattr(torch.nn.functional, "scaled_dot_product_attention"),
    reason="torch >= 2.0 is required.",
)
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("need_weights", [True, False])
@pytest.mark.parametrize("use_masks", [True, False])
@pytest.mark.parametrize(
    "attention_class", [ExclusiveMultiheadAttention, RotaryPositionalExclusiveMultiheadAttention]
)
def test_causal_exclusive_attention(batch_first, need_weights, use_masks, attention_class):
    torch.manual_seed(0)

    module = attention_class(8, 2, batch_first=batch_first)
    shape = (2, 4, 8) if batch_first else (4, 2, 8)
    query, key, value = (torch.randn(shape) for _ in range(3))
    causal_mask = torch.ones(4, 4, dtype=torch.bool).triu(1)
    attn_mask = None
    padding_mask = None
    reference_mask = causal_mask

    module.eval()

    if use_masks:
        attn_mask = torch.zeros(4, 4, dtype=torch.bool)
        attn_mask[-1, 1] = True
        reference_mask = causal_mask | attn_mask
        padding_mask = torch.zeros(2, 4, dtype=torch.bool)
        padding_mask[0, -1] = True

    expected, expected_weights = module(
        query,
        key,
        value,
        attn_mask=reference_mask,
        key_padding_mask=padding_mask,
        need_weights=True,
        average_attn_weights=False,
    )
    actual, weights = module(
        query,
        key,
        value,
        attn_mask=attn_mask,
        key_padding_mask=padding_mask,
        need_weights=need_weights,
        average_attn_weights=False,
        is_causal=True,
    )

    allclose(actual, expected, atol=1e-6)

    if need_weights:
        allclose(weights, expected_weights, atol=1e-6)
        assert torch.count_nonzero(weights.masked_select(causal_mask)) == 0
    else:
        assert weights is None

    # Changing future keys and values must not affect earlier outputs.
    future_key, future_value = key.clone(), value.clone()

    if batch_first:
        future_key[:, -1] += 10
        future_value[:, -1] += 10
    else:
        future_key[-1] += 10
        future_value[-1] += 10

    changed, _ = module(query, future_key, future_value, need_weights=need_weights, is_causal=True)
    original, _ = module(query, key, value, need_weights=need_weights, is_causal=True)

    if batch_first:
        allclose(changed[:, :-1], original[:, :-1], atol=1e-6)
    else:
        allclose(changed[:-1], original[:-1], atol=1e-6)


@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("share_heads", [True, False])
@pytest.mark.parametrize("need_weights", [True, False])
def test_rotary_positional_exclusive_attn(batch_first, share_heads, need_weights):
    torch.manual_seed(0)

    module = RotaryPositionalExclusiveMultiheadAttention(
        8, 2, batch_first=batch_first, share_heads=share_heads
    )
    reference = RotaryPositionalMultiheadAttention(8, 2, batch_first=True, share_heads=share_heads)
    reference.load_state_dict(module.state_dict())

    with torch.no_grad():
        reference.out_proj.weight.copy_(torch.eye(8))
        reference.out_proj.bias.zero_()

    query, key, value = (torch.randn(2, 4, 8) for _ in range(3))
    attended, expected_weights = reference(query, key, value, average_attn_weights=False)
    projected_value = F.linear(value, module.in_proj_weight[16:], module.in_proj_bias[16:])
    direction = F.normalize(projected_value.reshape(2, 4, 2, 4), dim=-1)
    attended = attended.reshape(2, 4, 2, 4)
    component = (attended * direction).sum(dim=-1, keepdim=True)
    expected = module.out_proj((attended - component * direction).reshape(2, 4, 8))

    if not batch_first:
        query, key, value = (x.transpose(0, 1) for x in (query, key, value))
        expected = expected.transpose(0, 1)

    actual, weights = module(
        query, key, value, need_weights=need_weights, average_attn_weights=False
    )

    allclose(actual, expected, atol=1e-6)

    if need_weights:
        allclose(weights, expected_weights, atol=1e-6)
    else:
        assert weights is None


@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("lengths", [(3, 5, 5), (1, 5, 5), (3, 1, 1), (3, 3, 2)])
def test_rotary_positional_exclusive_attn_invalid_lengths(batch_first, lengths):
    module = RotaryPositionalExclusiveMultiheadAttention(8, 2, batch_first=batch_first)
    inputs = [torch.randn(2, length, 8) for length in lengths]

    if not batch_first:
        inputs = [x.transpose(0, 1) for x in inputs]

    with pytest.raises(ValueError, match="same sequence length"):
        module(*inputs)


def create_qkv(
    batch_size: int,
    max_query_length: int,
    max_key_length: int,
    embed_dim: int,
    kdim: Optional[int] = None,
    vdim: Optional[int] = None,
    batch_first: bool = False,
) -> Tuple[
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.LongTensor, torch.LongTensor]
]:
    if kdim is None:
        kdim = embed_dim

    if vdim is None:
        vdim = embed_dim

    query_length = torch.randint(max_query_length // 2, max_query_length, (batch_size,))
    max_query_length = torch.max(query_length).item()
    key_length = torch.randint(max_key_length // 2, max_key_length, (batch_size,))
    max_key_length = torch.max(key_length).item()

    query = torch.randn(max_query_length, batch_size, embed_dim)
    key = torch.randn(max_key_length, batch_size, embed_dim)
    value = torch.randn(max_key_length, batch_size, embed_dim)

    if batch_first:
        query = query.transpose(1, 0)
        key = key.transpose(1, 0)
        value = value.transpose(1, 0)

    return (query, key, value), (query_length, key_length)


def create_padding_masks(
    query_length: torch.LongTensor,
    key_length: torch.LongTensor,
) -> Tuple[torch.BoolTensor, torch.BoolTensor]:
    max_query_length = torch.max(query_length).item()
    max_key_length = torch.max(key_length).item()

    query_pos_indices = torch.arange(max_query_length)
    key_pos_indices = torch.arange(max_key_length)
    key_padding_mask = key_pos_indices >= key_length.unsqueeze(dim=-1)

    if max_query_length > max_key_length:
        attn_mask = key_pos_indices > query_pos_indices.unsqueeze(dim=-1)
    else:
        attn_mask = key_pos_indices < query_pos_indices.unsqueeze(dim=-1)
        attn_mask = torch.flip(attn_mask, dims=(-2, -1))

    return key_padding_mask, attn_mask
