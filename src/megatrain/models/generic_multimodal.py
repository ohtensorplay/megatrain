# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Day-0 Multimodal (Vision + Video + Audio + Omni) training model for megaTrain.

Composes :class:`GenericCausalLMForTraining` with the pure-TensorPlay SSOT
:class:`~megainfer.contracts.multimodal_modules.UniversalVisionTower` and
:class:`~megainfer.contracts.multimodal_modules.UniversalAudioTower` from
``megainfer.contracts`` — zero code duplication and zero serving-runtime imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tensorplay as tp
import tensorplay.nn as nn
from megainfer.contracts.multimodal import MultimodalGeometry
from megainfer.contracts.multimodal_modules import (
    UniversalAudioTower,
    UniversalVisionTower,
    load_multimodal_safetensors,
)

from megatrain.models.generic_causal_lm import (
    GenericCausalLMForTraining,
    GenericTrainingModelError,
)


def _replace_media_embeddings(
    text_embeds: tp.Tensor,
    input_ids: tp.Tensor,
    *,
    token_id: int,
    media_embeds: tp.Tensor,
) -> tp.Tensor:
    """Autograd-safe replacement of ``token_id`` rows with ``media_embeds``.

    Uses slice concatenation along the sequence axis so gradients flow cleanly
    into both ``media_embeds`` (projector & vision/audio towers) and untouched
    text embeddings without in-place autograd mutations.
    """

    bsz, seq_len, hidden = text_embeds.shape
    flat_media = media_embeds.reshape(-1, hidden).to(
        device=text_embeds.device, dtype=text_embeds.dtype
    )
    media_cursor = 0
    rows_out: list[tp.Tensor] = []
    for b in range(bsz):
        ids_list = input_ids[b].tolist()
        chunks: list[tp.Tensor] = []
        pos = 0
        while pos < seq_len:
            if ids_list[pos] == token_id:
                run_end = pos
                while run_end < seq_len and ids_list[run_end] == token_id:
                    run_end += 1
                run_len = run_end - pos
                chunks.append(flat_media[media_cursor : media_cursor + run_len])
                media_cursor += run_len
                pos = run_end
            else:
                run_end = pos
                while run_end < seq_len and ids_list[run_end] != token_id:
                    run_end += 1
                chunks.append(text_embeds[b, pos:run_end])
                pos = run_end
        rows_out.append(tp.cat(chunks, dim=0))
    if media_cursor != int(flat_media.shape[0]):
        raise GenericTrainingModelError(
            f"media token count mismatch: prompt had {media_cursor} placeholders "
            f"for token_id={token_id}, got {int(flat_media.shape[0])} embeddings"
        )
    return tp.stack(rows_out, dim=0)


class GenericMultimodalLMForTraining(nn.Module):
    """End-to-end differentiable Day-0 VLM / Audio-LM / Omni trainer model."""

    def __init__(
        self,
        language_model: GenericCausalLMForTraining,
        mm_geometry: MultimodalGeometry,
        *,
        device: Any = "cuda",
        dtype: Any = tp.bfloat16,
    ) -> None:
        super().__init__()
        self.language_model = language_model
        self.mm_geometry = mm_geometry
        self.config = language_model.config
        self.device = tp.device(device)
        self.dtype = dtype
        self.vision_tower: UniversalVisionTower | None = (
            UniversalVisionTower(
                mm_geometry.vision,
                device=self.device,
                dtype=dtype,
                requires_grad=True,
            )
            if mm_geometry.vision is not None
            else None
        )
        self.audio_tower: UniversalAudioTower | None = (
            UniversalAudioTower(
                mm_geometry.audio,
                device=self.device,
                dtype=dtype,
                requires_grad=True,
            )
            if mm_geometry.audio is not None
            else None
        )

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: Any = "cuda",
        dtype: Any = tp.bfloat16,
    ) -> tuple[GenericMultimodalLMForTraining, dict[str, int]]:
        root = Path(model_path)
        pkg_dir = root if root.is_dir() else root.parent
        lm, text_report = GenericCausalLMForTraining.from_pretrained(
            pkg_dir, device=device, dtype=dtype
        )
        mm = MultimodalGeometry.from_checkpoint(pkg_dir, text_hidden_size=lm.config.hidden_size)
        if mm is None or not mm.is_multimodal:
            raise GenericTrainingModelError(
                f"checkpoint at {pkg_dir} does not declare vision_config or audio_config"
            )
        model = cls(lm, mm, device=device, dtype=dtype)
        prefixes: list[str] = []
        if mm.vision is not None:
            prefixes.extend((mm.vision.vision_prefix, mm.vision.projector_prefix))
        if mm.audio is not None:
            prefixes.extend((mm.audio.audio_prefix, mm.audio.projector_prefix))
        mm_tensors = load_multimodal_safetensors(pkg_dir, prefixes)
        vision_loaded = (
            model.vision_tower.load_hf_tensors(mm_tensors) if model.vision_tower is not None else 0
        )
        audio_loaded = (
            model.audio_tower.load_hf_tensors(mm_tensors) if model.audio_tower is not None else 0
        )
        report = dict(text_report)
        report["vision_loaded"] = vision_loaded
        report["audio_loaded"] = audio_loaded
        return model, report

    def freeze_vision_encoder(self, *, keep_projector_trainable: bool = True) -> None:
        if self.vision_tower is None:
            return
        for p in self.vision_tower.parameters():
            p.requires_grad_(False)
        if keep_projector_trainable:
            for p in self.vision_tower.projector.parameters():
                p.requires_grad_(True)

    def freeze_audio_encoder(self, *, keep_projector_trainable: bool = True) -> None:
        if self.audio_tower is None:
            return
        for p in self.audio_tower.parameters():
            p.requires_grad_(False)
        if keep_projector_trainable:
            for p in self.audio_tower.projector.parameters():
                p.requires_grad_(True)

    def forward(
        self,
        batch: Any,
        attention_mask: tp.Tensor | None = None,
        *,
        pixel_values: tp.Tensor | None = None,
        grid_thw: tp.Tensor | None = None,
        image_token_id: int | None = None,
        audio_features: tp.Tensor | None = None,
        audio_lengths: Sequence[int] | None = None,
        audio_token_id: int | None = None,
    ) -> tp.Tensor:
        if hasattr(batch, "input_ids"):
            input_ids = batch.input_ids
            mask = getattr(batch, "attention_mask", attention_mask)
            if pixel_values is None:
                pixel_values = getattr(batch, "pixel_values", None)
            if grid_thw is None:
                grid_thw = getattr(batch, "grid_thw", None)
            if audio_features is None:
                audio_features = getattr(batch, "audio_features", None)
            if audio_lengths is None:
                audio_lengths = getattr(batch, "audio_lengths", None)
        else:
            input_ids = batch
            mask = attention_mask

        embeds = self.language_model.embed_tokens(input_ids)
        if pixel_values is not None:
            if self.vision_tower is None:
                raise GenericTrainingModelError("model has no vision_tower")
            img_tok = (
                image_token_id if image_token_id is not None else self.mm_geometry.image_token_id
            )
            if img_tok is None:
                raise GenericTrainingModelError(
                    "image_token_id is required when passing pixel_values"
                )
            v_embeds = self.vision_tower(pixel_values, grid_thw)
            embeds = _replace_media_embeddings(
                embeds, input_ids, token_id=img_tok, media_embeds=v_embeds
            )

        if audio_features is not None:
            if self.audio_tower is None:
                raise GenericTrainingModelError("model has no audio_tower")
            aud_tok = (
                audio_token_id if audio_token_id is not None else self.mm_geometry.audio_token_id
            )
            if aud_tok is None:
                raise GenericTrainingModelError(
                    "audio_token_id is required when passing audio_features"
                )
            a_embeds, _ = self.audio_tower(audio_features, audio_lengths)
            embeds = _replace_media_embeddings(
                embeds, input_ids, token_id=aud_tok, media_embeds=a_embeds
            )

        if self.config.embedding_multiplier != 1.0:
            embeds = embeds * self.config.embedding_multiplier
        return self.language_model(attention_mask=mask, inputs_embeds=embeds)

    def hf_named_tensors(self) -> dict[str, tp.Tensor]:
        """Export HF-canonical LLM + Vision + Audio tensors for live megaRL weight sync."""

        out = self.language_model.hf_named_tensors()
        if self.vision_tower is not None:
            for k, v in self.vision_tower.hf_named_tensors():
                out[k] = v.detach()
        if self.audio_tower is not None:
            for k, v in self.audio_tower.hf_named_tensors():
                out[k] = v.detach()
        return out


__all__ = ["GenericMultimodalLMForTraining"]
