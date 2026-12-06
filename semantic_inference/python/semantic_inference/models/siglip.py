# BSD 3-Clause License
#
# Copyright (c) 2021-2024, Massachusetts Institute of Technology.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
"""SigLIP image and text embeddings."""

from dataclasses import dataclass

import torch
from spark_config import Config, register_config


class SiglipEncoder(torch.nn.Module):
    """Encode images and text using a local SigLIP or SigLIP2 snapshot."""

    def __init__(self, model_path):
        super().__init__()
        from transformers import AutoModel, AutoProcessor

        self.model = AutoModel.from_pretrained(model_path, local_files_only=True).eval()
        self.processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True, use_fast=True
        )

    @torch.inference_mode()
    def forward(self, images):
        """Return normalized float32 features with shape (batch size, feature size)."""
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = inputs.to(device=self.model.device, dtype=self.model.dtype)
        features = self.model.get_image_features(**inputs).float()
        return torch.nn.functional.normalize(features, dim=-1)

    embed_image = forward

    @torch.inference_mode()
    def embed_text(self, text):
        """Return normalized float32 features for one prompt or a batch."""
        inputs = self.processor(
            text=text,
            padding="max_length",
            truncation=True,
            max_length=self.model.config.text_config.max_position_embeddings,
            return_tensors="pt",
        ).to(self.model.device)
        features = self.model.get_text_features(**inputs).float()
        return torch.nn.functional.normalize(features, dim=-1)


@register_config(
    "embedding", name="siglip", constructor=lambda cfg: SiglipEncoder(cfg.model_name)
)
@dataclass
class SiglipConfig(Config):
    """Configuration for a local SigLIP or SigLIP2 snapshot."""

    model_name: str = ""
