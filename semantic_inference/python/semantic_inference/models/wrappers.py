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
"""Model wrappers for image segmentation."""

import dataclasses
import pathlib

import cv2
import einops
import numpy as np
import torch
import torch.nn as nn
import torchvision
from spark_config import Config, register_config
from torchvision.ops import box_convert
from torchvision.transforms import InterpolationMode, v2

from semantic_inference.misc import models_path
from semantic_inference.models.patch_extractor import (
    center_crop,
    get_image_preprocessor,
)


class FastSAMSegmentation(nn.Module):
    """Fast SAM wrapper."""

    def __init__(self, config, verbose=False):
        """Load Fast SAM."""
        super().__init__()
        from ultralytics import FastSAM

        self.config = config
        self.verbose = verbose
        self.sam = FastSAM(config.model_name)

    @classmethod
    def construct(cls, **kwargs):
        """Load model from configuration dictionary."""
        config = FastSAMConfig()
        config.update(kwargs)
        return cls(config)

    def train(self, mode):
        """Don't pass train to underlying model."""
        pass

    def forward(self, img, device=None):
        """Segment image."""
        # TODO(nathan) resize?
        results = self.sam(
            source=img,
            device=device,
            retina_masks=True,
            imgsz=self.config.output_size,
            conf=self.config.confidence,
            iou=self.config.iou,
            verbose=self.verbose,
        )

        return results[0].masks.data.to(torch.bool), results[0].boxes.xyxy.to(
            torch.int32
        )


@register_config("segmentation", name="fastsam", constructor=FastSAMSegmentation)
@dataclasses.dataclass
class FastSAMConfig(Config):
    """Configuration for FastSAM."""

    model_name: str = "FastSAM-x.pt"
    confidence: float = 0.55
    iou: float = 0.85
    output_size: int = 736

    @classmethod
    def load(cls, filepath):
        """Load config from file."""
        return Config.load(cls, filepath)


class SAMSegmentation(nn.Module):
    """SAM wrapper."""

    def __init__(self, config):
        """Load SAM."""
        super().__init__()
        import segment_anything as sam

        self.config = config

        weight_path = models_path() / config.model_name
        model = sam.sam_model_registry["vit_h"](checkpoint=str(weight_path))
        self.sam = sam.SamAutomaticMaskGenerator(
            model=model,
            points_per_side=self.config.points_per_side,
            points_per_batch=self.config.points_per_batch,
            pred_iou_thresh=self.config.pred_iou_thresh,
            stability_score_thresh=self.config.stability_score_thresh,
            crop_n_layers=self.config.crop_n_layers,
            min_mask_region_area=self.config.min_mask_region_area,
        )

    @classmethod
    def construct(cls, **kwargs):
        """Load model from configuration dictionary."""
        config = SAMConfig()
        config.update(kwargs)
        return cls(config)

    def forward(self, img):
        """
        Segment image.

        Args:
            img (np.ndarray): uint8 image in [H, W, C] order

        Returns
            Tuple[torch.Tensor, torch.Tensor]: Masks and bounding boxes
        """
        results = self.sam.generate(img)
        N = len(results)
        masks = torch.zeros((N, img.shape[0], img.shape[1]), dtype=torch.bool)
        b_xywh = torch.zeros((N, 4), dtype=torch.float32)
        for idx, r in enumerate(results):
            masks[idx] = torch.from_numpy(r["segmentation"])
            b_xywh[idx] = torch.tensor(r["bbox"])

        return masks, torchvision.ops.box_convert(b_xywh, "xywh", "xyxy")


@register_config("segmentation", name="sam", constructor=SAMSegmentation)
@dataclasses.dataclass
class SAMConfig(Config):
    """Configuration for FastSAM."""

    model_name = "sam_vit_h_4b8939.pth"
    points_per_side: int = 12
    points_per_batch: int = 144
    pred_iou_thresh: float = 0.88
    stability_score_thresh: float = 0.95
    crop_n_layers: int = 0
    min_mask_region_area: int = 100

    @classmethod
    def load(cls, filepath):
        """Load config from file."""
        return Config.load(cls, filepath)


class DenseFeatures(nn.Module):
    """Module to compute dense features per mask."""

    def __init__(self, model_name):
        """Load f3rm module."""
        super().__init__()
        from f3rm.features.clip import clip as f3rm_clip

        self.model_name = model_name
        self.model, self.preprocess = f3rm_clip.load(model_name)
        print(self.preprocess)

    def get_output_dims(self, h_in, w_in):
        """Compute output dimensions."""
        # from https://github.com/f3rm/f3rm/blob/main/f3rm/features/clip_extract.py
        if self.model_name.startswith("ViT"):
            h_out = h_in // self.model.visual.patch_size
            w_out = w_in // self.model.visual.patch_size
            return h_out, w_out

        if self.model_name.startswith("RN"):
            h_out = max(h_in / w_in, 1.0) * self.model.visual.attnpool.spacial_dim
            w_out = max(w_in / h_in, 1.0) * self.model.visual.attnpool.spacial_dim
            return int(h_out), int(w_out)

        raise ValueError(f"unknown clip model: {self.model_name}")

    def forward(self, img):
        """Compute dense clip embeddings for image."""
        embeddings = self.model.get_patch_encodings(img.unsqueeze(0))
        h_in, w_in = img.size()[-2:]
        h_out, w_out = self.get_output_dims(h_in, w_in)
        return einops.rearrange(embeddings, "b (h w) c -> b h w c", h=h_out, w=w_out)


class ClipWrapper(nn.Module):
    """Quick wrapper around clip to simplifiy interface for encoding images."""

    def __init__(self, config):
        """Load the visual encoder for CLIP."""
        super().__init__()
        import clip

        self.config = config
        self.model, self._transform = clip.load(config.model_name)
        self._canary_param = nn.Parameter(torch.empty(0))
        self._tokenize = clip.tokenize
        self._preprocess = get_image_preprocessor(self.input_size)

    @torch.no_grad()
    def forward(self, imgs):
        """Encode multiple images (without transformation)."""
        # TODO(nathan) think about validation
        return self.model.visual(imgs.to(self.model.dtype))

    @classmethod
    def construct(cls, **kwargs):
        """Load model from configuration dictionary."""
        config = ClipConfig()
        config.update(kwargs)
        return cls(config)

    @property
    def model_name(self):
        """Get current model name."""
        return self.config.model_name

    @property
    def input_size(self):
        """Get input patch size for clip."""
        return self.model.visual.input_resolution

    @property
    def device(self):
        """Get current model device."""
        return self._canary_param.device

    def get_dense_encoder(self):
        """Get corresponding dense encoder."""
        return DenseFeatures(self.model_name)

    @torch.no_grad()
    def embed_text(self, text):
        """Encode text."""
        tokens = self._tokenize(text).to(self.device)
        return self.model.encode_text(tokens)

    @torch.no_grad()
    def embed_image(self, image):
        """Encode one RGB uint8 image using tensor preprocessing."""
        img = torch.as_tensor(image, device=self.device).permute(2, 0, 1)
        img = center_crop(self._preprocess(img), self.input_size)
        return self(img.unsqueeze(0))


@register_config("clip", name="clip", constructor=ClipWrapper)
@dataclasses.dataclass
class ClipConfig(Config):
    """Configuration for OpenCLIP."""

    model_name: str = "ViT-L/14"

    @classmethod
    def load(cls, filepath):
        """Load config from file."""
        return Config.load(cls, filepath)


@register_config("embedding", name="clip", constructor=ClipWrapper)
@dataclasses.dataclass
class ClipEmbeddingConfig(ClipConfig):
    """CLIP configuration for whole-image and text embeddings."""


class OpenClipWrapper(nn.Module):
    """Quick wrapper around openclip to simplifiy image encoding interface."""

    def __init__(self, config):
        """Load the visual encoder for OpenCLIP."""
        super().__init__()
        import open_clip

        self.config = config
        self.model = open_clip.create_model(
            config.model_name, pretrained=config.pretrained
        )
        self._canary_param = nn.Parameter(torch.empty(0))
        self._tokenize = open_clip.get_tokenizer(config.model_name)

    @classmethod
    def construct(cls, **kwargs):
        """Load model from configuration dictionary."""
        config = OpenClipConfig()
        config.update(kwargs)
        return cls(config)

    def forward(self, imgs):
        """Encode multiple images (without transformation)."""
        return self.model.encode_image(imgs)

    @property
    def input_size(self):
        """Get input patch size for clip."""
        return self.model.visual.image_size[0]

    @property
    def model_name(self):
        """Get current model name."""
        return self.config.model_name

    @property
    def device(self):
        """Get current model device."""
        return self._canary_param.device

    def get_dense_encoder(self):
        """Get corresponding dense encoder."""
        return None

    @torch.no_grad()
    def embed_text(self, text):
        """Encode text."""
        tokens = self._tokenize(text).to(self.device)
        return self.model.encode_text(tokens)

    @torch.no_grad()
    def embed_image(self, image):
        """Encode one RGB uint8 image using tensor preprocessing."""
        from open_clip.transform import center_crop_or_pad

        img = torch.as_tensor(image, device=self.device).permute(2, 0, 1)
        cfg = self.model.visual.preprocess_cfg
        target = cfg["size"]
        target = (target, target) if isinstance(target, int) else target
        if cfg["resize_mode"] == "squash":
            size = target
        elif cfg["resize_mode"] == "shortest" and target[0] == target[1]:
            size = target[0]
        else:
            ratios = [d / t for d, t in zip(img.shape[-2:], target)]
            ratio = max(ratios) if cfg["resize_mode"] == "longest" else min(ratios)
            size = [round(d / ratio) for d in img.shape[-2:]]

        mode = "bilinear" if cfg["interpolation"] == "bilinear" else "bicubic"
        mode = InterpolationMode[mode.upper()]
        img = v2.functional.resize(img, size, interpolation=mode, antialias=True)
        img = center_crop_or_pad(img, target, fill=cfg["fill_color"])
        img = v2.functional.to_dtype(img, torch.float32, scale=True)
        img = v2.functional.normalize(img, cfg["mean"], cfg["std"])
        return self(img.unsqueeze(0))


@register_config("clip", name="open_clip", constructor=OpenClipWrapper)
@dataclasses.dataclass
class OpenClipConfig(Config):
    """Configuration for OpenCLIP."""

    model_name: str = "ViT-H/14"
    pretrained: str = "laion2B_s32B_b79K"

    @classmethod
    def load(cls, filepath):
        """Load config from file."""
        return Config.load(cls, filepath)


@register_config("embedding", name="open_clip", constructor=OpenClipWrapper)
@dataclasses.dataclass
class OpenClipEmbeddingConfig(OpenClipConfig):
    """OpenCLIP configuration for whole-image and text embeddings."""


class YoloInstanceSegmenterBase(nn.Module):
    """
    Base class for YOLO instance segmentation wrappers.

    Subclasses must assign self.model and its inference stride self._stride.
    """

    def __init__(self, config):
        """Store shared configuration."""
        import ultralytics

        super().__init__()

        ultralytics.settings.update({"weights_dir": str(models_path())})
        self.config = config

    def eval(self):
        """Override eval to avoid issues with yolo model."""
        self.model.model.eval()

    @property
    def category_names(self):
        """Get category names."""
        return [v for k, v in self.model.names.items()]

    def forward(self, img):
        """Segment a BGR image through Ultralytics' NumPy interface."""
        # Match Ultralytics' stride rounding without a warning on every frame.
        imgsz = [
            (size + self._stride - 1) // self._stride * self._stride
            for size in img.shape[:2]
        ]
        result = self.model(
            np.ascontiguousarray(img),
            conf=self.config.confidence_threshold,
            imgsz=imgsz,
            # Set True to maintain original image size for masks,
            # required for hydra, but slow down the model
            retina_masks=True,
            iou=self.config.overlap_merge_iou,
            verbose=False,
        )[0]  # assume batch size 1
        if result.masks is None:
            return None, None, None, None

        categories = result.boxes.cls.to(torch.int).cpu()  # int8
        masks = result.masks.data.to(torch.bool)
        boxes = result.boxes.xyxy.cpu()  # float32
        confidences = result.boxes.conf.cpu()  # float32

        # filter out small masks
        if self.config.min_segmentation_size > 0:
            mask_sizes = masks.sum(dim=(1, 2))  # number of pixels in each mask
            size_indices = mask_sizes > self.config.min_segmentation_size
            kept = size_indices.cpu()
            categories = categories[kept]
            masks = masks[size_indices]
            boxes = boxes[kept]
            confidences = confidences[kept]

        return categories, masks, boxes, confidences


@dataclasses.dataclass
class YoloInstanceSegmenterBaseConfig(Config):
    """Shared configuration for YOLO instance segmenters."""

    model_name: str = ""
    confidence_threshold: float = 0.25
    min_segmentation_size: int = 0  # number of pixels to filter out small masks
    overlap_merge_iou: float = 0.7  # merging overlapping object detection

    @classmethod
    def load(cls, filepath):
        """Load config from file."""
        return Config.load(cls, filepath)


class YolosegInstanceSegmenterWrapper(YoloInstanceSegmenterBase):
    """Yolov11 instance segmentation wrapper."""

    def __init__(self, config):
        """Load Yolov11 model."""
        import ultralytics

        super().__init__(config)
        self.model = ultralytics.YOLO(self.config.model_name)
        self._stride = max(int(self.model.model.stride.max()), 32)

    @classmethod
    def construct(cls, **kwargs):
        """Load model from configuration dictionary."""
        config = YolosegInstanceSegmenterConfig()
        config.update(kwargs)
        return cls(config)


@register_config(
    "instance_model", name="yolo-seg", constructor=YolosegInstanceSegmenterWrapper
)
@dataclasses.dataclass
class YolosegInstanceSegmenterConfig(YoloInstanceSegmenterBaseConfig):
    """Configuration for YOLO segmentation instance segmenter."""

    model_name: str = "yolo11n-seg.pt"


class YoloeInstanceSegmenterWrapper(YoloInstanceSegmenterBase):
    """Yoloe instance segmentation wrapper."""

    def __init__(self, config):
        import ultralytics

        if not config.text_prompt:
            raise ValueError("text_prompt is required!")

        super().__init__(config)
        self.model = ultralytics.YOLOE(self.config.model_name)
        self._stride = max(int(self.model.model.stride.max()), 32)
        self.model.set_classes(self.config.text_prompt)


@register_config(
    "instance_model", name="yoloe", constructor=YoloeInstanceSegmenterWrapper
)
@dataclasses.dataclass
class YoloeInstanceSegmenterConfig(YoloInstanceSegmenterBaseConfig):
    """Configuration for Yoloe instance segmenter."""

    model_name: str = "yoloe-26m-seg.pt"
    text_prompt: list[str] = dataclasses.field(default_factory=list)


class GDSam2InstanceSegmenterWrapper(nn.Module):
    """Grounded SAM 2 instance segmentation wrapper."""

    def __init__(self, config):
        """Load Grounded SAM 2 model."""
        super().__init__()
        from groundingdino.util.inference import load_model
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Enable TF32 for faster fp32 matrix ops on Ampere+ GPUs (Blackwell: major=10)
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.text_prompt = config.text_prompt
        self.multimask_output = config.multimask_output
        self.erosion = config.erosion
        self.erosion_kernel_size = config.erosion_kernel_size

        # hydra config pkg: only need relative path to the pkg installation dir
        sam2_model_config_path = (
            pathlib.Path("configs") / "sam2.1" / config.sam2_model_config
        )
        sam2_checkpoint_path = models_path() / config.sam2_checkpoint
        grounding_dino_config_path = (
            models_path() / "gdsam2_config" / config.grounding_dino_config
        )
        grounding_dino_checkpoint_path = (
            models_path() / config.grounding_dino_checkpoint
        )

        # build SAM2 image predictor
        self.sam2_model = build_sam2(sam2_model_config_path, sam2_checkpoint_path)
        self.sam2_predictor = SAM2ImagePredictor(self.sam2_model)

        # build grounding dino model
        self.grounding_model = load_model(
            model_config_path=grounding_dino_config_path,
            model_checkpoint_path=grounding_dino_checkpoint_path,
            device=self.device,
        )

        # convert text prompt to category names
        self.category_names = self.text_prompt.lower().split(". ")
        self.category_names = [
            cat.strip() for cat in self.category_names if len(cat.strip()) > 0
        ]
        self.category_names[-1] = self.category_names[-1].rstrip(
            "."
        )  # remove the last dot if any

    def preprocess_image(self, img):
        """Preprocess image for Grounded SAM 2.
        Input:
            - img np.ndarray (H, W, C) uint8
        Output:
            - image_transformed torch.Tensor (C, H, W) float32
        """
        import groundingdino.datasets.transforms as T

        transform = T.Compose(
            [
                T.RandomResize([800], max_size=1333),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        pil_img = torchvision.transforms.ToPILImage()(img)
        image_transformed, _ = transform(pil_img, None)
        return image_transformed

    @classmethod
    def construct(cls, **kwargs):
        """Load model from configuration dictionary."""
        config = GDSam2InstanceSegmenterConfig()
        config.update(kwargs)
        return cls(config)

    def forward(self, img):
        """Segment image."""
        from groundingdino.util.inference import predict

        # Grounding DINO and SAM 2 consume RGB images.
        img = img[:, :, ::-1].copy()
        img_transformed = self.preprocess_image(img)

        # gdino prediction
        boxes, confidences, labels = predict(
            model=self.grounding_model,
            image=img_transformed,
            caption=self.text_prompt,
            box_threshold=self.config.box_threshold,
            text_threshold=self.config.text_threshold,
            device=self.device,
        )

        # if nothing detected
        if boxes.shape[0] == 0:
            return None, None, None, None

        # process the box prompt for SAM 2
        h, w, _ = img.shape
        boxes = boxes * torch.Tensor([w, h, w, h])
        input_boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()

        """
        Below is the comment from the official sam2 demo:
        FIXME: figure how does this influence the G-DINO model
        torch.autocast(device_type=self.device.type, dtype=torch.bfloat16).__enter__()
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
            # turn on tfloat32 for Ampere GPUs
            (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        """

        # SAM2 predicts mask — bfloat16 autocast scoped to SAM2 only (leaves GD in fp32)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            self.sam2_predictor.set_image(img)
            masks, scores, logits = self.sam2_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_boxes,
                multimask_output=self.multimask_output,
            )

        # Sample best according to scores if multimask output
        if self.multimask_output:
            best = np.argmax(scores, axis=1)
            masks = masks[np.arange(masks.shape[0]), best]

        # convert the shape to (n, H, W)
        if masks.ndim == 4:
            masks = masks.squeeze(1)

        # If needed, apply erosion to masks
        if self.erosion:
            kernel = np.ones(
                (self.config.erosion_kernel_size, self.config.erosion_kernel_size),
                np.uint8,
            )
            for i in range(masks.shape[0]):
                masks[i] = cv2.erode(masks[i].astype(np.uint8), kernel, iterations=1)

        # convert string labels to indexes based on the text prompt
        categories = []
        for label in labels:
            label_str = label.lower()
            if label_str in self.category_names:
                label_indx = self.category_names.index(label_str)
            else:
                label_indx = -1  # unknown
            categories.append(label_indx)
        categories = torch.tensor(categories)

        # convert masks to boolean
        masks = masks.astype(bool)
        masks = torch.tensor(masks)

        # use xyxy boxes
        boxes = torch.tensor(input_boxes)

        return categories, masks, boxes, confidences


@register_config(
    "instance_model", name="gdsam2", constructor=GDSam2InstanceSegmenterWrapper
)
@dataclasses.dataclass
class GDSam2InstanceSegmenterConfig(Config):
    """Configuration for Grounded SAM 2 instance segmenter."""

    text_prompt: str = "car. tire."
    sam2_checkpoint: str = "sam2.1_hiera_large.pt"
    sam2_model_config: str = "sam2.1_hiera_l.yaml"
    grounding_dino_config: str = "GroundingDINO_SwinT_OGC.py"
    grounding_dino_checkpoint: str = "groundingdino_swint_ogc.pth"
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    multimask_output: bool = False
    erosion: bool = False
    erosion_kernel_size: int = 5

    @classmethod
    def load(cls, filepath):
        """Load config from file."""
        return Config.load(cls, filepath)
