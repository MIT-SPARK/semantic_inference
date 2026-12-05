import numpy as np
import pytest
import torch

from semantic_inference.models import SiglipEncoder


@pytest.fixture(params=["Siglip", "Siglip2"])
def encoder(request, tmp_path):
    hf = pytest.importorskip("transformers")
    family = request.param
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<unk>": 0, "<pad>": 1, "chair": 2, "table": 3}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        model_input_names=["input_ids", "attention_mask"],
    )
    layers = dict(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2
    )
    config = getattr(hf, family + "Config")(
        text_config={**layers, "vocab_size": 4, "max_position_embeddings": 8},
        vision_config={**layers, "image_size": 16, "patch_size": 16},
    )
    model = getattr(hf, family + "Model")(config)
    model.save_pretrained(tmp_path)
    image = getattr(hf, family + "ImageProcessor")(size={"height": 16, "width": 16})
    processor = getattr(hf, family + "Processor")(image, tokenizer)
    processor.save_pretrained(tmp_path)
    return SiglipEncoder(tmp_path)


def test_siglip_rgb_and_prompt_batches(encoder):
    red = np.full((16, 16, 3), [255, 0, 0], dtype=np.uint8)
    blue = np.full((16, 16, 3), [0, 0, 255], dtype=np.uint8)
    images = encoder.embed_image([red, blue])
    prompts = encoder.embed_text(["chair", "chair table"])
    assert images.shape == prompts.shape == (2, 16)
    assert images.dtype == prompts.dtype == torch.float32
    torch.testing.assert_close(images.norm(dim=-1), torch.ones(2))
    torch.testing.assert_close(prompts.norm(dim=-1), torch.ones(2))
    assert not torch.allclose(images[0], images[1])
    assert not torch.allclose(prompts[0], prompts[1])
    torch.testing.assert_close(encoder(red)[0], images[0])
    torch.testing.assert_close(encoder.embed_text("chair")[0], prompts[0])


def test_siglip_truncates_prompts_to_the_model_context(encoder):
    long_prompt = "chair " * 20
    truncated = "chair " * 8
    torch.testing.assert_close(
        encoder.embed_text(long_prompt), encoder.embed_text(truncated)
    )
