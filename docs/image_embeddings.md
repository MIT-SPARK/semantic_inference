# Image and text embeddings

Install the SigLIP dependencies:

```bash
pip install './semantic_inference[siglip]'
```

Load a local SigLIP or SigLIP2 model snapshot and encode RGB images:

```python
from PIL import Image
from semantic_inference.models import SiglipEncoder

encoder = SiglipEncoder("/weights/siglip2-base-patch16-224").to("cuda").eval()
with Image.open("image.jpg") as image:
    features = encoder(image.convert("RGB"))

text_features = encoder.embed_text(["a chair", "a table"])
```

The encoder accepts a PIL image, an RGB uint8 NumPy array, or a list of either for a
batch. It applies the snapshot's image preprocessing and returns an L2-normalized
float32 tensor with shape `(batch_size, feature_size)` on the model's device.
Text embeddings use the same device, shape, and normalization. The snapshot must
include the model, image processor, and tokenizer files; loading downloads nothing.

## ROS nodes

Source your built workspace, then select the encoder and local snapshot:

```bash
ros2 launch semantic_inference_ros image_embedding_node.launch.yaml \
  encoder:=siglip model_name:=/weights/siglip2-base-patch16-224
ros2 launch semantic_inference_ros text_embedding_node.launch.yaml \
  encoder:=siglip model_name:=/weights/siglip2-base-patch16-224
```

Run either node as needed. Both default to the environment at
`~/.semantic_inference/env`; override it with `env_path:=/path/to/environment`.
Use `use_cuda:=false` for CPU execution. The default encoder remains `clip`;
`open_clip` is also supported.

The image node reads RGB images on `color/image_raw` and publishes stamped vectors
on `semantic/feature`. Both nodes provide the `semantic/embed` text service and
accept prompts on `semantic/embed/prompt`, publishing on `semantic/embed/feature`.
Use the same snapshot for image and text vectors that will be compared.
