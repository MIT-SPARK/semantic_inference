# Image and text embeddings

## Setup

For ROS, build the workspace and use a [Python environment with ROS support](open_set.md#installing).
Activate your environment, then run these commands from the repository root:

```bash
pip install './semantic_inference[siglip]'
hf download google/siglip2-base-patch16-224 --local-dir ~/.semantic_inference/siglip2
```

## Run with ROS

Source your workspace.
To publish an embedding for each image on `color/image_raw` to `semantic/feature`, run:

```bash
ros2 launch semantic_inference_ros image_embedding_node.launch.yaml \
  encoder:=siglip model_name:=$HOME/.semantic_inference/siglip2
```

To encode text without subscribing to images, run:

```bash
ros2 launch semantic_inference_ros text_embedding_node.launch.yaml \
  encoder:=siglip model_name:=$HOME/.semantic_inference/siglip2
```

Both nodes provide a text service.
Call it from another terminal:

```bash
ros2 service call /semantic/embed semantic_inference_msgs/srv/EncodeFeature \
  '{prompt: "a chair"}'
```

The launch files use `~/.semantic_inference/env` by default.
Set `env_path:=/path/to/environment` if you installed into another environment.
Add `use_cuda:=false` to run on CPU.
Use the same model for image and text embeddings that you want to compare.

## Use from Python

```python
from pathlib import Path

import imageio.v3 as iio

from semantic_inference.models import SiglipEncoder

encoder = SiglipEncoder(Path.home() / ".semantic_inference/siglip2").to("cuda")
image_features = encoder(iio.imread("image.jpg"))
text_features = encoder.embed_text(["a chair", "a table"])
```

Pass RGB uint8 images.
Each call returns one normalized vector per image or prompt.
