# Image embeddings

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
```

The encoder accepts a PIL image, an RGB uint8 NumPy array, or a list of either for a
batch. It applies the snapshot's image preprocessing and returns an L2-normalized
float32 tensor with shape `(batch_size, feature_size)` on the model's device.
The snapshot must be available locally; loading does not download weights.
