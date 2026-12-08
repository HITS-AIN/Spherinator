# Spherinator: Model Training

Spherinator provides representation learning using autoencoders to compress generic data to a
low-dimensional latent space. The primary model is a Variational Autoencoder (VAE) with a
**spherical latent space** based on a
[Power Spherical](https://github.com/nicola-decao/power_spherical) distribution, which is
particularly well-suited for the interactive visualization of high-dimensional data such as images,
spectra, point clouds, and cubes.

```{figure} assets/vae.svg
---
name: fig:vae
align: center
---
```

The encoder compresses the input into a location vector on the unit hypersphere and a concentration
scale. The decoder reconstructs the input from a sample drawn from that distribution. The
`VariationalEncoder` wraps any backbone encoder with two linear heads:

- **`fc_location`** — maps the backbone output to a unit-normalized location vector of dimension
  `z_dim`.
- **`fc_scale`** — maps the backbone output to a positive concentration scalar (via `softplus + 1`
  to avoid collapse).

## Installation

Spherinator can be installed via `pip`:

```bash
pip install spherinator
```

See the [installation guide](install.md) for more options, including `uv` and the developer setup.

## Training the model

Training requires a YAML configuration file that specifies the data, model architecture, and
training parameters. Multiple config files can be composed on the command line; later files
override earlier ones.

```bash
spherinator fit -c config.yaml
```

Individual arguments can be overridden inline:

```bash
spherinator fit -c config.yaml \
  --model.init_args.z_dim 16 \
  --trainer.devices [0,1] \
  --trainer.max_epochs 100
```

Configs can be **composed** by chaining multiple existing `-c` files. The committed
`experiments/illustris.yaml` is a complete example:

```bash
spherinator fit \
  -c experiments/illustris.yaml
```

Training can be resumed from a checkpoint:

```bash
spherinator fit -c config.yaml --ckpt_path path/to/checkpoint.ckpt
```

## DataModule

The `DataModule` loads data from [Apache Parquet](https://parquet.apache.org/) files, applies
optional per-column transforms, and feeds batches to the model. It is defined in the `data` section
of the YAML file.

```yaml
data:
  class_path: spherinator.data.DataModule
  init_args:
    path: ./data/illustris_SKIRT_synthetic_images/parquet-128
    columns:
      - name: data
        transform:
          class_path: torchvision.transforms.v2.Resize
          init_args:
            size: 224
    return_dict: False
    batch_size: 16
    shuffle: True
    num_workers: 4
```

| Parameter | Description |
|-----------|-------------|
| `path` | A Parquet file, a directory of Parquet files, a glob pattern (e.g. `data/*.parquet`), or a Hugging Face Hub dataset name |
| `columns` | List of columns to load; each entry may carry a `transform` |
| `return_dict` | If `True`, batches are dicts keyed by column name; defaults to `False`, returning the first column tensor directly |
| `sample_transform` | Optional callable applied to the whole sample after the column transforms; see [Stacking columns](#stacking-columns) |
| `batch_size` | Number of samples per mini-batch |
| `shuffle` | Shuffle the dataset each epoch |
| `num_workers` | Number of parallel data-loading workers |

For local Parquet data, a `<column>_shape` entry in the schema metadata (e.g. `data_shape: "(1,12)"`)
reshapes each sample of that column before its transform is applied.

Image columns stored as `{bytes, path}` structs (the Hugging Face `Image` layout, e.g. Parquet written
with pandas, polars or pyarrow without Hugging Face feature metadata) are decoded automatically for
local Parquet data. Each sample becomes a `(C, H, W)` float tensor scaled to [0, 1] before its shape
metadata and transform are applied.

A `transform` is any callable applied to a single sample. Besides `torchvision` transforms, Spherinator
provides `spherinator.data.MinMaxNormalize` (scale each sample to [0, 1]) and
`spherinator.data.AbsMaxNormalize` (divide each sample by its largest absolute value):

```yaml
    columns:
      - name: data
        transform:
          class_path: spherinator.data.MinMaxNormalize
```

### Stacking columns

With several columns, a sample is a list of the column values (a dict with `return_dict: True`).
A `sample_transform` receives this list after the column transforms and returns the sample the model
gets. `spherinator.data.ConcatChannels` concatenates the columns along the channel axis, so images
of the same object stored in separate columns become one multi-channel image. The channel order
follows the order of the columns:

```yaml
data:
  class_path: spherinator.data.DataModule
  init_args:
    path: bernddoser/IllustrisTNG_pynbody_render
    columns:
      - name: star_plot_faceon   # RGB    -> channels 0-2
      - name: gas_plot_faceon    # gray   -> channel 3
    sample_transform:
      class_path: spherinator.data.ConcatChannels
```

All columns must have the same height and width; resize them with a column `transform` if needed.
Without a `sample_transform`, a list of exactly two columns is read by the models as
`(augmented, original)`: the first column is the input and the second the reconstruction target.

## Model architecture

The top-level model is defined in the `model` section of the YAML file.
Two model classes are available:

| Class | Description |
|-------|-------------|
| `spherinator.models.Autoencoder` | Deterministic autoencoder |
| `spherinator.models.VariationalAutoencoder` | VAE with Power Spherical latent distribution |


### Autoencoder

The deterministic autoencoder encodes directly to a fixed-size vector without sampling:

```yaml
model:
  class_path: spherinator.models.Autoencoder
  init_args:
    encoder:
      class_path: ...
    decoder:
      class_path: ...
    reconstruction_loss: torch.nn.MSELoss
```


### VariationalAutoencoder

```yaml
model:
  class_path: spherinator.models.VariationalAutoencoder
  init_args:
    encoder:
      class_path: ...   # any encoder below
    decoder:
      class_path: ...   # any decoder below
    encoder_out_dim: 64 # must match encoder output_dim
    z_dim: 3            # latent space dimensionality
    beta: 1.0e-3        # KL weight (beta-VAE)
    reconstruction_loss: torch.nn.MSELoss
```

| Parameter | Description |
|-----------|-------------|
| `encoder_out_dim` | Must match the `output_dim` of the encoder backbone |
| `z_dim` | Dimension of the spherical latent space; 3 maps to a sphere (S²) |
| `beta` | Scales the KL divergence term relative to the reconstruction loss |
| `reconstruction_loss` | Reconstruction loss |
| `max_scale` | Maximum concentration scale to prevent collapse |


## Encoder architectures

The encoder architecture should be chosen to match the input data type.

### ConvolutionalEncoder2D

Standard 2D CNN encoder built from `ConsecutiveConv2DLayer` blocks. Each block is a sequence of
`LazyConv2d` layers with optional batch normalization, activation, and pooling. The output is
flattened and projected to `output_dim` via a lazy linear layer.

```yaml
encoder:
  class_path: spherinator.models.ConvolutionalEncoder2D
  init_args:
    input_dim: [3, 128, 128]
    output_dim: 64
    cnn_layers:
      - class_path: spherinator.models.ConsecutiveConv2DLayer
        init_args:
          kernel_size: 3
          stride: 1
          padding: 0
          out_channels: [16, 20, 24]
      - class_path: spherinator.models.ConsecutiveConv2DLayer
        init_args:
          kernel_size: 4
          stride: 2
          padding: 0
          out_channels: [32, 64]
```

Each entry in `out_channels` adds one convolutional layer. The `ConsecutiveConv2DLayer` arguments
are:

| Argument | Description |
|----------|-------------|
| `kernel_size` | Kernel size for all layers in this block |
| `stride` | Stride for all layers in this block |
| `padding` | Padding for all layers in this block |
| `out_channels` | List of output channel counts; one layer per entry |
| `activation` | Activation function class (default: `nn.ReLU`) |
| `norm` | Normalization class (default: `nn.BatchNorm2d`) |
| `pooling` | Optional pooling module appended after each layer |


### ConvolutionalEncoder1D

Analogous to `ConvolutionalEncoder2D` but for 1D inputs such as spectra, using
`ConsecutiveConv1DLayer` with `LazyConv1d` layers.


### HuggingFaceViTEncoder

Wraps any HuggingFace Vision Transformer. The CLS token from the last hidden state is optionally
projected to `output_dim` via a linear layer.

```yaml
encoder:
  class_path: spherinator.models.HuggingFaceViTEncoder
  init_args:
    model_name: google/vit-base-patch16-224
    output_dim: 64
    freeze: False
```

| Argument | Description |
|----------|-------------|
| `model_name` | HuggingFace model identifier; must be a ViT variant |
| `output_dim` | Output projection size; if `null`, uses the model's hidden size |
| `freeze` | If `True`, the ViT backbone weights are frozen |
| `in_channels` | Number of input image channels (default: `3`); see [Input channels](#input-channels) |


### HuggingFaceResNetEncoder

Wraps any HuggingFace ResNet. The pooled output of the last stage is optionally projected to
`output_dim` via a linear layer.

```yaml
encoder:
  class_path: spherinator.models.HuggingFaceResNetEncoder
  init_args:
    model_name: microsoft/resnet-18
    output_dim: 256
    in_channels: 1
```

| Argument | Description |
|----------|-------------|
| `model_name` | HuggingFace model identifier; must be a ResNet variant |
| `output_dim` | Output projection size; if `null`, uses the model's hidden size |
| `freeze` | If `True`, the ResNet backbone weights are frozen |
| `in_channels` | Number of input image channels (default: `3`); see [Input channels](#input-channels) |


### Input channels

The pretrained HuggingFace models expect RGB images. With `in_channels` set to another value, the
first convolution (ResNet stem or ViT patch embedding) is rebuilt from the pretrained weights
instead of being trained from scratch:

- `in_channels: 1`: the RGB weights are summed, so a grayscale image produces the same
  activations as the same image repeated to three channels.
- any other value: the RGB weights are repeated across the channels and scaled by
  `3 / in_channels`, keeping the activation magnitude of the pretrained model.

The decoder must produce the same number of channels, e.g. `output_dim: [1, 128, 128]` for
`UpsamplingDecoder2D`. `PerceptualLoss` accepts any channel count.


## Decoder architectures

### ConvolutionalDecoder2D

Transposed-convolution decoder. A linear layer re-shapes the latent vector to the seed spatial
tensor; `ConsecutiveConvTranspose2DLayer` blocks then upsample to the target resolution.

```yaml
decoder:
  class_path: spherinator.models.ConvolutionalDecoder2D
  init_args:
    input_dim: 3
    output_dim: [3, 128, 128]
    cnn_input_dim: [64, 28, 28]
    cnn_layers:
      - class_path: spherinator.models.ConsecutiveConvTranspose2DLayer
        init_args:
          kernel_size: 5
          stride: 2
          padding: 0
          out_channels: [32]
      - class_path: spherinator.models.ConsecutiveConvTranspose2DLayer
        init_args:
          kernel_size: 3
          stride: 1
          padding: 0
          out_channels: [20, 16, 3]
          activation: null
```

`cnn_input_dim` sets the shape `[C, H, W]` that the seed linear projection reshapes to. The overall
spatial path must reach `output_dim[1:]` through the stacked transpose-conv blocks.

### UpsamplingDecoder2D

Bilinear-upsampling decoder that avoids the checkerboard artifacts of transposed convolutions. Each
`_UpsampleBlock` doubles the spatial resolution with a bilinear upsample followed by a 3×3
convolution, batch normalization, and ReLU. A final 1×1 convolution maps to the output channels,
followed by a sigmoid.

```
z → Linear → reshape (base_channels, seed_size, seed_size)
  → n × UpsampleBlock (2×)
  → 1×1 Conv → Sigmoid → output
```

The number of upsampling steps is inferred automatically and the final feature map is resized to
the exact `output_dim[1:]`, including non-square output sizes.

```yaml
decoder:
  class_path: spherinator.models.UpsamplingDecoder2D
  init_args:
    input_dim: 64
    output_dim: [3, 224, 224]
    base_channels: 512
    seed_size: 7
```

| Argument | Description |
|----------|-------------|
| `input_dim` | Latent vector size |
| `output_dim` | Target image shape `[C, H, W]` |
| `base_channels` | Channel count at the spatial seed; halved at each upsampling step |
| `seed_size` | Spatial width/height of the seed feature map |

The default `seed_size: 7` with five upsampling steps reaches 224×224
($7 \times 2^5 = 224$), which matches the ViT-Base patch grid.


### ConvolutionalDecoder1D

Mirror of `ConvolutionalDecoder2D` for 1D outputs using `ConsecutiveConvTranspose1DLayer`.


## Loss functions

The `reconstruction_loss` field of any model accepts any `nn.Module`. Spherinator ships
three purpose-built losses in addition to the standard PyTorch losses.

### PerceptualLoss

`spherinator.losses.PerceptualLoss` computes a **VGG-16 feature-matching loss** for sharper,
perceptually more faithful image reconstructions. A frozen VGG-16 backbone is used as a fixed
feature extractor; the loss is the mean squared error between the activations of the chosen
intermediate layers for the reconstruction and the target.

Three-channel inputs are treated as RGB. Inputs with any other number of channels are compared
channel by channel: each channel is broadcast to three channels as a grayscale image, and the
loss is the mean over the channels (all channels pass VGG-16 together as one larger batch, so
memory grows with the channel count). Inputs are expected in `[0, 1]` and are normalized with the
ImageNet statistics used to train VGG-16.

```yaml
reconstruction_loss:
  class_path: spherinator.losses.PerceptualLoss
  init_args:
    layers: [3, 8, 15]   # VGG-16 layer indices to tap
    weights: [1.0, 1.0, 1.0]  # per-layer loss weights
```

| Argument | Description |
|----------|-------------|
| `layers` | Indices into `vgg16.features` at which activations are extracted (default: `[3, 8, 15]`) |
| `weights` | Scalar weight for each tapped layer's MSE contribution (default: all `1.0`) |

The default layer indices correspond to the outputs of the first, second, and third ReLU blocks of
VGG-16, capturing low-, mid-, and high-level features respectively.

### CombinedLoss

`spherinator.losses.CombinedLoss` forms a **weighted sum of multiple loss functions**, making it
easy to blend pixel-level and perceptual objectives:

$$\mathcal{L} = \sum_i w_i \cdot \mathcal{L}_i(\hat{x},\, x)$$

```yaml
reconstruction_loss:
  class_path: spherinator.losses.CombinedLoss
  init_args:
    losses:
      - class_path: torch.nn.MSELoss
      - class_path: spherinator.losses.PerceptualLoss
        init_args:
          layers: [3, 8, 15]
          weights: [1.0, 1.0, 1.0]
    factors: [1.0, 0.1]
```

| Argument | Description |
|----------|-------------|
| `losses` | List of `nn.Module` loss instances |
| `factors` | Scalar weight for each corresponding loss (must be the same length as `losses`) |

### ChannelSelectLoss

`spherinator.losses.ChannelSelectLoss` applies a loss to selected channels only. Inside a
`CombinedLoss`, it gives the parts of a stacked multi-channel image (see
[Stacking columns](#stacking-columns)) their own loss and weight. For an RGB image stacked with a
grayscale image, the RGB channels keep the RGB path of `PerceptualLoss` (instead of being compared
channel by channel as grayscale images), and the weight of the grayscale channel can be tuned:

```yaml
reconstruction_loss:
  class_path: spherinator.losses.CombinedLoss
  init_args:
    losses:
      - class_path: spherinator.losses.ChannelSelectLoss  # RGB
        init_args:
          loss:
            class_path: spherinator.losses.PerceptualLoss
          channels: [0, 1, 2]
      - class_path: spherinator.losses.ChannelSelectLoss  # grayscale
        init_args:
          loss:
            class_path: spherinator.losses.PerceptualLoss
          channels: [3]
      - class_path: torch.nn.L1Loss
    factors: [1.0, 1.0, 0.1]
```

| Argument | Description |
|----------|-------------|
| `loss` | Loss applied to `x[:, channels]` and `target[:, channels]` |
| `channels` | Indices of the selected channels, in the order passed to `loss` |


## Optimizer

Any PyTorch optimizer can be specified in the `optimizer` section:

```yaml
optimizer:
  class_path: torch.optim.Adam
  init_args:
    lr: 0.001
```

## Trainer

The `trainer` section maps directly to
[Lightning's Trainer](https://lightning.ai/docs/pytorch/stable/common/trainer.html):

```yaml
trainer:
  max_epochs: 500
  accelerator: gpu
  devices: auto
  precision: bf16-mixed
  enable_progress_bar: True
  enable_model_summary: True
```

Common precision options: `32`, `16-mixed`, `bf16-mixed`.

## Weights & Biases integration

Configure [W&B](https://wandb.ai) under `trainer.logger`. The complete
`experiments/illustris.yaml` example includes this configuration; edit `entity` and `tags` as needed:

```yaml
trainer:
  logger:
    class_path: lightning.pytorch.loggers.WandbLogger
    init_args:
      project: spherinator
      log_model: True
      entity: <your-wandb-entity>
      tags:
        - my_experiment
```


## Callbacks

Callbacks are appended as additional YAML files or inline under `trainer.callbacks`.

### Log reconstructions during training

`LogReconstructionCallback` logs a fixed set of sample reconstructions to W&B after every training
epoch. It requires W&B to be configured.

```yaml
trainer:
  callbacks:
    - class_path: spherinator.callbacks.LogReconstructionCallback
      init_args:
        samples: 6
```

| Argument | Description |
|----------|-------------|
| `samples` | Number of samples, or list of sample indices, to log (default: `6`) |
| `channel_groups` | Channels shown together as one image: 3 channels (RGB) or 1 channel (grayscale) |

Each channel group gets its own rows of originals, augmented inputs and reconstructions, e.g.
`channel_groups: [[0, 1, 2], [3]]` for an RGB image stacked with a grayscale one. By default, images
with 1 or 3 channels are shown as one image and images with any other channel count channel by
channel in grayscale.

### KL annealing

`spherinator.callbacks.KLAnnealing` gradually ramps the KL-divergence weight `beta` of a
`VariationalAutoencoder` during training. Starting with a small (or zero) KL weight prevents
posterior collapse in the early epochs and allows the encoder to first learn a good reconstruction
before the regularisation pressure is increased.

The schedule supports **cyclic annealing**: the ramp from `start` to `end` is repeated `n_cycles`
times over the total number of epochs, which has been shown to improve latent-space utilisation.
The `ratio` parameter controls what fraction of each cycle is spent ramping; the remainder of the
cycle stays at `end`.

```yaml
trainer:
  callbacks:
    - class_path: spherinator.callbacks.KLAnnealing
      init_args:
        start: 0.0
        end: 1.0e-2
        n_epochs: 500
        n_cycles: 4
        ratio: 0.5
```

| Argument | Description |
|----------|-------------|
| `start` | Initial value of `beta` at the beginning of each cycle (default: `0.0`) |
| `end` | Target value of `beta` at the end of the ramp (default: `1.0e-2`) |
| `n_epochs` | Total training epochs; controls the overall period (default: `100`) |
| `n_cycles` | Number of times the ramp is repeated (default: `1`, i.e. monotone schedule) |
| `ratio` | Fraction of each cycle spent linearly ramping from `start` to `end` (default: `1.0`) |

The current `beta` value is logged to the trainer as `"beta"` each epoch so it can be tracked
in W&B or TensorBoard.

### Save the best model checkpoint

The following callback configuration saves the checkpoint with the lowest `train_loss`:

```yaml
trainer:
  callbacks:
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args:
        monitor: train_loss
        filename: "{epoch}-{train_loss:.2f}"
        save_top_k: 1
        mode: min
        every_n_epochs: 1
```

## Complete example configurations

### Complete 128×128 image example

```bash
spherinator fit \
  -c experiments/illustris.yaml
```

### Star and gas renders trained together

`experiments/illustris_star_gas.yaml` trains on the face-on star (RGB) and gas (grayscale) renders
of IllustrisTNG galaxies (`bernddoser/IllustrisTNG_pynbody_render`). Both columns are resized to
128×128 and stacked by `ConcatChannels` into one 4-channel image, so one sphere embedding is learned
from both renders. The encoder uses `in_channels: 4`, the decoder outputs `[4, 128, 128]`,
`ChannelSelectLoss` gives stars and gas their own perceptual loss, and the reconstruction callback
shows them with `channel_groups: [[0, 1, 2], [3]]`.

```bash
spherinator fit \
  -c experiments/illustris_star_gas.yaml
```

The dataset is private; log in with `hf auth login` or set `HF_TOKEN` first. Export the model to
ONNX with `input_shape=(1, 4, 128, 128)`.

## Exporting to ONNX

A trained model can be exported to [ONNX](https://onnx.ai/) for deployment outside of PyTorch.
The {py:func}`~spherinator.models.export_onnx` function loads a checkpoint and its corresponding CLI config, and writes three
ONNX files and an AI bill of materials (AI-BOM) to `export_path`:

| File | Description |
|------|-------------|
| `encoder.onnx` | Backbone + sphere head → unit-normalised location vector and concentration |
| `decoder.onnx` | Latent vector → reconstructed output |
| `reconstruction.onnx` | End-to-end encode → decode pipeline and concentration |
| `aibom.spdx.json` | [SPDX 3.0.1](https://spdx.dev/use/specifications/) AI-BOM of the three ONNX files |

All three exported graphs support a dynamic batch axis, so the exported models accept any batch
size at inference time. The graphs have the following outputs, in this order:

| Graph | Outputs |
|-------|---------|
| `encoder.onnx` | `embedding` `(batch, z_dim)`, `concentration` `(batch,)` |
| `decoder.onnx` | `reconstruction` |
| `reconstruction.onnx` | `reconstruction`, `concentration` `(batch,)` |

The `concentration` is the scale κ ≥ 1 of the Power Spherical distribution around the embedding;
a higher value means a more confident embedding. Only a `VariationalAutoencoder` has a
concentration, so an exported `Autoencoder` has just the first output of each graph.

The AI-BOM lists every ONNX file as an AI package, including its SHA-256 hash. Each package also
records the ONNX opset and the inputs and outputs of its graph with their data types and shapes,
for example `concentration float32[batch]`, in `ai_informationAboutApplication`. They're read back
from the saved ONNX file, and the export fails if they differ from the expected names. A model must
fit into a single ONNX file (< 2 GB), because the AI-BOM doesn't cover ONNX external data files.

The model outputs aren't hyperparameters, since they're computed for every input. The
`ai_hyperparameter` entries are the scalar arguments of the model's constructor, such as `z_dim`,
`beta` and `max_scale`. Values set in the config take precedence over the constructor's defaults.
Submodules such as the encoder and decoder, and unset values, aren't listed.

The ONNX files don't embed the AI-BOM itself. Instead, each one stores a link to it in the `aibom.uri` metadata property,
along with `aibom.format`. By default the link is the relative file name `aibom.spdx.json`. Pass
`aibom_uri` to use an absolute URL instead, for example the file's location in a Hugging Face
repository. To read the link:

```python
import onnx

model = onnx.load("encoder.onnx", load_external_data=False)
props = {p.key: p.value for p in model.metadata_props}
print(props["aibom.uri"])
```

With ONNX Runtime, use `session.get_modelmeta().custom_metadata_map["aibom.uri"]`.

If the config has a `data` section, the AI-BOM also lists its training dataset (`path` or
`data_directory`) as a dataset package, which each ONNX file links to with a `trainedOn`
relationship. A Hugging Face Hub dataset such as `HITS-AIN/Illustris_TNG_SKIRT_SDSS` gets
its `huggingface.co/datasets/…` URL as download location. A local path is recorded by its
directory name only.

Both model YAML files and PyTorch checkpoints must be treated as trusted inputs. YAML model files
select Python classes to import and construct; checkpoints are loaded in weights-only mode.

### Uploading to Hugging Face

With the `huggingface` extra installed, an export directory can be published as a Hugging Face
model repository. {py:func}`~spherinator.models.create_model_card` builds a model card from the
AI-BOM, listing every file with its SHA-256 hash, the inputs and outputs of each graph, the
hyperparameters, the training dataset and a usage example. A Hub dataset is also added to the card's `datasets` metadata, so the Hub links the
model to the dataset page.
{py:func}`~spherinator.models.upload_to_huggingface` uploads the directory and stores the card as
`README.md` in the repository root:

```python
from spherinator.models import create_model_card, export_onnx, upload_to_huggingface

repo_id = "HITS-AIN/spherinator-illustris"
export_onnx(
    "model.ckpt",
    "model.yaml",
    "export",
    input_shape=(1, 3, 128, 128),
    latent_shape=(1, 3),
    aibom_uri=f"https://huggingface.co/{repo_id}/resolve/main/aibom.spdx.json",
)
card = create_model_card("export", repo_id=repo_id)
upload_to_huggingface("export", repo_id, model_card=card)
```

The absolute `aibom_uri` lets the ONNX files point to their AI-BOM after they've been downloaded
from the Hub.
