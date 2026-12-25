# German Credit sample

`german_credit_sample.csv` holds 30 rows of the Statlog (German Credit Data) dataset. The
feature-importance, counterfactual and hybrid notebooks use it.

## Source and license

Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5NC77

The dataset is licensed under the Creative Commons Attribution 4.0 International license
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The rows were obtained through the
OpenML copy of the dataset, [`credit-g`](https://www.openml.org/d/31) (version 1).

## How the sample was made

`scripts/generate_german_credit_sample.py` made the file:

1. It downloads `credit-g` version 1 from OpenML with scikit-learn's `fetch_openml`.
2. It recodes the target `class` from `good` and `bad` to `0` and `1`.
3. It draws 30 rows with `DataFrame.sample(n=30, random_state=42)`.

The 20 feature columns keep their OpenML names and values. Nothing else was changed. Running
the script again reproduces the file.

# Saliency maps and segments of two photos

Four files hold what `segment_attribution_narratives.ipynb` needs to know about a photo of a golf
hole and a photo of a cassette player. `numpy.load` reads them:

- `golf_ball_saliency.npy` and `cassette_player_saliency.npy` (224 x 224): the score of each
  pixel for the class "golf ball" or "cassette player". Positive scores support the class and
  negative scores count against it.
- `golf_ball_segments.npz` and `cassette_player_segments.npz`: one mask (224 x 224) for each
  segment, by name. The golf hole has six segments and the cassette player twelve.

## The photos

The photos are `ILSVRC2012_val_00008161` (the golf hole) and `ILSVRC2012_val_00035751` (the
cassette player) from the validation set of ImageNet (Russakovsky et al.
2015, https://doi.org/10.1007/s11263-015-0816-y). ImageNet shares its photos for non-commercial
research and education only
([terms of access](https://huggingface.co/datasets/ILSVRC/imagenet-1k)), so this repository
does not hold copies. The notebook downloads them from a copy of
[Imagenette](https://github.com/fastai/imagenette), a subset of ImageNet, on Hugging Face. The
same files are in fast.ai's own archive of Imagenette (342 MB), which torchvision's `Imagenette`
dataset downloads with `split="val"` and `size="320px"`.

Three cells of the notebook show a photo. After a new run, clear their outputs before you commit
the notebook.

## How the files were made

1. The shorter side of each photo was scaled to 256 pixels and the central 224 x 224 were kept.
2. torchvision's ResNet-50 with the `IMAGENET1K_V2` weights classified the photos as a golf ball
   and a cassette player, with probabilities of 0.59 and 0.53.
3. Captum's integrated gradients scored the golf hole for its class, in 50 steps from a blurred
   copy (Gaussian, sigma 10 pixels). The scores were summed over the colour channels and rounded
   to four decimals.
4. Our own PyTorch implementation of layer-wise relevance propagation (LRP, Bach et al. 2015,
   https://doi.org/10.1371/journal.pone.0130140) scored the cassette player for its class. Each
   batch normalisation was first folded into the convolution before it. The first convolution
   then used the box rule, the others the gamma rule (0.25) and the fully connected layer the
   epsilon rule (1e-6). The scores were summed over the colour channels. Because they are tiny,
   they were divided by the largest one before they were rounded to four decimals.
5. GPT-6.3 Astra, an LLM from OpenAI, divided the photos into seven and twelve named segments. Its
   prompt asked for 5 to 12 regions that a person would name when describing the photo, with every
   pixel in exactly one of them, and gave examples of the names and of the file format. Two of the
   seven, the putting green and the shadows on it, were then joined into `green`.
