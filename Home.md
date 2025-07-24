## What is this about?

This repository hosts useful functions for training diffusion models (or flow matching models) in settings with limited access to high-quality data.
This repository provides the implementation of ideas around leveraging imperfect data sources, including low-quality, corrupted, synthetic, and out-of-distribution samples, to improve generalization without degrading sample quality. This problem appears in numerous scientific and practical applications. 

The code in this repository has been used in the following papers:

* [Ambient Diffusion Omni: Training Good Models with Bad Data](https://arxiv.org/abs/2506.10038) (preprint)
* [Ambient Proteins: Training Diffusion Models on Low Quality Structures](https://www.biorxiv.org/content/10.1101/2025.07.03.663105v1) (preprint)
* [Does generation require memorization? Creative Diffusion Models using Ambient Diffusion](https://arxiv.org/abs/2502.21278) (ICML 2025)
* [How much is a noisy image worth? Data Scaling Laws for Ambient Diffusion](https://arxiv.org/abs/2411.02780) (ICLR 2025)
* [Consistent Diffusion Meets Tweedie: Training Exact Ambient Diffusion Models with Noisy Data](https://arxiv.org/abs/2404.10177) (ICML 2024) 
* [Ambient Diffusion: Learning Clean Distributions from Corrupted Data](https://arxiv.org/abs/2305.19256) (NeurIPS 2023)
* [Consistent diffusion models: Mitigating sampling drift by learning to be consistent](https://arxiv.org/abs/2302.09057) (NeurIPS 2023)
* [Ambient Diffusion Posterior Sampling: Solving Inverse Problems with Diffusion Models trained on Corrupted Data](https://arxiv.org/abs/2403.08728) (ICLR 2025)

Beyond the functionality directly related to training diffusion models with corrupted data, this repository also provides a wide range of functions that can be useful for day-to-day deep learning projects. 

## How is this repository structured?

* `datasets`: provides the `AmbientSampler`, a `torch.utils.data.Sampler` that allows for sampling different datapoints differently according to the strength of the corruption. This module also provides several utilities for working with ImageFolder datasets and WebDatasets.
* `classifier`: related to the [Ambient Diffusion Omni](https://arxiv.org/abs/2506.10038) work. Useful for parallel predictions and annotations using a pre-trained noise-dependent classifier.
* `diffusers`: provides useful functions for interoperability with the diffusers library. Used in the [Consistent Diffusion Meets Tweedie](https://arxiv.org/abs/2404.10177) work. Not under active development, please raise an issue if something is broken.
* `dist`: provides several functions for distributed training. 
* `eval`: provides implementations for Inception score and FID computation.
* `loss`: provides implementations for loss functions that compute the conditional expectation of the clean distribution without having access to clean data. This idea is related to Noisier2Noise.
* `url`: utility functions for working with URLs.
* `noise`: commonly used synthetic corruptions on images.
* `utils`: several other utility functions.


## What's a good place to start?

If you are not familiar with the Ambient Diffusion family of papers, probably the best place to start is our [Ambient Diffusion Omni](https://arxiv.org/abs/2506.10038) work, as it contains the most polished versions of the ideas that we developed over the years.

If you are too lazy to do so, you can check out [this blogpost](https://giannisdaras.github.io/publication/ambient_omni) instead. 

If you are too lazy to do that, here is a TLDR.

> In diffusion modeling, the goal is to train denoisers for different noise levels. High-quality points are very useful as they help you learn denoisers for all noise levels. Lower quality / synthetic / out-of-distribution data are still useful, but they can only help you learn a subset of the denoisers. 



## How to use this framework in my codebase?


It is pretty straightforward to use ideas for learning with bad data, add and integrate them into your existing standard diffusion codebase.
Give or take, you will need to do 3 things.

### 1. Prepare your data

As mentioned before, each sample in your data will only help you learn for a subset of the diffusion times. Typically, a sample can be used only under high noise (typically a low-quality sample) or under very low noise (typically high-quality but out-of-distribution sample). 
We use `sigma_min` and `sigma_max` to indicate the allowed times. In particular, a sample can be used for all times t: $\sigma_t > \sigma_{\mathrm{min}} \ \vee \sigma_t < \sigma_{\mathrm{max}}$. These parameters can be exposed per sample using heuristics or domain knowledge. If you want a more principled way for selecting this per sample, see the [Ambient Omni paper](https://arxiv.org/abs/2506.10038).

You need to modify your existing `torch.utils.data.Dataset` to expose these two arguments. Our code expects the `dataset.annotations` property to be set. This should be a dictionary that maps the dataset index (integer) to a tuple (sigma_min, sigma_max). If this dictionary is not set, our code assumes that all samples can be used at any diffusion time (default behavior in other codebases).

Here is some dummy code for setting the annotations:

```python
for i in range(len(dataset)):
    # We select sigma_min and sigma_max. Image is used if sigma_t > sigma_min or sigma_t < sigma_max.
    # Typically, you want to do this based on some measure of quality.
    # For this example, let's just do it randomly.
    sigma_min = np.random.uniform(0.0, 4.0)
    sigma_max = np.random.uniform(0.0, 0.2)

    # also, let's make sure we have at least one fully clean image.
    if i == 0:
        sigma_min = 0.0
        sigma_max = math.inf

    sample_annotation = (sigma_min, sigma_max)

    dataset.annotations[i] = sample_annotation
```

It is further recommended to store a fixed noise for each sample in the dataset. The reasons for this will become clear in a bit. This can either be done by literally storing the noise array or by generating on the fly the noise based on a fixed per-image seed, such as the dataset index. The [`ambient_utils.dataset.Dataset`](https://github.com/giannisdaras/ambient-utils/blob/main/ambient_utils/dataset.py#L55) class already takes care of this functionality for you. But if you are working with a different `torch.utils.data.Dataset`, you have to implement this yourself.




### 2. Use the AmbientSampler

As mentioned, each sample can only be used for a subset of the diffusion times. This means that the standard way of first sampling a datapoint and then diffusion times no longer works, as we may get inadmissible pairs. Instead, we need to change the order: first sample a noise level $\sigma_t$, and then select from the pool of samples that can be used in that time, i.e. choose a sample for which $\sigma_{min} < \sigma_t$ or $\sigma_{max} > \sigma_t$. To make this easier, we have provided the class [`AmbientSampler`](https://github.com/giannisdaras/ambient-utils/blob/main/ambient_utils/dataset.py#L245) that takes care of this for you. 

Here is a very easy example on how to use this: 

```python
def scheduler_fn():
    """Return a random sigma value for the diffusion process."""
    rnd_normal = np.random.normal(0, 1)
    sigma = np.exp(rnd_normal * 1.2 - 1.2) # schedule from EDM paper for the VE SDE.
    return sigma

sampler = ambient.AmbientSampler(
    dataset,
    scheduler_fn,
    shuffle=True,
    infinite=False,  # if you set this to True, the sampler will loop over the dataset indefinitely
)

dataloader = torch.utils.data.DataLoader(dataset=dataset, sampler=sampler, batch_size=16)
print("Dataloader created.")
```

### 3. Corrupt data to time t

Typically, there is some forward process that corrupts our images to timestep $t$. The easiest forward process is the Variance Exploding (VE) one, which simply adds noise of variance $\sigma^2_t$ to the image. For example, in a typical pipeline you would corrupt images by doing something like:

### 3. Changing the diffusion loss to the ambient loss

To utilise the noisy image $x_{t_n}$ we must change the diffusion loss to be able to use it. This involves two steps: first, starting from our clean $x$ prediction using a neural network, we use Tweedie's formula to obtain a prediction of $x_{t_n}$. Second, compute the loss wrt our known $x_{t_n}$, multiplying by an additional factor to balance the loss scale across noise levels. 

```
# Changing the loss
def ambient_loss(net, x_tn, sigma_tn, sigma_t):
    # Add noise to level sigma_t
    noise_tn_to_t = randn_like(x_tn) * (sigma_t^2 - sigma_tn^2)^(1/2)
    x_t = x_tn + noise_tn_to_t

    # Predict x
    x_hat = net(x_t)

    # Predict x_tn using Tweedie's and x_hat
    x_tn_hat = (1 - sigma_tn^2 / sigma_t^2) * x_hat + (sigma_tn^2 / sigma_t^2) * x_t
    
    # Compute ambient weight factor (loss scale balancing across times)
    ambient_factor = sigma_t^4 / (sigma_t^2 - sigma_tn^2)^2

    # Compute loss
    loss = diffusion_weight * ambient_factor * (x_tn_hat - x_tn)^2
```





  