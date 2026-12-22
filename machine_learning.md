---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: '0.9'
    jupytext_version: 1.5.2
kernelspec:
  display_name: Python 3
  language: python
  name: python3
numbering:
  title:
    enabled: true
    enumerator: "7"
  figure:
    enumerator: "7.%s"
  equation:
    enumerator: "7.%s"
  table:
    enumerator: "7.%s"
---

# Machine learning for imaging

```{note}
This chapter is under construction.
```

In this lecture we discuss how machine learning can be used to solve inverse problems in imaging. The sections follow the flow of the course: we start by learning the inverse directly, then revisit the statistical, variational and optimisation perspectives of the previous lectures and see how each can be combined with learning.

## Learned inverse

*Outline, to be written out.*

- In [](./discrete_ip_regularization.md) we replaced $K^{-1}$ by a designed map $K_\alpha^\dagger$. Here we learn the map from training pairs $(u_j, f_j^\delta)$:

  $$\min_\theta \frac1N\sum_{j=1}^N \|R_\theta(f_j^\delta) - u_j\|_2^2.$$

- Three designs, which differ in how much of the physics they keep:

| Approach | Reconstruction map | What is learned |
|---|---|---|
| Pre-processing | $K_\alpha^\dagger\circ N_\theta$ | correction of the data |
| Post-processing | $N_\theta\circ K_\alpha^\dagger$ | correction of the image |
| Fully learned | $R_\theta$ | everything, including $K^\dagger$ |

- Two questions for each design: where does the null-space component of the solution come from, and is the map stable?

### Pre- and post-processing

- **Pre-processing:** denoise or complete the data, then reconstruct (e.g. filling in missing projection angles).
  - The output stays in the range of $K_\alpha^\dagger$, so no null-space components can be added.
  - The exception is when $N_\theta$ predicts *extra* data and we invert a more complete operator. The missing information then comes from the training data.
- **Post-processing:** remove noise and artefacts from a classical reconstruction (e.g. FBPConvNet for sparse-view CT).
  - The network only has to learn an image-to-image map, for which convolutional networks work well.
  - It can add null-space components, but may also change what was measured correctly.
- **Null-space networks:** $R_\theta = (I + (I-K^\dagger K)N_\theta)\circ K_\alpha^\dagger$ adds only null-space components, so $KR_\theta(f) = KK_\alpha^\dagger f$.
- *Figure:* sparse-view tomography with FBP, post-processed FBP and ground truth.

### Fully learned reconstruction: AUTOMAP

- Architecture: fully connected layers, which take over the role of $K^\dagger$, followed by convolutional layers.
- Attractive when $K$ is unknown or inaccurate.
- Cost: a dense layer from data to image needs about $mn$ weights, so hundreds of millions for a $128\times128$ image. This limits the resolution and calls for a lot of training data.
- The physics has to be learned from examples, and a change in the acquisition means retraining.

### What does the network learn?

- **Result 1 (null-space):** the ideal minimiser of the expected loss is the conditional mean. For noise-free data it splits as

  $$\mathbb{E}[u\,|\,f] = \underbrace{K^\dagger f}_{\text{from the data}} + \underbrace{\mathbb{E}[(I-K^\dagger K)u\,|\,f]}_{\text{from the training set}}.$$

- The measurements cannot confirm or refute the second term. This is the source of plausible but wrong details ("hallucinations").
- When several images fit the data, the network returns their average, hence blurring. This motivates the section on [generative models](#sec-generative-models).

### Stability

- **Result 2 (accuracy versus stability):** if $R$ has Lipschitz constant $L$, then for any two images $u, u'$ with noise-free data $f=Ku$ and $f'=Ku'$,

  $$\|R(f)-u\| + \|R(f')-u'\| \geq \|u-u'\| - L\,\|K(u-u')\|.$$

- If $u-u'$ lies (almost) in the null-space, $R$ cannot be both accurate on the two images and stable.
- Fitting such a pair in the training set therefore *forces* a large $L$. More training data or a larger network does not help.
- **Example:** $K = (1\;\;1)$, for which $K^\dagger$ is perfectly stable. Take training images on the curve $u_2 = -u_1 + u_1^3$. Then $f = u_1^3$, and the learned inverse has $u_1 = f^{1/3}$, with infinite slope at $f=0$. The instability comes entirely from the training set.
- **Post-processing:** $\text{Lip}(R_\theta)\leq \text{Lip}(N_\theta)\,\|K_\alpha^\dagger\|$. The classical step is under control, but the network still has to be.
- **Training with noise:** for small noise and a good fit, adding noise with variance $\sigma^2$ to the training data acts approximately as a penalty $\sigma^2\|\nabla R_\theta\|_F^2$. This is the learned counterpart of Tikhonov regularisation.
- In practice: small, targeted perturbations can cause large artefacts (Antun et al.).

### Choosing the training data

- Images: representative of the application, including the rare features that matter (e.g. pathologies).
- Noise: at the level expected in practice.
- Testing: look beyond the average error, using perturbed data, images from outside the training class and the residual $\|KR_\theta(f)-f\|$.

(sec-generative-models)=
## Generative models

*Outline, to be written out.*

- The ideal learned inverse returns only $\mathbb{E}[u\,|\,f^\delta]$: one image, without uncertainty, which may not resemble any plausible image.
- **Running example:** $K=(1\;\;1)$, with training images spread uniformly over the unit circle.
  - For $f=0$ two images fit: $\pm(1,-1)/\sqrt2$. Their mean is $(0,0)$, which is not on the circle.
  - By symmetry, the noise-free posterior mean is $K^\dagger f$ for *every* $f$. The learned inverse has gained nothing over the pseudo-inverse, although the training set is very informative.
- **Goal:** draw samples from $\pi_{\text{post}}(u|f^\delta)$, the answer to the inverse problem according to [](./statistical_perspective.md).
- Two steps: learn a prior from images alone, then learn to sample the posterior for the data at hand.

### Learning the prior

- **Generative model:** a nonlinear map $G_\theta:\mathbb{R}^d\to\mathbb{R}^n$ that takes reference samples $z\sim N(0,I)$ to images $u=G_\theta(z)$, usually with $d\ll n$.
- **Training:** choose $\theta$ so that the distribution of $G_\theta(z)$ matches that of the training images, for some distance $D$ between distributions:

  $$\min_\theta D\big((G_\theta)_\#N(0,I),\ \pi_{\text{prior}}\big).$$

- This needs only images: no data, no pairs and no knowledge of $K$. The same prior can be reused when the acquisition changes.
- *Example:* for the circle, $G(z) = (\cos 2\pi\Phi(z), \sin 2\pi\Phi(z))$ with $\Phi$ the normal cumulative distribution function.

```{admonition} Remark: *More powerful generative models*
More powerful generative models exist, such as variational autoencoders, generative adversarial networks, normalising flows and diffusion models. The simple map used here is enough to show the ideas.
```

### Sampling from the posterior

- **Result 3 (latent posterior):** for $f^\delta = Ku+\epsilon$ with Gaussian noise, posterior samples are $u=G_\theta(z)$ with $z$ drawn from

  $$\pi(z|f^\delta)\propto\exp\left(-\frac{1}{2\sigma^2}\|KG_\theta(z)-f^\delta\|_2^2-\frac12\|z\|_2^2\right).$$

- The problem is now low-dimensional with a simple prior, but $G_\theta$ makes it non-Gaussian. MCMC is one option.
- **Learning to sample:** for the *given* $f^\delta$, learn an invertible map $T_\phi$ from reference samples $w\sim N(0,I)$ to the latent posterior by minimising the Kullback-Leibler divergence. Up to a constant, this is

  $$\min_\phi \mathbb{E}_w\left[\frac{1}{2\sigma^2}\|KG_\theta(T_\phi(w))-f^\delta\|_2^2+\frac12\|T_\phi(w)\|_2^2-\log|\det\nabla T_\phi(w)|\right].$$

- The terms are data fit, prior, and a term that keeps the samples spread out. Without the last one, all samples collapse onto the MAP estimate for $z$.
- A new sample then costs one evaluation of $G_\theta\circ T_\phi$. Mean, variance and other statistics follow by averaging.
- **Caveat:** if $T_\phi$ is too simple, it may find only one of several modes and underestimate the uncertainty. The circle shows this.
- *Figure:* prior samples, posterior samples and posterior mean for the circle.

### Amortised sampling

- The map $T_\phi$ has to be retrained for each new $f^\delta$.
- Amortised alternative: learn one map $T_\phi(w,f^\delta)$ for all data, by averaging the objective over $f^\delta$. Training is expensive, sampling for new data is cheap.
- As with the learned inverse, it is only reliable for data similar to the training data.

### What do the samples tell us?

- **Result 4 (null-space):** split $u=u_r+u_0$ into row-space and null-space components. The likelihood depends only on $u_r$, so

  $$\pi_{\text{post}}(u|f^\delta)=\pi_{\text{post}}(u_r|f^\delta)\,\pi_{\text{prior}}(u_0|u_r).$$

- Given $u_r$, the uncertainty in the null-space comes entirely from the training set. Unlike the learned inverse, the samples make this visible.
- **Limitation:** all samples lie in the range of $G_\theta$. If the true image does not, they can all agree and still be wrong.
- **Stability:** for fixed $\sigma>0$ the posterior depends continuously on the data, but the dependence gets worse as $\sigma\to0$.
- **Checks:** are the residuals consistent with the noise level, and do the credible intervals cover the truth for held-out images?

## Learned regularisers

*To be written: learning the regularisation functional of a variational formulation from data. Builds on [](./variational_formulations.md).*

## Plug-and-play priors

*To be written: using a learned denoiser in place of a proximal operator. Builds on [](./numerical_optimisation.md).*

## Unrolled and learned iterative methods

*To be written: turning a fixed number of iterations of an optimisation method into a network with learned parameters. Builds on [](./numerical_optimisation.md).*

## Exercises

*Outline, to be written out. Exercises for the other sections to be added.*

### Linear learned inverse

Collect the training images and data as columns of $X$ and $Y$, and take $R(f) = Wf$. Show that $W = XY^\dagger$ is the minimum-norm solution of the training problem. For noise-free data, show that $W=K^\dagger$ if $XX^*$ is a (non-zero) multiple of the identity.

### Null-space components

For noise-free data, use the SVD of $K$ to split $W$ into $K^\dagger$ and a part determined by the training images.

### Ill-posedness of the learned inverse

Show that rich, noise-free training data gives $\|W\|_2\geq\|K^\dagger\|_2$, and that white noise in the training data leads to Tikhonov regularisation.

### Accuracy versus stability

Prove Result 2 using the triangle inequality.

### Linear generative model

In this and the following exercises, take $G(z)=Az+b$ with $z\sim N(0,I)$, so that all distributions are Gaussian. Show that the prior is $N(b,AA^*)$, and that the best $A$ for given $d$ follows from the leading eigenvectors of the covariance of the training images (principal component analysis). Is $A$ unique?

### Latent posterior

Show that the latent posterior is Gaussian with covariance and mean

$$S=(I+\sigma^{-2}A^*K^*KA)^{-1},\qquad m=\sigma^{-2}SA^*K^*(f^\delta-Kb).$$

### Learning to sample

Take $T(w)=m+Bw$ and show that minimising the objective for $T$ gives the mean $m$ of the previous exercise and $BB^*=S$. What happens without the log-determinant?

### Amortisation

Show that $m$ is affine in $f^\delta$ and that $B$ does not depend on it, so that amortisation is free in the linear case.

### Posterior mean and the learned inverse

For $b=0$, show that the posterior mean of $u$ is the linear learned inverse for noisy training data, and that $A=I$ gives Tikhonov regularisation.

## Assignments

*Outline, to be written out. Assignments for the other sections to be added.*

### Learning to deconvolve

Learn a reconstruction map for the convolution problem from [](./discrete_ip_regularization.md). Design a good and a bad training set, and compare the stability of the resulting maps.

### Uncertainty in deconvolution

Continue with the deconvolution problem of the previous assignment. Fit a linear generative model to the training set and sample the posterior. Test the coverage of the credible intervals for images inside and outside the training class.
