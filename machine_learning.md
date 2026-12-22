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

  $$\min_\theta \frac1N\sum_{j=1}^N \|\Psi_\theta(f_j^\delta) - u_j\|_2^2.$$

- Three designs, which differ in how much of the physics they keep:

| Approach | Reconstruction map | What is learned |
|---|---|---|
| Pre-processing | $K_\alpha^\dagger\circ N_\theta$ | correction of the data |
| Post-processing | $N_\theta\circ K_\alpha^\dagger$ | correction of the image |
| Fully learned | $\Psi_\theta$ | everything, including $K^\dagger$ |

- Two questions for each design: where does the null-space component of the solution come from, and is the map stable?

### Pre- and post-processing

- **Pre-processing:** denoise or complete the data, then reconstruct (e.g. filling in missing projection angles).
  - The output stays in the range of $K_\alpha^\dagger$, so no null-space components can be added.
  - The exception is when $N_\theta$ predicts *extra* data and we invert a more complete operator. The missing information then comes from the training data.
- **Post-processing:** remove noise and artefacts from a classical reconstruction (e.g. FBPConvNet for sparse-view CT).
  - The network only has to learn an image-to-image map, for which convolutional networks work well.
  - It can add null-space components, but may also change what was measured correctly.
- **Null-space networks:** $\Psi_\theta = (I + (I-K^\dagger K)N_\theta)\circ K_\alpha^\dagger$ adds only null-space components, so $K\Psi_\theta(f) = KK_\alpha^\dagger f$.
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

- **Result 2 (accuracy versus stability):** if $\Psi$ has Lipschitz constant $L$, then for any two images $u, u'$ with noise-free data $f=Ku$ and $f'=Ku'$,

  $$\|\Psi(f)-u\| + \|\Psi(f')-u'\| \geq \|u-u'\| - L\,\|K(u-u')\|.$$

- If $u-u'$ lies (almost) in the null-space, $\Psi$ cannot be both accurate on the two images and stable.
- Fitting such a pair in the training set therefore *forces* a large $L$. More training data or a larger network does not help.
- **Example:** $K = (1\;\;1)$, for which $K^\dagger$ is perfectly stable. Take training images on the curve $u_2 = -u_1 + u_1^3$. Then $f = u_1^3$, and the learned inverse has $u_1 = f^{1/3}$, with infinite slope at $f=0$. The instability comes entirely from the training set.
- **Post-processing:** $\text{Lip}(\Psi_\theta)\leq \text{Lip}(N_\theta)\,\|K_\alpha^\dagger\|$. The classical step is under control, but the network still has to be.
- **Training with noise:** for small noise and a good fit, adding noise with variance $\sigma^2$ to the training data acts approximately as a penalty $\sigma^2\|\nabla \Psi_\theta\|_F^2$. This is the learned counterpart of Tikhonov regularisation.
- In practice: small, targeted perturbations can cause large artefacts (Antun et al.).

### Choosing the training data

- Images: representative of the application, including the rare features that matter (e.g. pathologies).
- Noise: at the level expected in practice.
- Testing: look beyond the average error, using perturbed data, images from outside the training class and the residual $\|K\Psi_\theta(f)-f\|$.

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

*Outline, to be written out.*

- A learned inverse mixes everything in one map: the physics, the noise level and the image prior. If one of them changes, we have to retrain.
- Alternative: keep the variational formulation of [](./variational_formulations.md) and learn only the regulariser $R_\theta$:

  $$\widetilde u = K_\alpha^\dagger(f^\delta) = \text{argmin}_u\ \textstyle{\frac{1}{2}}\|Ku-f^\delta\|_2^2+\alpha R_\theta(u).$$

- Each ingredient has its own place: $K$ is the physics, $\alpha$ handles the noise level, and $R_\theta$ holds what was learned about images.
- **Price:** each reconstruction requires solving an optimisation problem.

### Parametrising the regulariser

From most interpretable to most flexible:

- **Learned filters:** $R_\theta(u)=\sum_i\sum_x\rho_i\big((h_i * u)(x)\big)$ with learned filters $h_i$ and potentials $\rho_i$.
  - Finite-difference filters with $\rho=|\cdot|$ give (anisotropic) total variation.
  - If $R_\theta$ depends only on $\nabla u$, the Euler-Lagrange equations give a learned nonlinear diffusion, as in the Perona-Malik example.
- **Convex networks:** non-negative weights between layers and convex, non-decreasing activations make $R_\theta$ convex in $u$. Adding $\frac{\mu}{2}\|u\|_2^2$ makes it strongly convex.
- **General networks:** more expressive, but fewer guarantees.
- **Interpretation:** $R_\theta(u)$ can be evaluated for any image, as a score of how plausible it is. The filters can be plotted.

### Guarantees from the variational formulation

- **Result 5 (well-posedness):** if $R_\theta$ is finite and $\mu$-strongly convex, there is a unique minimiser for *every* $K$, $f^\delta$ and $\alpha>0$, not just those used in training. This follows from the [existence and uniqueness theorem](#thm-regularised-existence).
- **Result 6 (stability):** under the same conditions, the [stability theorem](#thm-regularised-stability) gives

  $$\|K_\alpha^\dagger(f)-K_\alpha^\dagger(f')\|_2\leq\frac{1}{2\sqrt{\alpha\mu}}\|f-f'\|_2.$$

  - The bound does not depend on $K$, and for $\mu=1$ it equals the bound for Tikhonov regularisation.
  - Stability is now built in by design, instead of depending on the training data.
- **Result 7 (vanishing noise):** if $\alpha\to0$ and $\delta^2/\alpha\to0$ as the noise level $\delta\to0$, the [convergence theorem](#thm-regularised-convergence) shows that the reconstruction converges to

  $$\text{argmin}_u\ R_\theta(u)\quad\text{such that}\quad Ku=f.$$

  - This generalises the pseudo-inverse, for which $R(u)=\frac12\|u\|_2^2$.
  - The regulariser selects the null-space component, so this still comes from the training data.
- **What the guarantees do not say:** the solution is stable, not necessarily accurate. By Result 2, stability limits the accuracy.
- **Limits of convexity:** for the circle example with $f=0$, a strongly convex regulariser with the same symmetry as the training set again gives $(0,0)$. The non-convex $R(u)=(\|u\|_2^2-1)^2$ recovers both solutions, but uniqueness is lost.

### Learning the regulariser

| Approach | Idea | Needs | Depends on $K$ and noise? |
|---|---|---|---|
| Bilevel | make the reconstruction match $u_j$ | pairs | yes |
| Adversarial | low on true images, high on images with artefacts | unpaired images and data | through the artefacts |
| Prior-based | $R_\theta\approx-\log\pi_{\text{prior}}$ | images only | no |

- **Bilevel learning** is the direct counterpart of the learned inverse:

  $$\min_\theta\frac1N\sum_{j=1}^N\|\widetilde u_\theta(f_j^\delta)-u_j\|_2^2,$$

  with $\widetilde u_\theta(f_j^\delta)$ the solution of the variational problem for data $f_j^\delta$.
  - For smooth $R_\theta$, the gradient follows by differentiating the optimality condition $K^*(K\widetilde u-f^\delta)+\alpha\nabla R_\theta(\widetilde u)=0$.
  - It is expensive, which motivates the section on [unrolling](#sec-unrolled).
- **Prior-based learning** links to the [generative models](#sec-generative-models): the reconstruction is the MAP estimate, with $\alpha=\sigma^2$. One way to learn the prior is through [denoising](#sec-denoisers).

(sec-denoisers)=
### Denoisers as learned priors (plug-and-play)

- **Training a denoiser:** this is the learned inverse with $K=I$. It needs only images, to which we add noise with variance $\tau^2$:

  $$\min_\theta\mathbb{E}\,\|D_\theta(u+\tau\eta)-u\|_2^2, \qquad \eta\sim N(0,I).$$

- **Result 8 (Tweedie's formula):** the ideal denoiser gives the gradient of the log-prior, with $\pi_\tau$ the prior smoothed by the noise:

  $$D(v)=v+\tau^2\nabla\log\pi_\tau(v).$$

- So $\nabla R(v)=(v-D_\theta(v))/\tau^2$ is a learned regulariser, known only through its gradient. That is enough for the gradient-based methods of [](./numerical_optimisation.md).
- **Plug-and-play:** alternatively, use $D_\theta$ in place of the proximal operator in the proximal gradient method or ADMM.
- **Re-use:** training involves neither $K$ nor the measurement noise, so the same denoiser serves many problems.
- **Caveat:** this is a special case of a learned regulariser only if the denoiser comes from one. A trained network is in general not exactly a gradient or a proximal operator, so there may be no underlying $R_\theta$. Results 5-7 then do not apply, and convergence needs extra conditions on $D_\theta$, such as a bounded Lipschitz constant.

### Re-using the regulariser

- **New noise level:** adjust $\alpha$, for example with the parameter-choice strategies of [](./ip_function_spaces.md).
- **New forward operator:** replace $K$. Results 5-7 still hold, but accuracy is not guaranteed.
- **Caveat:** with bilevel learning, $R_\theta$ is mainly shaped where the training operator gave little information. A new operator with a different null-space may rely on parts of $R_\theta$ that were never properly learned.
- *Figure:* one regulariser used for two operators and two noise levels, next to a learned inverse trained for only one of these cases.

(sec-unrolled)=
## Unrolled and learned iterative methods

*Outline, to be written out.*

- A learned inverse is fast but hides the physics. A learned regulariser keeps the physics, but needs many iterations.
- Compromise: take a *fixed, small* number of iterations and learn parts of them. The proximal gradient method of [](./numerical_optimisation.md) alternates a data step and a prior step:

  $$u_{k+1}=\text{prox}_{\lambda\alpha R}\big(u_k-\lambda K^*(Ku_k-f^\delta)\big).$$

### From iterations to a network

- **Unrolling:** stop after $M$ iterations and replace the proximal operator with a learned map:

  $$u_{k+1}=N_{\theta_k}\big(u_k-\lambda_kK^*(Ku_k-f^\delta)\big),\qquad \Psi_\theta(f^\delta)=u_M.$$

- Each iteration is a layer: a fixed linear part from the physics, followed by a learned nonlinear part.
- **Example (LISTA):** for $\ell_1$-regularisation the proximal operator is soft thresholding, which acts as an activation function. The iteration already looks like a neural network.
- **What to learn**, from little to much: only the step sizes $\lambda_k$, one shared $N_\theta$, or a separate $N_{\theta_k}$ for each layer.
- **Variant:** other methods can be unrolled too, such as primal-dual methods or ADMM.

### Training an unrolled method

- End-to-end on pairs, with the same loss as the learned inverse. Result 1 therefore applies again: the ideal output is the posterior mean.
- It can be seen as bilevel learning in which the lower-level problem is solved with only $M$ iterations.
- Compared with AUTOMAP, $K$ is built in and does not have to be learned, so fewer parameters and training pairs are needed.
- **Cost:** each training step applies $K$ and $K^*$ $M$ times and stores all intermediate images.

### Null-space and stability

- **Null-space:** the data step only changes $u_k$ within the range of $K^*$. Null-space components can only come from the networks and the initial guess, so again from the training data.
- **Result 9 (stopping early regularises):** without a network, with $u_0=0$ and a fixed step size $\lambda\leq1/\|K\|_2^2$, $M$ steps give

  $$\Psi(f)=\sum_{i=1}^k r_M(\sigma_i)\langle u_i,f\rangle v_i,\qquad r_M(\sigma)=\frac{1-(1-\lambda\sigma^2)^M}{\sigma}\leq\sqrt{\lambda M},$$

  where $(u_i,v_i,\sigma_i)$ is the singular system of $K$ and $k$ its rank.
  - This is a filter as in [](./discrete_ip_regularization.md), with $1/M$ in the role of $\alpha$.
- **Result 10 (stability):** if each $N_{\theta_k}$ has Lipschitz constant at most $\ell$, the initial guess does not depend on the data and $0\leq\lambda_k\leq2/\|K\|_2^2$, then

  $$\text{Lip}(\Psi_\theta)\leq\|K\|_2\sum_{k=0}^{M-1}\lambda_k\,\ell^{M-k}.$$

  - For $\ell<1$ it is bounded for any $M$, for $\ell=1$ it grows at most linearly with $M$, and for $\ell>1$ possibly exponentially.
- **Built-in physics does not guarantee stability:** freely learned step sizes can reproduce $K^\dagger$ exactly (see the [exercise on learned step sizes](#ex-learned-step-sizes)). Result 2 applies here as well.

### Is there still a variational problem?

- In general not: $\Psi_\theta(f^\delta)$ does not minimise a known functional, so Results 5-7 do not apply. A small residual is not guaranteed either.
- Running more iterations than in training may make the result worse.
- **Way back:** share the weights and iterate until convergence. If the iteration map is a contraction, there is a unique fixed point (deep equilibrium models). If $N_\theta$ is the proximal operator of $\lambda\alpha R_\theta$, this is the learned regulariser again.

## Overview

*Outline, to be written out.*

| | What is learned | $K$ used in reconstruction | Stability | New $K$ or noise level |
|---|---|---|---|---|
| Learned inverse | reconstruction map | no, or only in $K_\alpha^\dagger$ | depends on training | retrain |
| Generative model | prior | yes | posterior is stable for $\sigma>0$ | re-use the prior, sample again |
| Learned regulariser | regulariser | yes | by design, if strongly convex | re-use, adjust $\alpha$ |
| Unrolled method | parts of an iteration | yes | depends on $\ell$, $\lambda_k$ and $M$ | usually retrain |

- **Common theme:** in all four, the null-space components come from the training data.

## Exercises

*Outline, to be written out.*

### Linear learned inverse

Collect the training images and data as columns of $X$ and $Y$, and take $\Psi(f) = Wf$. Show that $W = XY^\dagger$ is the minimum-norm solution of the training problem. For noise-free data, show that $W=K^\dagger$ if $XX^*$ is a (non-zero) multiple of the identity.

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

### Quadratic regulariser

In this and the following two exercises, take $R(u)=\frac12\langle u,Lu\rangle$ with $L$ symmetric positive definite. Show that $\widetilde u=(K^*K+\alpha L)^{-1}K^*f^\delta$. For $L=C^{-1}$, with $C$ the (invertible) covariance of the training images, and $\alpha=\sigma^2$, show that this is the linear learned inverse for noisy training data.

### Re-using a quadratic regulariser

Conclude that $L=C^{-1}$ is the right choice for *every* $K$ and $\sigma$, whereas the linear learned inverse $W$ has to be relearned.

### Null-space components of the regularised solution

Let $\alpha\to0$ and show that, for $L=C^{-1}$, the null-space component is the one found for the noise-free linear learned inverse.

### Stability for smooth regularisers

For differentiable $R_\theta$, give a short proof of Result 6 by subtracting the optimality conditions for $f$ and $f'$.

### Denoiser for a Gaussian prior

Let $u\sim N(0,C)$ with $C$ invertible. Show that the ideal denoiser is $D=C(C+\tau^2I)^{-1}$, and that it is the proximal operator of $\frac{\tau^2}{2}\langle u,C^{-1}u\rangle$. Show that Tweedie's formula gives the quadratic regulariser with $L=(C+\tau^2I)^{-1}$. What happens as $\tau\to0$?

### Convex networks

Show that a network with non-negative weights between layers and convex, non-decreasing activations is a convex function of its input. Why may the weights that act directly on the input be negative?

### Early stopping

Derive the filter $r_M$ in Result 9 and show that $r_M(\sigma)\leq\sqrt{\lambda M}$.

(ex-learned-step-sizes)=
### Learned step sizes

Let $K$ have $M$ distinct non-zero singular values. Show that $M$ gradient steps, starting from $u_0=0$ and with step sizes $\lambda_k=1/\sigma_k^2$, give $K^\dagger$. What does this say about the stability of learned step sizes?

### Linear layers

Take $N(v)=(I+\lambda\alpha L)^{-1}v$ in every layer, with $L$ symmetric positive definite, and show that the fixed point of the iteration is the solution for the quadratic regulariser.

### Soft thresholding as a network

Write the proximal gradient method for $\ell_1$-regularisation as a network with layers $u_{k+1}=S(Wu_k+Bf^\delta)$, where $S$ denotes soft thresholding, and identify $W$ and $B$. This is the starting point of LISTA, in which $W$, $B$ and the threshold are learned.

### Stability of an unrolled method

Prove Result 10. Hint: bound the difference between the iterates for data $f$ and $f'$ recursively.

## Assignments

*Outline, to be written out.*

### Learning to deconvolve

Learn a reconstruction map for the convolution problem from [](./discrete_ip_regularization.md). Design a good and a bad training set, and compare the stability of the resulting maps.

### Uncertainty in deconvolution

Continue with the deconvolution problem of the previous assignment. Fit a linear generative model to the training set and sample the posterior. Test the coverage of the credible intervals for images inside and outside the training class.

### A re-usable regulariser for deconvolution

Learn a regulariser for the deconvolution problem of the first assignment. Re-use it for another kernel width and noise level, and compare the result with the learned inverse.

### Learning step sizes for deconvolution

Learn the step sizes of $M$ gradient steps for the deconvolution problem. Compare the result with a fixed step size, and test what happens for other noise levels and for more than $M$ iterations.
