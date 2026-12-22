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

In [](./discrete_ip_regularization.md) we replaced the (possibly non-existing) inverse of $K$ by the regularised pseudo-inverse $K_\alpha^\dagger$. We *designed* this map: the singular values tell us which components of the data can be trusted, and the regularisation parameter $\alpha$ sets how much we trust them. Here, we *learn* a reconstruction map from examples instead. Given training pairs $(u_j, f_j^\delta)$ of images and corresponding noisy data, we pick a parametrised family of maps $\Psi_\theta : \mathbb{R}^m \rightarrow \mathbb{R}^n$, such as a neural network with weights $\theta$, and solve

```{math}
:label: learned_inverse
\min_\theta \frac{1}{N}\sum_{j=1}^N \|\Psi_\theta(f_j^\delta) - u_j\|_2^2.
```

After training, reconstructing an image from new data only requires evaluating $\Psi_\theta$.

There are many ways to design $\Psi_\theta$, and they differ in how much of our knowledge of $K$ they retain. We discuss the three approaches listed in {numref}`learned_inverse_designs`. A broad overview of data-driven methods for inverse problems is given in {cite}`arridge2019solving`.

```{table} Three designs for a learned reconstruction map. Here, $N_\theta$ denotes a neural network and $K_\alpha^\dagger$ a classical reconstruction method.
:label: learned_inverse_designs

| Approach | Reconstruction map | What is learned |
|---|---|---|
| Pre-processing | $\Psi_\theta = K_\alpha^\dagger\circ N_\theta$ | a correction of the data |
| Post-processing | $\Psi_\theta = N_\theta\circ K_\alpha^\dagger$ | a correction of the image |
| Fully learned | $\Psi_\theta = N_\theta$ | everything, including $K^\dagger$ |
```

For the pseudo-inverse we asked two questions: which solution does it select when $K$ has a null-space, and is the result stable? We will ask the same questions here. As we shall see, the answers depend on the training data at least as much as on the network.

### Pre- and post-processing

The first two approaches combine a classical reconstruction method with a network that corrects its input or its output.

**Pre-processing** corrects the data before reconstruction, for example by removing noise or by filling in missing measurements. Because the last step is the linear map $K_\alpha^\dagger$, the result always lies in the range of $K_\alpha^\dagger$, which is orthogonal to the null-space of $K$. Pre-processing can thus improve the components of the image that we measure, but it cannot add components that we do not measure. The exception is when the network predicts *additional* data, such as missing projection angles in tomography, and we subsequently invert the corresponding, more complete, forward operator. The missing information is then supplied by the network, and hence by the training data.

**Post-processing** corrects the reconstructed image. A well-known example is FBPConvNet {cite}`jin2017deep`, which applies a convolutional network to a filtered back projection from few projection angles. As the classical method has already mapped the data to an image, the network only needs to learn a map from images to images. This is a task for which convolutional networks are well-suited: many artefacts, such as noise and streaks, can be recognised locally. The network can add components in the null-space of $K$, but nothing prevents it from also changing the components that were measured correctly.

An example is shown in {numref}`postprocessing`. To keep the computations light we use a very small network, with a single hidden layer. The convolution filters in the first layer are chosen at random and only the weights of the last layer are learned. The network is then linear in the learned parameters, so that {eq}`learned_inverse` is a linear least-squares problem.

```{figure} #postprocessing-cell
:width: 600px
:label: postprocessing

Post-processing of filtered back projections (FBP) from noisy data for 30 projection angles, using a small convolutional network trained on random combinations of ellipses. Top row: for an image that is similar to the training images, the network removes most of the noise and artefacts. Bottom row: small details, which do not occur in the training images, become fainter and more blurred than they were in the filtered back projection.
```

```{code-cell} ipython3
:label: postprocessing-cell
:tags: [hide-cell]

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300
from numpy.lib.stride_tricks import sliding_window_view
from skimage.transform import radon, iradon

# set random seed
rng = np.random.default_rng(2)

# parameters
n = 128                                      # image size
theta = np.linspace(0,180,30,endpoint=False) # projection angles
sigma = 0.5                                  # noise level
w = 15                                       # filter size
q = 1000                                     # number of filters
N = 25                                       # number of training images

# grid
x = np.linspace(-1,1,n)
xx,yy = np.meshgrid(x,x)

def disk(c,a,phi=0):
    """Indicator function of an ellipse with center c, semi-axes a and angle phi"""
    x1 =  (xx - c[0])*np.cos(phi) + (yy - c[1])*np.sin(phi)
    x2 = -(xx - c[0])*np.sin(phi) + (yy - c[1])*np.cos(phi)
    return 1.0*((x1/a[0])**2 + (x2/a[1])**2 < 1)

def random_image():
    """Sum of random ellipses"""
    u = np.zeros((n,n))
    for _ in range(rng.integers(4,9)):
        u += rng.uniform(.2,.6)*disk(rng.uniform(-.4,.4,2),rng.uniform(.1,.4,2),rng.uniform(0,np.pi))
    return u

def fbp(u):
    """Filtered back projection of noisy data for image u"""
    f = radon(u,theta=theta)
    return iradon(f + sigma*rng.standard_normal(f.shape),theta=theta)

def patches(v):
    """All w x w patches of v, one for each pixel"""
    return sliding_window_view(np.pad(v,w//2),(w,w)).reshape(-1,w*w)

# first layer: random filters followed by a ReLU, the input itself and a constant
A = rng.standard_normal((w*w,q))/w
b = rng.uniform(-1,1,q)
layer1 = lambda P : np.hstack([np.maximum(P@A + b,0),P,np.ones((len(P),1))])

# learn last layer by solving the normal equations, using a random selection of pixels
G = np.zeros((q+w*w+1,q+w*w+1))
h = np.zeros(q+w*w+1)
for j in range(N):
    u = random_image()
    i = rng.choice(n*n,4000,replace=False)
    F = layer1(patches(fbp(u))[i])
    G += F.T@F
    h += F.T@u.ravel()[i]
c = np.linalg.solve(G + 1e-1*np.eye(len(h)),h)

network = lambda v : (layer1(patches(v))@c).reshape(n,n)

# test images: one similar to the training images, one with additional small details
u1 = 0.4*disk((0,0),(.6,.7)) + 0.4*disk((-.2,.2),(.2,.3),.5) + 0.3*disk((.25,-.2),(.15,.25),-.5)
u2 = u1.copy()
for k in range(5):
    u2 += 0.3*disk((-.3+.15*k,-.55),(.025,.025)) + 0.3*disk((.1+.08*k,.35),(.025,.025))

# plot
fig,ax = plt.subplots(2,3)
for k,u in enumerate([u1,u2]):
    v = fbp(u)
    for l,image in enumerate([u,v,network(v)]):
        ax[k,l].imshow(image,vmin=0,vmax=1,cmap='gray')
        ax[k,l].set_xticks([])
        ax[k,l].set_yticks([])

ax[0,0].set_title('ground truth')
ax[0,1].set_title('FBP')
ax[0,2].set_title('post-processed FBP')
ax[0,0].set_ylabel('similar to training images')
ax[1,0].set_ylabel('with small details')

fig.set_figwidth(10)
fig.set_figheight(7)
fig.tight_layout()
plt.show()
```

If we want to be sure that the network only fills in what was not measured, we can build this into the design. This leads to *null-space networks* {cite}`schwab2019deep`:

$$
\Psi_\theta = \left(I + (I - K^\dagger K)N_\theta\right)\circ K_\alpha^\dagger.
$$

Recall that $I - K^\dagger K$ is the orthogonal projection onto the null-space of $K$. Hence $K\Psi_\theta(f) = KK_\alpha^\dagger f$ for all $f$ and any choice of $\theta$: the network cannot change how well the reconstruction fits the data.

### Fully learned reconstruction: AUTOMAP

We can also learn the complete map from data to image. An example of this approach is AUTOMAP {cite}`zhu2018image`. Its first layers are *fully connected*: every output depends on every data point. These layers take over the role of $K^\dagger$. They are followed by convolutional layers, which play the same role as in the post-processing approach.

The appeal of this approach is that we do not need to know $K$. This may be useful when the forward operator is only partially known, or when a good model is too expensive to use. There is a price to pay, however:

* *Size.* A fully connected layer that maps $m$ data points to $n$ pixels has $mn$ weights. For an image of $128\times 128$ pixels and equally many data points, this amounts to $2^{28} \approx 2.7 \cdot 10^8$ weights. For $512 \times 512$ pixels, this is already $256$ times as many. By contrast, the number of weights in a convolutional layer does not depend on the size of the image.
* *Training data.* The network has to learn the physics from examples, including things we know very well, such as the Radon transform. This requires a large number of training pairs.
* *Flexibility.* When the acquisition changes, for example because we use different projection angles, the network has to be trained again.

### What does the network learn?

To find out where the null-space components come from, we consider the ideal situation in which we have infinitely many training pairs and a network that can represent any map. As in [](./statistical_perspective.md), we think of $u$ as a random variable, whose distribution $\pi_{\text{prior}}$ is now the distribution of the training images. The training problem {eq}`learned_inverse` then becomes

```{math}
:label: learned_inverse_expected
\min_\Psi \mathbb{E}\, \|\Psi(f^\delta) - u\|_2^2,
```

where the expectation is taken over both $u$ and $f^\delta$.

````{admonition} Result 1: *The ideal learned inverse*
:class: important
:label: result-conditional-mean

Let $\mathbb{E}\,\|u\|_2^2 < \infty$. The solution of {eq}`learned_inverse_expected` is the *posterior mean* $\Psi(f^\delta) = \mathbb{E}[u \,|\, f^\delta]$. For noise-free data, $f = Ku$, it can be split as

$$
\Psi(f) = \underbrace{K^\dagger f}_{\text{from the data}} + \underbrace{\mathbb{E}\left[(I - K^\dagger K)u \,|\, f\right]}_{\text{from the training images}}.
$$
````

```{admonition} Proof
:class: important, dropdown

Let $\mu(f^\delta) = \mathbb{E}[u \,|\, f^\delta]$. For fixed $f^\delta$, expanding the square gives

$$
\mathbb{E}\left[\|\Psi(f^\delta) - u\|_2^2 \,|\, f^\delta\right] = \|\Psi(f^\delta) - \mu(f^\delta)\|_2^2 + \mathbb{E}\left[\|\mu(f^\delta) - u\|_2^2 \,|\, f^\delta\right],
$$

because the cross term $2\langle \Psi(f^\delta) - \mu(f^\delta), \mu(f^\delta) - \mathbb{E}[u\,|\,f^\delta]\rangle$ vanishes. The second term does not depend on $\Psi$, so the expression is minimal for $\Psi(f^\delta) = \mu(f^\delta)$. Since this holds for every $f^\delta$, it also minimises the expectation over $f^\delta$.

For noise-free data we write $u = K^\dagger K u + (I - K^\dagger K)u = K^\dagger f + (I - K^\dagger K)u$ and take the expectation conditioned on $f$.
```

The first term is familiar: it is the minimum-norm solution. The second term lies in the null-space of $K$ and is the network's best guess of what we did not measure, based on the training images with the same data. The pseudo-inverse sets this component to zero. A learned inverse gives it a non-zero value, which may well make the reconstruction look much better.

It is important to realise that *the measurements can neither confirm nor refute this guess*. Whatever the second term is, it does not contribute to the residual $K\Psi(f) - f$. When the training images are representative of the image we want to reconstruct, the guess will on average be a good one. When they are not, the network may add plausible looking details that are not there, or leave out ones that are. Such errors are often called *hallucinations*.

A second consequence is that the ideal learned inverse returns an *average*. If there are several, very different, images that explain the data equally well, the network does not pick one of them but returns their mean. This explains why learned reconstructions often look somewhat blurred. Moreover, we do not learn from the result that there were several possibilities. We return to this issue in the section on [generative models](#sec-generative-models).

### Stability

The regularised pseudo-inverse is stable because we choose $r_\alpha$ such that small singular values do not lead to large amplification. For a learned inverse, we did not make such a choice explicitly. Can we expect it to be stable nevertheless? We measure stability by the *Lipschitz constant* of $\Psi$, i.e., the smallest $L$ for which

$$
\|\Psi(f) - \Psi(f')\|_2 \leq L \|f - f'\|_2 \quad \text{for all} \quad f,f' \in \mathbb{R}^m.
$$

For a linear map this is the matrix norm. The following result shows that there is a trade-off between stability and accuracy.

````{admonition} Result 2: *Accuracy versus stability*
:class: important
:label: result-accuracy-stability

Let $\Psi : \mathbb{R}^m \rightarrow \mathbb{R}^n$ have Lipschitz constant $L$. For any two images $u, u'$ with noise-free data $f = Ku$ and $f' = Ku'$ we have

$$
\|\Psi(f) - u\|_2 + \|\Psi(f') - u'\|_2 \geq \|u - u'\|_2 - L\,\|K(u - u')\|_2.
$$
````

The proof is left as an [exercise](#ex-accuracy-stability). Now suppose that the difference between the two images lies almost in the null-space of $K$, so that $\|K(u-u')\|_2$ is much smaller than $\|u - u'\|_2$. If $L$ is moderate, the right-hand side is approximately $\|u - u'\|_2$ and the reconstruction must be wrong for at least one of the two images. If, on the other hand, $\Psi$ is accurate for both images, then $L$ must be at least of the order of $\|u - u'\|_2/\|K(u-u')\|_2$, which is large.

This holds for *any* reconstruction method, but has a particular meaning for a learned inverse. The training problem {eq}`learned_inverse` rewards accuracy on the training images, and nothing else. If the training set contains two such images and the network manages to fit both, it *has to be* unstable. A larger network or more training data does not help. More results of this kind can be found in {cite}`gottschling2025troublesome`.

The following example shows that a learned inverse may even be unstable when the pseudo-inverse is perfectly stable.

````{admonition} Example: *An ill-posed learned inverse*

Consider the underdetermined system from [](./discrete_ip_regularization.md), with $K = (1\;\; 1)$ and pseudo-inverse $K^\dagger f = (f/2,f/2)^T$. Since $\|K^\dagger\|_2 = 1/\sqrt{2}$, there is no issue with stability.

Suppose that all training images lie on the curve $u_2 = -u_1 + u_1^3$. The corresponding noise-free data are given by $f = u_1 + u_2 = u_1^3$. For each $f$ there is exactly one image on the curve that fits the data, so the ideal learned inverse is given by

$$
\Psi(f) = \left(f^{1/3}, f - f^{1/3}\right)^T.
$$

This gives a perfect reconstruction for all images on the curve. However, its derivative is unbounded at $f = 0$, so $\Psi$ is not Lipschitz continuous. The reason is that at $u = 0$ the curve is tangent to the null-space of $K$, which is spanned by $(1,-1)^T$. Nearby training images thus differ mainly by an element of the null-space. The ill-posedness is caused entirely by the choice of training images.

The effect of noise in the training data is shown in {numref}`learned_inverse_curve`. By [Result 1](#result-conditional-mean), the ideal learned inverse is now the posterior mean. It is much less steep at $f = 0$, but no longer reproduces the training images exactly.

```{figure} #learned_inverse_curve-cell
:width: 600px
:label: learned_inverse_curve

The ideal learned inverse for training images on the curve $u_2 = -u_1 + u_1^3$, for various noise levels $\sigma$ in the training data. Left: the reconstructed images, together with the training images and the null-space of $K$. Right: the first component of the reconstruction as a function of the data. The larger the noise level in the training data, the smaller the slope at $f=0$.
```
````

```{code-cell} ipython3
:label: learned_inverse_curve-cell
:tags: [hide-cell]

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300

# training images on a curve and corresponding data
t = np.linspace(-1.3,1.3,5001)
u = np.stack([t,-t+t**3])
Ku = u[0] + u[1]

# ideal learned inverse: average of training images, weighted by the likelihood of the data
def Psi(f,sigma):
    weights = np.exp(-(f[:,None] - Ku[None,:])**2/(2*sigma**2))
    return (u@weights.T)/np.sum(weights,axis=1)

f = np.linspace(-1.5,1.5,601)

# plot
fig,ax = plt.subplots(1,2)

ax[0].plot(u[0],u[1],'k',lw=3,alpha=.3,label=r'training images ($\sigma = 0$)')
ax[0].plot([-1,1],[1,-1],'k:',label='null-space')
ax[0].plot(f/2,f/2,'k--',label=r'$K^\dagger f$')
ax[1].plot(f,np.cbrt(f),'k',lw=3,alpha=.3)
ax[1].plot(f,f/2,'k--')
for sigma in [0.05,0.2,0.5]:
    v = Psi(f,sigma)
    ax[0].plot(v[0],v[1],label=r'$\sigma = $'+str(sigma))
    ax[1].plot(f,v[0])

ax[0].set_xlabel(r'$u_1$')
ax[0].set_ylabel(r'$u_2$')
ax[0].set_aspect('equal')
ax[1].set_xlabel(r'$f$')
ax[1].set_ylabel(r'$\Psi_1(f)$')

fig.set_figwidth(10)
fig.tight_layout(rect=(0,.08,1,1))
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=6)
plt.show()
```

There are a few ways to control the stability of a learned inverse.

**Use a stable classical method.** For the post-processing approach we have

$$
\text{Lip}(\Psi_\theta) \leq \text{Lip}(N_\theta)\,\|K_\alpha^\dagger\|_2,
$$

where $\text{Lip}(\cdot)$ denotes the Lipschitz constant. The second factor is under control through $\alpha$. This does not settle the matter, as the network may still have a large Lipschitz constant, but we no longer need the network to undo the ill-posedness of $K$.

**Train with noisy data.** Adding noise to the training data acts as a form of regularisation. To see this, let $f^\delta = f + \epsilon$, with $\epsilon$ having mean zero and variance $\sigma^2 I$, and approximate $\Psi_\theta(f + \epsilon) \approx \Psi_\theta(f) + \nabla \Psi_\theta(f)\epsilon$ for small noise. Taking the expectation over the noise we find

$$
\mathbb{E}_{\epsilon}\,\|\Psi_\theta(f + \epsilon) - u\|_2^2 \approx \|\Psi_\theta(f) - u\|_2^2 + \sigma^2 \|\nabla\Psi_\theta(f)\|_F^2,
$$

where $\|\cdot\|_F$ denotes the Frobenius norm. Training with noise thus approximately penalises large derivatives of $\Psi_\theta$ {cite}`bishop1995training`. (We ignored a second-order term that is also proportional to $\sigma^2$, but which is small when $\Psi_\theta(f)$ fits $u$ well.) In the linear case, this leads to Tikhonov regularisation with $\alpha = \sigma^2$, as you will show in the [exercises](#ex-learned-ill-posedness).

**Penalise the Lipschitz constant.** We can also add a penalty on (an estimate of) the Lipschitz constant to the training problem, or restrict the weights such that the Lipschitz constant is bounded by design.

By [Result 2](#result-accuracy-stability), all of these come at the cost of a lower accuracy for some images. This is the learned counterpart of the bias-variance trade-off. In practice, these precautions are necessary: small perturbations of the data, specifically chosen to have a large effect, were found to cause severe artefacts in the results of several learned reconstruction methods {cite}`antun2020instabilities`.

(sec-training-data)=
### Choosing the training data

Both the null-space components and the stability of the learned inverse are thus determined to a large extent by the training data. When putting together a training set and evaluating the result, it is good to keep the following in mind.

* *Images.* The training images should be representative of the application, *including* rare features that matter. If the goal is to find tumours, a training set of healthy patients is not a good choice, even if healthy patients are far more common.
* *Noise.* The noise in the training data should have the level that we expect in practice. Too little noise leads to an unstable map, while too much noise leads to a needlessly large bias.
* *Simulated data.* We often generate training data by applying $K$ to a set of images. The network then implicitly assumes that $K$ is exact, and may not perform well on real data if it is not.
* *Testing.* A small average error on images that resemble the training images tells us little about either stability or hallucinations. It is therefore useful to also test on data with (worst-case) perturbations and on images with features that were not in the training set. A large residual $\|K\Psi_\theta(f^\delta) - f^\delta\|_2$ indicates that something is wrong. Remember, however, that a small residual does not guarantee that the null-space components are correct.

(sec-generative-models)=
## Generative models

By [Result 1](#result-conditional-mean), the best we can hope for from a learned inverse is the posterior mean $\mathbb{E}[u\,|\,f^\delta]$. This is a single image. It does not tell us how certain we can be of it, and it may not even resemble any of the images we consider plausible. The following example shows how badly this can turn out.

````{admonition} Example: *The mean of two solutions*
:label: example-circle

Consider again $K = (1\;\;1)$, and suppose that the training images are spread uniformly over the unit circle. For noise-free data $f = 0$, there are two images on the circle that fit the data: $(1,-1)^T/\sqrt{2}$ and $(-1,1)^T/\sqrt{2}$. Both are equally likely, so the ideal learned inverse returns their mean, $(0,0)^T$. This is not on the circle, and hence unlike any of the training images.

The same happens for other data. For $|f| < \sqrt{2}$, the two images on the circle that fit the data are each other's mirror image in the line $u_1 = u_2$. Their null-space components cancel, so the posterior mean is $K^\dagger f$. Although the training images contain a lot of information, the ideal learned inverse is no better than the pseudo-inverse.
````

A more informative answer would have been that there are *two* solutions. In [](./statistical_perspective.md) we already saw that the full answer to the inverse problem is the posterior distribution $\pi_{\text{post}}(u|f^\delta)$, and that we can explore it by drawing samples from it. In this section we *learn* to generate such samples.

### Sampling from the posterior

A *generative model* is a map that turns samples from a simple *reference distribution* into samples from a complicated *target distribution*. Here, we use the standard normal distribution as reference and the posterior as target. We thus look for a nonlinear map $T_\phi : \mathbb{R}^n \rightarrow \mathbb{R}^n$, with parameters $\phi$, such that

$$
u = T_\phi(w), \quad w \sim N(0,I),
$$

is a sample from $\pi_{\text{post}}(u|f^\delta)$, for the data $f^\delta$ at hand. We denote the distribution of the generated samples by $\pi_\phi$.

To train the map we need to measure how much $\pi_\phi$ differs from the posterior. A common choice is the *Kullback-Leibler (KL) divergence*, which for two probability densities $\pi$ and $\pi'$ is given by

$$
D_{\text{KL}}(\pi\,\|\,\pi') = \int \pi(u)\log\frac{\pi(u)}{\pi'(u)}\,\mathrm{d}u.
$$

It is non-negative, and zero only if the two distributions are the same. If $T_\phi$ is invertible, we can express it in terms of the reference samples.

````{admonition} Result 3: *Learning to sample*
:class: important
:label: result-learning-to-sample

Let $f^\delta = Ku + \epsilon$ with $\epsilon\sim N(0,\sigma^2I)$, and let $T_\phi$ be differentiable and invertible, with a differentiable inverse. Up to a constant that does not depend on $\phi$, the divergence $D_{\text{KL}}(\pi_\phi\,\|\,\pi_{\text{post}})$ is equal to

```{math}
:label: learning_to_sample
\mathbb{E}_{w}\left[\frac{1}{2\sigma^2}\|KT_\phi(w) - f^\delta\|_2^2 - \log\pi_{\text{prior}}(T_\phi(w)) - \log|\det\nabla T_\phi(w)|\right], \quad w\sim N(0,I).
```

If the family of maps is rich enough to represent the posterior, then $T_\phi(w)$ is a sample from the posterior for any $\phi$ that minimises {eq}`learning_to_sample`.
````

```{admonition} Proof
:class: important, dropdown

Let $\rho$ denote the density of $N(0,I)$. By the change-of-variables formula, the density of $u = T_\phi(w)$ satisfies

$$
\pi_\phi(T_\phi(w)) = \frac{\rho(w)}{|\det\nabla T_\phi(w)|}.
$$

An expectation over $u\sim\pi_\phi$ is the same as an expectation over $w\sim N(0,I)$ with $u = T_\phi(w)$, so

$$
D_{\text{KL}}(\pi_\phi\,\|\,\pi_{\text{post}}) = \mathbb{E}_w\left[\log\rho(w) - \log|\det\nabla T_\phi(w)| - \log\pi_{\text{post}}(T_\phi(w)|f^\delta)\right].
$$

By Bayes' theorem we have

$$
-\log\pi_{\text{post}}(u|f^\delta) = \frac{1}{2\sigma^2}\|Ku - f^\delta\|_2^2 - \log\pi_{\text{prior}}(u) + \text{const}.
$$

The constant, as well as $\mathbb{E}_w[\log\rho(w)]$, does not depend on $\phi$. This gives {eq}`learning_to_sample`.

If the family contains a map for which $\pi_\phi$ is the posterior, the smallest possible value of the divergence is zero. It is attained only when $\pi_\phi$ and $\pi_{\text{post}}$ are equal.
```

The first two terms are familiar. Together they make up the objective that we minimise to find the MAP estimate. The third term is new. It rewards maps that spread out the samples. Without it, the best map would send *every* $w$ to the MAP estimate. Learning to sample is thus a generalisation of the variational approach, in which we look for a whole distribution instead of a single image.

In practice, we replace the expectation by an average over randomly drawn reference samples and minimise over $\phi$ with a gradient-based method. We need to know $K$, $\sigma$ and the prior, but no training pairs. We also do not need the normalisation constant of the posterior, which is usually impossible to compute. The map has to be designed such that it is invertible and such that the determinant is easy to compute, for example by making $\nabla T_\phi$ triangular. Such maps are known as *normalising flows* {cite}`papamakarios2021normalizing`. An early application to inverse problems is given in {cite}`moselhy2012bayesian`.

Once the map is trained, each new sample costs just one evaluation of $T_\phi$. This makes it an attractive alternative to the MCMC methods mentioned in [](./statistical_perspective.md). The mean, the variance, or the probability that a certain feature is present can all be estimated by averaging over samples. When the prior is Gaussian and $T_\phi$ is linear, everything can be worked out by hand; see the [exercises](#ex-gaussian-posterior).

### Amortised sampling

The approach above has two disadvantages: we need an explicit expression for the prior, and we need to train a new map for each new $f^\delta$. If we have training pairs $(u_j,f_j^\delta)$, as we used for the learned inverse, we can avoid both.

The idea is to learn a single map $T_\phi(w,f^\delta)$, which takes the data as additional input and is invertible as a function of $w$. For given data, we denote the distribution of the samples $T_\phi(w,f^\delta)$ by $\pi_\phi(u|f^\delta)$. We pick $\phi$ such that the training images are as likely as possible given their data, i.e., we minimise the average of $-\log\pi_\phi(u_j|f_j^\delta)$. Using the change-of-variables formula again, this can be written as

```{math}
:label: amortised_sampling
\min_\phi \frac{1}{N}\sum_{j=1}^N \left[\frac12\|w_j\|_2^2 + \log|\det\nabla_w T_\phi(w_j,f_j^\delta)|\right], \quad w_j = T_\phi^{-1}(u_j,f_j^\delta),
```

where the inverse is taken with respect to $w$, so that $T_\phi(w_j,f_j^\delta) = u_j$, and where we left out a constant. The first term asks that the training images are mapped back to likely reference samples. The second term prevents the map from spreading out the samples more than necessary. As the objective contains the *inverse* of the map, one often represents $T_\phi^{-1}$ by a network and inverts it when generating samples.

````{admonition} Result 4: *Amortised sampling*
:class: important
:label: result-amortised-sampling

Let $\pi_{\text{prior}}$ be the distribution of the training images, and assume that it has a density. For infinitely many training pairs, the objective in {eq}`amortised_sampling` is, up to a constant that does not depend on $\phi$, equal to

$$
\mathbb{E}_{f^\delta}\left[D_{\text{KL}}\left(\pi_{\text{post}}(\cdot|f^\delta)\,\|\,\pi_\phi(\cdot|f^\delta)\right)\right].
$$

If the family of maps is rich enough, then for any minimiser $\phi$ and almost every $f^\delta$, $T_\phi(w,f^\delta)$ with $w\sim N(0,I)$ is a sample from the posterior.
````

```{admonition} Proof
:class: important, dropdown

For infinitely many pairs, the average becomes an expectation over $(u,f^\delta)$. We first take the expectation over $u$ for fixed $f^\delta$, for which $u\sim\pi_{\text{post}}(\cdot|f^\delta)$. This gives

$$
\mathbb{E}_{u|f^\delta}\left[-\log\pi_\phi(u|f^\delta)\right] = D_{\text{KL}}\left(\pi_{\text{post}}(\cdot|f^\delta)\,\|\,\pi_\phi(\cdot|f^\delta)\right) - \mathbb{E}_{u|f^\delta}\left[\log\pi_{\text{post}}(u|f^\delta)\right].
$$

The last term does not depend on $\phi$. Taking the expectation over $f^\delta$ gives the desired expression. It is non-negative, and zero only if the two distributions are equal for almost every $f^\delta$.
```

The prior does not appear in {eq}`amortised_sampling`: it is learned *implicitly*, through the training images, just as it was for the learned inverse. The two approaches use the same training pairs and are closely related: the learned inverse returns the mean of the posterior, while the amortised map generates samples from it.

This approach is called *amortised* because the costs of the training are spread out over all subsequent reconstructions. Training is expensive, but sampling the posterior for new data is cheap. The price we pay is that we inherit the limitations of the learned inverse. The map is tied to the forward operator and the noise level used in training, and it can only be trusted for data that are similar to the training data. In particular, the variation in the null-space of $K$ still comes entirely from the training images. Other ways to learn to sample from training pairs are discussed in {cite}`adler2018deep`.

### Mode collapse and mode averaging

For both approaches, we assumed that the family of maps is rich enough and that we find the global minimum in training. When the posterior has several *modes*, as in the [example](#example-circle) at the start of this section, this is not easy to achieve. The two approaches then go wrong in different ways. The reason is that the KL divergence is not symmetric: in {eq}`learning_to_sample` we minimise $D_{\text{KL}}(\pi_\phi\,\|\,\pi_{\text{post}})$, whereas in {eq}`amortised_sampling` the two distributions are interchanged.

**Mode collapse.** The divergence $D_{\text{KL}}(\pi_\phi\,\|\,\pi_{\text{post}})$ is an average over the *generated* samples. It is large when we generate samples that are unlikely under the posterior. When we fail to generate samples from one of the modes, however, there are no samples to tell us so. The map may therefore settle for a single mode and ignore the others. For this reason, this divergence is called *mode-seeking*. Mode collapse is hard to detect: all samples look plausible and fit the data, but we severely underestimate the uncertainty. It can help to repeat the training from different initial guesses. Averaging {eq}`learning_to_sample` over many $f^\delta$, in order to amortise it, does not change the nature of the problem.

**Mode averaging.** The divergence $D_{\text{KL}}(\pi_{\text{post}}\,\|\,\pi_\phi)$ is an average over samples *from the posterior*, for which we use the training images. Each training image that is unlikely to be generated is heavily penalised, so ignoring a mode is not an option. This divergence is called *mass-covering*. When the map is too simple to represent separate modes, the only way to cover all of them is to also generate samples in between. These samples may be just as implausible as the posterior mean.

The two problems are each other's opposite. With mode collapse we can trust the individual samples, but not the statistics that we compute from them. With mode averaging, the mean and variance may be fine, but we cannot trust the individual samples. Both are shown in {numref}`posterior_sampling`. The [exercise on bimodal posteriors](#ex-bimodal) works out a simple case.

```{figure} #posterior_sampling-cell
:width: 600px
:label: posterior_sampling

Sampling from the posterior for $K = (1\;\;1)$, $f^\delta = 0$ and $\sigma = 0.2$. The prior is concentrated on a thin ring around the unit circle. Top left: contours of the posterior, which has two modes, and the posterior mean. Top right: samples generated by a nonlinear map, trained by minimising {eq}`learning_to_sample`. Bottom left: the same map, trained from a different initial guess, finds only one of the modes. Bottom right: samples generated by the linear map that minimises $D_{\text{KL}}(\pi_{\text{post}}\,\|\,\pi_\phi)$. They have the correct mean and covariance, but many of them are far from the circle.
```

```{code-cell} ipython3
:label: posterior_sampling-cell
:tags: [hide-cell]

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300
from scipy.optimize import minimize

# set random seed
np.random.seed(1)

# data, noise level and width of the ring
f = 0
sigma = 0.2
tau = 0.1

# negative logarithm of the posterior, up to a constant
def neglogpost(u):
    prior = (np.sqrt(u[0]**2 + u[1]**2) - 1)**2/(2*tau**2)
    return (u[0] + u[1] - f)**2/(2*sigma**2) + prior

# invertible map with triangular Jacobian, in coordinates v[0] (along the null-space of K)
# and v[1] (orthogonal to it); returns the samples and the logarithm of the determinant
Q = np.array([[1,1],[-1,1]])/np.sqrt(2)

def T(w,phi):
    a, b, c, d, e = phi[:15].reshape(5,3)
    h = np.tanh(np.multiply.outer(w[0],np.exp(b)) + c)
    v0 = phi[15] + np.exp(phi[16])*w[0] + h@np.exp(a)
    dv0 = np.exp(phi[16]) + (1 - h**2)@np.exp(a + b)
    s = phi[17] + h@d
    v1 = phi[18] + h@e + np.exp(s)*w[1]
    return Q@np.stack([v0,v1]), np.log(dv0) + s

# training, with the expectation replaced by an average over fixed reference samples
w = np.random.randn(2,2000)
w = np.concatenate((w,-w),axis=1)

def objective(phi):
    u, logdet = T(w,phi)
    return np.mean(neglogpost(u) - logdet)

def train(shift):
    phi = np.zeros(19)
    phi[0:3] = np.log(0.2)
    phi[6:9] = [-1,0,1]
    phi[15] = shift
    phi[16:18] = np.log([0.3,0.2])
    return minimize(objective,phi,method='BFGS',options={'maxiter':300}).x

phi_both = train(0)
phi_collapse = train(0.5)

# mean and covariance of the posterior, computed on a grid
x = np.linspace(-2,2,401)
grid = np.stack(np.meshgrid(x,x))
post = np.exp(-neglogpost(grid))
post = post/np.sum(post)
mean = np.sum(post*grid,axis=(1,2))
cov = np.einsum('kl,ikl,jkl->ij',post,grid,grid) - np.outer(mean,mean)

# generate new samples
w = np.random.randn(2,1000)
samples = [None,
           T(w,phi_both)[0],
           T(w,phi_collapse)[0],
           mean[:,None] + np.linalg.cholesky(cov)@w]
titles = ['posterior','both modes','mode collapse','mode averaging']

# plot
fig,ax = plt.subplots(2,2,sharex=True,sharey=True)
t = np.linspace(0,2*np.pi,200)
for k in range(4):
    axk = ax.flat[k]
    axk.plot(np.cos(t),np.sin(t),'k',lw=3,alpha=.2,label='unit circle')
    axk.plot([-2,2],[2,-2],'k:',label=r'$Ku = f^\delta$')
    if samples[k] is None:
        axk.contour(x,x,post/np.max(post),levels=[.05,.2,.4,.6,.8])
        axk.plot(mean[0],mean[1],'r*',ms=10,label='posterior mean')
    else:
        axk.plot(samples[k][0],samples[k][1],'.',ms=3,alpha=.5)
    axk.set_title(titles[k])
    axk.set_aspect('equal')
    axk.set_xlim(-2,2)
    axk.set_ylim(-2,2)
for k in range(2):
    ax[1,k].set_xlabel(r'$u_1$')
    ax[k,0].set_ylabel(r'$u_2$')

fig.set_size_inches(7,7.5)
fig.tight_layout(rect=(0,.05,1,1))
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='lower center',ncol=3)
plt.show()
```

The nonlinear map in this example is in principle able to represent both modes, but whether it does so depends on the initial guess. A richer family of maps is therefore a remedy for mode averaging, but not automatically for mode collapse.

```{admonition} Remark: *More powerful generative models*
The maps used here are enough to illustrate the ideas, but generating realistic images requires more powerful generative models. Examples are variational autoencoders, generative adversarial networks and diffusion models {cite}`song2021score`. These drop the requirement that the map is invertible with a determinant that is easy to compute, and are trained in a different way.
```

## Learned regularisers

A learned inverse combines everything in a single map: the physics, the noise level and our knowledge of the images. If one of these changes, we have to train again, and it is hard to tell from the trained network what it has learned. An alternative is to keep the variational formulation from [](./variational_formulations.md), and to learn only the regulariser $R_\theta$. The reconstruction is then given by

```{math}
:label: learned_variational
\widetilde{u} = K_\alpha^\dagger(f^\delta) = \underset{u}{\text{argmin}}\ \textstyle{\frac{1}{2}}\|Ku - f^\delta\|_2^2 + \alpha R_\theta(u).
```

Each ingredient now has its own place: $K$ represents the physics, $\alpha$ accounts for the noise level, and $R_\theta$ contains what we learned about the images. Moreover, we can use the theory from [](./variational_formulations.md) to analyse the result. The price we pay is that each reconstruction requires solving an optimisation problem. An overview of this and related approaches, with an emphasis on theoretical guarantees, is given in {cite}`mukherjee2023learned`.

### Parametrising the regulariser

As for the learned inverse, we need to choose a parametrised family. We discuss three options, from most interpretable to most flexible.

**Learned filters.** Many classical regularisers penalise the output of a filter. We can generalise these to

$$
R_\theta(u) = \sum_{i}\sum_{x} \rho_i\left((h_i * u)(x)\right),
$$

where the filters $h_i$ and the functions $\rho_i$ are learned, and the second sum runs over all pixels $x$ {cite}`roth2009fields`. For finite-difference filters and $\rho_i = |\cdot|$ we retrieve (anisotropic) total variation. After training, we can plot the filters and functions to see which features are penalised.

**Convex networks.** We can design a neural network such that its output is a convex function of its input. For example, take

$$
z_{1} = \varphi(A_0u + b_0), \quad z_{k+1} = \varphi(W_kz_k + A_ku + b_k), \quad R_\theta(u) = \sum_i (z_M)_i + \textstyle{\frac{\mu}{2}}\|u\|_2^2,
$$

where the elements of $W_k$ are non-negative and the activation function $\varphi$ (applied element-wise) is convex and non-decreasing, such as the ReLU {cite}`amos2017input`. You will show in the [exercises](#ex-convex-networks) that the network is indeed convex in $u$. Due to the last term, $R_\theta$ is $\mu$-strongly convex.

**General networks.** Finally, we can use any network that maps an image to a number. This is the most expressive option, but as we will see it comes with fewer guarantees.

In all cases, $R_\theta(u)$ can be evaluated for any image $u$. We can interpret it as a score that tells us how implausible the image is, and check whether this agrees with our own judgement.

### Guarantees from the variational formulation

For a strongly convex regulariser, the results from [](./variational_formulations.md) apply directly.

````{admonition} Results 5-7: *Guarantees for a learned regulariser*
:class: important
:label: result-learned-regulariser

Let $R_\theta : \mathbb{R}^n \rightarrow \mathbb{R}$ be $\mu$-strongly convex, with $\mu > 0$. Then, for *any* matrix $K \in \mathbb{R}^{m\times n}$:

**Result 5 (well-posedness).** The variational problem {eq}`learned_variational` has a unique solution for every $f^\delta \in \mathbb{R}^m$ and every $\alpha > 0$.

**Result 6 (stability).** The solution depends continuously on the data:

$$
\|K_\alpha^\dagger(f) - K_\alpha^\dagger(f')\|_2 \leq \frac{1}{2\sqrt{\alpha\mu}}\|f - f'\|_2 \quad \text{for all} \quad f,f' \in \mathbb{R}^m.
$$

**Result 7 (vanishing noise).** Let $f = K\overline{u}$ and $\|f^\delta - f\|_2 \leq \delta$. If we choose $\alpha$ such that $\alpha\rightarrow 0$ and $\delta^2/\alpha\rightarrow 0$ as $\delta\rightarrow 0$, then $K_\alpha^\dagger(f^\delta)$ converges to the solution of

$$
\min_u R_\theta(u) \quad \text{such that} \quad Ku = f.
$$
````

```{admonition} Proof
:class: important, dropdown

A convex function that is finite on all of $\mathbb{R}^n$ is continuous, so $R_\theta$ is proper and l.s.c. Because it is also strongly convex, it is strictly convex, bounded from below and coercive. The results then follow from the theorems on [existence and uniqueness](#thm-regularised-existence), [stability](#thm-regularised-stability) and [convergence](#thm-regularised-convergence), respectively.
```

These results hold regardless of how $R_\theta$ was trained, and for any forward operator. This is a marked difference with the learned inverse, for which stability depended on the training data. Here, stability is built in by design. For $\mu = 1$, the bound is the same as for Tikhonov regularisation.

Result 7 tells us which solution is selected when there are many. The pseudo-inverse picks the solution with the smallest norm; here, we get the one that is most plausible according to $R_\theta$. The null-space component is thus still determined by the training data. The difference is that we can now say in what way.

The guarantees do not tell us that the solution is *accurate*. The trade-off in [Result 2](#result-accuracy-stability) holds for any reconstruction method, including this one: a stable method cannot distinguish images that have almost the same data. There is another price to pay for convexity, as the following example shows.

````{admonition} Example: *The limits of convexity*

We return to the [example](#example-circle) with $K = (1\;\;1)$ and training images on the unit circle. The training images are symmetric, so it is natural to have $R_\theta(-u) = R_\theta(u)$. For $f = 0$, the functional in {eq}`learned_variational` then has the same value for $u$ and $-u$. If $R_\theta$ is strongly convex, the minimiser is unique, so it has to be $(0,0)^T$. This is the mean of the two images on the circle that fit the data, just as we found for the learned inverse.

With the non-convex regulariser $R(u) = (\|u\|_2^2 - 1)^2$, on the other hand, the minimisers are precisely the two images on the circle that fit the data, $\pm(1,-1)^T/\sqrt{2}$. This regulariser describes the training images well, but we have lost uniqueness. Which of the two solutions we find depends on the initial guess of the optimisation method.
````

### Learning the regulariser

It remains to choose $\theta$. We cannot simply ask that $R_\theta$ is small for the training images, as this is achieved by a regulariser that is small for *all* images. The approaches in {numref}`learning_regulariser` each deal with this in a different way.

```{table} Three ways to learn a regulariser.
:label: learning_regulariser

| Approach | Idea | Training data | Depends on $K$ and noise level? |
|---|---|---|---|
| Bilevel | the reconstructions should match the training images | pairs $(u_j,f_j^\delta)$ | yes |
| Adversarial | $R_\theta$ is small for true images and large for images with artefacts | images and data, not paired | through the artefacts |
| Prior-based | $R_\theta \approx -\log\pi_{\text{prior}}$ | images only | no |
```

**Bilevel learning** is the direct counterpart of the learned inverse. We solve

$$
\min_\theta \frac{1}{N}\sum_{j=1}^N\|\widetilde{u}_\theta(f_j^\delta) - u_j\|_2^2,
$$

where $\widetilde{u}_\theta(f_j^\delta)$ is the solution of {eq}`learned_variational` for data $f_j^\delta$ {cite}`kunisch2013bilevel`. The name refers to the fact that evaluating the objective requires solving another optimisation problem. To compute the gradient with respect to $\theta$, we need to know how the solution depends on $\theta$. If $R_\theta$ is sufficiently smooth, this follows from differentiating the optimality condition $K^*(K\widetilde{u} - f^\delta) + \alpha\nabla R_\theta(\widetilde{u}) = 0$, which gives

$$
\frac{\partial\widetilde{u}}{\partial\theta} = -\alpha\left(K^*K + \alpha\nabla^2R_\theta(\widetilde{u})\right)^{-1}\frac{\partial\nabla R_\theta}{\partial\theta}(\widetilde{u}).
$$

For each training pair, computing the gradient thus requires solving a variational problem and a linear system. This is expensive, and one of the motivations for the methods in the section on [unrolling](#sec-unrolled).

**Adversarial learning** teaches the regulariser to tell the difference between true images and images with artefacts. Let $v_j$ be reconstructions obtained with a simple method, such as a filtered back projection. We then solve

$$
\min_\theta \frac{1}{N}\sum_{j=1}^N R_\theta(u_j) - \frac{1}{N}\sum_{j=1}^N R_\theta(v_j),
$$

with an additional penalty that controls the Lipschitz constant of $R_\theta$, since the objective could otherwise be made arbitrarily small {cite}`lunz2018adversarial`. We do not need to solve any variational problems during training, and $v_j$ does not have to be a reconstruction of $u_j$.

**Prior-based learning** uses the relation with the statistical perspective. For Gaussian noise with variance $\sigma^2$, $R_\theta = -\log\pi_{\text{prior}}$ and $\alpha = \sigma^2$, the solution of {eq}`learned_variational` is the MAP estimate. We can thus learn $R_\theta$ by fitting the distribution $\pi_\theta(u) = \exp(-R_\theta(u))/Z_\theta$ to the training images. This is an attractive option, because we need neither data nor knowledge of $K$. It also provides the explicit prior that we needed to [learn to sample](#result-learning-to-sample) from the posterior. The difficulty is that the normalisation constant $Z_\theta$ depends on $\theta$, and is an integral over all possible images. We can avoid this constant by learning the *gradient* of $R_\theta$, which is the topic of the next subsection.

```{admonition} Remark: *Re-using a learned regulariser*
When the noise level changes, we only need to adjust $\alpha$, for example with one of the parameter-choice strategies from [](./ip_function_spaces.md). When the forward operator changes, we replace $K$. For a strongly convex regulariser, Results 5-7 continue to hold in both cases.

This does not guarantee that the result is accurate. A prior-based regulariser is the safest choice, as it was learned from images only. With bilevel learning, and to a lesser extent with adversarial learning, $R_\theta$ is mainly trained to supply what the training operator did not measure. A new operator with a different null-space may rely on aspects of $R_\theta$ that were never properly learned.
```

(sec-denoisers)=
### Denoisers as learned priors (plug-and-play)

Removing noise from an image is the simplest inverse problem of all, with $K = I$. Remarkably, a method that can solve this problem can be used to solve other inverse problems as well. We train a denoiser $D_\theta$ by adding noise with variance $\tau^2$ to the training images and solving

$$
\min_\theta \mathbb{E}\,\|D_\theta(u + \tau\eta) - u\|_2^2, \quad \eta\sim N(0,I).
$$

This is the training problem of the learned inverse for $K = I$, so by [Result 1](#result-conditional-mean) the ideal denoiser returns the posterior mean. The following result shows that it also gives us access to the prior.

````{admonition} Result 8: *Tweedie's formula*
:class: important
:label: result-tweedie

Let $v = u + \tau\eta$ with $u\sim\pi_{\text{prior}}$ and $\eta\sim N(0,I)$, and denote the distribution of $v$ by $\pi_\tau$. The ideal denoiser $D(v) = \mathbb{E}[u\,|\,v]$ satisfies

$$
D(v) = v + \tau^2\nabla\log\pi_\tau(v).
$$
````

```{admonition} Proof
:class: important, dropdown

The density of $v$ is given by

$$
\pi_\tau(v) = \int \pi_{\text{prior}}(u)g(v-u)\,\mathrm{d}u, \quad g(z) = (2\pi\tau^2)^{-n/2}\exp\left(-\frac{\|z\|_2^2}{2\tau^2}\right).
$$

Since $\nabla g(z) = -\tau^{-2}zg(z)$, we find

$$
\tau^2\nabla\pi_\tau(v) = \int (u - v)\pi_{\text{prior}}(u)g(v-u)\,\mathrm{d}u = \left(\mathbb{E}[u\,|\,v] - v\right)\pi_\tau(v),
$$

where we used that the density of $u$ given $v$ is $\pi_{\text{prior}}(u)g(v-u)/\pi_\tau(v)$. Dividing by $\pi_\tau(v)$ gives the desired result.
```

The distribution $\pi_\tau$ is a smoothed version of the prior, which gets closer to the prior as $\tau$ gets smaller. The history of the formula is discussed in {cite}`efron2011tweedie`. It suggests the regulariser $R = -\log\pi_\tau$, of which we only know the gradient:

$$
\nabla R(u) \approx \frac{1}{\tau^2}\left(u - D_\theta(u)\right).
$$

For the gradient-based methods from [](./numerical_optimisation.md) this is all we need. For example, gradient descent becomes

$$
u_{k+1} = u_k - \lambda\left(K^*(Ku_k - f^\delta) + \frac{\alpha}{\tau^2}\left(u_k - D_\theta(u_k)\right)\right).
$$

A closely related method is known as *regularisation by denoising* {cite}`romano2017little`.

We can also use the denoiser in a different way. The proximal operator of $\tau^2R$ solves

$$
\min_u \textstyle{\frac{1}{2}}\|u - v\|_2^2 + \tau^2R(u),
$$

which is itself a variational method for denoising: it gives the MAP estimate for noise with variance $\tau^2$ and prior $\exp(-R)$. The idea of *plug-and-play* methods is to replace the proximal operator by a learned denoiser {cite}`venkatakrishnan2013plug`. The proximal gradient method then becomes

$$
u_{k+1} = D_\theta\left(u_k - \lambda K^*(Ku_k - f^\delta)\right).
$$

The same can be done with ADMM and other splitting methods.

Is this still a variational method? Only if $u - D_\theta(u)$ is the gradient of some function, in the first case, or if $D_\theta$ is the proximal operator of some regulariser, in the second. A trained network in general satisfies neither of these exactly. There may then be no underlying $R_\theta$, and Results 5-7 do not apply. Even convergence of the iterations is not guaranteed without further conditions on $D_\theta$. A simple, but strong, condition is that the Lipschitz constant of $D_\theta$ is smaller than one. For $0 < \lambda \leq 2/\|K\|_2^2$ the plug-and-play iteration is then a contraction, and converges to a unique fixed point.

```{admonition} Remark: *Re-using a denoiser*
Training the denoiser involves neither $K$ nor the noise in the measurements, so the same denoiser can be used for many different problems. In the plug-and-play iteration, the parameter $\alpha$ has disappeared. As $D_\theta$ replaces the proximal operator of $\lambda\alpha R$, its role is taken over by the strength of the denoiser, with $\tau^2 = \lambda\alpha$. To be able to adjust the amount of regularisation, the denoiser should therefore be trained for a range of values of $\tau$.
```

(sec-unrolled)=
## Unrolled and learned iterative methods

A learned inverse is fast, but we do not know what happens inside the network. A learned regulariser keeps the physics and what we learned about the images apart, but we need to solve an optimisation problem for each reconstruction. In this section we look for a middle ground: we take a *fixed, small* number of iterations of an optimisation method, and learn parts of them.

As a starting point we take the proximal gradient method from [](./numerical_optimisation.md). For the variational problem {eq}`learned_variational` with a regulariser $R$, it is given by

$$
u_{k+1} = \text{prox}_{\lambda\alpha R}\left(u_k - \lambda K^*(Ku_k - f^\delta)\right).
$$

Each iteration consists of two steps. The first improves the fit to the data and uses only $K$. The second makes the image more plausible and uses only $R$.

### From iterations to a trained network

We now stop after $M$ iterations, and replace the proximal operator with a network. This is called *unrolling*:

```{math}
:label: unrolled
u_{k+1} = N_{\theta_k}\left(u_k - \lambda_kK^*(Ku_k - f^\delta)\right), \quad k = 0,\ldots,M-1, \qquad \Psi_\theta(f^\delta) = u_M.
```

We can view the result as one large network, in which each iteration is a layer. Every layer has a linear part, which is determined by the physics, followed by a learned, nonlinear part. An overview of such methods is given in {cite}`monga2021algorithm`.

````{admonition} Example: *Learning to find sparse solutions*

For $\ell_1$-regularisation, the proximal operator is soft thresholding, $S_\tau(v) = \text{sign}(v)\max(|v| - \tau,0)$, applied element-wise. The proximal gradient method can then be written as

$$
u_{k+1} = S_\tau(Wu_k + Bf^\delta),
$$

with $W = I - \lambda K^*K$, $B = \lambda K^*$ and $\tau = \lambda\alpha$. This already looks like a neural network, with soft thresholding as activation function. In the *learned iterative soft thresholding algorithm* (LISTA) the matrices $W$, $B$ and the threshold $\tau$ are learned from examples {cite}`gregor2010learning`. The aim is to get a good approximation of the solution in far fewer iterations than the original method needs.
````

We can choose how much to learn. In order of increasing flexibility, we could learn only the step sizes $\lambda_k$, a single network $N_\theta$ that is used in every layer, or a different network $N_{\theta_k}$ for each layer.

An unrolled method is a learned inverse with a special architecture. We train it in the same way, by solving {eq}`learned_inverse` with training pairs $(u_j,f_j^\delta)$, where $\theta$ now contains the parameters of all layers. [Result 1](#result-conditional-mean) thus applies here as well: the best we can achieve is the posterior mean. It is instructive to compare unrolling to the other methods we have seen.

* *AUTOMAP* has to learn the physics from the training pairs. Here, $K$ and $K^*$ are built in. We therefore need fewer parameters, and typically fewer training pairs.
* *Bilevel learning* requires solving a variational problem for each training pair. Here, we replace the solution by the result of only $M$ iterations.
* *Plug-and-play* uses the same iteration. There, however, the denoiser is trained separately, on images only, and can be re-used. Here, the networks are trained to work well in combination with this particular $K$, noise level and number of iterations. This typically gives better results in the situation we trained for, but we have to train again when the situation changes.

To compute the gradient with respect to $\theta$, we need to propagate it through all layers. For each training pair, this requires applying $K$ and $K^*$ a number of times proportional to $M$, and storing all intermediate images. For large-scale problems, such as three-dimensional tomography, this limits the number of layers that we can use.

### Stability

Because the physics is built in, one might expect an unrolled method to be stable. As for the learned inverse, we measure this by the Lipschitz constant.

````{admonition} Result 9: *Stability of an unrolled method*
:class: important
:label: result-unrolled-stability

Let each of the networks $N_{\theta_k}$ in {eq}`unrolled` have Lipschitz constant at most $\ell$, let $0\leq\lambda_k\leq 2/\|K\|_2^2$, and let the initial guess $u_0$ not depend on the data. Then

$$
\text{Lip}(\Psi_\theta) \leq \|K\|_2\sum_{k=0}^{M-1}\lambda_k\,\ell^{M-k}.
$$
````

The proof is left as an [exercise](#ex-unrolled-stability). If $\ell < 1$, the bound remains finite however many layers we use. For $\ell = 1$ it grows at most linearly with $M$, and for $\ell > 1$ it may grow exponentially. If we want a stable method we thus need to control the Lipschitz constants of the networks *and* the step sizes.

Nothing in the training problem ensures this. In fact, if we do not restrict the step sizes, we can choose them such that an unrolled method *without* any network is exactly equal to the pseudo-inverse $K^\dagger$, no matter how ill-conditioned $K$ is. You will show this in the [exercises](#ex-learned-step-sizes). If we train with noise-free data, these step sizes may well be the ones we find. The precautions we discussed for the learned inverse, such as adding noise to the training data, are therefore just as relevant here. By [Result 2](#result-accuracy-stability), they again come at the cost of accuracy.

```{admonition} Remark: *Continuing beyond $M$ iterations*
An unrolled method is trained to give a good result after exactly $M$ iterations. Continuing the iterations only makes sense if all layers are the same, i.e., $N_{\theta_k} = N_\theta$ and $\lambda_k = \lambda$. They then converge to a fixed point

$$u = N_\theta\left(u - \lambda K^*(Ku - f^\delta)\right)$$

under either of the following conditions:

* $N_\theta$ has Lipschitz constant $\ell<1$ and $0<\lambda\leq2/\|K\|_2^2$. The iteration is then a contraction, with a unique fixed point that does not depend on the initial guess. Letting $M\rightarrow\infty$ in Result 9, we see that the fixed point depends on the data with Lipschitz constant at most $\lambda\|K\|_2\,\ell/(1-\ell)$.
* $N_\theta$ is *firmly non-expansive*, meaning that $\|N_\theta(v) - N_\theta(v')\|_2^2 \leq \langle N_\theta(v) - N_\theta(v'),v-v'\rangle$ for all $v,v'$, $0<\lambda<2/\|K\|_2^2$, and a fixed point exists. The proximal operator of a convex function has this property. The fixed point need not be unique.

Convergence does not mean that the fixed point is a good reconstruction, as the training only considered the result after $M$ iterations. Continuing may even make the result worse. To avoid this, we can train the fixed point itself to be close to the training images, as is done in *deep equilibrium models* {cite}`gilton2021deep`.
```

```{admonition} Remark: *Is there still a variational problem?*
In general there is not, for the same reasons as for [plug-and-play](#sec-denoisers), so Results 5-7 do not apply. The exception is when all layers are the same and $N_\theta$ is the proximal operator of $\lambda\alpha R_\theta$ for some convex $R_\theta$. The fixed points are then the solutions of the variational problem {eq}`learned_variational`, and we are back at the learned regulariser.
```

```{admonition} Remark: *Learned primal-dual*
A powerful extension is the *learned primal-dual* method {cite}`adler2018learned`. It unrolls a primal-dual splitting method, which alternates between updates of the image $u$ and of a dual variable $h$ in the data space:

$$h_{k+1} = \Gamma_{\theta_k}(h_k, Ku_k, f^\delta), \qquad u_{k+1} = \Lambda_{\theta_k}(u_k, K^*h_{k+1}).$$

Both proximal operators are replaced by networks, $\Gamma_{\theta_k}$ and $\Lambda_{\theta_k}$, so that the method learns to process the data *and* the image. It thus combines pre- and post-processing in a single method, with $K$ and $K^*$ connecting the two.
```

## Overview

We have seen four ways to combine inverse problems with machine learning. Each of them revisits one of the perspectives from the previous lectures: the (pseudo-)inverse, the posterior distribution, the variational formulation and the iterative method. The main differences are summarised in {numref}`overview_learned_methods`.

```{table} Comparison of the four approaches.
:label: overview_learned_methods

| | What is learned | $K$ used in reconstruction? | Stability | New $K$ or noise level |
|---|---|---|---|---|
| Learned inverse | reconstruction map | no, or only in $K_\alpha^\dagger$ | depends on the training | train again |
| Generative model | sampling map | no, only in training | depends on the training | train again |
| Learned regulariser | regulariser | yes | by design, if strongly convex | replace $K$, adjust $\alpha$ |
| Unrolled method | parts of an iteration | yes | by design, if $\ell$ and $\lambda_k$ are bounded | train again |
```

The approaches also have a lot in common.

* *What we do not measure comes from the training data.* The data only determine the component of the image that is orthogonal to the null-space of $K$. The other component is supplied by the training images, either directly or through a learned regulariser or prior. The data cannot tell us whether it is correct.
* *There is no free lunch.* By [Result 2](#result-accuracy-stability), *no* method can be both stable and accurate for images that differ substantially but have almost the same data. Learning does not remove the ill-posedness of the problem. It does allow us to make a better informed choice between accuracy and stability, for the images that we expect to see.
* *The posterior mean has its limits.* A learned inverse and an unrolled method, when trained with the squared error, both approximate the posterior mean. If very different images fit the data, their mean may not be a plausible image. A generative model can show us the alternatives.

Which approach to use depends on the application. If we have many training pairs, the measurement setup is fixed, and reconstructions need to be fast, a learned inverse or an unrolled method is a natural choice. When $K$ is known, it is usually a good idea to use it, and not to learn what we already know. If we only have images, or if the setup changes often, a learned regulariser or a denoiser is more suitable, as we can re-use it. The same holds if we need guarantees on the stability, provided that we choose a strongly convex regulariser. If the reconstruction is used to make important decisions, and we need to know how certain we can be of what we see, a generative model gives the most complete answer.

In all cases, the result is only as good as the training data. The advice on [choosing the training data](#sec-training-data) therefore applies to every method in this chapter: test not only on images that resemble the training images, but also on perturbed data and on images with features that the method has never seen.

## Exercises

### Linear learned inverse

Collect the training images and data as columns of the matrices $X = (u_1, \ldots, u_N)$ and $Y = (f_1^\delta, \ldots, f_N^\delta)$, and consider a linear reconstruction map $\Psi(f) = Wf$ with $W\in\mathbb{R}^{n\times m}$.

1. Show that $W = XY^\dagger$ solves the training problem {eq}`learned_inverse`, and that it is the solution with the smallest Frobenius norm.
2. For noise-free data, show that $W=K^\dagger$ if $XX^*$ is a (non-zero) multiple of the identity.

```{admonition} Answer
:class: hint, dropdown

1. The training problem is equivalent to minimising $\|WY - X\|_F^2 = \|Y^*W^* - X^*\|_F^2$. This is a separate least-squares problem with matrix $Y^*$ for each column of $W^*$. The minimum-norm solution is given by the pseudo-inverse, so $W^* = (Y^*)^\dagger X^* = (Y^\dagger)^*X^*$ and hence $W = XY^\dagger$.

2. Let $XX^* = cI$ with $c > 0$ and $Y = KX$. Using $Y^\dagger = Y^*(YY^*)^\dagger$ we find

$$W = XX^*K^*(KXX^*K^*)^\dagger = cK^*(cKK^*)^\dagger = K^*(KK^*)^\dagger = K^\dagger.$$
```

(ex-null-space-components)=
### Null-space components

We continue with the linear learned inverse for noise-free data. Let $C = \frac{1}{N}XX^*$ and let $K = U_k\Sigma_kV_k^*$ have rank $k$. Collect an orthonormal basis for the null-space of $K$ in the columns of $V_0$. Define $C_{kk} = V_k^*CV_k$ and $C_{0k} = V_0^*CV_k$, and assume that $C_{kk}$ is invertible.

1. Show that $W = K^\dagger + V_0C_{0k}C_{kk}^{-1}\Sigma_k^{-1}U_k^*$.
2. Interpret the second term. When does it vanish?

```{admonition} Answer
:class: hint, dropdown

1. As in the previous exercise we have $W = CK^*(KCK^*)^\dagger$. We find $KCK^* = U_k\Sigma_kC_{kk}\Sigma_kU_k^*$, so $(KCK^*)^\dagger = U_k\Sigma_k^{-1}C_{kk}^{-1}\Sigma_k^{-1}U_k^*$. Because $V_kV_k^* + V_0V_0^* = I$ we can write $CK^* = CV_k\Sigma_kU_k^* = (V_kC_{kk} + V_0C_{0k})\Sigma_kU_k^*$. Multiplying the two gives

$$W = (V_k + V_0C_{0k}C_{kk}^{-1})\Sigma_k^{-1}U_k^*,$$

and the first term is $K^\dagger = V_k\Sigma_k^{-1}U_k^*$.

2. The second term predicts the null-space component from the measured component $V_k^*u = \Sigma_k^{-1}U_k^*f$ through *linear regression* on the training images. It is the linear counterpart of the second term in [Result 1](#result-conditional-mean). It vanishes when $C_{0k} = 0$, i.e., when the two components are uncorrelated in the training images. The training images then give us no (linear) information on the null-space.
```

(ex-learned-ill-posedness)=
### Ill-posedness of the learned inverse

1. Under the assumptions of the previous exercise, show that $\|W\|_2\geq\|K^\dagger\|_2$. What does this say about training with noise-free data?
2. Now add noise to the training data, $f_j^\delta = Ku_j + \epsilon_j$, with $\epsilon_j$ independent of the images, with mean zero and variance $\sigma^2I$. Show that for $N\rightarrow\infty$ we get $W = CK^*(KCK^* + \sigma^2I)^{-1}$, with $C$ now denoting the limit of $\frac{1}{N}XX^*$. Show that $C = I$ yields Tikhonov regularisation.

```{admonition} Answer
:class: hint, dropdown

1. The two terms of $W$ map to orthogonal subspaces, so

$$\|Wf\|_2^2 = \|K^\dagger f\|_2^2 + \|V_0C_{0k}C_{kk}^{-1}\Sigma_k^{-1}U_k^*f\|_2^2 \geq \|K^\dagger f\|_2^2$$

for all $f$, and hence $\|W\|_2 \geq \|K^\dagger\|_2 = 1/\sigma_k$. A rich set of training images with noise-free data thus leads to a learned inverse that is at least as unstable as the pseudo-inverse.

2. Let $E = (\epsilon_1, \ldots, \epsilon_N)$ so that $Y = KX + E$. By the law of large numbers we have $\frac{1}{N}EE^* \rightarrow \sigma^2I$ and $\frac{1}{N}XE^* \rightarrow 0$. Hence $\frac{1}{N}XY^* \rightarrow CK^*$ and $\frac{1}{N}YY^* \rightarrow KCK^* + \sigma^2I$. Since the latter is invertible, $W = XY^*(YY^*)^{-1}$ converges to the given expression.

For $C = I$ we get $W = K^*(KK^* + \sigma^2I)^{-1}$. From $K^*(KK^* + \sigma^2I) = (K^*K + \sigma^2I)K^*$ it follows that this is equal to $(K^*K + \sigma^2I)^{-1}K^*$, which is Tikhonov regularisation with $\alpha = \sigma^2$.
```

(ex-accuracy-stability)=
### Accuracy versus stability

1. Prove [Result 2](#result-accuracy-stability).
2. Let $\Psi$ be exact for two training images $u$ and $u'$ with $K(u-u') \neq 0$. Give a lower bound for its Lipschitz constant. What happens if $K(u-u') = 0$ and $u \neq u'$?

```{admonition} Answer
:class: hint, dropdown

1. By the triangle inequality we have

$$\|u - u'\|_2 \leq \|u - \Psi(f)\|_2 + \|\Psi(f) - \Psi(f')\|_2 + \|\Psi(f') - u'\|_2.$$

The middle term is bounded by $L\|f - f'\|_2 = L\|K(u-u')\|_2$. Re-arranging gives the desired result.

2. The left-hand side in Result 2 is zero, so $L \geq \|u-u'\|_2/\|K(u-u')\|_2$. If $K(u-u') = 0$ the two images have the same data, so $\Psi$ cannot be exact for both.
```

(ex-gaussian-posterior)=
### Gaussian posterior

In this and the following three exercises we take the prior $N(0,C)$ with $C$ invertible, and noise $\epsilon\sim N(0,\sigma^2I)$. Show that the posterior is Gaussian with covariance and mean

$$S = (C^{-1} + \sigma^{-2}K^*K)^{-1}, \qquad m = \sigma^{-2}SK^*f^\delta.$$

```{admonition} Answer
:class: hint, dropdown

Up to a constant, we have

$$-\log\pi_{\text{post}}(u|f^\delta) = \frac{1}{2\sigma^2}\|Ku - f^\delta\|_2^2 + \frac12\langle u, C^{-1}u\rangle = \frac12\langle u,S^{-1}u\rangle - \sigma^{-2}\langle u,K^*f^\delta\rangle + \text{const}.$$

Because $\sigma^{-2}K^*f^\delta = S^{-1}m$, completing the square gives $\frac12\langle u - m,S^{-1}(u-m)\rangle + \text{const}$, which corresponds to $N(m,S)$.
```

### Learning to sample

Take $T(w) = c + Bw$ with $B$ invertible.

1. Show that minimising the objective in [Result 3](#result-learning-to-sample) gives $c = m$ and $BB^* = S$, with $m$ and $S$ from the previous exercise. Is $B$ unique?
2. What happens if we leave out the log-determinant?

```{admonition} Answer
:class: hint, dropdown

1. By the previous exercise, the first two terms of the objective are $\frac12\langle u-m,S^{-1}(u-m)\rangle + \text{const}$ with $u = c + Bw$. Since $\mathbb{E}[w] = 0$ and $\mathbb{E}[ww^*] = I$, the objective is

$$\frac12\langle c-m,S^{-1}(c-m)\rangle + \frac12\|S^{-1/2}B\|_F^2 - \log|\det B| + \text{const}.$$

The first term gives $c = m$. For the others, let $\mu_i$ denote the singular values of $S^{-1/2}B$. Then $\log|\det B| = \sum_i\log\mu_i + \text{const}$, so we need to minimise $\sum_i\left(\frac12\mu_i^2 - \log\mu_i\right)$. The minimum is attained for $\mu_i = 1$, so $S^{-1/2}B$ is an orthogonal matrix and $BB^* = S$. The matrix $B$ is not unique: we can replace it by $BQ$ for any orthogonal $Q$. This is because $Qw$ has the same distribution as $w$.

2. We then minimise $\frac12\|S^{-1/2}B\|_F^2$, which gives $B = 0$. All samples are equal to $m$, which is also the MAP estimate.
```

### Amortisation

1. Conclude from the previous exercises that a map of the form $T(w,f^\delta) = Wf^\delta + Bw$ can sample from the posterior for *all* data.
2. Show that learning $W$ and $B$ from infinitely many training pairs, as in [Result 4](#result-amortised-sampling), gives $Wf^\delta = m$ and $BB^* = S$. Do we need to know $C$?

```{admonition} Answer
:class: hint, dropdown

1. The mean $m = \sigma^{-2}SK^*f^\delta$ is linear in $f^\delta$ and the covariance $S$ does not depend on $f^\delta$. We can thus take $W = \sigma^{-2}SK^*$ and one $B$ with $BB^* = S$ for all data.

2. We have $T^{-1}(u,f^\delta) = B^{-1}(u - Wf^\delta)$, so the objective is

$$\frac12\mathbb{E}\,\|B^{-1}(u - Wf^\delta)\|_2^2 + \log|\det B|.$$

Write $u - Wf^\delta = (u - m) + (m - Wf^\delta)$. Given $f^\delta$, the first part has mean zero and covariance $S$, while the second part is fixed. The first term is therefore equal to $\frac12\|B^{-1}S^{1/2}\|_F^2 + \frac12\mathbb{E}\,\|B^{-1}(m - Wf^\delta)\|_2^2$. The latter vanishes for $Wf^\delta = m$. With $\mu_i$ the singular values of $B^{-1}S^{1/2}$ it remains to minimise $\sum_i\left(\frac12\mu_i^2 - \log\mu_i\right)$, which gives $\mu_i = 1$ and hence $BB^* = S$.

We do not need to know $C$: the objective only involves the training pairs. The covariance $C$ is learned implicitly.
```

(ex-posterior-mean)=
### Posterior mean and the learned inverse

Show that $m = Wf^\delta$, with $W$ the linear learned inverse for noisy training data from the [exercise on ill-posedness](#ex-learned-ill-posedness). What do we get for $C = I$?

```{admonition} Answer
:class: hint, dropdown

We have

$$S^{-1}CK^* = K^* + \sigma^{-2}K^*KCK^* = \sigma^{-2}K^*(KCK^* + \sigma^2I).$$

Multiplying by $S$ from the left and by $(KCK^* + \sigma^2I)^{-1}$ from the right gives $\sigma^{-2}SK^* = CK^*(KCK^* + \sigma^2I)^{-1} = W$. For $C = I$ this is Tikhonov regularisation with $\alpha = \sigma^2$. In the Gaussian case, the ideal learned inverse is thus linear.
```

(ex-bimodal)=
### Fitting a bimodal posterior

Consider a one-dimensional posterior with two modes,

$$\pi_{\text{post}} = \textstyle{\frac12}N(-1,s^2) + \textstyle{\frac12}N(1,s^2),$$

with $s \ll 1$, and the linear map $T(w) = c + bw$ with $b > 0$ and $w\sim N(0,1)$. The generated samples then have distribution $\pi_\phi = N(c,b^2)$.

1. Find the $c$ and $b$ that minimise $D_{\text{KL}}(\pi_{\text{post}}\,\|\,\pi_\phi)$. Sketch the result. What goes wrong?
2. Now consider $D_{\text{KL}}(\pi_\phi\,\|\,\pi_{\text{post}})$. Show that it is at most $\log 2$ for $c = 1$, $b = s$. Show that for $c = 0$ it tends to infinity as $s\rightarrow 0$, whatever the value of $b$. What goes wrong here?
3. *Bonus:* What kind of map, or network architecture, could represent both modes? Would this be enough to avoid the problems found above?

```{admonition} Answer
:class: hint, dropdown

1. Up to a constant, the divergence is

$$-\mathbb{E}_{u\sim\pi_{\text{post}}}\left[\log\pi_\phi(u)\right] = \log b + \frac{\mathbb{E}\,(u-c)^2}{2b^2} + \text{const}.$$

It is minimised by the mean and variance of the posterior: $c = 0$ and $b^2 = 1 + s^2$. The result is a wide Gaussian centred between the modes, where the posterior is almost zero. This is mode averaging.

2. For $c = 1$, $b = s$ we have $\pi_{\text{post}} \geq \frac12\pi_\phi$, so $\log(\pi_\phi/\pi_{\text{post}}) \leq \log 2$ and the same holds for its mean. For $c = 0$ we use that $\pi_{\text{post}}(u) \leq \frac{1}{s\sqrt{2\pi}}\exp\left(-\frac{(|u|-1)^2}{2s^2}\right)$ to find

$$D_{\text{KL}}(\pi_\phi\,\|\,\pi_{\text{post}}) \geq \frac{\mathbb{E}\,(b|w|-1)^2}{2s^2} + \log\frac{s}{b} - \frac12.$$

Since $\mathbb{E}|w| = \sqrt{2/\pi}$, we have $\mathbb{E}\,(b|w|-1)^2 = b^2 - 2b\sqrt{2/\pi} + 1 \geq 1 - 2/\pi > 0$, and it grows like $b^2$ for large $b$. The first term therefore dominates as $s\rightarrow0$. It is much better to describe one mode well than to cover both: this is mode collapse. By symmetry, $c = -1$ is just as good, and the initialisation determines which mode is found.

3. The map needs to be nonlinear. In one dimension, $T = F^{-1}\circ\Phi$ is exact, with $F$ and $\Phi$ the cumulative distribution functions of the posterior and the standard normal distribution. A network with enough layers can approximate it. However, the samples have to be split at $w = 0$, where the slope is $T'(0) = s\,e^{1/(2s^2)}$. A continuous map can thus only separate the modes by being extremely steep, and always generates some samples in between.

    An alternative is to build the modes into the architecture: first pick one of several maps $T_k(w) = c_k + b_kw$ at random, with learned probabilities, and then apply it. This is a *mixture* model, and two components are enough here.

    A richer map solves mode averaging, as the posterior can now be represented. It does not automatically solve mode collapse: both components may still end up in the same mode, which remains a poor solution in which the training can get stuck.
```

### Quadratic regulariser

In this and the following two exercises we take $R(u) = \frac12\langle u,Lu\rangle$ with $L$ symmetric positive definite.

1. Show that the solution of {eq}`learned_variational` is $\widetilde{u} = (K^*K + \alpha L)^{-1}K^*f^\delta$.
2. Let $C$ denote the (invertible) covariance matrix of the training images. Show that for $L = C^{-1}$ and $\alpha = \sigma^2$ we get the linear learned inverse for noisy training data from the [exercise on ill-posedness](#ex-learned-ill-posedness).

```{admonition} Answer
:class: hint, dropdown

1. The functional is differentiable and strictly convex, so the solution is found by setting the gradient to zero: $K^*(K\widetilde{u} - f^\delta) + \alpha L\widetilde{u} = 0$. The matrix $K^*K + \alpha L$ is positive definite, and hence invertible.

2. We have $(K^*K + \sigma^2C^{-1})CK^* = K^*KCK^* + \sigma^2K^* = K^*(KCK^* + \sigma^2I)$. Multiplying with the inverses from the left and the right gives

$$(K^*K + \sigma^2C^{-1})^{-1}K^* = CK^*(KCK^* + \sigma^2I)^{-1} = W.$$
```

### Re-using a quadratic regulariser

1. Conclude from the previous exercise that $L = C^{-1}$ is the right choice for *every* $K$ and $\sigma$, whereas the linear learned inverse $W$ has to be relearned.
2. Take $C = \begin{pmatrix}1&\rho\\\rho&1\end{pmatrix}$ with $|\rho| < 1$, and consider the operators $K_1 = (1\;\;0)$ and $K_2 = (0\;\;1)$ with noise levels $\sigma_1$ and $\sigma_2$. Compute the solution with $L = C^{-1}$ in both cases, with $\alpha$ adjusted to the noise level. Compare this to using the linear learned inverse for $K_1$ and $\sigma_1$ in both cases. What goes wrong if only the noise level changes, and what if the operator changes?

```{admonition} Answer
:class: hint, dropdown

1. The regulariser with $L = C^{-1}$ depends on the training images only. With this choice, $K$ and $\alpha = \sigma^2$ enter through the variational problem, and for each combination we retrieve the corresponding linear learned inverse. The matrix $W$ itself depends on both $K$ and $\sigma$.

2. We use the expression $\widetilde{u} = CK^*(KCK^* + \sigma^2I)^{-1}f^\delta$. For both operators, $KCK^* = 1$, so

$$\widetilde{u} = \frac{f^\delta}{1 + \sigma_1^2}\begin{pmatrix}1\\\rho\end{pmatrix} \quad \text{for} \quad K_1, \qquad \widetilde{u} = \frac{f^\delta}{1 + \sigma_2^2}\begin{pmatrix}\rho\\1\end{pmatrix} \quad \text{for} \quad K_2.$$

The measured pixel is slightly reduced to account for the noise, and the other pixel is predicted from it using the correlation $\rho$. The linear learned inverse returns the first expression in both cases. If only the noise level changes, the result has the right direction but is multiplied by the wrong factor. If the operator changes, the learned inverse assigns the measurement to the wrong pixel.
```

### Null-space components of the regularised solution

Take $L = C^{-1}$ and let $\alpha\rightarrow 0$. Show that the solution converges to the noise-free linear learned inverse, $W = CK^*(KCK^*)^\dagger$, applied to the data. What does this say about the null-space component?

```{admonition} Answer
:class: hint, dropdown

Let $B = KC^{1/2}$. As in the previous exercises we have

$$\widetilde{u} = CK^*(KCK^* + \alpha I)^{-1}f^\delta = C^{1/2}B^*(BB^* + \alpha I)^{-1}f^\delta.$$

The matrix $B^*(BB^* + \alpha I)^{-1}$ is the Tikhonov-regularised pseudo-inverse of $B$, which converges to $B^\dagger = B^*(BB^*)^\dagger$ as $\alpha\rightarrow 0$. The limit is $C^{1/2}B^*(BB^*)^\dagger f^\delta = CK^*(KCK^*)^\dagger f^\delta$.

In the exercise on [null-space components](#ex-null-space-components) we saw that the null-space component of $Wf$ is predicted from the measured component by linear regression on the training images. The same thus holds for the regularised solution. This agrees with Result 7: among all solutions of $Ku = f$, we find the one for which $\langle u,C^{-1}u\rangle$ is smallest.
```

### Stability for smooth regularisers

Let $R_\theta$ be differentiable and $\mu$-strongly convex, so that $\langle\nabla R_\theta(u) - \nabla R_\theta(u'),u-u'\rangle \geq \mu\|u-u'\|_2^2$. Give a short proof of Result 6 by subtracting the optimality conditions for data $f$ and $f'$.

```{admonition} Answer
:class: hint, dropdown

Let $u$ and $u'$ be the solutions for data $f$ and $f'$, and let $d = u - u'$. Subtracting the optimality conditions gives

$$K^*Kd + \alpha\left(\nabla R_\theta(u) - \nabla R_\theta(u')\right) = K^*(f - f').$$

Taking the inner product with $d$ and using strong convexity, we find

$$\|Kd\|_2^2 + \alpha\mu\|d\|_2^2 \leq \langle Kd,f-f'\rangle \leq \|Kd\|_2^2 + \textstyle{\frac14}\|f-f'\|_2^2,$$

where the last step follows from $\|Kd - \frac12(f-f')\|_2^2 \geq 0$. Hence $\|d\|_2 \leq \frac{1}{2\sqrt{\alpha\mu}}\|f-f'\|_2$.
```

### Denoiser for a Gaussian prior

Let $u\sim N(0,C)$ with $C$ invertible.

1. Show that the ideal denoiser is $D = C(C + \tau^2I)^{-1}$, and that it is the proximal operator of $\tau^2R$ with $R(u) = \frac12\langle u,C^{-1}u\rangle$.
2. Show that Tweedie's formula gives a quadratic regulariser with $L = (C + \tau^2I)^{-1}$. What happens as $\tau\rightarrow 0$?

```{admonition} Answer
:class: hint, dropdown

1. The ideal denoiser is the posterior mean for $K = I$ and $\sigma = \tau$. By the exercise on the [posterior mean](#ex-posterior-mean), this is $C(C + \tau^2I)^{-1}v$. The proximal operator minimises $\frac12\|u-v\|_2^2 + \frac{\tau^2}{2}\langle u,C^{-1}u\rangle$, so it is given by $(I + \tau^2C^{-1})^{-1}v = C(C + \tau^2I)^{-1}v$. The two are equal because the posterior mean and the MAP estimate coincide in the Gaussian case.

2. We have

$$\nabla R(v) = \frac{1}{\tau^2}\left(v - Dv\right) = \frac{1}{\tau^2}\left((C + \tau^2I) - C\right)(C + \tau^2I)^{-1}v = (C + \tau^2I)^{-1}v,$$

which is the gradient of $\frac12\langle v,(C + \tau^2I)^{-1}v\rangle$. Indeed, $v = u + \tau\eta$ has covariance $C + \tau^2I$. As $\tau\rightarrow 0$ we retrieve $L = C^{-1}$.
```

(ex-convex-networks)=
### Convex networks

Consider the convex network from the section on learned regularisers.

1. Show that $R_\theta$ is a convex function of $u$ if the elements of $W_k$ are non-negative and $\varphi$ is convex and non-decreasing.
2. Why may the elements of $A_k$, which act directly on the input, be negative?

```{admonition} Answer
:class: hint, dropdown

1. We use induction to show that all elements of $z_k$ are convex functions of $u$. If $g$ is convex and $\varphi$ is convex and non-decreasing, then $\varphi\circ g$ is convex, because for $t\in[0,1]$

$$\varphi(g(tu + (1-t)u')) \leq \varphi(tg(u) + (1-t)g(u')) \leq t\varphi(g(u)) + (1-t)\varphi(g(u')).$$

The elements of $A_0u + b_0$ are affine in $u$, and hence convex, so the elements of $z_1$ are convex. If the elements of $z_k$ are convex, then so are those of $W_kz_k + A_ku + b_k$, as these are the sum of a combination of convex functions with non-negative weights and an affine function. Hence, the elements of $z_{k+1}$ are convex. Finally, $R_\theta$ is a sum of convex functions.

2. An affine function is convex, regardless of the sign of its coefficients. For $W_k$ this does not work, because $-g$ is in general not convex when $g$ is.
```

(ex-learned-step-sizes)=
### Learned step sizes

Let $K$ have $M$ distinct non-zero singular values, $s_0 > s_1 > \ldots > s_{M-1} > 0$. We perform $M$ gradient steps, $u_{k+1} = u_k - \lambda_kK^*(Ku_k - f)$, starting from $u_0 = 0$.

1. Show that the step sizes $\lambda_k = 1/s_k^2$ give $u_M = K^\dagger f$.
2. What does this say about the stability of a method with learned step sizes? Why does it not contradict [Result 9](#result-unrolled-stability)?

```{admonition} Answer
:class: hint, dropdown

1. Let $(u_i,v_i,\sigma_i)$ denote the singular system of $K$, and let $c_{k,i} = \langle v_i,u_k\rangle$ be the coefficients of the iterates. They satisfy

$$c_{k+1,i} = c_{k,i} - \lambda_k\sigma_i\left(\sigma_ic_{k,i} - \langle u_i,f\rangle\right).$$

The difference with the coefficients of the pseudo-inverse, $e_{k,i} = c_{k,i} - \langle u_i,f\rangle/\sigma_i$, thus satisfies $e_{k+1,i} = (1 - \lambda_k\sigma_i^2)e_{k,i}$, so that

$$e_{M,i} = e_{0,i}\prod_{k=0}^{M-1}(1 - \lambda_k\sigma_i^2).$$

Each $\sigma_i$ is equal to one of the $s_k$, for which $1 - \lambda_k\sigma_i^2 = 0$. Hence $e_{M,i} = 0$ for all $i$. Since the iterates start at zero and all updates are in the range of $K^*$, there is no null-space component, so $u_M = K^\dagger f$.

2. The Lipschitz constant of the method is $\|K^\dagger\|_2 = 1/s_{M-1}$, which is large if $K$ is ill-conditioned. Learned step sizes can thus undo the regularising effect of stopping after a small number of iterations. For noise-free training data, this choice gives a perfect fit when the images have no null-space components. There is no contradiction with Result 9, as the condition $\lambda_k\leq 2/\|K\|_2^2 = 2/s_0^2$ is violated when $s_{M-1} < s_0/\sqrt{2}$.
```

### Linear layers

Take the linear map $N(v) = (I + \lambda\alpha L)^{-1}v$ in every layer, with $L$ symmetric positive definite, and a fixed step size $0 < \lambda\leq 2/\|K\|_2^2$. Show that the iteration converges for $M\rightarrow\infty$, and that the limit is the solution of the variational problem with the quadratic regulariser $R(u) = \frac12\langle u,Lu\rangle$.

```{admonition} Answer
:class: hint, dropdown

Let $\mu > 0$ denote the smallest eigenvalue of $L$. The Lipschitz constant of $N$ is $\|(I + \lambda\alpha L)^{-1}\|_2 = 1/(1 + \lambda\alpha\mu) < 1$. Since $\|I - \lambda K^*K\|_2\leq 1$, the iteration is a contraction, and converges to a unique fixed point. This fixed point satisfies

$$(I + \lambda\alpha L)u = u - \lambda K^*(Ku - f^\delta),$$

and hence $K^*(Ku - f^\delta) + \alpha Lu = 0$. This is the optimality condition of the variational problem. Indeed, $N$ is the proximal operator of $\lambda\alpha R$.
```

### Soft thresholding as a network

Consider $\ell_1$-regularisation, i.e., $R(u) = \|u\|_1$.

1. Show that the proximal gradient method can be written as $u_{k+1} = S_\tau(Wu_k + Bf^\delta)$, where $S_\tau$ denotes soft thresholding, and give $W$, $B$ and $\tau$.
2. Write $S_\tau$ as a combination of two ReLU functions.
3. How many parameters do we need to learn if we learn a different $W$, $B$ and $\tau$ for each layer? Compare this to learning only $\lambda$ and $\tau$ for each layer.

```{admonition} Answer
:class: hint, dropdown

1. The proximal operator of $\lambda\alpha\|\cdot\|_1$ is $S_\tau$ with $\tau = \lambda\alpha$. The gradient step gives $u_k - \lambda K^*(Ku_k - f^\delta) = (I - \lambda K^*K)u_k + \lambda K^*f^\delta$, so $W = I - \lambda K^*K$ and $B = \lambda K^*$.

2. With $\varphi(t) = \max(t,0)$ we have $S_\tau(v) = \varphi(v - \tau) - \varphi(-v-\tau)$. For $v > \tau$ only the first term is non-zero, for $v < -\tau$ only the second one is, and for $|v|\leq\tau$ both are zero.

3. For $K\in\mathbb{R}^{m\times n}$ we need $n^2 + nm + 1$ parameters for each layer, compared to only two. Learning the complete matrices is thus only possible for small problems, or when we impose additional structure, such as convolutions.
```

(ex-unrolled-stability)=
### Stability of an unrolled method

1. Prove [Result 9](#result-unrolled-stability). Hint: bound the difference between the iterates for data $f$ and $f'$ recursively.
2. How does the bound change if we take $u_0 = K_\alpha^\dagger f^\delta$ as initial guess?

```{admonition} Answer
:class: hint, dropdown

1. Let $u_k$ and $u_k'$ denote the iterates for data $f$ and $f'$. We have

$$\|u_{k+1} - u_{k+1}'\|_2 \leq \ell\,\|(I - \lambda_kK^*K)(u_k - u_k') + \lambda_kK^*(f - f')\|_2.$$

The eigenvalues of $I - \lambda_kK^*K$ are between $1 - \lambda_k\|K\|_2^2 \geq -1$ and $1$, so its norm is at most one. Hence

$$\|u_{k+1} - u_{k+1}'\|_2 \leq \ell\left(\|u_k - u_k'\|_2 + \lambda_k\|K\|_2\|f - f'\|_2\right).$$

Since $u_0 = u_0'$, applying this repeatedly gives

$$\|u_M - u_M'\|_2 \leq \|K\|_2\sum_{k=0}^{M-1}\lambda_k\ell^{M-k}\,\|f-f'\|_2,$$

because the contribution of iteration $k$ is multiplied by $\ell$ in that iteration and in the $M-k-1$ iterations that follow.

2. The difference between the initial guesses is at most $\|K_\alpha^\dagger\|_2\|f - f'\|_2$, and is multiplied by $\ell$ in all $M$ iterations. This adds the term $\ell^M\|K_\alpha^\dagger\|_2$ to the bound.
```

## Assignments

*Outline, to be written out.*

### Learning to deconvolve

Learn a reconstruction map for the convolution problem from [](./discrete_ip_regularization.md). Design a good and a bad training set, and compare the stability of the resulting maps.

### Uncertainty in deconvolution

Continue with the deconvolution problem of the previous assignment. Fit a Gaussian prior to the training set and learn a linear map that samples the posterior. Test the coverage of the credible intervals for images inside and outside the training class.

### A re-usable regulariser for deconvolution

Learn a regulariser for the deconvolution problem of the first assignment. Re-use it for another kernel width and noise level, and compare the result with the learned inverse.

### Learning step sizes for deconvolution

Learn the step sizes of $M$ gradient steps for the deconvolution problem. Compare the result with a fixed step size, and test what happens for other noise levels and for more than $M$ iterations.
