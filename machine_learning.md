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

In this chapter we discuss how machine learning can be used to solve inverse problems in imaging. The sections follow the flow of the previous chapters. We first consider learning the inverse directly, and then return to the statistical, variational and optimisation viewpoints to see how each of these can be combined with learning. A broad overview of data-driven methods for inverse problems is given in {cite}`arridge2019solving`.

## Learned inverse

In [](./discrete_ip_regularization.md) we replaced the (possibly non-existing) inverse of $K$ by the regularised pseudo-inverse $K_\alpha^\dagger$. This map was *designed* by looking at the singular values of $K$ and picking an appropriate regularisation parameter $\alpha$. Alternatively, we can attempt to *learn* a reconstruction map from examples. Given training pairs $(u_j, f_j^\delta)$ of images and corresponding noisy data, we introduce a parametrised family of maps $\Psi_\theta : \mathbb{R}^m \rightarrow \mathbb{R}^n$ (for example, a neural network with weights $\theta$) and solve

```{math}
:label: learned_inverse
\min_\theta \frac{1}{N}\sum_{j=1}^N \|\Psi_\theta(f_j^\delta) - u_j\|_2^2.
```

Because the number of training pairs is typically large, this is usually done with a [stochastic gradient method](#sec-stochastic-gradient). Having found suitable parameters, we can reconstruct an image from new data by simply evaluating $\Psi_\theta$.

There are many ways to define $\Psi_\theta$, depending on how much of our knowledge of $K$ we want to include. The three approaches we discuss here are listed in {numref}`learned_inverse_designs`.

```{table} Three designs for a learned reconstruction map. Here, $N_\theta$ denotes a neural network and $K_\alpha^\dagger$ a classical reconstruction method.
:label: learned_inverse_designs

| Approach | Reconstruction map | What is learned |
|---|---|---|
| Pre-processing | $\Psi_\theta = K_\alpha^\dagger\circ N_\theta$ | a correction of the data |
| Post-processing | $\Psi_\theta = N_\theta\circ K_\alpha^\dagger$ | a correction of the image |
| Fully learned | $\Psi_\theta = N_\theta$ | everything, including $K^\dagger$ |
```

As for the pseudo-inverse, we may wonder which solution is selected when $K$ has a non-trivial null-space, and whether the solution is stable. We will see that the answers depend on the training data at least as much as on the network.

### Pre- and post-processing

The first two approaches combine a classical reconstruction method with a network that corrects either its input or its output.

In *pre-processing*, we correct the data before applying the reconstruction method, for example by removing noise or filling in missing measurements. Since the last step is the linear map $K_\alpha^\dagger$, the result always lies in the range of $K_\alpha^\dagger$, which is orthogonal to the null-space of $K$. Hence, we may improve the components of the image that are measured, but we cannot add any components that are not. An exception is when the network is used to predict *additional* data, such as missing projection angles in tomography, and we subsequently invert the corresponding, more complete, forward operator. In that case the missing information is supplied by the network, and thus by the training data.

---

In *post-processing*, we correct the reconstructed image. A well-known example is FBPConvNet {cite}`jin2017deep`, which applies a [convolutional network](https://en.wikipedia.org/wiki/Convolutional_neural_network) to a filtered back projection from few projection angles. Because the classical method already maps the data to an image, the network only needs to learn a map from images to images. Convolutional networks are well-suited for this task, as many artefacts (such as noise and streaks) can be recognised locally. Note that the network can add components in the null-space of $K$, but that it may also change the components that were measured correctly.

An example is shown in {numref}`postprocessing`. To keep the computations light we use a very small network with a single hidden layer. The convolution filters in the first layer are chosen at random and only the weights of the last layer are learned. The network is then linear in the learned parameters, so that {eq}`learned_inverse` is a linear least-squares problem.

```{figure} #postprocessing-cell
:width: 600px
:label: postprocessing

An example of post-processing filtered back projections (FBP) from noisy data for 30 projection angles, using a small convolutional network trained on random combinations of ellipses. The top row shows an image that is similar to the training images. We see that the network removes most of the noise and artefacts. The bottom row shows an image with small details that do not occur in the training images. These become fainter and more blurred than they were in the filtered back projection.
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

---

To ensure that the network only adds components that were not measured, we can include the projection onto the null-space explicitly. This leads to so-called *null-space networks* {cite}`schwab2019deep`:

$$
\Psi_\theta = \left(I + (I - K^\dagger K)N_\theta\right)\circ K_\alpha^\dagger.
$$

Recall that $I - K^\dagger K$ is the orthogonal projection onto the null-space of $K$. Hence, $K\Psi_\theta(f) = KK_\alpha^\dagger f$ for all $f$ and any choice of $\theta$, meaning that the network does not influence how well the reconstruction fits the data.

### Fully learned reconstruction: AUTOMAP

Alternatively, we can learn the complete map from data to image. An example of this approach is AUTOMAP {cite}`zhu2018image`. The first layers of this network are *fully connected*, meaning that every output depends on every data point. We can think of these layers as representing $K^\dagger$. They are followed by convolutional layers, which play the same role as in the post-processing approach.

An advantage of this approach is that we do not need to know $K$. This may be useful when the forward operator is only partially known, or when an accurate model is too expensive to use. However, there are also some disadvantages:

* *Size.* A fully connected layer that maps $m$ data points to $n$ pixels has $mn$ weights. For an image of $128\times 128$ pixels and equally many data points, this amounts to $2^{28} \approx 2.7 \cdot 10^8$ weights. For $512 \times 512$ pixels, this is already $256$ times as many. The number of weights in a convolutional layer, on the other hand, does not depend on the size of the image.
* *Training data.* The network needs to learn the underlying physics from examples, even when it is well known (as is the case for the Radon transform, for example). This requires a large number of training pairs.
* *Flexibility.* When the acquisition changes, for example because we use different projection angles, the network has to be trained again.

### The ideal learned inverse

To study which solution is selected by a learned inverse, we consider the ideal situation in which we have infinitely many training pairs and a network that can represent any map. As in [](./statistical_perspective.md), we view $u$ as a random variable with distribution $\pi_{\text{prior}}$, which is now the distribution of the training images. The training problem {eq}`learned_inverse` then becomes

```{math}
:label: learned_inverse_expected
\min_\Psi \mathbb{E}\, \|\Psi(f^\delta) - u\|_2^2,
```

where the expectation is taken over both $u$ and $f^\delta$. We now have the following result.

````{admonition} Theorem: *The ideal learned inverse*
:class: important
:label: result-conditional-mean

Let $\mathbb{E}\,\|u\|_2^2 < \infty$. The solution of {eq}`learned_inverse_expected` is the *posterior mean* $\Psi(f^\delta) = \mathbb{E}[u \,|\, f^\delta]$. For noise-free data, $f = Ku$, it can be decomposed as

$$
\Psi(f) = \underbrace{K^\dagger f}_{\text{from the data}} + \underbrace{\mathbb{E}\left[(I - K^\dagger K)u \,|\, f\right]}_{\text{from the training images}}.
$$
````

```{admonition} Proof
:class: important, dropdown

Denote the posterior mean by $\mu(f^\delta) = \mathbb{E}[u \,|\, f^\delta]$. For fixed $f^\delta$, expanding the square gives

$$
\mathbb{E}\left[\|\Psi(f^\delta) - u\|_2^2 \,|\, f^\delta\right] = \|\Psi(f^\delta) - \mu(f^\delta)\|_2^2 + \mathbb{E}\left[\|\mu(f^\delta) - u\|_2^2 \,|\, f^\delta\right],
$$

because the cross term $2\langle \Psi(f^\delta) - \mu(f^\delta), \mu(f^\delta) - \mathbb{E}[u\,|\,f^\delta]\rangle$ vanishes. The second term does not depend on $\Psi$, so the expression is minimal for $\Psi(f^\delta) = \mu(f^\delta)$. Since this holds for every $f^\delta$, it also minimises the expectation over $f^\delta$.

For noise-free data we write $u = K^\dagger K u + (I - K^\dagger K)u = K^\dagger f + (I - K^\dagger K)u$ and take the expectation conditioned on $f$ to obtain the desired result.
```

We recognise the first term as the minimum-norm solution. The second term lies in the null-space of $K$ and is an estimate of the components that were not measured, based on the training images with the same data. Where the pseudo-inverse sets these components to zero, a learned inverse gives them a non-zero value. This may lead to much better looking reconstructions.

Note, however, that we cannot use the measurements to verify this estimate, because the second term does not contribute to the residual $K\Psi(f) - f$. When the training images are representative of the image we want to reconstruct, we may expect the estimate to be a good one on average. When they are not, the network may add plausible looking details that are not there, or leave out details that are. Such errors are often called *hallucinations*.

Another consequence of the theorem is that the ideal learned inverse yields an *average*. If there are several, very different, images that explain the data equally well, the result is their mean. This explains why learned reconstructions often look somewhat blurred. Moreover, the result does not tell us that there were several possible solutions. We will return to this issue in the section on [generative models](#sec-generative-models).

### Stability

The regularised pseudo-inverse is stable because we choose $r_\alpha$ such that we avoid dividing by small singular values. For a learned inverse we have not made such a choice explicitly, so it is not immediately clear whether we can expect it to be stable. To study this, we consider the [*Lipschitz constant*](https://en.wikipedia.org/wiki/Lipschitz_continuity) of $\Psi$, i.e., the smallest $L$ for which

$$
\|\Psi(f) - \Psi(f')\|_2 \leq L \|f - f'\|_2 \quad \text{for all} \quad f,f' \in \mathbb{R}^m.
$$

For a linear map this is the matrix norm. The following theorem states that there is a trade-off between stability and accuracy.

````{admonition} Theorem: *Accuracy versus stability*
:class: important
:label: result-accuracy-stability

Let $\Psi : \mathbb{R}^m \rightarrow \mathbb{R}^n$ have Lipschitz constant $L$. For any two images $u, u'$ with noise-free data $f = Ku$ and $f' = Ku'$ we have

$$
\|\Psi(f) - u\|_2 + \|\Psi(f') - u'\|_2 \geq \|u - u'\|_2 - L\,\|K(u - u')\|_2.
$$
````

```{admonition} Proof
:class: important, dropdown

By the triangle inequality we have

$$
\|u - u'\|_2 \leq \|u - \Psi(f)\|_2 + \|\Psi(f) - \Psi(f')\|_2 + \|\Psi(f') - u'\|_2.
$$

The middle term is bounded by $L\|f - f'\|_2 = L\|K(u-u')\|_2$. Re-arranging gives the desired result.
```

To interpret this, consider two images whose difference lies almost in the null-space of $K$, so that $\|K(u-u')\|_2$ is much smaller than $\|u - u'\|_2$. If $L$ is moderate, the right-hand side is approximately $\|u - u'\|_2$, so the reconstruction must have a large error for at least one of the two images. If, on the other hand, $\Psi$ is accurate for both images, then $L$ must be at least of the order of $\|u - u'\|_2/\|K(u-u')\|_2$, which is large.

While this holds for *any* reconstruction method, it is particularly relevant for a learned inverse. Indeed, the training problem {eq}`learned_inverse` only takes into account the accuracy on the training images. If the training set contains two such images and the network manages to fit both, it is necessarily unstable. This cannot be alleviated by using a larger network or more training data. More results of this kind can be found in {cite}`gottschling2025troublesome`.

The following example shows that a learned inverse may even be unstable when the pseudo-inverse is not.

````{admonition} Example: *An ill-posed learned inverse*

Consider the underdetermined system from [](./discrete_ip_regularization.md), with $K = (1\;\; 1)$ and pseudo-inverse $K^\dagger f = (f/2,f/2)^T$. Since $\|K^\dagger\|_2 = 1/\sqrt{2}$, there is no issue with stability.

Now suppose that all training images lie on the curve $u_2 = -u_1 + u_1^3$. The corresponding noise-free data are given by $f = u_1 + u_2 = u_1^3$. For each $f$ there is exactly one image on the curve that fits the data, so the ideal learned inverse is given by

$$
\Psi(f) = \left(f^{1/3}, f - f^{1/3}\right)^T.
$$

This gives a perfect reconstruction for all images on the curve. However, its derivative is unbounded at $f = 0$, so $\Psi$ is not Lipschitz continuous. The underlying reason is that the curve is tangent to the null-space of $K$ (which is spanned by $(1,-1)^T$) at $u = 0$, so that nearby training images differ mainly by an element of the null-space. The ill-posedness is thus caused entirely by the choice of training images.

The effect of noise in the training data is shown in {numref}`learned_inverse_curve`. The [ideal learned inverse](#result-conditional-mean) is now the posterior mean. It is much less steep at $f = 0$, but no longer reproduces the training images exactly.

```{figure} #learned_inverse_curve-cell
:width: 600px
:label: learned_inverse_curve

The ideal learned inverse for training images on the curve $u_2 = -u_1 + u_1^3$, for various noise levels $\sigma$ in the training data. Left: the reconstructed images, together with the training images and the null-space of $K$. Right: the first component of the reconstruction as a function of the data. We see that the slope at $f=0$ decreases as the noise level in the training data increases.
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

---

There are several ways to control the stability of a learned inverse. The first is to combine the network with a stable classical method. For the post-processing approach we have

$$
\text{Lip}(\Psi_\theta) \leq \text{Lip}(N_\theta)\,\|K_\alpha^\dagger\|_2,
$$

where $\text{Lip}(\cdot)$ denotes the Lipschitz constant. The second factor can be controlled through $\alpha$. The network itself may still have a large Lipschitz constant, but it is no longer needed to undo the ill-posedness of $K$.

Another option is to add noise to the training data, which acts as a form of regularisation. To see this, let $f^\delta = f + \epsilon$, with $\epsilon$ having mean zero and variance $\sigma^2 I$, and approximate $\Psi_\theta(f + \epsilon) \approx \Psi_\theta(f) + \nabla \Psi_\theta(f)\epsilon$ for small noise. Taking the expectation over the noise we find

$$
\mathbb{E}_{\epsilon}\,\|\Psi_\theta(f + \epsilon) - u\|_2^2 \approx \|\Psi_\theta(f) - u\|_2^2 + \sigma^2 \|\nabla\Psi_\theta(f)\|_F^2,
$$

where $\|\cdot\|_F$ denotes the [Frobenius norm](https://en.wikipedia.org/wiki/Matrix_norm#Frobenius_norm). Here, we ignored a second-order term that is also proportional to $\sigma^2$, but which is small when $\Psi_\theta(f)$ fits $u$ well. Training with noise thus approximately penalises large derivatives of $\Psi_\theta$ {cite}`bishop1995training`. In the linear case, this leads to Tikhonov regularisation with $\alpha = \sigma^2$, as we will see in the [exercises](#ex-linear-learned-inverse).

Finally, we can add a penalty on (an estimate of) the Lipschitz constant to the training problem, or restrict the weights in such a way that the Lipschitz constant is bounded by design.

Due to the [trade-off between accuracy and stability](#result-accuracy-stability), all of these come at the cost of a lower accuracy for some images. We can think of this as the learned counterpart of the bias-variance trade-off. That such measures are needed in practice is illustrated in {cite}`antun2020instabilities`, where it is shown that small perturbations of the data, specifically chosen to have a large effect, cause severe artefacts in the results of several learned reconstruction methods.

(sec-training-data)=
### Training data

We have seen that both the null-space components and the stability of the learned inverse are determined to a large extent by the training data. When putting together a training set and evaluating the results, the following aspects should be kept in mind.

* *Images.* The training images should be representative of the application, *including* rare features that are of interest. If the goal is to find tumours, for example, a training set of healthy patients is not a good choice, even if healthy patients are far more common.
* *Noise.* The noise in the training data should have the level that we expect in practice. Too little noise leads to an unstable map, while too much noise leads to an unnecessarily large bias.
* *Simulated data.* The training data are often generated by applying $K$ to a set of images. We then implicitly assume that $K$ is exact. If it is not, the network may not perform well on real data.
* *Testing.* A small average error on images that resemble the training images does not give much information on stability or hallucinations. It is therefore useful to also test on data with (worst-case) perturbations and on images with features that were not in the training set. A large residual $\|K\Psi_\theta(f^\delta) - f^\delta\|_2$ indicates that something is wrong. Note, however, that a small residual does not guarantee that the null-space components are correct.

(sec-generative-models)=
## Generative models

We have seen that the [ideal learned inverse](#result-conditional-mean) yields the posterior mean $\mathbb{E}[u\,|\,f^\delta]$. This single image does not tell us anything about the uncertainty in the solution, and may not even resemble any of the images we consider plausible. The following example illustrates this.

````{admonition} Example: *The mean of two solutions*
:label: example-circle

Consider again $K = (1\;\;1)$, and suppose that the training images are uniformly distributed on the unit circle. For noise-free data $f = 0$, there are two images on the circle that fit the data: $(1,-1)^T/\sqrt{2}$ and $(-1,1)^T/\sqrt{2}$. Both are equally likely, so the ideal learned inverse returns their mean, $(0,0)^T$. This does not lie on the circle, and hence does not resemble any of the training images.

The same happens for other data. For $|f| < \sqrt{2}$, the two images on the circle that fit the data are each other's mirror image in the line $u_1 = u_2$. Their null-space components cancel, so the posterior mean is $K^\dagger f$. We conclude that the ideal learned inverse coincides with the pseudo-inverse here, even though the training images contain a lot of information.
````

It would be more informative to know that there are *two* solutions. In [](./statistical_perspective.md) we already saw that the posterior distribution $\pi_{\text{post}}(u|f^\delta)$ is, in a way, the answer to our inverse problem, and that we can estimate its properties by drawing samples from it. In this section we discuss how to *learn* to generate such samples.

### Sampling from the posterior

A *generative model* is a map that transforms samples from a simple *reference distribution* to samples from a more complicated *target distribution*. Here, we use the standard normal distribution as reference and the posterior as target. We are thus looking for a non-linear map $T_\phi : \mathbb{R}^n \rightarrow \mathbb{R}^n$, with parameters $\phi$, such that

$$
u = T_\phi(w), \quad w \sim N(0,I),
$$

is a sample from $\pi_{\text{post}}(u|f^\delta)$ for given data $f^\delta$. We denote the distribution of the generated samples by $\pi_\phi$.

To train the map we need to measure the difference between $\pi_\phi$ and the posterior. A popular choice is the [*Kullback-Leibler (KL) divergence*](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence), which for two probability densities $\pi$ and $\pi'$ is given by

$$
D_{\text{KL}}(\pi\,\|\,\pi') = \int \pi(u)\log\frac{\pi(u)}{\pi'(u)}\,\mathrm{d}u.
$$

It is non-negative, and zero only if the two distributions are the same. If $T_\phi$ is invertible, we can express the divergence in terms of the reference samples.

````{admonition} Theorem: *Learning to sample*
:class: important
:label: result-learning-to-sample

Let $f^\delta = Ku + \epsilon$ with $\epsilon\sim N(0,\sigma^2I)$, and let $T_\phi$ be differentiable and invertible, with a differentiable inverse. Up to a constant that does not depend on $\phi$, the divergence $D_{\text{KL}}(\pi_\phi\,\|\,\pi_{\text{post}})$ is given by

```{math}
:label: learning_to_sample
\mathbb{E}_{w}\left[\frac{1}{2\sigma^2}\|KT_\phi(w) - f^\delta\|_2^2 - \log\pi_{\text{prior}}(T_\phi(w)) - \log|\det\nabla T_\phi(w)|\right], \quad w\sim N(0,I).
```

If the family of maps is rich enough to represent the posterior, then $T_\phi(w)$ is a sample from the posterior for any $\phi$ that minimises {eq}`learning_to_sample`.
````

```{admonition} Proof
:class: important, dropdown

Let $\rho$ denote the density of $N(0,I)$. By the [change-of-variables formula](https://en.wikipedia.org/wiki/Probability_density_function#Function_of_random_variables_and_change_of_variables_in_the_probability_density_function), the density of $u = T_\phi(w)$ satisfies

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

Both the constant and $\mathbb{E}_w[\log\rho(w)]$ do not depend on $\phi$, which yields {eq}`learning_to_sample`.

If the family contains a map for which $\pi_\phi$ is the posterior, the smallest possible value of the divergence is zero. It is attained only when $\pi_\phi$ and $\pi_{\text{post}}$ are equal.
```

In the first two terms we recognise the objective that is minimised by the MAP estimate. The third term ensures that the samples are spread out. Indeed, without this term the optimal map would send *every* $w$ to the MAP estimate. We can thus think of learning to sample as a generalisation of the variational approach, where we look for a distribution instead of a single image.

In practice, we replace the expectation by an average over randomly drawn reference samples and minimise over $\phi$ using a gradient-based method. Note that we need to know $K$, $\sigma$ and the prior, but that we do not need any training pairs. The normalising constant of the posterior, which is usually not feasible to compute, is not needed either. The map should be designed in such a way that it is invertible and that the determinant is easily computed, for example by making $\nabla T_\phi$ triangular. Such maps are known as *normalising flows* {cite}`papamakarios2021normalizing`. An early application to inverse problems is given in {cite}`moselhy2012bayesian`.

Having trained the map, each new sample only requires a single evaluation of $T_\phi$. This makes it an attractive alternative to the [sampling methods](#sec-sampling) discussed in [](./statistical_perspective.md). Properties such as the mean, the variance, or the probability that a certain feature is present can be estimated by averaging over samples. For a Gaussian prior $N(0,C)$ we can even give an explicit expression for the map. The posterior is then given by $N(m,S)$ with

$$
S = (C^{-1} + \sigma^{-2}K^*K)^{-1}, \quad m = \sigma^{-2}SK^*f^\delta,
$$

and $T(w) = m + S^{1/2}w$ generates samples from it. For other priors the map will in general be non-linear and has to be learned.

### Amortised sampling

A disadvantage of the approach above is that we need an explicit expression for the prior. Moreover, we need to train a new map for each new $f^\delta$. We can avoid both when we have access to training pairs $(u_j,f_j^\delta)$, as we used for the learned inverse.

The basic idea is to learn a single map $T_\phi(w,f^\delta)$, which takes the data as additional input and is invertible as a function of $w$. For given data, we denote the distribution of the samples $T_\phi(w,f^\delta)$ by $\pi_\phi(u|f^\delta)$. We then look for the parameters $\phi$ for which the training images are most likely given their data, i.e., we minimise the average of $-\log\pi_\phi(u_j|f_j^\delta)$. Using the change-of-variables formula again, this can be expressed as

```{math}
:label: amortised_sampling
\min_\phi \frac{1}{N}\sum_{j=1}^N \left[\frac12\|w_j\|_2^2 + \log|\det\nabla_w T_\phi(w_j,f_j^\delta)|\right], \quad w_j = T_\phi^{-1}(u_j,f_j^\delta),
```

where the inverse is taken with respect to $w$, so that $T_\phi(w_j,f_j^\delta) = u_j$, and where we left out a constant. The first term ensures that the training images are mapped back to likely reference samples, while the second term prevents the map from spreading out the samples more than necessary. Because the objective contains the *inverse* of the map, one often represents $T_\phi^{-1}$ by a network and inverts it when generating samples.

````{admonition} Theorem: *Amortised sampling*
:class: important
:label: result-amortised-sampling

Let $\pi_{\text{prior}}$ be the distribution of the training images, and assume that it has a density. For infinitely many training pairs, the objective in {eq}`amortised_sampling` is, up to a constant that does not depend on $\phi$, given by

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

Note that the prior does not appear in {eq}`amortised_sampling`. It is learned *implicitly* through the training images, as was the case for the learned inverse. The two approaches are in fact closely related: given the same training pairs, the learned inverse yields the mean of the posterior, while the amortised map generates samples from it.

The approach is called *amortised* because the cost of training is spread out over all subsequent reconstructions. While training is expensive, sampling the posterior for new data is cheap. On the other hand, we inherit the limitations of the learned inverse. In particular, the map is tied to the forward operator and the noise level used in training, and we can only expect it to perform well for data that are similar to the training data. Moreover, the variation in the null-space of $K$ is still determined entirely by the training images. Other ways to learn to sample from training pairs are discussed in {cite}`adler2018deep`.

### Mode collapse and mode averaging

For both approaches, we assumed that the family of maps is rich enough and that we find the global minimum in training. This may be difficult to achieve in practice when the posterior has several *modes*, as in the [example](#example-circle) at the start of this section. What happens in that case depends on the approach, because the KL divergence is not symmetric. In {eq}`learning_to_sample` we minimise $D_{\text{KL}}(\pi_\phi\,\|\,\pi_{\text{post}})$, whereas in {eq}`amortised_sampling` the two distributions are interchanged.

---

The divergence $D_{\text{KL}}(\pi_\phi\,\|\,\pi_{\text{post}})$ is an average over the *generated* samples. It is large when we generate samples that are unlikely under the posterior. However, when none of the samples end up in one of the modes, this does not contribute to the divergence. The map may therefore represent a single mode and ignore the others. This is called *mode collapse*, and the divergence is called *mode-seeking* for this reason. Mode collapse is hard to detect, since all samples look plausible and fit the data. We may, however, severely underestimate the uncertainty. In some cases it helps to repeat the training from different initial guesses. Note that averaging {eq}`learning_to_sample` over many $f^\delta$, in order to amortise it, does not resolve this issue.

---

The divergence $D_{\text{KL}}(\pi_{\text{post}}\,\|\,\pi_\phi)$, on the other hand, is an average over samples *from the posterior*, for which we use the training images. It is large when some of the training images are unlikely to be generated, so the map cannot ignore any of the modes. This divergence is therefore called *mass-covering*. When the map is not able to represent separate modes, it can only cover all of them by generating samples in between as well. This is called *mode averaging*. The samples in between may be just as implausible as the posterior mean.

---

Thus, in case of mode collapse the individual samples may be plausible, but the statistics we compute from them are not reliable. In case of mode averaging, the mean and variance may be accurate, but the individual samples are not reliable. Both effects are shown in {numref}`posterior_sampling`. A simple case is worked out in the [exercises](#ex-bimodal).

```{figure} #posterior_sampling-cell
:width: 600px
:label: posterior_sampling

An example of sampling from the posterior for $K = (1\;\;1)$, $f^\delta = 0$ and $\sigma = 0.2$. The prior is concentrated on a thin ring around the unit circle. Top left: contours of the posterior, which has two modes, and the posterior mean. Top right: samples generated by a non-linear map, trained by minimising {eq}`learning_to_sample`. Bottom left: the same map, trained from a different initial guess. We see that it finds only one of the modes. Bottom right: samples generated by the linear map that minimises $D_{\text{KL}}(\pi_{\text{post}}\,\|\,\pi_\phi)$. These have the correct mean and covariance, but many of them are far from the circle.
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

The non-linear map in this example is in principle able to represent both modes, but whether it does so depends on the initial guess. We conclude that using a richer family of maps may resolve mode averaging, but does not necessarily prevent mode collapse.

```{admonition} Remark: *More powerful generative models*
While the maps used here suffice to illustrate the ideas, more powerful generative models are needed to generate realistic images. Examples are variational autoencoders, generative adversarial networks and diffusion models {cite}`song2021score`. These do not require the map to be invertible with a determinant that is easily computed, and are trained in a different way. A detailed discussion of such models is outside the scope of this lecture.
```

## Learned regularisers

A learned inverse combines the physics, the noise level and our knowledge of the images in a single map. If one of these changes, we have to train again. Moreover, it is difficult to analyse what the network has learned. An alternative is to use the variational formulation from [](./variational_formulations.md), and to learn only the regulariser $R_\theta$. The reconstruction is then given by

```{math}
:label: learned_variational
\widetilde{u} = K_\alpha^\dagger(f^\delta) = \underset{u}{\text{argmin}}\ \textstyle{\frac{1}{2}}\|Ku - f^\delta\|_2^2 + \alpha R_\theta(u).
```

Here, $K$ represents the physics, $\alpha$ accounts for the noise level, and $R_\theta$ represents what we have learned about the images. An advantage of this formulation is that we can use the theory from [](./variational_formulations.md) to analyse the result. All this comes at the cost of solving an optimisation problem for each reconstruction. An overview of this and related approaches, with an emphasis on theoretical guarantees, is given in {cite}`mukherjee2023learned`.

### Parametrising the regulariser

As before, we need to choose a parametrised family. We discuss three options, ranging from the most interpretable to the most flexible one.

The first option is based on the observation that many classical regularisers penalise the output of a filter. We can generalise these to

$$
R_\theta(u) = \sum_{i}\sum_{x} \rho_i\left((h_i * u)(x)\right),
$$

where the filters $h_i$ and the functions $\rho_i$ are learned, and the second sum runs over all pixels $x$ {cite}`roth2009fields`. For finite-difference filters and $\rho_i = |\cdot|$ we retrieve (anisotropic) Total Variation. After training, we can plot the filters and functions to see which features are penalised.

---

Another option is to design a neural network whose output is a convex function of its input. For example, we can take

$$
z_{1} = \varphi(A_0u + b_0), \quad z_{k+1} = \varphi(W_kz_k + A_ku + b_k), \quad R_\theta(u) = \sum_i (z_M)_i + \textstyle{\frac{\mu}{2}}\|u\|_2^2,
$$

where the elements of $W_k$ are non-negative and the activation function $\varphi$ (applied element-wise) is convex and non-decreasing, such as the [ReLU](https://en.wikipedia.org/wiki/Rectifier_(neural_networks)) {cite}`amos2017input`. The network is then convex in $u$, and due to the last term, $R_\theta$ is $\mu$-strongly convex.

```{admonition} Proof
:class: important, dropdown

We use induction to show that all elements of $z_k$ are convex functions of $u$. If $g$ is convex and $\varphi$ is convex and non-decreasing, then $\varphi\circ g$ is convex, because for $t\in[0,1]$

$$
\varphi(g(tu + (1-t)u')) \leq \varphi(tg(u) + (1-t)g(u')) \leq t\varphi(g(u)) + (1-t)\varphi(g(u')).
$$

The elements of $A_0u + b_0$ are affine in $u$, and hence convex, so the elements of $z_1$ are convex. If the elements of $z_k$ are convex, then so are those of $W_kz_k + A_ku + b_k$, as these are the sum of a combination of convex functions with non-negative weights and an affine function. Hence, the elements of $z_{k+1}$ are convex. Note that $A_k$ may have negative elements, because an affine function is convex regardless of the sign of its coefficients.
```

---

Finally, we can use any network that maps an image to a number. This is the most expressive option but, as we will see, it comes with fewer guarantees.

In all cases, $R_\theta(u)$ can be evaluated for any image $u$. We can interpret this value as a measure of how implausible the image is, and check whether this agrees with our own intuition.

### Well-posedness

For a strongly convex regulariser, we can directly apply the results from [](./variational_formulations.md).

````{admonition} Theorem: *Well-posedness for a learned regulariser*
:class: important
:label: result-learned-regulariser

Let $R_\theta : \mathbb{R}^n \rightarrow \mathbb{R}$ be $\mu$-strongly convex, with $\mu > 0$. Then, for *any* matrix $K \in \mathbb{R}^{m\times n}$, we have

* **Existence and uniqueness.** The variational problem {eq}`learned_variational` has a unique solution for every $f^\delta \in \mathbb{R}^m$ and every $\alpha > 0$.

* **Stability.** The solution depends continuously on the data:

$$
\|K_\alpha^\dagger(f) - K_\alpha^\dagger(f')\|_2 \leq \frac{1}{2\sqrt{\alpha\mu}}\|f - f'\|_2 \quad \text{for all} \quad f,f' \in \mathbb{R}^m.
$$

* **Convergence.** Let $f = K\overline{u}$ and $\|f^\delta - f\|_2 \leq \delta$. If we choose $\alpha$ such that $\alpha\rightarrow 0$ and $\delta^2/\alpha\rightarrow 0$ as $\delta\rightarrow 0$, then $K_\alpha^\dagger(f^\delta)$ converges to the solution of

$$
\min_u R_\theta(u) \quad \text{such that} \quad Ku = f.
$$
````

```{admonition} Proof
:class: important, dropdown

A convex function that is finite on all of $\mathbb{R}^n$ is continuous, so $R_\theta$ is proper and l.s.c. Because it is also strongly convex, it is strictly convex, bounded from below and coercive. The results then follow from the theorems on [existence and uniqueness](#thm-regularised-existence), [stability](#thm-regularised-stability) and [convergence](#thm-regularised-convergence), respectively.
```

Note that this holds for any forward operator, and regardless of how $R_\theta$ was trained. This is in contrast with the learned inverse, for which stability depends on the training data. For $\mu = 1$, the bound is the same as for Tikhonov regularisation.

The last part of the theorem tells us which solution is selected when there are many. While the pseudo-inverse yields the solution with the smallest norm, we now get the solution for which $R_\theta$ is smallest. The null-space component is thus still determined by the training data, but we can now characterise it explicitly.

It should be noted that the theorem does not guarantee that the solution is *accurate*. The [trade-off between accuracy and stability](#result-accuracy-stability) holds for any reconstruction method, including this one. Moreover, restricting ourselves to convex regularisers has its limitations, as the following example shows.

````{admonition} Example: *The limits of convexity*

We return to the [example](#example-circle) with $K = (1\;\;1)$ and training images on the unit circle. The training images are symmetric, so it is natural to have $R_\theta(-u) = R_\theta(u)$. For $f = 0$, the functional in {eq}`learned_variational` then has the same value for $u$ and $-u$. If $R_\theta$ is strongly convex, the minimiser is unique, and hence given by $(0,0)^T$. This is the mean of the two images on the circle that fit the data, just as we found for the learned inverse.

If, on the other hand, we use the non-convex regulariser $R(u) = (\|u\|_2^2 - 1)^2$, the minimisers are precisely the two images on the circle that fit the data, $\pm(1,-1)^T/\sqrt{2}$. While this regulariser describes the training images well, we no longer have uniqueness. Which of the two solutions we find in practice depends on the initial guess of the optimisation method.
````

### Learning the regulariser

It remains to choose $\theta$. Simply requiring that $R_\theta$ is small for the training images does not suffice, as this could be achieved by a regulariser that is small for *all* images. Three approaches that address this issue are listed in {numref}`learning_regulariser`.

```{table} Three ways to learn a regulariser.
:label: learning_regulariser

| Approach | Idea | Training data | Depends on $K$ and noise level? |
|---|---|---|---|
| Bilevel | the reconstructions should match the training images | pairs $(u_j,f_j^\delta)$ | yes |
| Adversarial | $R_\theta$ is small for true images and large for images with artefacts | images and data, not paired | through the artefacts |
| Prior-based | $R_\theta \approx -\log\pi_{\text{prior}}$ | images only | no |
```

*Bilevel learning* is the direct counterpart of the learned inverse. Here, we solve

$$
\min_\theta \frac{1}{N}\sum_{j=1}^N\|\widetilde{u}_\theta(f_j^\delta) - u_j\|_2^2,
$$

where $\widetilde{u}_\theta(f_j^\delta)$ is the solution of {eq}`learned_variational` for data $f_j^\delta$ {cite}`kunisch2013bilevel`. The name stems from the fact that evaluating the objective requires solving another optimisation problem. To compute the gradient with respect to $\theta$, we need the derivative of the solution with respect to $\theta$. If $R_\theta$ is sufficiently smooth, we can obtain this by differentiating the optimality condition $K^*(K\widetilde{u} - f^\delta) + \alpha\nabla R_\theta(\widetilde{u}) = 0$, which yields

$$
\frac{\partial\widetilde{u}}{\partial\theta} = -\alpha\left(K^*K + \alpha\nabla^2R_\theta(\widetilde{u})\right)^{-1}\frac{\partial\nabla R_\theta}{\partial\theta}(\widetilde{u}).
$$

Computing the gradient thus requires solving a variational problem and a linear system for each training pair. This is expensive, and is one of the motivations for the methods discussed in the section on [unrolling](#sec-unrolled).

---

In *adversarial learning*, we train the regulariser to distinguish between true images and images with artefacts. Let $v_j$ be reconstructions obtained with a simple method, such as a filtered back projection. We then solve

$$
\min_\theta \frac{1}{N}\sum_{j=1}^N R_\theta(u_j) - \frac{1}{N}\sum_{j=1}^N R_\theta(v_j),
$$

with an additional penalty that controls the Lipschitz constant of $R_\theta$, since the objective could otherwise be made arbitrarily small {cite}`lunz2018adversarial`. An advantage of this approach is that we do not need to solve any variational problems during training. Moreover, $v_j$ does not have to be a reconstruction of $u_j$.

---

*Prior-based learning* uses the relation with the statistical perspective. For Gaussian noise with variance $\sigma^2$, $R_\theta = -\log\pi_{\text{prior}}$ and $\alpha = \sigma^2$, the solution of {eq}`learned_variational` is the MAP estimate. We can thus learn $R_\theta$ by fitting the distribution $\pi_\theta(u) = \exp(-R_\theta(u))/Z_\theta$ to the training images. This is attractive because we need neither data nor knowledge of $K$. It also yields the explicit prior that is needed when [learning to sample](#result-learning-to-sample) from the posterior. The challenge here is that the normalising constant $Z_\theta$ depends on $\theta$, and is an integral over all possible images. This can be avoided by learning the *gradient* of $R_\theta$, which is the subject of the next section.

```{admonition} Remark: *Re-using a learned regulariser*
When the noise level changes, we only need to adjust $\alpha$, for example with one of the parameter-choice strategies from [](./ip_function_spaces.md). When the forward operator changes, we replace $K$. For a strongly convex regulariser, the problem remains [well-posed](#result-learned-regulariser) in both cases.

This does not guarantee that the result is accurate, however. A prior-based regulariser is the safest choice, as it was learned from images only. With bilevel learning, and to a lesser extent with adversarial learning, $R_\theta$ is mainly trained to supply the components that are not measured by the forward operator used in training. A new operator with a different null-space may depend on aspects of $R_\theta$ that were never properly learned.
```

(sec-denoisers)=
### Denoisers as learned priors (plug-and-play)

Denoising is the simplest example of an inverse problem, with $K = I$. Perhaps surprisingly, a method for denoising can be used to solve other inverse problems as well. To see this, we train a denoiser $D_\theta$ by adding noise with variance $\tau^2$ to the training images and solving

$$
\min_\theta \mathbb{E}\,\|D_\theta(u + \tau\eta) - u\|_2^2, \quad \eta\sim N(0,I).
$$

This is the training problem of the learned inverse for $K = I$, so the [ideal denoiser](#result-conditional-mean) yields the posterior mean. The following theorem states that it also gives us access to the prior.

````{admonition} Theorem: *Tweedie's formula*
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

The distribution $\pi_\tau$ is a smoothed version of the prior, which approaches the prior as $\tau \rightarrow 0$. The history of the formula is discussed in {cite}`efron2011tweedie`. It suggests using $R = -\log\pi_\tau$ as regulariser, of which we only know the gradient:

$$
\nabla R(u) \approx \frac{1}{\tau^2}\left(u - D_\theta(u)\right).
$$

This suffices to apply the gradient-based methods from [](./numerical_optimisation.md). For example, gradient descent becomes

$$
u_{k+1} = u_k - \lambda\left(K^*(Ku_k - f^\delta) + \frac{\alpha}{\tau^2}\left(u_k - D_\theta(u_k)\right)\right).
$$

A closely related method is known as *regularisation by denoising* {cite}`romano2017little`.

---

Alternatively, we can use the denoiser to replace a proximal operator. Recall that the proximal operator of $\tau^2R$ solves

$$
\min_u \textstyle{\frac{1}{2}}\|u - v\|_2^2 + \tau^2R(u).
$$

This is in itself a variational method for denoising, which yields the MAP estimate for noise with variance $\tau^2$ and prior $\exp(-R)$. The idea of *plug-and-play* methods is to replace the proximal operator by a learned denoiser {cite}`venkatakrishnan2013plug`. The proximal gradient method then becomes

$$
u_{k+1} = D_\theta\left(u_k - \lambda K^*(Ku_k - f^\delta)\right).
$$

The same can be done with ADMM and other splitting methods.

---

We may wonder whether these methods still solve a variational problem. For this, we would need $u - D_\theta(u)$ to be the gradient of some function in the first case, and $D_\theta$ to be the proximal operator of some regulariser in the second. In general, a trained network does not satisfy either of these exactly. Hence, there may not be an underlying $R_\theta$, in which case the [theorem on well-posedness](#result-learned-regulariser) does not apply. Even convergence of the iterations is not guaranteed without further conditions on $D_\theta$. A simple, but strong, condition is that the Lipschitz constant of $D_\theta$ is smaller than one. For $0 < \lambda \leq 2/\|K\|_2^2$ the plug-and-play iteration is then a [contraction](https://en.wikipedia.org/wiki/Contraction_mapping), and converges to a unique fixed point.

```{admonition} Remark: *Re-using a denoiser*
The denoiser is trained without using $K$ or the noise in the measurements, so the same denoiser can be used for many different problems. Note that the parameter $\alpha$ no longer appears in the plug-and-play iteration. As $D_\theta$ replaces the proximal operator of $\lambda\alpha R$, the amount of regularisation is now determined by the strength of the denoiser, with $\tau^2 = \lambda\alpha$. To be able to adjust this, the denoiser should be trained for a range of values of $\tau$.
```

(sec-unrolled)=
## Unrolled and learned iterative methods

A learned inverse can be evaluated quickly, but is difficult to interpret. A learned regulariser, on the other hand, separates the physics from what we have learned about the images, but requires solving an optimisation problem for each reconstruction. In this section we discuss an approach that lies in between these two. The basic idea is to take a *fixed, small* number of iterations of an optimisation method, and learn parts of them.

Our starting point is the proximal gradient method from [](./numerical_optimisation.md). For the variational problem {eq}`learned_variational` with a regulariser $R$, it is given by

$$
u_{k+1} = \text{prox}_{\lambda\alpha R}\left(u_k - \lambda K^*(Ku_k - f^\delta)\right).
$$

Each iteration consists of two steps; the first improves the fit to the data and involves only $K$, while the second makes the image more plausible and involves only $R$.

### Unrolling

We now fix the number of iterations, $M$, and replace the proximal operator by a network. This is called *unrolling*:

```{math}
:label: unrolled
u_{k+1} = N_{\theta_k}\left(u_k - \lambda_kK^*(Ku_k - f^\delta)\right), \quad k = 0,\ldots,M-1, \qquad \Psi_\theta(f^\delta) = u_M.
```

We can think of the result as one large network in which each iteration is a layer, consisting of a linear part determined by the physics followed by a learned, non-linear part. An overview of such methods is given in {cite}`monga2021algorithm`.

````{admonition} Example: *Learning to find sparse solutions*

For $\ell_1$-regularisation, the proximal operator is soft thresholding, $S_\tau(v) = \text{sign}(v)\max(|v| - \tau,0)$, applied element-wise. The proximal gradient method can then be expressed as

$$
u_{k+1} = S_\tau(Wu_k + Bf^\delta),
$$

with $W = I - \lambda K^*K$, $B = \lambda K^*$ and $\tau = \lambda\alpha$. This already resembles a neural network, with soft thresholding as activation function. In the *learned iterative soft thresholding algorithm* (LISTA) the matrices $W$, $B$ and the threshold $\tau$ are learned from examples {cite}`gregor2010learning`. The aim is to get a good approximation of the solution in far fewer iterations than needed by the original method.
````

There are various choices as to what is learned. In order of increasing flexibility, we could learn only the step sizes $\lambda_k$, a single network $N_\theta$ that is used in every layer, or a different network $N_{\theta_k}$ for each layer.

Note that an unrolled method is a learned inverse with a particular architecture. It is trained in the same way, by solving {eq}`learned_inverse` with training pairs $(u_j,f_j^\delta)$, where $\theta$ now contains the parameters of all layers. Hence, the [ideal result](#result-conditional-mean) is again the posterior mean. We can compare unrolling to the methods discussed earlier as follows.

* *AUTOMAP* needs to learn the physics from the training pairs. Here, $K$ and $K^*$ are included explicitly. We therefore need fewer parameters, and typically fewer training pairs.
* *Bilevel learning* requires solving a variational problem for each training pair. Here, we replace the solution by the result of only $M$ iterations.
* *Plug-and-play* uses the same iteration, but there the denoiser is trained separately, on images only, and can be re-used. Here, the networks are trained in combination with this particular $K$, noise level and number of iterations. This typically gives better results in the situation we trained for, but we have to train again when the situation changes.

To compute the gradient with respect to $\theta$, we need to propagate it through all layers. For each training pair, this requires applying $K$ and $K^*$ a number of times proportional to $M$, and storing all intermediate images. For large-scale problems, such as three-dimensional tomography, this limits the number of layers that can be used in practice.

### Stability

Because the physics is included explicitly, we may be tempted to expect that an unrolled method is stable. To study this, we again consider the Lipschitz constant.

````{admonition} Theorem: *Stability of an unrolled method*
:class: important
:label: result-unrolled-stability

Let each of the networks $N_{\theta_k}$ in {eq}`unrolled` have Lipschitz constant at most $\ell$, let $0\leq\lambda_k\leq 2/\|K\|_2^2$, and let the initial guess $u_0$ not depend on the data. Then

$$
\text{Lip}(\Psi_\theta) \leq \|K\|_2\sum_{k=0}^{M-1}\lambda_k\,\ell^{M-k}.
$$
````

```{admonition} Proof
:class: important, dropdown

Let $u_k$ and $u_k'$ denote the iterates for data $f$ and $f'$. We have

$$
\|u_{k+1} - u_{k+1}'\|_2 \leq \ell\,\|(I - \lambda_kK^*K)(u_k - u_k') + \lambda_kK^*(f - f')\|_2.
$$

The eigenvalues of $I - \lambda_kK^*K$ are between $1 - \lambda_k\|K\|_2^2 \geq -1$ and $1$, so its norm is at most one. Hence

$$
\|u_{k+1} - u_{k+1}'\|_2 \leq \ell\left(\|u_k - u_k'\|_2 + \lambda_k\|K\|_2\|f - f'\|_2\right).
$$

Since $u_0 = u_0'$, applying this recursively yields

$$
\|u_M - u_M'\|_2 \leq \|K\|_2\sum_{k=0}^{M-1}\lambda_k\ell^{M-k}\,\|f-f'\|_2,
$$

because the contribution of iteration $k$ is multiplied by $\ell$ in that iteration and in the $M-k-1$ iterations that follow.
```

In practice, one often takes $u_0 = K_\alpha^\dagger f^\delta$. Following a similar argument, we find that this adds the term $\ell^M\|K_\alpha^\dagger\|_2$ to the bound. If $\ell < 1$, the bound remains finite as $M\rightarrow\infty$. For $\ell = 1$ it grows at most linearly with $M$, and for $\ell > 1$ it may grow exponentially. To obtain a stable method we thus need to control the Lipschitz constants of the networks *and* the step sizes.

The training problem does not ensure this. In fact, if we do not restrict the step sizes, we can choose them in such a way that an unrolled method *without* any network is exactly equal to the pseudo-inverse $K^\dagger$, regardless of how ill-conditioned $K$ is. Showing this is the subject of one of the [exercises](#ex-expressiveness). If we train with noise-free data, we may well end up with these step sizes. The measures discussed for the learned inverse, such as adding noise to the training data, are therefore relevant here as well. As before, they come at the cost of [a lower accuracy](#result-accuracy-stability) for some images.

```{admonition} Remark: *Continuing beyond $M$ iterations*
An unrolled method is trained to give a good result after exactly $M$ iterations. Continuing the iterations only makes sense if all layers are the same, i.e., $N_{\theta_k} = N_\theta$ and $\lambda_k = \lambda$. They then converge to a fixed point

$$u = N_\theta\left(u - \lambda K^*(Ku - f^\delta)\right)$$

under either of the following conditions:

* $N_\theta$ has Lipschitz constant $\ell<1$ and $0<\lambda\leq2/\|K\|_2^2$. The iteration is then a contraction, with a unique fixed point that does not depend on the initial guess. Letting $M\rightarrow\infty$ in the [theorem on stability](#result-unrolled-stability), we find that the fixed point depends on the data with Lipschitz constant at most $\lambda\|K\|_2\,\ell/(1-\ell)$.
* $N_\theta$ is *firmly non-expansive*, meaning that $\|N_\theta(v) - N_\theta(v')\|_2^2 \leq \langle N_\theta(v) - N_\theta(v'),v-v'\rangle$ for all $v,v'$, $0<\lambda<2/\|K\|_2^2$, and a fixed point exists. The proximal operator of a convex function has this property. The fixed point may not be unique in this case.

Note that convergence does not imply that the fixed point is a good reconstruction, as only the result after $M$ iterations was considered in training. Continuing the iterations may even make the result worse. To avoid this, we can train the fixed point itself to be close to the training images, as is done in *deep equilibrium models* {cite}`gilton2021deep`.
```

```{admonition} Remark: *Relation to variational problems*
In general, an unrolled method does not solve a variational problem, for the same reasons as mentioned for [plug-and-play](#sec-denoisers) methods. Hence, the [theorem on well-posedness](#result-learned-regulariser) does not apply. An exception is when all layers are the same and $N_\theta$ is the proximal operator of $\lambda\alpha R_\theta$ for some convex $R_\theta$. In that case the fixed points are the solutions of the variational problem {eq}`learned_variational`, and we retrieve the learned regulariser.
```

```{admonition} Remark: *Learned primal-dual*
A powerful extension is the *learned primal-dual* method {cite}`adler2018learned`. It unrolls a primal-dual splitting method, which alternates between updates of the image $u$ and of a dual variable $h$ in the data space:

$$h_{k+1} = \Gamma_{\theta_k}(h_k, Ku_k, f^\delta), \qquad u_{k+1} = \Lambda_{\theta_k}(u_k, K^*h_{k+1}).$$

Here, both proximal operators are replaced by networks, $\Gamma_{\theta_k}$ and $\Lambda_{\theta_k}$, so that the method learns to process the data *and* the image. We can thus think of it as combining pre- and post-processing in a single method, with $K$ and $K^*$ connecting the two.
```

## Overview

We have discussed four ways to combine inverse problems with machine learning, each related to one of the viewpoints from the previous chapters: the (pseudo-)inverse, the posterior distribution, the variational formulation and the iterative method. The main differences are summarised in {numref}`overview_learned_methods`.

```{table} Comparison of the four approaches.
:label: overview_learned_methods

| | What is learned | $K$ used in reconstruction? | Stability | New $K$ or noise level |
|---|---|---|---|---|
| Learned inverse | reconstruction map | no, or only in $K_\alpha^\dagger$ | depends on the training | train again |
| Generative model | sampling map | no, only in training | depends on the training | train again |
| Learned regulariser | regulariser | yes | by design, if strongly convex | replace $K$, adjust $\alpha$ |
| Unrolled method | parts of an iteration | yes | by design, if $\ell$ and $\lambda_k$ are bounded | train again |
```

The approaches also have some important aspects in common.

* *Null-space components.* The data only determine the component of the image that is orthogonal to the null-space of $K$. The other component is supplied by the training images, either directly or through a learned regulariser or prior. We cannot use the data to verify whether it is correct.
* *Accuracy and stability.* *No* method can be both [stable and accurate](#result-accuracy-stability) for images that differ substantially but have almost the same data. Hence, learning does not remove the ill-posedness of the problem. It does, however, allow us to make a better informed trade-off between accuracy and stability for the images that we expect to see.
* *Posterior mean.* When trained with the squared error, a learned inverse and an unrolled method both approximate the posterior mean. If very different images fit the data, their mean may not be a plausible image. In that case, a generative model can be used to explore the various solutions.

Which approach to use depends on the application. If we have many training pairs, the measurement setup is fixed, and reconstructions need to be fast, a learned inverse or an unrolled method is a natural choice. When $K$ is known, it is usually beneficial to include it explicitly instead of learning it. If we only have images, or if the setup changes often, a learned regulariser or a denoiser is more suitable, as we can re-use it. The same holds if we need guarantees on the stability, provided that we choose a strongly convex regulariser. Finally, if the reconstruction is used to make important decisions and it is desirable to quantify the uncertainty, a generative model gives the most complete answer.

In all cases, the quality of the result depends on the training data. The recommendations on [training data](#sec-training-data) therefore apply to all methods discussed in this chapter. In particular, one should not only test on images that resemble the training images, but also on perturbed data and on images with features that were not in the training set.

## Exercises

(ex-linear-learned-inverse)=
### Linear learned inverse

We consider a learned inverse that is a linear map, $\Psi(f) = Wf$, so that we can compare it to the methods from the previous chapters. The training data are given by $f_j^\delta = Ku_j + \epsilon_j$, where the noise $\epsilon_j$ is independent of the images, with mean zero and variance $\sigma^2I$. We assume that we have infinitely many training pairs, and that the matrix $C = \mathbb{E}[uu^*]$ is invertible.

1. Show that for $\sigma > 0$ the training problem {eq}`learned_inverse_expected` is solved by $W = CK^*(KCK^* + \sigma^2I)^{-1}$.
2. Show that $Wf^\delta$ is also the solution of the variational problem

$$\min_u \textstyle{\frac{1}{2}}\|Ku - f^\delta\|_2^2 + \textstyle{\frac{\sigma^2}{2}}\langle u,C^{-1}u\rangle.$$

What do we get for $C = I$? How would you use this result when $K$ or $\sigma$ changes?

3. Now consider noise-free training data, for which $W = CK^*(KCK^*)^\dagger$. Let $K = U_k\Sigma_kV_k^*$ have rank $k$, and let the columns of $V_0$ form an orthonormal basis for the null-space of $K$. Show that

$$W = K^\dagger + V_0C_{0k}C_{kk}^{-1}\Sigma_k^{-1}U_k^*, \quad C_{kk} = V_k^*CV_k, \quad C_{0k} = V_0^*CV_k,$$

and that $\|W\|_2 \geq \|K^\dagger\|_2$. How can we interpret the second term?

4. Let $K$ represent a convolution, sampled at every other grid point, as defined in the code below. Learn $W$ from signals that consist of a single block, with and without noise in the training data. Do the same for a set of smooth training signals. Compare the results to the pseudo-inverse and to Tikhonov regularisation, for noisy data of both types of signals. What do you notice?

````{admonition} Answer
:class: hint, dropdown

1. Setting the derivative of $\mathbb{E}\,\|Wf^\delta - u\|_2^2$ with respect to $W$ to zero gives $W\,\mathbb{E}[f^\delta(f^\delta)^*] = \mathbb{E}[u(f^\delta)^*]$. Because the noise is independent of $u$ and has mean zero, we have $\mathbb{E}[f^\delta(f^\delta)^*] = KCK^* + \sigma^2I$, which is invertible, and $\mathbb{E}[u(f^\delta)^*] = CK^*$.

2. The corresponding normal equations are $(K^*K + \sigma^2C^{-1})u = K^*f^\delta$. From

$$(K^*K + \sigma^2C^{-1})CK^* = K^*KCK^* + \sigma^2K^* = K^*(KCK^* + \sigma^2I)$$

we find $(K^*K + \sigma^2C^{-1})^{-1}K^* = CK^*(KCK^* + \sigma^2I)^{-1} = W$. The linear learned inverse is thus equivalent to a variational method with a quadratic regulariser that is learned from the training images. For $C = I$ we retrieve Tikhonov regularisation with $\alpha = \sigma^2$. If $K$ or $\sigma$ changes, we have to learn $W$ again. However, the regulariser depends only on the images, so we can keep $C$ and solve the variational problem with the new $K$ and $\sigma$.

3. We have $KCK^* = U_k\Sigma_kC_{kk}\Sigma_kU_k^*$, and hence $(KCK^*)^\dagger = U_k\Sigma_k^{-1}C_{kk}^{-1}\Sigma_k^{-1}U_k^*$. Because $V_kV_k^* + V_0V_0^* = I$, we can express $CK^* = (V_kC_{kk} + V_0C_{0k})\Sigma_kU_k^*$. Multiplying the two gives the desired expression, with $K^\dagger = V_k\Sigma_k^{-1}U_k^*$. The two terms map to orthogonal subspaces, so $\|Wf\|_2 \geq \|K^\dagger f\|_2$ for all $f$.

    We can interpret the second term as predicting the null-space component from the measured component through *linear regression* on the training images. It is the linear counterpart of the second term in the [ideal learned inverse](#result-conditional-mean). If the two components are uncorrelated in the training images, it vanishes and we retrieve the pseudo-inverse.

4. The results are shown in {numref}`exercise_linear`, and the table below lists the norm of each matrix and the relative errors for noisy data.

| | $\Vert W\Vert_2$ | error for blocks | error for smooth signals |
|---|---|---|---|
| Pseudo-inverse | 123 | 0.88 | 0.59 |
| Tikhonov | 25 | 0.32 | 0.20 |
| Trained on blocks, no noise | 127 | 0.93 | 0.64 |
| Trained on blocks, noise | 5.0 | 0.17 | 0.05 |
| Trained on smooth signals, noise | 1.6 | 0.33 | 0.01 |

We notice that without noise in the training data, the learned inverse is as unstable as the pseudo-inverse, in agreement with part 3. With noise in the training data, it is more stable *and* more accurate than Tikhonov regularisation, because it uses information on the signals. When trained on smooth signals, the learned inverse always returns a smooth signal. This works very well for smooth signals but not for blocks, and we cannot tell this from the result itself.

```{figure} #exercise_linear-cell
:width: 600px
:label: exercise_linear

Reconstruction of a block from noisy data with a linear learned inverse, for three different training sets.
```
````

```{code-cell} ipython3
:label: exercise_linear-cell
:tags: [hide-cell]

import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300

# set random seed
np.random.seed(1)

# forward operator: convolution, measured at every other grid point
n = 64
a = 500
sigma = 0.02
x = np.linspace(0,1,n)
K = la.toeplitz(np.exp(-a*x**2)/((n-1)*np.sqrt(np.pi/a)))[::2]
m = K.shape[0]

# training signals
def blocks(N):
    edges = np.sort(np.random.rand(2,N),axis=0)
    height = 0.5 + np.random.rand(N)
    return height*((x[:,None] > edges[0]) & (x[:,None] < edges[1]))

def smooth(N):
    k = np.arange(1,6)
    return np.sin(np.pi*np.outer(x,k))@(np.random.randn(5,N)/k[:,None])

# reconstruction matrices
def learn(U,sigma):
    F = K@U + sigma*np.random.randn(m,U.shape[1])
    return (U@F.T)@la.pinv(F@F.T)

N = 20000
W = {'pseudo-inverse': la.pinv(K),
     'Tikhonov': K.T@la.inv(K@K.T + sigma**2*np.eye(m)),
     'blocks, no noise': learn(blocks(N),0),
     'blocks, noise': learn(blocks(N),sigma),
     'smooth, noise': learn(smooth(N),sigma)}

# plot reconstructions of a block from noisy data
u = 1.0*(abs(x - 0.5) < .2)
f = K@u + sigma*np.random.randn(m)

fig,ax = plt.subplots(1,3,sharey=True)
for k,name in enumerate(['blocks, no noise','blocks, noise','smooth, noise']):
    ax[k].plot(x,u,'k--',label='ground truth')
    ax[k].plot(x,W['Tikhonov']@f,alpha=.5,label='Tikhonov')
    ax[k].plot(x,W[name]@f,label='learned inverse')
    ax[k].set_title(name)
    ax[k].set_xlabel(r'$x$')
ax[0].set_ylabel(r'$u(x)$')
fig.set_size_inches(10,3.5)
fig.tight_layout(rect=(0,.08,1,1))
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=3)
plt.show()
```

```{code-cell} ipython3
:tags: [hide-cell]

# norm and relative error for noisy data
tests = {'blocks': blocks(1000), 'smooth': smooth(1000)}
print(f"{'':18s}{'norm':>8s}" + ''.join(f'{t:>10s}' for t in tests))
for name in W:
    err = []
    for U in tests.values():
        F = K@U + sigma*np.random.randn(m,U.shape[1])
        err.append(la.norm(W[name]@F - U)/la.norm(U))
    print(f'{name:18s}{la.norm(W[name],2):8.1f}' + ''.join(f'{e:10.2f}' for e in err))
```

(ex-bimodal)=
### Sampling from a bimodal posterior

In the section on generative models we saw an example of a posterior distribution with two modes. Here, we study this in one dimension, with

$$\pi_{\text{post}} = \textstyle{\frac12}N(-1,s^2) + \textstyle{\frac12}N(1,s^2), \quad s \ll 1.$$

We can think of $u$ as the null-space component of the image in the [example](#example-circle).

1. What does the ideal learned inverse return? Compare the posterior density at this point to that at $u = 1$. What does a variational method with a strongly convex regulariser return, if the functional is symmetric, $J(-u) = J(u)$?
2. Instead, we may attempt to generate samples using the linear map $T(w) = c + bw$ with $b > 0$ and $w\sim N(0,1)$. The samples then have distribution $\pi_\phi = N(c,b^2)$. Find the $c$ and $b$ that minimise $D_{\text{KL}}(\pi_{\text{post}}\,\|\,\pi_\phi)$.
3. Now consider $D_{\text{KL}}(\pi_\phi\,\|\,\pi_{\text{post}})$. Show that it is at most $\log 2$ for $c = 1$, $b = s$. Show that for $c = 0$ it tends to infinity as $s\rightarrow 0$, regardless of the value of $b$.
4. Minimise both divergences numerically for $s = 0.3$, starting from various initial guesses for $c$. What do you notice? What happens for larger $s$?
5. *Bonus:* What kind of map, or network architecture, could represent both modes? Would this suffice to avoid the problems found above?

````{admonition} Answer
:class: hint, dropdown

1. The ideal learned inverse returns the posterior mean, which is $u = 0$ by symmetry. The ratio of the densities at $u = 0$ and $u = 1$ is approximately $2e^{-1/(2s^2)}$, which for $s = 0.3$ is less than one percent. A strongly convex functional has a unique minimiser. If $u$ is a minimiser of a symmetric functional then so is $-u$, so we must have $u = 0$. We conclude that both methods yield a very unlikely solution.

2. Up to a constant, the divergence is given by

$$-\mathbb{E}_{u\sim\pi_{\text{post}}}\left[\log\pi_\phi(u)\right] = \log b + \frac{\mathbb{E}\,(u-c)^2}{2b^2} + \text{const}.$$

It is minimised by the mean and variance of the posterior: $c = 0$ and $b^2 = 1 + s^2$. The result is a wide Gaussian centred between the modes, where the posterior is almost zero. This is an example of mode averaging.

3. For $c = 1$, $b = s$ we have $\pi_{\text{post}} \geq \frac12\pi_\phi$, so $\log(\pi_\phi/\pi_{\text{post}}) \leq \log 2$ and the same holds for its mean. For $c = 0$ we use that $\pi_{\text{post}}(u) \leq \frac{1}{s\sqrt{2\pi}}\exp\left(-\frac{(|u|-1)^2}{2s^2}\right)$ to find

$$D_{\text{KL}}(\pi_\phi\,\|\,\pi_{\text{post}}) \geq \frac{\mathbb{E}\,(b|w|-1)^2}{2s^2} + \log\frac{s}{b} - \frac12.$$

Since $\mathbb{E}|w| = \sqrt{2/\pi}$, we have $\mathbb{E}\,(b|w|-1)^2 = b^2 - 2b\sqrt{2/\pi} + 1 \geq 1 - 2/\pi > 0$, and it grows like $b^2$ for large $b$. Hence, the first term dominates as $s\rightarrow0$. The divergence is thus much smaller when representing only one of the modes than when attempting to cover both. This is an example of mode collapse.

4. The results are shown in {numref}`exercise_bimodal`. The first divergence always leads to $c = 0$. For the second one, the result depends on the initial guess. When starting close to one of the modes, we end up in that mode, with $b \approx s$. When starting close to $c = 0$, we end up in a local minimum at $c = 0$, $b\approx 0.9$, for which the divergence is larger. For larger $s$ the two modes overlap, and the only minimum is at $c = 0$.

```{figure} #exercise_bimodal-cell
:width: 600px
:label: exercise_bimodal

Fitting a Gaussian to a bimodal posterior. Left: the posterior for $s = 0.3$ and the results for both divergences. Right: $D_{\text{KL}}(\pi_\phi\,\|\,\pi_{\text{post}})$ as a function of $c$, for the best possible $b$. We see that there are several local minima for small $s$.
```

5. The map needs to be non-linear. In one dimension, $T = F^{-1}\circ\Phi$ is exact, with $F$ and $\Phi$ the cumulative distribution functions of the posterior and the standard normal distribution. This can be approximated by a network with enough layers. However, the samples have to be split at $w = 0$, where the slope is $T'(0) = s\,e^{1/(2s^2)}$. A continuous map can thus only separate the modes by being extremely steep, and will always generate some samples in between.

    An alternative is to include the modes in the architecture by first picking one of several maps $T_k(w) = c_k + b_kw$ at random, with learned probabilities, and then applying it. This is called a *mixture* model, and two components suffice here.

    With such a map the posterior can be represented, which resolves mode averaging. It does not necessarily prevent mode collapse, however. Indeed, both components may still end up in the same mode, which remains a poor solution in which the training can get stuck.
````

```{code-cell} ipython3
:label: exercise_bimodal-cell
:tags: [hide-cell]

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300
from scipy.optimize import minimize

# grid for numerical integration
u = np.linspace(-6,6,6001)
h = u[1] - u[0]

# logarithm of the normal distribution and of the bimodal posterior
def lognormal(c,b):
    return -(u - c)**2/(2*b**2) - np.log(b*np.sqrt(2*np.pi))

def logpost(s):
    return np.logaddexp(lognormal(-1,s),lognormal(1,s)) - np.log(2)

# Kullback-Leibler divergence between two densities, given their logarithms
def KL(logp,logq):
    return h*np.sum(np.exp(logp)*(logp - logq))

s = 0.3
post = logpost(s)

# minimise both divergences over c and log(b), from various initial guesses
def fit(divergence,c0):
    c,logb = minimize(lambda p: divergence(lognormal(p[0],np.exp(p[1]))),[c0,np.log(0.5)]).x
    return c, np.exp(logb)

averaging, collapse = [], []
for c0 in [-1.5,-0.1,0,0.1,1.5]:
    averaging.append(fit(lambda phi: KL(post,phi),c0))
    collapse.append(fit(lambda phi: KL(phi,post),c0))

# KL(phi||post) as a function of c, minimised over b
c = np.linspace(-1.5,1.5,61)
def profile(s):
    b = np.linspace(0.05,1.5,150)
    return [min(KL(lognormal(ci,bi),logpost(s)) for bi in b) for ci in c]

# plot
fig,ax = plt.subplots(1,2)
ax[0].plot(u,np.exp(post),'k',lw=3,alpha=.3,label='posterior')
ax[0].plot(u,np.exp(lognormal(*averaging[0])),label=r'minimising $D_{KL}(\pi_{post}||\pi_\phi)$')
ax[0].plot(u,np.exp(lognormal(*collapse[-1])),'C1',label=r'minimising $D_{KL}(\pi_\phi||\pi_{post})$')
ax[0].plot(u,np.exp(lognormal(*collapse[0])),'C1--')
ax[0].set_xlim(-3,3)
ax[0].set_ylim(0,2)
ax[0].set_xlabel(r'$u$')
ax[0].legend()
for s in [0.2,0.3,0.6]:
    ax[1].plot(c,profile(s),label=r'$s = $'+str(s))
ax[1].axhline(np.log(2),color='k',ls=':',label=r'$\log 2$')
ax[1].set_xlabel(r'$c$')
ax[1].set_ylabel(r'$\min_b\, D_{KL}(\pi_\phi||\pi_{post})$')
ax[1].legend()
fig.set_size_inches(10,4)
fig.tight_layout()
plt.show()
```

(ex-expressiveness)=
### Expressiveness versus stability

In this exercise we study how the choice of the architecture influences the trade-off between accuracy and stability. We consider the simplest possible unrolled method, consisting of $M$ gradient steps with learned step sizes, without any network:

$$u_{k+1} = u_k - \lambda_kK^*(Ku_k - f^\delta), \quad k = 0,\ldots,M-1, \quad u_0 = 0.$$

The number of layers $M$ determines how expressive the method is. Let $(u_i,v_i,\sigma_i)$ denote the singular system of $K$, with rank $r$.

1. Show that the method is of the same form as the regularised pseudo-inverse from [](./discrete_ip_regularization.md):

$$\Psi(f^\delta) = \sum_{i=1}^r \rho(\sigma_i)\langle u_i,f^\delta\rangle v_i, \quad \rho(\sigma) = \frac{1}{\sigma}\left(1 - \prod_{k=0}^{M-1}(1 - \lambda_k\sigma^2)\right).$$

2. Show that we can choose the step sizes such that $\Psi = K^\dagger$ when $M$ is equal to the number of distinct singular values. Why does this not contradict the [theorem on stability](#result-unrolled-stability)? What does this theorem tell us when $0\leq\lambda_k\leq 2/\|K\|_2^2$?
3. Let the training data contain noise with variance $\sigma_\epsilon^2I$, independent of the images. Show that the expected squared error is given by

$$\sum_{i=1}^r\left(c_i\left(1 - \sigma_i\rho(\sigma_i)\right)^2 + \sigma_\epsilon^2\rho(\sigma_i)^2\right) + \text{const}, \quad c_i = \mathbb{E}\,\langle v_i,u\rangle^2.$$

4. Learn the step sizes for the convolution problem from the [first exercise](#ex-linear-learned-inverse), with blocks as training signals, by minimising this expression numerically for $M = 1,2,4,8,16$. Do this *(i)* for noise-free training data, *(ii)* for noise-free training data with $\lambda_k\leq 2/\|K\|_2^2$, and *(iii)* for noisy training data. Plot the error for noise-free data against the Lipschitz constant. How does the error for noisy data depend on $M$?

````{admonition} Answer
:class: hint, dropdown

1. All updates are in the range of $K^*$, so the iterates have no null-space component. For the coefficients $a_k = \langle v_i,u_k\rangle$ we find $a_{k+1} = a_k - \lambda_k\sigma_i(\sigma_ia_k - \langle u_i,f^\delta\rangle)$, or

$$a_{k+1} - \frac{\langle u_i,f^\delta\rangle}{\sigma_i} = (1 - \lambda_k\sigma_i^2)\left(a_k - \frac{\langle u_i,f^\delta\rangle}{\sigma_i}\right).$$

Applying this recursively, starting from $a_0 = 0$, gives the desired result.

2. Let $s_0 > s_1 > \ldots > s_{M-1} > 0$ be the distinct singular values and take $\lambda_k = 1/s_k^2$. For each $\sigma_i$, one of the factors in the product is zero, so $\rho(\sigma_i) = 1/\sigma_i$. The theorem does not apply when some of these step sizes are larger than $2/\|K\|_2^2 = 2/s_0^2$, which is the case when $K$ is ill-conditioned. If we do restrict the step sizes, the theorem (with $\ell = 1$, as there is no network) states that the Lipschitz constant is at most $\|K\|_2\sum_k\lambda_k \leq 2M/\|K\|_2$, regardless of how small the smallest singular value is.

3. The $i$-th coefficient of the error is given by

$$\langle v_i,\Psi(f^\delta) - u\rangle = \left(\sigma_i\rho(\sigma_i) - 1\right)\langle v_i,u\rangle + \rho(\sigma_i)\langle u_i,\epsilon\rangle.$$

Squaring and taking the expectation, the cross term vanishes because the noise is independent of $u$ and has mean zero. The null-space component of $u$ is not reconstructed and contributes a constant.

4. The results are shown in {numref}`exercise_expressiveness`. In all cases, the Lipschitz constant is given by $\max_i|\rho(\sigma_i)|$. For noise-free training data, adding layers reduces the error on noise-free data, but at the same time increases the Lipschitz constant. Once $M$ is larger than about four, the error for *noisy* data increases, so a more expressive architecture then gives worse results. This illustrates the [trade-off between accuracy and stability](#result-accuracy-stability).

    We can address this in two ways. The first is to restrict the architecture by bounding the step sizes, which limits the growth of the Lipschitz constant. The second is to train with noisy data, in which case the method learns not to use the additional layers for amplifying noise. In both cases, we lose some accuracy for noise-free data. Note that the error can never be smaller than the null-space component, as this architecture is not able to predict it. For this we would need a network.

```{figure} #exercise_expressiveness-cell
:width: 600px
:label: exercise_expressiveness

Gradient steps with learned step sizes, for $M = 1,2,4,8,16$ layers. Left: relative error for noise-free data against the Lipschitz constant. Each marker corresponds to a value of $M$, which increases from top to bottom. Right: relative error for data with noise level $0.05$, against the number of layers.
```
````

```{code-cell} ipython3
:label: exercise_expressiveness-cell
:tags: [hide-cell]

import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300
from scipy.optimize import minimize

# set random seed
np.random.seed(1)

# forward operator and training signals from the first exercise
n = 64
a = 500
x = np.linspace(0,1,n)
K = la.toeplitz(np.exp(-a*x**2)/((n-1)*np.sqrt(np.pi/a)))[::2]

N = 20000
edges = np.sort(np.random.rand(2,N),axis=0)
U = (0.5 + np.random.rand(N))*((x[:,None] > edges[0]) & (x[:,None] < edges[1]))

# singular values, coefficients c_i and energy in the null-space
_,S,Vt = la.svd(K,full_matrices=False)
c = np.mean((Vt@U)**2,axis=1)
total = np.mean(np.sum(U**2,axis=0))
null = total - np.sum(c)

# filter for given step sizes, and expected squared error
def filt(lam):
    return (1 - np.prod(1 - np.outer(lam,S**2),axis=0))/S

def error(r,sigma):
    return np.sum(c*(1 - S*r)**2) + sigma**2*np.sum(r**2) + null

# learn the logarithm of the step sizes, with upper bound lam_max
def learn(M,sigma,lam_max):
    best = None
    for q in [0.9,0.3,0.1,0.03]:
        lam0 = np.geomspace(0.9*min(1/S[0]**2,q*lam_max),q*lam_max,M)
        res = minimize(lambda p: np.log(error(filt(np.exp(p)),sigma)),np.log(lam0),
                       method='L-BFGS-B',bounds=[(None,np.log(lam_max))]*M)
        if best is None or res.fun < best.fun:
            best = res
    return filt(np.exp(best.x))

layers = [1,2,4,8,16]
free, bounded = 1/S[-1]**2, 2/S[0]**2
cases = {'free step sizes, no noise': (0,free),
         'bounded step sizes, no noise': (0,bounded),
         'free step sizes, noise': (0.05,free)}

# plot
sigma_test = 0.05
fig,ax = plt.subplots(1,2)
for name,(sigma,lam_max) in cases.items():
    r = [learn(M,sigma,lam_max) for M in layers]
    lip = [np.max(np.abs(ri)) for ri in r]
    ax[0].plot(lip,[np.sqrt(error(ri,0)/total) for ri in r],'o-',label=name)
    ax[1].plot(layers,[np.sqrt(error(ri,sigma_test)/total) for ri in r],'o-',label=name)
ax[0].axhline(np.sqrt(null/total),color='k',ls=':',label='null-space component')
ax[0].set_xlabel('Lipschitz constant')
ax[0].set_ylabel('relative error, noise-free data')
ax[1].set_xscale('log',base=2)
ax[1].set_xlabel(r'number of layers $M$')
ax[1].set_ylabel('relative error, noisy data')
ax[0].legend()
fig.set_size_inches(10,4)
fig.tight_layout()
plt.show()
```

## Assignments

The following assignments are open-ended. There is no single correct answer, and part of the challenge is to design experiments that support your conclusions. All of them can be done with the one-dimensional deconvolution problem below, but you may also use another problem. To train non-linear methods you can use a deep learning library, or a network with random filters in the first layer, as we did for {numref}`postprocessing`.

```{code-cell} ipython3
import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt

# forward operator: convolution, measured at every other grid point
n = 64
a = 500
sigma = 0.02
x = np.linspace(0,1,n)
K = la.toeplitz(np.exp(-a*x**2)/((n-1)*np.sqrt(np.pi/a)))[::2]

# training signals, one per column
def blocks(N):
    edges = np.sort(np.random.rand(2,N),axis=0)
    height = 0.5 + np.random.rand(N)
    return height*((x[:,None] > edges[0]) & (x[:,None] < edges[1]))

def smooth(N):
    k = np.arange(1,6)
    return np.sin(np.pi*np.outer(x,k))@(np.random.randn(5,N)/k[:,None])

# training pairs
U = blocks(1000)
F = K@U + sigma*np.random.randn(K.shape[0],U.shape[1])

# plot some examples
fig,ax = plt.subplots(1,2,sharey=True)
ax[0].plot(x,U[:,:3])
ax[0].set_title('signals')
ax[1].plot(x[::2],F[:,:3])
ax[1].set_title('noisy data')
plt.show()
```

### Failure of a learned inverse

Train a non-linear learned inverse of your choice and verify that it performs well on signals that resemble the training signals. The goal of this assignment is to find out when it fails.

* *Stability.* Find a small perturbation of the data that causes a large change in the reconstruction. Compare this to the effect of a random perturbation of the same size, and to the effect on the Tikhonov-regularised solution. What do you notice?
* *Null-space.* Decompose the reconstructions in a row-space and a null-space component. Can you find two signals with (almost) the same data, for which the method is wrong for at least one? Can you make it add a feature that is not there?
* *Analysis.* Explain your findings using the theorems on the [ideal learned inverse](#result-conditional-mean) and on [accuracy versus stability](#result-accuracy-stability). How close is your worst case to the bound in the latter?

Finally, try to improve the method by changing only the training data. What are the advantages and disadvantages?

### Comparing learned methods

Compare at least three methods with an increasing number of learned parameters, for example a linear learned inverse, post-processing, an unrolled method, and a fully learned inverse.

* Investigate the trade-off between accuracy and stability by varying the size of the networks, the noise level in the training data, or a bound on the Lipschitz constant. How do you measure the Lipschitz constant of a non-linear method?
* How do classical methods, such as Tikhonov regularisation with various $\alpha$, compare to these?
* How do the results depend on the number of training pairs? What happens for signals that are different from the training signals?
* Analyse at least one of the methods theoretically, for example by bounding its Lipschitz constant.

Which method would you recommend, and under which conditions?

### Interpreting a learned regulariser

Consider a regulariser with learned filters, $R_\theta(u) = \sum_i\sum_x\rho_i((h_i * u)(x))$, with short filters $h_i$ and simple functions $\rho_i$. Choose a way to train it, for example by bilevel learning or by training a denoiser.

* For $\rho_i(t) = t^2$, analyse which regularisers you can represent. How do these relate to (generalised) Tikhonov regularisation, and to the covariance matrix of the training signals?
* Learn the regulariser for different types of signals, such as blocks and smooth signals, and plot the filters. When do you retrieve a classical regulariser, such as Total Variation? Does the choice of $\rho_i$ matter more than the choice of the filters?
* What are the advantages of allowing for non-convex $\rho_i$, and which guarantees do you lose?
* Test whether you can re-use the regulariser for another forward operator or noise level. Compare to a learned inverse that was trained for the original situation.

To what extent can you explain what the regulariser has learned about the signals?
