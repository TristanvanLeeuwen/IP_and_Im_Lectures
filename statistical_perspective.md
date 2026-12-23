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
    enumerator: "4"
  figure:
    enumerator: "4.%s"
  equation:
    enumerator: "4.%s"
  table:
    enumerator: "4.%s"
---

# A statistical perspective on inverse problems

In this chapter we present a statistical perspective on inverse problems. This viewpoint allows us to incorporate prior assumptions and formulate variational problems. To avoid unnecessary technicalities, we'll stick to the finite-dimensional setting. A formal treatment in the infinite-dimensional setting is given in {cite}`Dashti2017`.

## Formulating prior assumptions

We take the viewpoint that both $f^{\delta}$ and $u$ are [continuous random variables](https://en.wikipedia.org/wiki/Random_variable). The prior assumptions are then formulated in terms of multi-variate [probability distributions](https://en.wikipedia.org/wiki/Probability_density_function).  

```{admonition} Definition: *Likelihood*
:class: important
The [likelihood function](https://en.wikipedia.org/wiki/Likelihood_function) models the probability of measuring $f^\delta$ given $u$. The corresponding probability density function is denoted by

$$\pi_{\text{data}}(f^\delta | u)$$
```

```{admonition} Definition: *Prior distribution*
:class: important
The [prior distribution](https://en.wikipedia.org/wiki/Prior_probability) models the probability of a particular $u$ being the underlying ground truth. It is denoted by

$$\pi_{\text{prior}}(u).$$
```

We can use [Bayes' theorem](https://en.wikipedia.org/wiki/Bayes%27_theorem) to combine the likelihood and prior to the [posterior distribution](https://en.wikipedia.org/wiki/Posterior_probability):

```{admonition} Definition: *Posterior distribution*
:class: important
The posterior distribution gives the probability of any given $u$ given the measurements $f^\delta$:

$$
\pi_{\text{post}}(u | f^\delta) = C\cdot  \pi_{\text{data}}(f^\delta | u) \pi_{\text{prior}}(u),
$$

where $C$ is the normalising constant needed to make $\pi_{\text{post}}$ integrate to 1.
```

````{admonition} Example: *Estimating the density of a rock sample*
Say we want to estimate the density of a given rock sample. To do this we measure the weight $w$ and volume $v$ of the rock. These are related to the (bulk) density as $\rho = w/v$ [g/cm^3]. Assuming that both measurements can be done independently with the same accuracy we have $w^\delta = w + \epsilon_{w}$ and $v^\delta = v + \epsilon_{v}$. We assume that $\epsilon_w,\epsilon_v$ are normally distributed with mean zero and variance $\sigma^2$. We then find the following relation between the density, the measurements and the error

$$w^\delta - \rho v^\delta = \epsilon_w - \rho \epsilon_v.$$

Thus, $w^\delta - \rho v^\delta$ is a normally distributed random variable with mean zero and variance $\sigma^2(1 + \rho^2)$. For $u = \rho$, this gives us the following Likelihood

$$\pi_{\text{data}}(f^\delta | u) = \frac{1}{\sigma\sqrt{1+\rho^2}\sqrt{2\pi}}\exp\left(-\frac{(w^\delta - \rho v^\delta)^2}{2\sigma^2(1+\rho^2)}\right).$$

As prior, we can use statistics of rock samples {cite}`johnson1984density`. This gives a [log-normal distribution](https://en.wikipedia.org/wiki/Log-normal_distribution) with parameters $(1.5,0.4)$. The corresponding distributions are shown in figure {numref}`rock_samples`.

```{figure} #rock_samples-cell
:width: 500px
:label: rock_samples

Example of probability densities with $w = 2$, $v=1$, $\sigma = 0.1$.
```
````

```{code-cell}
:label: rock_samples-cell
:tags: ["hide-cell"]

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300

# parameters
mu_prior = 1.5
sigma_prior = 0.4
sigma = 1e-1

# data
w = 2
v = 1
w_delta = w + np.random.normal(0,sigma)
v_delta = v + np.random.normal(0,sigma)

#
rho = np.linspace(0.01,15,1000)

likelihood = np.exp(-(w_delta - rho*v_delta)**2/(2*(1+rho**2)*sigma**2))/(sigma*np.sqrt(1+rho**2)*np.sqrt(2*np.pi))
prior = np.exp(-(np.log(rho)-mu_prior)**2/(2*sigma_prior**2))/(rho*sigma_prior*np.sqrt(2*np.pi))

# plot
fig,ax = plt.subplots(1,1)

ax.plot(rho,likelihood,label='likelihood')
ax.plot(rho,prior,label='prior')
ax.plot(rho,likelihood*prior/np.sum(likelihood*prior)*np.sum(prior),label='posterior')
ax.set_xlabel(r'$\rho$ [g/cm^2]')
ax.set_ylabel(r'$\pi$')
ax.legend()
plt.show()
```

In a way, $\pi_{\text{post}}(u | f^\delta)$ is the answer to our inverse problem. It gives us information on the likelihood of any particular $u$ *under the assumptions* we made on $f^\delta$ and $u$. In some cases, we may be able to express the mean and variance of the resulting posterior density and use those. In many cases, however, we cannot easily characterise the posterior PDF. We may, however, attempt to estimate certain properties by drawing samples from the posterior distribution. Such samples can be generated for any distribution using a [Markov chain Monte Carlo (MCMC) algorithm](https://en.wikipedia.org/wiki/Markov_chain_Monte_Carlo). We will discuss two of these in the section on [sampling](#sec-sampling). For high-dimensional problems this may be very expensive, however.

## MAP estimation

For high-dimensional problems it is common to instead find the most likely parameter value

$$
\max_{u} \pi_{\text{post}}(u|f^\delta).
$$

The $u$ that attains this maximum is called the *maximum a posteriori* (MAP) estimate. For some distributions, like the Gaussian, the MAP estimate coincides with the mean. For skewed or multi-modal distributions, the MAP may not be very representative.

Finding the MAP estimate can be naturally cast as a minimisation problem

$$
\min_u -\log \pi_{\text{post}}(u|f^\delta).
$$

Analysing and solving such variational problems will be the subject of subsequent chapters.

## Uncertainty quantification

Aside from estimating the *mode* of the posterior through MAP estimation, it is often desirable to estimate uncertainties. In effect, this would allow us to put error bars on the estimated parameters and quantify dependencies between parameters. It should be noted that the posterior mean and variance are subject to the prior assumptions made on the noise and the ground truth. To usefully interpret the posterior covariance, these assumptions should be carefully checked. The following example illustrates this.

````{admonition} Example: *Gaussian uncertainty quantification*

Consider denoising a direct measurement of a smooth signal

$$f^\delta_i = u(x_i) + \epsilon_i,\quad i \in \{0,1,\ldots, n-1\},$$

where $\epsilon_i \sim N(0,\sigma^2)$ and $u(x_i) \sim N(0,\Sigma)$, With

$$\Sigma_{ij} = \exp\left(-\frac{|i-j|^2}{2L^{2}}\right).$$

We estimate $u$ by solving the following regularised least-squares problem:

$$\min_u \|u - f^\delta\|_2^2 + \alpha \|u\|_{\Sigma^{-1}}^2.$$

Here, $\alpha$ is an estimate of the variance of the noise, so ideally we have $\alpha \approx \sigma^{2}$. The corresponding posterior mean and covariance are given by

$$\mu_{\text{post}} = \left(\alpha I + \Sigma\right)^{-1}\Sigma f^\delta,$$

$$\Sigma_{\text{post}} = \alpha \left(\alpha I + \Sigma\right)^{-1}\Sigma.$$

When using $\mu_{\text{post}}$ as an estimate for $u$ we could interpret the diagonal elements of $\Sigma_{\text{post}}$ as variances (and hence their square-root as a standard deviation). However, we should note that this mainly gives information on the *sensitivity* of the estimate to noise, and not necessarily on the *error* between the estimate and the ground truth. Even then, we may grossly underestimate the uncertainty when $\alpha < \sigma^{2}$. One way to assess whether the assumptions are valid is to study the residuals $r_i = \mu_{\text{post}i} - f_i^\delta$. If the assumptions are valid, we expect these to be normally distributed with mean zero and variance $\alpha$. Likewise, we can verify whether $\mu_{\text{post}}$ is normally distributed with mean zero and covariance $\Sigma$.

```{figure} #gaussian_example-cell
:width: 500px
:label: gaussian_example

An example with $n = 100$, $\sigma^2 = 1$, $L = 10^{-1}$ for various values of $\alpha$. The top row shows the ground truth, the estimated mean and variance. The bottom row shows the histogram of the residuals and a Normal distribution with variance $\alpha$. We can make the posterior variance arbitrarily small by taking a small value for $\alpha$. However, this is misleading as the actual reconstruction will be heavily dependent on the noise. We can judge the appropriateness of the assumptions by looking at the residuals, which should be normally distributed with variance $\alpha$. We see that only for $\alpha = 1$ the residuals have the appropriate distribution.
```
````

```{code-cell}
:label: gaussian_example-cell
:tags: ["hide-cell"]

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300
from scipy.sparse import dia_matrix

# set random seed
np.random.seed(3)

# parameters
n = 100
sigma = 1
L = .1
alpha = [.1, 1, 10]

# grid
x = np.linspace(0,1,n)
x1,x2 = np.meshgrid(x,x)

# ground-truth and data
Sigma = np.exp(-np.abs(x1-x2)**2/(2*L**2))
u = np.random.multivariate_normal(np.zeros(n),Sigma)
f_delta = u + sigma*np.random.randn(n)

u_map = [0,0,0]
Sigma_map = [0,0,0]

for k in range(3):
    # MAP-estimate
    u_map[k] = np.linalg.solve(alpha[k]*np.eye(n) + Sigma,Sigma@f_delta)

    # covariance
    Sigma_map[k] = alpha[k]*np.linalg.inv(Sigma + alpha[k]*np.eye(n))@Sigma

# plot
r = np.linspace(-5,5,50)
fig, ax = plt.subplots(2,3)

for k in range(3):
    ax[0,k].plot(x,u,'k--',label='ground truth')
    ax[0,k].errorbar(x,u_map[k],yerr=np.sqrt(np.diag(Sigma_map[k])))
    ax[0,k].set_xlabel('x')
    ax[0,0].set_ylabel('u(x)')
    ax[0,k].set_title(r'$\alpha = $'+str(alpha[k]))

    ax[1,k].hist(u_map[k]-f_delta,bins=r,density=True)
    ax[1,k].plot(r,(1/np.sqrt(2*np.pi*alpha[k]))*np.exp(-(0.5/alpha[k])*r**2),'k--')
    ax[1,k].set_xlabel('r')
    ax[1,0].set_ylabel(r'$\pi$')

fig.set_figwidth(10)
fig.tight_layout()
plt.show()

```

In many practical applications, however, it may not be feasible to compute all the elements of the posterior covariance matrix as it typically involves solving the normal equations. Some useful properties of the covariance matrix may nevertheless be estimated with additional computations. When the posterior is not Gaussian, it may in some cases be usefully approximated by a Gaussian. A popular approach is to approximate the posterior locally around a given MAP estimate. Another approach is to employ sampling methods locally around the MAP estimate to at least generate some uncertainty information. Such methods are the topic of much current research, but we will not go in to further details in this course.


(sec-sampling)=
## Sampling

When the posterior is not Gaussian, we generally do not have explicit expressions for its mean and variance. An alternative is to generate samples $u_1, u_2, \ldots, u_N$ from the posterior and use these to estimate the properties we are interested in. For any function $g$ we have

$$\mathbb{E}\left[g(u)\,|\,f^\delta\right] = \int g(u)\pi_{\text{post}}(u|f^\delta)\mathrm{d}u \approx \frac{1}{N}\sum_{k=1}^N g(u_k).$$

By choosing $g$ appropriately we can estimate the mean, the variance, or the probability that $u$ lies in a given set. For independent samples, the error of such an estimate is proportional to $1/\sqrt{N}$, regardless of the dimension of $u$. This makes sampling an attractive alternative to evaluating the integral on a grid, which is not feasible in more than a few dimensions.

It remains to generate the samples. In this section we introduce two basic methods for this. Both construct a [Markov chain](https://en.wikipedia.org/wiki/Markov_chain), where each sample $u_{k+1}$ is obtained by randomly modifying the previous one. As a result the samples are not independent, so we need more of them to get the same accuracy.

### The Metropolis-Hastings algorithm

The first method proposes a new sample, and then decides whether to accept it by comparing the probability densities of the two.

```{admonition} Definition: *Metropolis-Hastings algorithm*
:class: important

Let $\pi$ be a probability density on $\mathbb{R}^n$, and let $q(v|u)$ be the density of a *proposal distribution* from which we can easily generate samples. Given $u_k$, the next sample is generated as follows:

1. Draw a proposal $v$ from $q(\cdot|u_k)$.
2. Compute the *acceptance probability*

$$a(v,u_k) = \min\left\{1, \frac{\pi(v)\,q(u_k|v)}{\pi(u_k)\,q(v|u_k)}\right\}.$$

3. With probability $a(v,u_k)$ we accept the proposal and set $u_{k+1} = v$. Otherwise, we set $u_{k+1} = u_k$.
```

Note that we only need to know $\pi$ up to a constant. This is very convenient in our setting, since the normalising constant of the posterior is usually not available. A popular choice is the *random walk* proposal $v = u_k + sw$, with $w \sim N(0,I)$ and $s > 0$ a given step size. In that case $q$ is symmetric and drops out of the acceptance probability. Proposals that increase the posterior density are then always accepted, while proposals that decrease it are only accepted some of the time. The following theorem shows that this produces samples from the correct distribution.

```{admonition} Theorem: *Stationary distribution of the Metropolis-Hastings algorithm*
:class: important

If $u_k$ is distributed according to $\pi$, then so is $u_{k+1}$.
```

```{admonition} Proof
:class: important, dropdown

The probability density of being at $u$, and subsequently moving to $v$ by accepting a proposal, is given by

$$\pi(u)\,q(v|u)\,a(v,u) = \min\left\{\pi(u)\,q(v|u), \pi(v)\,q(u|v)\right\}.$$

This expression does not change when we interchange $u$ and $v$. Hence, moving from $u$ to $v$ is as likely as moving from $v$ to $u$. This property is called [*detailed balance*](https://en.wikipedia.org/wiki/Detailed_balance). For any set $A \subset \mathbb{R}^n$, the probability of entering $A$ is thus equal to the probability of leaving it. When a proposal is rejected, we do not move at all. We conclude that the probability of finding $u_{k+1}$ in $A$ is equal to that of finding $u_k$ in $A$.
```

In practice, we cannot start with a sample from $\pi$. Under mild additional conditions, the distribution of $u_k$ converges to $\pi$ for any initial guess $u_0$. For the random walk proposal it suffices, for example, that $\pi$ is positive and continuous. It may take many iterations before we get close, however, so one usually discards the first part of the samples. This is called the *burn-in* period.

The choice of the step size $s$ is important. If it is very small, almost all proposals are accepted but the samples hardly change. If it is very large, we hardly accept any proposals. This becomes more problematic as the dimension of $u$ increases, because a random step is then very likely to end up in a region where the density is small.

### Langevin sampling

We can make better proposals by using the gradient of the density. This leads to the following iteration, which is known as the [*unadjusted Langevin algorithm*](https://en.wikipedia.org/wiki/Metropolis-adjusted_Langevin_algorithm):

```{math}
:label: langevin
u_{k+1} = u_k + \lambda\nabla\log\pi(u_k) + \sqrt{2\lambda}\,w_k, \quad w_k \sim N(0,I),
```

where $\lambda > 0$ is the step size. Without the last term, this is the gradient descent method for finding the MAP estimate, which we will discuss in [](./numerical_optimisation.md). The noise prevents the iterates from converging to the MAP estimate. Instead, they keep exploring the region around it.

It can be shown that the distribution of the iterates approaches $\pi$ if we let $\lambda \rightarrow 0$ and the number of iterations go to infinity. For a fixed step size, however, the samples have a slightly different distribution. We will study this for the normal distribution in the [exercises](#ex-langevin). The error can be removed by using {eq}`langevin` as proposal in the Metropolis-Hastings algorithm.

Like the Metropolis-Hastings algorithm, Langevin sampling does not require the normalising constant of the posterior. In fact, we only need the gradient of its logarithm, which for Gaussian noise with variance $\sigma^2$ is given by

$$\nabla\log\pi_{\text{post}}(u|f^\delta) = -\sigma^{-2}K^*(Ku - f^\delta) + \nabla\log\pi_{\text{prior}}(u).$$

This makes it possible to use a prior of which we only know this gradient. In [](./machine_learning.md) we will see that such a prior can be [learned from examples](#sec-denoisers).

````{admonition} Example: *A posterior with two modes*

Consider estimating $u \in \mathbb{R}$ from a noisy measurement of its square, $f^\delta = u^2 + \epsilon$, with $\epsilon \sim N(0,\sigma^2)$ and $u \sim N(0,1)$. The posterior is given by

$$\pi_{\text{post}}(u|f^\delta) = C \exp\left(-\frac{(u^2 - f^\delta)^2}{2\sigma^2} - \frac{u^2}{2}\right).$$

For $f^\delta = 1$ and small $\sigma$ this has two modes, close to $u = -1$ and $u = 1$. The MAP estimate gives one of these (or both), while the posterior mean is $0$ by symmetry. Neither of these is very informative by itself.

The results of both sampling methods are shown in {numref}`sampling_example`. When the step size is large enough to jump from one mode to the other, the samples represent the posterior well. For a small step size, we have to pass through the region between the modes, where the density is very small. As a result, the samples remain in a single mode for a long time. If we were to look at these samples only, we would not notice that there is another solution.

```{figure} #sampling_example-cell
:width: 600px
:label: sampling_example

An example of sampling from a posterior with two modes, for $f^\delta = 1$ and $\sigma = 0.25$. The top row shows the samples, the bottom row shows their histogram and the posterior density. We see that the Metropolis-Hastings algorithm with a small step size and Langevin sampling explore only one of the two modes.
```
````

```{code-cell} ipython3
:label: sampling_example-cell
:tags: [hide-cell]

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300

# set random seed
np.random.seed(1)

# data and noise level
f_delta = 1
sigma = 0.25

# logarithm of the posterior (up to a constant) and its gradient
logpost = lambda u : -(u**2 - f_delta)**2/(2*sigma**2) - u**2/2
grad = lambda u : -2*u*(u**2 - f_delta)/sigma**2 - u

# Metropolis-Hastings algorithm with random walk proposal
def metropolis_hastings(u0,s,N):
    u = np.zeros(N)
    u[0] = u0
    for k in range(N-1):
        v = u[k] + s*np.random.randn()
        accept = np.log(np.random.rand()) < logpost(v) - logpost(u[k])
        u[k+1] = v if accept else u[k]
    return u

# Langevin sampling
def langevin(u0,lmbda,N):
    u = np.zeros(N)
    u[0] = u0
    for k in range(N-1):
        u[k+1] = u[k] + lmbda*grad(u[k]) + np.sqrt(2*lmbda)*np.random.randn()
    return u

# generate samples
N = 5000
samples = {r'Metropolis-Hastings, $s = 2$': metropolis_hastings(1,2,N),
           r'Metropolis-Hastings, $s = 0.05$': metropolis_hastings(1,0.05,N),
           r'Langevin, $\lambda = 0.002$': langevin(1,0.002,N)}

# plot
x = np.linspace(-2,2,401)
post = np.exp(logpost(x))
post = post/(np.sum(post)*(x[1]-x[0]))

fig,ax = plt.subplots(2,3,sharey='row')
for k,(name,u) in enumerate(samples.items()):
    ax[0,k].plot(u,lw=.3)
    ax[0,k].set_title(name)
    ax[0,k].set_xlabel(r'$k$')
    ax[1,k].hist(u,bins=np.linspace(-2,2,81),density=True)
    ax[1,k].plot(x,post,'k--')
    ax[1,k].set_xlabel(r'$u$')
ax[0,0].set_ylim(-2,2)
ax[0,0].set_ylabel(r'$u_k$')
ax[1,0].set_ylabel(r'$\pi_{post}$')

fig.set_size_inches(10,6)
fig.tight_layout()
plt.show()
```

There are many more advanced sampling methods, which aim to reduce the number of iterations that are needed or to deal with multiple modes. Each iteration requires evaluating the forward operator, however, and many iterations are typically needed. For large-scale problems sampling thus remains much more expensive than computing the MAP estimate.

## Examples

Let's consider a few examples:

### Gaussian

With additive Gaussian noise with zero mean and variance $\sigma$, we express the measurements as

$$
f^\delta = Ku + \epsilon,
$$

where $\epsilon$ is normally distributed with zero mean and variance $\sigma^2 I$. Assuming that the $u_i$ are normally distributed with zero mean and unit variance we get

$$
\pi_{\text{post}}(u | f^{\delta}) = \exp\left(-\frac{1}{2\sigma^2}\|Ku - f^{\delta}\|_2^2 - \frac{1}{2}\|u\|_2^2\right),
$$

which we can re-write as

$$
\pi_{\text{post}}(u | f^{\delta}) = \exp\left(-\textstyle{\frac{1}{2}}\left((u-\mu_{\text{post}})^*\Sigma_{\text{post}}^{-1}(u-\mu_{\text{post}})\right)\right),
$$

with

$$
\mu_{\text{post}} = \left(\sigma^{-2}{K}^*\!K + I\right)^{-1}\left(\sigma^{-2}K^*\!f^\delta\right),
$$

and variance

$$
\Sigma_{\text{post}} = \left(\sigma^{-2}{K}^*\!K + I\right)^{-1}.
$$

It is not hard to show that this coincides with the solution of the Tikhonov least-squares solution with $\alpha = \sigma^2$. Indeed, the MAP estimate is obtained by solving

$$
\min_{u} \|{K}u - f\|_2^2 + \sigma^2\|u\|_2^2.
$$

An example is shown below.

```{code-cell} ipython3
:tags: ["hide-input"]

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300

# set random seed
np.random.seed(1)

# parameters
sigma = 1
mu = np.array([0,0])
Sigma = np.array([[1,0],[0,1]])
Sigma_inv = np.linalg.inv(Sigma)

# draw samples
u_true = np.random.multivariate_normal(mu,Sigma)
e = np.random.normal(0,sigma)
f_delta = u_true[0] + u_true[1] + e

# likelihood and prior
u1,u2 = np.meshgrid(np.linspace(-2,2,100),np.linspace(-2,2,100))

likelihood = np.exp(-0.5*(u1 + u2 - f_delta)**2/sigma**2)
prior = np.exp(-0.5*(u1 - mu[0])*(u1 - mu[0])*Sigma_inv[0,0])*np.exp(-(u1 - mu[0])*(u2 - mu[1])*Sigma_inv[0,1])*np.exp(-0.5*(u2 - mu[1])*(u2 - mu[1])*Sigma_inv[1,1])

# plot
fig,ax = plt.subplots(1,3,sharey=True)

ax[0].contourf(u1,u2,likelihood)
ax[0].set_xlabel(r'$u_1$')
ax[0].set_ylabel(r'$u_2$')
ax[0].set_aspect(1)
ax[0].set_title('Likelihood')

ax[1].contourf(u1,u2,prior)
ax[1].set_xlabel(r'$u_1$')
ax[1].set_aspect(1)
ax[1].set_title('Prior')

ax[2].contourf(u1,u2,likelihood*prior)
ax[2].set_xlabel(r'$u_1$')
ax[2].set_aspect(1)
ax[2].set_title('Posterior')

plt.figtext(0,0.1,r'Example with $K = (1,1)$ and $\sigma=1$.',{'fontsize':12})
plt.show()
```

### Laplace + uniform

If we assume Laplace noise with mean $\mu$ and parameter $\lambda$, and a uniform prior $u_i\in[a_i,b_i]$ we end up with

$$
\pi_{\text{post}}(u | f^\delta) = \exp\left(-\lambda^{-1}\|{K}u - f^{\delta} - \mu\|_1\right)\prod_i I_{[0,1]}\left(\frac{u_i-a_i}{b_i-a_i}\right),
$$

where $I[0,1]$ denotes the indicator function for the interval $[0,1]$. The corresponding MAP estimation problem is given by

$$
\min_{u\in B} \|{K}u - f^\delta - \mu\|_1,
$$

where $B = \{u \in \mathbb{R}^n \,|\, u_i \in [a_i,b_i]\,\, \text{for}\,\, i = 1,2,\ldots,n\}$. An example is shown below.

```{code-cell} ipython3
:tags: ["hide-input"]

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300

# set random seed
np.random.seed(1)

# parameters
mu = 5
lmbda = 2
a = np.array([1,0])
b = np.array([2,2])

# draw samples
u_true = np.array([np.random.uniform(a[0],b[0]),np.random.uniform(a[1],b[1])])
e = np.random.laplace(mu,lmbda)
f_delta = u_true[0] + u_true[1] + e

# likelihood and prior
u1,u2 = np.meshgrid(np.linspace(-5,5,100),np.linspace(-5,5,100))

likelihood = np.exp(-np.abs(u1 + u2 - f_delta - mu)/lmbda)
prior = (np.heaviside(u1-a[0],1)-np.heaviside(u1-b[0],1))*(np.heaviside(u2-a[1],1)-np.heaviside(u2-b[1],1))

# plot
fig,ax = plt.subplots(1,3,sharey=True)

ax[0].contourf(u1,u2,likelihood)
ax[0].set_xlabel(r'$u_1$')
ax[0].set_ylabel(r'$u_2$')
ax[0].set_aspect(1)
ax[0].set_title('Likelihood')

ax[1].contourf(u1,u2,prior)
ax[1].set_xlabel(r'$u_1$')
ax[1].set_aspect(1)
ax[1].set_title('Prior')

ax[2].contourf(u1,u2,likelihood*prior)
ax[2].set_xlabel(r'$u_1$')
ax[2].set_aspect(1)
ax[2].set_title('Posterior')

plt.figtext(0,0.1,r'Example with $K = (1,1)$, $mu=1$, $\lambda = 0.1$, $a = (1,0)$, $b=(2,2)$.',{'fontsize':12})
plt.show()

```

### Least-squares with positivity constraints

We let $f^\delta = Ku + \epsilon$, with $\epsilon$ normally distributed with zero mean and unit variance. In some cases it may not be natural to define prior information in terms of a probability density. For example, the prior information that $u_i \geq 0$ (all positive values are equally likely) does not have a corresponding probability density function associated with it. We may still add this prior in the Bayesian framework as

$$
\pi_{\text{prior}}(u) = \prod_i I_{[0,\infty)}(u_i).
$$

The corresponding variational problem is

$$
\min_{u \in \mathbb{R}_{\geq 0}^n} \|Ku - f^\delta\|_2^2.
$$

An example for a non-linear forward model is shown below.

```{code-cell} ipython3
:tags: ["hide-input"]

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300

# set random seed
np.random.seed(1)

# parameters
sigma = 1

# draw samples
f_delta = 1 + np.random.normal(0,sigma)

# likelihood and prior
u = np.linspace(-5,5,100)

likelihood = np.exp(-0.5*(u**2 - f_delta)**2/sigma**2)
prior = (u>0)

# plot
fig,ax = plt.subplots(1,3,sharey=True)

ax[0].plot(u,likelihood)
ax[0].set_xlabel(r'$u$')
ax[0].set_ylabel(r'$\pi(u)$')
ax[0].set_aspect(10)
ax[0].set_title('Likelihood')

ax[1].plot(u,prior)
ax[0].set_xlabel(r'$u$')
ax[1].set_aspect(10)
ax[1].set_title('Prior')

ax[2].plot(u,likelihood*prior)
ax[0].set_xlabel(r'$u$')
ax[2].set_aspect(10)
ax[2].set_title('Posterior')

plt.figtext(0,0.1,r'Example with $K(u) = u^2$, $f = 1$, $\sigma=1$.',{'fontsize':12})
plt.show()

```
### Poisson noise

We have seen that Poisson noise also plays an important role in many applications. In this case, we cannot model the noise as additive. Instead, we can view the observations $f_i^{\delta}$ as a stochastic variable having a Poisson distribution with parameter $\lambda_i = \left({K}u\right)_i$. This leads to

$$
\pi_{\text{data}}(u|f^{\delta}) = \prod_i \frac{ \left({K}u\right)_i^{f_i^\delta} }{f_i^\delta!}
\exp\left({-\left({K}u\right)_i}\right).
$$

The corresponding variational problem is

$$
\min_{u} \sum_{i=1}^m \left(\left({K}u\right)_i - f_i^{\delta}\ln\left({K}u\right)_i\right).
$$

An example of the corresponding posterior is shown below.

```{code-cell} ipython3
:tags: ["hide-input"]

import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
rc('text', usetex=True)
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300

# set random seed
np.random.seed(2)

# operator
u_true = np.array([1,1])
K = np.array([[1,1],[1,2]])

# draw sample
f = K.dot(u_true)
f_delta = np.random.poisson(K.dot(u_true))

# likelihood and prior
u1,u2 = np.meshgrid(np.linspace(0,5,100),np.linspace(0,5,100))

f1 = K[0,0]*u1 + K[0,1]*u2
f2 = K[1,0]*u1 + K[1,1]*u2
likelihood = ((f1**f_delta[0])*np.exp(-f1)/math.factorial(f_delta[0]))*((f2**f_delta[1])*np.exp(-f2)/math.factorial(f_delta[1]))

# plot
fig,ax = plt.subplots(1,1)

ax.contourf(u1,u2,likelihood)
ax.set_xlabel(r'$u_1$')
ax.set_ylabel(r'$u_2$')
ax.set_aspect(1)
ax.set_title('Likelihood')

plt.figtext(0.2,-0.1,r'Example with $K = \left(\begin{array}{cc} 1 & 1 \\ 1 & 2 \end{array}\right)$, $f^\delta = (1,3)$.',{'fontsize':12})
plt.show()

```

### Gaussian random fields

To include spatial correlations we can model $u$ as being normally distributed with mean $\mu$ and *covariance* $\Sigma_{\text{prior}}$. A popular choice is

$$
\Sigma_{\text{prior},ij} = \exp\left(-\frac{|i-j|^p}{pL^{p}}\right),
$$

where $L$ denotes the correlation length and $p$ is a parameter.

The corresponding variational form of the prior is

$$
-\log \pi_{\text{prior}}(u) = \|u\|_{\Sigma^{-1}_{\text{prior}}}^2.
$$

Examples of samples are shown below.

```{code-cell} ipython3
:tags: ["hide-input"]

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300

np.random.seed(2)

# grid
n = 100
x = np.linspace(0,1,n)
x1,x2 = np.meshgrid(x,x)

# mean and Covariance
mu = np.zeros(n)
Sigma = lambda L,p : np.exp(-np.abs(x1-x2)**p/(p*L))

# parameters
L = [.01,.1]
p = [1,2]

# plot
fig,ax = plt.subplots(2,2)

for i in range(2):
  for j in range(2):
    ax[i,j].plot(x,np.random.multivariate_normal(mu,Sigma(L[j],p[i])))
    title = '$L$ = '+str(L[j])+', $p$ = '+str(p[i])
    ax[i,j].set_title(title)
    ax[i,j].set_ylim([-4,4])
    ax[i,j].set_xlim([0,1])

ax[0,0].set_xticks([])
ax[0,1].set_xticks([])
plt.show()

```

## Exercises

+++

### Normal distribution


Consider a linear inverse problem

$$
Ku = f^{\delta},
$$

with $f^{\delta} = K\overline u + \epsilon$, where $\epsilon$ is drawn from a normal distribution with zero mean and covariance $\Sigma_{\text{noise}}$ and $\overline u$ is drawn from a normal distribution with mean $\mu_{\text{prior}}$ and covariance $\Sigma_{\text{prior}}$.

Show that the posterior distribution is Gaussian with mean

$$
\mu_{\text{post}} = \mu_{\text{prior}} + \left(K^*\Sigma_{\text{noise}}^{-1}K + \Sigma_{\text{prior}}^{-1}\right)^{-1}K^*\Sigma_{\text{noise}}^{-1}(f - K\mu_{\text{prior}}),
$$

and covariance

$$
\Sigma_{\text{post}} = \Sigma_{\text{prior}} - \Sigma_{\text{prior}}K^*\left(K\Sigma_{\text{prior}}K^* + \Sigma_{\text{noise}}\right)^{-1}K\Sigma_{\text{prior}}.
$$

Hint: The [Binomial inverse theorem](https://en.wikipedia.org/wiki/Woodbury_matrix_identity#Binomial_inverse_theorem) may come in handy.

```{admonition} Answer
:class: tip, toggle

The likelihood is a Gaussian with mean $Ku$ and covariance $\Sigma_{\text{noise}}$:

$$
\pi_{\text{likelihood}}(f^{\delta} | u) \propto \exp(-\textstyle{\frac{1}{2}}(Ku -
f^{\delta})^*\Sigma_{\text{noise}}^{-1}(Ku - f^\delta)).
$$

The prior is a Gaussian with mean $\mu_{\text{prior}}$ and covariance $\Sigma_{\text{prior}}$:

$$
\pi_{\text{prior}}(u) \propto \exp(-\textstyle{\frac{1}{2}}(u - \mu_{\text{prior}})^*\Sigma_{\text{prior}}^{-1}(u - \mu_{\text{prior}})).
$$

Forming the product gives

$$
\pi_{\text{post}}(u | f^{\delta}) \propto \exp(-\textstyle{\frac{1}{2}}(Ku - f^{\delta})^*\Sigma_{\text{noise}}^{-1}(Ku - f^\delta) -\textstyle{\frac{1}{2}}(u - \mu_{\text{prior}})^*\Sigma_{\text{prior}}^{-1}(u - \mu_{\text{prior}})).
$$

The goal is to write this as

$$
\pi_{\text{post}}(u | f^{\delta}) \propto \exp(-\textstyle{\frac{1}{2}}(u - \mu_{\text{post}})^*\Sigma_{\text{post}}^{-1}(u - \mu_{\text{post}})).
$$

Expanding terms in the exponential we get

$$
u^*(K^*\Sigma_{\text{noise}}^{-1}K + \Sigma_{\text{prior}}^{-1})u - 2u^*(K^*\Sigma_{\text{noise}}^{-1}f^\delta  + \Sigma_{\text{prior}}^{-1}\mu_{\text{prior}}) + \text{constants}.
$$

The goal is to rewrite this as

$$
u^*\Sigma_{\text{post}}^{-1}u - 2u^*\Sigma_{\text{post}}^{-1}\mu_{\text{post}} + \text{constants}.
$$

Hence:

$$
\Sigma_{\text{post}} = (K^*\Sigma_{\text{noise}}^{-1}K + \Sigma_{\text{prior}}^{-1})^{-1},
$$

and

$$
\mu_{\text{post}} = \Sigma_{\text{post}}(K^*\Sigma_{\text{noise}}^{-1}f^\delta  + \Sigma_{\text{prior}}^{-1}\mu_{\text{prior}}).
$$

Using the Binomial inverse theorem we find the desired expression for $\Sigma_{\text{post}}$. More algebraic manipulations yield the desired expression for $\mu_{\text{post}}$
```

+++

### Poisson noise

Consider a linear inverse problem $Ku = f^{\delta}$, where we assume that $f^{\delta}$ follows a Poisson distribution with mean $\overline f = K\overline{u}$.

* Show that the MAP estimate may be obtained by solving the following minimisation problem

$$
\min_u \sum_i \left(({K}u)_i - f_i^\delta\ln ({K}u)_i\right).
$$

* Assuming that both $\|f^{\delta} - \overline f\|_2$ and $\|u-\overline u\|_2$ are small, show that the log-likelihood function may be approximated as

$$
\sum_i \left(({K}u)_i - f_i^\delta\ln ({K}u)_i\right) \approx \|Ku - f^{\delta}\|_{\Sigma^{-1}}^2,
$$

where $\Sigma$ is a diagonal matrix with elements $1/\overline f_i$.

* In practice, we would replace $\overline f_i$ by $f_i^{\delta}$ for the covariance and thus approximate the Poisson map estimate as a weighted least-squares MAP estimate. Explain why this quadratic approximation makes sense heuristically.

```{admonition} Answer
:class: tip, toggle

The likelihood is a Poisson distribution with parameter $Ku$:

$$
\pi_{\text{likelihood}}(f^{\delta} | u) \propto \prod_{i} \frac{(Ku)_i^{f^{\delta}_i} e^{-(Ku)_i}}{f^{\delta}_i!}.
$$

Note that we have implicitly assumed some independence so that we can simply multiply univariate distributions with parameter $(Ku)_i$ to get the multivariate distribution. Taking the negative $\log$ and ignoring the constant term (that do not depend on $u$) we get the desired expression. The second and third questions are meant to show that in certain regimes, the Poisson distribution is well-approximated by a Gaussian with mean and variance given by the Poisson parameter. Hence, for the purpose of MAP estimation we can replace the Poisson likelihood by a Gaussian, and hence minimisation of a weighted least-squares problem. A derivation is given below.

Assuming $u$ is close to the ground truth, we consider a Taylor expansion of the $\ln$ term around $f^{\delta}$:

$$
\ln f_i \approx \ln f_i^\delta + \frac{(f_i - f^\delta)}{f^\delta} - \frac{(f_i - f_i^\delta)}{2(f_i^\delta)^2}.
$$

Plugging this in gives the desired expression.
```

+++

### MAP estimation

Consider the inverse problem

$$
Ku = f^{\delta},
$$

where

$$
Ku(x) = \int_0^1 u(x')e^{-d(x-x')^2} \mathrm{d}x',
$$

and

$$
f^{\delta} = K\overline{u} + \epsilon.
$$

Generate $\overline u \in \mathbb{R}^n$ as Gaussian random fields with mean zero and covariance

$$
\Sigma_{ij} = \exp\left(-\frac{|x_i-x_j|}{L}\right),
$$

and Gaussian noise, $\epsilon$, with zero mean and variance $\sigma$. An example is shown below.

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
```

```{code-cell} ipython3
def getK(n):
    h = 1/n;
    d = 1e3;
    x = np.linspace(h/2,1-h/2,n)
    xx,yy = np.meshgrid(x,x)
    K = np.exp(-d*(xx-yy)**2)

    return K,x
```

```{code-cell} ipython3
# parameters
n = 100
sigma = 1e-1
L = 1

# define forward operator
K,x = getK(n)

# define covariance matrix
Sigma = np.exp(-np.abs(np.outer(x,np.ones(n)) - np.outer(np.ones(n),x))/L)

# generate sample and data
u = np.random.multivariate_normal(np.zeros(n),Sigma)
noise = sigma*np.random.randn(n)
f = K@u + noise

# plot
plt.plot(x,u,label='ground truth')
plt.plot(x,f,label='data')
plt.xlabel('x')
plt.legend()
plt.show()
```

1. For varying correlation length $L$ and noise level $\sigma$, reconstruct the images using the regularised pseudo inverse of $K$.

2. Compute the MAP estimate from $\min_{u} \sigma^{-2}\|Ku - f^{\delta}\|_2^2 + \|u\|_{\Sigma^{-1}}^2$. Compare the reconstruction to the one obtained in 1.

3. What happens if you use two different covariance matrices for generating and reconstructing $u$?

+++

````{admonition} Answer
:class: tip, toggle

To study the difference, we'll consider solving the inverse problem using generalised Tikhonov

$$\min_u \| Ku - f \|^2 + \alpha \| R^{-1/2}u \|_2^2,$$

and compute the average (over random noise instances) error for various $\alpha$. The hypothesis is that using $R = \Sigma$ and $\alpha = \sigma^2$ gives the best results.

We let $n = 100$, $L = 1$, $\sigma = 10^{-1}$ and compute the error for $100$ random instances of the noise.
In figure {numref}`expected_error` we show the expected reconstruction error for various values of $\alpha$ and $L$. We can conclude that

* Using the actual underlying covariance does indeed lead to better results.
* The optimal $\alpha$ when using the true covariance matrix is indeed given by $\sigma^2$
* For large $\alpha$ it does not really matter which covariance matrix is used to regularise the problem
* For $\alpha = \sigma^2$ the error is slightly sensitive to $L$ with the smallest error being achieved at $L \approx 1$.

```{figure} #expected_error-cell
:width: 600px
:label: expected_error

Expected error as a function of $\alpha$.
```
````

```{code-cell} ipython3
:label: expected_error-cell
:tags: [hide-cell]

# forward operator
def getK(n):
    h = 1/n;
    d = 1e3;
    x = np.linspace(h/2,1-h/2,n)
    xx,yy = np.meshgrid(x,x)
    K = np.exp(-d*(xx-yy)**2)

    return K,x

# helper function
def recon(u,sigma,alpha,R,m):
    r"""
    Draw random noise with variance sigma_true
    and reconstruct using generalised Tikhonov regularisation min_u \|Ku - f\|^2 + alpha \|R^{-1/2}u\|_2^2
    """
    n = len(u)
    K,x = getK(n)

    urec = np.zeros((m,n))
    for k in range(m):
        noise = sigma*np.random.randn(n)
        f = K@u + noise
        urec[k] = np.linalg.solve(K.T@K + alpha*np.linalg.inv(R), K.T@f)

    error = np.mean(np.sum((urec - u)**2,axis=1))    
    return error,urec

# seed for reproducibility
np.random.seed(42)

# generate true image
n = 100
sigma = 1e-1
L = 1

K,x = getK(n)

Sigma = np.exp(-np.abs(np.outer(x,np.ones(n)) - np.outer(np.ones(n),x))/L)

u = np.random.multivariate_normal(np.zeros(n),Sigma)

# sampling settings
m = 100
alphas = np.linspace(1e-3,5e-2,50)

# Reconstruction using R = I
R = np.eye(n)
error1 = np.zeros(len(alphas))
for k in range(len(alphas)):
    error1[k],urec = recon(u,sigma,alphas[k],R,m)

# Reconstruction using R = Sigma
R = Sigma
error2 = np.zeros(len(alphas))
for k in range(len(alphas)):
    error2[k],urec = recon(u,sigma,alphas[k],R,m)

# Reconstruction as a function of L
Ls = np.linspace(.1,5,50)
alpha = sigma**2
error3 = np.zeros(len(Ls))
for k in range(len(Ls)):
    R = np.exp(-np.abs(np.outer(x,np.ones(n)) - np.outer(np.ones(n),x))/Ls[k])
    error3[k],urec = recon(u,sigma,alpha,R,m)

# Plot results
fig, ax = plt.subplots(nrows=1, ncols=2, sharey=True)

ax[0].semilogy(alphas,error1,label='$R = I$')
ax[0].semilogy(alphas,error2,label=r'$R = \Sigma_L, L=1$')
ax[0].set_xlabel(r'$\alpha$')
ax[0].set_ylabel('expected error')
ax[0].legend()

ax[1].semilogy(Ls,error3,label=r'$R = \Sigma_L, \alpha=\sigma^2$')
ax[1].set_xlabel(r'$L$')
ax[1].legend()

plt.show()
```

(ex-langevin)=
### Langevin sampling

We use Langevin sampling {eq}`langevin` to generate samples from the standard normal distribution on $\mathbb{R}$, for which $\nabla\log\pi(u) = -u$.

1. Show that if $u_k$ is normally distributed, then so is $u_{k+1}$. Give expressions for its mean and variance in terms of those of $u_k$.

2. Show that for $0 < \lambda < 2$ the mean converges to $0$ and the variance to $(1 - \lambda/2)^{-1}$. What happens for $\lambda \geq 2$? How does this relate to the convergence of gradient descent?

3. Verify this numerically for various $\lambda$. Then use the iteration as proposal in the Metropolis-Hastings algorithm. What do you notice?

````{admonition} Answer
:class: tip, dropdown

1. The iteration is given by $u_{k+1} = (1 - \lambda)u_k + \sqrt{2\lambda}\,w_k$, which is the sum of two independent, normally distributed random variables. Hence, $u_{k+1}$ is normally distributed. Denoting the mean and variance of $u_k$ by $\mu_k$ and $s_k$, we find

$$\mu_{k+1} = (1-\lambda)\mu_k, \quad s_{k+1} = (1-\lambda)^2s_k + 2\lambda.$$

2. For $0 < \lambda < 2$ we have $|1 - \lambda| < 1$, so $\mu_k \rightarrow 0$. The variance converges to the solution of $s = (1-\lambda)^2s + 2\lambda$, which is $s = 2\lambda/(2\lambda - \lambda^2) = (1 - \lambda/2)^{-1}$. The variance is thus overestimated, but tends to the correct value of $1$ as $\lambda \rightarrow 0$. For $\lambda \geq 2$ the variance grows without bound. This is the same condition as for gradient descent applied to $J(u) = \textstyle{\frac{1}{2}}u^2$, given by $u_{k+1} = (1-\lambda)u_k$, which only converges for $0 < \lambda < 2$.

3. The results are shown in {numref}`exercise_langevin`. The variance of the samples is in agreement with the expression we found. When using the Metropolis-Hastings algorithm, the variance is correct for all $\lambda$, even for $\lambda \geq 2$. For large $\lambda$, however, many of the proposals are rejected, so we need more samples to get an accurate estimate.

```{figure} #exercise_langevin-cell
:width: 500px
:label: exercise_langevin

Variance of the samples as a function of the step size, with and without the Metropolis-Hastings correction.
```
````

```{code-cell} ipython3
:label: exercise_langevin-cell
:tags: [hide-cell]

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 300

# set random seed
np.random.seed(1)

# Langevin sampling for the standard normal distribution, running M chains in parallel
def langevin(lmbda,niter,M,correct=False):
    logpi = lambda u : -u**2/2
    logq = lambda v,u : -(v - (1-lmbda)*u)**2/(4*lmbda) # density of proposing v, given u
    u = np.zeros(M)
    for k in range(niter):
        v = (1-lmbda)*u + np.sqrt(2*lmbda)*np.random.randn(M)
        if correct:
            loga = logpi(v) + logq(u,v) - logpi(u) - logq(v,u)
            v = np.where(np.log(np.random.rand(M)) < loga,v,u)
        u = v
    return u

# plot
niter = 500
M = 20000
lmbda = np.linspace(.1,1.8,18)
l = np.linspace(.01,1.8,100)

fig,ax = plt.subplots(1,1)
ax.plot(l,1/(1-l/2),'k--',label=r'$(1 - \lambda/2)^{-1}$')
ax.plot(lmbda,[np.var(langevin(li,niter,M)) for li in lmbda],'o',label='Langevin')
ax.plot(lmbda,[np.var(langevin(li,niter,M,correct=True)) for li in lmbda],'s',label='with Metropolis-Hastings')
ax.set_xlabel(r'$\lambda$')
ax.set_ylabel('variance')
ax.legend()
plt.show()
```

## Assignments

### Sampling from the posterior

In this assignment we sample from the posterior for the deconvolution problem from the exercise on MAP estimation, with $n = 50$, $L = 1$ and $\sigma = 0.1$. We assume that $u$ is normally distributed with mean zero and covariance $\Sigma$, as defined in that exercise.

1. Compute the posterior mean and covariance, using the expressions from the exercise on the normal distribution.
2. Implement the Metropolis-Hastings algorithm with a random walk proposal, and Langevin sampling. How do you choose the step sizes? Can you relate the largest possible step size for Langevin sampling to the eigenvalues of the posterior covariance matrix?
3. Compare the mean and variance of the samples to the exact ones. How many samples do you need to get a good estimate? How can you decide this when the exact values are not available?
4. Replace the prior by one that is not Gaussian, for which there is no explicit expression for the posterior mean. For example, you can penalise the differences $|u_{i+1} - u_i|$ to favour signals with jumps. How do the uncertainties compare to those for the Gaussian prior? What do you do when the logarithm of the prior is not differentiable?
