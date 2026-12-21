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

*To be written: learning a reconstruction map directly from training pairs of data and images.*

### Pre- and post-processing

*To be written: networks that correct the data before, or the image after, a classical reconstruction.*

### Fully learned reconstruction: AUTOMAP

*To be written: learning the entire map from data to image.*

## Generative models

*To be written: learning a probability distribution over images and using it for uncertainty quantification. Builds on [](./statistical_perspective.md).*

## Learned regularisers

*To be written: learning the regularisation functional of a variational formulation from data. Builds on [](./variational_formulations.md).*

## Plug-and-play priors

*To be written: using a learned denoiser in place of a proximal operator. Builds on [](./numerical_optimisation.md).*

## Unrolled and learned iterative methods

*To be written: turning a fixed number of iterations of an optimisation method into a network with learned parameters. Builds on [](./numerical_optimisation.md).*

## Exercises

*To be written.*

## Assignments

*To be written.*
