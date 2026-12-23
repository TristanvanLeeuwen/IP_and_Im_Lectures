# Welcome to Inverse Problems and Imaging

```{note}
This is version 2 of the lecture notes, last updated on 23 December 2026.
```

In these lectures we introduce basic concepts related to inverse problems and visit various viewpoints on inverse problems. The main recurring themes are

* Modelling -- *how do we formulate a real-world problem in the language of mathematics*
* Analysis -- *is the corresponding mathematical problem well-posed*
* Solution strategies -- *how do we solve the problem numerically*
* Applications -- *where do inverse problems arise*

Each chapter contains exercises, assignments and example code in Python. The exercises allow you to practice with the basic concepts and techniques introduced in the chapter. Hints and answers to the exercises are provided in dropdown boxes. The assignments are more challenging and open-ended. They require you to integrate concepts and techniques learned in the course.

To get familiar with Python, we highly recommend [these lecture notes](https://scipy-lectures.org/).

## A tour through the book in ten lectures

* **Lecture one - [What is an inverse problem?](./what_is)** In this lecture we give an overview of the course and introduce the basic nomenclature.
* **Lecture two - [Discrete inverse problems](./discrete_ip_regularization).** In this lecture we treat linear inverse problems in $\mathbb{R}^n$. It introduces most of the basic concepts that will be treated in more generality later.
* **Lecture three - Application: [Image processing](./image_processing).** In this lecture we give an overview of inverse problems arising in various imaging applications like microscopy.
* **Lecture four - [Inverse problems in function spaces](ip_function_spaces).** Here, we treat the concepts of the previous lectures in a more general setting.
* **Lecture five - [A statistical perspective](./statistical_perspective).** We revisit the finite-dimensional setting of lecture two and introduce a statistical (Bayesian) perspective on inverse problems.
* **Lecture six - Application: [Computed Tomography](tomography).** In this lecture, we treat the tomographic inverse problem, which arises in various applications ranging from electron microscopy to medical imaging.
* **Lecture seven - [Variational formulations](variational_formulations).** In this lecture we treat well-posedness and optimality conditions of variational problems arising in inverse problems.
* **Lecture eight - [Numerical optimisation](numerical_optimisation).** In this lecture we discuss various methods for solving variational problems.
* **Lecture nine - Application: [Wavefield imaging](wavefield_imaging).** In this lecture we discuss various inverse problems involving the wave equation.
* **Lecture ten - [Machine learning for imaging](./machine_learning).** In this final lecture we discuss the use of machine learning to solve inverse problems in imaging.

## Using the notes

Do you want to use these notes to teach a class on inverse problems or for self-study?
Please go ahead! These lecture notes are freely available and may be distributed and modified under a [CC BY-NC 4.0](http://creativecommons.org/licenses/by-nc/4.0/) licence.

## Contributing to the notes  

Did you spot a mistake? Do you want clarify something or add an example or exercise? Click the Github logo at the top of the page to suggest edits! All files are written in [MyST Markdown](https://jupyterbook.org/reference/cheatsheet.html).

## Acknowledgements

Special thanks to Sven Dummer for proofreading and suggesting corrections. The outline of the chapter on [machine learning](./machine_learning) is based on a lecture by Sven Dummer and Christoph Brune.

We also thank the following people for contributing corrections and improvements via GitHub: [`Arnoudbakker`](https://github.com/Arnoudbakker), [`Ava99999`](https://github.com/Ava99999), Kanishk Bhatia, Stefanos Ioannou, Alex Minos, [`nimgould`](https://github.com/nimgould), Oisín Nolan, Thiago Quinelato, Walter Simson and [`tejasziegler`](https://github.com/tejasziegler).

[Claude](https://claude.ai), an AI model developed by Anthropic, was used in preparing version 2 of these notes. In particular, it assisted in drafting the chapter on machine learning and several proofs and examples in the chapter on [variational formulations](./variational_formulations), in editing the text, and in the technical set-up of the website. The authors have proofread all of this material and are responsible for any remaining errors.
