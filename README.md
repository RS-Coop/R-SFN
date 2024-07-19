# Regularized Saddle-Free Newton: 

### [arXiv]() | [some other link]()

[Cooper Simpson](https://rs-coop.github.io/), [Stephen Becker](https://amath.colorado.edu/faculty/becker/)

Submitted to [SIAM Journal on Optimization (SIOPT)](https://www.siam.org/publications/journals/siam-journal-on-optimization-siopt)

A Julia implementation of the R-SFN algorithm: a second-order method for unconstrained non-convex optimization. To that end, we consider a problem of the following form
$$\min_{\mathbf{x}\in \mathbb{R}^n}f(\mathbf{x})$$
where $f:\mathbb{R}^n\to\mathbb{R}$ is a twice continuously differentiable function. Each iteration applies an update of the following form:
$$\mathbf{x}^{(k+1)} = \mathbf{x}^{(k)}-\Big(\big(\nabla^2f(\mathbf{x}^{(k)})\big)^2+\lambda^{(k)}\mathbf{I}\Big)^{-1/2} \nabla f(\mathbf{x}^{(k)})$$
where the regularization term is $\lambda^{(k)}\propto||\nabla^2f(\mathbf{x}^{(k)})||$. The matrix inverse square root is computed via a quadrature approximation of the following integral:
$$\mathbf{A}^{-1/2}=\frac{2}{\pi}\int_{0}^{\infty}\big(t^2\mathbf{I}+\mathbf{A}\big)^{-1}\ dt$$
where $\mathbf{A}\in\mathbb{R}^{n\times n}$ has strictly positive spectrum, i.e $\sigma(\mathbf{A})\subset\mathbb{R}_{+ +}$.

## Abstract

## License & Citation
All source code is made available under an MIT license. You can freely use and modify the code, without warranty, so long as you provide attribution to the authors. See `LICENSE` for the full text.

Our work can be cited using the bibtex entry in `CITATION`.

## Usage

### Repository Structure

### Environment Setup

### Data Acquisition

### Running Experiments