# Malthusian Toner-Tu model: relaxation to the ordered state in two dimensions

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adachi24/malthusian-toner-tu-relaxation/blob/main/example.ipynb)

Minimal finite-difference code for the two-dimensional Malthusian Toner-Tu model, accompanying the paper

> K. Adachi, N. Chikami, M. Ikeda, and K. Taniguchi,
> *Global existence and asymptotic stability of the ordered state for the Malthusian Toner-Tu model* (in preparation).

The code integrates the perturbation of the uniformly ordered state (system (P) of the paper) on a periodic box,
with the same discretization as the numerical section of the paper, and produces a GIF movie of the two components
$u_1$ and $u_2$ of the perturbation and log-log plots of their norms compared with the decay rates of the theorem.

![Movie with the default parameters](movie_example.gif)

Default run (Gaussian data, $\lambda = 10$, $L = 256$). Left: $u_1$, the component orthogonal to the ordered direction
$\boldsymbol{e}_2$ (vertical axis). Right: $u_2$, the component along $\boldsymbol{e}_2$. The frames are uniform in
$\log_{10} t$ for $0.2 \le t \le 2000$, and the color range is rescaled in every frame.

![Norms with the default parameters](movie_example_norms.png)

$L^2$ and $L^\infty$ norms of $u_1$ (red) and $u_2$ (blue) in the default run, with the decay rates of the theorem (dotted).
The dip of $\|u_2\|$ near $t = 1$ marks the change of sign of $u_2$.

## Model

The Malthusian Toner-Tu model for the velocity field $\boldsymbol{v}(t, x) \in \mathbb{R}^2$ is

$$
\partial_t \boldsymbol{v} + \lambda (\boldsymbol{v} \cdot \nabla) \boldsymbol{v}
= \alpha \boldsymbol{v} - \beta |\boldsymbol{v}|^2 \boldsymbol{v} + D \Delta \boldsymbol{v},
$$

whose uniformly ordered states are the constants $\boldsymbol{v}_S = \sqrt{\alpha/\beta}\, \boldsymbol{e}$ with $|\boldsymbol{e}| = 1$.
After the normalization $\alpha = \beta = D = 1$ and a rotation, $\boldsymbol{v}_S = \boldsymbol{e}_2 = (0, 1)$.
In the frame moving with velocity $\lambda \boldsymbol{e}_2$, the perturbation
$\boldsymbol{u}(t, x) = \boldsymbol{v}(t, x + \lambda t \boldsymbol{e}_2) - \boldsymbol{e}_2 = (u_1, u_2)$ solves

$$
\begin{aligned}
\partial_t u_1 - \Delta u_1 &= -\lambda (\boldsymbol{u} \cdot \nabla) u_1 - (2 u_2 + |\boldsymbol{u}|^2) u_1, \\
\partial_t u_2 - \Delta u_2 + 2 u_2 &= -\lambda (\boldsymbol{u} \cdot \nabla) u_2 - |\boldsymbol{u}|^2 - (2 u_2 + |\boldsymbol{u}|^2) u_2,
\end{aligned}
$$

with initial data $\boldsymbol{u}(0) = \boldsymbol{\varphi} = \boldsymbol{v}_0 - \boldsymbol{e}_2$; this is the system solved by the code.
The component $u_1$ orthogonal to the ordered direction has no damping term, whereas the component $u_2$ along it is damped
by the term $+2 u_2$. For small initial data in $L^1 \cap L^q$ with $q > 2$, the paper proves global existence and,
for every $1 \le r \le \infty$,

$$
\|u_1(t)\|_{L^r} \lesssim t^{-(1 - 1/r)}, \qquad \|u_2(t)\|_{L^r} \lesssim t^{-(2 - 1/r)}.
$$

## Numerical method

As in the numerical section of the paper:

- periodic box $[0, L)^2$ with grid spacing 1, five-point Laplacian, second-order central differences for the
  convection term, and the explicit Euler scheme with time step `dt` (default 0.05);
- initial data $\varphi_1 = \varphi_2 = \varphi_0(x - x_c)$ with $x_c$ the center of the box, where
  $\varphi_0(x) = h\, e^{-|x|^2 / (2 \sigma^2)}$ (`init='gaussian'`) or
  $\varphi_0(x) = h\, (1 + |x|^2 / \sigma^2)^{-a/2}$ (`init='power'`, decaying like $|x|^{-a}$);
  the paper uses $(h, \sigma) = (0.5, 5)$ for the Gaussian data and $(h, \sigma) = (10^{-3}, 5)$, $a \in \{0.5, 3\}$ for the power-law data;
- discrete $L^r$ norms on the grid.

The Gaussian data and the power-law data with $a > 2$ belong to the class $L^1 \cap L^q$ of the theorem
(the smallness condition is not verified); the power-law data with $a \le 2$ do not, and the notebook draws no
reference lines for them.

To suppress finite-size effects, keep `t_max` well below $L^2/16$, at which the diffusion length $\sqrt{4t}$ reaches half the box.
For $\lambda \neq 0$ the pattern drifts in the $+x_1$ direction; in the last frames of the default movie it re-enters the box from the left.

The time stepping uses [numba](https://numba.pydata.org/) when it is installed and plain numpy otherwise.
The computation time is proportional to $L^2\, t_{\max} / \mathrm{dt}$.

## Files

- `mtt.py`: solver and output functions (`initial_data`, `frame_times`, `simulate`, `make_movie`, `plot_norms`, `decay_exponents`).
- `example.ipynb`: example workflow (parameters, simulation, movie, norm plots).
- `movie_example.gif`, `movie_example_norms.png`: output of the default run.

## Usage

**Google Colab.** Open the notebook with the badge above and choose *Runtime > Run all*; the parameters are set in the second code cell.
The movie and the norm plots are saved as `movie.gif` and `movie_norms.png`.

**Python.**

```python
import matplotlib.pyplot as plt
from mtt import initial_data, frame_times, simulate, make_movie, plot_norms, decay_exponents

phi1, phi2 = initial_data(256, 'gaussian', h=0.5, sigma=5.0)
times = frame_times(2000.0, n_frames=100, spacing='log')         # or spacing='linear'
res = simulate(phi1, phi2, lam=10.0, dt=0.05, times=times)
make_movie(res, 'movie.gif', clim='frame')                       # u_1 (left) and u_2 (right)
plot_norms(res, 'L2')                                            # 'L1', 'L2' or 'Linf', with the rates of the theorem
plt.show()
print(decay_exponents(res, 'L2'))                                # slopes of log||u_i|| vs log t over the last decade
```

`simulate` returns a dictionary with the output times `res['t']`, the fields `res['u1']`, `res['u2']` (shape `(n_t, L, L)`),
and the norms `res['norms'][key][field]` (`key` in `'L1'`, `'L2'`, `'Linf'`; `field` in `'u1'`, `'u2'`).
Any pair of `L x L` arrays can be passed as initial data.

The parameters set in the second code cell of the notebook are listed below; the functions take arguments of the same
names, except that `init` is the argument `kind` of `initial_data`.

| Parameter | Meaning | Default |
| --- | --- | --- |
| `L` | box size (grid spacing 1) | 256 |
| `lam` | coefficient $\lambda$ of the convection term | 10 |
| `dt` | time step, at most 0.2 | 0.05 |
| `init`, `h`, `sigma`, `a` | type, amplitude, width, and decay power of the initial data | `'gaussian'`, 0.5, 5, 3 |
| `t_max`, `n_frames` | final time and number of frames | 2000, 100 |
| `spacing` | `'log'`: frames uniform in $\log_{10} t$ from `t_min`; `'linear'`: uniform in $t$ from $t = 0$ | `'log'` |
| `t_min` | first frame for `spacing='log'` | 0.2 |
| `clim` | color range of the movie: `'frame'` (rescaled in every frame) or `'fixed'` (fixed at $t = t_{\max}/10$; earlier frames saturate) | `'frame'` |
