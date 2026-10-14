"""Minimal finite-difference solver for the perturbation of the uniformly ordered state of the
two-dimensional Malthusian Toner-Tu model.

Model
-----
After the normalization alpha = beta = D = 1, the ordered state v_S = e_2 = (0, 1), and the
Galilean transform u(t, x) = w(t, x + lambda t e_2) of the perturbation w = v - e_2, the
perturbation u = (u_1, u_2) solves

    d_t u_1 - Lap u_1         = -lambda (u . grad) u_1 - (2 u_2 + |u|^2) u_1,
    d_t u_2 - Lap u_2 + 2 u_2 = -lambda (u . grad) u_2 - |u|^2 - (2 u_2 + |u|^2) u_2,

where u_1 is the component orthogonal to the ordered direction (horizontal component)
and u_2 is the component along the ordered direction (vertical component).

Numerics
--------
Periodic box [0, L)^2 with grid spacing 1, five-point Laplacian, second-order central
differences for the convection term, and the explicit Euler scheme with time step dt.
Arrays are indexed as u[i, j] with i <-> x_1 and j <-> x_2.  Norms are the discrete L^r
norms on the grid.

Dependencies: numpy, matplotlib (with Pillow); numba is optional but recommended.
"""
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.ticker import ScalarFormatter

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

__all__ = ['initial_data', 'frame_times', 'simulate', 'make_movie', 'plot_norms',
           'decay_exponents', 'HAVE_NUMBA']

NORM_KEYS = ('L1', 'L2', 'Linf')
DT_MAX = 0.2  # linear stability limit (small u) of the explicit Euler scheme: |1 - dt (8 + 2)| <= 1 for the u_2 equation
_COLORS = {'u1': '#c0392b', 'u2': '#1f5fa8'}


# ----------------------------------------------------------------------------- initial data
def initial_data(L, kind='gaussian', h=0.5, sigma=5.0, a=3.0):
    """Initial data phi_1 = phi_2 = phi_0(x - x_c) centered at the box center x_c.

    kind='gaussian':  phi_0(x) = h exp(-|x|^2 / (2 sigma^2))
    kind='power':     phi_0(x) = h (1 + |x|^2 / sigma^2)^(-a/2)   (decays like |x|^{-a})

    Returns the pair (phi_1, phi_2) of L x L arrays.
    """
    x = np.arange(L, dtype=float) - L//2
    X1, X2 = np.meshgrid(x, x, indexing='ij')
    r2 = X1**2 + X2**2
    if kind == 'gaussian':
        phi0 = h*np.exp(-r2/(2*sigma**2))
    elif kind == 'power':
        phi0 = h*(1 + r2/sigma**2)**(-a/2)
    else:
        raise ValueError("kind must be 'gaussian' or 'power'")
    return phi0.copy(), phi0.copy()


def frame_times(t_max, n_frames=100, spacing='log', t_min=0.2):
    """Output times of the frames: uniform in t ('linear', from t = 0) or in log10 t ('log', from t = t_min).

    With the default t_min = 0.2 the log-spaced movie of the Gaussian data shows u_2 while it is still
    positive and its change of sign around t = 1.
    """
    if spacing == 'linear':
        return np.linspace(0.0, t_max, n_frames)
    if spacing == 'log':
        if t_min <= 0 or t_min >= t_max:
            raise ValueError('log spacing needs 0 < t_min < t_max')
        return np.logspace(np.log10(t_min), np.log10(t_max), n_frames)
    raise ValueError("spacing must be 'linear' or 'log'")


# ----------------------------------------------------------------------------- time stepping
def _step_numpy(u1, u2, lam, dt, n_steps):
    """n_steps explicit Euler steps (in place); periodic shifts via np.roll."""
    for _ in range(n_steps):
        u1p, u1m = np.roll(u1, -1, axis=0), np.roll(u1, 1, axis=0)  # u_1(x_1 +- 1, x_2)
        u1q, u1r = np.roll(u1, -1, axis=1), np.roll(u1, 1, axis=1)  # u_1(x_1, x_2 +- 1)
        u2p, u2m = np.roll(u2, -1, axis=0), np.roll(u2, 1, axis=0)
        u2q, u2r = np.roll(u2, -1, axis=1), np.roll(u2, 1, axis=1)
        lap1 = u1p + u1m + u1q + u1r - 4*u1
        lap2 = u2p + u2m + u2q + u2r - 4*u2
        adv1 = u1*(u1p - u1m)/2 + u2*(u1q - u1r)/2  # (u . grad) u_1
        adv2 = u1*(u2p - u2m)/2 + u2*(u2q - u2r)/2  # (u . grad) u_2
        usq = u1*u1 + u2*u2
        c = 2*u2 + usq
        f1 = lap1 - lam*adv1 - c*u1
        f2 = lap2 - 2*u2 - lam*adv2 - usq - c*u2
        u1 += dt*f1
        u2 += dt*f2


if HAVE_NUMBA:
    @njit
    def _step_numba(u1, u2, f1, f2, lam, dt, n_steps):
        """Same scheme as _step_numpy, as explicit loops compiled by numba."""
        L1, L2 = u1.shape
        for _ in range(n_steps):
            for i in range(L1):
                ip = i + 1 if i + 1 < L1 else 0
                im = i - 1 if i > 0 else L1 - 1
                for j in range(L2):
                    jp = j + 1 if j + 1 < L2 else 0
                    jm = j - 1 if j > 0 else L2 - 1
                    a = u1[i, j]
                    b = u2[i, j]
                    lap1 = u1[ip, j] + u1[im, j] + u1[i, jp] + u1[i, jm] - 4*a
                    lap2 = u2[ip, j] + u2[im, j] + u2[i, jp] + u2[i, jm] - 4*b
                    adv1 = a*(u1[ip, j] - u1[im, j])/2 + b*(u1[i, jp] - u1[i, jm])/2
                    adv2 = a*(u2[ip, j] - u2[im, j])/2 + b*(u2[i, jp] - u2[i, jm])/2
                    usq = a*a + b*b
                    c = 2*b + usq
                    f1[i, j] = lap1 - lam*adv1 - c*a
                    f2[i, j] = lap2 - 2*b - lam*adv2 - usq - c*b
            for i in range(L1):
                for j in range(L2):
                    u1[i, j] += dt*f1[i, j]
                    u2[i, j] += dt*f2[i, j]


def _norms(u):
    return {'L1': np.sum(np.abs(u)), 'L2': np.sqrt(np.sum(u*u)), 'Linf': np.max(np.abs(u))}


def simulate(phi1, phi2, lam=10.0, dt=0.05, times=None, backend=None, verbose=True):
    """Integrate the perturbation system from (phi_1, phi_2) and record the fields at the given times.

    Parameters
    ----------
    phi1, phi2 : (L, L) arrays       initial data (see initial_data)
    lam        : float               coefficient lambda of the convection term
    dt         : float               time step (0 < dt <= 0.2 is required for stability; large lam or
                                     amplitudes need a smaller dt)
    times      : 1d array            output times (default frame_times(2000.0)); each is rounded to a
                                     multiple of dt, and times that round to the same step are merged
    backend    : None|'numba'|'numpy'  None picks numba when available
    verbose    : bool                print progress

    Returns a dict with keys 't' (output times), 'u1', 'u2' (float32 arrays of shape (n_t, L, L) with
    n_t <= len(times)), 'norms' (norms[key][field] for key in 'L1', 'L2', 'Linf' and field in 'u1', 'u2'),
    'L', 'lam', 'dt', 'backend', 'wall_time'.
    """
    u1 = np.array(phi1, dtype=np.float64, order='C')
    u2 = np.array(phi2, dtype=np.float64, order='C')
    if u1.shape != u2.shape or u1.ndim != 2 or u1.shape[0] != u1.shape[1]:
        raise ValueError('phi1 and phi2 must be square arrays of the same shape')
    L = u1.shape[0]
    if not 0 < dt <= DT_MAX:
        raise ValueError(f'dt must satisfy 0 < dt <= {DT_MAX} for the explicit scheme to be stable '
                         '(five-point Laplacian and mass term 2 u_2: |1 - 10 dt| <= 1)')
    if times is None:
        times = frame_times(2000.0)
    steps = np.unique(np.rint(np.asarray(times, dtype=float)/dt).astype(int))
    if steps[0] < 0:
        raise ValueError('times must be non-negative')
    if steps[-1]*dt > L**2/16:
        print(f'Warning: the diffusion length reaches half the box at t ~ L^2/16 = {L**2/16:.3g}; '
              'later times are affected by the periodic boundary')
    if backend is None:
        backend = 'numba' if HAVE_NUMBA else 'numpy'
    if backend not in ('numba', 'numpy'):
        raise ValueError("backend must be None, 'numba' or 'numpy'")
    if backend == 'numba' and not HAVE_NUMBA:
        raise ValueError('numba is not available')
    if backend == 'numba':
        f1, f2 = np.empty_like(u1), np.empty_like(u2)
        _step_numba(u1, u2, f1, f2, 0.0, 0.0, 0)  # trigger the compilation before timing

    n_t = len(steps)
    out = {'t': steps*dt, 'u1': np.empty((n_t, L, L), dtype=np.float32),
           'u2': np.empty((n_t, L, L), dtype=np.float32),
           'norms': {k: {'u1': np.empty(n_t), 'u2': np.empty(n_t)} for k in NORM_KEYS},
           'L': L, 'lam': float(lam), 'dt': float(dt), 'backend': backend}
    if verbose:
        print(f'L = {L}, lambda = {lam:g}, dt = {dt:g}, {steps[-1]} steps up to t = {steps[-1]*dt:g} '
              f'({n_t} frames, backend: {backend})')
    t0 = time.time()
    done = 0
    next_report = 0.1
    for k, s in enumerate(steps):
        n = int(s - done)
        if n > 0:
            if backend == 'numba':
                _step_numba(u1, u2, f1, f2, float(lam), float(dt), n)
            else:
                _step_numpy(u1, u2, float(lam), float(dt), n)
            done = s
        out['u1'][k] = u1
        out['u2'][k] = u2
        for key, val in _norms(u1).items():
            out['norms'][key]['u1'][k] = val
        for key, val in _norms(u2).items():
            out['norms'][key]['u2'][k] = val
        if not np.isfinite(out['norms']['Linf']['u1'][k]) or not np.isfinite(out['norms']['Linf']['u2'][k]):
            raise FloatingPointError(f'the solution blew up before t = {s*dt:g}; reduce dt (large lam or amplitudes '
                                     'need a smaller time step) or the amplitude')
        if verbose and steps[-1] > 0 and s/steps[-1] >= next_report:
            print(f'  t = {s*dt:.4g} ({100*s/steps[-1]:.0f}%, {time.time() - t0:.1f} s)')
            next_report = np.floor(s/steps[-1]*10 + 1)/10
    out['wall_time'] = time.time() - t0
    if verbose:
        print(f'done in {out["wall_time"]:.1f} s')
    return out


# ----------------------------------------------------------------------------- output
def _max_abs(u):
    v = float(np.max(np.abs(u)))
    return v if v > 0 else 1.0


def make_movie(res, filename='movie.gif', clim='frame', t_ref=None, fps=10, dpi=100, cmap='RdBu_r'):
    """Write a GIF with u_1 (left) and u_2 (right) at the recorded times.

    clim='frame': symmetric color range set by max|u_i| of the current frame (shows the shape at all times).
    clim='fixed': symmetric color range set by max|u_i| of the frame closest to t_ref (default: the final
                  time divided by 10), as in the snapshots of the paper; earlier frames saturate (arrows on
                  the color bars) and later frames fade, which shows the decay of the amplitude.
    """
    if clim not in ('frame', 'fixed'):
        raise ValueError("clim must be 'frame' or 'fixed'")
    t, L = res['t'], res['L']
    fields = [(r'$u_1$ (orthogonal to $\mathbf{e}_2$)', res['u1']), (r'$u_2$ (along $\mathbf{e}_2$)', res['u2'])]
    k_ref = int(np.argmin(np.abs(t - (t[-1]/10 if t_ref is None else t_ref))))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), constrained_layout=True)
    ims = []
    for ax, (name, u) in zip(axes, fields):
        vmax = _max_abs(u[0] if clim == 'frame' else u[k_ref])
        extend = 'neither'
        if clim == 'fixed':
            over, under = bool(np.max(u) > vmax), bool(np.min(u) < -vmax)
            extend = {(True, True): 'both', (True, False): 'max', (False, True): 'min', (False, False): 'neither'}[(over, under)]
        im = ax.imshow(u[0].T, origin='lower', cmap=cmap, vmin=-vmax, vmax=vmax, extent=[0, L, 0, L])
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
        ax.set_title(name)
        cbar = fig.colorbar(im, ax=ax, shrink=0.9, extend=extend)
        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((-2, 2))
        cbar.formatter = fmt
        cbar.update_ticks()
        ims.append(im)
    title = fig.suptitle(f'$t = {t[0]:.4g}$' + rf'  ($\lambda = {res["lam"]:g}$, $L = {L}$)')
    fig.canvas.draw()               # lay out the axes, color bars and title once ...
    fig.set_layout_engine('none')   # ... and keep this layout for all frames (much faster)

    def update(k):
        for im, (_, u) in zip(ims, fields):
            im.set_data(u[k].T)
            if clim == 'frame':
                v = _max_abs(u[k])
                im.set_clim(-v, v)
        title.set_text(f'$t = {t[k]:.4g}$' + rf'  ($\lambda = {res["lam"]:g}$, $L = {L}$)')
        return ims

    ani = FuncAnimation(fig, update, frames=len(t), blit=False)
    ani.save(filename, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return filename


_THEORY = {'L1': (0.0, 1.0), 'L2': (0.5, 1.5), 'Linf': (1.0, 2.0)}  # decay exponents of (u_1, u_2)
_FRAC = {0.0: '0', 0.5: '1/2', 1.0: '1', 1.5: '3/2', 2.0: '2'}


def plot_norms(res, norm='L2', reference=True, ax=None):
    """Log-log plot of ||u_1(t)|| and ||u_2(t)|| for norm in 'L1', 'L2', 'Linf'; returns the Axes.

    With reference=True, dotted lines show the decay rates t^{-(1-1/r)} and t^{-(2-1/r)} of the paper's
    theorem for the L^r norm (valid for initial data in L^1 and L^q, q > 2, e.g. Gaussian data or
    power-law data with a > 2).
    """
    t = res['t']
    m = t > 0
    if not m.any():
        raise ValueError('the log-log plot needs output times t > 0')
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 3.4), constrained_layout=True)
    label = {'L1': 'L^1', 'L2': 'L^2', 'Linf': r'L^\infty'}[norm]
    for field in ('u1', 'u2'):
        y = res['norms'][norm][field]
        ax.loglog(t[m], y[m], c=_COLORS[field], lw=2, label=rf'$\|u_{field[1]}\|_{{{label}}}$')
    if reference:  # drawn over the last two decades, below the curves, to compare the late-time slopes
        mr = m & (t >= t[-1]/100)
        for field, e in zip(('u1', 'u2'), _THEORY[norm]):
            y0 = 0.4*res['norms'][norm][field][-1]
            ax.loglog(t[mr], y0*(t[mr]/t[-1])**(-e), ls=':', c='k', lw=1.2,
                      label=rf'$\propto t^{{-{_FRAC[e]}}}$' if e > 0 else r'$\propto t^{0}$')
    ax.set_xlabel('$t$')
    ax.set_ylabel(rf'$\|u_i(t)\|_{{{label}}}$')
    ax.set_title(rf'$\lambda = {res["lam"]:g}$, $L = {res["L"]}$')
    ax.legend(fontsize=8)
    return ax


def decay_exponents(res, norm='L2', t_min=None, t_max=None):
    """Slopes of log||u_i|| versus log t fitted over t_min <= t <= t_max.

    The default window is the last decade [t_max/10, t_max] (extended to the last two output times if it
    contains fewer).  For Gaussian data the L^2 slopes should be close to -1/2 (u_1) and -3/2 (u_2) once
    t is large and t << L^2/16.
    """
    t = res['t']
    t_max = t[-1] if t_max is None else t_max
    if t_min is None:
        tp = t[(t > 0) & (t <= t_max)]
        t_min = min(t_max/10, tp[-2]) if len(tp) >= 2 else t_max/10
    sel = (t >= t_min) & (t <= t_max) & (t > 0)
    if sel.sum() < 2:
        raise ValueError('need at least two output times t > 0 in the fit window')
    return {field: float(np.polyfit(np.log(t[sel]), np.log(res['norms'][norm][field][sel]), 1)[0])
            for field in ('u1', 'u2')}


# ----------------------------------------------------------------------------- command line
if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser(description='2D Malthusian Toner-Tu model: relaxation of a localized perturbation')
    p.add_argument('--L', type=int, default=256, help='box size (grid spacing 1)')
    p.add_argument('--lam', type=float, default=10.0, help='convection coefficient lambda')
    p.add_argument('--dt', type=float, default=0.05, help='time step (at most 0.2; less for large --lam or --h)')
    p.add_argument('--init', choices=['gaussian', 'power'], default='gaussian', help='type of initial data')
    p.add_argument('--h', type=float, default=None, help='amplitude (default 0.5 for gaussian, 1e-3 for power)')
    p.add_argument('--sigma', type=float, default=5.0, help='width')
    p.add_argument('--a', type=float, default=3.0, help='decay power of the power-law data')
    p.add_argument('--t-max', type=float, default=2000.0, help='final time')
    p.add_argument('--n-frames', type=int, default=100, help='number of frames')
    p.add_argument('--spacing', choices=['log', 'linear'], default='log', help='time spacing of the frames')
    p.add_argument('--t-min', type=float, default=0.2, help='first frame for --spacing log')
    p.add_argument('--clim', choices=['frame', 'fixed'], default='frame', help='color range of the movie')
    p.add_argument('--out', default='movie', help='stem of the output files (<out>.gif, <out>_norms.png)')
    args = p.parse_args()

    h = args.h if args.h is not None else (0.5 if args.init == 'gaussian' else 1e-3)
    phi1, phi2 = initial_data(args.L, args.init, h=h, sigma=args.sigma, a=args.a)
    res = simulate(phi1, phi2, lam=args.lam, dt=args.dt,
                   times=frame_times(args.t_max, args.n_frames, args.spacing, args.t_min))
    make_movie(res, f'{args.out}.gif', clim=args.clim)
    reference = not (args.init == 'power' and args.a <= 2)  # the theorem covers data in L^1 and L^q, q > 2
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    plot_norms(res, 'L2', reference=reference, ax=axs[0])
    plot_norms(res, 'Linf', reference=reference, ax=axs[1])
    fig.savefig(f'{args.out}_norms.png', dpi=150)
    for norm in ('L2', 'Linf'):
        ex = decay_exponents(res, norm)
        print(f'{norm} slopes over the last decade: u_1 {ex["u1"]:+.3f}, u_2 {ex["u2"]:+.3f}')
    print(f'wrote {args.out}.gif and {args.out}_norms.png')
