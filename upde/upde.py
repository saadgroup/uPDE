# (c) 2026 Tony Saad <tony.saad@utah.edu>
# University of Utah, Department of Chemical Engineering
#
# This file is part of uPDE.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.


# Last modified: 2026-03-24 14:51 UTC
"""
upde.py
=======
A 1D and 2D PDE solver: scipy's solve_ivp for transient problems (method of
lines) and a sparse Newton solver for steady ones.

Design
------
  PDE        — descriptor for a single field equation. Never solves anything.
  PDESystem  — owns a list of PDE objects, validates coupling, and solves.

Dimensionality
--------------
  1D : PDE('T', x=x)           — x is a 1D array of shape (nx,)
  2D : PDE('T', x=x, y=y)      — x, y are 1D arrays; meshgrid built internally

  Fields are:
    1D : numpy array of shape (nx,)
    2D : numpy array of shape (nx, ny)

  PDEUnsteadySolution fields:
    1D : (nx, nt)
    2D : (nx, ny, nt)   — spatial indices first, time last

  PDESteadySolution fields:
    1D : (nx,)
    2D : (nx, ny)

Coefficient / expr callables
-----------------------------
  1D : f(x, **fields)           — x is 1D array (nx,)
  2D : f(x, y, **fields)        — x, y are 2D meshgrid arrays (nx, ny)
  Extra parameters captured via closures.
  Scalars and ndarrays are also accepted and broadcast appropriately.

Example — 2D heat equation
---------------------------
    import numpy as np
    from upde import PDE, PDESystem

    x = np.linspace(0, 1, 64)
    y = np.linspace(0, 1, 64)

    eq = PDE('T', x=x, y=y)
    eq.add_diffusion(diffusivity=0.01)
    eq.set_bc(side='left',   kind='dirichlet', value=1.0)
    eq.set_bc(side='right',  kind='dirichlet', value=0.0)
    eq.set_bc(side='bottom', kind='neumann',   value=0.0)
    eq.set_bc(side='top',    kind='neumann',   value=0.0)
    eq.set_ic(lambda x, y: np.zeros_like(x))

    sol = PDESystem([eq]).solve(t_span=(0, 1), method='RK45')
    # sol.T  ->  shape (64, 64, nt)
    # sol.T[:, :, -1]  ->  final 2D field

    steady = PDESystem([eq]).solve_steady()
    # steady.T  ->  shape (64, 64)

Example — 1D coupled reaction-diffusion
-----------------------------------------
    x  = np.linspace(0, 1, 256)
    k1 = 10.0

    eqA = PDE('cA', x=x)
    eqA.add_diffusion(diffusivity=1.0)
    eqA.add_source(expr=lambda x, cA, cB, cC: -k1 * cA * cB)
    eqA.set_bc(side='left',  kind='dirichlet', value=5.0)
    eqA.set_bc(side='right', kind='dirichlet', value=0.0)
    eqA.set_ic(0.0)

    # ... eqB, eqC similarly ...

    sol = PDESystem([eqA, eqB, eqC]).solve(t_span=(0, 0.5), method='RK45')
    # sol.cA  ->  shape (256, nt)
"""

import inspect
import warnings
import numpy as np
from scipy.integrate import solve_ivp

from scipy.sparse    import lil_matrix, bmat as sp_bmat
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.linalg import spsolve


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_callable(val):
    """
    Normalise a coefficient/expr to a callable f(x, **fields) (1D)
    or f(x, y, **fields) (2D).  The callable convention is detected
    at call time by _call(); here we just wrap scalars and arrays.

    String values are treated as field name references: the returned
    callable looks the name up in **fields at call time, so passing
    e.g. velocity_x='u' works for coupled-field advection.
    """
    if callable(val):
        return val
    if isinstance(val, str):
        name = val
        def _field_ref(x, *args, **kw):
            if name not in kw:
                raise KeyError(
                    f"Field reference '{name}' not found in system fields. "
                    f"Available: {list(kw.keys())}"
                )
            return kw[name]
        _field_ref._field_ref_name = name   # tag for validation
        return _field_ref
    if np.isscalar(val):
        def _const(x, *args, **kw):
            return np.full_like(x, float(val))
        return _const
    if isinstance(val, np.ndarray):
        arr = val.copy()
        def _arr(x, *args, **kw):
            return arr
        return _arr
    raise TypeError(
        f"Coefficient must be scalar, ndarray, callable, or field-name string; got {type(val)}"
    )


def _call(fn, coords, fields, t=0.0):
    """
    Call fn with spatial coordinates, field arrays, and optionally time.

    coords : tuple — (x,) in 1D, (x, y) in 2D  (meshgrid arrays)
    fields : dict  — {field_name: array, ...}
    t      : float — current solver time (injected only if fn declares 't')

    Forwards only the kwargs the callable declares; **kwargs gets everything.
    'x' and 'y' are positional, fields and 't' are keyword.
    Backward compatible — callables that don't declare 't' never receive it.
    """
    sig    = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if has_var_kw:
        return fn(*coords, t=t, **fields)
    accepted = {k: v for k, v in fields.items() if k in params}
    if 't' in params:
        accepted['t'] = t
    return fn(*coords, **accepted)


def _callable_field_refs(fn):
    """
    Return parameter names of fn that look like field references
    (not 'x', 'y', 't', operator names, and not *args / **kwargs).
    """
    if not callable(fn):
        return set()
    sig    = inspect.signature(fn)
    ignore = {'x', 'y', 't', 'Dx', 'Dy', 'Dxx', 'Dyy', 'Div_x', 'Div_y', 'Div_flux_x', 'Div_flux_y'}
    return {
        name
        for name, p in sig.parameters.items()
        if name not in ignore
        and p.kind not in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        )
    }


# ---------------------------------------------------------------------------
# Differential operators — BC-aware, injected into add_term callables
# ---------------------------------------------------------------------------

def _build_operators(eq, fields_nd, t=0.0, equations=None):
    """
    Build BC-aware differential operators for use inside add_term callables.

    Returns a dict with keys:
      Dx, Dy       — first derivative, central differences (or upwind)
      Dxx, Dyy     — second derivative, central differences
                     Use these instead of Dx(Dx(phi)) — nesting Dx is wrong
                     because the intermediate array has no BC information.
      Div_x, Div_y — central flux divergence -d(c*phi)/d{x,y}
      Div_flux_x/y — d(k*dphi/dx)/dx, as in add_diffusion

    phi / c may each be:
      - ndarray of shape (nx,) or (nx,ny)
      - a string field name  (looked up in fields_nd at eval time)
      - a scalar             (broadcast to grid shape)

    Boundaries and obstacles are those of the field being differentiated,
    whichever equation the term is in: Dx(p) in a momentum equation uses the
    BCs of p.  An expression such as Dx(T**2) is not itself a field, so the
    BCs and obstacles of eq.field are used.

    equations : dict {field_name: PDE} of the system (default: eq alone).
    """
    equations = equations or {eq.field: eq}
    cache     = {}

    def _owner(phi):
        """The PDE whose field phi is, or None for an expression."""
        if isinstance(phi, str):
            return equations.get(phi)
        for name, arr in fields_nd.items():
            if arr is phi:
                return equations.get(name)
        return None

    def _bcs(owner, axis):
        """(solid mask, periodic?, edge BCs) of a field along axis."""
        key = (owner.field, axis)
        if key not in cache:
            edges = owner._edge_bcs(axis, t)
            cache[key] = (owner._solid_mask(),
                          'periodic' if edges is None else 'none', edges)
        return cache[key]

    def _resolve(phi):
        if isinstance(phi, str):
            return fields_nd[phi]
        shape = (eq.nx, eq.ny) if eq.is_2d else (eq.nx,)
        if np.isscalar(phi):
            return np.full(shape, float(phi))
        return phi if eq.is_2d else phi.reshape(-1)

    def _first(phi, axis, d, scheme, c):
        owner = _owner(phi)
        solid, per, edges = _bcs(owner or eq, axis)
        phi = _resolve(phi)
        if scheme == 'central':
            l, r = _derivative_neighbors(phi, axis, solid, per)
            return (r - l) / (2.0 * d)
        if scheme == 'upwind':
            if c is None:
                raise ValueError(f"D{'xy'[axis]}(..., scheme='upwind') requires c=velocity")
            l, r = _upwind_neighbors(phi, axis, d, solid, per, edges,
                                     known=owner is not None)
            return np.where(_resolve(c) >= 0, (phi - l) / d, (r - phi) / d)
        raise ValueError(f"scheme must be 'central' or 'upwind'; got '{scheme}'")

    def _second(phi, axis, d):
        owner = _owner(phi)
        solid, per, edges = _bcs(owner or eq, axis)
        if owner is None and edges is not None and any(
                np.any(neu & (g != 0.0)) for neu, _, g in edges):
            name = 'Dxx' if axis == 0 else 'Dyy'
            raise ValueError(
                f"{name} of an expression cannot use the nonzero Neumann value of "
                f"'{eq.field}'. Apply it to the field itself, e.g. k*{name}({eq.field}), "
                f"or use Div_flux_{'xy'[axis]}(k, {eq.field}).")
        return _second_derivative(_resolve(phi), axis, d, solid, per, edges)

    def _div(c, phi, axis, d):
        solid, per, _ = _bcs(_owner(phi) or eq, axis)
        f    = _resolve(c) * _resolve(phi)
        l, r = _neighbors(f, axis, per)
        l, r = _wall_fluxes(l, f, r, solid, axis, per, per)
        if per != 'periodic':
            _extrapolate_edges(f, l, r, axis)
        return -(r - l) / (2.0 * d)

    def _div_flux(k, phi, axis, d):
        owner = _owner(phi) or eq
        phi, k, solid = _resolve(phi), _resolve(k), owner._solid_mask()
        if eq.is_2d:
            bct, gn = owner._bc_types_2d(), owner._neumann_g_2d(t)
            lo, hi  = ('x-', 'x+') if axis == 0 else ('y-', 'y+')
            return _diffuse_2d(phi, k, d, axis, bct[lo], bct[hi], gn[lo], gn[hi], solid)
        return _diffuse_1d(phi, k, d, *owner._bc_1d(t), solid)

    def Dx(phi, scheme='central', c=None):
        """∂phi/∂x. scheme='central' (default) or 'upwind' (requires c)."""
        return _first(phi, 0, eq.dx, scheme, c)

    def Dxx(phi):
        return _second(phi, 0, eq.dx)

    def Div_x(c, phi):
        """-d(c*phi)/dx, central differences."""
        return _div(c, phi, 0, eq.dx)

    def Div_flux_x(k, phi):
        return _div_flux(k, phi, 0, eq.dx)

    if eq.is_2d:
        def Dy(phi, scheme='central', c=None):
            """∂phi/∂y. scheme='central' (default) or 'upwind' (requires c)."""
            return _first(phi, 1, eq.dy, scheme, c)

        def Dyy(phi):
            return _second(phi, 1, eq.dy)

        def Div_y(c, phi):
            """-d(c*phi)/dy, central differences."""
            return _div(c, phi, 1, eq.dy)

        def Div_flux_y(k, phi):
            return _div_flux(k, phi, 1, eq.dy)
    else:
        def _undefined(name):
            def op(*args, **kwargs):
                raise NotImplementedError(f"{name} is not defined for 1D problems.")
            return op
        Dy, Dyy, Div_y, Div_flux_y = map(_undefined, ('Dy', 'Dyy', 'Div_y', 'Div_flux_y'))

    return {'Dx': Dx, 'Dy': Dy, 'Dxx': Dxx, 'Dyy': Dyy,
            'Div_x': Div_x, 'Div_y': Div_y,
            'Div_flux_x': Div_flux_x, 'Div_flux_y': Div_flux_y}


# ---------------------------------------------------------------------------
# Boundary condition descriptor
# ---------------------------------------------------------------------------

class _BC:
    """Internal representation of one boundary condition."""

    def __init__(self, kind, mask, value=None, normal=None):
        """
        kind   : 'periodic' | 'dirichlet' | 'neumann'
        mask   : bool ndarray matching the field shape
        value  : None | scalar | callable(t)
        normal : None | 'x-' | 'x+' | 'y-' | 'y+'
                 Direction of outward normal (2D Neumann only).
                 Inferred automatically from side= shortcuts.
        """
        self.kind   = kind
        self.mask   = mask
        self.value  = value
        self.normal = normal

    def get_value(self, t):
        if self.value is None:
            return None
        if callable(self.value):
            return self.value(t)
        return float(self.value)


# ---------------------------------------------------------------------------
# Interior obstacle descriptor
# ---------------------------------------------------------------------------

class _InteriorBC:
    """
    Descriptor for an interior region (obstacle / inclusion).

    kind    : 'dirichlet' — fix the field value inside the mask
              'neumann'   — zero flux through every face between a masked
                            node and an unmasked one.  Masked nodes are not
                            evolved and their value is never used.
    mask    : bool ndarray matching the field shape — True = interior/solid
    value   : scalar | callable(t) | callable(x[,y])  (Dirichlet only)
    """

    def __init__(self, kind, mask, value=None):
        if kind not in ('dirichlet', 'neumann'):
            raise ValueError(
                f"Interior BC kind must be 'dirichlet' or 'neumann'; got '{kind}'"
            )
        if kind == 'dirichlet' and value is None:
            raise ValueError("Interior Dirichlet BC requires a value.")
        if kind == 'neumann' and value is not None and (callable(value) or value != 0):
            raise ValueError("Interior Neumann BC is zero-flux only; omit value.")
        self.kind  = kind
        self.mask  = np.asarray(mask, dtype=bool)
        self.value = value

    def get_value(self, t):
        """Evaluate prescribed value at time t (scalar or callable(t))."""
        if self.value is None:
            return 0.0
        if callable(self.value):
            try:
                return float(self.value(t))
            except TypeError:
                # value is a spatial callable — cannot evaluate at t alone;
                # return None to signal spatial evaluation needed
                return None
        return float(self.value)



# ---------------------------------------------------------------------------
# Solution container
# ---------------------------------------------------------------------------

class PDEUnsteadySolution:
    """
    Result of PDESystem.solve().

    Attributes
    ----------
    t        : (nt,)         time points
    <field>  : (nx, nt)      1D solution array, accessed by name
               (nx, ny, nt)  2D solution array, accessed by name
    success  : bool
    message  : str
    raw      : original scipy solve_ivp result
    """

    def __init__(self, ivp_result, equations):
        self.t       = ivp_result.t
        self.success = ivp_result.success
        self.message = ivp_result.message
        self.raw     = ivp_result
        self._fields = [eq.field for eq in equations]
        nt           = len(ivp_result.t)

        offset = 0
        for eq in equations:
            size  = eq.n_total
            chunk = ivp_result.y[offset:offset + size, :]   # (size, nt)
            if eq.is_2d:
                # reshape to (nx, ny, nt)
                arr = chunk.reshape(eq.nx, eq.ny, nt)
            else:
                arr = chunk   # (nx, nt)
            setattr(self, eq.field, arr)
            offset += size

    def __repr__(self):
        f0    = self._fields[0]
        shape = getattr(self, f0).shape
        nt    = len(self.t)
        return (
            f"PDEUnsteadySolution(fields={self._fields}, shape={shape[:-1]}, nt={nt}, "
            f"t=[{self.t[0]:.3g}, {self.t[-1]:.3g}], success={self.success})"
        )


# ---------------------------------------------------------------------------
# PDESteadySolution — result of solve_steady()
# ---------------------------------------------------------------------------

class PDESteadySolution:
    """
    Result of PDESystem.solve_steady() or PDE.solve_steady().

    Attributes
    ----------
    <field>  : (nx,) for 1D, (nx, ny) for 2D — steady-state field, by name
    success  : bool   — Newton correction is below tol, relative to the size
                        of each field, or the residual is at roundoff.
    message  : str    — what the solver did
    residual : float  — max|RHS(phi)| at the solution.  Has the units of the
                        RHS and a roundoff floor that grows as D·phi/dx², so
                        do not compare it with a fixed number; use success.
    nfev     : int    — number of RHS evaluations
    raw      : None   — kept for symmetry with PDEUnsteadySolution
    """

    def __init__(self, x, fun, equations, *,
                 success=True, message='', nfev=0,
                 raw=None):
        """
        Parameters
        ----------
        x         : flat solution vector (N,)
        fun       : residual vector at solution (N,) — for computing max|R|
        equations : list of PDE
        success, message, nfev, raw : metadata
        """
        self.success  = bool(success)
        self.message  = message
        self.nfev     = int(nfev)
        self.raw      = raw
        self.residual = float(np.max(np.abs(fun)))
        self._fields  = [eq.field for eq in equations]

        offset = 0
        for eq in equations:
            chunk = x[offset:offset + eq.n_total]
            arr   = chunk.reshape(eq.nx, eq.ny) if eq.is_2d else chunk
            setattr(self, eq.field, arr)
            offset += eq.n_total

    def __repr__(self):
        f0    = self._fields[0]
        shape = getattr(self, f0).shape
        return (
            f"PDESteadySolution(fields={self._fields}, shape={shape}, "
            f"success={self.success}, "
            f"residual={self.residual:.2e}, nfev={self.nfev})"
        )


# ---------------------------------------------------------------------------
# Spatial schemes for add_advection / add_flux
# ---------------------------------------------------------------------------

# Second-order MUSCL reconstruction with a slope limiter (TVD).
_LIMITED_SCHEMES = ('minmod', 'van_leer', 'superbee', 'mc')
_SCHEMES         = ('upwind', 'central') + _LIMITED_SCHEMES


def _check_scheme(scheme, is_2d):
    if scheme not in _SCHEMES:
        raise ValueError(
            f"scheme must be one of {', '.join(repr(s) for s in _SCHEMES)}; "
            f"got {scheme!r}"
        )


# ---------------------------------------------------------------------------
# PDE — single-field equation descriptor
# ---------------------------------------------------------------------------

class PDE:
    """
    Descriptor for a single PDE equation governing one field.

    Parameters
    ----------
    field : str
        Name of the unknown field, e.g. 'T' or 'cA'.
    x     : 1-D ndarray
        Grid in x (and only grid for 1D problems).
    y     : 1-D ndarray, optional
        Grid in y. If provided, the problem is treated as 2D.

    Notes
    -----
    PDE has no solve() method by design. Pass one or more PDE objects
    to PDESystem to solve them.

    In 2D, callable coefficients receive (x, y, **fields) where x and y
    are 2D meshgrid arrays of shape (nx, ny).
    """

    def __init__(self, field, x, y=None):
        if not isinstance(field, str):
            raise TypeError(
                "PDE() takes a single field name string as its first argument."
            )
        if field == 't':
            raise ValueError(
                "Field name 't' is reserved for the solver time variable. "
                "Choose a different name (e.g. 'T', 'tau', 'temp')."
            )
        self.field = field
        self.x1d   = np.asarray(x, dtype=float)
        self.nx    = len(self.x1d)
        self.dx    = self.x1d[1] - self.x1d[0]

        if y is not None:
            self.y1d  = np.asarray(y, dtype=float)
            self.ny   = len(self.y1d)
            self.dy   = self.y1d[1] - self.y1d[0]
            self.is_2d = True
            # Build meshgrid: X[i,j] = x[i], Y[i,j] = y[j]  shape (nx, ny)
            self.X, self.Y = np.meshgrid(self.x1d, self.y1d, indexing='ij')
        else:
            self.y1d  = None
            self.ny   = 1
            self.dy   = None
            self.is_2d = False
            self.X    = self.x1d   # for 1D, coords tuple is just (x,)
            self.Y    = None

        self.n_total = self.nx * self.ny   # total DOFs for this field

        # keep .x and .n as 1D-compatible aliases
        self.x = self.X
        self.n = self.nx   # used by 1D BCs / legacy code

        self._advection    = []
        self._diffusion    = []
        self._sources      = []
        self._fluxes       = []
        self._generic_terms = []  # list of callables added via add_term()
        self._bcs          = []
        self._interior_bcs = []   # list of _InteriorBC
        self._ic           = None

    # ------------------------------------------------------------------
    # Public API: add terms
    # ------------------------------------------------------------------

    def add_advection(self, velocity=None, velocity_x=None, velocity_y=None,
                      scheme='upwind'):
        """
        Add convective advection term  c * d(phi)/d{x,y}.

        The velocity c is the characteristic speed and sets the upwind direction
        via sign(c).  This is the strictly convective (non-conservative) form.
        Use add_flux() for conservation-law form  d(F(u))/dx.

        1D : add_advection(velocity=c)
             Adds  -c * dphi/dx   (upwind on sign(c))

        2D : add_advection(velocity_x=cx, velocity_y=cy)
             Adds  -cx * dphi/dx - cy * dphi/dy

        velocity / velocity_x / velocity_y may each be:
            scalar | ndarray | callable(x[,y], **fields) | string field name

        scheme : 'upwind' (default) | 'central' |
                 'minmod' | 'van_leer' | 'superbee' | 'mc'
            'upwind'  -- first order, monotone, dissipative
            'central' -- second order, non-dissipative, oscillates at
                         steep gradients
            limiter names -- second-order MUSCL reconstruction with that
                         slope limiter: second order in smooth regions,
                         first order at extrema and discontinuities, no new
                         oscillations (TVD).  In 2D applied dimension
                         by dimension.
        """
        _check_scheme(scheme, self.is_2d)
        if self.is_2d:
            if velocity_x is None and velocity_y is None:
                raise ValueError(
                    "In 2D use add_advection(velocity_x=..., velocity_y=...)"
                )
            self._advection.append({
                'velocity_x': _to_callable(velocity_x) if velocity_x is not None else None,
                'velocity_y': _to_callable(velocity_y) if velocity_y is not None else None,
                'scheme': scheme,
            })
        else:
            if velocity is None:
                raise ValueError("In 1D use add_advection(velocity=...)")
            self._advection.append({'velocity': _to_callable(velocity),
                                    'scheme': scheme})
        return self

    def add_diffusion(self, diffusivity=None, diffusivity_x=None, diffusivity_y=None):
        """
        Add diffusion term(s).

        1D : add_diffusion(diffusivity=D)
             Adds  d(D·dphi/dx)/dx

        2D isotropic   : add_diffusion(diffusivity=D)
             Adds  d(D·dphi/dx)/dx + d(D·dphi/dy)/dy

        2D anisotropic : add_diffusion(diffusivity_x=Dx, diffusivity_y=Dy)
             Adds  d(Dx·dphi/dx)/dx + d(Dy·dphi/dy)/dy
        """
        if self.is_2d:
            if diffusivity is not None:
                # isotropic: same D in both directions
                D = _to_callable(diffusivity)
                self._diffusion.append({'diffusivity_x': D, 'diffusivity_y': D})
            elif diffusivity_x is not None or diffusivity_y is not None:
                self._diffusion.append({
                    'diffusivity_x': _to_callable(diffusivity_x) if diffusivity_x is not None else None,
                    'diffusivity_y': _to_callable(diffusivity_y) if diffusivity_y is not None else None,
                })
            else:
                raise ValueError("Provide diffusivity, diffusivity_x, or diffusivity_y")
        else:
            if diffusivity is None:
                raise ValueError("In 1D use add_diffusion(diffusivity=D)")
            self._diffusion.append({'diffusivity': _to_callable(diffusivity)})
        return self

    def add_source(self, expr):
        """
        Add a pointwise source term S(x[,y], **fields).

        expr : scalar | ndarray | callable(x, **fields)        [1D]
                                  callable(x, y, **fields)     [2D]
        """
        self._sources.append({'expr': _to_callable(expr)})
        return self

    def add_flux(self, flux=None, flux_x=None, flux_y=None, scheme='upwind'):
        """
        Add a conservation-law flux divergence  -dF/dx  (1D) or
        -dF_x/dx - dF_y/dy  (2D).

        This is the conservative form: use this when your equation is
            du/dt + dF(u)/dx = 0
        The upwind direction is determined by the local wave speed
            a(u) = dF/du
        estimated via finite difference, so sign(a) — not sign(F) — governs
        the stencil direction.  For the central scheme no wave speed is needed.

        1D : add_flux(flux=F)
             Adds  -dF(u)/dx

        2D : add_flux(flux_x=F, flux_y=G)
             Adds  -dF(u)/dx - dG(u)/dy
             Either flux_x or flux_y may be omitted.

        Parameters
        ----------
        flux   : callable(phi) -> ndarray   [1D]
        flux_x : callable(phi) -> ndarray   [2D, x-direction]
        flux_y : callable(phi) -> ndarray   [2D, y-direction]
        scheme : 'upwind' (default) | 'central' |
                 'minmod' | 'van_leer' | 'superbee' | 'mc'
            'upwind'  -- first order: local Lax-Friedrichs (Rusanov) face
                         flux on the nodal states; donor cell for a
                         linear flux, conservative and entropy-correct
                         where dF/dphi changes sign
            'central' -- second-order central difference of F
            limiter names -- second-order MUSCL reconstruction of phi at
                         cell faces with that slope limiter, combined with
                         the local Lax-Friedrichs (Rusanov) face flux.
                         TVD; handles sonic points (e.g. Burgers expansion
                         fans) correctly.  In 2D applied dimension by
                         dimension.

        Notes
        -----
        Each flux callable must accept the field array and return an array
        of the same shape.  The wave speed is inferred automatically as
        dF/dphi via a central finite difference with step 1e-6*(1+|phi|).
        """
        _check_scheme(scheme, self.is_2d)
        if self.is_2d:
            if flux_x is None and flux_y is None:
                raise ValueError(
                    "In 2D use add_flux(flux_x=..., flux_y=...)"
                )
            self._fluxes.append({
                'flux_x': _to_callable(flux_x) if flux_x is not None else None,
                'flux_y': _to_callable(flux_y) if flux_y is not None else None,
                'scheme': scheme,
            })
        else:
            if flux is None:
                raise ValueError("In 1D use add_flux(flux=F)")
            self._fluxes.append({'flux': _to_callable(flux), 'scheme': scheme})
        return self

    def add_term(self, fn):
        """
        Add a generic term to this equation's RHS using differential operators.

        fn : callable whose arguments are any combination of:
               - field names   (e.g. u, v, p, T)
               - Dx, Dy        central-difference d/dx, d/dy operators
               - Div_x, Div_y  central flux-divergence operators

             fn must return an ndarray of shape (nx,) [1D] or (nx,ny) [2D]
             representing the contribution to dfield/dt.

        The operators are BC-aware: ghost cells are padded according to
        each field's boundary conditions, so e.g. Dx(p) at a Dirichlet
        wall uses the correct ghost value, not a periodic wrap.

        Operator signatures
        -------------------
        Dx(phi)        d(phi)/dx  — central differences
        Dy(phi)        d(phi)/dy  — central differences
        Div_x(c, phi)  -d(c*phi)/dx  — 2nd-order central
        Div_y(c, phi)  -d(c*phi)/dy  — 2nd-order central

        phi and c may each be:
          - an ndarray of the right shape
          - a scalar  (broadcast to the grid)
          - a string field name  (looked up at eval time)

        Examples
        --------
        Navier-Stokes momentum (u-equation)::

            def u_rhs(u, v, p, Dx, Dy, Div_x, Div_y):
                return (- Div_x(u, u) - Div_y(v, u)
                        - (1/rho) * Dx(p)
                        + nu * (Dx(Dx(u)) + Dy(Dy(u))))
            eq_u.add_term(u_rhs)

        Pressure (artificial compressibility)::

            eq_p.add_term(lambda u, v, Dx, Dy: -beta * (Dx(u) + Dy(v)))

        Mixing with existing API (nonlinear diffusion + cross-field gradient)::

            eq_T.add_diffusion(diffusivity=lambda x, y, T: 1 + T**2)
            eq_T.add_term(lambda T, S, Dx: -alpha * Dx(S))
        """
        if not callable(fn):
            raise TypeError("add_term expects a callable.")
        self._generic_terms.append(fn)
        return self

    # ------------------------------------------------------------------
    # Public API: boundary conditions
    # ------------------------------------------------------------------

    def set_bc(self, kind, side=None, mask=None, value=None):
        """
        Set a boundary condition.

        kind  : 'periodic' | 'dirichlet' | 'neumann'
        side  : 1D : 'left' | 'right' | 'all'
                2D : 'left' | 'right' | 'bottom' | 'top' | 'x' | 'y' | 'all'
                     'all' -- apply to every side: both ends in 1D, all four
                              walls in 2D (scalar value only)
                     'x'   -- periodic in x  (left AND right walls), 2D only
                     'y'   -- periodic in y  (bottom AND top walls), 2D only
                     list  -- e.g. ['left', 'right'] to set multiple sides at once
                (shorthand; ignored if mask= is given)
        mask  : bool ndarray matching the field shape (nx,) or (nx, ny)
                Overrides side=.  No deduplication is performed for mask= calls;
                multiple mask= BCs on overlapping regions are all retained and
                applied in registration order (last Dirichlet write wins).
        value : scalar | callable(t) | list
                dirichlet -- prescribed field value
                neumann   -- prescribed outward normal derivative dphi/dn
                When side is a list, value may be a matching list of per-side
                values, or a single scalar/callable applied to all listed sides.

        Notes
        -----
        **Time-varying Dirichlet BCs:** when ``value`` is a callable ``g(t)``,
        the RHS at boundary nodes is set to ``dg/dt``, computed via a forward
        finite difference with step ``h = 1e-8``.
        This is accurate for smooth functions.
        For *discontinuous* boundary conditions (e.g. a step change at some
        time ``t0``), no finite-difference scheme can represent the resulting
        delta in ``dg/dt``, and neither can ``scipy.integrate.solve_ivp``
        integrate across a discontinuity without intervention.
        The correct approach is to split the integration at the discontinuity::

            sol1 = eq.solve(t_span=(0, t0))
            sol2 = eq.solve(t_span=(t0, t_end),
                            ICs={'T': sol1.T[:, -1]})

        **Override semantics:** registering a new BC for a named side
        automatically removes any previously registered BC for that same side,
        so later calls cleanly override earlier ones::

            eq.set_bc(side='all', kind='dirichlet', value=0.0)  # 4 sides
            eq.set_bc(side='top', kind='neumann',   value=0.0)  # overrides top

        This does *not* apply to mask= calls, which always append.  That lets
        you intentionally layer a partial mask on top of a full-wall BC::

            eq.set_bc(side='left',     kind='dirichlet', value=0.0)
            eq.set_bc(mask=inlet_mask, kind='dirichlet', value=1.0)

        Periodic BCs must be set in *pairs* -- a boundary is periodic only if
        both ends of that axis are periodic.  Use side='x', side='y', or
        side='all' to express this clearly in 2D.  In 1D, any call with
        kind='periodic' is treated as fully periodic (both ends).

        Examples (2D)::

            eq.set_bc(kind='periodic', side='x')   # periodic left/right
            eq.set_bc(kind='periodic', side='y')   # periodic bottom/top
            eq.set_bc(kind='periodic', side='all') # fully periodic

            # Same BC on multiple sides
            eq.set_bc(side=['left', 'right'], kind='dirichlet', value=0.0)

            # Different values per side
            eq.set_bc(side=['left', 'right'], kind='dirichlet', value=[1.0, 0.0])

            # Default + override pattern
            eq.set_bc(side='all', kind='dirichlet', value=0.0)
            eq.set_bc(side='top', kind='neumann',   value=0.0)
        """
        # --- list-of-sides: unroll recursively --------------------------------
        if isinstance(side, list):
            if isinstance(value, list):
                if len(value) != len(side):
                    raise ValueError(
                        f"side list has {len(side)} entries but value list has "
                        f"{len(value)}; they must match."
                    )
                for s, v in zip(side, value):
                    self.set_bc(kind=kind, side=s, value=v)
            else:
                for s in side:
                    self.set_bc(kind=kind, side=s, value=value)
            return self

        # --- side='all' expands to every named side ---------------------------
        if side == 'all' and kind != 'periodic':
            if isinstance(value, list):
                raise ValueError(
                    "side='all' does not accept a list value because the side "
                    "order would be ambiguous.  Use "
                    "side=['left','right','bottom','top'] with a matching "
                    "value list instead."
                )
            sides = ['left', 'right', 'bottom', 'top'] if self.is_2d \
                    else ['left', 'right']
            for s in sides:
                self.set_bc(kind=kind, side=s, value=value)
            return self

        # --- periodic ---------------------------------------------------------
        if kind == 'periodic':
            if self.is_2d:
                if side is None or side == 'all':
                    axes = ['x', 'y']
                elif side in ('x', 'left', 'right'):
                    axes = ['x']
                elif side in ('y', 'bottom', 'top'):
                    axes = ['y']
                else:
                    raise ValueError(
                        f"For periodic 2D BCs use side='x', 'y', or 'all'; got '{side}'"
                    )
                dummy = np.zeros((self.nx, self.ny), dtype=bool)
                for ax in axes:
                    self._bcs.append(_BC('periodic', dummy, normal=ax))
            else:
                self._bcs.append(_BC('periodic', np.zeros(self.nx, dtype=bool)))
            return self

        # --- dirichlet / neumann ----------------------------------------------
        if kind not in ('dirichlet', 'neumann'):
            raise ValueError(
                f"kind must be 'periodic', 'dirichlet', or 'neumann'; got '{kind}'"
            )
        if value is None:
            raise ValueError(f"value is required for '{kind}' BC")

        if mask is not None:
            bc_mask = np.asarray(mask, dtype=bool)
            normal  = None   # user-supplied mask; normal inferred later if needed
        elif side is not None:
            # Remove any existing BC for this named side before appending so
            # that the new registration cleanly overrides the old one.
            self._remove_bcs_for_side(side)
            bc_mask, normal = self._side_to_mask(side)
        else:
            raise ValueError(
                "Either 'side' or 'mask' must be provided for non-periodic BCs"
            )

        self._bcs.append(_BC(kind, bc_mask, value, normal=normal))
        return self

    # Maps each named wall to the normal string used in _BC.normal
    _SIDE_NORMAL = {
        'left': 'x-', 'right': 'x+', 'bottom': 'y-', 'top': 'y+',
    }

    def _remove_bcs_for_side(self, side):
        """
        Remove any existing non-periodic BC whose normal matches *side*.

        Called before registering a new named-side BC so that later set_bc
        calls cleanly override earlier ones for the same wall.
        No-ops for compound sides ('x', 'y') — those are handled by
        their callers expanding into individual named sides.
        """
        target = self._SIDE_NORMAL.get(side)
        if target is None:
            return
        self._bcs = [
            bc for bc in self._bcs
            if not (bc.kind != 'periodic' and bc.normal == target)
        ]

    def set_interior_bc(self, mask, kind='dirichlet', value=None):
        """
        Mark an interior region as a solid obstacle or inclusion.

        Masked nodes are not evolved.  With 'dirichlet' the surrounding nodes
        see the prescribed value; with 'neumann' no flux crosses the faces
        between masked and unmasked nodes.

        Parameters
        ----------
        mask  : bool ndarray of shape (nx,) [1D] or (nx, ny) [2D]
                True where the obstacle/inclusion occupies the grid.
        kind  : 'dirichlet' (default) | 'neumann'
                'dirichlet' — fix the field to *value* inside the mask.
                              Use for no-slip walls (value=0), heated
                              cylinders (value=T_wall), etc.
                'neumann'   — insulating (zero-flux) obstacle.  The wall
                              lies halfway between masked and unmasked nodes.
                              Diffusive and add_flux fluxes through it are
                              exactly zero; add_advection and Dx/Dy see a zero
                              gradient there.  Use for insulated or
                              impermeable bodies, and for pressure at a solid
                              wall.  Takes no value.
        value : scalar | callable(t) | None
                Prescribed field value inside the obstacle (Dirichlet only).
                callable(t) is evaluated at each time step, enabling
                time-varying interior temperatures / concentrations.

        Notes
        -----
        * Interior BCs are applied *after* all stencil terms and after
          domain-edge BCs, so they always win at masked points.
        * The IC at masked points is automatically snapped to *value* at
          t=t0 when PDESystem.solve() is called, ensuring consistency.
        * Inside a Neumann obstacle the solution keeps its initial value (or
          the guess, in solve_steady).  That value has no effect outside.
        * In add_term, apply operators to the field itself: write Dx(p)/rho,
          not Dx(p/rho), so uPDE knows which obstacle applies.
        * Multiple calls accumulate — you can place several obstacles of
          different kinds on the same field.

        Examples
        --------
        Heated cylinder (Dirichlet, T_wall = 2.0)::

            mask = (X - cx)**2 + (Y - cy)**2 < r**2
            eq.set_interior_bc(mask, kind='dirichlet', value=2.0)

        Insulating obstacle (zero flux)::

            eq.set_interior_bc(mask, kind='neumann')

        Pulsating heat source::

            eq.set_interior_bc(mask, kind='dirichlet',
                               value=lambda t: 1.0 + 0.5*np.sin(2*np.pi*t))
        """
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != ((self.nx, self.ny) if self.is_2d else (self.nx,)):
            raise ValueError(
                f"Interior BC mask shape {mask.shape} does not match field "
                f"shape {(self.nx, self.ny) if self.is_2d else (self.nx,)}."
            )
        self._interior_bcs.append(_InteriorBC(kind, mask, value))
        return self

    # ------------------------------------------------------------------
    # Public API: initial condition
    # ------------------------------------------------------------------

    def _solid_mask(self):
        """Nodes inside zero-flux obstacles, or None.  Later calls win."""
        solid = None
        for ibc in self._interior_bcs:
            if ibc.kind == 'neumann':
                solid = ibc.mask.copy() if solid is None else solid | ibc.mask
            elif solid is not None:
                solid = solid & ~ibc.mask
        return solid if solid is not None and solid.any() else None

    def set_ic(self, ic):
        """
        Set the initial condition.

        ic : scalar
               | ndarray of shape (nx,) [1D] or (nx, ny) [2D]
               | callable:
                   1D: ic(x)       -> ndarray (nx,)
                   2D: ic(x, y)    -> ndarray (nx, ny)   [x,y are meshgrid arrays]

        Boundary points are snapped to Dirichlet BC values at solve time.
        """
        self._ic = ic
        return self

    def _resolve_ic(self):
        """Evaluate the stored IC to a flat numpy array of shape (n_total,)."""
        ic = self._ic
        if ic is None:
            return None
        if callable(ic):
            if self.is_2d:
                arr = np.asarray(ic(self.X, self.Y), dtype=float)
            else:
                arr = np.asarray(ic(self.x1d), dtype=float)
        elif np.isscalar(ic):
            arr = np.full(self.n_total, float(ic))
            return arr
        else:
            arr = np.asarray(ic, dtype=float)
        return arr.ravel()

    # ------------------------------------------------------------------
    # Introspection (used by PDESystem for validation)
    # ------------------------------------------------------------------

    def _takes_all_fields(self):
        """True if any registered callable declares **kwargs."""
        fns = [f for terms in (self._advection, self._diffusion, self._sources)
               for term in terms for f in term.values() if callable(f)
               and not hasattr(f, '_field_ref_name')] + self._generic_terms
        return any(p.kind == inspect.Parameter.VAR_KEYWORD
                   for f in fns if getattr(f, '__name__', '') not in ('_const', '_arr')
                   for p in inspect.signature(f).parameters.values())

    def field_refs(self):
        """Return all field names referenced by any callable in this equation."""
        refs = set()
        for term in self._advection:
            for key in ('velocity', 'velocity_x', 'velocity_y'):
                fn = term.get(key)
                if fn is None:
                    continue
                if hasattr(fn, '_field_ref_name'):
                    refs.add(fn._field_ref_name)
                else:
                    refs |= _callable_field_refs(fn)
        for term in self._diffusion:
            for key in ('diffusivity', 'diffusivity_x', 'diffusivity_y'):
                if term.get(key) is not None:
                    refs |= _callable_field_refs(term[key])
        for term in self._sources:
            refs |= _callable_field_refs(term['expr'])
        for term in self._fluxes:
            for key in ('flux', 'flux_x', 'flux_y'):
                if term.get(key) is not None:
                    refs |= _callable_field_refs(term[key])
        for fn in self._generic_terms:
            refs |= _callable_field_refs(fn)
        return refs

    # ------------------------------------------------------------------
    # Internals
    def solve(self, t_span, **kwargs):
        """
        Solve this equation directly without constructing a PDESystem manually.

        Raises ValueError if the equation references external fields — in that
        case it is coupled and must be solved via PDESystem explicitly.

        Parameters
        ----------
        t_span : (t0, tf)
        **kwargs : forwarded to PDESystem.solve() / solve_ivp
                   (method, t_eval, rtol, atol, dense_output, ...)

        Returns
        -------
        PDEUnsteadySolution

        Example
        -------
        eq = HeatEquation('T', x=x, diffusivity=0.01)
        eq.set_bc(side='left',  kind='dirichlet', value=1.0)
        eq.set_bc(side='right', kind='dirichlet', value=0.0)
        eq.set_ic(0.0)
        sol = eq.solve(t_span=(0, 1), method='BDF')
        sol.T   # shape (nx, nt)
        """
        # External refs are any field names other than this equation's own field
        external_refs = self.field_refs() - {self.field}
        if external_refs:
            raise ValueError(
                f"PDE('{self.field}') references external field(s) {sorted(external_refs)} "
                f"and cannot be solved independently. "
                f"Use PDESystem([...]).solve() to solve coupled equations together."
            )
        return PDESystem([self]).solve(t_span, **kwargs)

    def solve_steady(self, guess=None, *, tol=1e-8, iterative=False, maxiter=50):
        """
        Solve for the steady state, RHS(phi) = 0, by Newton's method.
        A linear problem takes one Newton step.

        Parameters
        ----------
        guess  : scalar | ndarray(nx,) | ndarray(nx,ny), optional
                 Starting point.  Defaults to zeros.
        tol    : float
                 Newton stops when its correction to each field is below
                 tol times the field's largest value.  Default 1e-8.
        iterative : bool
                 How each Newton step is solved.
                 False (default) — sparse direct solve (LU).
                 True            — GMRES, preconditioned by AMG if the optional
                                   package pyamg is installed, else by ILU.
                                   For large 2D grids.  Falls back to direct
                                   solves with a warning if GMRES fails.
        maxiter : int
                 Maximum Newton iterations.  Default 50.

        Returns
        -------
        PDESteadySolution

        Raises
        ------
        ValueError
            If this equation references external fields — use
            PDESystem([eq1, eq2]).solve_steady() for coupled equations.

        Example
        -------
        eq = PDE('T', x=x)
        eq.add_diffusion(diffusivity=1.0)
        eq.set_bc(side='left',  kind='dirichlet', value=1.0)
        eq.set_bc(side='right', kind='dirichlet', value=0.0)
        sol = eq.solve_steady()   # sol.T  shape (nx,)
        """
        external_refs = self.field_refs() - {self.field}
        if external_refs:
            raise ValueError(
                f"PDE('{self.field}') references external field(s) "
                f"{sorted(external_refs)} and cannot be solved independently. "
                f"Use PDESystem([...]).solve_steady() for coupled equations."
            )
        return PDESystem([self]).solve_steady(
            guess={self.field: guess} if guess is not None else None,
            tol=tol,
            iterative=iterative,
            maxiter=maxiter,
        )

    # ------------------------------------------------------------------

    def _side_to_mask(self, side):
        """Return (mask, normal_direction) for a named side."""
        if self.is_2d:
            mask = np.zeros((self.nx, self.ny), dtype=bool)
            normals = {
                'left':   ('x-', lambda m: m.__setitem__((0,  slice(None)), True)),
                'right':  ('x+', lambda m: m.__setitem__((-1, slice(None)), True)),
                'bottom': ('y-', lambda m: m.__setitem__((slice(None),  0), True)),
                'top':    ('y+', lambda m: m.__setitem__((slice(None), -1), True)),
            }
            if side not in normals:
                raise ValueError(
                    f"In 2D, side must be 'left','right','bottom','top'; got '{side}'"
                )
            normal, setter = normals[side]
            setter(mask)
            return mask, normal
        else:
            mask   = np.zeros(self.nx, dtype=bool)
            if side == 'left':
                mask[0]  = True;  return mask, 'x-'
            elif side == 'right':
                mask[-1] = True;  return mask, 'x+'
            else:
                raise ValueError(
                    f"In 1D, side must be 'left', 'right', or 'all'; got '{side}'"
                )

    def _coords(self):
        """Return coordinate tuple for _call: (x,) in 1D, (X, Y) in 2D."""
        if self.is_2d:
            return (self.X, self.Y)
        return (self.x1d,)

    def _bc_1d(self, t):
        """
        Boundary description for the two ends of a 1D grid at time t.

        Returns ((kind_lo, g_lo), (kind_hi, g_hi)) with kind one of
        'periodic' | 'dirichlet' | 'neumann' | 'none'.  g is the prescribed
        outward normal derivative for 'neumann' (0.0 otherwise).  Later
        registrations win, matching set_bc override semantics.
        """
        if any(bc.kind == 'periodic' for bc in self._bcs):
            return ('periodic', 0.0), ('periodic', 0.0)
        lo, hi = ('none', 0.0), ('none', 0.0)
        for bc in self._bcs:
            if bc.kind not in ('dirichlet', 'neumann'):
                continue
            g = bc.get_value(t) if bc.kind == 'neumann' else 0.0
            if bc.mask[0]:
                lo = (bc.kind, g)
            if bc.mask[-1]:
                hi = (bc.kind, g)
        return lo, hi

    def _neumann_g_2d(self, t):
        """
        Prescribed outward normal derivative along each 2D edge at time t.

        Returns {'x-': (ny,), 'x+': (ny,), 'y-': (nx,), 'y+': (nx,)} arrays,
        zero wherever no Neumann BC applies.  Respects partial-wall mask= BCs;
        later registrations win.
        """
        g = {'x-': np.zeros(self.ny), 'x+': np.zeros(self.ny),
             'y-': np.zeros(self.nx), 'y+': np.zeros(self.nx)}
        for bc in self._bcs:
            if bc.kind != 'neumann':
                continue
            val    = bc.get_value(t)
            normal = bc.normal
            if normal is None:
                try:
                    normal = _infer_normal_2d(bc.mask, (self.nx, self.ny))
                except ValueError:
                    if val == 0.0:
                        continue   # zero flux needs no edge assignment
                    raise
            edge = {'x-': bc.mask[0, :], 'x+': bc.mask[-1, :],
                    'y-': bc.mask[:, 0], 'y+': bc.mask[:, -1]}[normal]
            g[normal][edge] = val
        return g

    def _edge_bcs(self, axis, t):
        """
        BCs at the low and high ends of `axis`, for the add_term operators.

        Returns None if periodic, else ((neu, dir, g), (neu, dir, g)) where
        neu / dir are bool arrays along the edge marking Neumann / Dirichlet
        nodes and g is the outward normal derivative.  A node with neither
        has no BC.
        """
        if not self.is_2d:
            ends = self._bc_1d(t)
            if ends[0][0] == 'periodic':
                return None
            return tuple((np.array(kind == 'neumann'), np.array(kind == 'dirichlet'),
                          np.array(float(g))) for kind, g in ends)
        sides = ('x-', 'x+') if axis == 0 else ('y-', 'y+')
        if self._bc_types_2d()[sides[0]] == 'periodic':
            return None
        g, out = self._neumann_g_2d(t), []
        for side in sides:
            at  = {'x-': (0,), 'x+': (-1,), 'y-': (slice(None), 0),
                   'y+': (slice(None), -1)}[side]
            neu = np.zeros(g[side].shape, dtype=bool)
            fix = neu.copy()
            for bc in self._bcs:
                if bc.kind not in ('neumann', 'dirichlet') or bc.normal not in (side, None):
                    continue
                edge = bc.mask[at]
                neu[edge] = bc.kind == 'neumann'
                fix[edge] = bc.kind == 'dirichlet'
            out.append((neu, fix, g[side]))
        return tuple(out)

    def _bc_types_2d(self):
        """
        Return the BC kind for each of the four 2D edges.

        Returns a dict:
            {'x-': kind, 'x+': kind, 'y-': kind, 'y+': kind}
        where kind is 'periodic', 'dirichlet', 'neumann', or 'none'.

        Used by _ghost_pad to select ghost values per axis-end.
        """
        result = {'x-': 'none', 'x+': 'none', 'y-': 'none', 'y+': 'none'}
        for bc in self._bcs:
            if bc.kind == 'periodic':
                # bc.normal is 'x' or 'y' (set by new set_bc logic)
                if bc.normal == 'x':
                    result['x-'] = result['x+'] = 'periodic'
                elif bc.normal == 'y':
                    result['y-'] = result['y+'] = 'periodic'
                else:
                    # legacy / fully-periodic fallback
                    result['x-'] = result['x+'] = 'periodic'
                    result['y-'] = result['y+'] = 'periodic'
            elif bc.normal in result:
                result[bc.normal] = bc.kind
        return result
    def __repr__(self):
        dim  = f"2D ({self.nx}×{self.ny})" if self.is_2d else f"1D (n={self.nx})"
        bcs  = [bc.kind for bc in self._bcs]
        return (
            f"PDE('{self.field}', {dim}, dx={self.dx:.4g}  |  "
            f"{len(self._advection)} advection, "
            f"{len(self._diffusion)} diffusion, "
            f"{len(self._sources)} source  |  BCs: {bcs})"
        )


# ---------------------------------------------------------------------------
# Steady-state solver helpers
# ---------------------------------------------------------------------------

def _build_sparsity(equations):
    """
    Build a sparse sparsity-pattern matrix for the coupled steady-state system.

    Each equation occupies a diagonal block corresponding to the 5-point (2D)
    or 3-point (1D) stencil, widened to ±2 along each axis for limited (MUSCL)
    schemes, with wrap-around entries on periodic axes.  Field coupling (via add_source, add_term, etc.)
    adds off-diagonal blocks between coupled equations — using a fully-dense
    block as a conservative upper bound.

    Returns a CSR matrix of shape (N_total, N_total) with 1s at every
    potentially nonzero position.

    Vectorized: no Python loops over grid cells.
    """
    import scipy.sparse as _sp

    n_eq  = len(equations)
    N_per = [eq.n_total for eq in equations]

    blocks = [[None] * n_eq for _ in range(n_eq)]

    # Dxx at a Dirichlet edge reads one node further into the domain
    wide_edges = any(eq._generic_terms for eq in equations)

    for i, eq in enumerate(equations):
        ni = eq.n_total

        if eq.is_2d:
            # 5-point stencil, widened to 9 points (±1, ±2 along each axis)
            # for limited (MUSCL) schemes; periodic axes wrap around.
            nx, ny  = eq.nx, eq.ny
            limited = any(t.get('scheme') in _LIMITED_SCHEMES
                          for t in eq._advection + eq._fluxes)
            width   = 2 if limited else 1
            bct     = eq._bc_types_2d()
            per_x   = bct['x-'] == 'periodic'
            per_y   = bct['y-'] == 'periodic'
            II, JJ  = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
            II, JJ  = II.ravel(), JJ.ravel()
            K       = II * ny + JJ
            rows = [K]; cols = [K]
            for off in range(1, width + 1):
                for sgn in (1, -1):
                    i2 = II + sgn * off
                    if per_x:
                        rows.append(K); cols.append((i2 % nx) * ny + JJ)
                    else:
                        m = (i2 >= 0) & (i2 < nx)
                        rows.append(K[m]); cols.append(i2[m] * ny + JJ[m])
                    j2 = JJ + sgn * off
                    if per_y:
                        rows.append(K); cols.append(II * ny + (j2 % ny))
                    else:
                        m = (j2 >= 0) & (j2 < ny)
                        rows.append(K[m]); cols.append(II[m] * ny + j2[m])
            if wide_edges and nx > 2 and ny > 2:
                for at, step in ((II == 0, 2*ny), (II == nx-1, -2*ny),
                                 (JJ == 0, 2),    (JJ == ny-1, -2)):
                    rows.append(K[at]); cols.append(K[at] + step)
            r = np.concatenate(rows); c = np.concatenate(cols)
            S = _sp.csr_matrix(
                (np.ones(len(r), dtype=np.float64), (r, c)), shape=(ni, ni)
            )
            S.data[:] = 1.0
        else:
            # 3-point stencil, widened to 5 points for limited (MUSCL)
            # schemes; periodic BCs add the wrap-around entries.
            limited  = any(t.get('scheme') in _LIMITED_SCHEMES
                           for t in eq._advection + eq._fluxes)
            periodic = any(bc.kind == 'periodic' for bc in eq._bcs)
            width    = 2 if limited else 1
            k = np.arange(ni)
            rows = [k]; cols = [k]
            for off in range(1, width + 1):
                for sgn in (1, -1):
                    j = k + sgn * off
                    if periodic:
                        rows.append(k); cols.append(j % ni)
                    else:
                        m = (j >= 0) & (j < ni)
                        rows.append(k[m]); cols.append(j[m])
            if wide_edges and ni > 2:
                rows.append(np.array([0, ni-1])); cols.append(np.array([2, ni-3]))
            r = np.concatenate(rows); c = np.concatenate(cols)
            S = _sp.csr_matrix(
                (np.ones(len(r), dtype=np.float64), (r, c)), shape=(ni, ni)
            )
            S.data[:] = 1.0   # duplicates (tiny periodic grids) summed above

        blocks[i][i] = S

    # Off-diagonal coupling blocks: same 5-point stencil (Div_x/Div_y operators
    # couple only nearest neighbours — identical sparsity to the diagonal block)
    field_index = {eq.field: idx for idx, eq in enumerate(equations)}
    for i, eq in enumerate(equations):
        # a callable with **fields may read any field
        refs = (set(field_index) if eq._takes_all_fields() else eq.field_refs()) - {eq.field}
        for ref in refs:
            j = field_index.get(ref)
            if j is not None and blocks[i][j] is None:
                # Reuse the diagonal stencil of equation j as the coupling pattern.
                # This is exact for add_term with Div_x/Div_y (5-point stencil).
                # For truly dense coupling (e.g. integral operators) this would
                # under-estimate, but such cases are not supported by uPDE anyway.
                blocks[i][j] = blocks[j][j]  # same sparsity pattern

    # Fill remaining None blocks with zero matrices
    for i in range(n_eq):
        for j in range(n_eq):
            if blocks[i][j] is None:
                blocks[i][j] = _sp.csr_matrix((N_per[i], N_per[j]))

    return sp_bmat(blocks, format='csr')


def _color_columns(sparsity):
    """Greedy colouring: columns of one colour share no nonzero row."""
    N = sparsity.shape[1]
    # col_adj[i,j] > 0  iff columns i and j share a nonzero row
    col_adj = (sparsity.T @ sparsity).tocsr()
    col_adj.setdiag(0)
    col_adj.eliminate_zeros()

    colors   = np.full(N, -1, dtype=np.int32)
    max_deg  = int(np.diff(col_adj.indptr).max()) if N > 0 else 0
    used_buf = np.zeros(max_deg + 2, dtype=bool)

    for col in range(N):
        start, end = col_adj.indptr[col], col_adj.indptr[col + 1]
        nbr_colors = colors[col_adj.indices[start:end]]
        nbr_colors = nbr_colors[nbr_colors >= 0]
        if len(nbr_colors):
            n_needed = int(nbr_colors.max()) + 2
            used_buf[:n_needed] = False
            used_buf[nbr_colors] = True
            colors[col] = int(np.argmin(used_buf[:n_needed]))
        else:
            colors[col] = 0
    return colors


# Relative tolerance of the inner solve.  Newton removes what is left, so a
# tighter value costs GMRES iterations without improving the answer.
_GMRES_RTOL = 1e-5


def _row_weights(A):
    """1 / max|a_ij| for each row (1 for an empty row)."""
    big = abs(A).max(axis=1).toarray().ravel()
    return 1.0 / np.where(big > 0, big, 1.0)


def _gmres_scaled(J, r, scale, slices):
    """
    Solve  J·dy = r  by preconditioned GMRES on the scaled system.
    Returns (dy, label, converged).

    Rows are scaled by their largest entry and columns by the size of their
    field.  Dirichlet rows have coefficient 1 and interior rows ~D/dx², which
    can differ by many orders of magnitude; without scaling AMG-GMRES stalls
    and the ILU factorisation breaks down.
    """
    N = len(r)
    A = (J @ sp.diags(scale)).tocsr()
    w = _row_weights(A)
    A = (sp.diags(w) @ A).tocsr()
    b = w * r
    try:
        import pyamg
    except ImportError:
        pyamg = None
    label = 'AMG-GMRES' if pyamg is not None else 'ILU-GMRES'
    try:
        if pyamg is not None:
            # one multigrid hierarchy per field; GMRES handles the coupling
            amg = [pyamg.smoothed_aggregation_solver(A[sl, sl]).aspreconditioner()
                   for sl in slices]
            M   = spla.LinearOperator((N, N), lambda v: np.concatenate(
                [m @ v[sl] for m, sl in zip(amg, slices)]))
        else:
            M = spla.LinearOperator(
                (N, N), spla.spilu(A.tocsc(), fill_factor=10).solve)
        # maxiter counts restart cycles of 20 iterations each
        try:
            z, info = spla.gmres(A, b, M=M, rtol=_GMRES_RTOL, maxiter=25)
        except TypeError:       # scipy < 1.12 calls rtol 'tol'
            z, info = spla.gmres(A, b, M=M, tol=_GMRES_RTOL, maxiter=25)
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return np.full(N, np.nan), label, False
    return scale * z, label, bool(info == 0 and np.all(np.isfinite(z)))


def _field_scale(y, slices):
    """max|phi| of each field, spread over its unknowns (1 for a zero field)."""
    scale = np.ones(len(y))
    for sl in slices:
        m = float(np.max(np.abs(y[sl])))
        if m > 0:
            scale[sl] = m
    return scale


def _assemble_jacobian_sparse(rhs_fn, y, R0, sparsity, colors, scale):
    """
    Sparse forward-difference Jacobian  J = dR/dy  at y, one RHS evaluation
    per colour.  The step is relative to the size of each field.

    Far from the solution R0 can be so large that such a step is lost in its
    roundoff (e.g. a large source and a zero guess).  The step is then
    increased; later iterations, with a smaller R0, recover the small step.

    Returns (J_csr, nfev).
    """
    N    = len(y)
    eps  = np.finfo(float).eps
    pat  = sparsity.tocoo()
    n_colors = int(colors.max()) + 1
    nfev = 0

    for grow in (1.0, 1e3, 1e6, 1e9):
        h    = (y + np.sqrt(eps) * grow * scale) - y    # step actually taken
        vals = np.zeros(pat.nnz)
        for c in range(n_colors):
            dR    = rhs_fn(y + np.where(colors == c, h, 0.0)) - R0
            nfev += 1
            here  = colors[pat.col] == c
            vals[here] = dR[pat.row[here]] / h[pat.col[here]]
        J = sp.csr_matrix((vals, (pat.row, pat.col)), shape=(N, N))

        noise = eps * np.abs(R0) / h
        big   = abs(J).max(axis=1).toarray().ravel()
        if not np.any(noise > 1e-3 * big):
            break

    return J, nfev


def _solve_nonlinear_sparse(rhs_fn, y0, sparsity, slices, tol=1e-8, maxiter=50,
                            iterative=False):
    """
    Sparse Newton solver for  R(y) = 0.

    At each iteration:
        J · Δy = -R(y)              (sparse direct solve, or GMRES)
        y  ←  y + alpha * Δy        (backtracking line search on alpha)

    Every test is independent of units and grid spacing:

    - Rows are scaled by their largest Jacobian entry, so a wall residual
      (in units of phi) and an interior residual (phi/time, growing as D/dx²)
      are comparable in the line search.
    - A field has converged when its Newton correction, which estimates the
      error, is below tol·max|phi|, or its residual is at roundoff.

    slices    : list of slice — location of each field in y.
    iterative : bool — solve each step by preconditioned GMRES.  If GMRES
                fails, warn and use direct solves from then on.

    Returns (y, R_final, nfev, success, message).
    """
    y      = y0.copy()
    R      = rhs_fn(y)
    nfev   = 1
    colors = _color_columns(sparsity)
    change = np.inf
    inner  = 'direct solve'
    eps    = np.finfo(float).eps
    seen   = np.zeros(len(y))       # largest value each field has reached

    def fail(why):
        return y, R, nfev, False, (
            f'Newton ({inner}): {why} (max|R|={np.max(np.abs(R)):.2e})')

    for k in range(maxiter + 1):
        scale = _field_scale(y, slices)
        J, n  = _assemble_jacobian_sparse(rhs_fn, y, R, sparsity, colors, scale)
        nfev += n
        seen  = np.maximum(seen, scale)
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(J.data))):
            return fail(f'non-finite RHS at iteration {k}')

        floor    = 10 * eps * (abs(J) @ np.abs(y))
        at_floor = [bool(np.all(np.abs(R[sl]) <= floor[sl])) for sl in slices]
        done     = (f'Newton ({inner}) converged, iterations={k}, '
                    f'max|R|={np.max(np.abs(R)):.2e}')
        if all(at_floor):
            return y, R, nfev, True, done

        w  = _row_weights(J)
        ok = False
        if iterative:
            dy, inner, ok = _gmres_scaled(J, -R, scale, slices)
            if not ok:
                warnings.warn(
                    f"{inner} did not converge at Newton iteration {k}; "
                    f"continuing with direct solves.",
                    RuntimeWarning, stacklevel=4)
                iterative = False
        if not ok:
            inner = 'direct solve'
            try:
                dy = spsolve((sp.diags(w) @ J).tocsr(), -w * R)
            except Exception as e:
                return fail(f'linear solve failed at iteration {k}: {e}')
        if not np.all(np.isfinite(dy)):
            return fail(f'singular Jacobian at iteration {k}')

        # eps*seen lets a field whose steady value is zero converge
        small  = np.abs(dy) <= np.maximum(tol * scale, eps * seen)
        change = float(np.max(np.abs(dy) / scale))
        if all(ok or np.all(small[sl]) for ok, sl in zip(at_floor, slices)):
            y     = y + dy
            R     = rhs_fn(y)
            nfev += 1
            return y, R, nfev, True, (
                f'Newton ({inner}) converged, iterations={k + 1}, '
                f'max|R|={np.max(np.abs(R)):.2e}')
        if k == maxiter:
            break

        # Backtracking: halve alpha until the scaled residual decreases
        merit = np.max(w * np.abs(R) / scale)
        alpha = 1.0
        for _ in range(10):
            y_new = y + alpha * dy
            R_new = rhs_fn(y_new)
            nfev += 1
            if np.max(w * np.abs(R_new) / scale) < merit:
                break
            alpha *= 0.5
        y, R = y_new, R_new

    return fail(f'did not converge in {maxiter} iterations, '
                f'last relative change {change:.1e}')


# ---------------------------------------------------------------------------
# PDESystem — couples PDE descriptors and owns the solver
# ---------------------------------------------------------------------------

class PDESystem:
    """
    Couple a list of PDE descriptors into a solvable system.

    PDESystem owns the time integration and steady-state solve.  It is the
    only object in uPDE that calls scipy solvers directly.

    State vector layout
    -------------------
    All fields are concatenated into a single flat array ``y`` of length
    ``sum(eq.n_total for eq in equations)``.  The fields appear in the order
    they were passed to the constructor::

        y = [phi_0.ravel(), phi_1.ravel(), ..., phi_k.ravel()]

    For 1D equations ``phi_i`` has shape ``(nx,)``.
    For 2D equations ``phi_i`` has shape ``(nx, ny)`` and is stored in
    row-major (C) order: index ``i*ny + j`` corresponds to grid point
    ``(x[i], y[j])``.

    This layout is used consistently by ``_rhs``, ``_rhs_steady``,
    ``PDEUnsteadySolution``, and ``PDESteadySolution``.  Any extension that
    adds a new solver path must respect the same convention.

    Parameters
    ----------
    equations : list of PDE

    Raises at construction time
    ---------------------------
    TypeError  — if any element is not a PDE
    ValueError — duplicate field names
    ValueError — grid size mismatch between equations
    ValueError — any callable references an undeclared field
    """

    def __init__(self, equations):
        for eq in equations:
            if not isinstance(eq, PDE):
                raise TypeError(
                    f"PDESystem expects PDE objects; got {type(eq)}"
                )

        fields = [eq.field for eq in equations]
        seen   = set()
        for f in fields:
            if f in seen:
                raise ValueError(f"Duplicate field '{f}' in PDESystem")
            seen.add(f)

        n_total = equations[0].n_total
        for eq in equations:
            if eq.n_total != n_total:
                raise ValueError(
                    f"Grid size mismatch: '{eq.field}' has {eq.n_total} DOFs, "
                    f"expected {n_total}"
                )

        field_set = set(fields)
        for eq in equations:
            unknown = eq.field_refs() - field_set
            if unknown:
                raise ValueError(
                    f"Equation for '{eq.field}' references undeclared "
                    f"field(s): {unknown}.  Declared fields: {fields}"
                )

        self.equations = equations
        self.fields    = fields
        self.n_total   = n_total

    # ------------------------------------------------------------------
    # Public API: solve
    # ------------------------------------------------------------------

    def solve(self, t_span, ICs=None, method='RK45', t_eval=None, **kwargs):
        """
        Solve the coupled PDE system.

        Parameters
        ----------
        t_span : (t0, tf)
        ICs    : dict, optional
                 field -> initial condition (scalar | ndarray | callable)
                 Overrides or supplements ICs set via eq.set_ic().
                 callable: 1D → ic(x), 2D → ic(x, y) with meshgrid arrays
        method : str passed to solve_ivp (default 'RK45')
        t_eval : optional array of output times
        **kwargs : forwarded to solve_ivp (rtol, atol, max_step, ...)

        Returns
        -------
        PDEUnsteadySolution
          1D fields: shape (nx, nt)
          2D fields: shape (nx, ny, nt)
        """
        ICs = dict(ICs) if ICs is not None else {}

        # Normalise ICs passed in dict
        for f, val in ICs.items():
            eq = self._eq_by_field(f)
            if callable(val):
                if eq.is_2d:
                    ICs[f] = np.asarray(val(eq.X, eq.Y), dtype=float).ravel()
                else:
                    ICs[f] = np.asarray(val(eq.x1d), dtype=float).ravel()
            elif np.isscalar(val):
                ICs[f] = np.full(eq.n_total, float(val))
            else:
                ICs[f] = np.asarray(val, dtype=float).ravel()

        # Fill in per-equation ICs where not overridden
        for eq in self.equations:
            if eq.field not in ICs:
                arr = eq._resolve_ic()
                if arr is None:
                    raise ValueError(
                        f"No initial condition for field '{eq.field}'. "
                        f"Use eq.set_ic() or pass ICs={{'{eq.field}': ...}} to solve()."
                    )
                ICs[eq.field] = arr

        # Snap Dirichlet boundary points to their t=t0 values.
        # In 2D, apply y-normal BCs (bottom/top) first, then x-normal BCs
        # (left/right) so that corners are owned by the x-direction walls.
        # This gives a consistent IC that matches what _apply_bcs enforces
        # during time integration.
        t0 = t_span[0]
        for eq in self.equations:
            ic_2d = ICs[eq.field].reshape(eq.nx, eq.ny) if eq.is_2d \
                    else ICs[eq.field]
            if eq.is_2d:
                # Pass 1: y-normal walls (bottom/top)
                for bc in eq._bcs:
                    if bc.kind == 'dirichlet' and bc.normal in ('y-', 'y+', None):
                        ic_2d[bc.mask] = bc.get_value(t0)
                # Pass 2: x-normal walls (left/right) — overwrites corners
                for bc in eq._bcs:
                    if bc.kind == 'dirichlet' and bc.normal in ('x-', 'x+'):
                        ic_2d[bc.mask] = bc.get_value(t0)
            else:
                for bc in eq._bcs:
                    if bc.kind == 'dirichlet':
                        ic_2d[bc.mask] = bc.get_value(t0)
            # Snap interior Dirichlet BCs (obstacles / inclusions)
            for ibc in eq._interior_bcs:
                if ibc.kind == 'dirichlet':
                    v = ibc.get_value(t0)
                    if v is not None:
                        ic_2d[ibc.mask] = v
            ICs[eq.field] = ic_2d.ravel()

        y0  = np.concatenate([ICs[f] for f in self.fields])

        # For implicit methods (BDF, Radau, LSODA) automatically supply the
        # sparsity pattern so scipy uses finite-difference Jacobian colouring
        # instead of a dense O(N^2) finite-difference Jacobian.
        # Users can override by passing jac_sparsity=... explicitly.
        _implicit = {'BDF', 'Radau', 'LSODA'}
        if method in _implicit and 'jac_sparsity' not in kwargs:
            kwargs['jac_sparsity'] = _build_sparsity(self.equations)

        ivp = solve_ivp(
            self._rhs, t_span, y0,
            method=method, t_eval=t_eval, **kwargs
        )
        return PDEUnsteadySolution(ivp, self.equations)

    def solve_steady(self, guess=None, *, tol=1e-8, iterative=False, maxiter=50):
        """
        Solve the coupled steady-state system RHS(phi_1, phi_2, ...) = 0 by
        Newton's method.  A linear problem takes one Newton step.

        Parameters
        ----------
        guess  : dict, optional
                 {field_name: array | scalar} initial guess per field.
                 Any unspecified field defaults to zeros.
        tol    : float
                 Newton stops when its correction to each field is below
                 tol times the field's largest value.  Default 1e-8.
        iterative : bool
                 How each Newton step is solved.
                 False (default) — sparse direct solve (LU).
                 True            — GMRES, preconditioned by AMG if the optional
                                   package pyamg is installed, else by ILU.
                                   For large 2D grids.  Falls back to direct
                                   solves with a warning if GMRES fails.
        maxiter : int
                 Maximum Newton iterations.  Default 50.

        Returns
        -------
        PDESteadySolution

        Example — steady heat conduction
        --------------------------------
        eq = PDE('T', x=x)
        eq.add_diffusion(diffusivity=1.0)
        eq.set_bc(side='left',  kind='dirichlet', value=1.0)
        eq.set_bc(side='right', kind='dirichlet', value=0.0)
        sol = PDESystem([eq]).solve_steady()               # direct, fast
        sol = PDESystem([eq]).solve_steady(iterative=True) # AMG/ILU-GMRES

        Example — coupled steady reaction-diffusion (nonlinear)
        --------------------------------------------------------
        sol = PDESystem([eqA, eqB]).solve_steady(
            guess={'cA': np.ones(nx)*5, 'cB': np.ones(nx)*5}
        )
        """
        guess = dict(guess) if guess is not None else {}

        # Build flat initial guess vector
        y0_parts = []
        for eq in self.equations:
            g = guess.get(eq.field, None)
            if g is None:
                y0_parts.append(np.zeros(eq.n_total))
            elif np.isscalar(g):
                y0_parts.append(np.full(eq.n_total, float(g)))
            else:
                y0_parts.append(np.asarray(g, dtype=float).ravel())
        y0 = np.concatenate(y0_parts)
        N  = len(y0)

        sparsity = _build_sparsity(self.equations)

        y0_frozen = y0.copy()   # capture initial guess for interior Neumann pins
        def rhs_steady_with_frozen(y):
            return self._rhs_steady(y, y0_frozen=y0_frozen)
        ends   = np.cumsum([eq.n_total for eq in self.equations])
        slices = [slice(e - eq.n_total, e) for e, eq in zip(ends, self.equations)]
        x, fun, nfev, success, message = _solve_nonlinear_sparse(
            rhs_steady_with_frozen, y0, sparsity, slices, tol=tol,
            maxiter=maxiter, iterative=iterative
        )
        return PDESteadySolution(
            x=x, fun=fun, equations=self.equations,
            success=success, message=message,
            nfev=nfev,
        )

    # ------------------------------------------------------------------
    # Internal: residual for solve_steady
    # ------------------------------------------------------------------

    def _rhs_steady(self, y, y0_frozen=None):
        """
        Residual function for the steady-state solver: R(y) = 0 at steady state.

        Almost identical to ``_rhs(t=0, y)`` but with one critical difference
        in how Dirichlet boundary conditions are enforced.

        In the transient solver, Dirichlet BC nodes have their RHS set to
        ``dvalue/dt`` (zero for constant BCs).  This works because solve_ivp
        evolves the state forward in time and the BC node never drifts from
        its prescribed value.

        In the steady-state solver, the optimizer is free to move *any* DOF
        including BC nodes.  Setting ``R[mask] = 0`` (i.e. ``dvalue/dt = 0``)
        would make the BC rows trivially satisfied for *any* value of phi,
        leaving those DOFs unconstrained.  Instead we use the residual form::

            R[mask] = phi[mask] - value = 0

        which explicitly pins the BC nodes to their prescribed values and gives
        the optimizer a non-trivial equation to satisfy there.

        Interior Neumann nodes are frozen to their initial-guess values via
        ``R[mask] = phi[mask] - y0_frozen[mask]``, giving a unit diagonal in
        the Jacobian and leaving those DOFs unchanged during Newton iteration.
        """
        # Re-use transient _rhs machinery at t=0 to get stencil contributions
        rhs_flat = self._rhs(0.0, y)

        # Now fix up Dirichlet BC nodes: replace dvalue/dt=0 with phi-value=0
        offset = 0
        for eq in self.equations:
            chunk = y[offset:offset + eq.n_total]
            phi   = chunk.reshape(eq.nx, eq.ny) if eq.is_2d else chunk
            rhs   = rhs_flat[offset:offset + eq.n_total].reshape(phi.shape)

            # Domain-edge Dirichlet BCs
            for bc in eq._bcs:
                if bc.kind == 'dirichlet':
                    val = bc.get_value(0.0)
                    if val is None:
                        val = 0.0
                    rhs[bc.mask] = phi[bc.mask] - val

            # Interior Dirichlet BCs (obstacles)
            for ibc in eq._interior_bcs:
                if ibc.kind == 'dirichlet':
                    val = ibc.get_value(0.0)
                    if val is None:
                        val = 0.0
                    rhs[ibc.mask] = phi[ibc.mask] - val
                elif ibc.kind == 'neumann':
                    # Solid nodes have RHS=0 and no neighbour reads them, which
                    # would make the Jacobian singular.  Pin them to the guess.
                    if y0_frozen is not None:
                        frozen_chunk = y0_frozen[offset:offset + eq.n_total]
                        frozen_phi   = frozen_chunk.reshape(phi.shape)
                        rhs[ibc.mask] = phi[ibc.mask] - frozen_phi[ibc.mask]
                    else:
                        rhs[ibc.mask] = 0.0

            rhs_flat[offset:offset + eq.n_total] = rhs.ravel()
            offset += eq.n_total

        return rhs_flat

    # ------------------------------------------------------------------

    def _rhs(self, t, y):
        """
        Evaluate the coupled RHS for scipy.integrate.solve_ivp: dy/dt = F(t, y).

        This is the core of the method-of-lines assembly.  The steps are:

        1. **Unpack** the flat state vector ``y`` into per-field shaped arrays
           (``(nx,)`` for 1D, ``(nx, ny)`` for 2D).  Two copies are kept:
           ``fields_flat`` (flat, for slicing back into ``y``) and
           ``fields_nd`` (shaped, for passing to stencil functions and
           user callables).

        2. **Assemble** the spatial RHS for each equation by evaluating every
           registered term (advection, diffusion, source, flux, add_term) using
           the current fields and BC-aware stencil functions.  All operators
           receive shaped arrays; the result accumulates into ``rhs_nd``.

        3. **Apply BCs** via ``_apply_bcs``: Dirichlet nodes have their RHS
           replaced by ``dvalue/dt`` (zero for constant BCs, finite-differenced
           for callable BCs); Neumann nodes are corrected for the non-periodic
           ghost cell.

        4. **Repack** the shaped RHS arrays back into a single flat array and
           return it to solve_ivp.

        Parameters
        ----------
        t : float        current solver time
        y : (N,) array   flat state vector (see class docstring for layout)

        Returns
        -------
        dydt : (N,) array   flat RHS vector, same layout as y
        """
        fields_flat = {}   # flat  (n_total,)
        fields_nd   = {}   # shaped (nx,) or (nx,ny)
        offset = 0
        for eq in self.equations:
            chunk = y[offset:offset + eq.n_total]
            fields_flat[eq.field] = chunk
            fields_nd[eq.field]   = chunk.reshape(eq.nx, eq.ny) if eq.is_2d \
                                    else chunk
            offset += eq.n_total

        rhs_nd = {eq.field: np.zeros((eq.nx, eq.ny) if eq.is_2d else (eq.nx,))
                  for eq in self.equations}

        solids = {eq.field: eq._solid_mask() for eq in self.equations}

        for eq in self.equations:
            phi    = fields_nd[eq.field]
            coords = eq._coords()
            rhs    = rhs_nd[eq.field]

            # --- Advection: convective form  -c * dphi/d{x,y}, upwind on sign(c) ---
            bct = eq._bc_types_2d() if eq.is_2d else {}
            sol = solids[eq.field]      # zero-flux obstacle, or None
            for term in eq._advection:
                scheme = term.get('scheme', 'upwind')
                if eq.is_2d:
                    if scheme == 'central':
                        conv2d = _convect_central_2d
                    elif scheme == 'upwind':
                        conv2d = _convect_2d
                    else:
                        def conv2d(phi, c, d, axis, bc_lo, bc_hi, solid, _s=scheme):
                            return _convect_limited(phi, c, d, _s, axis,
                                                    bc_lo, bc_hi, solid)
                    if term['velocity_x'] is not None:
                        cx  = _call(term['velocity_x'], coords, fields_nd, t=t)
                        rhs -= conv2d(phi, cx, eq.dx, axis=0,
                                      bc_lo=bct['x-'], bc_hi=bct['x+'], solid=sol)
                    if term['velocity_y'] is not None:
                        cy  = _call(term['velocity_y'], coords, fields_nd, t=t)
                        rhs -= conv2d(phi, cy, eq.dy, axis=1,
                                      bc_lo=bct['y-'], bc_hi=bct['y+'], solid=sol)
                else:
                    c     = _call(term['velocity'], coords, fields_nd, t=t)
                    bc_lo = 'periodic' if any(bc.kind=='periodic' for bc in eq._bcs) else 'none'
                    bc_hi = bc_lo
                    if scheme == 'upwind':
                        rhs -= _convect_1d(phi, c, eq.dx, bc_lo, bc_hi, sol)
                    elif scheme == 'central':
                        rhs -= _convect_central_1d(phi, c, eq.dx, bc_lo, bc_hi, sol)
                    else:
                        rhs -= _convect_limited_1d(phi, c, eq.dx, scheme,
                                                   bc_lo, bc_hi, sol)

            # --- Diffusion ---
            for term in eq._diffusion:
                if eq.is_2d:
                    gn = eq._neumann_g_2d(t)
                    if term['diffusivity_x'] is not None:
                        Dx   = _call(term['diffusivity_x'], coords, fields_nd, t=t)
                        rhs += _diffuse_2d(phi, Dx, eq.dx, axis=0,
                                           bc_lo=bct['x-'], bc_hi=bct['x+'],
                                           g_lo=gn['x-'], g_hi=gn['x+'], solid=sol)
                    if term['diffusivity_y'] is not None:
                        Dy   = _call(term['diffusivity_y'], coords, fields_nd, t=t)
                        rhs += _diffuse_2d(phi, Dy, eq.dy, axis=1,
                                           bc_lo=bct['y-'], bc_hi=bct['y+'],
                                           g_lo=gn['y-'], g_hi=gn['y+'], solid=sol)
                else:
                    D    = _call(term['diffusivity'], coords, fields_nd, t=t)
                    lo, hi = eq._bc_1d(t)
                    rhs += _diffuse_1d(phi, D, eq.dx, lo, hi, sol)

            # --- Sources ---
            for term in eq._sources:
                rhs += _call(term['expr'], coords, fields_nd, t=t)

            # --- Conservation-law fluxes: -dF/dx [-dG/dy] ---
            # flux callables take the field array directly: F(phi) -> ndarray
            for term in eq._fluxes:
                if eq.is_2d and term['scheme'] in _LIMITED_SCHEMES:
                    for key, d, ax, lo, hi in (('flux_x', eq.dx, 0, 'x-', 'x+'),
                                               ('flux_y', eq.dy, 1, 'y-', 'y+')):
                        if term.get(key) is not None:
                            rhs -= _flux_limited(term[key], phi, d,
                                                 term['scheme'], ax,
                                                 bct[lo], bct[hi], sol)
                    continue
                if eq.is_2d:
                    if term.get('flux_x') is not None:
                        fn = term['flux_x']
                        F  = fn(phi)
                        if term['scheme'] == 'central':
                            rhs -= _central_flux_2d(F, eq.dx, axis=0,
                                                    bc_lo=bct['x-'], bc_hi=bct['x+'],
                                                    solid=sol)
                        else:
                            a = _wave_speed(fn, phi)
                            rhs -= _upwind_flux_2d(F, a, phi, eq.dx, axis=0,
                                                   bc_lo=bct['x-'], bc_hi=bct['x+'],
                                                   solid=sol)
                    if term.get('flux_y') is not None:
                        fn = term['flux_y']
                        F  = fn(phi)
                        if term['scheme'] == 'central':
                            rhs -= _central_flux_2d(F, eq.dy, axis=1,
                                                    bc_lo=bct['y-'], bc_hi=bct['y+'],
                                                    solid=sol)
                        else:
                            a = _wave_speed(fn, phi)
                            rhs -= _upwind_flux_2d(F, a, phi, eq.dy, axis=1,
                                                   bc_lo=bct['y-'], bc_hi=bct['y+'],
                                                   solid=sol)
                else:
                    fn = term['flux']
                    bc_lo = 'periodic' if any(bc.kind == 'periodic'
                                              for bc in eq._bcs) else 'none'
                    if term['scheme'] in _LIMITED_SCHEMES:
                        rhs -= _flux_limited_1d(fn, phi, eq.dx, term['scheme'],
                                                bc_lo, bc_lo, sol)
                        continue
                    F  = fn(phi)
                    if term['scheme'] == 'central':
                        rhs -= _central_flux_1d(F, eq.dx, bc_lo, bc_lo, sol)
                    else:
                        a = _wave_speed(fn, phi)
                        rhs -= _upwind_flux_1d(F, a, phi, eq.dx, bc_lo, bc_lo, sol)

            # --- Generic add_term callables ---
            if eq._generic_terms:
                ops = _build_operators(eq, fields_nd, t=t, equations={
                    e.field: e for e in self.equations})
                for fn in eq._generic_terms:
                    sig    = inspect.signature(fn)
                    params = sig.parameters
                    has_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in params.values()
                    )
                    if has_var_kw:
                        # Inject all operators and all fields
                        kwargs = {**ops, **fields_nd}
                    else:
                        kwargs = {}
                        for name in params:
                            if name in fields_nd:
                                kwargs[name] = fields_nd[name]
                            elif name in ops:
                                kwargs[name] = ops[name]
                    rhs += fn(**kwargs)

            # --- Domain-edge boundary conditions ---
            rhs = _apply_bcs(eq, rhs, phi, t)

            # --- Interior obstacle / inclusion BCs ---
            # Applied last so they always override stencil values at
            # masked (solid) points, regardless of what the stencil computed.
            for ibc in eq._interior_bcs:
                if ibc.kind == 'dirichlet':
                    v = ibc.get_value(t)
                    if v is not None:
                        # Constant or time-varying scalar value:
                        # set dφ/dt = 0 (constant) or dvalue/dt (time-varying)
                        if callable(ibc.value):
                            dt_fd = 1e-8
                            dvdt  = (ibc.value(t + dt_fd) - ibc.value(t)) / dt_fd
                            rhs[ibc.mask] = dvdt
                        else:
                            rhs[ibc.mask] = 0.0
                    else:
                        # Spatial callable value(x[,y]): freeze at IC value
                        rhs[ibc.mask] = 0.0
                elif ibc.kind == 'neumann':
                    # Solid nodes are not evolved.  The stencils above never
                    # read them, so their value has no effect on the fluid.
                    rhs[ibc.mask] = 0.0

            rhs_nd[eq.field] = rhs

        return np.concatenate([rhs_nd[eq.field].ravel() for eq in self.equations])

    # ------------------------------------------------------------------

    def _eq_by_field(self, field):
        for eq in self.equations:
            if eq.field == field:
                return eq
        raise KeyError(field)

    def __repr__(self):
        lines = [f"PDESystem({len(self.equations)} equations)"]
        for eq in self.equations:
            lines.append(f"  {eq}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Discretisation — module-level, independently testable
# ---------------------------------------------------------------------------

def _upwind_1d(phi, c, dx):
    """First-order upwind -d(c·phi)/dx in 1D."""
    phi_l = np.roll(phi,  1)
    phi_r = np.roll(phi, -1)
    F     = c * phi
    F_l   = np.roll(c, 1) * phi_l
    dFdx  = np.where(
        c >= 0,
        (F - F_l) / dx,
        (np.roll(c, -1) * phi_r - F) / dx,
    )
    return -dFdx


def _ghost_pad(arr, axis, bc_lo, bc_hi):
    """
    Pad arr by one ghost cell on each end along axis.

    Ghost value choice:
      'periodic'              -- wrap from opposite end
      'dirichlet'/'neumann'/'none' -- replicate boundary value
        (zero-gradient ghost; Dirichlet rows are overwritten by _apply_bcs,
         Neumann flux correction is applied there too)
    """
    lo = np.take(arr, [-1] if bc_lo == 'periodic' else [0],  axis=axis)
    hi = np.take(arr, [0]  if bc_hi == 'periodic' else [-1], axis=axis)
    return np.concatenate([lo, arr, hi], axis=axis)


def _solid_neighbors(solid, axis, bc_lo='none', bc_hi='none'):
    """
    For each node, whether its low-side and high-side neighbour along `axis`
    is solid, i.e. whether the face between them is a zero-flux wall.
    Returns (lo, hi).  Ghost nodes outside the domain are not solid.
    """
    pad  = np.zeros_like(np.take(solid, [0], axis=axis))
    g_lo = np.take(solid, [-1], axis=axis) if bc_lo == 'periodic' else pad
    g_hi = np.take(solid, [0],  axis=axis) if bc_hi == 'periodic' else pad
    ext  = np.concatenate([g_lo, solid, g_hi], axis=axis)
    n    = solid.shape[axis]
    return (ext[_axis_slice(solid.ndim, axis, 0, n)],
            ext[_axis_slice(solid.ndim, axis, 2, n + 2)])


def _wall_values(l, c, r, solid, axis, bc_lo, bc_hi):
    """
    Neighbour values (l, r) of c with solid neighbours replaced by c, which
    makes the gradient zero on the face shared with a solid node.
    """
    if solid is None:
        return l, r
    s_lo, s_hi = _solid_neighbors(solid, axis, bc_lo, bc_hi)
    return np.where(s_lo, c, l), np.where(s_hi, c, r)


def _wall_fluxes(l, c, r, solid, axis, bc_lo, bc_hi):
    """
    Same for a nodal flux whose face value is the average of the two nodes:
    -c in place of a solid neighbour makes the face flux zero.
    """
    if solid is None:
        return l, r
    s_lo, s_hi = _solid_neighbors(solid, axis, bc_lo, bc_hi)
    return np.where(s_lo, -c, l), np.where(s_hi, -c, r)


def _close_faces(Fh, solid, axis, bc_lo, bc_hi):
    """Zero the n+1 face fluxes Fh on every face that touches a solid node."""
    if solid is None:
        return Fh
    n   = solid.shape[axis]
    ext = _ghost_pad(solid, axis, bc_lo, bc_hi)
    return np.where(ext[_axis_slice(solid.ndim, axis, 0, n + 1)]
                    | ext[_axis_slice(solid.ndim, axis, 1, n + 2)], 0.0, Fh)


def _mirror_ghosts(arr, axis, bc_lo, bc_hi, d=1.0, g_lo=0.0, g_hi=0.0):
    """
    Ghost nodes for second-derivative stencils on a node-based grid.

      'periodic'            -- wrap from the opposite end
      anything else         -- mirror ghost  arr[1] + 2*d*g  (low end),
                               arr[-2] + 2*d*g (high end), where g is the
                               prescribed outward normal derivative (0 for
                               zero flux / no BC).

    g_lo / g_hi may be scalars or arrays along the edge (shape of the
    remaining axis).  Returns (lo, hi), each with size 1 along `axis`.
    """
    def _edge(g):
        g = np.asarray(g, dtype=float)
        return np.expand_dims(g, axis) if g.ndim else g
    if bc_lo == 'periodic':
        lo = np.take(arr, [-1], axis=axis)
    else:
        lo = np.take(arr, [1], axis=axis) + 2.0 * d * _edge(g_lo)
    if bc_hi == 'periodic':
        hi = np.take(arr, [0], axis=axis)
    else:
        hi = np.take(arr, [-2], axis=axis) + 2.0 * d * _edge(g_hi)
    return lo, hi


def _neighbors(arr, axis, per):
    """Low- and high-side neighbours of every node, as writable arrays."""
    ext = _ghost_pad(arr, axis, per, per)
    n   = arr.shape[axis]
    return (ext[_axis_slice(arr.ndim, axis, 0, n)].copy(),
            ext[_axis_slice(arr.ndim, axis, 2, n + 2)].copy())


def _edge_nodes(c, l, r, axis):
    """
    For the low then the high end of `axis`: (index, inner), where
    `index` selects the edge nodes and `inner` is their neighbour value.
    """
    n = c.shape[axis]
    lo, hi = _axis_slice(c.ndim, axis, 0, 1), _axis_slice(c.ndim, axis, n - 1, n)
    return (lo, r[lo]), (hi, l[hi])


def _extrapolate_edges(c, l, r, axis):
    """
    Linear ghost  2*c_0 - c_1: the central difference becomes one-sided.
    With interior central differences this closure keeps the sum over the
    domain telescoping, and second-order accuracy overall.
    """
    for (ix, inner), ghost in zip(_edge_nodes(c, l, r, axis), (l, r)):
        ghost[ix] = 2.0 * c[ix] - inner


def _derivative_neighbors(c, axis, solid, per):
    """
    Neighbour values for a central first derivative, one-sided at every
    non-periodic edge.  Imposing the Neumann value there instead would
    freeze an outlet node in the absence of diffusion.
    """
    l, r = _neighbors(c, axis, per)
    l, r = _wall_values(l, c, r, solid, axis, per, per)
    if per != 'periodic':
        _extrapolate_edges(c, l, r, axis)
    return l, r


def _upwind_neighbors(c, axis, d, solid, per, edges, known=True):
    """
    Neighbour values for a one-sided (upwind) first derivative.  The ghost is
    read only where the flow enters: it gives the derivative g at a Neumann
    edge, the interior slope at a Dirichlet edge, and zero with no BC.
    """
    l, r = _neighbors(c, axis, per)
    l, r = _wall_values(l, c, r, solid, axis, per, per)
    if edges is not None and known:
        ends = _edge_nodes(c, l, r, axis)
        for (ix, inner), ghost, (neu, fix, g) in zip(ends, (l, r), edges):
            neu, fix, g = (np.expand_dims(a, axis) for a in (neu, fix, g))
            ghost[ix] = np.where(neu, c[ix] + d * g,
                                 np.where(fix, 2.0 * c[ix] - inner, c[ix]))
    return l, r


def _second_derivative(c, axis, d, solid, per, edges):
    """
    Central second derivative.  Neumann edges, and edges with no BC (g = 0),
    use the mirror ghost  c_1 + 2*d*g, as add_diffusion does.  At a Dirichlet
    edge, whose value only other equations can read, it takes the value of
    the next node.
    """
    l, r = _neighbors(c, axis, per)
    l, r = _wall_values(l, c, r, solid, axis, per, per)
    if edges is None:
        return (r - 2.0 * c + l) / d**2
    ends = _edge_nodes(c, l, r, axis)
    for (ix, inner), ghost, (neu, _, g) in zip(ends, (l, r), edges):
        ghost[ix] = inner + 2.0 * d * np.expand_dims(np.where(neu, g, 0.0), axis)
    out = (r - 2.0 * c + l) / d**2
    n   = c.shape[axis]
    for (ix, _), k, (_, fix, _) in zip(ends, (1, n - 2), edges):
        nxt  = _axis_slice(c.ndim, axis, k, k + 1)
        near = out[nxt] if solid is None else np.where(solid[nxt], 0.0, out[nxt])
        out[ix] = np.where(np.expand_dims(fix, axis), near, out[ix])
    return out


def _upwind_2d(phi, c, d, axis, bc_lo='none', bc_hi='none'):
    """First-order upwind -d(c*phi)/d{axis} in 2D with ghost-cell padding."""
    n       = phi.shape[axis]
    phi_ext = _ghost_pad(phi, axis, bc_lo, bc_hi)
    c_ext   = _ghost_pad(c,   axis, bc_lo, bc_hi)

    c_c   = np.take(c_ext,   range(1, n+1), axis=axis)
    phi_c = np.take(phi_ext, range(1, n+1), axis=axis)
    phi_r = np.take(phi_ext, range(2, n+2), axis=axis)
    phi_l = np.take(phi_ext, range(0, n),   axis=axis)
    c_r   = np.take(c_ext,   range(2, n+2), axis=axis)
    c_l   = np.take(c_ext,   range(0, n),   axis=axis)

    F_c = c_c * phi_c
    F_l = c_l * phi_l
    dFd = np.where(
        c_c >= 0,
        (F_c - F_l) / d,
        (c_r * phi_r - F_c) / d,
    )
    return -dFd


def _wave_speed(flux_fn, phi, eps=1e-6):
    """
    Estimate local wave speed a(phi) = dF/dphi by a central finite difference
    with a pointwise step h_i = eps * (1 + |phi_i|).

    The step is local so that a(phi_i) depends on phi_i only: a step scaled
    by a global max|phi| would couple every node to the arg-max node and
    break the stencil sparsity of the Jacobian.  Central differencing keeps
    the error O(h^2) at the same cost (two flux evaluations).
    """
    h = eps * (1.0 + np.abs(phi))
    return (flux_fn(phi + h) - flux_fn(phi - h)) / (2.0 * h)


def _convect_1d(phi, c, dx, bc_lo='none', bc_hi='none', solid=None):
    """
    Convective form  c * dphi/dx  with first-order upwinding on sign(c).
    Returns the term as-is (caller negates: rhs -= _convect_1d(...)).
    """
    p        = _ghost_pad(phi, 0, bc_lo, bc_hi)
    l, r     = _wall_values(p[:-2], phi, p[2:], solid, 0, bc_lo, bc_hi)
    dphi_bwd = (phi - l) / dx        # backward difference  (phi[i] - phi[i-1])
    dphi_fwd = (r - phi) / dx        # forward difference   (phi[i+1] - phi[i])
    return c * np.where(c >= 0, dphi_bwd, dphi_fwd)


def _convect_2d(phi, c, d, axis, bc_lo='none', bc_hi='none', solid=None):
    """
    Convective form  c * dphi/d{axis}  with first-order upwinding on sign(c).
    """
    n       = phi.shape[axis]
    phi_ext = _ghost_pad(phi, axis, bc_lo, bc_hi)
    phi_c   = np.take(phi_ext, range(1, n+1), axis=axis)
    phi_r   = np.take(phi_ext, range(2, n+2), axis=axis)
    phi_l   = np.take(phi_ext, range(0, n),   axis=axis)
    phi_l, phi_r = _wall_values(phi_l, phi_c, phi_r, solid, axis, bc_lo, bc_hi)
    dphi_bwd = (phi_c - phi_l) / d
    dphi_fwd = (phi_r - phi_c) / d
    return c * np.where(c >= 0, dphi_bwd, dphi_fwd)


def _upwind_flux(F, a, phi, d, axis=0, bc_lo='none', bc_hi='none', solid=None):
    """
    First-order upwind flux differencing  dF/d{axis}  (1D or 2D) with the
    local Lax-Friedrichs (Rusanov) face flux on the nodal states:

        F_{i+1/2} = (F_i + F_{i+1})/2 - alpha/2 * (phi_{i+1} - phi_i),
        alpha     = max(|a_i|, |a_{i+1}|),   a = dF/dphi.

    One flux per face, so the scheme is conservative even where a changes
    sign, and it spreads sonic expansion fans correctly (no stationary
    expansion shock).  For a linear flux F = c*phi it is exactly donor-cell
    upwinding.  This is the limited schemes' flux with zero slopes.

    Ghosts: wrapped for periodic, otherwise replicated (zero gradient).
    """
    n   = F.shape[axis]
    Fe  = _ghost_pad(F,   axis, bc_lo, bc_hi)
    ae  = np.abs(_ghost_pad(a, axis, bc_lo, bc_hi))
    pe  = _ghost_pad(phi, axis, bc_lo, bc_hi)
    lo  = _axis_slice(F.ndim, axis, 0, n + 1)      # node k-1 of face k
    hi  = _axis_slice(F.ndim, axis, 1, n + 2)      # node k   of face k
    Fh  = 0.5 * (Fe[lo] + Fe[hi]) - 0.5 * np.maximum(ae[lo], ae[hi]) * (pe[hi] - pe[lo])
    Fh  = _close_faces(Fh, solid, axis, bc_lo, bc_hi)
    return (Fh[_axis_slice(F.ndim, axis, 1, n + 1)]
            - Fh[_axis_slice(F.ndim, axis, 0, n)]) / d


def _upwind_flux_1d(F, a, phi, dx, bc_lo='none', bc_hi='none', solid=None):
    return _upwind_flux(F, a, phi, dx, 0, bc_lo, bc_hi, solid)


def _upwind_flux_2d(F, a, phi, d, axis, bc_lo='none', bc_hi='none', solid=None):
    return _upwind_flux(F, a, phi, d, axis, bc_lo, bc_hi, solid)


def _central_flux_1d(F, dx, bc_lo='none', bc_hi='none', solid=None):
    """Central differencing of flux  dF/dx  in 1D (ghosts as _ghost_pad)."""
    Fp = _ghost_pad(F, 0, bc_lo, bc_hi)
    l, r = _wall_fluxes(Fp[:-2], F, Fp[2:], solid, 0, bc_lo, bc_hi)
    return (r - l) / (2.0 * dx)


def _central_flux_2d(F, d, axis, bc_lo='none', bc_hi='none', solid=None):
    """Central differencing of flux  dF/d{axis}  in 2D."""
    n     = F.shape[axis]
    F_ext = _ghost_pad(F, axis, bc_lo, bc_hi)
    F_r   = np.take(F_ext, range(2, n+2), axis=axis)
    F_l   = np.take(F_ext, range(0, n),   axis=axis)
    F_l, F_r = _wall_fluxes(F_l, F, F_r, solid, axis, bc_lo, bc_hi)
    return (F_r - F_l) / (2.0 * d)


def _convect_central_1d(phi, c, dx, bc_lo='none', bc_hi='none', solid=None):
    """Convective form  c * dphi/dx  with second-order central differences."""
    p = _ghost_pad(phi, 0, bc_lo, bc_hi)
    l, r = _wall_values(p[:-2], phi, p[2:], solid, 0, bc_lo, bc_hi)
    return c * (r - l) / (2.0 * dx)


def _convect_central_2d(phi, c, d, axis, bc_lo='none', bc_hi='none', solid=None):
    """Convective form  c * dphi/d{axis}  with second-order central differences."""
    n       = phi.shape[axis]
    phi_ext = _ghost_pad(phi, axis, bc_lo, bc_hi)
    phi_r   = np.take(phi_ext, range(2, n+2), axis=axis)
    phi_l   = np.take(phi_ext, range(0, n),   axis=axis)
    phi_l, phi_r = _wall_values(phi_l, phi, phi_r, solid, axis, bc_lo, bc_hi)
    return c * (phi_r - phi_l) / (2.0 * d)


def _limited_slope(dm, dp, limiter):
    """
    Limited cell slope (times dx) from the backward and forward differences
    dm = phi_i - phi_{i-1} and dp = phi_{i+1} - phi_i.

    All four limiters return 0 at local extrema (dm*dp <= 0), which is what
    makes the reconstruction TVD.  With r = dm/dp the slope equals
    psi(r)*dp for the usual limiter function psi:
      minmod   : psi = max(0, min(1, r))
      van_leer : psi = (r + |r|) / (1 + |r|)
      superbee : psi = max(0, min(2r, 1), min(r, 2))
      mc       : psi = max(0, min(2r, (1 + r)/2, 2))
    """
    same = dm * dp > 0.0
    s    = np.sign(dm)
    am, ap = np.abs(dm), np.abs(dp)
    if limiter == 'minmod':
        out = s * np.minimum(am, ap)
    elif limiter == 'van_leer':
        denom = np.where(same, dm + dp, 1.0)
        out   = 2.0 * dm * dp / denom
    elif limiter == 'superbee':
        out = s * np.maximum(np.minimum(2.0 * am, ap), np.minimum(am, 2.0 * ap))
    elif limiter == 'mc':
        out = s * np.minimum(np.minimum(2.0 * am, 2.0 * ap), 0.5 * (am + ap))
    else:
        raise ValueError(f"unknown limiter {limiter!r}")
    return np.where(same, out, 0.0)


def _muscl_faces(phi, limiter, axis=0, bc_lo='none', bc_hi='none', solid=None):
    """
    MUSCL reconstruction of phi at the n+1 faces along `axis` (n nodes).

    Returns (uL, uR), each with n+1 entries along `axis`: face k sits
    between node k-1 and node k (face 0 is left of node 0, face n is right
    of node n-1).
      uL[k] -- value extrapolated from the low-side  cell (node k-1)
      uR[k] -- value extrapolated from the high-side cell (node k)

    Two ghost cells per end: wrapped for periodic, otherwise replicated
    (zero gradient).  Replicated ghosts give a zero limited slope in the
    boundary cells, so the scheme falls back to first-order upwind there.
    In 2D the reconstruction is applied dimension by dimension.

    Next to a solid node the slope is zero and both states on the shared
    face take the fluid value.
    """
    n  = phi.shape[axis]
    sl = lambda a, i, j: a[_axis_slice(a.ndim, axis, i, j)]     # views, no copy
    if bc_lo == 'periodic':
        lo = sl(phi, n - 2, n)
    else:
        lo = np.concatenate([sl(phi, 0, 1)] * 2, axis=axis)
    if bc_hi == 'periodic':
        hi = sl(phi, 0, 2)
    else:
        hi = np.concatenate([sl(phi, n - 1, n)] * 2, axis=axis)
    p   = np.concatenate([lo, phi, hi], axis=axis)          # nodes -2 .. n+1
    m   = n + 4
    pc  = sl(p, 1, m - 1)                                   # nodes -1 .. n
    dm  = pc - sl(p, 0, m - 2)
    dp  = sl(p, 2, m) - pc
    if solid is not None:
        s_lo, s_hi = _solid_neighbors(solid, axis, bc_lo, bc_hi)
        dm = np.where(_ghost_pad(s_lo, axis, bc_lo, bc_hi), 0.0, dm)
        dp = np.where(_ghost_pad(s_hi, axis, bc_lo, bc_hi), 0.0, dp)
    sig = _limited_slope(dm, dp, limiter)
    uL  = sl(pc, 0, n + 1) + 0.5 * sl(sig, 0, n + 1)
    uR  = sl(pc, 1, n + 2) - 0.5 * sl(sig, 1, n + 2)
    if solid is not None:
        ext  = _ghost_pad(solid, axis, bc_lo, bc_hi)
        s_l, s_r = sl(ext, 0, n + 1), sl(ext, 1, n + 2)
        uL, uR = np.where(s_l & ~s_r, uR, uL), np.where(s_r & ~s_l, uL, uR)
    return uL, uR


def _axis_slice(ndim, axis, i, j):
    """Index tuple selecting [i:j] along `axis` of an ndim array."""
    idx = [slice(None)] * ndim
    idx[axis] = slice(i, j)
    return tuple(idx)


def _muscl_faces_1d(phi, limiter, bc_lo='none', bc_hi='none'):
    """1D wrapper of _muscl_faces (kept for tests and readability)."""
    return _muscl_faces(phi, limiter, 0, bc_lo, bc_hi)


def _convect_limited(phi, c, d, limiter, axis=0, bc_lo='none', bc_hi='none',
                     solid=None):
    """
    Convective form  c * dphi/d{axis}  with limited (TVD) MUSCL reconstruction.
    Upwind side chosen by sign(c) at the node.  For constant c this is the
    standard conservative MUSCL scheme for linear advection.
    """
    n      = phi.shape[axis]
    uL, uR = _muscl_faces(phi, limiter, axis, bc_lo, bc_hi, solid)
    hi, lo = _axis_slice(phi.ndim, axis, 1, n + 1), _axis_slice(phi.ndim, axis, 0, n)
    d_pos  = (uL[hi] - uL[lo]) / d                                  # c >= 0
    d_neg  = (uR[hi] - uR[lo]) / d                                  # c <  0
    return c * np.where(c >= 0, d_pos, d_neg)


def _convect_limited_1d(phi, c, dx, limiter, bc_lo='none', bc_hi='none', solid=None):
    return _convect_limited(phi, c, dx, limiter, 0, bc_lo, bc_hi, solid)


def _flux_limited(flux_fn, phi, d, limiter, axis=0, bc_lo='none', bc_hi='none',
                  solid=None):
    """
    dF/d{axis} with limited MUSCL face states and the local Lax-Friedrichs
    (Rusanov) face flux

        F_face = (F(uL) + F(uR))/2 - alpha/2 * (uR - uL),
        alpha  = max(|F'(uL)|, |F'(uR)|).

    For a linear flux F = c*phi this reduces exactly to upwinding the
    reconstructed states.
    """
    n      = phi.shape[axis]
    uL, uR = _muscl_faces(phi, limiter, axis, bc_lo, bc_hi, solid)
    FL, FR = flux_fn(uL), flux_fn(uR)
    alpha  = np.maximum(np.abs(_wave_speed(flux_fn, uL)),
                        np.abs(_wave_speed(flux_fn, uR)))
    Fh     = 0.5 * (FL + FR) - 0.5 * alpha * (uR - uL)
    Fh     = _close_faces(Fh, solid, axis, bc_lo, bc_hi)
    return (Fh[_axis_slice(Fh.ndim, axis, 1, n + 1)]
            - Fh[_axis_slice(Fh.ndim, axis, 0, n)]) / d


def _flux_limited_1d(flux_fn, phi, dx, limiter, bc_lo='none', bc_hi='none', solid=None):
    return _flux_limited(flux_fn, phi, dx, limiter, 0, bc_lo, bc_hi, solid)


def _diffuse_1d(phi, D, dx, lo=('none', 0.0), hi=('none', 0.0), solid=None):
    """
    Conservative central d(D·dphi/dx)/dx in 1D.

    lo / hi : (kind, g) for each end, as returned by PDE._bc_1d.
      'periodic'            -- wrap around
      'neumann' (g)         -- mirror ghost  phi_-1 = phi_1 + 2*dx*g, where g
                               is the outward normal derivative.  At the
                               boundary node this gives the half-cell balance
                               2*D_f*(phi_1 - phi_0)/dx^2 + 2*D_f*g/dx.
      'dirichlet' / 'none'  -- mirror ghost with g = 0 (zero flux).  Dirichlet
                               rows are overwritten by _apply_bcs; a side with
                               no BC is therefore a natural zero-flux wall.

    solid : bool array | None -- no flux crosses a face shared with a solid node.
    """
    phi = np.asarray(phi, dtype=float)
    D   = np.broadcast_to(np.asarray(D, dtype=float), phi.shape)
    if solid is not None:
        return _diffuse_2d(phi, D, dx, 0, lo[0], hi[0], lo[1], hi[1], solid)
    if lo[0] == 'periodic':
        g_lo, D_lo = phi[-1], D[-1]
    else:
        g_lo, D_lo = phi[1] + 2.0 * dx * lo[1], D[1]
    if hi[0] == 'periodic':
        g_hi, D_hi = phi[0], D[0]
    else:
        g_hi, D_hi = phi[-2] + 2.0 * dx * hi[1], D[-2]
    p  = np.concatenate([[g_lo], phi, [g_hi]])
    De = np.concatenate([[D_lo], D,   [D_hi]])
    D_r = 0.5 * (De[1:-1] + De[2:])
    D_l = 0.5 * (De[1:-1] + De[:-2])
    return (D_r * (p[2:] - p[1:-1]) - D_l * (p[1:-1] - p[:-2])) / dx**2


def _open_edges(arr, solid, axis):
    """
    arr as seen by the mirror ghosts, which copy node 1 (or n-2).  If that
    node is solid, the edge node's own value is used instead.
    """
    if solid is None:
        return arr
    arr = arr.copy()
    ix  = lambda i: _axis_slice(arr.ndim, axis, i, i + 1)
    n   = arr.shape[axis]
    for edge, inner in ((0, 1), (n - 1, n - 2)):
        arr[ix(inner)] = np.where(solid[ix(inner)], arr[ix(edge)], arr[ix(inner)])
    return arr


def _diffuse_2d(phi, D, d, axis, bc_lo='none', bc_hi='none', g_lo=0.0, g_hi=0.0,
                solid=None):
    """
    Conservative central d(D*dphi/d{axis})/d{axis} in 2D.

    Same boundary treatment as _diffuse_1d, along `axis`: periodic edges
    wrap; all other edges use the mirror ghost phi[1] + 2*d*g with g the
    outward normal derivative (array along the edge, 0 = zero flux).
    Dirichlet rows are overwritten afterwards by _apply_bcs.

    solid : bool array | None -- no flux crosses a face shared with a solid
    node; values of phi and D inside the solid are never used.
    """
    n       = phi.shape[axis]
    D       = np.broadcast_to(np.asarray(D, dtype=float), phi.shape)
    p_lo, p_hi = _mirror_ghosts(_open_edges(phi, solid, axis), axis,
                                bc_lo, bc_hi, d, g_lo, g_hi)
    D_lo, D_hi = _mirror_ghosts(_open_edges(D, solid, axis), axis, bc_lo, bc_hi)
    phi_ext = np.concatenate([p_lo, phi, p_hi], axis=axis)
    D_ext   = np.concatenate([D_lo, D,   D_hi], axis=axis)

    phi_c = np.take(phi_ext, range(1, n+1), axis=axis)
    phi_r = np.take(phi_ext, range(2, n+2), axis=axis)
    phi_l = np.take(phi_ext, range(0, n),   axis=axis)
    D_c   = np.take(D_ext,   range(1, n+1), axis=axis)
    D_nr  = np.take(D_ext,   range(2, n+2), axis=axis)
    D_nl  = np.take(D_ext,   range(0, n),   axis=axis)
    phi_l, phi_r = _wall_values(phi_l, phi_c, phi_r, solid, axis, bc_lo, bc_hi)
    D_nl, D_nr   = _wall_values(D_nl,  D_c,   D_nr,  solid, axis, bc_lo, bc_hi)
    D_r   = 0.5 * (D_c + D_nr)
    D_l   = 0.5 * (D_c + D_nl)

    return (D_r * (phi_r - phi_c) - D_l * (phi_c - phi_l)) / d**2


def _apply_bcs(eq, rhs, phi, t):
    """
    Apply all BCs to the assembled rhs.

    Dirichlet: overwrite rhs at BC nodes with dvalue/dt (0 for constant BCs).
    Neumann 1D: nothing to do here -- _diffuse_1d applies the Neumann ghost
                directly, so advection and source terms at the boundary
                node are kept.
    Neumann 2D: likewise applied by _diffuse_2d (mirror ghost with the
                prescribed outward derivative, scaled by D).
    """
    if eq.is_2d:
        # --- Dirichlet 2D: y-walls first, x-walls second (corners -> x wins) ---
        for bc in eq._bcs:
            if bc.kind == 'dirichlet' and bc.normal in ('y-', 'y+', None):
                _set_dirichlet_rhs(rhs, bc, t)
        for bc in eq._bcs:
            if bc.kind == 'dirichlet' and bc.normal in ('x-', 'x+'):
                _set_dirichlet_rhs(rhs, bc, t)

    else:
        # --- 1D ---
        for bc in eq._bcs:
            if bc.kind == 'dirichlet':
                _set_dirichlet_rhs(rhs, bc, t)

    return rhs


def _set_dirichlet_rhs(rhs, bc, t):
    """Set rhs at Dirichlet BC nodes to dvalue/dt (0 for constant)."""
    if callable(bc.value):
        dt_fd = 1e-8
        dvdt  = (bc.value(t + dt_fd) - bc.value(t)) / dt_fd
        rhs[bc.mask] = dvdt
    else:
        rhs[bc.mask] = 0.0


def _infer_normal_2d(mask, shape):
    """
    Infer outward normal from which edge the masked points lie on.
    Raises if the mask spans multiple edges (ambiguous).
    """
    on_left   = np.any(mask[0,  :])
    on_right  = np.any(mask[-1, :])
    on_bottom = np.any(mask[:,  0])
    on_top    = np.any(mask[:, -1])
    edges = [on_left, on_right, on_bottom, on_top]
    if sum(edges) != 1:
        raise ValueError(
            "Cannot infer Neumann normal: mask spans multiple edges. "
            "Use set_bc(side=...) or set_bc(mask=...) with one edge at a time."
        )
    return ['x-', 'x+', 'y-', 'y+'][edges.index(True)]
