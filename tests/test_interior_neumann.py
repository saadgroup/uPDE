"""
test_interior_neumann.py — zero-flux obstacles, set_interior_bc(kind='neumann').

Covers
------
  solid values   — what is stored inside the obstacle never affects the fluid
  conservation   — a closed obstacle neither gains nor loses the field
  exact          — steady heating next to an insulated wall
  barriers       — a wall one node thick separates two regions
  coupling       — operators use the obstacle of the field they act on
  steady, NS     — Newton converges; cylinder flow does not see p inside
"""

import numpy as np
import pytest

from upde import PDE, PDESystem, NavierStokes2D

SCHEMES = ['upwind', 'central', 'minmod', 'van_leer', 'superbee', 'mc']


def _grid2(n=24):
    s = np.linspace(0.0, 1.0, n, endpoint=False)
    X, Y = np.meshgrid(s, s, indexing='ij')
    return s, X, Y


def _shapes(X, Y):
    disk = (X - 0.5)**2 + (Y - 0.45)**2 < 0.18**2
    thin = np.zeros_like(disk);  thin[11, 4:18] = True      # one node thick
    edge = np.zeros_like(disk);  edge[0:3, 5:9] = True      # touches the boundary
    return {'disk': disk, 'thin': thin, 'edge': edge}


TERMS = {
    'diffusion':   lambda eq, s: eq.add_diffusion(diffusivity=lambda x, y, T: 0.01 * (1 + T**2)),
    'Div_flux':    lambda eq, s: eq.add_term(lambda T, Div_flux_x, Div_flux_y:
                                             0.01 * (Div_flux_x(1.0, T) + Div_flux_y(1.0, T))),
    'Dxx':         lambda eq, s: eq.add_term(lambda T, Dxx, Dyy: 0.01 * (Dxx(T) + Dyy(T))),
    'Div':         lambda eq, s: eq.add_term(lambda T, Div_x, Div_y, Dxx, Dyy:
                                             Div_x(0.3, T) + Div_y(-0.2, T) + 0.02 * (Dxx(T) + Dyy(T))),
    'flux':        lambda eq, s: eq.add_flux(flux_x=lambda T: 0.3 * T**2, flux_y=lambda T: -0.2 * T, scheme=s),
}


class TestSolidValuesAreNeverUsed:

    @pytest.mark.parametrize('shape', ['disk', 'thin', 'edge'])
    @pytest.mark.parametrize('periodic', [True, False])
    @pytest.mark.parametrize('scheme', SCHEMES)
    def test_2d_all_terms(self, shape, periodic, scheme):
        s, X, Y = _grid2()
        mask = _shapes(X, Y)[shape]
        out  = []
        for inside in (0.0, 1e4):
            eq = PDE('T', x=s, y=s)
            for add in TERMS.values():
                add(eq, scheme)
            eq.add_advection(velocity_x=0.4, velocity_y=-0.3, scheme=scheme)
            eq.add_term(lambda T, Dx, Dy: 0.1 * (Dx(T) + Dy(T, 'upwind', c=1.0) + Dx(T, 'upwind', c=-1.0)))
            if periodic:
                eq.set_bc(kind='periodic', side='all')
            else:
                eq.set_bc(side='all', kind='neumann', value=0.7)
            eq.set_interior_bc(mask, kind='neumann')
            T = 1.0 + 0.5 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
            T[mask] = inside
            rhs = PDESystem([eq])._rhs(0.0, T.ravel()).reshape(T.shape)
            assert np.all(rhs[mask] == 0.0)
            out.append(rhs[~mask])
        assert np.array_equal(*out)

    @pytest.mark.parametrize('mask_at', [[0], [1], [5], [5, 6], [5, 7], [18], [19]])
    @pytest.mark.parametrize('scheme', SCHEMES)
    @pytest.mark.parametrize('bc', ['periodic', 'neumann', 'dirichlet'])
    def test_1d_all_terms(self, mask_at, scheme, bc):
        x    = np.linspace(0.0, 1.0, 20)
        mask = np.zeros(20, dtype=bool);  mask[mask_at] = True
        out  = []
        for inside in (0.0, 1e4):
            eq = PDE('T', x=x)
            eq.add_diffusion(diffusivity=lambda x, T: 0.01 * (1 + T**2))
            eq.add_advection(velocity=0.4, scheme=scheme)
            eq.add_flux(flux=lambda T: 0.3 * T**2, scheme=scheme)
            eq.add_term(lambda T, Dx, Dxx, Div_x, Div_flux_x:
                        Dx(T) + Dx(T, 'upwind', c=1.0) + Dxx(T) + Div_x(0.3, T) + Div_flux_x(T, T))
            if bc == 'periodic':
                eq.set_bc(kind='periodic')
            else:
                eq.set_bc(side='all', kind=bc, value=0.7)
            eq.set_interior_bc(mask, kind='neumann')
            T = 1.0 + 0.5 * np.sin(5 * x);  T[mask] = inside
            out.append(PDESystem([eq])._rhs(0.0, T)[~mask])
        assert np.array_equal(*out)


class TestConservation:

    @pytest.mark.parametrize('shape', ['disk', 'thin', 'edge'])
    @pytest.mark.parametrize('term', TERMS)
    @pytest.mark.parametrize('scheme', SCHEMES)
    def test_rate_of_change_of_total_is_zero(self, shape, term, scheme):
        s, X, Y = _grid2()
        mask = _shapes(X, Y)[shape]
        eq   = PDE('T', x=s, y=s)
        TERMS[term](eq, scheme)
        eq.set_bc(kind='periodic', side='all')
        eq.set_interior_bc(mask, kind='neumann')
        T   = 1.0 + 0.5 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
        rhs = PDESystem([eq])._rhs(0.0, T.ravel())
        assert np.max(np.abs(rhs)) > 1e-2
        assert abs(rhs.sum()) < 1e-11 * np.abs(rhs).sum()

    def test_insulated_body_leaks_nothing(self):
        """A box closed by an insulating ring keeps its heat."""
        s, X, Y = _grid2(32)
        r    = np.hypot(X - 0.5, Y - 0.5)
        ring = (r > 0.25) & (r < 0.36)
        eq   = PDE('T', x=s, y=s)
        eq.add_diffusion(diffusivity=1.0)
        eq.set_bc(side='all', kind='dirichlet', value=0.0)
        eq.set_interior_bc(ring, kind='neumann')
        eq.set_ic(np.where(r <= 0.25, 1.0 + X, 0.0))
        T = eq.solve(t_span=(0, 1.0), method='BDF', rtol=1e-8, atol=1e-10).T
        core = r <= 0.25
        assert T[core, -1].sum() == pytest.approx(T[core, 0].sum(), rel=1e-7)
        assert np.ptp(T[core, -1]) < 1e-5           # well mixed inside
        assert np.max(np.abs(T[r >= 0.36, -1])) < 1e-8


class TestExact:

    @pytest.mark.parametrize('n', [21, 81])
    @pytest.mark.parametrize('how', ['add_diffusion', 'Dxx', 'Div_flux_x'])
    def test_heated_slab_with_insulated_wall(self, n, how):
        """T'' + q = 0, T(0) = 1, T'(w) = 0: the scheme is exact for a parabola."""
        x, q = np.linspace(0.0, 1.0, n), 3.0
        mask = x > 0.63
        w    = 0.5 * (x[~mask][-1] + x[mask][0])    # wall between the two nodes
        eq   = PDE('T', x=x)
        if how == 'add_diffusion':
            eq.add_diffusion(diffusivity=1.0)
        elif how == 'Dxx':
            eq.add_term(lambda T, Dxx: Dxx(T))
        else:
            eq.add_term(lambda T, Div_flux_x: Div_flux_x(1.0, T))
        eq.add_source(expr=q)
        eq.set_bc(side='left', kind='dirichlet', value=1.0)
        eq.set_bc(side='right', kind='dirichlet', value=5.0)
        eq.set_interior_bc(mask, kind='neumann')
        sol = eq.solve_steady(guess=2.0)
        exact = 1.0 + q * (w * x - x**2 / 2)
        assert sol.success, sol.message
        assert np.max(np.abs(sol.T - exact)[~mask]) < 1e-10

    def test_2d_channel_matches_1d(self):
        """A slab obstacle in 2D gives the 1D answer in every row."""
        s    = np.linspace(0.0, 1.0, 21)
        X, Y = np.meshgrid(s, s, indexing='ij')
        eq   = PDE('T', x=s, y=s)
        eq.add_diffusion(diffusivity=1.0)
        eq.add_source(expr=3.0)
        eq.set_bc(side='left', kind='dirichlet', value=1.0)
        eq.set_interior_bc(X > 0.63, kind='neumann')
        sol = eq.solve_steady(guess=2.0)
        w   = 0.625
        assert sol.success
        assert np.max(np.abs(sol.T - (1 + 3 * (w * X - X**2 / 2)))[X < 0.63]) < 1e-10

    @pytest.mark.parametrize('at', [1, -2])
    def test_wall_next_to_a_prescribed_flux(self, at):
        """Edge node fed by a flux g, closed on its other side: dT/dt = 2 D g / dx."""
        x    = np.linspace(0.0, 1.0, 11)
        mask = np.zeros(11, dtype=bool);  mask[at] = True
        eq   = PDE('T', x=x)
        eq.add_diffusion(diffusivity=0.5)
        eq.set_bc(side='all', kind='neumann', value=2.0)
        eq.set_interior_bc(mask, kind='neumann')
        rhs = PDESystem([eq])._rhs(0.0, np.full(11, 4.0))
        assert rhs[0 if at == 1 else -1] == pytest.approx(2 * 0.5 * 2.0 / 0.1)


class TestCoupling:

    def test_operator_uses_the_obstacle_of_its_field(self):
        """Dx(p) in the u equation sees the walls of p; Dx(u) in the p equation those of u."""
        x    = np.linspace(0.0, 1.0, 21)
        mask = (x > 0.4) & (x < 0.6)
        eqU, eqP = PDE('u', x=x), PDE('p', x=x)
        eqU.add_term(lambda u, p, Dx: -Dx(p))
        eqP.add_term(lambda u, p, Dx: -Dx(u))
        eqU.set_interior_bc(mask, kind='dirichlet', value=0.0)
        eqP.set_interior_bc(mask, kind='neumann')
        u, p = np.where(mask, 0.0, 1.0), 1.0 + x
        p[mask] = 1e6
        ru, rp = np.split(PDESystem([eqU, eqP])._rhs(0.0, np.r_[u, p]), 2)
        i, dx = np.flatnonzero(mask)[0] - 1, x[1]
        assert ru[i] == pytest.approx(-(p[i] - p[i - 1]) / (2 * dx))
        assert rp[i] == pytest.approx(-(0.0 - 1.0) / (2 * dx))      # no-slip value is used

    def test_navier_stokes_cylinder(self):
        xs, ys = np.linspace(0.0, 2.0, 41), np.linspace(0.0, 1.0, 21)
        X, Y   = np.meshgrid(xs, ys, indexing='ij')
        cyl    = (X - 0.6)**2 + (Y - 0.5)**2 < 0.15**2
        out    = []
        for inside in (0.0, 50.0):
            ns = NavierStokes2D('u', 'v', 'p', x=xs, y=ys, nu=0.02, beta=1.0)
            for f, uin in ((ns.u, 1.0), (ns.v, 0.0)):
                f.set_bc(side='left',  kind='dirichlet', value=uin)
                f.set_bc(side='right', kind='neumann',   value=0.0)
                f.set_bc(side=['bottom', 'top'], kind='dirichlet', value=[0.0, 0.0])
                f.set_interior_bc(cyl, kind='dirichlet', value=0.0)
            ns.p.set_bc(side='all', kind='neumann', value=0.0)
            ns.p.set_interior_bc(cyl, kind='neumann')
            ns.u.set_ic(np.where(cyl, 0.0, 1.0));  ns.v.set_ic(0.0)
            ns.p.set_ic(np.where(cyl, inside, 0.0))
            sol = ns.solve(t_span=(0, 1.0), method='RK45', rtol=1e-6, atol=1e-8)
            assert sol.success and np.all(np.isfinite(sol.u))
            out.append((sol.u[~cyl][:, -1], sol.p[~cyl][:, -1]))
        for a, b in zip(*out):
            assert np.max(np.abs(a - b)) < 1e-4
        ix = np.argmin(np.abs(ys - 0.5))
        front = np.flatnonzero(cyl[:, ix])[0] - 1
        back  = np.flatnonzero(cyl[:, ix])[-1] + 1
        assert sol.p[front, ix, -1] > sol.p[back, ix, -1]    # stagnation pressure upstream


class TestSteadyAndAPI:

    @pytest.mark.parametrize('iterative', [False, True])
    def test_steady_conduction_around_obstacle(self, iterative):
        s    = np.linspace(0.0, 1.0, 31)
        X, Y = np.meshgrid(s, s, indexing='ij')
        disk = (X - 0.5)**2 + (Y - 0.5)**2 < 0.2**2
        out  = []
        for inside in (0.0, 1e3):
            eq = PDE('T', x=s, y=s)
            eq.add_diffusion(diffusivity=2.0)
            eq.set_bc(side=['left', 'right'], kind='dirichlet', value=[1.0, 0.0])
            eq.set_interior_bc(disk, kind='neumann')
            sol = eq.solve_steady(guess=np.where(disk, inside, 0.5), iterative=iterative)
            assert sol.success, sol.message
            out.append(sol.T[~disk])
        assert np.max(np.abs(out[0] - out[1])) < 1e-8
        T = np.where(disk, np.nan, sol.T)
        q = np.nansum((T[:-1] - T[1:]) * np.r_[0.5, np.ones(29), 0.5], axis=1)
        assert np.ptp(q) < 1e-8 * q.mean()          # same heat flow through every section
        assert q.mean() < 30 / 30 * 0.95            # and less than without the obstacle

    def test_later_call_wins(self):
        x  = np.linspace(0.0, 1.0, 11)
        eq = PDE('T', x=x)
        eq.set_interior_bc(x > 0.35, kind='neumann')
        eq.set_interior_bc(x > 0.75, kind='dirichlet', value=1.0)
        assert np.array_equal(eq._solid_mask(), (x > 0.35) & ~(x > 0.75))

    def test_nonzero_value_is_rejected(self):
        x  = np.linspace(0.0, 1.0, 11)
        eq = PDE('T', x=x)
        with pytest.raises(ValueError, match='zero-flux only'):
            eq.set_interior_bc(x > 0.5, kind='neumann', value=2.0)
        eq.set_interior_bc(x > 0.5, kind='neumann', value=0.0)
