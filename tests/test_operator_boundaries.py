"""
test_operator_boundaries.py — add_term operators at domain walls.

Covers
------
  order       — Dx, Dxx reproduce exact solutions to second order, any BC
  agreement   — k*Dxx equals add_diffusion for every BC
  ownership   — operators use the BCs of the field they act on
  outflow     — a pulse leaves through a Neumann or open end
  central     — add_advection and add_flux, scheme='central', at an outlet
  expressions — Dxx(T**2) works at zero flux; a nonzero g is an error
  sparsity    — the Jacobian pattern covers every operator and factory
  channel     — NavierStokes2D reaches the parabolic profile at the outlet
"""

import numpy as np
import pytest

from upde import PDE, PDESystem, GrayScott, NavierStokes2D, WaveEquation
from upde.upde import _build_sparsity

SIN = np.sin
COS = np.cos


def _order(errors):
    return np.log2(errors[-2] / errors[-1])


class TestOrder:

    @pytest.mark.parametrize('left',  ['dirichlet', 'neumann'])
    @pytest.mark.parametrize('right', ['dirichlet', 'neumann'])
    def test_steady_advection_diffusion(self, left, right):
        """2 T' - T''/2 + T = f with T = sin(x + 0.3): nonzero slopes at both ends."""
        a, err = 0.3, []
        for n in (41, 81, 161):
            x  = np.linspace(0.0, 1.0, n)
            eq = PDE('T', x=x)
            eq.add_term(lambda T, Dx, Dxx: -2.0 * Dx(T) + 0.5 * Dxx(T) - T)
            eq.add_source(expr=lambda x: 2 * COS(x + a) + 1.5 * SIN(x + a))
            for side, kind, val, slope in (('left', left, SIN(a), -COS(a)),
                                           ('right', right, SIN(1 + a), COS(1 + a))):
                eq.set_bc(side=side, kind=kind, value=val if kind == 'dirichlet' else slope)
            sol = eq.solve_steady()
            assert sol.success, sol.message
            err.append(np.max(np.abs(sol.T - SIN(x + a))))
        assert err[-1] < 1e-4 and _order(err) > 1.9

    def test_2d_time_dependent_neumann(self):
        """T = exp(-t) cos(x) cos(y) on [0, 1]^2, all fluxes prescribed in time or space."""
        err = []
        for n in (11, 21, 41):
            s    = np.linspace(0.0, 1.0, n)
            X, Y = np.meshgrid(s, s, indexing='ij')
            eq   = PDE('T', x=s, y=s)
            eq.add_term(lambda T, Dxx, Dyy: 0.5 * (Dxx(T) + Dyy(T)))
            eq.set_bc(side=['left', 'bottom'], kind='neumann', value=0.0)
            eq.set_bc(side='right', kind='neumann', value=lambda t: -SIN(1) * np.exp(-t) * COS(s))
            eq.set_bc(side='top',   kind='neumann', value=lambda t: -SIN(1) * np.exp(-t) * COS(s))
            eq.set_ic(COS(X) * COS(Y))
            T = eq.solve(t_span=(0, 0.5), method='BDF', rtol=1e-8, atol=1e-10).T[:, :, -1]
            err.append(np.max(np.abs(T - np.exp(-0.5) * COS(X) * COS(Y))))
        assert err[-1] < 2e-4 and _order(err) > 1.9


class TestAgreement:

    @pytest.mark.parametrize('bc', ['none', 'neumann', 'dirichlet', 'periodic'])
    @pytest.mark.parametrize('two_d', [False, True])
    def test_Dxx_equals_add_diffusion(self, bc, two_d):
        s   = np.linspace(0.0, 1.0, 12)
        rng = np.random.default_rng(0)
        out = []
        for use_op in (True, False):
            eq = PDE('T', x=s, y=s if two_d else None)
            if not use_op:
                eq.add_diffusion(diffusivity=0.7)
            elif two_d:
                eq.add_term(lambda T, Dxx, Dyy: 0.7 * (Dxx(T) + Dyy(T)))
            else:
                eq.add_term(lambda T, Dxx: 0.7 * Dxx(T))
            if bc == 'periodic':
                eq.set_bc(kind='periodic', side='all') if two_d else eq.set_bc(kind='periodic')
            elif bc != 'none':
                eq.set_bc(side='all', kind=bc, value=1.3)
            T = np.random.default_rng(1).random(144 if two_d else 12)
            out.append(PDESystem([eq])._rhs(0.0, T))
        assert np.allclose(*out, rtol=1e-11, atol=1e-9)

    @pytest.mark.parametrize('bc', ['none', 'neumann'])
    def test_Div_x_conserves(self, bc):
        """Total (trapezoidal) change equals inflow minus outflow."""
        x  = np.linspace(0.0, 1.0, 21)
        eq = PDE('T', x=x)
        eq.add_term(lambda T, Div_x: Div_x(1.0 + x, T))
        if bc == 'neumann':
            eq.set_bc(side='all', kind='neumann', value=0.4)
        T   = 2.0 + SIN(4 * x)
        w   = np.r_[0.5, np.ones(19), 0.5] * x[1]
        rhs = PDESystem([eq])._rhs(0.0, T)
        assert w @ rhs == pytest.approx(1.0 * T[0] - 2.0 * T[-1], abs=1e-12)


class TestOwnership:

    def test_operators_use_the_bcs_of_their_field(self):
        """u has Dirichlet ends, p nonzero Neumann ends; each is read by the other."""
        x = np.linspace(0.0, 1.0, 41)
        u, p = PDE('u', x=x), PDE('p', x=x)
        u.add_term(lambda u, p, Dxx: Dxx(p))
        p.add_term(lambda u, p, Dx, Dxx: Dx(u) + Dxx(u))
        u.set_bc(side='left', kind='dirichlet', value=0.0)      # right side open
        p.set_bc(side=['left', 'right'], kind='neumann', value=[-1.0, COS(1.0)])
        ru, rp = np.split(PDESystem([u, p])._rhs(0.0, np.r_[SIN(2 * x), SIN(x)]), 2)
        assert ru[-1] == pytest.approx(-SIN(1.0), abs=0.02)          # flux of p, in the u equation
        assert rp[0]  == pytest.approx(2.0, abs=0.21)               # Dirichlet end of u: O(dx)
        assert np.allclose(rp[1:-1], (2 * COS(2 * x) - 4 * SIN(2 * x))[1:-1], atol=5e-3)


class TestOutflow:

    @pytest.mark.parametrize('bc', ['none', 'neumann'])
    @pytest.mark.parametrize('term', [lambda u, Dx: -Dx(u),
                                      lambda u, Dx: -Dx(u, 'upwind', c=1.0),
                                      lambda u, Div_x: Div_x(1.0, u)])
    def test_pulse_leaves(self, bc, term):
        x  = np.linspace(0.0, 1.0, 201)
        eq = PDE('u', x=x)
        eq.add_term(term)
        eq.set_bc(side='left', kind='dirichlet', value=0.0)
        if bc == 'neumann':
            eq.set_bc(side='right', kind='neumann', value=0.0)
        eq.set_ic(np.exp(-((x - 0.4) / 0.08)**2))
        sol = eq.solve(t_span=(0, 1.5), rtol=1e-7, atol=1e-9)
        assert np.max(np.abs(sol.u[:, -1])) < 5e-3


class TestCentralSchemes:

    ADD = {
        'add_advection': lambda eq: eq.add_advection(velocity=2.0, scheme='central'),
        'add_flux':      lambda eq: eq.add_flux(flux=lambda T: 2.0 * T, scheme='central'),
    }

    @pytest.mark.parametrize('how', ADD)
    @pytest.mark.parametrize('bc', ['none', 'neumann'])
    def test_pulse_leaves(self, how, bc):
        x  = np.linspace(0.0, 1.0, 201)
        eq = PDE('T', x=x)
        self.ADD[how](eq)
        eq.set_bc(side='left', kind='dirichlet', value=0.0)
        if bc == 'neumann':
            eq.set_bc(side='right', kind='neumann', value=0.0)
        eq.set_ic(np.exp(-((x - 0.4) / 0.08)**2))
        sol = eq.solve(t_span=(0, 0.75), rtol=1e-7, atol=1e-9)
        assert np.max(np.abs(sol.T[:, -1])) < 5e-3

    @pytest.mark.parametrize('how', ADD)
    def test_second_order_with_outlet_slope(self, how):
        err = []
        for n in (41, 81, 161):
            x  = np.linspace(0.0, 1.0, n)
            eq = PDE('T', x=x)
            self.ADD[how](eq)
            eq.add_diffusion(diffusivity=0.5)
            eq.add_source(expr=lambda x: 2 * COS(x) + 0.5 * SIN(x))
            eq.set_bc(side='left',  kind='dirichlet', value=0.0)
            eq.set_bc(side='right', kind='neumann',   value=COS(1.0))
            sol = eq.solve_steady()
            assert sol.success, sol.message
            err.append(np.max(np.abs(sol.T - SIN(x))))
        assert err[-1] < 1e-5 and _order(err) > 1.9

    @pytest.mark.parametrize('axis', [0, 1])
    def test_2d_matches_1d(self, axis):
        s   = np.linspace(0.0, 1.0, 15)
        f   = 1.0 + SIN(3 * s)
        T   = np.tile(f[:, None], (1, 15)) if axis == 0 else np.tile(f, (15, 1))
        two = PDE('T', x=s, y=s)
        key = 'xy'[axis]
        two.add_advection(**{f'velocity_{key}': 0.7}, scheme='central')
        two.add_flux(**{f'flux_{key}': lambda T: T**2}, scheme='central')
        one = PDE('T', x=s)
        one.add_advection(velocity=0.7, scheme='central')
        one.add_flux(flux=lambda T: T**2, scheme='central')
        r2  = PDESystem([two])._rhs(0.0, T.ravel()).reshape(15, 15)
        r1  = PDESystem([one])._rhs(0.0, f)
        assert np.allclose(r2 if axis == 0 else r2.T, r1[:, None], rtol=1e-12)


class TestExpressions:

    def test_zero_flux(self):
        x  = np.linspace(0.0, 1.0, 21)
        eq = PDE('T', x=x)
        eq.add_term(lambda T, Dxx: Dxx(T**2))
        eq.set_bc(side='all', kind='neumann', value=0.0)
        rhs = PDESystem([eq])._rhs(0.0, COS(np.pi * x))
        assert np.allclose(rhs, -2 * np.pi**2 * COS(2 * np.pi * x), rtol=0.02)

    def test_nonzero_flux_is_an_error(self):
        x  = np.linspace(0.0, 1.0, 21)
        eq = PDE('T', x=x)
        eq.add_term(lambda T, Dxx: Dxx(T**2))
        eq.set_bc(side='right', kind='neumann', value=1.0)
        with pytest.raises(ValueError, match='Div_flux_x'):
            eq.solve_steady()


def _systems():
    x = np.linspace(0.0, 1.0, 8)
    for bc in ('periodic', 'neumann', 'dirichlet'):
        for name, make in (
                ('ns',   lambda: NavierStokes2D('u', 'v', 'p', x=x, y=x)),
                ('gs',   lambda: GrayScott('u', 'v', x=x)),
                ('gs2d', lambda: GrayScott('u', 'v', x=x, y=x)),
                ('wave', lambda: WaveEquation('u', 'w', x=x))):
            yield pytest.param(make, bc, id=f'{name}-{bc}')

        def cross():
            a, b = PDE('a', x=x, y=x), PDE('b', x=x, y=x)
            a.add_term(lambda a, b, Dx, Dy, Dxx, Dyy: a * Dx(b) + Dxx(b) + Dyy(b) + Dy(a))
            b.add_term(lambda a, b, Div_x, Div_flux_y: Div_x(a, b) + Div_flux_y(b, a))
            return PDESystem([a, b])
        yield pytest.param(cross, bc, id=f'cross-{bc}')


class TestSparsity:

    @pytest.mark.parametrize('make, bc', list(_systems()))
    def test_pattern_covers_jacobian(self, make, bc):
        system = make()
        for i, eq in enumerate(system.equations):
            if bc == 'periodic':
                eq.set_bc(kind='periodic', side='all') if eq.is_2d else eq.set_bc(kind='periodic')
            elif i == 0:                       # different BCs on different fields
                eq.set_bc(side='all', kind='neumann', value=0.3)
            else:
                eq.set_bc(side='all', kind=bc, value=0.3)
        pattern = _build_sparsity(system.equations).toarray() > 0
        y  = np.random.default_rng(2).random(len(pattern)) + 0.5
        f0 = system._rhs(0.0, y)
        for k in range(len(y)):
            e = np.zeros(len(y));  e[k] = 1e-5
            changed = np.abs(system._rhs(0.0, y + e) - f0) > 1e-11
            assert not np.any(changed & ~pattern[:, k])


class TestChannel:

    def test_outlet_profile(self):
        """Re = 20 channel: parabola with u_max = 1.5 and conserved flow rate."""
        xs, ys = np.linspace(0.0, 3.0, 31), np.linspace(0.0, 1.0, 11)
        ns = NavierStokes2D('u', 'v', 'p', x=xs, y=ys, nu=0.05, beta=2.0)
        for f, uin in ((ns.u, 1.0), (ns.v, 0.0)):
            f.set_bc(side=['bottom', 'top'], kind='dirichlet', value=0.0)
            f.set_bc(side='left',  kind='dirichlet', value=uin)
            f.set_bc(side='right', kind='neumann',   value=0.0)
        ns.p.set_bc(side=['left', 'bottom', 'top'], kind='neumann', value=0.0)
        ns.p.set_bc(side='right', kind='dirichlet', value=0.0)
        ns.u.set_ic(1.0);  ns.v.set_ic(0.0);  ns.p.set_ic(0.0)
        sol  = ns.solve(t_span=(0, 12), method='RK45', rtol=1e-6, atol=1e-8)
        u    = sol.u[:, :, -1]
        flow = u @ (np.r_[0.5, np.ones(9), 0.5] * ys[1])
        assert sol.success
        assert np.allclose(u[-1], 6 * ys * (1 - ys), atol=0.03)
        assert np.allclose(flow[5:], 1.0, atol=0.01)

    def test_steady_and_implicit_solves(self):
        """Newton and BDF need the coupling between u, v and p in the Jacobian."""
        xs, ys = np.linspace(0.0, 3.0, 31), np.linspace(0.0, 1.0, 11)
        ns = NavierStokes2D('u', 'v', 'p', x=xs, y=ys, nu=0.05, beta=2.0)
        for f, uin in ((ns.u, 1.0), (ns.v, 0.0)):
            f.set_bc(side=['bottom', 'top'], kind='dirichlet', value=0.0)
            f.set_bc(side='left',  kind='dirichlet', value=uin)
            f.set_bc(side='right', kind='neumann',   value=0.0)
        ns.p.set_bc(side=['left', 'bottom', 'top'], kind='neumann', value=0.0)
        ns.p.set_bc(side='right', kind='dirichlet', value=0.0)
        ns.u.set_ic(1.0);  ns.v.set_ic(0.0);  ns.p.set_ic(0.0)
        steady = ns.solve_steady(guess={'u': 1.0, 'v': 0.0, 'p': 0.0})
        assert steady.success, steady.message
        late = ns.solve(t_span=(0, 40), method='BDF', rtol=1e-6, atol=1e-8)
        assert late.success and late.raw.nfev < 5000
        assert np.max(np.abs(late.u[:, :, -1] - steady.u)) < 1e-4
