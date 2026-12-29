"""
test_steady_auto_newton.py — method='auto' and Newton convergence.

Covers
------
  auto     — is Newton, and costs one factorisation on a linear problem
  roots    — the guess selects the solution, whatever the units
  guess    — Newton converges when the guess does not satisfy the walls
  units    — the same dimensionless problem gives the same answer at any scale
  systems  — fields of very different magnitude converge together
  failure  — no steady state, or too few iterations, gives success=False
"""

import numpy as np
import pytest

import upde.upde as core
from upde import PDE, PDESystem


def _arrhenius(x, T):
    return 1e9 * np.exp(-20000.0 / np.where(T < 1.0, 1.0, T))


def _layer(n, D=1e-5, source=_arrhenius):
    eq = PDE('T', x=np.linspace(0.0, 1e-3, n))
    eq.add_diffusion(diffusivity=D)
    if source is not None:
        eq.add_source(expr=source)
    eq.set_bc(side='left',  kind='dirichlet', value=1500.0)
    eq.set_bc(side='right', kind='dirichlet', value=300.0)
    return eq


def _reference(n, D=1e-5):
    """Newton with the analytical Jacobian, independent of uPDE."""
    dx = 1e-3 / (n - 1)
    c  = D / dx**2
    T  = np.linspace(1500.0, 300.0, n)
    for _ in range(20):
        S  = 1e9 * np.exp(-20000.0 / T)
        dS = S * 20000.0 / T**2
        R  = np.r_[T[0] - 1500.0, c * (T[2:] - 2*T[1:-1] + T[:-2]) + S[1:-1], T[-1] - 300.0]
        J  = (np.diag(np.r_[1.0, dS[1:-1] - 2*c, 1.0])
              + np.diag(np.r_[0.0, np.full(n - 2, c)], 1)
              + np.diag(np.r_[np.full(n - 2, c), 0.0], -1))
        T  = T - np.linalg.solve(J, R)
    return T


GUESSES = [(1500, 300), (1350, 270), (1000, 500), (900, 900), (0, 0)]


class TestArrheniusLayer:

    @pytest.mark.parametrize('n', [101, 201, 401, 1001])
    @pytest.mark.parametrize('guess', GUESSES)
    @pytest.mark.parametrize('method', ['auto', 'nonlinear'])
    def test_matches_reference(self, n, guess, method):
        sol = _layer(n).solve_steady(guess=np.linspace(*guess, n), method=method)
        assert sol.success, sol.message
        assert sol.solver == 'nonlinear'
        assert np.max(np.abs(sol.T - _reference(n))) < 1e-6


class TestNewtonOnConduction:

    @pytest.mark.parametrize('n', [101, 401, 1001])
    @pytest.mark.parametrize('guess', GUESSES)
    def test_any_guess(self, n, guess):
        sol = _layer(n, D=9.7e-5, source=None).solve_steady(
            guess=np.linspace(*guess, n), method='nonlinear')
        assert sol.success, sol.message
        assert np.max(np.abs(sol.T - np.linspace(1500.0, 300.0, n))) < 1e-6

    @pytest.mark.parametrize('n', [101, 1001])
    def test_linear_problem_costs_one_factorisation(self, n, monkeypatch):
        calls, spsolve = [], core.spsolve
        monkeypatch.setattr(core, 'spsolve',
                            lambda *a, **k: calls.append(1) or spsolve(*a, **k))
        sol = _layer(n, D=9.7e-5, source=None).solve_steady(guess=900.0)
        assert sol.success and len(calls) == 1


class TestSelection:

    @pytest.mark.parametrize('D', [1.0, 1e-10])
    def test_guess_selects_the_solution(self, D):
        """D u'' + 15 D u(1-u) = 0, u(0) = u(1) = 0: u = 0 and one positive root."""
        x  = np.linspace(0.0, 1.0, 101)
        eq = PDE('u', x=x)
        eq.add_diffusion(diffusivity=D)
        eq.add_source(expr=lambda x, u: 15.0 * D * u * (1.0 - u))
        eq.set_bc(side='all', kind='dirichlet', value=0.0)
        sol = eq.solve_steady(guess=0.8 * np.sin(np.pi * x))
        assert sol.success and sol.u.max() == pytest.approx(0.400, abs=1e-3)

    def test_iterative_uses_linear_path(self):
        assert _layer(51, source=None).solve_steady(iterative=True).solver == 'linear'

    def test_bad_combinations(self):
        with pytest.raises(ValueError, match='iterative'):
            _layer(51).solve_steady(method='nonlinear', iterative=True)
        with pytest.raises(ValueError, match='method must be'):
            _layer(51).solve_steady(method='hybr')


class TestUnits:
    """D c'' = k c², kL²c0/D = 10, for slow and fast time scales and any c0."""

    @pytest.mark.parametrize('method', ['auto', 'nonlinear'])
    @pytest.mark.parametrize('L, D', [(1.0, 1.0), (1e-2, 1e-9), (1e-2, 1e-14), (1e-6, 1.0)])
    @pytest.mark.parametrize('c0', [1.0, 1e-9, 1e6])
    def test_second_order_reaction(self, method, L, D, c0):
        k  = 10.0 * D / (L**2 * c0)
        eq = PDE('c', x=np.linspace(0.0, L, 101))
        eq.add_diffusion(diffusivity=D)
        eq.add_source(expr=lambda x, c: -k * c**2)
        eq.set_bc(side='all', kind='dirichlet', value=c0)
        sol = eq.solve_steady(guess=c0, method=method)
        assert sol.success, sol.message
        assert sol.c.min() / c0 == pytest.approx(0.53686, abs=5e-5)


class TestSystems:

    @pytest.mark.parametrize('method', ['auto', 'nonlinear'])
    def test_fields_of_different_size(self, method):
        """T ~ 1e3 and Y ~ 1e-6 with equal diffusivity: T + (Q/Y0)·Y is linear in x."""
        x, D, Y0 = np.linspace(0.0, 1e-3, 201), 1e-5, 1e-6
        rate = lambda T, Y: 2e4 * np.exp(-2000.0 / np.where(T < 1.0, 1.0, T)) * Y
        T = PDE('T', x=x); Y = PDE('Y', x=x)
        T.add_diffusion(diffusivity=D); Y.add_diffusion(diffusivity=D)
        T.add_source(expr=lambda x, T, Y: 500.0 / Y0 * rate(T, Y))
        Y.add_source(expr=lambda x, T, Y: -rate(T, Y))
        T.set_bc(side='left', kind='dirichlet', value=300.0)
        T.set_bc(side='right', kind='dirichlet', value=1000.0)
        Y.set_bc(side='left', kind='dirichlet', value=Y0)
        Y.set_bc(side='right', kind='dirichlet', value=0.0)
        sol = PDESystem([T, Y]).solve_steady(
            guess={'T': 600.0, 'Y': Y0 / 2}, method=method)
        assert sol.success, sol.message
        line = np.linspace(300.0, 1000.0, len(x))
        assert np.max(sol.T - line) > 50.0               # the reaction matters
        shvab = sol.T + 500.0 * sol.Y / Y0
        assert np.max(np.abs(shvab - np.linspace(800.0, 1000.0, len(x)))) < 1e-6

    def test_field_that_stays_zero(self):
        x = np.linspace(0.0, 1.0, 51)
        u = PDE('u', x=x); v = PDE('v', x=x)
        u.add_diffusion(diffusivity=1.0); v.add_diffusion(diffusivity=1.0)
        u.add_source(expr=lambda x, u, v: -u**2)
        v.add_source(expr=lambda x, u, v: -u * v)
        u.set_bc(side='all', kind='dirichlet', value=1.0)
        v.set_bc(side='all', kind='dirichlet', value=0.0)
        sol = PDESystem([u, v]).solve_steady(guess={'u': 1.0, 'v': 1.0})
        assert sol.success, sol.message
        assert np.max(np.abs(sol.v)) < 1e-12


@pytest.mark.filterwarnings('ignore')
class TestFailure:

    def test_no_steady_state(self):
        """u'' + 5·exp(u) = 0: Bratu has no solution above 3.51."""
        eq = PDE('u', x=np.linspace(0.0, 1.0, 101))
        eq.add_diffusion(diffusivity=1.0)
        eq.add_source(expr=lambda x, u: 5.0 * np.exp(u))
        eq.set_bc(side='all', kind='dirichlet', value=0.0)
        assert not eq.solve_steady().success

    def test_maxiter(self):
        sol = _layer(101).solve_steady(guess=900.0, method='nonlinear', maxiter=1)
        assert not sol.success and 'did not converge' in sol.message

    def test_singular(self):
        eq = PDE('T', x=np.linspace(0.0, 1.0, 101))
        eq.add_diffusion(diffusivity=1.0)
        eq.add_source(expr=1.0)
        eq.set_bc(side='all', kind='neumann', value=0.0)
        assert not eq.solve_steady().success
