"""
test_steady_success.py — meaning of ``success`` for linear steady solves.

A direct solve has no iterative error, so ``success`` compares the residual
with the roundoff floor eps*(|A||x| + |b|), row by row, instead of a fixed
number.  Reported by a user: a 1 mm aluminium layer returned
success=False with the temperature accurate to 3e-10 K.

Covers
------
  units and grid   — success does not depend on units or refinement
  not linear       — a nonlinear problem forced down the linear path fails
  singular         — all-Neumann with a source fails
  tol              — has no effect on a direct solve
  iterative=True   — AMG and ILU converge on SI problems; fallback warns
"""

import sys
import warnings

import numpy as np
import pytest

import upde.upde as core
from upde import PDE, PDESystem


def _layer(n, L=1e-3, D=9.7e-5, Tl=1500.0, Tr=300.0, source=None, velocity=None):
    eq = PDE('T', x=np.linspace(0.0, L, n))
    eq.add_diffusion(diffusivity=D)
    if source is not None:
        eq.add_source(expr=source)
    if velocity is not None:
        eq.add_advection(velocity=velocity)
    eq.set_bc(side='left',  kind='dirichlet', value=Tl)
    eq.set_bc(side='right', kind='dirichlet', value=Tr)
    return eq


def _plate(n, L=1e-3, D=9.7e-5, source=None):
    s  = np.linspace(0.0, L, n)
    eq = PDE('T', x=s, y=s)
    eq.add_diffusion(diffusivity=D)
    if source is not None:
        eq.add_source(expr=source)
    eq.set_bc(side='all',  kind='dirichlet', value=300.0)
    eq.set_bc(side='left', kind='dirichlet', value=1500.0)
    return eq


class TestDirect:

    @pytest.mark.parametrize('n', [101, 1001, 10001])
    @pytest.mark.parametrize('L, D', [(1e-3, 9.7e-5), (1.0, 1.0), (1e-2, 1e-14)])
    def test_conduction_any_units_any_grid(self, n, L, D):
        sol = _layer(n, L=L, D=D).solve_steady(method='linear')
        exact = np.linspace(1500.0, 300.0, n)
        assert np.max(np.abs(sol.T - exact)) < 1e-6
        assert sol.success, sol.message

    def test_reported_case_with_auto(self):
        assert _layer(1001).solve_steady().success

    def test_advection_diffusion(self):
        assert _layer(1001, velocity=1.0).solve_steady(method='linear').success

    def test_diffusivity_spanning_decades(self):
        eq = _layer(1001, D=lambda x: 10.0**(-9 + 6 * x / 1e-3))
        assert eq.solve_steady(method='linear').success

    def test_large_source(self):
        """b >> A: A is probed as F(e) - F(0), which loses digits."""
        S, L, D, n = 1e12, 1.0, 1e-3, 101
        eq  = _layer(n, L=L, D=D, Tl=0.0, Tr=0.0, source=lambda x: S * np.ones_like(x))
        sol = eq.solve_steady(method='linear')
        x   = np.linspace(0.0, L, n)
        exact = S * x * (L - x) / (2 * D)
        assert np.max(np.abs(sol.T - exact)) < 1e-9 * exact.max()
        assert sol.success, sol.message

    def test_homogeneous_zero_solution(self):
        assert _layer(101, Tl=0.0, Tr=0.0).solve_steady(method='linear').success

    def test_2d(self):
        assert _plate(101).solve_steady(method='linear').success

    def test_tol_is_ignored(self):
        for tol in (1e-30, 1e30):
            assert _layer(1001).solve_steady(method='linear', tol=tol).success


class TestFailuresAreCaught:

    @pytest.mark.parametrize('n', [101, 401, 3201])
    def test_arrhenius_forced_linear(self, n):
        def src(x, T):
            return 1e9 * np.exp(-20000.0 / np.where(np.abs(T) < 1.0, 1.0, T))
        sol = _layer(n, D=1e-5, source=src).solve_steady(method='linear')
        assert not sol.success
        assert 'nonlinear' in sol.message

    def test_slow_reaction_forced_linear(self):
        """Residual is only 2.5e-10, but the answer is wrong (min 0.395, not 0.537)."""
        eq  = _layer(101, L=1e-2, D=1e-14, Tl=1.0, Tr=1.0, source=lambda x, T: -1e-9 * T**2)
        sol = eq.solve_steady(method='linear', tol=1e30)
        assert sol.residual < 1e-8
        assert not sol.success

    @pytest.mark.filterwarnings('ignore')
    def test_singular(self):
        eq = PDE('T', x=np.linspace(0.0, 1.0, 101))
        eq.add_diffusion(diffusivity=1.0)
        eq.add_source(expr=1.0)
        eq.set_bc(side='all', kind='neumann', value=0.0)
        assert not eq.solve_steady(method='linear').success


@pytest.fixture(params=['AMG', 'ILU'])
def precond(request, monkeypatch):
    if request.param == 'AMG':
        pytest.importorskip('pyamg')
    else:
        monkeypatch.setitem(sys.modules, 'pyamg', None)   # import fails
    return request.param


class TestIterative:

    def test_si_plate(self, precond):
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)   # no fallback
            sol = _plate(101).solve_steady(method='linear', iterative=True)
        ref = _plate(101).solve_steady(method='linear')
        assert sol.success and f'{precond}-GMRES' in sol.message
        assert np.max(np.abs(sol.T - ref.T)) < 1e-3

    def test_nonlinear_problem_is_caught(self, precond):
        def src(x, y, T):
            return 1e9 * np.exp(-20000.0 / np.where(np.abs(T) < 1.0, 1.0, T))
        sol = _plate(41, D=1e-5, source=src).solve_steady(method='linear', iterative=True)
        assert not sol.success

    def test_fallback_warns_and_is_labelled(self, monkeypatch):
        monkeypatch.setattr(core, '_gmres_scaled',
                            lambda A, b: (np.zeros(len(b)), 'AMG-GMRES', False))
        with pytest.warns(RuntimeWarning, match='did not converge'):
            sol = _plate(21).solve_steady(method='linear', iterative=True)
        assert sol.success and sol.message.startswith('spsolve')

    def test_available_on_pde_and_system(self):
        for obj in (_plate(21), PDESystem([_plate(21)])):
            assert 'GMRES' in obj.solve_steady(iterative=True).message
