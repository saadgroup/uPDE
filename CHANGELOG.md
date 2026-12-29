# Changelog

## 1.2.0 (unreleased)

### Changed
- `solve_steady()` always uses Newton. A linear problem takes one step.
- `tol` is now relative to the size of each field, not an absolute limit on the residual.
- `iterative=True` solves each Newton step with GMRES, so it also works for nonlinear
  and coupled problems.
- Options after `guess` are keyword-only, and unknown arguments raise `TypeError`.

### Removed
- The `method` argument of `solve_steady()`. Delete it from existing calls.
- `sol.solver` on steady solutions.

### Fixed
- `sol.success` was `False` for correct steady solutions on fine grids or in SI units, and
  could be `True` for wrong ones when the equation's terms were small.
- `method='auto'` could treat a nonlinear problem as linear and miss a source term.
- Newton could stall when the guess did not match the boundary values.
- `iterative=True` stalled or crashed on problems in SI units.
- Periodic examples, the README and the web builder included both endpoints of the grid,
  which made the domain one cell too long. They now use `endpoint=False`.

### Added
- Optional dependency group `upde[amg]`, which installs `pyamg`.

Thanks to Cole Walker from the University of Utah for stress testing uPDE and identifying
issues fixed in this release.
