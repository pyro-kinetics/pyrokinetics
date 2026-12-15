
# Change Log
All notable changes to this project will be documented in this file.
 
The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).
  
## [Unreleased] - 2021-01-26
 
### Added

### Changed
  - `add_flags` has one implementation per input format: `GKInput.add_flags` for grouped inputs and the new `GKInputFlat.add_flags` for flat `KEY = value` inputs. Per-code overrides are removed and `GKInput.add_flags` is no longer abstract
  - Changed Pyro kwarg from `gk_type` to  `gk_code`
 
### Fixed
  - `add_flags` for TGLF, CGYRO and NEO matches keys case-insensitively, so e.g. `NBASIS_MAX` overwrites the existing TGLF `nbasis_max` instead of writing it twice. New keys take the code's stored case (`flag_key_case`: lowercase for TGLF, uppercase for CGYRO/NEO)
  - `add_flags` raises `TypeError` when flags do not match the input structure (a dict of groups for namelist/TOML codes, a flat dict for TGLF/CGYRO/NEO) instead of crashing or writing an invalid file
  - GFTM `bpar` eigenfunctions are δB∥/B_unit, as for TGLF. They were GFTM's internal σ = δB∥/(B_unit k⊥ρ_unit), which carried a spurious 1/(k⊥ρ)
  - TGLF/GFTM `KX0_LOC` is read and written as the radial wavenumber `ky * shat * theta0`, as the codes use it (`kx0 = KX0_LOC / KY`), instead of the dimensionally wrong `theta0 / (2π)`
  - `MetricTerms.k_perp` shifts with `theta0` in the same direction as GS2's `gds2 + 2 theta0 gds21 + theta0² gds22`; it had the opposite sign. This changes `SaturationRules` and the convergence diagnostic for `theta0 != 0`

## [0.0.1] - 2021-01-26  
 
### Added
 
### Changed
 
### Fixed

