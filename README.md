# Black Hole Geodesic Simulation

A physically accurate simulation of test particles near Schwarzschild and Kerr black holes, implementing full general relativistic dynamics.

## Features

### Physics Model
- **Test particle geodesics** in curved spacetime (exact GR solution)
- **Schwarzschild metric** (non-rotating black hole) with optional **Kerr extension** (rotating)
- Full relativistic effects:
  - Gravitational time dilation
  - Perihelion precession
  - Innermost Stable Circular Orbit (ISCO) at r = 6M
  - Photon sphere at r = 3M
  - Event horizon detection at r = 2M

### Numerical Methods
- **RK45 Adaptive integrator** (Dormand-Prince method) with automatic step control
- Energy and angular momentum conservation monitoring
- Horizon crossing detection

### Validation
All simulations include built-in validation:
- Energy conservation (typically < 10⁻¹⁰ relative error)
- Angular momentum conservation
- 4-velocity normalization check (should stay at -1 for massive particles)
- Analytical benchmarks (circular orbits, ISCO location)

## Quick Start

```python
from blackhole_simulation import *
import numpy as np

# Create a Schwarzschild black hole (M=1 in geometric units)
metric = SchwarzschildMetric(M=1.0)
equations = GeodesicEquations(metric)

# Set up a circular orbit at r=10M
y0 = circular_orbit_initial_conditions(metric, r0=10)

# Integrate the geodesic
trajectory, info = integrate_geodesic(equations, y0, tau_max=500)

# Check conservation laws
print(f"Energy error: {info['max_energy_error']:.2e}")
print(f"Angular momentum error: {info['max_angular_error']:.2e}")

# Visualize
plot_trajectory_2d(trajectory, metric, title="Circular Orbit at r=10M")
```

## Running the Demo

```bash
python blackhole_simulation.py
```

This runs 5 demonstration simulations:
1. Stable circular orbit
2. Eccentric orbit with precession
3. Radial infall into the black hole
4. Strong-field precessing orbit (near ISCO)
5. Gravitational lensing shadow visualization

## API Overview

### Metrics
- `SchwarzschildMetric(M)` - Non-rotating black hole
- `KerrMetric(M, a)` - Rotating black hole (spin parameter a)

### Initial Conditions
- `circular_orbit_initial_conditions(metric, r0)` - Circular orbit at radius r0
- `elliptical_orbit_initial_conditions(metric, rp, ra)` - Bound eccentric orbit
- `infall_initial_conditions(metric, r0, E, L)` - Radial infall or scattering

### Integration
- `integrate_geodesic(equations, y0, tau_max, adaptive=True)` - Main integrator

### Visualization
- `plot_trajectory_2d(trajectory, metric)` - Orbital plane projection
- `plot_trajectory_3d(trajectory, metric)` - 3D trajectory
- `plot_conservation(info)` - Conservation law errors
- `create_lensing_visualization(metric)` - Black hole shadow

## Physical Units

The simulation uses **geometric units** where G = c = 1:
- Mass M has units of length
- Time has units of length
- To convert to SI: multiply lengths by GM/c²

For a solar mass black hole:
- M = 1.477 km (geometric length)
- r_s = 2.954 km
- 1 time unit = 4.93 × 10⁻⁶ s

## Extensions

### Kerr Black Holes (Rotating)
```python
metric = KerrMetric(M=1.0, a=0.5)  # Spin parameter |a| ≤ M
```

### Accretion Disk Approximation
Simulate multiple particles in a disk:
```python
particles = []
for r in np.linspace(7*M, 20*M, 50):
    for phi in np.linspace(0, 2*np.pi, 8):
        y0 = circular_orbit_initial_conditions(metric, r, phi0=phi)
        traj, _ = integrate_geodesic(equations, y0, tau_max=100)
        particles.append(traj)
```

### GPU Acceleration
Replace NumPy with CuPy for GPU acceleration:
```python
import cupy as cp  # Instead of numpy
# Code is compatible with CuPy array operations
```

## Validation Tests

Run the built-in validation suite:
```python
python -c "
from blackhole_simulation import *
import numpy as np

# Test circular orbit stability
metric = SchwarzschildMetric(M=1.0)
equations = GeodesicEquations(metric)
y0 = circular_orbit_initial_conditions(metric, r0=10)
traj, info = integrate_geodesic(equations, y0, tau_max=500)

assert np.std(traj[:, 1]) < 1e-6  # Radius constant
assert info['max_energy_error'] < 1e-8  # Energy conserved
print('Validation passed!')
"
```

## Assumptions and Limitations

1. **Test particle approximation**: No back-reaction on spacetime
2. **No self-force**: Particle doesn't interact with its own gravitational field
3. **No electromagnetic fields**: Purely gravitational dynamics (unless extended)
4. **No radiation reaction**: Orbital decay from gravitational waves not included

For most astrophysical applications (stars orbiting Sgr A*, accretion disk test particles), these approximations are excellent.

## References

- Misner, Thorne & Wheeler, "Gravitation" (1973)
- Carroll, "Spacetime and Geometry" (2004)
- Bardeen, Press & Teukolsky (1972) - Kerr ISCO formula

## License

MIT License - Feel free to use and modify for research and education.
