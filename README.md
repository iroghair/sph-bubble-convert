# FT3 → Spherical Harmonic Converter

A high-performance C++ pipeline that reads Front-Tracking (FT3) binary simulation files, extracts bubble surface meshes, and computes real spherical harmonic weight decompositions. Replaces a multi-step Python workflow with a single compiled binary, achieving over 10× speedup while producing numerically identical results.

## Table of Contents

1. [Changes](#changes)
2. [Design and Purpose](#design-and-purpose)
3. [Compilation, Validation and Running](#compilation-validation-and-running)
4. [File Descriptions](#file-descriptions)
5. [Future Work](#future-work)

---

## Changes

### December 2026: centroid, smoothness penalty and spikiness

**Why.** The default fit takes the centre of the bounding box as origin. For deformed 6 mm bubbles in swarms that point can lie close to the surface, or the surface can fold back as seen from it. The fit then gives spikes, or an impossible surface with a radius of 0 or below in some directions. In the 6 mm swarm tables 0.5 % of the rows are impossible and 1.3 % are spiky (spikiness above 50). Because swarm data are cut into windows of many frames, 71 % of the 60 ms windows contain at least one impossible fit. Some of these rows have wrong low orders too, up to $l = 5$. The 3–5 mm tables are almost clean (32 impossible rows of 1.6 million).

**What is new.**

- Fit options, in the converter (`--centre`, `--weights`, `--penalty`) and in the library (`sph_fit_mesh()`): the centroid of the enclosed volume as origin, solid-angle weights, and a penalty on the squared Laplacian of $r$. See [Fit options](#fit-options-centroid-solid-angle-weights-and-smoothness-penalty).
- Two checks per fit in `sph_info`: `hidden` (part of the surface not visible from the centre; also a CSV column when an option is set) and `spikiness` (largest Laplacian of $r$ over the mean radius; `INFINITY` for an impossible surface).
- `scripts/sph_spikiness.py`: the same spikiness for every row of existing CSV tables, from the weights alone.
- Use of the library inside a solver: see [Use in a solver](#use-in-a-solver-inline).

**Recommended.** `--centre centroid --penalty 3e-6` (equal weights) for swarms of 4–6 mm; add `--weights solid-angle` for single bubbles of about 8 mm. In a test against 174 meshes of which the default fit was impossible, no impossible fit remained, and 14 % were still more than 5 % of the diameter off (100 % with the default).

**Not changed.** Without these options the converter and `sph_fit()` give the same weights as before, bit by bit, and the CSV has the same columns.

**Consequences for existing data.**

- Weights fitted around another centre are different numbers (mostly $l = 1$, but also the low orders): do not mix old and new tables in one dataset, and retrain a model on the new ones. Use one setting for a whole dataset.
- `pos_*` and `vel_*` are those of the chosen centre.
- Old tables can be screened with `scripts/sph_spikiness.py`: rows above 50 or `inf` are suspect. Leaving out every window with such a row would remove most of the 6 mm data; replacing the rows by interpolation in time between good neighbours works for gaps up to about 10 ms.
- Bubbles that are not star-shaped from their centroid (`hidden` above 0) cannot be described by $r(\theta, \phi)$ with any option.

---

## Design and Purpose

### Background

Multiphase CFD simulations using the Front-Tracking method produce `.ft3` binary snapshot files at each timestep. Each file contains the Eulerian grid data (pressure, velocity, phase fractions) and Lagrangian bubble surface meshes (vertex positions and triangular connectivity). Characterising bubble shapes requires decomposing each surface into real spherical harmonic (SH) coefficients up to a configurable order $l_{\max}$.

### Original Python Pipeline

The original workflow involved two sequential Python scripts:

1. **`FT3_2_STL_2.py`** — Parsed each `.ft3` file, extracted per-bubble triangle meshes, and wrote them to disk as individual `.stl` files.
2. **`stl_2_sph_harm_new.py`** — Read each `.stl` file back from disk, converted vertex coordinates to spherical form, built the SH design matrix using `scipy.special.sph_harm`, solved an overdetermined least-squares system via `numpy.linalg.lstsq`, and accumulated results into a CSV.

This approach suffered from heavy I/O overhead (thousands of intermediate STL files), slow per-bubble Python loops, and the inability to parallelise across bubbles.

### C++ Replacement

The converter eliminates these bottlenecks by:

- **Skipping intermediate files entirely** — FT3 binary data is parsed directly into memory and processed without writing STL files to disk.
- **Using optimised numerics** — Real SH basis functions are computed via a recurrence relation for associated Legendre polynomials (or optionally via `std::sph_legendre`). Least-squares fitting uses a Cholesky decomposition of the normal equations, about 11 times faster than SVD and the same weights within 1e-13 of `orb_0`; SVD (Eigen's BDCSVD) is the fallback.
- **Parallelising across bubbles** — Each bubble's SH fit is independent; OpenMP distributes them across available cores.

### Mathematical Convention

The real spherical harmonic basis follows the same convention as `scipy.special.sph_harm`:

$$
Y_l^m(\theta, \phi) = \begin{cases}
\sqrt{2} \cdot \text{Im}(Y_l^{m}) & m < 0 \\
Y_l^0 & m = 0 \\
\sqrt{2} \cdot \text{Re}(Y_l^m) & m > 0
\end{cases}
$$

For $m < 0$ this is the harmonic with the negative $m$, not $|m|$: the sign differs for even $m$.

where $\theta$ is the azimuthal angle (longitude, $0 \ldots 2\pi$) and $\phi$ is the polar angle (colatitude, $0 \ldots \pi$).

Orbital indexing follows a flat scheme: for index $j = 0, 1, \ldots, (l_{\max}+1)^2 - 1$:

$$
l = \lfloor \sqrt{j} \rfloor, \quad m = j - l^2 - l
$$

For $l_{\max} = 14$, this yields 225 orbital weight coefficients per bubble.

### Output Format

The output CSV has these columns:

| Column | Description |
|--------|-------------|
| (index) | Row number |
| `id` | Unique identifier: `{folder}_{bubble_index}` |
| `stl` | Virtual STL path (for compatibility with downstream scripts) |
| `sim` | Simulation label derived from grid and bubble properties |
| `bub_num` | Bubble index within the frame (0-based) |
| `time [s]` | Simulation time, rounded to $10^{-5}$ s |
| `pos_x`, `pos_y`, `pos_z` | Centre of the fit: bounding-box centre of the bubble mesh, or its centroid with `--centre centroid`; including the window shift (absolute position) |
| `vel_x`, `vel_y`, `vel_z` | Absolute velocity: forward difference of `pos_*` between dumps (empty for the last dump of each converter run) |
| `l_max` | Maximum SH degree used |
| `fit`, `hidden` | Only if `--centre`, `--weights` or `--penalty` is not the default: these options, and the part of the surface area (0 to 1) that is not visible from the centre. `hidden` above 0: not star-shaped from this centre, the weights do not describe the bubble well |
| `orb_0` … `orb_224` | Real spherical harmonic weight coefficients |

Existing CSVs with other columns (for example another `--lmax`) are not appended to. CSVs from versions without the window-shift correction have the same columns but window-relative `pos_*` and `vel_*`: do not append to them.

---

## Compilation, Validation and Running

### Prerequisites

- **Compiler**: GCC with C++17 support (tested with `g++ 11+`)
- **Eigen 3**: Header-only linear algebra library (`sudo apt install libeigen3-dev`)
- **OpenMP**: For multi-threaded bubble processing (included with GCC)
- **Python 3** (for validation only): `numpy`, `scipy`, `pandas`

### Compilation

Build both the converter and the SH validation binary:

```bash
make all
```

This produces two executables in `bin/`:

- `bin/converter` — the main FT3-to-CSV pipeline
- `bin/validate_sph` — standalone SH math validation tool

and the library `bin/libsphfit.a` (interface: `src/sph_fit.h`).

To build only the converter:

```bash
make bin/converter
```

To clean build artefacts:

```bash
make clean
```

### Validation

#### 1. Spherical Harmonic Math Validation

Verifies that the C++ real SH implementation matches `scipy.special.sph_harm` at fixed test points for all 225 orbitals ($l_{\max} = 14$):

```bash
# Generate C++ reference values
./bin/validate_sph

# Generate Python reference values and compare
python3 tests/validate_sph_harm.py
```

Expected output: maximum absolute difference on the order of $10^{-15}$ (machine epsilon).

`make test` checks the C interface of the fit library with known shapes (`tests/test_sph_fit.c`, `tests/test_sph_fit_mesh.c`).

#### 2. Full Pipeline Validation

Compares the complete C++ pipeline output against the Python pipeline for a given FT3 file:

```bash
# Run C++ converter on test data
mkdir -p test_output
./bin/converter --input input --output test_output --lmax 14

# Compare against Python pipeline
python3 tests/validate_pipeline.py input/F28310.ft3 test_output/32x6mm_eps10.csv --lmax 14
```

Expected output: position and weight differences on the order of $10^{-16}$ (PASS).

### Running

#### Basic Usage

```bash
./bin/converter --input <input_dir> --output <output_dir> [options]
```

| Flag | Short | Default | Description |
|------|-------|---------|-------------|
| `--input` | `-i` | (required) | Directory containing `.ft3` files |
| `--output` | `-o` | (required) | Directory for output CSV(s) |
| `--lmax` | `-l` | `14` | Maximum spherical harmonic degree |
| `--legendre` | | `recurrence` | Legendre computation method: `std` or `recurrence` |
| `--solver` | | `auto` | `auto`: Cholesky of the normal equations, SVD if that is not accurate (with a warning). `svd`: always SVD |
| `--centre` | | `bbox` | Origin of the fit: `bbox` (centre of the bounding box) or `centroid` (of the enclosed volume) |
| `--weights` | | `equal` | `equal`: every mesh point counts the same. `solid-angle`: every direction counts the same |
| `--penalty` | | `0` | Smoothness penalty, see below |
| `--threads` | `-t` | (auto) | Number of OpenMP threads (0 = system default) |

#### Examples

Process a directory of FT3 files with default settings:

```bash
./bin/converter --input /path/to/ft3_files --output /path/to/output
```

Use the C++17 standard library Legendre functions and limit to 8 threads:

```bash
./bin/converter -i data/ -o results/ --legendre std --threads 8
```

Use a lower SH order for faster (but less detailed) decomposition:

```bash
./bin/converter -i data/ -o results/ --lmax 6
```

#### Fit options: centroid, solid-angle weights and smoothness penalty

```bash
./bin/converter -i data/ -o results/ --centre centroid --weights solid-angle --penalty 3e-6
```

The default fit can show spikes at the top and bottom of a flat bubble: seen from the centre these parts cover many directions, but have few mesh points. With these options the fit minimises

$$
\sum_i W_i \Big(r_i - \sum_j w_j Y_j(\theta_i, \phi_i)\Big)^2 + \lambda \sum_j \big[l(l+1)\big]^2 w_j^2 ,
$$

with $W_i$ the solid angle around point $i$ (together $4\pi$; with equal weights $4\pi/N$) and $\lambda$ the `--penalty`. The second term is the integral of the squared Laplacian of $r$ over the sphere. $\lambda$ has no unit, so it does not depend on the size of the bubble or the number of points. Where the points cover all directions, $w_j$ becomes about $w_j / (1 + \lambda [l(l+1)]^2)$: for $\lambda = 3 \cdot 10^{-6}$ 0.01 % smaller at $l = 2$, 0.3 % at $l = 5$, 12 % at $l = 14$.

Largest distance between fit and mesh in % of the bubble diameter, $l_{\max} = 14$ (December 2026):

| Fit | 288 swarm bubbles of 4-6 mm: median / 95 % / max | 8 mm bubble, 255 frames star-shaped from the centroid: median / 95 % / max | 8 mm: frames above 5 % |
|---|---|---|---|
| default | 0.80 / 2.4 / 5.4 | 3.6 / 16.8 / 40 | 94 |
| centroid, equal, 0 | 0.80 / 2.5 / 5.1 | 3.9 / 21.7 / 596 | 110 |
| centroid, solid-angle, 1e-6 | 0.86 / 2.9 / 7.1 | 1.7 / 5.5 / 115 | 17 |
| centroid, solid-angle, 3e-6 | 0.92 / 3.1 / 7.3 | 1.7 / 5.0 / 56 | 13 |
| centroid, solid-angle, 1e-5 | 1.08 / 3.5 / 7.9 | 1.9 / 4.5 / 20 | 9 |

- In 61 more frames the 8 mm bubble is not star-shaped from its centroid. No weights or penalty can repair that: leave out rows with `hidden` above 0.
- Weights of different centres cannot be compared or mixed (the $l = 1$ weights hold most of the difference), and the velocity is that of the chosen centre. Use one setting for a whole dataset.

Recommended (report of December 2026, 6 mm swarm tables and solver dumps): `--centre centroid --penalty 3e-6` with equal weights for swarms of 4-6 mm. Of 174 impossible fits of the default fit (radius 0 or negative somewhere) none remain, and 14 % are still more than 5 % of the diameter off, against 100 % before. For single bubbles of about 8 mm use `--weights solid-angle` as well. The centre is the main repair for 6 mm; the penalty removes most of the remaining spikes.

#### Use in a solver (inline)

A solver can fit each bubble while it runs, without `.ft3` files: link `bin/libsphfit.a` (or compile `src/sph_fit.cpp` with C++17 and Eigen), include `src/sph_fit.h` and call per bubble, from as many threads as wanted:

```c
#include "sph_fit.h"

/* xyz: n points x y z; tri: nt triangles of 3 point numbers from 0,
 * all with the same orientation (both arrays contiguous, not changed) */
struct sph_options opt = {14, SPH_LEGENDRE_RECURRENCE, SPH_SOLVER_AUTO,
                          SPH_CENTRE_CENTROID, SPH_WEIGHT_EQUAL, SPH_PENALTY_DEFAULT};
double centre[3], *w = malloc(sph_num_weights(opt.l_max) * sizeof *w);
struct sph_info info;
int status = sph_fit_mesh(xyz, n, tri, nt, &opt, centre, w, &info);
if (status != SPH_OK || info.hidden > 0 || info.spikiness > 50)
    /* weights not reliable: log it, leave the row out or repair it later */;
```

- `centre` is the centroid in the coordinates of `xyz`: add a window shift if the solver has one.
- `info` (may be `NULL`) gives the fit error `rms` and `max`, `hidden` (above 0: not star-shaped from the centre, no fit can describe the bubble) and `spikiness` (largest Laplacian of $r$ over the mean radius, the same as `scripts/sph_spikiness.py` gives for a table; `INFINITY` for an impossible surface). Log these with the weights: they show bad rows without the mesh. Computing them costs about 8 % of the fit.
- A fit with info takes about 90 ms for 20,000 points at $l_{\max} = 14$ on one thread, about in proportion to the number of points.
- The function never stops the program, prints nothing and starts no threads; the status says what happened (`sph_status_text()`).
- `sph_fit(xyz, n, ...)` without triangles is the old fit (centre of the bounding box): keep it only to continue an existing dataset.

#### Integration with `script.sh`

The `scripts/script.sh` shell script provides a polling loop that watches for new `.ft3` files, moves them to a conversion directory, runs the C++ converter, and cleans up. Edit the paths in `scripts/script.sh` to match your simulation directory layout.

---

## File Descriptions

### C++ Source Files (`src/`)

| File | Description |
|------|-------------|
| `src/converter.cpp` | Main application. Parses CLI arguments, iterates over `.ft3` files, calls `sph_fit_mesh()` per bubble (parallelised with OpenMP), computes inter-frame velocities via forward differencing, and writes the output CSV. |
| `src/sph_fit.h`, `src/sph_fit.cpp` | Fit of one bubble as a library with a C interface (`libsphfit.a`): points in, centre, weights, status and fit error out. `sph_fit()`: the default fit, points only; `sph_fit_mesh()`: with triangles and the options for centre, weights and penalty. Never stops the calling program. Used by the converter; a solver can call it inline (see *Use in a solver*). Thread safe, starts no threads. `sph_info` also gives `hidden` and `spikiness`. |
| `src/ft3_reader.hpp` | Header-only FT3 binary parser. Reads the file header (cycle, time, grid dimensions), skips Eulerian field arrays, and extracts per-bubble vertex positions and triangular face connectivity via bulk reads. Also provides geometry helpers: mesh volume/area (signed tetrahedron method), volume-equivalent diameter, and the folder-naming convention. |
| `src/sph_harm_math.hpp` | Header-only spherical harmonic library. Provides: the `real_Y_lm()` scalar function; `build_sph_matrix()` to construct the $N \times (l_{\max}+1)^2$ design matrix; `lstsq()` for Eigen BDCSVD least-squares solving; `cart2sph()` for coordinate conversion. Supports two Legendre back-ends selectable via `LegendreMethod` enum — `STD` (delegates to `std::sph_legendre`) and `RECURRENCE` (local implementation using sectoral/tesseral recurrence with precomputed normalisation, for blocks of points). |
| `src/validate_sph.cpp` | Standalone validation program. Evaluates all 225 real SH basis functions at 8 fixed test points and writes the results to `/tmp/cpp_sph_values.csv` for comparison against Python. |
| `Makefile` | Build rules for `bin/converter` and `bin/validate_sph`. Flags: `-O3 -std=c++17 -fopenmp -I/usr/include/eigen3`. |

### Test / Validation Files (`tests/`)

| File | Description |
|------|-------------|
| `tests/validate_pipeline.py` | End-to-end validation script. Independently re-implements the Python FT3 parsing and SH fitting pipeline, then compares bubble positions and all 225 orbital weights against the C++ CSV output. Reports per-bubble discrepancies exceeding a $10^{-5}$ tolerance. |
| `tests/validate_sph_harm.py` | SH math validation companion. Computes `scipy.special.sph_harm` at the same test points as `validate_sph.cpp` and reports maximum differences. |

### Python Scripts (`scripts/`)

| File | Description |
|------|-------------|
| `scripts/FT3_2_STL_2.py` | Original Python FT3→STL converter (superseded by `converter`). |
| `scripts/stl_2_sph_harm_new.py` | Original Python STL→SH CSV pipeline (superseded by `converter`). |
| `scripts/sph_harm_functions.py` | Python SH helper functions used by the original pipeline. |
| `scripts/sph_spikiness.py` | Spikiness of each row of existing CSV tables, from the weights alone (no meshes): finds spiky and impossible fits in hindsight. `python3 scripts/sph_spikiness.py table.csv --limit 50 --out scores.csv` |

### Other Files

| File | Description |
|------|-------------|
| `scripts/script.sh` | Bash polling loop for production use. Watches for `.ft3` files, moves them to a conversion directory, invokes the C++ converter, and cleans up. |
| `input/F28310.ft3` | Sample FT3 file (cycle 28310) used for testing. |

---

## Future Work

* [ ] Bubbles that are not star-shaped from their centroid (`hidden` above 0), as some 8 mm frames: no fit of $r(\theta, \phi)$ can describe them
* [ ] Point Cloud Input Support
* [ ] Configuration File
* [ ] GUI for Visualising Input and Output Shapes
