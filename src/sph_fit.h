/* Spherical harmonic fit of one closed surface: r(theta, phi) = sum w_j Y_j.
 * C interface of libsphfit.a; used by bin/converter and by other programs.
 * Link with a C++ compiler, or add -lstdc++ -lm.
 *
 * No global state: may be called from several threads at once. Starts no
 * threads, throws no exceptions, prints nothing and never stops the program:
 * the caller decides what to do with the returned status.
 *
 * Order of the weights: j = l*l + l + m, l = 0..l_max, m = -l..l.
 * Basis (Y_l^m of scipy.special.sph_harm, with Condon-Shortley phase):
 *   m < 0: sqrt(2) Im(Y_l^m)   (the negative m, not |m|)
 *   m = 0: Y_l^0
 *   m > 0: sqrt(2) Re(Y_l^m)
 */
#ifndef SPH_FIT_H
#define SPH_FIT_H

#ifdef __cplusplus
extern "C" {
#endif

#define SPH_MAX_LMAX 85 /* factorials overflow above this */

enum sph_status {
    SPH_OK = 0,         /* weights are valid (see sph_info.solver) */
    SPH_ILL_CONDITIONED,/* the points do not determine the weights: SVD weights
                           are given, but may be far too large */
    SPH_TOO_FEW_POINTS, /* fewer points than weights; centre set, weights 0 */
    SPH_BAD_INPUT,      /* l_max, legendre or solver out of range, NULL, or
                           coordinates not finite; outputs NaN */
    SPH_FAILED          /* also SVD failed, or out of memory; weights NaN */
};

/* Associated Legendre functions: local recurrence (default) or C++17 library */
enum sph_legendre { SPH_LEGENDRE_RECURRENCE = 0, SPH_LEGENDRE_STD = 1 };

/* Least squares: Cholesky of the normal equations, with SVD if the points do
 * not determine all weights well (default); or always SVD (about 12x slower) */
enum sph_solver { SPH_SOLVER_AUTO = 0, SPH_SOLVER_SVD = 1 };

/* How the fit went; valid with SPH_OK and SPH_ILL_CONDITIONED */
struct sph_info {
    int points;       /* points used */
    int solver;       /* 0: Cholesky, 1: SVD */
    double rcond;     /* normal matrix: 1/condition number. Below
                         SPH_RCOND_CHOLESKY SVD is used (error of Cholesky is
                         then up to about 1e-10), below SPH_RCOND_SVD the
                         status is SPH_ILL_CONDITIONED */
    double rms, max;  /* |r of the fit - r of the point|, same unit as xyz;
                         large for a surface that r(theta, phi) cannot describe */
    double hidden;    /* sph_fit_mesh with triangles: part of the surface area
                         that faces the centre, 0 to 1. Not 0: not star-shaped
                         from the centre, r(theta, phi) cannot describe it.
                         NaN without triangles */
    double spikiness; /* largest |Laplacian of r(theta, phi)| on the sphere
                         divided by the mean radius, at 3000 directions spread
                         evenly (as sph_spikiness.py): 0 for a sphere, no unit.
                         INFINITY if the fitted radius is 0 or negative in some
                         direction (impossible surface). Above about 50 the fit
                         has spikes. NaN if the fit failed */
};
#define SPH_RCOND_CHOLESKY 1e-6
#define SPH_RCOND_SVD 1e-12

/* Number of weights: (l_max + 1)^2 */
int sph_num_weights(int l_max);

/* Text for a status */
const char *sph_status_text(int status);

/* Fit n points, xyz = x0 y0 z0 x1 y1 z1 ... (not changed).
 * centre[3]: centre of the bounding box, origin of the fit, in the
 *            coordinates of xyz (no window shift added).
 * weights:   sph_num_weights(l_max) values.
 * info:      may be NULL (saves computing the fit error).
 * Returns an enum sph_status. */
int sph_fit(const double *xyz, int n, int l_max, int legendre, int solver,
            double centre[3], double *weights, struct sph_info *info);

/* Origin of the fit */
enum sph_centre {
    SPH_CENTRE_BBOX = 0, /* centre of the bounding box (as sph_fit) */
    SPH_CENTRE_CENTROID  /* centroid of the enclosed volume */
};

/* How much each point counts in the least squares */
enum sph_weighting {
    SPH_WEIGHT_EQUAL = 0,  /* the same (as sph_fit): parts of the surface with
                              few points per solid angle, as the top and bottom
                              of a flat bubble, count little */
    SPH_WEIGHT_SOLID_ANGLE /* the solid angle around the point, seen from the
                              centre: all directions count the same */
};

struct sph_options {
    int l_max, legendre, solver; /* as sph_fit */
    int centre;                  /* enum sph_centre */
    int weighting;               /* enum sph_weighting */
    double penalty;              /* >= 0, smoothness, no unit; 0: none. The fit
        minimises  sum_i W_i (r_i - r(i))^2 + penalty sum_j (l (l + 1) w_j)^2,
        with the W_i of all points together 4 pi. The second sum is the integral
        of the squared Laplacian of r over the sphere. Where the points cover all
        directions, w_j becomes about w_j / (1 + penalty (l (l + 1))^2) */
};

/* Penalty that keeps the fit of 4-8 mm bubbles smooth at little cost in accuracy
 * (l_max 14, report of December 2026) */
#define SPH_PENALTY_DEFAULT 3e-6

/* Fit of a closed triangle mesh, with options. tri = 3 point numbers (from 0) per
 * triangle, nt triangles, all with the same orientation (inward or outward). With
 * the centre of the bounding box and equal weights tri may be NULL (nt 0); with
 * also penalty 0 the result is that of sph_fit, bit by bit.
 * centre, weights, info, status: as sph_fit. rms and max are the plain errors at
 * the points, without weights. SPH_BAD_INPUT also for a point number out of
 * range and for a mesh without volume (no centroid). */
int sph_fit_mesh(const double *xyz, int n, const int *tri, int nt,
                 const struct sph_options *options,
                 double centre[3], double *weights, struct sph_info *info);

#ifdef __cplusplus
}
#endif

#endif
