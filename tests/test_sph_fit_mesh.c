/* Test of sph_fit_mesh: centroid, solid-angle weights, smoothness penalty. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sph_fit.h"

#define NT 40
#define NP 60
#define N (NT * NP + 2)
#define M (2 * NT * NP)
#define LMAX 6
#define NW ((LMAX + 1) * (LMAX + 1))

static const double pi = 3.14159265358979323846;
static int bad = 0;
static int tri[3 * M];
static double pts[3 * N], big[3 * N];

static void check(int ok, const char *what)
{
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    bad += !ok;
}

/* Closed mesh, outward triangles: r = r(polar angle p) around c. The points lie
 * on circles of latitude, so they are dense near the poles. */
static void mesh(double (*r)(double), double *c)
{
    int i, j, k = 0, m = 0;
    for (i = 0; i < NT; i++)
        for (j = 0; j < NP; j++, k++) {
            double p = pi * (i + 1) / (NT + 1), t = 2 * pi * j / NP, q = r(p);
            pts[3 * k] = c[0] + q * sin(p) * cos(t);
            pts[3 * k + 1] = c[1] + q * sin(p) * sin(t);
            pts[3 * k + 2] = c[2] + q * cos(p);
        }
    for (i = 0; i < 2; i++, k++) {
        pts[3 * k] = c[0]; pts[3 * k + 1] = c[1];
        pts[3 * k + 2] = c[2] + (i ? -r(pi) : r(0));
    }
#define T(a, b, d) (tri[m++] = (a), tri[m++] = (b), tri[m++] = (d))
    for (j = 0; j < NP; j++) {
        int n = (j + 1) % NP;
        T(N - 2, j, n);
        T(N - 1, (NT - 1) * NP + n, (NT - 1) * NP + j);
        for (i = 0; i < NT - 1; i++) {
            T(i * NP + j, (i + 1) * NP + j, (i + 1) * NP + n);
            T(i * NP + j, (i + 1) * NP + n, i * NP + n);
        }
    }
}

static double p8(double x) { double y = x * x; return (((6435 * y - 12012) * y + 6930) * y - 1260) * y / 128 + 35. / 128; }
static double sphere(double p) { (void)p; return 1; }
static double flat(double p) { return 1 + 0.1 * sqrt(5 / pi) / 4 * (3 * cos(p) * cos(p) - 1); }  /* w_6 = 0.1 */
static double rough(double p) { return 1 + 0.2 * p8(cos(p)); }  /* l = 8: not in a fit up to 6 */

static double diff(const double *a, const double *b, double f)
{
    double e = 0;
    int j;
    for (j = 0; j < NW; j++) if (fabs(a[j] - f * b[j]) > e) e = fabs(a[j] - f * b[j]);
    return e;
}

int main(void)
{
    double o[3] = {0.3, -0.2, 1.7}, c[3], b[3], w[NW], v[NW];
    const double tet[12] = {0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4};
    const int face[12] = {0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3};
    int back[12], i, j, s;
    struct sph_info info, old;
    struct sph_options opt = {LMAX, 0, 0, 0, 0, 0}, x;
    double e, m;

    /* Default options: the same fit as sph_fit, bit by bit; no triangles needed */
    mesh(flat, o);
    sph_fit(pts, N, LMAX, 0, 0, b, v, &old);
    check(sph_fit_mesh(pts, N, NULL, 0, &opt, c, w, &info) == SPH_OK && !memcmp(w, v, sizeof w) && !memcmp(c, b, sizeof c) &&
          info.rms == old.rms && info.hidden != info.hidden, "default options equal sph_fit, without triangles");
    check(sph_fit_mesh(pts, N, tri, M, &opt, c, w, &info) == SPH_OK && !memcmp(w, v, sizeof w) && info.hidden == 0, "default options equal sph_fit, with triangles");

    /* Centroid: of the enclosed volume, whatever the direction of the triangles */
    opt.centre = SPH_CENTRE_CENTROID;
    s = sph_fit_mesh(tet, 4, face, 4, &opt, c, w, NULL);
    check(s == SPH_TOO_FEW_POINTS && fabs(c[0] - 1) + fabs(c[1] - 1) + fabs(c[2] - 1) < 1e-14, "centroid of a tetrahedron");
    for (i = 0; i < 12; i++) back[i] = face[i / 3 * 3 + 2 - i % 3];
    sph_fit_mesh(tet, 4, back, 4, &opt, c, w, NULL);
    check(fabs(c[0] - 1) + fabs(c[1] - 1) + fabs(c[2] - 1) < 1e-14, "same centroid with inward triangles");
    check(sph_fit_mesh(pts, N, tri, M, &opt, c, w, NULL) == SPH_OK && fabs(c[0] - o[0]) + fabs(c[1] - o[1]) + fabs(c[2] - o[2]) < 1e-13, "centroid of a symmetric shape");

    /* Solid-angle weights: the dense points at the poles do not count more */
    mesh(rough, o);
    sph_fit_mesh(pts, N, tri, M, &opt, c, v, NULL);
    opt.weighting = SPH_WEIGHT_SOLID_ANGLE;
    sph_fit_mesh(pts, N, tri, M, &opt, c, w, &info);
    for (e = m = 0, j = 1; j < NW; j++) { e = fmax(e, fabs(w[j])); m = fmax(m, fabs(v[j])); }
    check(e < 2e-3 && m > 10 * e, "solid-angle weights: no l = 8 shape in the lower orders");
    check(info.hidden == 0 && info.solver == 0, "star-shaped: no hidden area");

    /* Penalty: w_j / (1 + penalty (l (l + 1))^2) where the points cover all directions */
    mesh(flat, o);
    opt.penalty = 0.01;
    check(sph_fit_mesh(pts, N, tri, M, &opt, c, w, &info) == SPH_OK && fabs(w[6] / (0.1 / 1.36) - 1) < 0.01, "penalty shrinks l = 2 as the formula");
    check(fabs(w[0] / sqrt(4 * pi) - 1) < 1e-4, "penalty keeps the mean radius");
    x = opt; x.solver = SPH_SOLVER_SVD;
    check(sph_fit_mesh(pts, N, tri, M, &x, c, v, &info) == SPH_OK && info.solver == 1 && diff(v, w, 1) < 1e-12, "SVD gives the same weights");
    for (i = 0; i < 3 * N; i++) big[i] = 1000 * pts[i];
    sph_fit_mesh(big, N, tri, M, &opt, c, v, NULL);
    check(diff(v, w, 1000) < 1e-9, "penalty does not depend on the size of the bubble");
    {   /* equal weights: every point twice must not change the balance with the penalty */
        double *two = malloc(sizeof pts * 2);
        memcpy(two, pts, sizeof pts); memcpy(two + 3 * N, pts, sizeof pts);
        x = opt; x.weighting = SPH_WEIGHT_EQUAL; x.centre = SPH_CENTRE_BBOX;
        sph_fit_mesh(pts, N, NULL, 0, &x, c, w, NULL);
        sph_fit_mesh(two, 2 * N, NULL, 0, &x, c, v, NULL);
        check(diff(v, w, 1) < 1e-13, "penalty does not depend on the number of points");
        free(two);
    }

    /* Bowl: not star-shaped. Reported, and the penalty keeps the weights bounded */
    mesh(sphere, o);
    for (i = 0; i < N; i++) {
        double X = pts[3 * i] - o[0], Y = pts[3 * i + 1] - o[1], Z = pts[3 * i + 2] - o[2];
        pts[3 * i + 2] = o[2] + 0.2 * Z - 1.5 * (X * X + Y * Y);
    }
    opt.penalty = 1e-5;
    s = sph_fit_mesh(pts, N, tri, M, &opt, c, w, &info);
    for (e = 0, j = 0; j < NW; j++) e = fmax(e, fabs(w[j]));
    check(s == SPH_OK && info.hidden > 0.05 && info.hidden < 1 && e < 10, "bowl: hidden area reported, weights bounded");

    /* Wrong input */
    mesh(sphere, o);
    check(sph_fit_mesh(pts, N, NULL, 0, &opt, c, w, NULL) == SPH_BAD_INPUT && w[0] != w[0] && c[0] != c[0], "centroid without triangles");
    x = opt; x.centre = 0;
    check(sph_fit_mesh(pts, N, NULL, 0, &x, c, w, NULL) == SPH_BAD_INPUT, "solid angles without triangles");
    i = tri[5]; tri[5] = N;
    check(sph_fit_mesh(pts, N, tri, M, &opt, c, w, NULL) == SPH_BAD_INPUT, "point number out of range");
    tri[5] = i;
    x = opt; x.penalty = -1; s = sph_fit_mesh(pts, N, tri, M, &x, c, w, NULL) == SPH_BAD_INPUT;
    x.penalty = NAN; s = s && sph_fit_mesh(pts, N, tri, M, &x, c, w, NULL) == SPH_BAD_INPUT;
    x = opt; x.centre = 7; s = s && sph_fit_mesh(pts, N, tri, M, &x, c, w, NULL) == SPH_BAD_INPUT;
    x = opt; x.weighting = 7; s = s && sph_fit_mesh(pts, N, tri, M, &x, c, w, NULL) == SPH_BAD_INPUT;
    check(s && sph_fit_mesh(pts, N, tri, M, NULL, c, w, NULL) == SPH_BAD_INPUT, "wrong options");
    for (i = 0; i < N; i++) pts[3 * i + 2] = 0;
    check(sph_fit_mesh(pts, N, tri, M, &opt, c, w, NULL) == SPH_BAD_INPUT, "no volume: no centroid");
    /* Spikiness: 0 for a sphere; r = 1 + 0.1 Y_2^0: max |Laplacian| = 6 0.1 Y_2^0(pole)
     * (the grid of 3000 directions just misses the pole: 1e-3); impossible: INFINITY */
    x = opt; x.centre = SPH_CENTRE_CENTROID; x.weighting = SPH_WEIGHT_EQUAL; x.penalty = 0;
    mesh(sphere, o);
    check(sph_fit_mesh(pts, N, tri, M, &x, c, w, &info) == SPH_OK && info.spikiness < 1e-9, "spikiness of a sphere 0");
    mesh(flat, o);
    e = 0.6 * sqrt(5 / pi) / 2;
    check(sph_fit_mesh(pts, N, tri, M, &x, c, w, &info) == SPH_OK && fabs(info.spikiness - e) < 2e-3 * e, "spikiness of an l = 2 shape");
    check(sph_fit(pts, N, LMAX, 0, 0, c, w, &old) == SPH_OK && fabs(old.spikiness - info.spikiness) < 1e-9 * e, "sph_fit gives the spikiness too");
    for (i = 0; i < 1000; i++) {   /* two spheres far apart: the fitted mean radius is negative */
        double z = 1 - 2 * (i % 500 + 0.5) / 500, a = 2.39996323 * i, q = sqrt(1 - z * z);
        big[3 * i] = q * cos(a); big[3 * i + 1] = q * sin(a); big[3 * i + 2] = z + (i < 500 ? 4 : -4);
    }
    check(sph_fit(big, 1000, LMAX, 0, 0, c, w, &old) == SPH_OK && isinf(old.spikiness), "impossible surface: spikiness INFINITY");
    check(sph_fit(big, 1000, LMAX, 0, 0, c, w, NULL) == SPH_OK, "no info: no spikiness needed");
    puts(bad ? "FAILED" : "PASS");
    return bad != 0;
}
