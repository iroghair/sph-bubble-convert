// Spherical harmonic fit of one closed surface, see sph_fit.h

#include "sph_fit.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

// Failed checks inside Eigen: exception (caught in sph_fit) instead of abort()
#define eigen_assert(x) \
    do { if (!(x)) throw std::logic_error("Eigen: " #x); } while (false)
#include "sph_harm_math.hpp"
#include <Eigen/Cholesky>

namespace {

// s: square root of the weight of each point; empty for equal weights
struct Points { std::vector<double> theta, phi, r, s; };

struct Mesh { const double* xyz; int n; const int* tri; int nt; };

Eigen::Vector3d corner(const Mesh& mesh, int t, int k, const double* origin)
{
    const double* p = mesh.xyz + 3 * static_cast<long>(mesh.tri[3L * t + k]);
    return {p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]};
}

// Centroid of the enclosed volume; origin: a point near the mesh (round-off).
// False if the mesh has no volume.
bool centroid(const Mesh& mesh, const double* origin, double* centre)
{
    double volume = 0.0, size = 0.0;
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    for (int t = 0; t < mesh.nt; ++t) {
        const Eigen::Vector3d a = corner(mesh, t, 0, origin),
                              b = corner(mesh, t, 1, origin),
                              c = corner(mesh, t, 2, origin);
        const double v = a.dot(b.cross(c));
        volume += v;
        size += a.norm() * b.norm() * c.norm();
        sum += v * (a + b + c) / 4.0;
    }
    if (!(std::abs(volume) > 1e-12 * size)) return false;
    for (int d = 0; d < 3; ++d) centre[d] = origin[d] + sum[d] / volume;
    return true;
}

// Solid angle around each point: a third of that of each of its triangles
// (Van Oosterom and Strackee, 1983)
std::vector<double> solid_angles(const Mesh& mesh, const double* centre)
{
    std::vector<double> w(mesh.n, 0.0);
    for (int t = 0; t < mesh.nt; ++t) {
        const Eigen::Vector3d a = corner(mesh, t, 0, centre),
                              b = corner(mesh, t, 1, centre),
                              c = corner(mesh, t, 2, centre);
        const double x = a.norm(), y = b.norm(), z = c.norm();
        const double omega = 2.0 * std::abs(std::atan2(
            a.dot(b.cross(c)),
            x * y * z + a.dot(b) * z + b.dot(c) * x + a.dot(c) * y));
        for (int k = 0; k < 3; ++k) w[mesh.tri[3L * t + k]] += omega / 3.0;
    }
    return w;
}

// Part of the area of which the inner side is not seen from the centre
double hidden_area(const Mesh& mesh, const double* centre)
{
    double volume = 0.0, area[2] = {0.0, 0.0};   // triangles with v >= 0, v < 0
    for (int t = 0; t < mesh.nt; ++t) {
        const Eigen::Vector3d a = corner(mesh, t, 0, centre),
                              b = corner(mesh, t, 1, centre),
                              c = corner(mesh, t, 2, centre);
        const double v = a.dot(b.cross(c));
        volume += v;
        area[v < 0.0] += (b - a).cross(c - a).norm();
    }
    return area[volume >= 0.0] / (area[0] + area[1]);
}

// Diagonal of the penalty: (l (l + 1))^2
double curvature(int l) { const double q = l * (l + 1.0); return q * q; }

// Basis at n <= SphBlock::SIZE points from point k
struct Basis {
    const Points& p;
    LegendreMethod method;
    int l_max;
    SphBlock block;
    Basis(const Points& pts, int lmax, LegendreMethod m)
        : p(pts), method(m), l_max(lmax), block(lmax) {}

    void rows(int k, int n, Eigen::MatrixXd& out)
    {
        if (method == LegendreMethod::RECURRENCE)
            block.fill(&p.theta[k], &p.phi[k], n, out);
        else
            out.topRows(n) = build_sph_matrix(
                std::vector<double>(p.theta.begin() + k, p.theta.begin() + k + n),
                std::vector<double>(p.phi.begin() + k, p.phi.begin() + k + n),
                l_max, method);
    }
};

// f(k, n) for all blocks of points
template <class F> void for_blocks(const Points& p, F f)
{
    const int N = static_cast<int>(p.r.size());
    for (int k = 0; k < N; k += SphBlock::SIZE) {
        const int n = N - k < SphBlock::SIZE ? N - k : SphBlock::SIZE;
        f(k, n);
    }
}

// Cholesky of (A^T A + P) w = A^T r, summed in blocks so that A is never stored;
// P: the penalty. False if the matrix is ill-conditioned or the result is not finite.
bool cholesky(const Points& p, Basis& basis, double penalty,
              Eigen::VectorXd& w, double& rcond)
{
    const int num = sph_num_weights(basis.l_max);
    Eigen::MatrixXd rows(SphBlock::SIZE, num), M = Eigen::MatrixXd::Zero(num, num);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(num);
    for_blocks(p, [&](int k, int n) {
        basis.rows(k, n, rows);
        Eigen::VectorXd r = Eigen::Map<const Eigen::VectorXd>(&p.r[k], n);
        if (!p.s.empty()) {
            const Eigen::Map<const Eigen::ArrayXd> s(&p.s[k], n);
            rows.topRows(n).array().colwise() *= s;
            r.array() *= s;
        }
        M.selfadjointView<Eigen::Lower>().rankUpdate(rows.topRows(n).transpose());
        rhs.noalias() += rows.topRows(n).transpose() * r;
    });
    if (penalty > 0.0)
        for (int l = 0; l <= basis.l_max; ++l)
            for (int j = l * l; j < (l + 1) * (l + 1); ++j)
                M(j, j) += penalty * curvature(l);
    const Eigen::LLT<Eigen::MatrixXd> llt(M);
    rcond = llt.info() == Eigen::Success ? llt.rcond() : 0.0;
    if (!(rcond >= SPH_RCOND_CHOLESKY)) return false;
    w = llt.solve(rhs);
    return w.allFinite();
}

// The same by SVD; the penalty as extra rows of A
Eigen::VectorXd svd(const Points& p, int l_max, LegendreMethod method,
                    double penalty, double& rcond)
{
    const int n = static_cast<int>(p.r.size()), num = sph_num_weights(l_max);
    Eigen::MatrixXd A = build_sph_matrix(p.theta, p.phi, l_max, method);
    Eigen::VectorXd r = Eigen::Map<const Eigen::VectorXd>(p.r.data(), n);
    if (!p.s.empty()) {
        const Eigen::Map<const Eigen::ArrayXd> s(p.s.data(), n);
        A.array().colwise() *= s;
        r.array() *= s;
    }
    if (penalty > 0.0) {
        A.conservativeResize(n + num, Eigen::NoChange);
        A.bottomRows(num).setZero();
        for (int l = 0; l <= l_max; ++l)
            for (int j = l * l; j < (l + 1) * (l + 1); ++j)
                A(n + j, j) = std::sqrt(penalty * curvature(l));
        r.conservativeResize(n + num);
        r.tail(num).setZero();
    }
    return lstsq(A, r, &rcond);
}

// Largest |Laplacian of r| over the mean radius, at points spread evenly over
// the sphere (Fibonacci grid, as sph_spikiness.py); inf if r <= 0 somewhere
double spikiness(const Eigen::VectorXd& w, int l_max, LegendreMethod method)
{
    const int G = 3000, num = sph_num_weights(l_max);
    Points g;
    g.theta.resize(G);
    g.phi.resize(G);
    g.r.resize(G);
    for (int k = 0; k < G; ++k) {
        const double z = 1.0 - 2.0 * (k + 0.5) / G;
        g.theta[k] = std::fmod(M_PI * (1.0 + std::sqrt(5.0)) * (k + 0.5), 2.0 * M_PI);
        g.phi[k] = std::acos(z);
    }
    Eigen::VectorXd lw(num);
    for (int l = 0; l <= l_max; ++l)
        for (int j = l * l; j < (l + 1) * (l + 1); ++j) lw[j] = l * (l + 1.0) * w[j];

    Basis basis(g, l_max, method);
    Eigen::MatrixXd rows(SphBlock::SIZE, num);
    double r_min = std::numeric_limits<double>::infinity(), lap = 0.0;
    for_blocks(g, [&](int k, int n) {
        basis.rows(k, n, rows);
        r_min = std::min(r_min, (rows.topRows(n) * w).minCoeff());
        lap = std::max(lap, (rows.topRows(n) * lw).cwiseAbs().maxCoeff());
    });
    if (!(r_min > 0.0)) return std::numeric_limits<double>::infinity();
    return lap / (w[0] / std::sqrt(4.0 * M_PI));
}

int fit(const Mesh& mesh, const sph_options& opt,
        double* centre, double* weights, sph_info& info, bool errors)
{
    const double* xyz = mesh.xyz;
    const int n = mesh.n, l_max = opt.l_max;
    const LegendreMethod method = opt.legendre == SPH_LEGENDRE_STD
        ? LegendreMethod::STD : LegendreMethod::RECURRENCE;

    // Centre of the bounding box (= PyVista PolyData.center)
    for (int d = 0; d < 3; ++d) {
        double lo = 1e300, hi = -1e300;
        for (int i = 0; i < n; ++i) {
            lo = std::min(lo, xyz[3 * i + d]);
            hi = std::max(hi, xyz[3 * i + d]);
        }
        centre[d] = (lo + hi) / 2.0;
    }
    if (opt.centre == SPH_CENTRE_CENTROID) {
        const double box[3] = {centre[0], centre[1], centre[2]};
        if (!centroid(mesh, box, centre)) return SPH_BAD_INPUT;
    }
    std::vector<double> omega;
    if (opt.weighting == SPH_WEIGHT_SOLID_ANGLE) omega = solid_angles(mesh, centre);
    if (mesh.nt > 0) info.hidden = hidden_area(mesh, centre);

    Points p;
    p.theta.reserve(n);
    p.phi  .reserve(n);
    p.r    .reserve(n);
    for (int i = 0; i < n; ++i) {
        const auto sph = cart2sph(xyz[3 * i]     - centre[0],
                                  xyz[3 * i + 1] - centre[1],
                                  xyz[3 * i + 2] - centre[2]);
        if (!std::isfinite(sph.r)) return SPH_BAD_INPUT;   // overflow
        if (sph.r < 1e-20) continue;   // point at the centre: no direction
        p.theta.push_back(sph.theta_az);
        p.phi  .push_back(sph.phi_pol);
        p.r    .push_back(sph.r);
        if (!omega.empty()) p.s.push_back(omega[i]);
    }

    const int num = sph_num_weights(l_max);
    info.points = static_cast<int>(p.r.size());
    if (info.points < num) {
        std::fill(weights, weights + num, 0.0);
        return SPH_TOO_FEW_POINTS;
    }

    // Weights of all points together: 4 pi. Equal weights stay 1 (as sph_fit);
    // then the penalty is scaled instead.
    double penalty = opt.penalty;
    if (p.s.empty()) {
        penalty *= info.points / (4.0 * M_PI);
    } else {
        double sum = 0.0;
        for (double s : p.s) sum += s;
        for (double& s : p.s) s = std::sqrt(s * 4.0 * M_PI / sum);
    }

    Basis basis(p, l_max, method);
    Eigen::VectorXd w;
    info.solver = 0;
    bool done = false;
    if (opt.solver == SPH_SOLVER_AUTO) {
        try {
            done = cholesky(p, basis, penalty, w, info.rcond);
        } catch (const std::logic_error&) {
            // check inside Eigen: try SVD
        }
    }
    if (!done) {
        info.solver = 1;
        w = svd(p, l_max, method, penalty, info.rcond);
        if (!w.allFinite()) return SPH_FAILED;
    }

    info.rms = info.max = 0.0;
    if (errors) {
        Eigen::MatrixXd rows(SphBlock::SIZE, num);
        double sum = 0.0;
        for_blocks(p, [&](int k, int m) {
            basis.rows(k, m, rows);
            const Eigen::VectorXd e = rows.topRows(m) * w -
                                      Eigen::Map<const Eigen::VectorXd>(&p.r[k], m);
            sum += e.squaredNorm();
            info.max = std::max(info.max, e.cwiseAbs().maxCoeff());
        });
        info.rms = std::sqrt(sum / info.points);
        info.spikiness = spikiness(w, l_max, method);
    }
    std::copy(w.data(), w.data() + num, weights);
    return info.rcond < SPH_RCOND_SVD ? SPH_ILL_CONDITIONED : SPH_OK;
}

} // namespace

int sph_num_weights(int l_max) { return (l_max + 1) * (l_max + 1); }

const char* sph_status_text(int status)
{
    switch (status) {
    case SPH_OK:             return "ok";
    case SPH_ILL_CONDITIONED: return "ill-conditioned, weights not reliable";
    case SPH_TOO_FEW_POINTS: return "too few points";
    case SPH_BAD_INPUT:      return "input wrong or not finite";
    case SPH_FAILED:         return "fit failed";
    }
    return "unknown status";
}

int sph_fit(const double* xyz, int n, int l_max, int legendre, int solver,
            double centre[3], double* weights, sph_info* info)
{
    const sph_options options = {l_max, legendre, solver, SPH_CENTRE_BBOX,
                                 SPH_WEIGHT_EQUAL, 0.0};
    return sph_fit_mesh(xyz, n, nullptr, 0, &options, centre, weights, info);
}

int sph_fit_mesh(const double* xyz, int n, const int* tri, int nt,
                 const sph_options* options,
                 double centre[3], double* weights, sph_info* info)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (info) *info = {0, 0, 0.0, nan, nan, nan, nan};
    if (!centre || !weights || !options || options->l_max < 0 ||
        options->l_max > SPH_MAX_LMAX)
        return SPH_BAD_INPUT;
    const sph_options& opt = *options;
    const bool needs_mesh = opt.centre != SPH_CENTRE_BBOX ||
                            opt.weighting != SPH_WEIGHT_EQUAL;

    int status = SPH_OK;
    if (n < 0 || (n > 0 && !xyz) ||
        nt < 0 || (nt > 0 && !tri) || (needs_mesh && nt == 0) ||
        (opt.legendre != SPH_LEGENDRE_RECURRENCE && opt.legendre != SPH_LEGENDRE_STD) ||
        (opt.solver != SPH_SOLVER_AUTO && opt.solver != SPH_SOLVER_SVD) ||
        (opt.centre != SPH_CENTRE_BBOX && opt.centre != SPH_CENTRE_CENTROID) ||
        (opt.weighting != SPH_WEIGHT_EQUAL && opt.weighting != SPH_WEIGHT_SOLID_ANGLE) ||
        !(opt.penalty >= 0.0 && std::isfinite(opt.penalty)))
        status = SPH_BAD_INPUT;
    for (long i = 0; status == SPH_OK && i < 3L * nt; ++i)
        if (tri[i] < 0 || tri[i] >= n) status = SPH_BAD_INPUT;
    for (long i = 0; status == SPH_OK && i < 3L * n; ++i)
        if (!std::isfinite(xyz[i])) status = SPH_BAD_INPUT;

    if (status == SPH_OK) {
        sph_info result = {0, 0, 0.0, nan, nan, nan, nan};
        try {
            status = fit({xyz, n, tri, nt}, opt, centre, weights, result,
                         info != nullptr);
        } catch (...) {
            status = SPH_FAILED;
        }
        if (info) *info = result;
    }
    if (status == SPH_BAD_INPUT) std::fill(centre, centre + 3, nan);
    if (status == SPH_BAD_INPUT || status == SPH_FAILED)
        std::fill(weights, weights + sph_num_weights(opt.l_max), nan);
    return status;
}
