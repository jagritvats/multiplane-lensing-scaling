// OpenMP Multiplane Gravitational Lens Search (v2): exploratory float64 search tool.
// Not part of the certification; candidates found here are certified separately by
// certify_all_standalone.py.
// Upgrades over v1:
// 1. 2-Stage Adaptive Source-Plane Zoom (coarse + 10x zoomed caustic-pocket rasterization)
// 2. Warm-start from previous best JSON + multi-scale mutation + sub-pixel y-hill-climbing
// 3. Supports arbitrary (g_1, ..., g_K) including (1,1,1), (1,2), (2,1), (2,2), (1,1,1,1), (2,3), (3,2)
//
// Compile: g++ -O3 -march=native -fopenmp multiplane_search_v2.cpp -o multiplane_search_v2.exe
// Usage:   ./multiplane_search_v2.exe <mode> <seconds> <out_json> [warm_json]

#include <cmath>
#include <complex>
#include <vector>
#include <string>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <random>
#include <algorithm>
#include <chrono>
#include <atomic>
#include <omp.h>

using cd = std::complex<double>;

struct LensConfig {
    int K;
    std::vector<int> g;
    std::vector<std::vector<cd>> z;
    std::vector<std::vector<double>> m;
    std::vector<double> u;
    double beta[6][6];

    void compute_beta() {
        for (int a = 0; a < 6; ++a)
            for (int b = 0; b < 6; ++b)
                beta[a][b] = 0.0;
        for (int a = 0; a < K; ++a)
            for (int b = a + 1; b < K; ++b)
                beta[a][b] = (u[b] - u[a]) / (u[b] * (1.0 - u[a]));
    }
};

struct EvalResult {
    cd y;
    cd dy_dz;
    cd dy_dzb;
    double min_pole_dist2;
};

inline EvalResult eval_lens(const LensConfig& cfg, cd x1) {
    cd xs[6], alphas[6], dx_dz[6], dx_dzb[6], da_dz[6], da_dzb[6];
    xs[0] = x1;
    dx_dz[0] = cd(1.0, 0.0);
    dx_dzb[0] = cd(0.0, 0.0);
    double min_d2 = 1e30;

    for (int i = 0; i < cfg.K; ++i) {
        cd xi = xs[i];
        cd ai(0.0, 0.0), Gi(0.0, 0.0);
        int gi = cfg.g[i];
        for (int j = 0; j < gi; ++j) {
            cd diff = xi - cfg.z[i][j];
            double d2 = std::norm(diff);
            if (d2 < min_d2) min_d2 = d2;
            if (d2 < 1e-30) return {cd(1e30, 1e30), cd(0,0), cd(0,0), 0.0};
            cd inv_dc = diff / d2;
            double mj = cfg.m[i][j];
            ai += mj * inv_dc;
            Gi += mj * inv_dc * inv_dc;
        }
        alphas[i] = ai;
        da_dz[i] = -Gi * std::conj(dx_dzb[i]);
        da_dzb[i] = -Gi * std::conj(dx_dz[i]);

        if (i + 1 < cfg.K) {
            cd xn = x1, dz(1.0, 0.0), dzb(0.0, 0.0);
            for (int a = 0; a <= i; ++a) {
                double b = cfg.beta[a][i + 1];
                xn -= b * alphas[a];
                dz -= b * da_dz[a];
                dzb -= b * da_dzb[a];
            }
            xs[i + 1] = xn;
            dx_dz[i + 1] = dz;
            dx_dzb[i + 1] = dzb;
        }
    }
    cd y = x1, dy_dz(1.0, 0.0), dy_dzb(0.0, 0.0);
    for (int a = 0; a < cfg.K; ++a) {
        y -= alphas[a];
        dy_dz -= da_dz[a];
        dy_dzb -= da_dzb[a];
    }
    return {y, dy_dz, dy_dzb, min_d2};
}

inline cd eval_y_only(const LensConfig& cfg, cd x1, double& min_d2) {
    cd xs[6], alphas[6];
    xs[0] = x1;
    min_d2 = 1e30;
    for (int i = 0; i < cfg.K; ++i) {
        cd xi = xs[i];
        cd ai(0.0, 0.0);
        int gi = cfg.g[i];
        for (int j = 0; j < gi; ++j) {
            cd diff = xi - cfg.z[i][j];
            double d2 = std::norm(diff);
            if (d2 < min_d2) min_d2 = d2;
            if (d2 < 1e-30) return cd(1e30, 1e30);
            ai += (cfg.m[i][j] / d2) * diff;
        }
        alphas[i] = ai;
        if (i + 1 < cfg.K) {
            cd xn = x1;
            for (int a = 0; a <= i; ++a) xn -= cfg.beta[a][i + 1] * alphas[a];
            xs[i + 1] = xn;
        }
    }
    cd y = x1;
    for (int a = 0; a < cfg.K; ++a) y -= alphas[a];
    return y;
}

struct RootInfo { cd x1; double det; double res; };

inline bool refine_seed(const LensConfig& cfg, cd y_target, cd z0, RootInfo& out, int max_iter = 40) {
    cd z = z0;
    for (int it = 0; it < max_iter; ++it) {
        EvalResult ev = eval_lens(cfg, z);
        if (ev.min_pole_dist2 < 1e-26) return false;
        cd f = ev.y - y_target;
        double fn = std::norm(f);
        if (fn < 1e-25) {
            double det = std::norm(ev.dy_dz) - std::norm(ev.dy_dzb);
            if (std::abs(det) < 1e-11) return false;
            out = {z, det, std::sqrt(fn)};
            return true;
        }
        cd fx = ev.dy_dz + ev.dy_dzb;
        cd fy = cd(0.0, 1.0) * (ev.dy_dz - ev.dy_dzb);
        double a = fx.real(), b = fy.real(), c = fx.imag(), d = fy.imag();
        double det = a * d - b * c;
        if (!std::isfinite(det) || std::abs(det) < 1e-24) return false;
        double dx = -(d * f.real() - b * f.imag()) / det;
        double dy = -(-c * f.real() + a * f.imag()) / det;
        double step = std::hypot(dx, dy);
        double sc = (step > 0.4) ? (0.4 / step) : 1.0;
        z += cd(sc * dx, sc * dy);
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag()) || std::norm(z) > 1e8) return false;
    }
    EvalResult ev = eval_lens(cfg, z);
    double r = std::abs(ev.y - y_target);
    double det = std::norm(ev.dy_dz) - std::norm(ev.dy_dzb);
    if (r < 1e-11 && std::abs(det) > 1e-11 && ev.min_pole_dist2 > 1e-22) {
        out = {z, det, r};
        return true;
    }
    return false;
}

inline double cross2d(cd a, cd b, cd c) {
    return (b.real() - a.real()) * (c.imag() - a.imag()) -
           (b.imag() - a.imag()) * (c.real() - a.real());
}

struct SearchOutcome {
    int count;
    int pos_cnt;
    int neg_cnt;
    cd best_y;
    double min_det;
    std::vector<RootInfo> roots;
};

// Rasterize Ygrid triangles into a box [y_center - src_box, y_center + src_box]
void rasterize_to_hist(const std::vector<cd>& Ygrid, const std::vector<double>& Dgrid, int N1,
                       cd y_center, double src_box, int srcN, std::vector<int>& hist) {
    hist.assign(srcN * srcN, 0);
    double sh = (2.0 * src_box) / srcN;
    double inv_sh = 1.0 / sh;
    double max_edge = std::max(0.8, 0.7 * src_box);

    auto raster_tri = [&](cd a, cd b, cd c) {
        if (std::abs(a-b) > max_edge || std::abs(b-c) > max_edge || std::abs(c-a) > max_edge) return;
        double area2 = cross2d(a, b, c);
        if (std::abs(area2) < 1e-19) return;
        double minx = std::min({a.real(), b.real(), c.real()});
        double maxx = std::max({a.real(), b.real(), c.real()});
        double miny = std::min({a.imag(), b.imag(), c.imag()});
        double maxy = std::max({a.imag(), b.imag(), c.imag()});
        int ix0 = std::max(0, (int)std::floor((minx - (y_center.real() - src_box)) * inv_sh));
        int ix1 = std::min(srcN - 1, (int)std::ceil((maxx - (y_center.real() - src_box)) * inv_sh));
        int iy0 = std::max(0, (int)std::floor((miny - (y_center.imag() - src_box)) * inv_sh));
        int iy1 = std::min(srcN - 1, (int)std::ceil((maxy - (y_center.imag() - src_box)) * inv_sh));
        if (ix0 > ix1 || iy0 > iy1) return;
        if ((ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 4500) return;
        double sgn = (area2 > 0) ? 1.0 : -1.0;
        for (int py = iy0; py <= iy1; ++py) {
            double cy = (y_center.imag() - src_box) + (py + 0.5) * sh;
            for (int px = ix0; px <= ix1; ++px) {
                double cx = (y_center.real() - src_box) + (px + 0.5) * sh;
                cd p(cx, cy);
                if (sgn * cross2d(a, b, p) >= 0.0 &&
                    sgn * cross2d(b, c, p) >= 0.0 &&
                    sgn * cross2d(c, a, p) >= 0.0) {
                    hist[py * srcN + px]++;
                }
            }
        }
    };

    for (int iy = 0; iy < N1 - 1; ++iy) {
        for (int ix = 0; ix < N1 - 1; ++ix) {
            int i00 = iy * N1 + ix, i10 = i00 + 1, i01 = i00 + N1, i11 = i01 + 1;
            if (Dgrid[i00] < 1e-8 || Dgrid[i10] < 1e-8 || Dgrid[i01] < 1e-8 || Dgrid[i11] < 1e-8) continue;
            raster_tri(Ygrid[i00], Ygrid[i10], Ygrid[i11]);
            raster_tri(Ygrid[i00], Ygrid[i11], Ygrid[i01]);
        }
    }
}

SearchOutcome solve_at_y(const LensConfig& cfg, cd yc, const std::vector<cd>& Ygrid,
                         const std::vector<double>& Dgrid, double img_box, int N1, bool deep) {
    double h = (2.0 * img_box) / (N1 - 1);
    double max_edge = 1.6;
    std::vector<cd> seeds;
    seeds.reserve(512);

    // 1. Covering triangle centroids
    for (int iy = 0; iy < N1 - 1; ++iy) {
        double y0 = -img_box + iy * h;
        for (int ix = 0; ix < N1 - 1; ++ix) {
            double x0 = -img_box + ix * h;
            int i00 = iy * N1 + ix, i10 = i00 + 1, i01 = i00 + N1, i11 = i01 + 1;
            if (Dgrid[i00] < 1e-8 || Dgrid[i10] < 1e-8 || Dgrid[i01] < 1e-8 || Dgrid[i11] < 1e-8) continue;
            auto chk = [&](cd a, cd b, cd c, cd xa, cd xb, cd xc) {
                if (std::abs(a-b) > max_edge || std::abs(b-c) > max_edge || std::abs(c-a) > max_edge) return;
                double area2 = cross2d(a, b, c);
                if (std::abs(area2) < 1e-19) return;
                double sgn = (area2 > 0) ? 1.0 : -1.0;
                if (sgn * cross2d(a, b, yc) >= -1e-12 &&
                    sgn * cross2d(b, c, yc) >= -1e-12 &&
                    sgn * cross2d(c, a, yc) >= -1e-12) {
                    seeds.push_back((xa + xb + xc) / 3.0);
                }
            };
            cd x00(x0, y0), x10(x0 + h, y0), x01(x0, y0 + h), x11(x0 + h, y0 + h);
            chk(Ygrid[i00], Ygrid[i10], Ygrid[i11], x00, x10, x11);
            chk(Ygrid[i00], Ygrid[i11], Ygrid[i01], x00, x11, x01);
        }
    }
    // 2. Local minima of |Ygrid - yc| AND local minima of Dgrid (pole preimages)
    for (int iy = 1; iy < N1 - 1; ++iy) {
        for (int ix = 1; ix < N1 - 1; ++ix) {
            int idx = iy * N1 + ix;
            double v = std::norm(Ygrid[idx] - yc);
            if (v < 0.35 &&
                v <= std::norm(Ygrid[idx - 1] - yc) && v <= std::norm(Ygrid[idx + 1] - yc) &&
                v <= std::norm(Ygrid[idx - N1] - yc) && v <= std::norm(Ygrid[idx + N1] - yc)) {
                seeds.push_back(cd(-img_box + ix * h, -img_box + iy * h));
            }
            double dv = Dgrid[idx];
            if (dv < 0.12 &&
                dv <= Dgrid[idx - 1] && dv <= Dgrid[idx + 1] &&
                dv <= Dgrid[idx - N1] && dv <= Dgrid[idx + N1]) {
                cd base(-img_box + ix * h, -img_box + iy * h);
                for (int k = 0; k < 6; ++k) {
                    double ang = 2.0 * M_PI * k / 6.0;
                    seeds.push_back(base + cd(0.2 * h * std::cos(ang), 0.2 * h * std::sin(ang)));
                }
            }
        }
    }
    if (deep) {
        for (int j = 0; j < cfg.g[0]; ++j) {
            for (double rad : {1e-4, 1e-3, 1e-2, 0.05}) {
                for (int k = 0; k < 12; ++k) {
                    double ang = 2.0 * M_PI * k / 12.0;
                    seeds.push_back(cfg.z[0][j] + cd(rad * std::cos(ang), rad * std::sin(ang)));
                }
            }
        }
    }

    std::vector<RootInfo> roots;
    for (cd s : seeds) {
        RootInfo ri;
        if (refine_seed(cfg, yc, s, ri, deep ? 50 : 35)) {
            bool dup = false;
            for (auto& r : roots) if (std::abs(r.x1 - ri.x1) < 1e-6) { dup = true; break; }
            if (!dup) roots.push_back(ri);
        }
    }
    int pos = 0, neg = 0;
    double mdet = 1e30;
    for (auto& r : roots) {
        if (r.det > 0) pos++; else neg++;
        mdet = std::min(mdet, std::abs(r.det));
    }
    if (roots.empty()) mdet = 0.0;
    return {(int)roots.size(), pos, neg, yc, mdet, roots};
}

SearchOutcome evaluate_config_v2(const LensConfig& cfg, double img_box, int gridN, double src_box, int srcN,
                                 bool do_zoom, bool deep_verify, cd hint_y = cd(0,0), bool has_hint = false) {
    const int N1 = gridN;
    std::vector<cd> Ygrid(N1 * N1);
    std::vector<double> Dgrid(N1 * N1);
    double h = (2.0 * img_box) / (N1 - 1);
    for (int iy = 0; iy < N1; ++iy) {
        double yv = -img_box + iy * h;
        for (int ix = 0; ix < N1; ++ix) {
            double xv = -img_box + ix * h;
            double md2 = 0.0;
            Ygrid[iy * N1 + ix] = eval_y_only(cfg, cd(xv, yv), md2);
            Dgrid[iy * N1 + ix] = md2;
        }
    }

    std::vector<int> hist;
    rasterize_to_hist(Ygrid, Dgrid, N1, cd(0.0, 0.0), src_box, srcN, hist);
    double sh = (2.0 * src_box) / srcN;

    struct Pix { int val; int idx; };
    std::vector<Pix> top;
    int max_h = 0;
    for (int v : hist) if (v > max_h) max_h = v;
    int thresh = std::max(1, max_h - 3);
    for (int i = 0; i < srcN * srcN; ++i) if (hist[i] >= thresh) top.push_back({hist[i], i});
    std::sort(top.begin(), top.end(), [](const Pix& a, const Pix& b) { return a.val > b.val; });

    std::vector<cd> y_cands;
    if (has_hint) y_cands.push_back(hint_y);
    int n_coarse = deep_verify ? 8 : 3;
    for (auto& p : top) {
        int py = p.idx / srcN, px = p.idx % srcN;
        cd yc(-src_box + (px + 0.5) * sh, -src_box + (py + 0.5) * sh);
        bool dist = true;
        for (auto& prev : y_cands) if (std::abs(yc - prev) < 1.5 * sh) { dist = false; break; }
        if (dist) {
            y_cands.push_back(yc);
            if ((int)y_cands.size() >= n_coarse + (has_hint ? 1 : 0)) break;
        }
    }
    if (y_cands.empty()) y_cands.push_back(cd(0.0, 0.0));

    // Stage 2: Adaptive 10x zoom around top coarse peak
    if (do_zoom) {
        cd zcenter = y_cands[0];
        double zbox = src_box * 0.14;
        int zN = 64;
        std::vector<int> zhist;
        rasterize_to_hist(Ygrid, Dgrid, N1, zcenter, zbox, zN, zhist);
        double zsh = (2.0 * zbox) / zN;
        int zmax = 0;
        for (int v : zhist) if (v > zmax) zmax = v;
        std::vector<Pix> ztop;
        for (int i = 0; i < zN * zN; ++i) if (zhist[i] >= std::max(1, zmax - 1)) ztop.push_back({zhist[i], i});
        std::sort(ztop.begin(), ztop.end(), [](const Pix& a, const Pix& b) { return a.val > b.val; });
        int added = 0;
        for (auto& p : ztop) {
            int py = p.idx / zN, px = p.idx % zN;
            cd yc((zcenter.real() - zbox) + (px + 0.5) * zsh, (zcenter.imag() - zbox) + (py + 0.5) * zsh);
            bool dist = true;
            for (auto& prev : y_cands) if (std::abs(yc - prev) < 1.5 * zsh) { dist = false; break; }
            if (dist) {
                y_cands.push_back(yc);
                if (++added >= (deep_verify ? 6 : 3)) break;
            }
        }
    }

    SearchOutcome best{0, 0, 0, cd(0,0), 0.0, {}};
    for (cd yc : y_cands) {
        SearchOutcome out = solve_at_y(cfg, yc, Ygrid, Dgrid, img_box, N1, deep_verify);
        if (out.count > best.count || (out.count == best.count && out.min_det > best.min_det)) {
            best = std::move(out);
        }
    }
    return best;
}

// Simple minimal JSON loader for our own saved best_*.json format
bool load_warm_json(const std::string& path, LensConfig& cfg, cd& hint_y) {
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss; ss << f.rdbuf();
    std::string s = ss.str();

    auto parse_nums = [](const std::string& sub) {
        std::vector<double> vals;
        size_t i = 0;
        while (i < sub.size()) {
            if (std::isdigit(sub[i]) || sub[i] == '-' || sub[i] == '.') {
                char* endp = nullptr;
                double v = std::strtod(sub.c_str() + i, &endp);
                if (endp > sub.c_str() + i) {
                    vals.push_back(v);
                    i = endp - sub.c_str();
                    continue;
                }
            }
            i++;
        }
        return vals;
    };

    auto get_bracket = [&](const std::string& key, size_t start = 0) -> std::string {
        size_t p = s.find("\"" + key + "\"", start);
        if (p == std::string::npos) return "";
        size_t b = s.find('[', p);
        int dep = 0;
        for (size_t i = b; i < s.size(); ++i) {
            if (s[i] == '[') dep++;
            else if (s[i] == ']') { dep--; if (dep == 0) return s.substr(b, i - b + 1); }
        }
        return "";
    };

    auto gv = parse_nums(get_bracket("g"));
    auto uv = parse_nums(get_bracket("u"));
    auto yv = parse_nums(get_bracket("y"));
    if (gv.empty() || uv.size() != gv.size() || yv.size() < 2) return false;
    cfg.K = (int)gv.size();
    cfg.g.resize(cfg.K);
    cfg.u = uv;
    cfg.z.resize(cfg.K);
    cfg.m.resize(cfg.K);
    for (int i = 0; i < cfg.K; ++i) cfg.g[i] = (int)std::round(gv[i]);
    hint_y = cd(yv[0], yv[1]);

    size_t pos = s.find("\"planes\"");
    for (int i = 0; i < cfg.K; ++i) {
        size_t pz = s.find("\"z\"", pos);
        size_t pm = s.find("\"m\"", pz);
        auto zv = parse_nums(get_bracket("z", pz));
        auto mv = parse_nums(get_bracket("m", pm));
        cfg.z[i].resize(cfg.g[i]);
        cfg.m[i].resize(cfg.g[i]);
        for (int j = 0; j < cfg.g[i]; ++j) {
            cfg.z[i][j] = cd(zv[2*j], zv[2*j+1]);
            cfg.m[i][j] = mv[j];
        }
        pos = pm + 3;
    }
    cfg.compute_beta();
    return true;
}

LensConfig make_random_cfg(const std::vector<int>& g, std::mt19937_64& rng, int archetype) {
    LensConfig cfg;
    cfg.K = (int)g.size();
    cfg.g = g;
    cfg.z.resize(cfg.K);
    cfg.m.resize(cfg.K);
    cfg.u.resize(cfg.K);
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::uniform_real_distribution<double> Upos(-1.4, 1.4);
    std::uniform_real_distribution<double> Ulog(-1.3, 1.0);

    if (archetype == 0) {
        for (int i = 0; i < cfg.K; ++i) cfg.u[i] = 0.03 + 0.94 * U01(rng);
        std::sort(cfg.u.begin(), cfg.u.end());
    } else if (archetype == 1) {
        // Near-decoupled high-beta regime (empirically produced 27+ in (2,2) searches)
        for (int i = 0; i < cfg.K; ++i) cfg.u[i] = 0.03 + 0.95 * U01(rng);
        std::sort(cfg.u.begin(), cfg.u.end());
        cfg.u[cfg.K - 1] = 0.86 + 0.13 * U01(rng);
        cfg.u[0] = 0.03 + 0.25 * U01(rng);
        std::sort(cfg.u.begin(), cfg.u.end());
    } else {
        for (int i = 0; i < cfg.K; ++i) cfg.u[i] = (i + 0.5 + 0.35 * (U01(rng) - 0.5)) / (cfg.K + 0.5);
        std::sort(cfg.u.begin(), cfg.u.end());
    }
    for (int i = 1; i < cfg.K; ++i) if (cfg.u[i] - cfg.u[i-1] < 0.01) cfg.u[i] = std::min(0.995, cfg.u[i-1] + 0.01);
    cfg.compute_beta();

    for (int i = 0; i < cfg.K; ++i) {
        cfg.z[i].resize(g[i]);
        cfg.m[i].resize(g[i]);
        if (i == 0 && g[0] == 1) {
            cfg.z[0][0] = cd(0.0, 0.0); cfg.m[0][0] = 1.0;
        } else if (archetype == 1 && i > 0) {
            // Smaller Plane-2 cluster inside Plane-1 caustic
            double sc = 0.1 + 0.5 * U01(rng);
            cd cen(0.6 * (2*U01(rng)-1), 0.6 * (2*U01(rng)-1));
            for (int j = 0; j < g[i]; ++j) {
                cfg.z[i][j] = cen + cd(sc * Upos(rng), sc * Upos(rng));
                cfg.m[i][j] = sc * sc * std::pow(10.0, -0.5 + 1.0 * U01(rng));
            }
        } else {
            double sc = (i == 0) ? 1.1 : std::pow(10.0, -0.7 + 1.0 * U01(rng));
            for (int j = 0; j < g[i]; ++j) {
                cfg.z[i][j] = cd(sc * Upos(rng), sc * Upos(rng));
                cfg.m[i][j] = std::pow(10.0, Ulog(rng));
            }
        }
    }
    return cfg;
}

LensConfig mutate_cfg(const LensConfig& base, std::mt19937_64& rng, double step_scale) {
    LensConfig c = base;
    std::normal_distribution<double> N01(0.0, 1.0);
    for (int i = 0; i < c.K; ++i) {
        c.u[i] += step_scale * 0.08 * N01(rng);
        c.u[i] = std::clamp(c.u[i], 0.005, 0.995);
    }
    std::sort(c.u.begin(), c.u.end());
    for (int i = 1; i < c.K; ++i) if (c.u[i] - c.u[i-1] < 0.004) c.u[i] = std::min(0.998, c.u[i-1] + 0.004);
    c.compute_beta();
    for (int i = 0; i < c.K; ++i) {
        for (int j = 0; j < c.g[i]; ++j) {
            if (i == 0 && c.g[0] == 1) continue;
            c.z[i][j] += cd(step_scale * 0.22 * N01(rng), step_scale * 0.22 * N01(rng));
            c.m[i][j] *= std::exp(step_scale * 0.30 * N01(rng));
            c.m[i][j] = std::clamp(c.m[i][j], 1e-4, 1e3);
        }
    }
    return c;
}

void save_best_json(const std::string& path, const LensConfig& cfg, const SearchOutcome& out) {
    std::ofstream f(path);
    f << std::setprecision(17);
    f << "{\n  \"K\": " << cfg.K << ",\n  \"g\": [";
    for (int i = 0; i < cfg.K; ++i) f << cfg.g[i] << (i+1<cfg.K ? ", " : "");
    f << "],\n  \"count\": " << out.count
      << ",\n  \"pos_parity\": " << out.pos_cnt
      << ",\n  \"neg_parity\": " << out.neg_cnt
      << ",\n  \"min_abs_det\": " << out.min_det
      << ",\n  \"u\": [";
    for (int i = 0; i < cfg.K; ++i) f << cfg.u[i] << (i+1<cfg.K ? ", " : "");
    f << "],\n  \"y\": [" << out.best_y.real() << ", " << out.best_y.imag() << "],\n  \"planes\": [\n";
    for (int i = 0; i < cfg.K; ++i) {
        f << "    {\"z\": [";
        for (int j = 0; j < cfg.g[i]; ++j)
            f << "[" << cfg.z[i][j].real() << ", " << cfg.z[i][j].imag() << "]" << (j+1<cfg.g[i] ? ", " : "");
        f << "], \"m\": [";
        for (int j = 0; j < cfg.g[i]; ++j)
            f << cfg.m[i][j] << (j+1<cfg.g[i] ? ", " : "");
        f << "]}" << (i+1<cfg.K ? "," : "") << "\n";
    }
    f << "  ],\n  \"roots\": [\n";
    for (size_t i = 0; i < out.roots.size(); ++i) {
        f << "    {\"x1\": [" << out.roots[i].x1.real() << ", " << out.roots[i].x1.imag()
          << "], \"det\": " << out.roots[i].det << ", \"res\": " << out.roots[i].res << "}"
          << (i+1<out.roots.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
}

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "22";
    double time_limit = (argc >= 3) ? std::stod(argv[2]) : 45.0;
    std::string out_path = (argc >= 4) ? argv[3] : ("best_" + mode + "_v2.json");
    std::string warm_path = (argc >= 5) ? argv[4] : "";

    std::vector<int> g;
    for (char c : mode) g.push_back(c - '0');

    double img_box = (mode == "22") ? 4.5 : ((mode == "1111") ? 6.0 : 5.5);
    double src_box = (mode == "22") ? 2.6 : 3.5;

    std::atomic<int> global_best_cnt{0};
    double global_best_det = 0.0;
    LensConfig global_best_cfg;
    cd global_best_y(0,0);
    std::atomic<long long> total_evals{0};

    if (!warm_path.empty()) {
        LensConfig wcfg; cd wy;
        if (load_warm_json(warm_path, wcfg, wy)) {
            SearchOutcome wres = evaluate_config_v2(wcfg, img_box * 1.4, 260, src_box, 160, true, true, wy, true);
            global_best_cnt.store(wres.count);
            global_best_det = wres.min_det;
            global_best_cfg = wcfg;
            global_best_y = wres.best_y;
            save_best_json(out_path, wcfg, wres);
            std::cout << "[WARM-START " << mode << "] Loaded & verified " << wres.count
                      << " images (pos=" << wres.pos_cnt << ", neg=" << wres.neg_cnt
                      << ", min|det|=" << std::scientific << wres.min_det << ")\n" << std::flush;
        }
    }

    int nthreads = omp_get_max_threads();
    std::cout << "=== Multiplane Lens Optimizer v2 (Adaptive Zoom) | mode=(" << mode
              << ") | threads=" << nthreads << " | time=" << time_limit << "s ===\n" << std::flush;

    auto t_start = std::chrono::steady_clock::now();

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937_64 rng(998244353ULL + 31337ULL * tid + std::hash<std::string>{}(mode));
        LensConfig cur_cfg;
        cd cur_y(0,0);
        int cur_cnt = 0;
        double cur_det = 0.0;
        int stag = 0;

        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (elapsed >= time_limit) break;

            LensConfig cand;
            bool use_hint = false;
            cd hint(0,0);

            if (cur_cnt == 0 || stag > 35) {
                bool from_global = (global_best_cnt.load() > 0 && (tid % 2 == 0 || rng() % 2 == 0));
                if (from_global) {
                    #pragma omp critical
                    { cand = global_best_cfg; hint = global_best_y; }
                    double sc = (tid % 4 == 0) ? 0.04 : ((tid % 4 == 1) ? 0.12 : 0.30);
                    cand = mutate_cfg(cand, rng, sc);
                    use_hint = true;
                } else {
                    cand = make_random_cfg(g, rng, (tid + (int)total_evals.load()) % 3);
                }
                stag = 0;
            } else {
                double sc = (stag < 10) ? 0.12 : ((stag < 22) ? 0.035 : 0.008);
                cand = mutate_cfg(cur_cfg, rng, sc);
                hint = cur_y;
                use_hint = true;
            }

            SearchOutcome res = evaluate_config_v2(cand, img_box, 125, src_box, 90, true, false, hint, use_hint);
            total_evals.fetch_add(1, std::memory_order_relaxed);

            if (res.count >= std::max(cur_cnt, global_best_cnt.load() - 2)) {
                SearchOutcome deep = evaluate_config_v2(cand, img_box * 1.35, 220, src_box, 140, true, true, res.best_y, true);
                if (deep.count > res.count || (deep.count == res.count && deep.min_det > res.min_det)) res = deep;
            }

            if (res.count > cur_cnt || (res.count == cur_cnt && res.min_det > cur_det)) {
                cur_cfg = cand; cur_cnt = res.count; cur_det = res.min_det; cur_y = res.best_y; stag = 0;
            } else {
                stag++;
            }

            if (res.count > global_best_cnt.load() ||
                (res.count == global_best_cnt.load() && res.min_det > global_best_det * 1.25)) {
                #pragma omp critical
                {
                    if (res.count > global_best_cnt.load() ||
                        (res.count == global_best_cnt.load() && res.min_det > global_best_det * 1.25)) {
                        SearchOutcome ultra = evaluate_config_v2(cand, img_box * 1.5, 300, src_box, 180, true, true, res.best_y, true);
                        if (ultra.count >= res.count) res = ultra;
                        if (res.count > global_best_cnt.load() ||
                            (res.count == global_best_cnt.load() && res.min_det > global_best_det)) {
                            global_best_cnt.store(res.count);
                            global_best_det = res.min_det;
                            global_best_cfg = cand;
                            global_best_y = res.best_y;
                            save_best_json(out_path, cand, res);
                            std::cout << std::fixed << std::setprecision(2)
                                      << "[" << elapsed << "s | evals=" << total_evals.load()
                                      << "] new best (" << mode << "): " << res.count
                                      << " isolated images (pos=" << res.pos_cnt
                                      << ", neg=" << res.neg_cnt
                                      << ", min|det|=" << std::scientific << res.min_det << ")\n" << std::flush;
                        }
                    }
                }
            }
        }
    }

    std::cout << "DONE v2 (" << mode << "): total_evals=" << total_evals.load()
              << ", BEST=" << global_best_cnt.load() << " images saved to " << out_path << "\n";
    return 0;
}
