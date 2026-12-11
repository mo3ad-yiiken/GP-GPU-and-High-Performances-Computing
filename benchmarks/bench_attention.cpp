// -----------------------------------------------------------------------------
// * Name:       bench_attention.cpp
// * Purpose:    Étape 6 — mesure toutes les implémentations de l'attention (CPU et GPU)
// * Status:     FONCTIONNEL (le harnais). Les squelettes sont détectés et ignorés : aucune
//               mesure n'est inventée.
// -----------------------------------------------------------------------------
//
//   ./bench_attention --list                          état de chaque implémentation
//   ./bench_attention --predict -n 1024,4096 -d 64    trafic mémoire et temps minimal (Predict)
//   ./bench_attention -k all -n 256,512,1024 -d 64    tableau lisible
//   ./bench_attention -k cuda_v3_shared_tiled -n 1024 -b 8,16,32 -t 128,256 --csv
//   ./bench_attention --header                        ligne de commentaire + en-tête CSV
//   ./bench_attention -k all -n 128,256 -o results/team42.csv
//
// Mesure : docs/05_benchmark_protocol.md. Colonnes du CSV (même esprit que matrix_add du TP) :
//   kernel,backend,step,n,d,block,threads,warmup,reps,status,ms_total,ms_mean,ms_std,ms_min,
//   ms_kernel,ms_alloc,ms_h2d,ms_d2h,gflops,gflops_kernel,pct_peak_gflops,speedup,check,
//   max_abs_err,max_rel_err
// `check` vaut PASSED / FAILED (comparaison à l'oracle) ou UNCHECKED (n trop grand ou --no-check).
// Code de sortie : 1 si au moins une mesure est FAILED (comme matrix_add).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "args.hxx"
#include "attention/common.h"
#include "attention/cuda_attention.h"
#include "attention/matrix.h"
#include "attention/reference.h"
#include "attention/registry.h"
#include "attention/timer.h"
#include "attention/verify.h"

using namespace attn;

namespace {

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(item);
    return out;
}
std::vector<int> split_int(const std::string& s) {
    std::vector<int> v;
    for (const std::string& t : split(s)) v.push_back(std::atoi(t.c_str()));
    return v;
}

struct Stat { double median = 0, mean = 0, stddev = 0, min = 0; };
Stat stats(std::vector<double> v) {
    Stat s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.min = v.front();
    s.median = (v.size() % 2) ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    double sum = 0;
    for (double x : v) sum += x;
    s.mean = sum / v.size();
    double sq = 0;
    for (double x : v) sq += (x - s.mean) * (x - s.mean);
    s.stddev = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;
    return s;
}

const char* kCsvHeader =
    "kernel,backend,step,n,d,block,threads,warmup,reps,status,"
    "ms_total,ms_mean,ms_std,ms_min,ms_kernel,ms_alloc,ms_h2d,ms_d2h,"
    "gflops,gflops_kernel,pct_peak_gflops,speedup,check,max_abs_err,max_rel_err";

std::string fnum(double v) {
    if (!std::isfinite(v)) return "";
    char b[64];
    std::snprintf(b, sizeof(b), "%.6g", v);
    return b;
}

// Ligne de commentaire lue par scripts/plot.py : « # gpu=...,peak_gflops=...,bandwidth_gbs=... »
std::string comment_line(const CudaDeviceInfo* dev) {
    char b[256];
    if (dev)
        std::snprintf(b, sizeof(b), "# gpu=%s,peak_gflops=%.0f,bandwidth_gbs=%.0f", dev->name.c_str(),
                      dev->peak_gflops, dev->bandwidth_gbs);
    else
        std::snprintf(b, sizeof(b), "# gpu=none");
    return b;
}

// Trafic mémoire global minimal (en floats) — modèle de docs/05_benchmark_protocol.md §5.7
//   3 kernels : Q,K lus (2ND), S écrite (N²) ; softmax naïf : 3 lectures + 2 écritures (5N²) ;
//               S lue (N²), V lue (ND), O écrite (ND)            → 4ND + 7N²
//   fusionné  : Q,K,V lus, O écrite, S jamais matérialisée        → 4ND
void print_predict(const std::vector<int>& seqs, int D, const CudaDeviceInfo* dev) {
    std::printf("Modèle de trafic mémoire (FP32, chaque tableau compté une fois ; hors relectures de tuiles)\n");
    if (dev) std::printf("GPU %s : pic %.0f GFLOP/s, bande passante %.0f GB/s\n", dev->name.c_str(), dev->peak_gflops, dev->bandwidth_gbs);
    else std::printf("Pas de GPU : seuls les octets sont affichés.\n");
    std::printf("\n%8s %5s %12s %14s %14s %12s %12s\n", "N", "D", "GFLOP", "3-kernel (MiB)", "fusionné (MiB)", "t_min 3k(ms)", "t_min fus(ms)");
    for (int N : seqs) {
        AttentionDims d; d.seq_len = N; d.head_dim = D;
        const double f3 = 4.0 * N * D + 7.0 * N * (double)N, ff = 4.0 * N * D;
        const double mb3 = f3 * 4 / 1048576.0, mbf = ff * 4 / 1048576.0;
        std::printf("%8d %5d %12.3f %14.1f %14.2f", N, D, d.flops() * 1e-9, mb3, mbf);
        if (dev && dev->bandwidth_gbs > 0)
            std::printf(" %12.4f %12.4f", f3 * 4 / (dev->bandwidth_gbs * 1e6), ff * 4 / (dev->bandwidth_gbs * 1e6));
        std::printf("\n");
    }
    if (dev && dev->peak_gflops > 0)
        std::printf("\nTemps minimal de CALCUL au pic FP32 (GFLOP / pic) : voir colonne GFLOP ÷ %.0f GFLOP/s.\n", dev->peak_gflops);
}

}  // namespace

int main(int argc, char** argv) {
    args::ArgumentParser parser("Benchmark de l'attention Transformer (CPU / CUDA), étape 6");
    args::HelpFlag help(parser, "help", "Affiche cette aide", {'h', "help"});
    args::ValueFlag<std::string> kernels(parser, "K", "Implémentations (liste séparée par des virgules, ou all)", {'k', "kernel"}, "all");
    args::ValueFlag<std::string> sizes(parser, "N", "Longueurs de séquence N (liste)", {'n', "size"}, "128,256,512,1024");
    args::ValueFlag<int> dim(parser, "D", "Dimension de tête D", {'d', "dim"}, 64);
    args::ValueFlag<std::string> blocks(parser, "B", "Tailles de tuile 8,16,32 (versions concernées)", {'b', "block"}, "16");
    args::ValueFlag<std::string> threads(parser, "T", "Threads par bloc pour les kernels 1D (versions concernées)", {'t', "threads"}, "256");
    args::ValueFlag<int> reps(parser, "R", "Répétitions GPU mesurées", {'r', "reps"}, 20);
    args::ValueFlag<int> warmup(parser, "W", "Itérations GPU de warm-up", {'w', "warmup"}, 5);
    args::ValueFlag<int> cpu_reps(parser, "R", "Répétitions CPU mesurées", {"cpu-reps"}, 3);
    args::ValueFlag<int> cpu_warmup(parser, "W", "Itérations CPU de warm-up", {"cpu-warmup"}, 1);
    args::ValueFlag<unsigned> seed(parser, "S", "Graine du générateur aléatoire", {"seed"}, 1234u);
    args::Flag no_check(parser, "no-check", "Ne compare pas à l'oracle", {"no-check"});
    args::ValueFlag<int> check_max_n(parser, "N", "N maximal vérifié (oracle en O(N²D) double précision)", {"check-max-n"}, 2048);
    args::ValueFlag<std::string> output(parser, "FILE", "Écrit aussi un fichier CSV (avec en-tête)", {'o', "output"});
    args::Flag csv(parser, "csv", "Lignes CSV seules sur stdout (sans en-tête)", {"csv"});
    args::Flag header(parser, "header", "Affiche la ligne « # gpu=... » et l'en-tête CSV, puis quitte", {"header"});
    args::Flag list(parser, "list", "Liste les implémentations et leur état", {"list"});
    args::Flag predict(parser, "predict", "Affiche trafic mémoire et temps minimaux théoriques", {"predict"});
    try {
        parser.ParseCLI(argc, argv);
    } catch (const args::Help&) {
        std::cout << parser;
        return EXIT_SUCCESS;
    } catch (const args::Error& e) {
        std::cerr << e.what() << "\n" << parser;
        return EXIT_FAILURE;
    }

    const std::vector<int> seqs = split_int(args::get(sizes));
    const int D = args::get(dim);
    if (seqs.empty() || D <= 0 || args::get(reps) <= 0 || args::get(cpu_reps) <= 0) {
        std::cerr << "Paramètres invalides (n, d, r > 0).\n" << parser;
        return EXIT_FAILURE;
    }

    CudaDeviceInfo dev_info;
    const bool have_gpu = cuda_query_device(0, &dev_info) == Status::Ok;
    const CudaDeviceInfo* dev = have_gpu ? &dev_info : nullptr;

    if (header) {
        std::printf("%s\n%s\n", comment_line(dev).c_str(), kCsvHeader);
        return EXIT_SUCCESS;
    }
    if (predict) {
        print_predict(seqs, D, dev);
        return EXIT_SUCCESS;
    }

    // État de chaque implémentation (détecté en l'exécutant sur un mini-problème)
    std::map<std::string, ImplState> state;
    for (const ImplInfo& i : all_implementations()) state[i.name] = probe_implementation(i);

    if (list) {
        if (have_gpu) std::printf("GPU : %s (sm_%d%d), pic %.0f GFLOP/s, %.0f GB/s\n", dev_info.name.c_str(),
                                  dev_info.sm_major, dev_info.sm_minor, dev_info.peak_gflops, dev_info.bandwidth_gbs);
        else std::printf("GPU : aucun (CUDA compilé : %s)\n", cuda_is_compiled() ? "oui" : "non");
        std::printf("%-27s %-5s %-5s %-13s %s\n", "implémentation", "étape", "tile", "état", "description");
        for (const ImplInfo& i : all_implementations())
            std::printf("%-27s %-5d %-5s %-13s %s\n", i.name, i.step, i.uses_tile ? "oui" : "-",
                        to_string(state[i.name]), i.description);
        return EXIT_SUCCESS;
    }

    std::vector<const ImplInfo*> selected;
    const std::vector<std::string> wanted = split(args::get(kernels));
    for (const std::string& n : wanted)
        if (n != "all" && !find_implementation(n)) std::fprintf(stderr, "[erreur] implémentation inconnue : %s\n", n.c_str());
    for (const ImplInfo& i : all_implementations()) {
        bool want = false;
        for (const std::string& n : wanted) if (n == "all" || n == i.name) want = true;
        if (!want) continue;
        if (state[i.name] != ImplState::Ready) {
            std::fprintf(stderr, "[ignoré] %-27s état = %s\n", i.name, to_string(state[i.name]));
            continue;
        }
        selected.push_back(&i);
    }
    if (selected.empty()) {
        std::fprintf(stderr, "Aucune implémentation exécutable sélectionnée (voir --list).\n");
        return 3;
    }

    std::ofstream out;
    if (output) {
        out.open(args::get(output));
        if (!out) { std::fprintf(stderr, "impossible d'écrire %s\n", args::get(output).c_str()); return 4; }
        out << comment_line(dev) << "\n" << kCsvHeader << "\n";
    }
    if (!csv) {
        if (have_gpu) std::printf("GPU %s, pic %.0f GFLOP/s, bande passante %.0f GB/s\n\n", dev_info.name.c_str(), dev_info.peak_gflops, dev_info.bandwidth_gbs);
        std::printf("%-26s %6s %4s %4s %10s %10s %9s %7s %8s %s\n", "kernel", "n", "blk", "thr", "ms_total",
                    "ms_kernel", "GFLOP/s", "speedup", "check", "status");
    }

    const Tolerance tol = Tolerance::from_env();
    const std::vector<int> tile_list = split_int(args::get(blocks)), thread_list = split_int(args::get(threads));
    std::map<std::pair<int, int>, double> cpu_baseline;  // (N, D) -> médiane de cpu_seq
    int failed = 0;

    for (int N : seqs) {
        AttentionDims dims; dims.seq_len = N; dims.head_dim = D;
        Matrix Q(N, D), K(N, D), V(N, D), O(N, D), R;
        Q.fill_random(args::get(seed)); K.fill_random(args::get(seed) + 1); V.fill_random(args::get(seed) + 2);

        const bool do_check = !no_check && N <= args::get(check_max_n);
        if (do_check) {
            R = Matrix(N, D);
            reference_attention(Q.data(), K.data(), V.data(), R.data(), dims);
        }

        for (const ImplInfo* impl : selected) {
            const bool cpu = impl->backend == Backend::CPU;
            const std::vector<int> tiles = impl->uses_tile ? tile_list : std::vector<int>{0};
            const std::vector<int> thrs = impl->uses_threads ? thread_list : std::vector<int>{0};
            for (int tile : tiles) for (int th : thrs) {
                LaunchConfig cfg;
                if (tile) cfg.tile = tile;
                if (th) cfg.threads = th;
                const int warm = cpu ? args::get(cpu_warmup) : args::get(warmup);
                const int nrep = cpu ? args::get(cpu_reps) : args::get(reps);

                Status st = Status::Ok;
                for (int w = 0; w < warm && st == Status::Ok; ++w)
                    st = impl->fn(Q.data(), K.data(), V.data(), O.data(), dims, cfg, nullptr);

                std::vector<double> tot, ker, alloc, h2d, d2h;
                for (int r = 0; r < nrep && st == Status::Ok; ++r) {
                    Timings t;
                    WallTimer wall;
                    st = impl->fn(Q.data(), K.data(), V.data(), O.data(), dims, cfg, &t);
                    const double wall_ms = wall.elapsed_ms();
                    tot.push_back(wall_ms);
                    ker.push_back(t.kernel_ms > 0 ? t.kernel_ms : wall_ms);
                    alloc.push_back(t.alloc_ms); h2d.push_back(t.h2d_ms); d2h.push_back(t.d2h_ms);
                }

                std::string check = "UNCHECKED";
                double max_abs = NAN, max_rel = NAN;
                if (st == Status::Ok && do_check) {
                    CompareResult c = compare_arrays(O.data(), R.data(), O.size(), tol);
                    check = c.ok ? "PASSED" : "FAILED";
                    max_abs = c.max_abs_err; max_rel = c.max_rel_err;
                    if (!c.ok) std::fprintf(stderr, "[FAILED] %s n=%d : %s\n", impl->name, N, c.summary().c_str());
                }
                if (st != Status::Ok) check = "FAILED";
                if (check == "FAILED") ++failed;

                Stat T = stats(tot), Kn = stats(ker);
                double speedup = NAN;
                if (st == Status::Ok) {
                    if (std::strcmp(impl->name, "cpu_seq") == 0) cpu_baseline[{N, D}] = T.median;
                    auto it = cpu_baseline.find({N, D});
                    if (it != cpu_baseline.end() && T.median > 0) speedup = it->second / T.median;
                }
                const bool ok = st == Status::Ok;
                const double gf = (ok && T.median > 0) ? dims.flops() / (T.median * 1e6) : NAN;
                const double gfk = (ok && Kn.median > 0) ? dims.flops() / (Kn.median * 1e6) : NAN;
                const double pct = (ok && !cpu && dev && dev->peak_gflops > 0) ? 100.0 * gfk / dev->peak_gflops : NAN;

                const std::string status = to_string(st);
                std::ostringstream row;
                row << impl->name << ',' << (cpu ? "cpu" : "cuda") << ',' << impl->step << ',' << N << ',' << D << ','
                    << tile << ',' << th << ',' << warm << ',' << nrep << ',' << status << ','
                    << fnum(T.median) << ',' << fnum(T.mean) << ',' << fnum(T.stddev) << ',' << fnum(T.min) << ','
                    << fnum(Kn.median) << ',' << fnum(stats(alloc).median) << ',' << fnum(stats(h2d).median) << ','
                    << fnum(stats(d2h).median) << ',' << fnum(gf) << ',' << fnum(gfk) << ',' << fnum(pct) << ','
                    << fnum(speedup) << ',' << check << ',' << fnum(max_abs) << ',' << fnum(max_rel);
                if (csv) std::printf("%s\n", row.str().c_str());
                else
                    std::printf("%-26s %6d %4d %4d %10.4f %10.4f %9.2f %7.2f %8s %s\n", impl->name, N, tile, th,
                                T.median, Kn.median, std::isfinite(gf) ? gf : 0.0,
                                std::isfinite(speedup) ? speedup : 0.0, check.c_str(), status.c_str());
                if (out) { out << row.str() << "\n"; out.flush(); }
            }
        }
    }
    if (output && !csv) std::printf("\nCSV écrit : %s\n", args::get(output).c_str());
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
