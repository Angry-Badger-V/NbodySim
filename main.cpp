#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

#include "IO.h"
#include "NBodySimulation.h"

#include <immintrin.h>

#ifdef _OPENMP
  #include <omp.h>
#else
  // fallback
  inline int omp_get_max_threads() { return 1; }
  inline int omp_get_thread_num()  { return 0; }
#endif


static void computeForces(
    const NBodySimulation& nbs,
    std::vector<double>& forceX,
    std::vector<double>& forceY,
    std::vector<double>& forceZ,
    double G,
    double eps2
) {
    const int N = static_cast<int>(nbs.mass.size());
    forceX.assign(N, 0.0);
    forceY.assign(N, 0.0);
    forceZ.assign(N, 0.0);
    if (N == 0) return;

    const __m256d vEps2 = _mm256_set1_pd(eps2);
    const __m256d vG    = _mm256_set1_pd(G);
    const __m256d vOne  = _mm256_set1_pd(1.0);

    // per thread force buffers
    const int T = omp_get_max_threads();
    std::vector<double> fx_all(static_cast<size_t>(T) * N, 0.0);
    std::vector<double> fy_all(static_cast<size_t>(T) * N, 0.0);
    std::vector<double> fz_all(static_cast<size_t>(T) * N, 0.0);

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        double* __restrict fx = fx_all.data() + static_cast<size_t>(tid) * N;
        double* __restrict fy = fy_all.data() + static_cast<size_t>(tid) * N;
        double* __restrict fz = fz_all.data() + static_cast<size_t>(tid) * N;

        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            // broadcast i
            const __m256d vXi    = _mm256_set1_pd(nbs.x[i]);
            const __m256d vYi    = _mm256_set1_pd(nbs.y[i]);
            const __m256d vZi    = _mm256_set1_pd(nbs.z[i]);
            const __m256d vMassI = _mm256_set1_pd(nbs.mass[i]);

            __m256d vFxi_acc = _mm256_setzero_pd();
            __m256d vFyi_acc = _mm256_setzero_pd();
            __m256d vFzi_acc = _mm256_setzero_pd();

            int j = i + 1;

            // vectorised inner loop, 4-at-a-time
            for (; j <= N - 4; j += 4) {
                const __m256d vXj    = _mm256_loadu_pd(&nbs.x[j]);
                const __m256d vYj    = _mm256_loadu_pd(&nbs.y[j]);
                const __m256d vZj    = _mm256_loadu_pd(&nbs.z[j]);
                const __m256d vMassJ = _mm256_loadu_pd(&nbs.mass[j]);

                const __m256d vDx = _mm256_sub_pd(vXj, vXi);
                const __m256d vDy = _mm256_sub_pd(vYj, vYi);
                const __m256d vDz = _mm256_sub_pd(vZj, vZi);

                __m256d vR2 = _mm256_mul_pd(vDx, vDx);
                vR2 = _mm256_fmadd_pd(vDy, vDy, vR2);
                vR2 = _mm256_fmadd_pd(vDz, vDz, vR2);
                vR2 = _mm256_add_pd(vR2, vEps2);

                const __m256d vSqrtR2 = _mm256_sqrt_pd(vR2);
                const __m256d vInvr   = _mm256_div_pd(vOne, vSqrtR2);

                __m256d vInvr3 = _mm256_mul_pd(vInvr, vInvr);
                vInvr3 = _mm256_mul_pd(vInvr3, vInvr);

                __m256d vS = _mm256_mul_pd(vG, vMassI);
                vS = _mm256_mul_pd(vS, vMassJ);
                vS = _mm256_mul_pd(vS, vInvr3);

                const __m256d vFx = _mm256_mul_pd(vS, vDx);
                const __m256d vFy = _mm256_mul_pd(vS, vDy);
                const __m256d vFz = _mm256_mul_pd(vS, vDz);

                // accumulate force on i (thread local)
                vFxi_acc = _mm256_add_pd(vFxi_acc, vFx);
                vFyi_acc = _mm256_add_pd(vFyi_acc, vFy);
                vFzi_acc = _mm256_add_pd(vFzi_acc, vFz);

                // thread-local update for j..j+3
                __m256d vFxj_acc = _mm256_loadu_pd(&fx[j]);
                __m256d vFyj_acc = _mm256_loadu_pd(&fy[j]);
                __m256d vFzj_acc = _mm256_loadu_pd(&fz[j]);

                vFxj_acc = _mm256_sub_pd(vFxj_acc, vFx);
                vFyj_acc = _mm256_sub_pd(vFyj_acc, vFy);
                vFzj_acc = _mm256_sub_pd(vFzj_acc, vFz);

                _mm256_storeu_pd(&fx[j], vFxj_acc);
                _mm256_storeu_pd(&fy[j], vFyj_acc);
                _mm256_storeu_pd(&fz[j], vFzj_acc);
            }

            // horizontal reduction into fx[i]/fy[i]/fz[i]
            alignas(32) double fxi_arr[4], fyi_arr[4], fzi_arr[4];
            _mm256_storeu_pd(fxi_arr, vFxi_acc);
            _mm256_storeu_pd(fyi_arr, vFyi_acc);
            _mm256_storeu_pd(fzi_arr, vFzi_acc);

            fx[i] += fxi_arr[0] + fxi_arr[1] + fxi_arr[2] + fxi_arr[3];
            fy[i] += fyi_arr[0] + fyi_arr[1] + fyi_arr[2] + fyi_arr[3];
            fz[i] += fzi_arr[0] + fzi_arr[1] + fzi_arr[2] + fzi_arr[3];

            // tail loop
            for (; j < N; ++j) {
                const double dx = nbs.x[j] - nbs.x[i];
                const double dy = nbs.y[j] - nbs.y[i];
                const double dz = nbs.z[j] - nbs.z[i];

                const double r2    = dx * dx + dy * dy + dz * dz + eps2;
                const double invr  = 1.0 / std::sqrt(r2);
                const double invr3 = invr * invr * invr;

                const double s = G * nbs.mass[i] * nbs.mass[j] * invr3;

                const double fxi = s * dx;
                const double fyi = s * dy;
                const double fzi = s * dz;

                fx[i] += fxi;
                fy[i] += fyi;
                fz[i] += fzi;

                fx[j] -= fxi;
                fy[j] -= fyi;
                fz[j] -= fzi;
            }
        }
    } // end parallel

    // reduce per thread arrays into output force vectors
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < N; ++k) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (int t = 0; t < T; ++t) {
            const size_t idx = static_cast<size_t>(t) * N + static_cast<size_t>(k);
            sx += fx_all[idx];
            sy += fy_all[idx];
            sz += fz_all[idx];
        }
        forceX[k] = sx;
        forceY[k] = sy;
        forceZ[k] = sz;
    }
}


static void forcesToAcceleration(
    const NBodySimulation& nbs,
    const std::vector<double>& forceX,
    const std::vector<double>& forceY,
    const std::vector<double>& forceZ,
    std::vector<double>& accelX,
    std::vector<double>& accelY,
    std::vector<double>& accelZ
) {
    const int N = static_cast<int>(nbs.mass.size());
    accelX.resize(N);
    accelY.resize(N);
    accelZ.resize(N);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        accelX[i] = forceX[i] / nbs.mass[i];
        accelY[i] = forceY[i] / nbs.mass[i];
        accelZ[i] = forceZ[i] / nbs.mass[i];
    }
}


static bool handleCollisions(NBodySimulation& nbs, int N0) {
    const double C = 1e-2 / static_cast<double>(N0);

    bool anyMerged = false;
    bool mergedThisPass = true;

    while (mergedThisPass) {
        mergedThisPass = false;

        int N = static_cast<int>(nbs.mass.size());
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                const double dx = nbs.x[j] - nbs.x[i];
                const double dy = nbs.y[j] - nbs.y[i];
                const double dz = nbs.z[j] - nbs.z[i];
                const double dist2 = dx * dx + dy * dy + dz * dz;

                const double mi = nbs.mass[i];
                const double mj = nbs.mass[j];
                const double thresh = C * (mi + mj);

                if (dist2 <= thresh * thresh) {
                    const double m = mi + mj;

                    nbs.x[i] = (mi * nbs.x[i] + mj * nbs.x[j]) / m;
                    nbs.y[i] = (mi * nbs.y[i] + mj * nbs.y[j]) / m;
                    nbs.z[i] = (mi * nbs.z[i] + mj * nbs.z[j]) / m;

                    nbs.vx[i] = (mi * nbs.vx[i] + mj * nbs.vx[j]) / m;
                    nbs.vy[i] = (mi * nbs.vy[i] + mj * nbs.vy[j]) / m;
                    nbs.vz[i] = (mi * nbs.vz[i] + mj * nbs.vz[j]) / m;

                    nbs.mass[i] = m;

                    const int last = N - 1;
                    if (j != last) {
                        nbs.x[j] = nbs.x[last];
                        nbs.y[j] = nbs.y[last];
                        nbs.z[j] = nbs.z[last];

                        nbs.vx[j] = nbs.vx[last];
                        nbs.vy[j] = nbs.vy[last];
                        nbs.vz[j] = nbs.vz[last];

                        nbs.mass[j] = nbs.mass[last];
                    }

                    nbs.x.pop_back();
                    nbs.y.pop_back();
                    nbs.z.pop_back();
                    nbs.vx.pop_back();
                    nbs.vy.pop_back();
                    nbs.vz.pop_back();
                    nbs.mass.pop_back();

                    anyMerged = true;
                    mergedThisPass = true;
                    break;
                }
            }

            if (mergedThisPass) break;
        }
    }

    return anyMerged;
}


static void computeAccelerationFromState(
    const NBodySimulation& state,
    double G,
    double eps2,
    std::vector<double>& ax,
    std::vector<double>& ay,
    std::vector<double>& az
) {
    std::vector<double> fx, fy, fz;
    computeForces(state, fx, fy, fz, G, eps2);
    forcesToAcceleration(state, fx, fy, fz, ax, ay, az);
}


int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " input_file.txt\n";
        return 1;
    }

    std::filesystem::create_directories("paraview-output");

    NBodySimulation nbs(argv[1]);

    // Write initial snapshot
    openPVDFile();
    int snapshotCounter = 0;
    writeVTKSnapshot(nbs, snapshotCounter);
    addSnapshotToPVD(snapshotCounter);

    const double G = 1.0;
    const double eps2 = 1e-12;

    const int N0 = static_cast<int>(nbs.mass.size());
    double t = 0.0;
    double nextPlotTime = nbs.tPlotDelta;

    while (t < nbs.tFinal) {
        const double dt = nbs.dt;
        const int N = static_cast<int>(nbs.mass.size());
        if (N == 0) break;

        std::vector<double> ax1, ay1, az1;
        std::vector<double> ax2, ay2, az2;
        std::vector<double> ax3, ay3, az3;
        std::vector<double> ax4, ay4, az4;

        // stage 1
        computeAccelerationFromState(nbs, G, eps2, ax1, ay1, az1);

        NBodySimulation s2 = nbs;
        NBodySimulation s3 = nbs;
        NBodySimulation s4 = nbs;

        // stage 2
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            s2.x[i] = nbs.x[i] + 0.5 * dt * nbs.vx[i];
            s2.y[i] = nbs.y[i] + 0.5 * dt * nbs.vy[i];
            s2.z[i] = nbs.z[i] + 0.5 * dt * nbs.vz[i];

            s2.vx[i] = nbs.vx[i] + 0.5 * dt * ax1[i];
            s2.vy[i] = nbs.vy[i] + 0.5 * dt * ay1[i];
            s2.vz[i] = nbs.vz[i] + 0.5 * dt * az1[i];
        }

        computeAccelerationFromState(s2, G, eps2, ax2, ay2, az2);

        // stage 3
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            s3.x[i] = nbs.x[i] + 0.5 * dt * s2.vx[i];
            s3.y[i] = nbs.y[i] + 0.5 * dt * s2.vy[i];
            s3.z[i] = nbs.z[i] + 0.5 * dt * s2.vz[i];

            s3.vx[i] = nbs.vx[i] + 0.5 * dt * ax2[i];
            s3.vy[i] = nbs.vy[i] + 0.5 * dt * ay2[i];
            s3.vz[i] = nbs.vz[i] + 0.5 * dt * az2[i];
        }

        computeAccelerationFromState(s3, G, eps2, ax3, ay3, az3);

        // stage 4
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            s4.x[i] = nbs.x[i] + dt * s3.vx[i];
            s4.y[i] = nbs.y[i] + dt * s3.vy[i];
            s4.z[i] = nbs.z[i] + dt * s3.vz[i];

            s4.vx[i] = nbs.vx[i] + dt * ax3[i];
            s4.vy[i] = nbs.vy[i] + dt * ay3[i];
            s4.vz[i] = nbs.vz[i] + dt * az3[i];
        }

        computeAccelerationFromState(s4, G, eps2, ax4, ay4, az4);

        // combine rk4
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            nbs.x[i] += (dt / 6.0) * (nbs.vx[i] + 2 * s2.vx[i] + 2 * s3.vx[i] + s4.vx[i]);
            nbs.y[i] += (dt / 6.0) * (nbs.vy[i] + 2 * s2.vy[i] + 2 * s3.vy[i] + s4.vy[i]);
            nbs.z[i] += (dt / 6.0) * (nbs.vz[i] + 2 * s2.vz[i] + 2 * s3.vz[i] + s4.vz[i]);

            nbs.vx[i] += (dt / 6.0) * (ax1[i] + 2 * ax2[i] + 2 * ax3[i] + ax4[i]);
            nbs.vy[i] += (dt / 6.0) * (ay1[i] + 2 * ay2[i] + 2 * ay3[i] + ay4[i]);
            nbs.vz[i] += (dt / 6.0) * (az1[i] + 2 * az2[i] + 2 * az3[i] + az4[i]);
        }

        // collision handling serial
        handleCollisions(nbs, N0);

        t += dt;

        if (t >= nextPlotTime) {
		   snapshotCounter++;
		   writeVTKSnapshot(nbs, snapshotCounter);
		   addSnapshotToPVD(snapshotCounter);
		   nextPlotTime += nbs.tPlotDelta;
		   std::cout << "Plot next snapshot"
			   << ",\t t="         << t
			   << ",\t dt="        << dt
			   << ",\t N="         << nbs.mass.size()
			   << std::endl;
        }
    }

    closePVDFile();
    std::cout << "Simulation completed.\n";

    return 0;
}

