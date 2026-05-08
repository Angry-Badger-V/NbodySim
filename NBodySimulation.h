#ifndef NBODY_SIMULATION_H
#define NBODY_SIMULATION_H

#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <cstddef>
#include <new>


class NBodySimulation {
public:
    double tPlotDelta;
    double tFinal;
    double dt;

    // structure of arrays
    std::vector<double> x, y, z;
    std::vector<double> vx, vy, vz;
    std::vector<double> mass;

    NBodySimulation()
        : tPlotDelta(0.01), tFinal(1.0), dt(0.001) {

        x = {0.0, 1.0, -1.0};
        y = {0.0, 0.0, 0.0};
        z = {0.0, 0.0, 0.0};

        vx = {1.0, 0.0, 0.0};
        vy = {0.0, 1.0, -1.0};
        vz = {0.0, 0.0, 0.0};

        mass = {1.0, 1.0, 1.0};
    }

    explicit NBodySimulation(const std::string& filename)
        : tPlotDelta(0.0), tFinal(0.0), dt(0.0) {

        std::ifstream infile(filename);
        if (!infile) {
            std::cerr << "Cannot open input file.\n";
            std::exit(1);
        }

        infile >> tPlotDelta >> tFinal >> dt;

        double xi, yi, zi, vxi, vyi, vzi, mi;
        while (infile >> xi >> yi >> zi >> vxi >> vyi >> vzi >> mi) {
            if (mi <= 0.0) {
                std::cerr << "Invalid mass encountered in file.\n";
                std::exit(1);
            }
            x.push_back(xi);  y.push_back(yi);  z.push_back(zi);
            vx.push_back(vxi); vy.push_back(vyi); vz.push_back(vzi);
            mass.push_back(mi);
        }
    }
};

#endif // NBODY_SIMULATION_H


