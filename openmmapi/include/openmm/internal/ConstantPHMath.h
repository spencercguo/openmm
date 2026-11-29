#ifndef OPENMM_CONSTANTPHMATH_H_
#define OPENMM_CONSTANTPHMATH_H_

/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2026 Stanford University and the Authors.           *
 * Authors:                                                                   *
 * Contributors:                                                              *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included in *
 * all copies or substantial portions of the Software.                        *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS, CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,    *
 * DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR      *
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE  *
 * USE OR OTHER DEALINGS IN THE SOFTWARE.                                     *
 * -------------------------------------------------------------------------- */

#include "openmm/ConstantPHForce.h"
#include "openmm/internal/windowsExport.h"
#include <array>
#include <random>
#include <vector>

namespace OpenMM {

/**
 * Boltzmann constant in OpenMM units: kJ / (mol * K), CODATA 2018.
 */
constexpr double CPH_BOLTZ = 8.31446261815324e-3;

/**
 * State and parameters for a single lambda coordinate in ConstantPHForce.
 */
struct OPENMM_EXPORT ConstantPHCoordinateState {
    int siteIndex = 0;
    int stateIndexInSite = 0;
    int groupTypeIndex = 0;
    int numStatesInSite = 1;
    int firstCoordOfSite = 0;
    double barrier = 5.0;
    double refPka = 0.0;
    bool isBuffer = false;
    int bufferMultiplier = 1;
    int chargeConstraintGroup = 0;
    std::array<double, 10> dwpParams{};
    std::vector<double> dvdlCoeffs;
    int maxPolyDegree = 0;
    std::vector<int> atomIndices;
    std::vector<double> chargeA;
    std::vector<double> chargeB;
    std::vector<double> chargeDiff;
    double lambda = 0.0;
    double velocity = 0.0;
    double oldLambda = 0.0;
    double dvdlElec = 0.0;
    double dvdlMM = 0.0;
    double dvdlPH = 0.0;
    double dvdlDwp = 0.0;
    double dvdlTotal = 0.0;
    double energyMM = 0.0;
    double energyPH = 0.0;
    double energyDwp = 0.0;
};

/**
 * Complete host-side state for all lambda coordinates, constraints, and RNG
 * in a ConstantPHForce Context.
 */
struct OPENMM_EXPORT ConstantPHSystemState {
    struct Scaled14Exception {
        int particle1 = -1;
        int particle2 = -1;
        double coulomb14Scale = 0.0;
    };

    int numParticles = 0;
    bool useMultiStateConstraints = true;
    bool useChargeConstraints = true;
    std::vector<ConstantPHCoordinateState> coords;
    std::vector<int> titratableAtoms;
    std::vector<int> particleToTitratableIndex;
    std::vector<Scaled14Exception> scaled14Exceptions;
    int numMultiStateConstraints = 0;
    int numChargeConstraints = 0;
    int numConstraints = 0;
    std::vector<double> C;
    std::vector<double> C0;
    std::vector<double> A_inv;
    std::mt19937_64 rng;
};

namespace ConstantPHMath {

/**
 * Compute the 10 double-well + erf wall parameters [s, f, e1, e10, st, m, a, b, k, d]
 * for a given barrier height (in kJ/mol), matching gromacs-constantph init_lambda_dwp.
 */
OPENMM_EXPORT std::array<double, 10> initLambdaDwp(double barrier);

/**
 * Evaluate the double-well + erf wall potential V_dwp(x) in kJ/mol.
 */
OPENMM_EXPORT double dwpPotential(double x, const std::array<double, 10>& dwp);

/**
 * Evaluate the derivative dV_dwp/dx in kJ/mol.
 */
OPENMM_EXPORT double dwpDvdl(double x, const std::array<double, 10>& dwp);

/**
 * Evaluate the pH chemical potential V_pH(x) in kJ/mol.
 */
OPENMM_EXPORT double pHPotential(double x, double pH, double refPka, double temperature,
                                 const std::array<double, 10>& dwp);

/**
 * Evaluate the derivative dV_pH/dx in kJ/mol.
 */
OPENMM_EXPORT double pHDvdl(double x, double pH, double refPka, double temperature,
                            const std::array<double, 10>& dwp);

/**
 * Generate all homogeneous polynomial monomials of total degree pow in numVars variables,
 * ordered identically to gromacs-constantph calcPowerComponents.
 */
OPENMM_EXPORT std::vector<double> calcPowerComponents(const double* lambdas, int numVars, int pow);

/**
 * Generate integrated polynomial monomials of total degree pow in numVars variables
 * with respect to variable intLambda (or minus the sum over 0..numVars-1 if intLambda == numVars),
 * matching gromacs-constantph calcIntPowerComponents.
 */
OPENMM_EXPORT std::vector<double> calcIntPowerComponents(const double* lambdas, int numVars, int pow, int intLambda);

/**
 * Evaluate 1D calibration dV_MM/dlambda = -sum_j c_j * x^(N-1-j).
 */
OPENMM_EXPORT double eval1DPolynomial(double x, const std::vector<double>& coeffs);

/**
 * Evaluate 1D calibration potential V_MM(x) = -sum_j c_j * x^(N-j) / (N-j).
 */
OPENMM_EXPORT double eval1DIntPolynomial(double x, const std::vector<double>& coeffs);

/**
 * Evaluate multisite calibration dV_MM/dlambda_k using the first K-1 coordinates.
 */
OPENMM_EXPORT double evalMultisitePolynomial(const std::vector<double>& lambdas,
                                             const std::vector<double>& coeffs,
                                             int maxPolyDegree);

/**
 * Evaluate multisite calibration potential V_MM contribution for coordinate intLambda.
 */
OPENMM_EXPORT double evalMultisiteIntPolynomial(const std::vector<double>& lambdas,
                                                const std::vector<double>& coeffs,
                                                int intLambda,
                                                int maxPolyDegree);

/**
 * Determine the maximum polynomial degree from the number of independent variables
 * (K - 1) and the length of dvdlCoefficients.  Returns -1 if coeffs is empty,
 * or throws OpenMMException if the length does not match a valid total degree.
 */
OPENMM_EXPORT int computeMultisiteMaxPolyDegree(int numVariables, int numCoeffs);

/**
 * Initialize a ConstantPHSystemState from a ConstantPHForce and particle count,
 * including DWP fitting, constraint matrix construction, Gram matrix inversion,
 * initial velocities, and titratable atom lookup tables.
 */
OPENMM_EXPORT void initializeSystemState(const ConstantPHForce& force, int numParticles,
                                         ConstantPHSystemState& state);

/**
 * Scatter interpolated partial charges q_a(lambda) into the full-system charges vector
 * for all titratable and buffer atoms (leaving non-titratable entries unmodified).
 */
OPENMM_EXPORT void computeAtomCharges(const ConstantPHSystemState& state,
                                      std::vector<double>& charges);

/**
 * Compute per-coordinate dV/dlambda components and lambda-space energies from
 * per-atom electrostatic potentials dV_elec/dq_i.
 */
OPENMM_EXPORT void evaluateLambdaForcesAndEnergies(ConstantPHSystemState& state,
                                                   const std::vector<double>& atomElectrostaticPotentials,
                                                   double pH, double temperature, bool calibrationMode,
                                                   double& totalEnergyMM, double& totalEnergyPH,
                                                   double& totalEnergyDwp);

/**
 * Advance lambda coordinates and velocities by one time step dt (in ps) using
 * leap-frog integration, collective Bussi V-rescale thermostatting, linear
 * constraint projection, and optional bounds checking.
 */
OPENMM_EXPORT void stepLambdaDynamics(ConstantPHSystemState& state, double dt, double lambdaMass,
                                      double thermostatTau, double temperature,
                                      bool calibrationMode, bool checkBounds);

} // namespace ConstantPHMath
} // namespace OpenMM

#endif /*OPENMM_CONSTANTPHMATH_H_*/
