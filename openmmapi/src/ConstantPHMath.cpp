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

#include "openmm/internal/ConstantPHMath.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/OSRngSeed.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <sstream>

namespace OpenMM {
namespace ConstantPHMath {

namespace {

constexpr double CPH_INV_SQRT_PI = 0.564189583547756286948;

double dwpPotentialRaw(double xx, double s, double f, double st, double m,
                       double a, double b, double k, double d) {
    const double sInvSq = 1.0 / (s * s);
    const double aInvSq = 1.0 / (a * a);
    const double devRight = xx - 1.0 - b;
    const double expRight = std::exp(-0.5 * devRight * devRight * aInvSq);
    const double devLeft = xx + b;
    const double expLeft = std::exp(-0.5 * devLeft * devLeft * aInvSq);
    const double devMid = xx - 0.5;
    const double expMid = std::exp(-0.5 * devMid * devMid * sInvSq);
    const double erfArgRight = st * (xx - 1.0 - m);
    const double erfArgLeft = st * (xx + m);
    return -k * (expRight + expLeft) + d * expMid
           + f * 0.5 * (2.0 + std::erf(erfArgRight) - std::erf(erfArgLeft));
}

int numPolyCoeffsForDegree(int order, int nVariables) {
    if (order == 0)
        return 1;
    if (nVariables == 1)
        return order + 1;
    int nCoefficients = 0;
    for (int i = order; i >= 0; --i)
        nCoefficients += numPolyCoeffsForDegree(order - i, nVariables - 1);
    return nCoefficients;
}

void invertSymmetricPositiveMatrix(int n, const std::vector<double>& A, std::vector<double>& Ainv) {
    if (n == 0) {
        Ainv.clear();
        return;
    }
    std::vector<double> mat = A;
    Ainv.assign(n * n, 0.0);
    for (int i = 0; i < n; ++i)
        Ainv[i * n + i] = 1.0;

    for (int col = 0; col < n; ++col) {
        int pivotRow = col;
        double maxAbs = std::abs(mat[col * n + col]);
        for (int row = col + 1; row < n; ++row) {
            double val = std::abs(mat[row * n + col]);
            if (val > maxAbs) {
                maxAbs = val;
                pivotRow = row;
            }
        }
        if (maxAbs < 1e-12) {
            throw OpenMMException("ConstantPHForce: Constraint matrix is singular (linearly dependent or zero-delta-charge constraints).");
        }
        if (pivotRow != col) {
            for (int j = 0; j < n; ++j) {
                std::swap(mat[col * n + j], mat[pivotRow * n + j]);
                std::swap(Ainv[col * n + j], Ainv[pivotRow * n + j]);
            }
        }
        const double invPivot = 1.0 / mat[col * n + col];
        for (int j = 0; j < n; ++j) {
            mat[col * n + j] *= invPivot;
            Ainv[col * n + j] *= invPivot;
        }
        for (int row = 0; row < n; ++row) {
            if (row == col)
                continue;
            const double factor = mat[row * n + col];
            if (factor == 0.0)
                continue;
            for (int j = 0; j < n; ++j) {
                mat[row * n + j] -= factor * mat[col * n + j];
                Ainv[row * n + j] -= factor * Ainv[col * n + j];
            }
        }
    }
}

} // namespace

std::array<double, 10> initLambdaDwp(double barrier) {
    // Match GROMACS single-precision (real = float) iterative solver in constant_ph.cpp:156-365
    auto dwpPotentialFloat = [](float x, float s, float f, float st, float m,
                                float a, float b, float k, float d) -> float {
        const float term1 = (x - 1.0f - b) / a;
        const float term2 = (x + b) / a;
        const float term3 = (x - 0.5f) / s;
        return -k * std::exp(-0.5f * term1 * term1)
               - k * std::exp(-0.5f * term2 * term2)
               + d * std::exp(-0.5f * term3 * term3)
               + f * 0.5f * (2.0f + std::erf(st * (x - 1.0f - m)) - std::erf(st * (x + m)));
    };

    std::array<double, 10> lambda_dwp{};
    const float s = 0.3f;
    const float f = 1000.0f;
    const float e1 = 2.185f;
    const float e10 = 1.645f;
    const float sig0 = 0.02f;
    const float eps = 0.005f;
    const float vmin0 = 10.0f;
    const int max_iter = 10000;

    const float st = (e1 - e10) / (2.0f * sig0);
    const float m = 2.0f * sig0 * (2.0f * e1 - e10) / (e1 - e10);

    lambda_dwp[0] = s;
    lambda_dwp[1] = f;
    lambda_dwp[2] = e1;
    lambda_dwp[3] = e10;
    lambda_dwp[4] = st;
    lambda_dwp[5] = m;

    const float iii = static_cast<float>(barrier) - 1.0f;
    const float dg = 1.0f + iii;
    float sig = sig0;
    float b = -0.1f;
    float a = 0.05f;
    float k = dg / 2.0f;
    float d = dg / 2.0f;

    float vmin = vmin0;
    for (float x = -0.1f; x <= 0.2f; x += 0.001f) {
        float v = dwpPotentialFloat(x, s, f, st, m, a, b, k, d);
        if (v < vmin)
            vmin = v;
    }
    k = k + dg / 2.0f + vmin;

    int ready = 0;
    int iter = 0;
    while (ready == 0) {
        vmin = vmin0;
        for (float x = -0.1f; x < 0.2f; x += 0.001f) {
            float v = dwpPotentialFloat(x, s, f, st, m, a, b, k, d);
            if (v < vmin)
                vmin = v;
        }
        k = k + dg / 2.0f + vmin;

        float x = 0.5f;
        float totp = 0.0f;
        float totx = 0.0f;
        while (x > -0.2f) {
            float v = dwpPotentialFloat(x, s, f, st, m, a, b, k, d);
            if (v <= 0.0f) {
                float w = std::exp(-v);
                totp += w;
                totx += x * w;
            }
            x -= 0.001f;
        }
        float x0 = (totp > 0.0f) ? (totx / totp) : 0.0f;

        x = 0.5f;
        float totxp = 0.0f;
        while (x > -0.2f) {
            float v = dwpPotentialFloat(x, s, f, st, m, a, b, k, d);
            if (v <= 0.0f) {
                float dx = x - x0;
                totxp += dx * dx * std::exp(-v);
            }
            x -= 0.001f;
        }
        sig = (totp > 0.0f) ? std::sqrt(totxp / totp) : sig0;
        b = b + 0.01f * x0;
        a = a / (1.0f + 0.01f * (sig - sig0) / sig0);

        if ((std::abs(x0) <= eps) && (std::abs(sig - sig0) / sig0 <= eps)) {
            ready = 1;
            lambda_dwp[6] = a;
            lambda_dwp[7] = b;
            lambda_dwp[8] = k;
            lambda_dwp[9] = d;
        }

        if (iii < -0.55f) {
            k = 0.0f;
            d = 0.0f;
            ready = 1;
            lambda_dwp[6] = a;
            lambda_dwp[7] = b;
            lambda_dwp[8] = k;
            lambda_dwp[9] = d;
        }

        iter++;
        if (iter > max_iter) {
            ready = 1;
            lambda_dwp[6] = a;
            lambda_dwp[7] = b;
            lambda_dwp[8] = k;
            lambda_dwp[9] = d;
        }
    }

    return lambda_dwp;
}

double dwpPotential(double x, const std::array<double, 10>& dwp) {
    return dwpPotentialRaw(x, dwp[0], dwp[1], dwp[4], dwp[5], dwp[6], dwp[7], dwp[8], dwp[9]);
}

double dwpDvdl(double x, const std::array<double, 10>& dwp) {
    const double s = dwp[0];
    const double f = dwp[1];
    const double st = dwp[4];
    const double m = dwp[5];
    const double a = dwp[6];
    const double b = dwp[7];
    const double k = dwp[8];
    const double d = dwp[9];

    const double sInvSq = 1.0 / (s * s);
    const double aInvSq = 1.0 / (a * a);
    const double devRight = x - 1.0 - b;
    const double expRight = std::exp(-0.5 * devRight * devRight * aInvSq);
    const double devLeft = x + b;
    const double expLeft = std::exp(-0.5 * devLeft * devLeft * aInvSq);
    const double devMid = x - 0.5;
    const double expMid = std::exp(-0.5 * devMid * devMid * sInvSq);
    const double erfArgRight = st * (x - 1.0 - m);
    const double erfArgLeft = st * (x + m);

    return k * (devRight * expRight + devLeft * expLeft) * aInvSq
           - d * devMid * expMid * sInvSq
           + f * st * (std::exp(-erfArgRight * erfArgRight) - std::exp(-erfArgLeft * erfArgLeft)) * CPH_INV_SQRT_PI;
}

double pHPotential(double x, double pH, double refPka, double temperature,
                   const std::array<double, 10>& dwp) {
    const double st = dwp[4];
    const double a = dwp[6];
    const double expArg = (refPka > pH) ? -5.0 * st * (x - 2.0 * a) : -5.0 * st * (x - 1.0 + 2.0 * a);
    const double prefactor = CPH_BOLTZ * temperature * std::log(10.0) * (refPka - pH);
    if (expArg > 5.0) {
        const double e = std::exp(-expArg);
        return prefactor * e / (1.0 + e);
    }
    else {
        const double e = std::exp(expArg);
        return prefactor / (1.0 + e);
    }
}

double pHDvdl(double x, double pH, double refPka, double temperature,
              const std::array<double, 10>& dwp) {
    const double st = dwp[4];
    const double a = dwp[6];
    const double expArg = (refPka > pH) ? -5.0 * st * (x - 2.0 * a) : -5.0 * st * (x - 1.0 + 2.0 * a);
    const double prefactor = CPH_BOLTZ * temperature * std::log(10.0) * (refPka - pH) * (5.0 * st);
    if (expArg > 5.0) {
        const double e = std::exp(-expArg);
        const double denom = 1.0 + e;
        return prefactor * e / (denom * denom);
    }
    else {
        const double e = std::exp(expArg);
        const double denom = 1.0 + e;
        return prefactor * e / (denom * denom);
    }
}

std::vector<double> calcPowerComponents(const double* lambdas, int numVars, int pow) {
    std::vector<double> result;
    if (numVars <= 0) {
        return result;
    }
    if (numVars == 1) {
        result.push_back(std::pow(lambdas[0], pow));
        return result;
    }
    if (pow == 0) {
        result.push_back(1.0);
        return result;
    }
    if (pow == 1) {
        for (int i = 0; i < numVars; ++i)
            result.push_back(lambdas[i]);
        return result;
    }

    for (int i = 0; i <= pow; ++i) {
        std::vector<double> intermediate = calcPowerComponents(lambdas + 1, numVars - 1, i);
        const double lead = std::pow(lambdas[0], pow - i);
        for (double j : intermediate)
            result.push_back(lead * j);
    }
    return result;
}

std::vector<double> calcIntPowerComponents(const double* lambdas, int numVars, int pow, int intLambda) {
    if (numVars <= 0) {
        return {};
    }
    if (numVars < intLambda || intLambda <= -1) {
        return calcPowerComponents(lambdas, numVars, pow);
    }

    std::vector<double> result;
    if (numVars == intLambda) {
        for (int i = 0; i < numVars; ++i) {
            std::vector<double> accumulator = calcIntPowerComponents(lambdas, numVars, pow, i);
            if (result.empty()) {
                result.reserve(accumulator.size());
                for (double j : accumulator)
                    result.push_back(-j);
            }
            else {
                for (size_t j = 0; j < accumulator.size(); ++j)
                    result[j] -= accumulator[j];
            }
        }
        return result;
    }

    if (numVars == 1) {
        result.push_back(std::pow(lambdas[0], pow + 1) / (pow + 1));
        return result;
    }
    if (pow == 0) {
        result.push_back(lambdas[intLambda]);
        return result;
    }
    if (pow == 1) {
        for (int i = 0; i < numVars; ++i) {
            const double l = lambdas[i];
            result.push_back((i == intLambda) ? (l * l / 2.0) : (l * lambdas[intLambda]));
        }
        return result;
    }

    if (intLambda == 0) {
        for (int i = 0; i <= pow; ++i) {
            std::vector<double> intermediate = calcPowerComponents(lambdas + 1, numVars - 1, i);
            const double lead = std::pow(lambdas[0], pow - i + 1) / (pow - i + 1);
            for (double j : intermediate)
                result.push_back(lead * j);
        }
        return result;
    }

    for (int i = 0; i <= pow; ++i) {
        std::vector<double> intermediate = calcIntPowerComponents(lambdas + 1, numVars - 1, i, intLambda - 1);
        const double lead = std::pow(lambdas[0], pow - i);
        for (double j : intermediate)
            result.push_back(lead * j);
    }
    return result;
}

double eval1DPolynomial(double x, const std::vector<double>& coeffs) {
    double result = 0.0;
    for (double c : coeffs)
        result = result * x - c;
    return result;
}

double eval1DIntPolynomial(double x, const std::vector<double>& coeffs) {
    double result = 0.0;
    double xp = x;
    const int n = static_cast<int>(coeffs.size());
    for (int i = n - 1, p = 1; i >= 0; --i, ++p) {
        result -= coeffs[i] * xp / p;
        xp *= x;
    }
    return result;
}

double evalMultisitePolynomial(const std::vector<double>& lambdas,
                               const std::vector<double>& coeffs,
                               int maxPolyDegree) {
    if (coeffs.empty() || maxPolyDegree < 0 || lambdas.empty())
        return 0.0;
    std::vector<double> polynomial;
    polynomial.reserve(coeffs.size());
    const int numVars = static_cast<int>(lambdas.size());
    for (int i = maxPolyDegree; i >= 0; --i) {
        std::vector<double> comps = calcPowerComponents(lambdas.data(), numVars, i);
        polynomial.insert(polynomial.end(), comps.begin(), comps.end());
    }
    double result = 0.0;
    const size_t n = std::min(coeffs.size(), polynomial.size());
    for (size_t i = 0; i < n; ++i)
        result -= coeffs[i] * polynomial[i];
    return result;
}

double evalMultisiteIntPolynomial(const std::vector<double>& lambdas,
                                  const std::vector<double>& coeffs,
                                  int intLambda,
                                  int maxPolyDegree) {
    if (coeffs.empty() || maxPolyDegree < 0 || lambdas.empty())
        return 0.0;
    std::vector<double> polynomial;
    polynomial.reserve(coeffs.size());
    const int numVars = static_cast<int>(lambdas.size());
    for (int i = maxPolyDegree; i >= 0; --i) {
        std::vector<double> comps = calcIntPowerComponents(lambdas.data(), numVars, i, intLambda);
        polynomial.insert(polynomial.end(), comps.begin(), comps.end());
    }
    double result = 0.0;
    const size_t n = std::min(coeffs.size(), polynomial.size());
    for (size_t i = 0; i < n; ++i)
        result -= coeffs[i] * polynomial[i];
    return result;
}

int computeMultisiteMaxPolyDegree(int numVariables, int numCoeffs) {
    if (numCoeffs == 0)
        return -1;
    if (numVariables <= 0)
        throw OpenMMException("ConstantPHForce: Multisite polynomial requires at least 1 independent variable.");
    int order = 0;
    int nCoefficients = numPolyCoeffsForDegree(order, numVariables);
    while (nCoefficients <= numCoeffs) {
        if (nCoefficients == numCoeffs)
            return order;
        order++;
        nCoefficients = numPolyCoeffsForDegree(order, numVariables);
    }
    std::ostringstream msg;
    msg << "ConstantPHForce: Invalid number of dvdlCoefficients (" << numCoeffs
        << ") for multisite polynomial with " << numVariables << " independent variables.";
    throw OpenMMException(msg.str());
}

void initializeSystemState(const ConstantPHForce& force, int numParticles,
                           ConstantPHSystemState& state) {
    state.numParticles = numParticles;
    state.useMultiStateConstraints = force.getUseMultiStateConstraints();
    state.useChargeConstraints = force.getUseChargeConstraints();
    state.coords.clear();
    state.titratableAtoms.clear();
    state.particleToTitratableIndex.assign(numParticles, -1);
    state.scaled14Exceptions.clear();
    state.numMultiStateConstraints = 0;
    state.numChargeConstraints = 0;
    state.numConstraints = 0;
    state.C.clear();
    state.C0.clear();
    state.A_inv.clear();

    const int rawSeed = force.getRandomNumberSeed();
    const uint64_t seed = (rawSeed == 0)
                              ? static_cast<uint64_t>(static_cast<uint32_t>(osrngseed()))
                              : static_cast<uint64_t>(static_cast<uint32_t>(rawSeed));
    state.rng.seed(seed);

    const double temperature = force.getTemperature();
    const double lambdaMass = force.getLambdaMass();
    const bool calibrationMode = force.isCalibrationMode();
    if (!calibrationMode && lambdaMass <= 0.0)
        throw OpenMMException("ConstantPHForce: lambdaMass must be positive for non-calibration simulations.");

    const int numSites = force.getNumSites();
    int totalCoords = 0;
    for (int siteIdx = 0; siteIdx < numSites; ++siteIdx) {
        int typeIndex = 0;
        std::vector<int> particles;
        std::vector<double> initialLambdas;
        double barrier = 0.0;
        int chargeConstraintGroup = 0;
        bool isBuffer = false;
        int bufferMultiplier = 1;
        force.getSiteParameters(siteIdx, typeIndex, particles, initialLambdas,
                                barrier, chargeConstraintGroup, isBuffer, bufferMultiplier);

        std::string typeName;
        int numStates = 1;
        std::vector<double> state0Charges;
        force.getGroupTypeParameters(typeIndex, typeName, numStates, state0Charges);

        if (isBuffer && numStates != 1)
            throw OpenMMException("ConstantPHForce: Buffer sites must use a 1-coordinate (two-state) group type.");
        if (static_cast<int>(initialLambdas.size()) != numStates)
            throw OpenMMException("ConstantPHForce: initialLambdas size does not match group type numStates.");
        const size_t expectedParticles = static_cast<size_t>(bufferMultiplier) * state0Charges.size();
        if (particles.size() != expectedParticles)
            throw OpenMMException("ConstantPHForce: Site particle count does not match bufferMultiplier * state0Charges.size().");

        for (int p : particles) {
            if (p < 0 || p >= numParticles) {
                std::ostringstream msg;
                msg << "ConstantPHForce: Particle index " << p << " is out of range [0, " << numParticles << ").";
                throw OpenMMException(msg.str());
            }
            if (state.particleToTitratableIndex[p] != -1) {
                std::ostringstream msg;
                msg << "ConstantPHForce: Particle index " << p << " appears in multiple titratable/buffer entries.";
                throw OpenMMException(msg.str());
            }
            state.particleToTitratableIndex[p] = static_cast<int>(state.titratableAtoms.size());
            state.titratableAtoms.push_back(p);
        }

        const int firstCoordOfSite = totalCoords;
        const std::array<double, 10> siteDwp = isBuffer ? std::array<double, 10>{} : initLambdaDwp(barrier);

        for (int k = 0; k < numStates; ++k) {
            std::vector<double> chargesB;
            double refPka = 0.0;
            std::vector<double> dvdlCoeffs;
            force.getGroupTypeStateParameters(typeIndex, k, chargesB, refPka, dvdlCoeffs);
            if (chargesB.size() != state0Charges.size())
                throw OpenMMException("ConstantPHForce: State charges size mismatch.");

            ConstantPHCoordinateState coord;
            coord.siteIndex = siteIdx;
            coord.stateIndexInSite = k;
            coord.groupTypeIndex = typeIndex;
            coord.numStatesInSite = numStates;
            coord.firstCoordOfSite = firstCoordOfSite;
            coord.barrier = isBuffer ? 0.0 : barrier;
            coord.refPka = isBuffer ? force.getPH() : refPka;
            coord.isBuffer = isBuffer;
            coord.bufferMultiplier = bufferMultiplier;
            coord.chargeConstraintGroup = chargeConstraintGroup;
            coord.dwpParams = siteDwp;
            coord.dvdlCoeffs = dvdlCoeffs;
            if (state.useMultiStateConstraints && numStates > 1)
                coord.maxPolyDegree = computeMultisiteMaxPolyDegree(numStates - 1, static_cast<int>(dvdlCoeffs.size()));
            else
                coord.maxPolyDegree = static_cast<int>(dvdlCoeffs.size()) - 1;

            coord.atomIndices = particles;
            coord.chargeA = state0Charges;
            coord.chargeB = chargesB;
            coord.chargeDiff.resize(state0Charges.size());
            for (size_t j = 0; j < state0Charges.size(); ++j)
                coord.chargeDiff[j] = chargesB[j] - state0Charges[j];

            coord.lambda = initialLambdas[k];
            coord.oldLambda = coord.lambda;
            if (calibrationMode || isBuffer || lambdaMass <= 0.0 || temperature <= 0.0) {
                coord.velocity = 0.0;
            }
            else {
                const double sigma = std::sqrt(CPH_BOLTZ * temperature / lambdaMass);
                std::normal_distribution<double> normalDist(0.0, sigma);
                coord.velocity = normalDist(state.rng);
            }

            state.coords.push_back(std::move(coord));
            totalCoords++;
        }
    }

    const int numExceptions = force.getNumScaled14Exceptions();
    state.scaled14Exceptions.reserve(numExceptions);
    for (int i = 0; i < numExceptions; ++i) {
        ConstantPHSystemState::Scaled14Exception ex;
        force.getScaled14ExceptionParameters(i, ex.particle1, ex.particle2, ex.coulomb14Scale);
        if (ex.particle1 < 0 || ex.particle1 >= numParticles || ex.particle2 < 0 || ex.particle2 >= numParticles)
            throw OpenMMException("ConstantPHForce: Particle index in scaled 1-4 exception is out of range.");
        state.scaled14Exceptions.push_back(ex);
    }

    // Build multisite and charge-neutrality linear constraints.
    std::vector<int> multiStateSiteStarts;
    if (state.useMultiStateConstraints) {
        for (int c = 0; c < totalCoords;) {
            const int K = state.coords[c].numStatesInSite;
            if (K > 1)
                multiStateSiteStarts.push_back(c);
            c += K;
        }
    }

    std::map<int, int> chargeGroupToRow;
    if (state.useChargeConstraints) {
        for (const auto& coord : state.coords) {
            if (coord.chargeConstraintGroup >= 0) {
                if (chargeGroupToRow.find(coord.chargeConstraintGroup) == chargeGroupToRow.end())
                    chargeGroupToRow[coord.chargeConstraintGroup] = 0;
            }
        }
        int idx = 0;
        for (auto& kv : chargeGroupToRow)
            kv.second = idx++;
    }

    state.numMultiStateConstraints = static_cast<int>(multiStateSiteStarts.size());
    state.numChargeConstraints = static_cast<int>(chargeGroupToRow.size());
    state.numConstraints = state.numMultiStateConstraints + state.numChargeConstraints;

    if (state.numConstraints > 0 && totalCoords > 0) {
        state.C.assign(state.numConstraints * totalCoords, 0.0);
        state.C0.assign(state.numConstraints, 0.0);

        for (int r = 0; r < state.numMultiStateConstraints; ++r) {
            const int start = multiStateSiteStarts[r];
            const int K = state.coords[start].numStatesInSite;
            for (int k = 0; k < K; ++k)
                state.C[r * totalCoords + start + k] = 1.0;
            state.C0[r] = 1.0;
        }

        for (int c = 0; c < totalCoords; ++c) {
            const auto& coord = state.coords[c];
            if (state.useChargeConstraints && coord.chargeConstraintGroup >= 0) {
                const int row = state.numMultiStateConstraints + chargeGroupToRow.at(coord.chargeConstraintGroup);
                double deltaQ = 0.0;
                for (double dq : coord.chargeDiff)
                    deltaQ += dq;
                const double coeff = coord.bufferMultiplier * deltaQ;
                state.C[row * totalCoords + c] = coeff;
                state.C0[row] += coeff * coord.lambda;
            }
        }

        std::vector<double> A(state.numConstraints * state.numConstraints, 0.0);
        for (int i = 0; i < state.numConstraints; ++i) {
            for (int j = i; j < state.numConstraints; ++j) {
                double sum = 0.0;
                for (int k = 0; k < totalCoords; ++k)
                    sum += state.C[i * totalCoords + k] * state.C[j * totalCoords + k];
                A[i * state.numConstraints + j] = sum;
                A[j * state.numConstraints + i] = sum;
            }
        }
        invertSymmetricPositiveMatrix(state.numConstraints, A, state.A_inv);
    }
}

void computeAtomCharges(const ConstantPHSystemState& state, std::vector<double>& charges) {
    if (static_cast<int>(charges.size()) != state.numParticles)
        throw OpenMMException("ConstantPHMath::computeAtomCharges: charges vector size does not match numParticles.");

    const int numCoords = static_cast<int>(state.coords.size());
    for (int cIdx = 0; cIdx < numCoords;) {
        const auto& firstCoord = state.coords[cIdx];
        const int K = firstCoord.numStatesInSite;
        const int nAtoms = static_cast<int>(firstCoord.chargeA.size());
        if (K == 1) {
            const double lam = firstCoord.lambda;
            const double oneMinusLam = 1.0 - lam;
            for (int copy = 0; copy < firstCoord.bufferMultiplier; ++copy) {
                const int offset = copy * nAtoms;
                for (int j = 0; j < nAtoms; ++j) {
                    const int atom = firstCoord.atomIndices[offset + j];
                    charges[atom] = oneMinusLam * firstCoord.chargeA[j] + lam * firstCoord.chargeB[j];
                }
            }
        }
        else {
            for (int j = 0; j < nAtoms; ++j) {
                double q = 0.0;
                for (int k = 0; k < K; ++k) {
                    const auto& c = state.coords[cIdx + k];
                    q += (1.0 - c.lambda) * c.chargeA[j] + c.lambda * c.chargeB[j];
                }
                charges[firstCoord.atomIndices[j]] = q;
            }
        }
        cIdx += K;
    }
}

void evaluateLambdaForcesAndEnergies(ConstantPHSystemState& state,
                                     const std::vector<double>& atomElectrostaticPotentials,
                                     double pH, double temperature, bool calibrationMode,
                                     double& totalEnergyMM, double& totalEnergyPH,
                                     double& totalEnergyDwp) {
    if (static_cast<int>(atomElectrostaticPotentials.size()) != state.numParticles)
        throw OpenMMException("ConstantPHMath::evaluateLambdaForcesAndEnergies: potentials vector size does not match numParticles.");

    totalEnergyMM = 0.0;
    totalEnergyPH = 0.0;
    totalEnergyDwp = 0.0;

    const int numCoords = static_cast<int>(state.coords.size());
    std::vector<double> subLambdas;

    for (int cIdx = 0; cIdx < numCoords; ++cIdx) {
        auto& coord = state.coords[cIdx];
        const int nAtoms = static_cast<int>(coord.chargeDiff.size());

        // 1. Electrostatic dV/dlambda = sum_{copies, atoms} phi_a * (q_B - q_A)
        double dvdlElec = 0.0;
        for (int copy = 0; copy < coord.bufferMultiplier; ++copy) {
            const int offset = copy * nAtoms;
            for (int j = 0; j < nAtoms; ++j) {
                const int atom = coord.atomIndices[offset + j];
                dvdlElec += atomElectrostaticPotentials[atom] * coord.chargeDiff[j];
            }
        }
        coord.dvdlElec = dvdlElec;

        // 2. Calibration polynomial V^MM and dV^MM/dlambda
        double dvdlSingleMM = 0.0;
        double energySingleMM = 0.0;
        if (state.useMultiStateConstraints && coord.numStatesInSite > 1) {
            const int K = coord.numStatesInSite;
            subLambdas.resize(K - 1);
            for (int k = 0; k < K - 1; ++k)
                subLambdas[k] = state.coords[coord.firstCoordOfSite + k].lambda;
            dvdlSingleMM = evalMultisitePolynomial(subLambdas, coord.dvdlCoeffs, coord.maxPolyDegree);
            // Compute exact conservative scalar potential V^MM(lambda_0, ..., lambda_{K-2})
            // via Euler's homogeneous ray integral: V(x) = int_0^1 sum_{k<K-1} x_k (F_k(t x) - F_{K-1}(t x)) dt.
            // Assign once to stateIndexInSite == 0 so mixed cross-terms are never double-counted.
            if (coord.stateIndexInSite == 0) {
                int maxDeg = -1;
                for (int k = 0; k < K; ++k)
                    maxDeg = std::max(maxDeg, state.coords[coord.firstCoordOfSite + k].maxPolyDegree);
                if (maxDeg >= 0) {
                    const int numVars = K - 1;
                    // Evaluate degree-p homogeneous components for each coordinate k in 0..K-1
                    std::vector<size_t> coeffOffset(K, 0);
                    const auto& lastCoord = state.coords[coord.firstCoordOfSite + (K - 1)];
                    for (int p = maxDeg; p >= 0; --p) {
                        std::vector<double> comps = calcPowerComponents(subLambdas.data(), numVars, p);
                        const size_t nComps = comps.size();
                        double fLastP = 0.0;
                        if (lastCoord.maxPolyDegree >= p && coeffOffset[K - 1] + nComps <= lastCoord.dvdlCoeffs.size()) {
                            for (size_t i = 0; i < nComps; ++i)
                                fLastP -= lastCoord.dvdlCoeffs[coeffOffset[K - 1] + i] * comps[i];
                            coeffOffset[K - 1] += nComps;
                        }
                        for (int k = 0; k < K - 1; ++k) {
                            const auto& ck = state.coords[coord.firstCoordOfSite + k];
                            double fkP = 0.0;
                            if (ck.maxPolyDegree >= p && coeffOffset[k] + nComps <= ck.dvdlCoeffs.size()) {
                                for (size_t i = 0; i < nComps; ++i)
                                    fkP -= ck.dvdlCoeffs[coeffOffset[k] + i] * comps[i];
                                coeffOffset[k] += nComps;
                            }
                            energySingleMM += subLambdas[k] * (fkP - fLastP) / static_cast<double>(p + 1);
                        }
                    }
                }
            }
        }
        else {
            dvdlSingleMM = eval1DPolynomial(coord.lambda, coord.dvdlCoeffs);
            energySingleMM = eval1DIntPolynomial(coord.lambda, coord.dvdlCoeffs);
        }
        coord.dvdlMM = coord.bufferMultiplier * dvdlSingleMM;
        coord.energyMM = coord.bufferMultiplier * energySingleMM;

        // 3. pH chemical potential & double-well barrier (identically 0 for buffer sites)
        if (coord.isBuffer) {
            coord.dvdlPH = 0.0;
            coord.energyPH = 0.0;
            coord.dvdlDwp = 0.0;
            coord.energyDwp = 0.0;
        }
        else {
            coord.dvdlPH = pHDvdl(coord.lambda, pH, coord.refPka, temperature, coord.dwpParams);
            coord.energyPH = pHPotential(coord.lambda, pH, coord.refPka, temperature, coord.dwpParams);
            coord.dvdlDwp = dwpDvdl(coord.lambda, coord.dwpParams);
            coord.energyDwp = dwpPotential(coord.lambda, coord.dwpParams);
        }

        coord.dvdlTotal = calibrationMode
                              ? coord.dvdlElec
                              : (coord.dvdlElec + coord.dvdlMM + coord.dvdlPH + coord.dvdlDwp);
        totalEnergyMM += coord.energyMM;
        totalEnergyPH += coord.energyPH;
        totalEnergyDwp += coord.energyDwp;
    }
}

void stepLambdaDynamics(ConstantPHSystemState& state, double dt, double lambdaMass,
                        double thermostatTau, double temperature,
                        bool calibrationMode, bool checkBounds) {
    if (calibrationMode || state.coords.empty() || dt <= 0.0)
        return;
    if (lambdaMass <= 0.0)
        throw OpenMMException("ConstantPHForce: lambdaMass must be positive for lambda dynamics.");

    const int numCoords = static_cast<int>(state.coords.size());

    // 1. Leap-frog velocity & position update:
    //    For buffer: invMass = M / m_lambda, force_scaled = dvdlElec / M + dvdlSingleMM = dvdlTotal / M,
    //    so invMass * force_scaled = dvdlTotal / m_lambda.
    for (int i = 0; i < numCoords; ++i) {
        auto& coord = state.coords[i];
        const double invMass = coord.bufferMultiplier / lambdaMass;
        const double forcePerCopy = (coord.bufferMultiplier > 1)
                                        ? (coord.dvdlElec / coord.bufferMultiplier + coord.dvdlMM / coord.bufferMultiplier + coord.dvdlPH + coord.dvdlDwp)
                                        : coord.dvdlTotal;
        coord.velocity -= invMass * forcePerCopy * dt;
        coord.oldLambda = coord.lambda;
        coord.lambda += coord.velocity * dt;
    }

    // 2. Collective Bussi V-rescale thermostat
    if (thermostatTau > 0.0) {
        double ekinTotal = 0.0;
        for (int i = 0; i < numCoords; ++i)
            ekinTotal += 0.5 * lambdaMass * state.coords[i].velocity * state.coords[i].velocity;

        const int Nf = numCoords - state.numMultiStateConstraints - state.numChargeConstraints;
        if (Nf > 0 && ekinTotal > 0.0) {
            const double factor = std::exp(-dt / thermostatTau);
            const double ekinRef = 0.5 * Nf * CPH_BOLTZ * temperature;
            std::normal_distribution<double> normalDist(0.0, 1.0);
            const double r1 = normalDist(state.rng);
            double sumR2 = 0.0;
            for (int j = 1; j < Nf; ++j) {
                const double r = normalDist(state.rng);
                sumR2 += r * r;
            }
            const double ekinNew = ekinTotal
                                   + (1.0 - factor) * (ekinRef * (r1 * r1 + sumR2) / Nf - ekinTotal)
                                   + 2.0 * r1 * std::sqrt(ekinRef * ekinTotal / Nf * (1.0 - factor) * factor);
            const double alpha = (ekinNew > 0.0) ? std::sqrt(ekinNew / ekinTotal) : 0.0;

            for (int i = 0; i < numCoords; ++i) {
                auto& coord = state.coords[i];
                coord.velocity *= alpha;
                coord.lambda = coord.oldLambda + coord.velocity * dt;
            }
        }
    }

    // 3. Linear constraint projection (multisite + charge neutrality)
    if (state.numConstraints > 0) {
        const int nc = state.numConstraints;
        std::vector<double> diff(nc, 0.0);
        for (int r = 0; r < nc; ++r) {
            double val = 0.0;
            for (int k = 0; k < numCoords; ++k)
                val += state.C[r * numCoords + k] * state.coords[k].lambda;
            diff[r] = val - state.C0[r];
        }
        std::vector<double> mu(nc, 0.0);
        for (int i = 0; i < nc; ++i) {
            double sum = 0.0;
            for (int j = 0; j < nc; ++j)
                sum += state.A_inv[i * nc + j] * diff[j];
            mu[i] = sum;
        }
        for (int k = 0; k < numCoords; ++k) {
            double corr = 0.0;
            for (int i = 0; i < nc; ++i)
                corr += mu[i] * state.C[i * numCoords + k];
            state.coords[k].lambda -= corr;
            state.coords[k].velocity = (state.coords[k].lambda - state.coords[k].oldLambda) / dt;
        }
    }

    // 4. Bounds check
    if (checkBounds) {
        for (int i = 0; i < numCoords; ++i) {
            const double lam = state.coords[i].lambda;
            if (!(lam > -0.15 && lam < 1.15)) {
                std::ostringstream msg;
                msg << "ConstantPHForce: Lambda coordinate " << i << " (site " << state.coords[i].siteIndex
                    << ") left parameterized bounds (-0.15, 1.15) with value " << lam << ".";
                throw OpenMMException(msg.str());
            }
        }
    }
}

} // namespace ConstantPHMath
} // namespace OpenMM
