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
#include "openmm/OpenMMException.h"
#include "openmm/internal/AssertionUtilities.h"
#include "openmm/internal/ConstantPHForceImpl.h"
#include "openmm/internal/ConstantPHMath.h"
#include <array>
#include <sstream>

using namespace OpenMM;
using namespace std;

ConstantPHForce::ConstantPHForce() :
        pH(7.0), temperature(300.0), lambdaMass(5.0), thermostatTau(2.0),
        calibrationMode(false), useMultiStateConstraints(true),
        useChargeConstraints(true), checkLambdaBounds(true), randomNumberSeed(0) {
}

double ConstantPHForce::getPH() const {
    return pH;
}

void ConstantPHForce::setPH(double pH) {
    this->pH = pH;
}

double ConstantPHForce::getTemperature() const {
    return temperature;
}

void ConstantPHForce::setTemperature(double temperature) {
    if (temperature < 0.0)
        throw OpenMMException("ConstantPHForce: temperature cannot be negative");
    this->temperature = temperature;
}

double ConstantPHForce::getLambdaMass() const {
    return lambdaMass;
}

void ConstantPHForce::setLambdaMass(double mass) {
    if (mass < 0.0)
        throw OpenMMException("ConstantPHForce: lambdaMass cannot be negative");
    lambdaMass = mass;
}

double ConstantPHForce::getThermostatTau() const {
    return thermostatTau;
}

void ConstantPHForce::setThermostatTau(double tau) {
    thermostatTau = tau;
}

bool ConstantPHForce::isCalibrationMode() const {
    return calibrationMode;
}

void ConstantPHForce::setCalibrationMode(bool calibration) {
    calibrationMode = calibration;
}

bool ConstantPHForce::getUseMultiStateConstraints() const {
    return useMultiStateConstraints;
}

void ConstantPHForce::setUseMultiStateConstraints(bool use) {
    useMultiStateConstraints = use;
}

bool ConstantPHForce::getUseChargeConstraints() const {
    return useChargeConstraints;
}

void ConstantPHForce::setUseChargeConstraints(bool use) {
    useChargeConstraints = use;
}

int ConstantPHForce::getRandomNumberSeed() const {
    return randomNumberSeed;
}

void ConstantPHForce::setRandomNumberSeed(int seed) {
    randomNumberSeed = seed;
}

bool ConstantPHForce::getCheckLambdaBounds() const {
    return checkLambdaBounds;
}

void ConstantPHForce::setCheckLambdaBounds(bool check) {
    checkLambdaBounds = check;
}

int ConstantPHForce::addGroupType(const string& name, int numStates, const vector<double>& state0Charges) {
    if (numStates < 1)
        throw OpenMMException("ConstantPHForce: numStates must be at least 1");
    if (state0Charges.empty())
        throw OpenMMException("ConstantPHForce: state0Charges cannot be empty");
    groupTypes.emplace_back(name, numStates, state0Charges);
    return static_cast<int>(groupTypes.size()) - 1;
}

void ConstantPHForce::setGroupTypeStateParameters(int typeIndex, int stateIndex,
                                                  const vector<double>& charges,
                                                  double referencePka,
                                                  const vector<double>& dvdlCoefficients) {
    ASSERT_VALID_INDEX(typeIndex, groupTypes);
    GroupTypeInfo& type = groupTypes[typeIndex];
    if (stateIndex < 0 || stateIndex >= type.numStates) {
        stringstream msg;
        msg << "ConstantPHForce: stateIndex " << stateIndex << " out of range [0, " << type.numStates << ")";
        throw OpenMMException(msg.str());
    }
    if (charges.size() != type.state0Charges.size()) {
        stringstream msg;
        msg << "ConstantPHForce: charges size (" << charges.size()
            << ") does not match state0Charges size (" << type.state0Charges.size() << ")";
        throw OpenMMException(msg.str());
    }
    type.states[stateIndex] = StateInfo(charges, referencePka, dvdlCoefficients);
}

int ConstantPHForce::getNumGroupTypes() const {
    return static_cast<int>(groupTypes.size());
}

void ConstantPHForce::getGroupTypeParameters(int typeIndex, string& name, int& numStates,
                                             vector<double>& state0Charges) const {
    ASSERT_VALID_INDEX(typeIndex, groupTypes);
    const GroupTypeInfo& type = groupTypes[typeIndex];
    name = type.name;
    numStates = type.numStates;
    state0Charges = type.state0Charges;
}

void ConstantPHForce::getGroupTypeStateParameters(int typeIndex, int stateIndex,
                                                  vector<double>& charges,
                                                  double& referencePka,
                                                  vector<double>& dvdlCoefficients) const {
    ASSERT_VALID_INDEX(typeIndex, groupTypes);
    const GroupTypeInfo& type = groupTypes[typeIndex];
    if (stateIndex < 0 || stateIndex >= type.numStates) {
        stringstream msg;
        msg << "ConstantPHForce: stateIndex " << stateIndex << " out of range [0, " << type.numStates << ")";
        throw OpenMMException(msg.str());
    }
    const StateInfo& state = type.states[stateIndex];
    charges = state.charges;
    referencePka = state.referencePka;
    dvdlCoefficients = state.dvdlCoefficients;
}

int ConstantPHForce::addSite(int typeIndex, const vector<int>& particles,
                             const vector<double>& initialLambdas,
                             double barrier, int chargeConstraintGroup,
                             bool isBuffer, int bufferMultiplier) {
    ASSERT_VALID_INDEX(typeIndex, groupTypes);
    const GroupTypeInfo& type = groupTypes[typeIndex];
    if (bufferMultiplier < 1)
        throw OpenMMException("ConstantPHForce: bufferMultiplier must be at least 1");
    if (isBuffer && type.numStates != 1)
        throw OpenMMException("ConstantPHForce: Buffer sites must use a group type with numStates == 1");
    if (!isBuffer && bufferMultiplier != 1)
        throw OpenMMException("ConstantPHForce: Non-buffer sites must have bufferMultiplier == 1");
    if (static_cast<int>(initialLambdas.size()) != type.numStates) {
        stringstream msg;
        msg << "ConstantPHForce: initialLambdas size (" << initialLambdas.size()
            << ") does not match group type numStates (" << type.numStates << ")";
        throw OpenMMException(msg.str());
    }
    const size_t expectedParticles = static_cast<size_t>(bufferMultiplier) * type.state0Charges.size();
    if (particles.size() != expectedParticles) {
        stringstream msg;
        msg << "ConstantPHForce: particles size (" << particles.size()
            << ") does not match expected size (" << expectedParticles << ")";
        throw OpenMMException(msg.str());
    }
    for (int p : particles) {
        if (p < 0)
            throw OpenMMException("ConstantPHForce: particle index in addSite cannot be negative");
    }
    sites.emplace_back(typeIndex, particles, initialLambdas, barrier,
                       chargeConstraintGroup, isBuffer, bufferMultiplier);
    return static_cast<int>(sites.size()) - 1;
}

int ConstantPHForce::getNumSites() const {
    return static_cast<int>(sites.size());
}

int ConstantPHForce::getNumLambdaCoordinates() const {
    int total = 0;
    for (const auto& site : sites)
        total += groupTypes[site.typeIndex].numStates;
    return total;
}

void ConstantPHForce::getSiteParameters(int siteIndex, int& typeIndex, vector<int>& particles,
                                        vector<double>& initialLambdas, double& barrier,
                                        int& chargeConstraintGroup, bool& isBuffer,
                                        int& bufferMultiplier) const {
    ASSERT_VALID_INDEX(siteIndex, sites);
    const SiteInfo& site = sites[siteIndex];
    typeIndex = site.typeIndex;
    particles = site.particles;
    initialLambdas = site.initialLambdas;
    barrier = site.barrier;
    chargeConstraintGroup = site.chargeConstraintGroup;
    isBuffer = site.isBuffer;
    bufferMultiplier = site.bufferMultiplier;
}

void ConstantPHForce::setSiteBarrier(int siteIndex, double barrier) {
    ASSERT_VALID_INDEX(siteIndex, sites);
    sites[siteIndex].barrier = barrier;
}

int ConstantPHForce::addScaled14Exception(int particle1, int particle2, double coulomb14Scale) {
    if (particle1 < 0 || particle2 < 0 || particle1 == particle2)
        throw OpenMMException("ConstantPHForce: Illegal particle indices in addScaled14Exception");
    scaled14Exceptions.emplace_back(particle1, particle2, coulomb14Scale);
    return static_cast<int>(scaled14Exceptions.size()) - 1;
}

int ConstantPHForce::getNumScaled14Exceptions() const {
    return static_cast<int>(scaled14Exceptions.size());
}

void ConstantPHForce::getScaled14ExceptionParameters(int index, int& particle1, int& particle2,
                                                     double& coulomb14Scale) const {
    ASSERT_VALID_INDEX(index, scaled14Exceptions);
    const Scaled14ExceptionInfo& ex = scaled14Exceptions[index];
    particle1 = ex.particle1;
    particle2 = ex.particle2;
    coulomb14Scale = ex.coulomb14Scale;
}

void ConstantPHForce::getLambdas(Context& context, vector<double>& lambdas) const {
    dynamic_cast<ConstantPHForceImpl&>(getImplInContext(context)).getLambdas(getContextImpl(context), lambdas);
}

void ConstantPHForce::setLambdas(Context& context, const vector<double>& lambdas) {
    dynamic_cast<ConstantPHForceImpl&>(getImplInContext(context)).setLambdas(getContextImpl(context), lambdas);
}

void ConstantPHForce::getLambdaVelocities(Context& context, vector<double>& velocities) const {
    dynamic_cast<ConstantPHForceImpl&>(getImplInContext(context)).getLambdaVelocities(getContextImpl(context), velocities);
}

void ConstantPHForce::setLambdaVelocities(Context& context, const vector<double>& velocities) {
    dynamic_cast<ConstantPHForceImpl&>(getImplInContext(context)).setLambdaVelocities(getContextImpl(context), velocities);
}

void ConstantPHForce::getDvdl(Context& context, vector<double>& dvdl) const {
    dynamic_cast<ConstantPHForceImpl&>(getImplInContext(context)).getDvdl(getContextImpl(context), dvdl);
}

void ConstantPHForce::getDvdlComponents(Context& context,
                                        vector<double>& dvdlElec,
                                        vector<double>& dvdlMM,
                                        vector<double>& dvdlPH,
                                        vector<double>& dvdlDwp) const {
    dynamic_cast<ConstantPHForceImpl&>(getImplInContext(context)).getDvdlComponents(
        getContextImpl(context), dvdlElec, dvdlMM, dvdlPH, dvdlDwp);
}

void ConstantPHForce::getLambdaPotentialEnergies(Context& context,
                                                 double& energyMM,
                                                 double& energyPH,
                                                 double& energyDwp) const {
    dynamic_cast<ConstantPHForceImpl&>(getImplInContext(context)).getLambdaPotentialEnergies(
        getContextImpl(context), energyMM, energyPH, energyDwp);
}

void ConstantPHForce::getElectrostaticPotentials(Context& context, vector<double>& potentials) const {
    dynamic_cast<ConstantPHForceImpl&>(getImplInContext(context)).getElectrostaticPotentials(
        getContextImpl(context), potentials);
}

void ConstantPHForce::updateParametersInContext(Context& context) {
    dynamic_cast<ConstantPHForceImpl&>(getImplInContext(context)).updateParametersInContext(getContextImpl(context));
}

vector<double> ConstantPHForce::computeDwpParameters(double barrier) {
    std::array<double, 10> params = ConstantPHMath::initLambdaDwp(barrier);
    return vector<double>(params.begin(), params.end());
}

ForceImpl* ConstantPHForce::createImpl() const {
    return new ConstantPHForceImpl(*this);
}
