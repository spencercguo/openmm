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

#include "openmm/common/CommonCalcConstantPHForce.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/Integrator.h"
#include "openmm/NonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "CommonKernelSources.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <sstream>

using namespace OpenMM;
using namespace std;

namespace {

void buildMonomialExponents(int varOffset, int numVars, int deg,
                            vector<int>& currentExp, vector<vector<int>>& out) {
    if (numVars <= 0)
        return;
    if (numVars == 1) {
        currentExp[varOffset] = deg;
        out.push_back(currentExp);
        return;
    }
    if (deg == 0) {
        for (int v = 0; v < numVars; v++)
            currentExp[varOffset + v] = 0;
        out.push_back(currentExp);
        return;
    }
    if (deg == 1) {
        for (int v = 0; v < numVars; v++) {
            for (int u = 0; u < numVars; u++)
                currentExp[varOffset + u] = (u == v ? 1 : 0);
            out.push_back(currentExp);
        }
        return;
    }
    for (int i = 0; i <= deg; i++) {
        currentExp[varOffset] = deg - i;
        buildMonomialExponents(varOffset + 1, numVars - 1, i, currentExp, out);
    }
}

template <class T>
void ensureArraySize(ComputeContext& cc, ComputeArray& arr, size_t size, const string& name, bool& resized) {
    size_t targetSize = max<size_t>(1, size);
    if (!arr.isInitialized()) {
        arr.initialize<T>(cc, targetSize, name);
    }
    else if (arr.getSize() != targetSize) {
        arr.resize(targetSize);
        resized = true;
    }
}

void ensureDfArraySize(ComputeContext& cc, ComputeArray& arr, size_t size, const string& name, bool& resized) {
    size_t targetSize = max<size_t>(1, size);
    if (!arr.isInitialized()) {
        int elemSize = cc.getUseDoublePrecision() ? sizeof(double) : sizeof(mm_float2);
        arr.initialize(cc, targetSize, elemSize, name);
    }
    else if (arr.getSize() != targetSize) {
        arr.resize(targetSize);
        resized = true;
    }
}

} // namespace

class CommonCalcConstantPHForceKernel::ForceInfo : public ComputeForceInfo {
public:
    ForceInfo(const vector<int>& particleToTitratableIndex) : particleToTitratableIndex(particleToTitratableIndex) {
    }
    bool areParticlesIdentical(int particle1, int particle2) override {
        return particleToTitratableIndex[particle1] == -1 && particleToTitratableIndex[particle2] == -1;
    }
private:
    const vector<int>& particleToTitratableIndex;
};

class CommonCalcConstantPHForceKernel::ReorderListener : public ComputeContext::ReorderListener {
public:
    ReorderListener(ComputeContext& cc,
                    const ConstantPHSystemState& state,
                    const vector<int>& coordTermOrigAtoms,
                    ComputeArray& titratableAtomsDev,
                    ComputeArray& coordTermAtomsDev) :
            cc(cc), state(state), coordTermOrigAtoms(coordTermOrigAtoms),
            titratableAtomsDev(titratableAtomsDev), coordTermAtomsDev(coordTermAtomsDev) {
    }
    void execute() override {
        const int numAtoms = cc.getNumAtoms();
        const int paddedNumAtoms = cc.getPaddedNumAtoms();
        const vector<int>& order = cc.getAtomIndex();
        vector<int> invOrder(numAtoms);
        for (int devIdx = 0; devIdx < numAtoms; devIdx++)
            invOrder[order[devIdx]] = devIdx;

        vector<int> isTit(paddedNumAtoms, 0);
        for (int devIdx = 0; devIdx < numAtoms; devIdx++) {
            int origIdx = order[devIdx];
            if (state.particleToTitratableIndex[origIdx] != -1)
                isTit[devIdx] = 1;
        }
        cc.getIsTitratableAtom().upload(isTit);

        if (!state.titratableAtoms.empty()) {
            vector<int> devTit(state.titratableAtoms.size());
            for (size_t i = 0; i < state.titratableAtoms.size(); i++)
                devTit[i] = invOrder[state.titratableAtoms[i]];
            titratableAtomsDev.upload(devTit);
        }
        if (!coordTermOrigAtoms.empty()) {
            vector<int> devTermAtoms(coordTermOrigAtoms.size());
            for (size_t i = 0; i < coordTermOrigAtoms.size(); i++)
                devTermAtoms[i] = invOrder[coordTermOrigAtoms[i]];
            coordTermAtomsDev.upload(devTermAtoms);
        }
    }
private:
    ComputeContext& cc;
    const ConstantPHSystemState& state;
    const vector<int>& coordTermOrigAtoms;
    ComputeArray& titratableAtomsDev;
    ComputeArray& coordTermAtomsDev;
};

CommonCalcConstantPHForceKernel::~CommonCalcConstantPHForceKernel() {
}

void CommonCalcConstantPHForceKernel::uploadDfArray(ComputeArray& arr, const vector<double>& values) {
    size_t targetSize = max<size_t>(1, values.size());
    if (cc.getUseDoublePrecision()) {
        vector<double> buf(targetSize, 0.0);
        for (size_t i = 0; i < values.size(); i++)
            buf[i] = values[i];
        arr.upload(buf);
    }
    else {
        vector<mm_float2> buf(targetSize, mm_float2(0.0f, 0.0f));
        for (size_t i = 0; i < values.size(); i++) {
            float hi = static_cast<float>(values[i]);
            float lo = static_cast<float>(values[i] - static_cast<double>(hi));
            buf[i] = mm_float2(hi, lo);
        }
        arr.upload(buf);
    }
}

void CommonCalcConstantPHForceKernel::downloadDfArray(ComputeArray& arr, vector<double>& out, int count) {
    out.resize(count);
    if (count == 0)
        return;
    if (cc.getUseDoublePrecision()) {
        vector<double> buf(arr.getSize());
        arr.download(buf);
        for (int i = 0; i < count; i++)
            out[i] = buf[i];
    }
    else {
        vector<mm_float2> buf(arr.getSize());
        arr.download(buf);
        for (int i = 0; i < count; i++)
            out[i] = static_cast<double>(buf[i].x) + static_cast<double>(buf[i].y);
    }
}

void CommonCalcConstantPHForceKernel::setDfArg(ComputeKernel kernel, int index, double value) {
    if (cc.getUseDoublePrecision()) {
        kernel->setArg(index, value);
    }
    else {
        float hi = static_cast<float>(value);
        float lo = static_cast<float>(value - static_cast<double>(hi));
        kernel->setArg(index, mm_float2(hi, lo));
    }
}

void CommonCalcConstantPHForceKernel::initialize(const System& system, const ConstantPHForce& force) {
    ContextSelector selector(cc);
    const int numParticles = system.getNumParticles();

    cc.setHasConstantPH(true);
    if (!cc.getElectrostaticPotential().isInitialized()) {
        cc.getElectrostaticPotential().initialize<unsigned long long>(cc, cc.getPaddedNumAtoms(), "electrostaticPotential");
        cc.clearBuffer(cc.getElectrostaticPotential());
        cc.addAutoclearBuffer(cc.getElectrostaticPotential());
    }
    if (!cc.getIsTitratableAtom().isInitialized()) {
        cc.getIsTitratableAtom().initialize<int>(cc, cc.getPaddedNumAtoms(), "isTitratableAtom");
        cc.clearBuffer(cc.getIsTitratableAtom());
    }

    pH = force.getPH();
    temperature = force.getTemperature();
    lambdaMass = force.getLambdaMass();
    thermostatTau = force.getThermostatTau();
    calibrationMode = force.isCalibrationMode();
    checkLambdaBounds = force.getCheckLambdaBounds();

    ConstantPHMath::initializeSystemState(force, numParticles, state);
    numCoords = static_cast<int>(state.coords.size());
    numTitratable = static_cast<int>(state.titratableAtoms.size());
    numConstraints = state.numConstraints;

    vector<int> isTit(cc.getPaddedNumAtoms(), 0);
    for (int origAtom : state.titratableAtoms)
        isTit[origAtom] = 1;
    cc.getIsTitratableAtom().upload(isTit);

    cc.addForce(new ForceInfo(state.particleToTitratableIndex));

    // Allocate & upload GPU buffers.
    rebuildParameterBuffers(true);

    // Initialize dynamic GPU state buffers.
    vector<double> initLam(numCoords), initVel(numCoords);
    for (int i = 0; i < numCoords; i++) {
        initLam[i] = state.coords[i].lambda;
        initVel[i] = state.coords[i].velocity;
    }
    bool unused = false;
    ensureDfArraySize(cc, lambdasDev, numCoords, "cphLambdas", unused);
    ensureDfArraySize(cc, oldLambdasDev, numCoords, "cphOldLambdas", unused);
    ensureDfArraySize(cc, velocitiesDev, numCoords, "cphVelocities", unused);
    ensureDfArraySize(cc, dvdlElecDev, numCoords, "cphDvdlElec", unused);
    ensureDfArraySize(cc, dvdlMMDev, numCoords, "cphDvdlMM", unused);
    ensureDfArraySize(cc, dvdlPHDev, numCoords, "cphDvdlPH", unused);
    ensureDfArraySize(cc, dvdlDwpDev, numCoords, "cphDvdlDwp", unused);
    ensureDfArraySize(cc, dvdlTotalDev, numCoords, "cphDvdlTotal", unused);
    ensureDfArraySize(cc, energyMMDev, numCoords, "cphEnergyMM", unused);
    ensureDfArraySize(cc, energyPHDev, numCoords, "cphEnergyPH", unused);
    ensureDfArraySize(cc, energyDwpDev, numCoords, "cphEnergyDwp", unused);
    ensureDfArraySize(cc, lambdaEnergiesOutDev, 4, "cphLambdaEnergiesOut", unused);
    ensureArraySize<int>(cc, boundsErrorDev, 1, "cphBoundsError", unused);
    ensureDfArraySize(cc, diffDev, numConstraints, "cphConstraintDiff", unused);
    ensureDfArraySize(cc, muDev, numConstraints, "cphConstraintMu", unused);

    uploadDfArray(lambdasDev, initLam);
    uploadDfArray(oldLambdasDev, initLam);
    uploadDfArray(velocitiesDev, initVel);
    cc.clearBuffer(dvdlElecDev);
    cc.clearBuffer(dvdlMMDev);
    cc.clearBuffer(dvdlPHDev);
    cc.clearBuffer(dvdlDwpDev);
    cc.clearBuffer(dvdlTotalDev);
    cc.clearBuffer(energyMMDev);
    cc.clearBuffer(energyPHDev);
    cc.clearBuffer(energyDwpDev);
    cc.clearBuffer(lambdaEnergiesOutDev);
    cc.clearBuffer(boundsErrorDev);

    cc.addReorderListener(new ReorderListener(cc, state, coordTermOrigAtoms, titratableAtomsDev, coordTermAtomsDev));

    // Compile GPU kernels.
    map<string, string> defines;
    defines["WORK_GROUP_SIZE"] = cc.intToString(workGroupSize);
    ComputeProgram program = cc.compileProgram(CommonKernelSources::constantPH, defines);
    reducePhiKernel = program->createKernel("reducePhiToDvdlElec");
    evalLambdaKernel = program->createKernel("evaluateLambdaForcesAndEnergies");
    reduceEnergyKernel = program->createKernel("reduceLambdaEnergies");
    leapfrogKernel = program->createKernel("stepLambdaLeapfrog");
    bussiKernel = program->createKernel("stepLambdaBussiThermostat");
    constraintDiffKernel = program->createKernel("computeConstraintDiff");
    constraintMuKernel = program->createKernel("computeConstraintMu");
    constraintApplyKernel = program->createKernel("applyConstraintCorrection");
    checkBoundsKernel = program->createKernel("checkLambdaBoundsKernel");
    computeChargesKernel = program->createKernel("computeTitratableCharges");

    // Push initial charges to NonbondedForce (or stash pending charges if NonbondedForce initializes later).
    currentCharges.assign(numParticles, 0.0);
    for (int i = 0; i < system.getNumForces(); i++) {
        const NonbondedForce* nbForce = dynamic_cast<const NonbondedForce*>(&system.getForce(i));
        if (nbForce != nullptr) {
            for (int p = 0; p < numParticles; p++) {
                double q = 0.0, sig = 0.0, eps = 0.0;
                nbForce->getParticleParameters(p, q, sig, eps);
                currentCharges[p] = q;
            }
            break;
        }
    }
    ConstantPHMath::computeAtomCharges(state, currentCharges);
    if (cc.getUpdateNonbondedChargesFromHostCallback())
        cc.getUpdateNonbondedChargesFromHostCallback()(currentCharges);
    else
        cc.getPendingNonbondedCharges() = currentCharges;

    cc.setFinalizeConstantPHPostPmeCallback([this]() {
        finalizePostPme();
    });
}

void CommonCalcConstantPHForceKernel::rebuildParameterBuffers(bool allocateBuffers) {
    bool resized = false;

    // 1. Coordinate metadata, DWP, pKa, and phi->dvdlElec reduction tables
    vector<mm_int4> coordMetaVec(max(1, numCoords), mm_int4(0, 1, 0, 0));
    vector<int> coordBufferMultVec(max(1, numCoords), 1);
    vector<double> coordRefPkaVec(max(1, numCoords), 0.0);
    vector<double> dwpParamsVec(max(1, 10 * numCoords), 0.0);
    vector<int> coordAtomOffsetVec(max(1, numCoords + 1), 0);
    coordTermOrigAtoms.clear();
    vector<double> coordTermChargeDiffVec;

    const vector<int>& order = cc.getAtomIndex();
    vector<int> invOrder(cc.getNumAtoms());
    for (int devIdx = 0; devIdx < cc.getNumAtoms(); devIdx++)
        invOrder[order[devIdx]] = devIdx;

    for (int k = 0; k < numCoords; k++) {
        const auto& c = state.coords[k];
        coordMetaVec[k] = mm_int4(c.firstCoordOfSite, c.numStatesInSite, c.stateIndexInSite, c.isBuffer ? 1 : 0);
        coordBufferMultVec[k] = c.bufferMultiplier;
        coordRefPkaVec[k] = c.refPka;
        for (int j = 0; j < 10; j++)
            dwpParamsVec[10 * k + j] = c.dwpParams[j];
        coordAtomOffsetVec[k] = static_cast<int>(coordTermOrigAtoms.size());
        const int nAtoms = static_cast<int>(c.chargeDiff.size());
        for (int copy = 0; copy < c.bufferMultiplier; copy++) {
            int offset = copy * nAtoms;
            for (int j = 0; j < nAtoms; j++) {
                coordTermOrigAtoms.push_back(c.atomIndices[offset + j]);
                coordTermChargeDiffVec.push_back(c.chargeDiff[j]);
            }
        }
    }
    coordAtomOffsetVec[numCoords] = static_cast<int>(coordTermOrigAtoms.size());

    vector<int> coordTermDevAtoms(max<size_t>(1, coordTermOrigAtoms.size()), 0);
    for (size_t i = 0; i < coordTermOrigAtoms.size(); i++)
        coordTermDevAtoms[i] = invOrder[coordTermOrigAtoms[i]];

    ensureArraySize<mm_int4>(cc, coordMetaDev, coordMetaVec.size(), "cphCoordMeta", resized);
    ensureArraySize<int>(cc, coordBufferMultDev, coordBufferMultVec.size(), "cphCoordBufferMult", resized);
    ensureDfArraySize(cc, coordRefPkaDev, coordRefPkaVec.size(), "cphCoordRefPka", resized);
    ensureDfArraySize(cc, dwpParamsDev, dwpParamsVec.size(), "cphDwpParams", resized);
    ensureArraySize<int>(cc, coordAtomOffsetDev, coordAtomOffsetVec.size(), "cphCoordAtomOffset", resized);
    ensureArraySize<int>(cc, coordTermAtomsDev, coordTermDevAtoms.size(), "cphCoordTermAtoms", resized);
    ensureDfArraySize(cc, coordTermChargeDiffDev, coordTermChargeDiffVec.size(), "cphCoordTermChargeDiff", resized);

    coordMetaDev.upload(coordMetaVec);
    coordBufferMultDev.upload(coordBufferMultVec);
    uploadDfArray(coordRefPkaDev, coordRefPkaVec);
    uploadDfArray(dwpParamsDev, dwpParamsVec);
    coordAtomOffsetDev.upload(coordAtomOffsetVec);
    coordTermAtomsDev.upload(coordTermDevAtoms);
    uploadDfArray(coordTermChargeDiffDev, coordTermChargeDiffVec);

    // 2. 1D and multisite calibration polynomial tables
    vector<int> poly1DOffsetVec(max(1, numCoords), 0);
    vector<int> poly1DCountVec(max(1, numCoords), 0);
    vector<double> poly1DCoeffsVec;

    vector<int> multiDvdlTermOffsetVec(max(1, numCoords), 0);
    vector<int> multiDvdlTermCountVec(max(1, numCoords), 0);
    vector<double> multiDvdlTermCoeffsVec;
    vector<int> multiDvdlTermVarStartVec;
    vector<int> multiDvdlTermVarEndVec;

    vector<int> multiEnergyTermOffsetVec(max(1, numCoords), 0);
    vector<int> multiEnergyTermCountVec(max(1, numCoords), 0);
    vector<int> multiEnergyTermCoordKVec;
    vector<double> multiEnergyTermCoeffDiffVec;
    vector<double> multiEnergyTermInvDegPlus1Vec;
    vector<int> multiEnergyTermVarStartVec;
    vector<int> multiEnergyTermVarEndVec;

    vector<int> multiPolyVarCoordVec;
    vector<int> multiPolyVarExpVec;

    auto appendMonomialVars = [&](int firstCoord, const vector<int>& expVec, int& varStart, int& varEnd) {
        varStart = static_cast<int>(multiPolyVarCoordVec.size());
        for (size_t v = 0; v < expVec.size(); v++) {
            if (expVec[v] > 0) {
                multiPolyVarCoordVec.push_back(firstCoord + static_cast<int>(v));
                multiPolyVarExpVec.push_back(expVec[v]);
            }
        }
        varEnd = static_cast<int>(multiPolyVarCoordVec.size());
    };

    for (int k = 0; k < numCoords; k++) {
        const auto& c = state.coords[k];
        if (state.useMultiStateConstraints && c.numStatesInSite > 1) {
            const int K = c.numStatesInSite;
            const int numVars = K - 1;

            // dvdl terms for coordinate k
            multiDvdlTermOffsetVec[k] = static_cast<int>(multiDvdlTermCoeffsVec.size());
            if (!c.dvdlCoeffs.empty() && c.maxPolyDegree >= 0) {
                size_t coeffIdx = 0;
                for (int deg = c.maxPolyDegree; deg >= 0; deg--) {
                    vector<int> cur(numVars, 0);
                    vector<vector<int>> exps;
                    buildMonomialExponents(0, numVars, deg, cur, exps);
                    for (const auto& expVec : exps) {
                        if (coeffIdx >= c.dvdlCoeffs.size())
                            break;
                        double coeff = c.dvdlCoeffs[coeffIdx++];
                        if (coeff != 0.0) {
                            int vStart = 0, vEnd = 0;
                            appendMonomialVars(c.firstCoordOfSite, expVec, vStart, vEnd);
                            multiDvdlTermCoeffsVec.push_back(coeff);
                            multiDvdlTermVarStartVec.push_back(vStart);
                            multiDvdlTermVarEndVec.push_back(vEnd);
                        }
                    }
                }
            }
            multiDvdlTermCountVec[k] = static_cast<int>(multiDvdlTermCoeffsVec.size()) - multiDvdlTermOffsetVec[k];

            // Energy terms assigned once to stateIndexInSite == 0
            multiEnergyTermOffsetVec[k] = static_cast<int>(multiEnergyTermCoordKVec.size());
            if (c.stateIndexInSite == 0) {
                int maxDeg = -1;
                for (int s = 0; s < K; s++)
                    maxDeg = max(maxDeg, state.coords[c.firstCoordOfSite + s].maxPolyDegree);
                if (maxDeg >= 0) {
                    vector<size_t> coeffOffset(K, 0);
                    const auto& lastCoord = state.coords[c.firstCoordOfSite + (K - 1)];
                    for (int p = maxDeg; p >= 0; p--) {
                        vector<int> cur(numVars, 0);
                        vector<vector<int>> exps;
                        buildMonomialExponents(0, numVars, p, cur, exps);
                        const size_t nComps = exps.size();
                        const bool hasLast = (lastCoord.maxPolyDegree >= p && coeffOffset[K - 1] + nComps <= lastCoord.dvdlCoeffs.size());
                        for (int s = 0; s < K - 1; s++) {
                            const auto& ck = state.coords[c.firstCoordOfSite + s];
                            const bool hasCk = (ck.maxPolyDegree >= p && coeffOffset[s] + nComps <= ck.dvdlCoeffs.size());
                            for (size_t m = 0; m < nComps; m++) {
                                double cK = hasCk ? ck.dvdlCoeffs[coeffOffset[s] + m] : 0.0;
                                double cLast = hasLast ? lastCoord.dvdlCoeffs[coeffOffset[K - 1] + m] : 0.0;
                                double coeffDiff = cLast - cK;
                                if (coeffDiff != 0.0) {
                                    int vStart = 0, vEnd = 0;
                                    appendMonomialVars(c.firstCoordOfSite, exps[m], vStart, vEnd);
                                    multiEnergyTermCoordKVec.push_back(c.firstCoordOfSite + s);
                                    multiEnergyTermCoeffDiffVec.push_back(coeffDiff);
                                    multiEnergyTermInvDegPlus1Vec.push_back(1.0 / static_cast<double>(p + 1));
                                    multiEnergyTermVarStartVec.push_back(vStart);
                                    multiEnergyTermVarEndVec.push_back(vEnd);
                                }
                            }
                            if (hasCk)
                                coeffOffset[s] += nComps;
                        }
                        if (hasLast)
                            coeffOffset[K - 1] += nComps;
                    }
                }
            }
            multiEnergyTermCountVec[k] = static_cast<int>(multiEnergyTermCoordKVec.size()) - multiEnergyTermOffsetVec[k];
        }
        else {
            poly1DOffsetVec[k] = static_cast<int>(poly1DCoeffsVec.size());
            poly1DCountVec[k] = static_cast<int>(c.dvdlCoeffs.size());
            poly1DCoeffsVec.insert(poly1DCoeffsVec.end(), c.dvdlCoeffs.begin(), c.dvdlCoeffs.end());
        }
    }

    ensureArraySize<int>(cc, poly1DOffsetDev, poly1DOffsetVec.size(), "cphPoly1DOffset", resized);
    ensureArraySize<int>(cc, poly1DCountDev, poly1DCountVec.size(), "cphPoly1DCount", resized);
    ensureDfArraySize(cc, poly1DCoeffsDev, poly1DCoeffsVec.size(), "cphPoly1DCoeffs", resized);
    ensureArraySize<int>(cc, multiDvdlTermOffsetDev, multiDvdlTermOffsetVec.size(), "cphMultiDvdlOffset", resized);
    ensureArraySize<int>(cc, multiDvdlTermCountDev, multiDvdlTermCountVec.size(), "cphMultiDvdlCount", resized);
    ensureDfArraySize(cc, multiDvdlTermCoeffsDev, multiDvdlTermCoeffsVec.size(), "cphMultiDvdlCoeffs", resized);
    ensureArraySize<int>(cc, multiDvdlTermVarStartDev, max<size_t>(1, multiDvdlTermVarStartVec.size()), "cphMultiDvdlVarStart", resized);
    ensureArraySize<int>(cc, multiDvdlTermVarEndDev, max<size_t>(1, multiDvdlTermVarEndVec.size()), "cphMultiDvdlVarEnd", resized);
    ensureArraySize<int>(cc, multiEnergyTermOffsetDev, multiEnergyTermOffsetVec.size(), "cphMultiEnergyOffset", resized);
    ensureArraySize<int>(cc, multiEnergyTermCountDev, multiEnergyTermCountVec.size(), "cphMultiEnergyCount", resized);
    ensureArraySize<int>(cc, multiEnergyTermCoordKDev, max<size_t>(1, multiEnergyTermCoordKVec.size()), "cphMultiEnergyCoordK", resized);
    ensureDfArraySize(cc, multiEnergyTermCoeffDiffDev, multiEnergyTermCoeffDiffVec.size(), "cphMultiEnergyCoeffDiff", resized);
    ensureDfArraySize(cc, multiEnergyTermInvDegPlus1Dev, multiEnergyTermInvDegPlus1Vec.size(), "cphMultiEnergyInvDeg", resized);
    ensureArraySize<int>(cc, multiEnergyTermVarStartDev, max<size_t>(1, multiEnergyTermVarStartVec.size()), "cphMultiEnergyVarStart", resized);
    ensureArraySize<int>(cc, multiEnergyTermVarEndDev, max<size_t>(1, multiEnergyTermVarEndVec.size()), "cphMultiEnergyVarEnd", resized);
    ensureArraySize<int>(cc, multiPolyVarCoordDev, max<size_t>(1, multiPolyVarCoordVec.size()), "cphMultiPolyVarCoord", resized);
    ensureArraySize<int>(cc, multiPolyVarExpDev, max<size_t>(1, multiPolyVarExpVec.size()), "cphMultiPolyVarExp", resized);

    poly1DOffsetDev.upload(poly1DOffsetVec);
    poly1DCountDev.upload(poly1DCountVec);
    uploadDfArray(poly1DCoeffsDev, poly1DCoeffsVec);
    multiDvdlTermOffsetDev.upload(multiDvdlTermOffsetVec);
    multiDvdlTermCountDev.upload(multiDvdlTermCountVec);
    uploadDfArray(multiDvdlTermCoeffsDev, multiDvdlTermCoeffsVec);
    if (multiDvdlTermVarStartVec.empty()) {
        multiDvdlTermVarStartVec.push_back(0);
        multiDvdlTermVarEndVec.push_back(0);
    }
    multiDvdlTermVarStartDev.upload(multiDvdlTermVarStartVec);
    multiDvdlTermVarEndDev.upload(multiDvdlTermVarEndVec);
    multiEnergyTermOffsetDev.upload(multiEnergyTermOffsetVec);
    multiEnergyTermCountDev.upload(multiEnergyTermCountVec);
    if (multiEnergyTermCoordKVec.empty()) {
        multiEnergyTermCoordKVec.push_back(0);
        multiEnergyTermVarStartVec.push_back(0);
        multiEnergyTermVarEndVec.push_back(0);
    }
    multiEnergyTermCoordKDev.upload(multiEnergyTermCoordKVec);
    uploadDfArray(multiEnergyTermCoeffDiffDev, multiEnergyTermCoeffDiffVec);
    uploadDfArray(multiEnergyTermInvDegPlus1Dev, multiEnergyTermInvDegPlus1Vec);
    multiEnergyTermVarStartDev.upload(multiEnergyTermVarStartVec);
    multiEnergyTermVarEndDev.upload(multiEnergyTermVarEndVec);
    if (multiPolyVarCoordVec.empty()) {
        multiPolyVarCoordVec.push_back(0);
        multiPolyVarExpVec.push_back(0);
    }
    multiPolyVarCoordDev.upload(multiPolyVarCoordVec);
    multiPolyVarExpDev.upload(multiPolyVarExpVec);

    // 3. Per-titratable-atom charge mapping tables
    vector<int> titAtomsDevVec(max(1, numTitratable), 0);
    vector<mm_int4> titSiteMetaVec(max(1, numTitratable), mm_int4(0, 0, 0, 0));
    vector<double> titState0ChargeVec(max(1, numTitratable), 0.0);
    vector<double> titStateBChargesVec;

    for (int cIdx = 0; cIdx < numCoords;) {
        const auto& firstCoord = state.coords[cIdx];
        const int K = firstCoord.numStatesInSite;
        const int nAtoms = static_cast<int>(firstCoord.chargeA.size());
        for (int copy = 0; copy < firstCoord.bufferMultiplier; copy++) {
            const int offset = copy * nAtoms;
            for (int j = 0; j < nAtoms; j++) {
                int origAtom = firstCoord.atomIndices[offset + j];
                int tIdx = state.particleToTitratableIndex[origAtom];
                titAtomsDevVec[tIdx] = invOrder[origAtom];
                int bOffset = static_cast<int>(titStateBChargesVec.size());
                titSiteMetaVec[tIdx] = mm_int4(firstCoord.firstCoordOfSite, K, bOffset, 0);
                titState0ChargeVec[tIdx] = firstCoord.chargeA[j];
                for (int k = 0; k < K; k++)
                    titStateBChargesVec.push_back(state.coords[cIdx + k].chargeB[j]);
            }
        }
        cIdx += K;
    }

    ensureArraySize<int>(cc, titratableAtomsDev, titAtomsDevVec.size(), "cphTitratableAtoms", resized);
    if (!titratableChargesDev.isInitialized())
        titratableChargesDev.initialize(cc, max(1, numTitratable), cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float), "cphTitratableCharges");
    ensureArraySize<mm_int4>(cc, titratableSiteMetaDev, titSiteMetaVec.size(), "cphTitratableSiteMeta", resized);
    ensureDfArraySize(cc, titratableState0ChargeDev, titState0ChargeVec.size(), "cphTitratableState0Charge", resized);
    ensureDfArraySize(cc, titratableStateBChargesDev, titStateBChargesVec.size(), "cphTitratableStateBCharges", resized);

    titratableAtomsDev.upload(titAtomsDevVec);
    titratableSiteMetaDev.upload(titSiteMetaVec);
    uploadDfArray(titratableState0ChargeDev, titState0ChargeVec);
    uploadDfArray(titratableStateBChargesDev, titStateBChargesVec);

    // 4. Constraint matrices (only uploaded at initialize or if present)
    if (allocateBuffers) {
        ensureDfArraySize(cc, CDev, state.C.size(), "cphConstraintC", resized);
        ensureDfArraySize(cc, C0Dev, state.C0.size(), "cphConstraintC0", resized);
        ensureDfArraySize(cc, AinvDev, state.A_inv.size(), "cphConstraintAinv", resized);
        uploadDfArray(CDev, state.C);
        uploadDfArray(C0Dev, state.C0);
        uploadDfArray(AinvDev, state.A_inv);
    }

    if (!allocateBuffers && resized && hasInitializedKernels) {
        // Rebind all array arguments if any ComputeArray was resized
        hasInitializedKernels = false;
        // Recreate argument bindings via setArg instead of addArg:
        // Note: OpenMM ComputeKernel does not reset addArg count, so we update array args directly via setArg!
        evalLambdaKernel->setArg(9, coordRefPkaDev);
        evalLambdaKernel->setArg(10, dwpParamsDev);
        evalLambdaKernel->setArg(11, poly1DOffsetDev);
        evalLambdaKernel->setArg(12, poly1DCountDev);
        evalLambdaKernel->setArg(13, poly1DCoeffsDev);
        evalLambdaKernel->setArg(14, multiDvdlTermOffsetDev);
        evalLambdaKernel->setArg(15, multiDvdlTermCountDev);
        evalLambdaKernel->setArg(16, multiDvdlTermCoeffsDev);
        evalLambdaKernel->setArg(17, multiDvdlTermVarStartDev);
        evalLambdaKernel->setArg(18, multiDvdlTermVarEndDev);
        evalLambdaKernel->setArg(19, multiEnergyTermOffsetDev);
        evalLambdaKernel->setArg(20, multiEnergyTermCountDev);
        evalLambdaKernel->setArg(21, multiEnergyTermCoordKDev);
        evalLambdaKernel->setArg(22, multiEnergyTermCoeffDiffDev);
        evalLambdaKernel->setArg(23, multiEnergyTermInvDegPlus1Dev);
        evalLambdaKernel->setArg(24, multiEnergyTermVarStartDev);
        evalLambdaKernel->setArg(25, multiEnergyTermVarEndDev);
        evalLambdaKernel->setArg(26, multiPolyVarCoordDev);
        evalLambdaKernel->setArg(27, multiPolyVarExpDev);

        reducePhiKernel->setArg(2, coordAtomOffsetDev);
        reducePhiKernel->setArg(3, coordTermAtomsDev);
        reducePhiKernel->setArg(4, coordTermChargeDiffDev);

        computeChargesKernel->setArg(1, titratableSiteMetaDev);
        computeChargesKernel->setArg(2, titratableState0ChargeDev);
        computeChargesKernel->setArg(3, titratableStateBChargesDev);
        hasInitializedKernels = true;
    }
}

void CommonCalcConstantPHForceKernel::ensureKernelArgsBound() {
    if (hasInitializedKernels)
        return;
    hasInitializedKernels = true;

    reducePhiKernel->addArg(numCoords);
    reducePhiKernel->addArg(cc.getElectrostaticPotential());
    reducePhiKernel->addArg(coordAtomOffsetDev);
    reducePhiKernel->addArg(coordTermAtomsDev);
    reducePhiKernel->addArg(coordTermChargeDiffDev);
    reducePhiKernel->addArg(dvdlElecDev);

    evalLambdaKernel->addArg(numCoords);
    evalLambdaKernel->addArg();
    evalLambdaKernel->addArg();
    evalLambdaKernel->addArg();
    evalLambdaKernel->addArg();
    evalLambdaKernel->addArg(lambdasDev);
    evalLambdaKernel->addArg(dvdlElecDev);
    evalLambdaKernel->addArg(coordMetaDev);
    evalLambdaKernel->addArg(coordBufferMultDev);
    evalLambdaKernel->addArg(coordRefPkaDev);
    evalLambdaKernel->addArg(dwpParamsDev);
    evalLambdaKernel->addArg(poly1DOffsetDev);
    evalLambdaKernel->addArg(poly1DCountDev);
    evalLambdaKernel->addArg(poly1DCoeffsDev);
    evalLambdaKernel->addArg(multiDvdlTermOffsetDev);
    evalLambdaKernel->addArg(multiDvdlTermCountDev);
    evalLambdaKernel->addArg(multiDvdlTermCoeffsDev);
    evalLambdaKernel->addArg(multiDvdlTermVarStartDev);
    evalLambdaKernel->addArg(multiDvdlTermVarEndDev);
    evalLambdaKernel->addArg(multiEnergyTermOffsetDev);
    evalLambdaKernel->addArg(multiEnergyTermCountDev);
    evalLambdaKernel->addArg(multiEnergyTermCoordKDev);
    evalLambdaKernel->addArg(multiEnergyTermCoeffDiffDev);
    evalLambdaKernel->addArg(multiEnergyTermInvDegPlus1Dev);
    evalLambdaKernel->addArg(multiEnergyTermVarStartDev);
    evalLambdaKernel->addArg(multiEnergyTermVarEndDev);
    evalLambdaKernel->addArg(multiPolyVarCoordDev);
    evalLambdaKernel->addArg(multiPolyVarExpDev);
    evalLambdaKernel->addArg(dvdlMMDev);
    evalLambdaKernel->addArg(dvdlPHDev);
    evalLambdaKernel->addArg(dvdlDwpDev);
    evalLambdaKernel->addArg(dvdlTotalDev);
    evalLambdaKernel->addArg(energyMMDev);
    evalLambdaKernel->addArg(energyPHDev);
    evalLambdaKernel->addArg(energyDwpDev);

    reduceEnergyKernel->addArg(numCoords);
    reduceEnergyKernel->addArg();
    reduceEnergyKernel->addArg(energyMMDev);
    reduceEnergyKernel->addArg(energyPHDev);
    reduceEnergyKernel->addArg(energyDwpDev);
    reduceEnergyKernel->addArg(lambdaEnergiesOutDev);
    reduceEnergyKernel->addArg(cc.getEnergyBuffer());

    leapfrogKernel->addArg(numCoords);
    leapfrogKernel->addArg();
    leapfrogKernel->addArg();
    leapfrogKernel->addArg(coordBufferMultDev);
    leapfrogKernel->addArg(dvdlElecDev);
    leapfrogKernel->addArg(dvdlMMDev);
    leapfrogKernel->addArg(dvdlPHDev);
    leapfrogKernel->addArg(dvdlDwpDev);
    leapfrogKernel->addArg(dvdlTotalDev);
    leapfrogKernel->addArg(lambdasDev);
    leapfrogKernel->addArg(oldLambdasDev);
    leapfrogKernel->addArg(velocitiesDev);

    bussiKernel->addArg(numCoords);
    bussiKernel->addArg();
    bussiKernel->addArg();
    bussiKernel->addArg();
    bussiKernel->addArg();
    bussiKernel->addArg();
    bussiKernel->addArg();
    bussiKernel->addArg();
    bussiKernel->addArg(lambdasDev);
    bussiKernel->addArg(oldLambdasDev);
    bussiKernel->addArg(velocitiesDev);

    constraintDiffKernel->addArg(numConstraints);
    constraintDiffKernel->addArg(numCoords);
    constraintDiffKernel->addArg(CDev);
    constraintDiffKernel->addArg(C0Dev);
    constraintDiffKernel->addArg(lambdasDev);
    constraintDiffKernel->addArg(diffDev);

    constraintMuKernel->addArg(numConstraints);
    constraintMuKernel->addArg(AinvDev);
    constraintMuKernel->addArg(diffDev);
    constraintMuKernel->addArg(muDev);

    constraintApplyKernel->addArg(numCoords);
    constraintApplyKernel->addArg(numConstraints);
    constraintApplyKernel->addArg();
    constraintApplyKernel->addArg(CDev);
    constraintApplyKernel->addArg(muDev);
    constraintApplyKernel->addArg(oldLambdasDev);
    constraintApplyKernel->addArg(lambdasDev);
    constraintApplyKernel->addArg(velocitiesDev);

    checkBoundsKernel->addArg(numCoords);
    checkBoundsKernel->addArg(lambdasDev);
    checkBoundsKernel->addArg(boundsErrorDev);

    computeChargesKernel->addArg(numTitratable);
    computeChargesKernel->addArg(titratableSiteMetaDev);
    computeChargesKernel->addArg(titratableState0ChargeDev);
    computeChargesKernel->addArg(titratableStateBChargesDev);
    computeChargesKernel->addArg(lambdasDev);
    computeChargesKernel->addArg(titratableChargesDev);
}

double CommonCalcConstantPHForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    cc.setConstantPHComputedThisStep(true);
    if (includeEnergy && !calibrationMode)
        cc.setConstantPHIncludeEnergy(true);
    return 0.0;
}

void CommonCalcConstantPHForceKernel::finalizePostPme() {
    if (numCoords == 0)
        return;
    ContextSelector selector(cc);
    ensureKernelArgsBound();
    if (cc.getNonbondedComputedThisStep())
        reducePhiKernel->execute(numCoords);

    const double kBTln10 = CPH_BOLTZ * temperature * std::log(10.0);
    evalLambdaKernel->setArg(1, state.useMultiStateConstraints ? 1 : 0);
    evalLambdaKernel->setArg(2, calibrationMode ? 1 : 0);
    setDfArg(evalLambdaKernel, 3, pH);
    setDfArg(evalLambdaKernel, 4, kBTln10);
    evalLambdaKernel->execute(numCoords);

    const int addToEnergyBuffer = (cc.getConstantPHIncludeEnergy() && !calibrationMode) ? 1 : 0;
    reduceEnergyKernel->setArg(1, addToEnergyBuffer);
    reduceEnergyKernel->execute(workGroupSize, workGroupSize);
}

void CommonCalcConstantPHForceKernel::postStepUpdate(ContextImpl& context) {
    const double dt = context.getIntegrator().getStepSize();
    if (calibrationMode || numCoords == 0 || dt <= 0.0)
        return;
    if (lambdaMass <= 0.0)
        throw OpenMMException("ConstantPHForce: lambdaMass must be positive for lambda dynamics.");

    ContextSelector selector(cc);
    ensureKernelArgsBound();

    // 1. Leap-frog velocity & position update
    setDfArg(leapfrogKernel, 1, dt);
    setDfArg(leapfrogKernel, 2, lambdaMass);
    leapfrogKernel->execute(numCoords);

    // 2. Collective Bussi V-rescale thermostat
    if (thermostatTau > 0.0) {
        const int Nf = numCoords - state.numMultiStateConstraints - state.numChargeConstraints;
        if (Nf > 0) {
            const double factor = std::exp(-dt / thermostatTau);
            const double ekinRef = 0.5 * Nf * CPH_BOLTZ * temperature;
            std::normal_distribution<double> normalDist(0.0, 1.0);
            const double r1 = normalDist(state.rng);
            double sumR2 = 0.0;
            for (int j = 1; j < Nf; j++) {
                const double r = normalDist(state.rng);
                sumR2 += r * r;
            }
            setDfArg(bussiKernel, 1, dt);
            setDfArg(bussiKernel, 2, lambdaMass);
            setDfArg(bussiKernel, 3, factor);
            setDfArg(bussiKernel, 4, ekinRef);
            setDfArg(bussiKernel, 5, 1.0 / static_cast<double>(Nf));
            setDfArg(bussiKernel, 6, r1);
            setDfArg(bussiKernel, 7, sumR2);
            bussiKernel->execute(workGroupSize, workGroupSize);
        }
    }

    // 3. Linear constraint projection (multisite + charge neutrality)
    if (numConstraints > 0) {
        constraintDiffKernel->execute(numConstraints);
        constraintMuKernel->execute(numConstraints);
        setDfArg(constraintApplyKernel, 2, 1.0 / dt);
        constraintApplyKernel->execute(numCoords);
    }

    // 4. Bounds check (checked on host accessors to keep MD loop zero-sync)
    if (checkLambdaBounds)
        checkBoundsKernel->execute(numCoords);

    // 5. Compute titratable charges and scatter directly into NonbondedForce on GPU
    if (numTitratable > 0) {
        computeChargesKernel->execute(numTitratable);
        if (cc.getUpdateNonbondedFromGpuTitratableChargesCallback())
            cc.getUpdateNonbondedFromGpuTitratableChargesCallback()(titratableAtomsDev, titratableChargesDev, numTitratable);
    }
}

void CommonCalcConstantPHForceKernel::checkGpuBoundsError() {
    if (!checkLambdaBounds || numCoords == 0)
        return;
    vector<int> errFlag(1, 0);
    boundsErrorDev.download(errFlag);
    if (errFlag[0] != 0) {
        int coordIdx = errFlag[0] - 1;
        vector<double> lams;
        downloadDfArray(lambdasDev, lams, numCoords);
        cc.clearBuffer(boundsErrorDev);
        std::ostringstream msg;
        msg << "ConstantPHForce: Lambda coordinate " << coordIdx;
        if (coordIdx >= 0 && coordIdx < numCoords)
            msg << " (site " << state.coords[coordIdx].siteIndex << ") left parameterized bounds (-0.15, 1.15) with value " << lams[coordIdx] << ".";
        else
            msg << " left parameterized bounds (-0.15, 1.15).";
        throw OpenMMException(msg.str());
    }
}

void CommonCalcConstantPHForceKernel::copyParametersToContext(ContextImpl& context, const ConstantPHForce& force) {
    if (force.getNumLambdaCoordinates() != numCoords)
        throw OpenMMException("ConstantPHForce::updateParametersInContext: The number of lambda coordinates has changed.");

    pH = force.getPH();
    temperature = force.getTemperature();
    lambdaMass = force.getLambdaMass();
    thermostatTau = force.getThermostatTau();
    calibrationMode = force.isCalibrationMode();
    checkLambdaBounds = force.getCheckLambdaBounds();
    if (!calibrationMode && lambdaMass <= 0.0)
        throw OpenMMException("ConstantPHForce: lambdaMass must be positive for non-calibration simulations.");

    const int numSites = force.getNumSites();
    int cIdx = 0;
    for (int siteIdx = 0; siteIdx < numSites; siteIdx++) {
        int typeIndex = 0;
        vector<int> particles;
        vector<double> initialLambdas;
        double barrier = 0.0;
        int chargeConstraintGroup = 0;
        bool isBuffer = false;
        int bufferMultiplier = 1;
        force.getSiteParameters(siteIdx, typeIndex, particles, initialLambdas,
                                barrier, chargeConstraintGroup, isBuffer, bufferMultiplier);

        string typeName;
        int numStates = 1;
        vector<double> state0Charges;
        force.getGroupTypeParameters(typeIndex, typeName, numStates, state0Charges);

        if (cIdx + numStates > numCoords)
            throw OpenMMException("ConstantPHForce::updateParametersInContext: Site layout has changed.");

        std::array<double, 10> siteDwp{};
        if (!isBuffer) {
            if (state.coords[cIdx].barrier != barrier || state.coords[cIdx].isBuffer)
                siteDwp = ConstantPHMath::initLambdaDwp(barrier);
            else
                siteDwp = state.coords[cIdx].dwpParams;
        }

        for (int k = 0; k < numStates; k++) {
            auto& coord = state.coords[cIdx];
            if (coord.siteIndex != siteIdx || coord.numStatesInSite != numStates || coord.atomIndices != particles)
                throw OpenMMException("ConstantPHForce::updateParametersInContext: Site particles or state count cannot be changed.");

            vector<double> chargesB;
            double refPka = 0.0;
            vector<double> dvdlCoeffs;
            force.getGroupTypeStateParameters(typeIndex, k, chargesB, refPka, dvdlCoeffs);
            if (chargesB.size() != state0Charges.size())
                throw OpenMMException("ConstantPHForce::updateParametersInContext: State charges size mismatch.");

            coord.barrier = isBuffer ? 0.0 : barrier;
            coord.dwpParams = siteDwp;
            coord.refPka = isBuffer ? pH : refPka;
            coord.dvdlCoeffs = dvdlCoeffs;
            if (state.useMultiStateConstraints && numStates > 1)
                coord.maxPolyDegree = ConstantPHMath::computeMultisiteMaxPolyDegree(numStates - 1, static_cast<int>(dvdlCoeffs.size()));
            else
                coord.maxPolyDegree = static_cast<int>(dvdlCoeffs.size()) - 1;
            coord.chargeA = state0Charges;
            coord.chargeB = chargesB;
            coord.chargeDiff.resize(state0Charges.size());
            for (size_t j = 0; j < state0Charges.size(); j++)
                coord.chargeDiff[j] = chargesB[j] - state0Charges[j];

            cIdx++;
        }
    }

    ContextSelector selector(cc);
    if (numCoords > 0) {
        vector<double> liveLambdas;
        downloadDfArray(lambdasDev, liveLambdas, numCoords);
        for (int i = 0; i < numCoords; i++)
            state.coords[i].lambda = liveLambdas[i];
    }
    rebuildParameterBuffers(false);
    ConstantPHMath::computeAtomCharges(state, currentCharges);
    if (cc.getUpdateNonbondedChargesFromHostCallback())
        cc.getUpdateNonbondedChargesFromHostCallback()(currentCharges);
}

void CommonCalcConstantPHForceKernel::getLambdas(ContextImpl& context, vector<double>& lambdas) {
    ContextSelector selector(cc);
    checkGpuBoundsError();
    downloadDfArray(lambdasDev, lambdas, numCoords);
}

void CommonCalcConstantPHForceKernel::setLambdas(ContextImpl& context, const vector<double>& lambdas) {
    if (static_cast<int>(lambdas.size()) != numCoords)
        throw OpenMMException("ConstantPHForce::setLambdas: Vector size does not match number of lambda coordinates.");
    ContextSelector selector(cc);
    for (int i = 0; i < numCoords; i++) {
        state.coords[i].lambda = lambdas[i];
        state.coords[i].oldLambda = lambdas[i];
    }
    if (numCoords > 0) {
        uploadDfArray(lambdasDev, lambdas);
        uploadDfArray(oldLambdasDev, lambdas);
        cc.clearBuffer(boundsErrorDev);
    }
    ConstantPHMath::computeAtomCharges(state, currentCharges);
    if (cc.getUpdateNonbondedChargesFromHostCallback())
        cc.getUpdateNonbondedChargesFromHostCallback()(currentCharges);
}

void CommonCalcConstantPHForceKernel::getLambdaVelocities(ContextImpl& context, vector<double>& velocities) {
    ContextSelector selector(cc);
    checkGpuBoundsError();
    downloadDfArray(velocitiesDev, velocities, numCoords);
}

void CommonCalcConstantPHForceKernel::setLambdaVelocities(ContextImpl& context, const vector<double>& velocities) {
    if (static_cast<int>(velocities.size()) != numCoords)
        throw OpenMMException("ConstantPHForce::setLambdaVelocities: Vector size does not match number of lambda coordinates.");
    ContextSelector selector(cc);
    for (int i = 0; i < numCoords; i++)
        state.coords[i].velocity = velocities[i];
    if (numCoords > 0)
        uploadDfArray(velocitiesDev, velocities);
}

void CommonCalcConstantPHForceKernel::getDvdl(ContextImpl& context, vector<double>& dvdl) {
    ContextSelector selector(cc);
    checkGpuBoundsError();
    downloadDfArray(dvdlTotalDev, dvdl, numCoords);
}

void CommonCalcConstantPHForceKernel::getDvdlComponents(ContextImpl& context,
                                                       vector<double>& dvdlElec,
                                                       vector<double>& dvdlMM,
                                                       vector<double>& dvdlPH,
                                                       vector<double>& dvdlDwp) {
    ContextSelector selector(cc);
    checkGpuBoundsError();
    downloadDfArray(dvdlElecDev, dvdlElec, numCoords);
    downloadDfArray(dvdlMMDev, dvdlMM, numCoords);
    downloadDfArray(dvdlPHDev, dvdlPH, numCoords);
    downloadDfArray(dvdlDwpDev, dvdlDwp, numCoords);
}

void CommonCalcConstantPHForceKernel::getLambdaPotentialEnergies(ContextImpl& context,
                                                                double& energyMM,
                                                                double& energyPH,
                                                                double& energyDwp) {
    ContextSelector selector(cc);
    checkGpuBoundsError();
    vector<double> vals;
    downloadDfArray(lambdaEnergiesOutDev, vals, 3);
    energyMM = vals[0];
    energyPH = vals[1];
    energyDwp = vals[2];
}

void CommonCalcConstantPHForceKernel::getElectrostaticPotentials(ContextImpl& context, vector<double>& potentials) {
    ContextSelector selector(cc);
    const int numAtoms = cc.getNumAtoms();
    vector<unsigned long long> raw(cc.getPaddedNumAtoms(), 0);
    cc.getElectrostaticPotential().download(raw);
    const vector<int>& order = cc.getAtomIndex();
    potentials.assign(numAtoms, 0.0);
    const double scale = 1.0 / static_cast<double>(0x100000000LL);
    for (int devIdx = 0; devIdx < numAtoms; devIdx++) {
        long long signedVal = static_cast<long long>(raw[devIdx]);
        potentials[order[devIdx]] = static_cast<double>(signedVal) * scale;
    }
}
