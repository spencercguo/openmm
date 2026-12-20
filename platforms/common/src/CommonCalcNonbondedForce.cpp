/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2008-2025 Stanford University and the Authors.      *
 * Authors: Peter Eastman                                                     *
 * Contributors:                                                              *
 *                                                                            *
 * This program is free software: you can redistribute it and/or modify       *
 * it under the terms of the GNU Lesser General Public License as published   *
 * by the Free Software Foundation, either version 3 of the License, or       *
 * (at your option) any later version.                                        *
 *                                                                            *
 * This program is distributed in the hope that it will be useful,            *
 * but WITHOUT ANY WARRANTY; without even the implied warranty of             *
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the              *
 * GNU Lesser General Public License for more details.                        *
 *                                                                            *
 * You should have received a copy of the GNU Lesser General Public License   *
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.      *
 * -------------------------------------------------------------------------- */

#include "openmm/Context.h"
#include "openmm/ConstantPHForce.h"
#include "openmm/internal/NonbondedForceImpl.h"
#include "openmm/common/BondedUtilities.h"
#include "openmm/common/CommonCalcNonbondedForce.h"
#include "openmm/common/CommonKernelUtilities.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/common/NonbondedUtilities.h"
#include "CommonKernelSources.h"
#include "SimTKOpenMMRealType.h"
#include <algorithm>
#include <assert.h>
#include <cmath>
#include <iterator>
#include <set>

using namespace OpenMM;
using namespace std;

class CommonCalcNonbondedForceKernel::ForceInfo : public ComputeForceInfo {
public:
    ForceInfo(const NonbondedForce& force, const map<pair<int, int>, double>& scaled14ScaleMap) : force(force), scaled14ScaleMap(scaled14ScaleMap) {
        particleOffset.resize(force.getNumParticles(), -1);
        exceptionOffset.resize(force.getNumExceptions(), -1);
        for (int i = 0; i < force.getNumParticleParameterOffsets(); i++) {
            string parameter;
            int particleIndex;
            double chargeScale, sigmaScale, epsilonScale;
            force.getParticleParameterOffset(i, parameter, particleIndex, chargeScale, sigmaScale, epsilonScale);
            particleOffset[particleIndex] = i;
        }
        for (int i = 0; i < force.getNumExceptionParameterOffsets(); i++) {
            string parameter;
            int exceptionIndex;
            double chargeProdScale, sigmaScale, epsilonScale;
            force.getExceptionParameterOffset(i, parameter, exceptionIndex, chargeProdScale, sigmaScale, epsilonScale);
            exceptionOffset[exceptionIndex] = i;
        }
    }
    bool areParticlesIdentical(int particle1, int particle2) {
        if (particleOffset[particle1] != -1 || particleOffset[particle2] != -1) {
            if (particleOffset[particle1] == -1 || particleOffset[particle2] == -1)
                return false;
            string parameter1, parameter2;
            int particleIndex1, particleIndex2;
            double chargeScale1, sigmaScale1, epsilonScale1, chargeScale2, sigmaScale2, epsilonScale2;
            force.getParticleParameterOffset(particleOffset[particle1], parameter1, particleIndex1, chargeScale1, sigmaScale1, epsilonScale1);
            force.getParticleParameterOffset(particleOffset[particle2], parameter2, particleIndex2, chargeScale2, sigmaScale2, epsilonScale2);
            if (parameter1 != parameter2 || chargeScale1 != chargeScale2 || sigmaScale1 != sigmaScale2 || epsilonScale1 != epsilonScale2)
                return false;
        }
        double charge1, charge2, sigma1, sigma2, epsilon1, epsilon2;
        force.getParticleParameters(particle1, charge1, sigma1, epsilon1);
        force.getParticleParameters(particle2, charge2, sigma2, epsilon2);
        return (charge1 == charge2 && sigma1 == sigma2 && epsilon1 == epsilon2);
    }
    int getNumParticleGroups() {
        return force.getNumExceptions();
    }
    void getParticlesInGroup(int index, vector<int>& particles) {
        int particle1, particle2;
        double chargeProd, sigma, epsilon;
        force.getExceptionParameters(index, particle1, particle2, chargeProd, sigma, epsilon);
        particles.resize(2);
        particles[0] = particle1;
        particles[1] = particle2;
    }
    bool areGroupsIdentical(int group1, int group2) {
        if (exceptionOffset[group1] != -1 || exceptionOffset[group2] != -1) {
            if (exceptionOffset[group1] == -1 || exceptionOffset[group2] == -1)
                return false;
            string parameter1, parameter2;
            int exceptionIndex1, exceptionIndex2;
            double chargeProdScale1, sigmaScale1, epsilonScale1, chargeProdScale2, sigmaScale2, epsilonScale2;
            force.getExceptionParameterOffset(exceptionOffset[group1], parameter1, exceptionIndex1, chargeProdScale1, sigmaScale1, epsilonScale1);
            force.getExceptionParameterOffset(exceptionOffset[group2], parameter2, exceptionIndex2, chargeProdScale2, sigmaScale2, epsilonScale2);
            if (parameter1 != parameter2 || chargeProdScale1 != chargeProdScale2 || sigmaScale1 != sigmaScale2 || epsilonScale1 != epsilonScale2)
                return false;
        }
        int p1a, p2a, p1b, p2b;
        double chargeProd1, chargeProd2, sigma1, sigma2, epsilon1, epsilon2;
        force.getExceptionParameters(group1, p1a, p2a, chargeProd1, sigma1, epsilon1);
        force.getExceptionParameters(group2, p1b, p2b, chargeProd2, sigma2, epsilon2);
        if (!scaled14ScaleMap.empty()) {
            auto it1 = scaled14ScaleMap.find(make_pair(min(p1a, p2a), max(p1a, p2a)));
            auto it2 = scaled14ScaleMap.find(make_pair(min(p1b, p2b), max(p1b, p2b)));
            if ((it1 != scaled14ScaleMap.end()) != (it2 != scaled14ScaleMap.end()))
                return false;
            if (it1 != scaled14ScaleMap.end() && it1->second != it2->second)
                return false;
        }
        return (chargeProd1 == chargeProd2 && sigma1 == sigma2 && epsilon1 == epsilon2);
    }
private:
    const NonbondedForce& force;
    map<pair<int, int>, double> scaled14ScaleMap;
    vector<int> particleOffset, exceptionOffset;
};

class CommonCalcNonbondedForceKernel::ConstantPHReorderListener : public ComputeContext::ReorderListener {
public:
    ConstantPHReorderListener(ComputeContext& cc,
                              const vector<Scaled14Entry>& entries,
                              ComputeArray& scaled14Atoms,
                              const vector<int>& titratableOrigAtoms,
                              ComputeArray& titratableAtomsNb,
                              const vector<TitratableExclusionEntry>& titExclEntries,
                              ComputeArray& titratableExclusionsDev,
                              const vector<int>& titDirectExclOffset,
                              const vector<int>& titDirectExclOrigPartners,
                              ComputeArray& titDirectExclPartnersDev,
                              ComputeArray& titDirectExclBlockRangeDev,
                              const vector<int>& titScaled14OrigPartners,
                              ComputeArray& titScaled14PartnersDev) :
            cc(cc), entries(entries), scaled14Atoms(scaled14Atoms),
            titratableOrigAtoms(titratableOrigAtoms), titratableAtomsNb(titratableAtomsNb),
            titExclEntries(titExclEntries), titratableExclusionsDev(titratableExclusionsDev),
            titDirectExclOffset(titDirectExclOffset), titDirectExclOrigPartners(titDirectExclOrigPartners),
            titDirectExclPartnersDev(titDirectExclPartnersDev), titDirectExclBlockRangeDev(titDirectExclBlockRangeDev),
            titScaled14OrigPartners(titScaled14OrigPartners), titScaled14PartnersDev(titScaled14PartnersDev) {
    }
    void execute() override {
        const vector<int>& order = cc.getAtomIndex();
        vector<int> invOrder(cc.getNumAtoms());
        for (int devIdx = 0; devIdx < cc.getNumAtoms(); devIdx++)
            invOrder[order[devIdx]] = devIdx;
        if (!entries.empty()) {
            vector<mm_int4> atomsVec(entries.size());
            for (size_t i = 0; i < entries.size(); i++)
                atomsVec[i] = mm_int4(entries[i].slot, invOrder[entries[i].origAtom1], invOrder[entries[i].origAtom2], 0);
            scaled14Atoms.upload(atomsVec);
        }
        if (!titratableOrigAtoms.empty()) {
            vector<int> titVec(titratableOrigAtoms.size());
            for (size_t i = 0; i < titratableOrigAtoms.size(); i++)
                titVec[i] = invOrder[titratableOrigAtoms[i]];
            titratableAtomsNb.upload(titVec);
        }
        if (!titExclEntries.empty()) {
            vector<mm_int4> exclVec(titExclEntries.size());
            for (size_t i = 0; i < titExclEntries.size(); i++)
                exclVec[i] = mm_int4(titExclEntries[i].slot, invOrder[titExclEntries[i].origAtom1], invOrder[titExclEntries[i].origAtom2], 0);
            titratableExclusionsDev.upload(exclVec);
        }
        if (!titDirectExclOrigPartners.empty()) {
            vector<int> partnerVec(titDirectExclOrigPartners.size());
            for (size_t i = 0; i < titDirectExclOrigPartners.size(); i++)
                partnerVec[i] = invOrder[titDirectExclOrigPartners[i]];
            titDirectExclPartnersDev.upload(partnerVec);
        }
        if (!titratableOrigAtoms.empty()) {
            vector<mm_int2> blockRangeVec(titratableOrigAtoms.size(), mm_int2(1, 0));
            for (size_t t = 0; t < titratableOrigAtoms.size(); t++) {
                int start = titDirectExclOffset[t];
                int end = titDirectExclOffset[t + 1];
                if (start < end) {
                    int minBlock = invOrder[titDirectExclOrigPartners[start]] / ComputeContext::TileSize;
                    int maxBlock = minBlock;
                    for (int e = start + 1; e < end; e++) {
                        int b = invOrder[titDirectExclOrigPartners[e]] / ComputeContext::TileSize;
                        minBlock = min(minBlock, b);
                        maxBlock = max(maxBlock, b);
                    }
                    blockRangeVec[t] = mm_int2(minBlock, maxBlock);
                }
            }
            titDirectExclBlockRangeDev.upload(blockRangeVec);
        }
        if (!titScaled14OrigPartners.empty()) {
            vector<int> s14Vec(titScaled14OrigPartners.size());
            for (size_t i = 0; i < titScaled14OrigPartners.size(); i++)
                s14Vec[i] = invOrder[titScaled14OrigPartners[i]];
            titScaled14PartnersDev.upload(s14Vec);
        }
    }
private:
    ComputeContext& cc;
    const vector<Scaled14Entry>& entries;
    ComputeArray& scaled14Atoms;
    const vector<int>& titratableOrigAtoms;
    ComputeArray& titratableAtomsNb;
    const vector<TitratableExclusionEntry>& titExclEntries;
    ComputeArray& titratableExclusionsDev;
    const vector<int>& titDirectExclOffset;
    const vector<int>& titDirectExclOrigPartners;
    ComputeArray& titDirectExclPartnersDev;
    ComputeArray& titDirectExclBlockRangeDev;
    const vector<int>& titScaled14OrigPartners;
    ComputeArray& titScaled14PartnersDev;
};

class CommonCalcNonbondedForceKernel::PmeIO : public CalcPmeReciprocalForceKernel::IO {
public:
    PmeIO(ComputeContext& cc, ComputeKernel addForcesKernel) : cc(cc), addForcesKernel(addForcesKernel) {
        forceTemp.initialize<mm_float4>(cc, cc.getNumAtoms(), "PmeForce");
        addForcesKernel->addArg(forceTemp);
        addForcesKernel->addArg();
    }
    float* getPosq() {
        ContextSelector selector(cc);
        cc.getPosq().download(posq);
        return (float*) &posq[0];
    }
    void setForce(float* force) {
        forceTemp.upload(force);
        addForcesKernel->setArg(1, cc.getLongForceBuffer());
        addForcesKernel->execute(cc.getNumAtoms());
    }
    void setChargeDerivatives(float* chargeDerivatives) {
    }
private:
    ComputeContext& cc;
    vector<mm_float4> posq;
    ComputeArray forceTemp;
    ComputeKernel addForcesKernel;
};

class CommonCalcNonbondedForceKernel::PmePostComputation : public ComputeContext::ForcePostComputation {
public:
    PmePostComputation(Kernel& pme, CalcPmeReciprocalForceKernel::IO& io) : pme(pme), io(io) {
    }
    double computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) {
        return pme.getAs<CalcPmeReciprocalForceKernel>().finishComputation(io);
    }
private:
    Kernel pme;
    CalcPmeReciprocalForceKernel::IO& io;
};

class CommonCalcNonbondedForceKernel::SyncQueuePreComputation : public ComputeContext::ForcePreComputation {
public:
    SyncQueuePreComputation(ComputeContext& cc, ComputeQueue queue, ComputeEvent event, int forceGroup) : cc(cc), queue(queue), event(event), forceGroup(forceGroup) {
    }
    void computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) {
        if ((groups&(1<<forceGroup)) != 0) {
            event->enqueue();
            event->queueWait(queue);
        }
    }
private:
    ComputeContext& cc;
    ComputeQueue queue;
    ComputeEvent event;
    int forceGroup;
};

class CommonCalcNonbondedForceKernel::SyncQueuePostComputation : public ComputeContext::ForcePostComputation {
public:
    SyncQueuePostComputation(ComputeContext& cc, ComputeEvent event, ComputeArray& pmeEnergyBuffer, int forceGroup) : cc(cc), event(event),
            pmeEnergyBuffer(pmeEnergyBuffer), forceGroup(forceGroup) {
    }
    void setKernel(ComputeKernel kernel) {
        addEnergyKernel = kernel;
        addEnergyKernel->addArg(pmeEnergyBuffer);
        addEnergyKernel->addArg(cc.getEnergyBuffer());
        addEnergyKernel->addArg((int) pmeEnergyBuffer.getSize());
    }
    double computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) {
        if ((groups&(1<<forceGroup)) != 0) {
            event->queueWait(cc.getCurrentQueue());
            if (includeEnergy)
                addEnergyKernel->execute(pmeEnergyBuffer.getSize());
        }
        return 0.0;
    }
private:
    ComputeContext& cc;
    ComputeEvent event;
    ComputeKernel addEnergyKernel;
    ComputeArray& pmeEnergyBuffer;
    int forceGroup;
};

CommonCalcNonbondedForceKernel::~CommonCalcNonbondedForceKernel() {
    ContextSelector selector(cc);
    if (pmeio != NULL)
        delete pmeio;
}

void CommonCalcNonbondedForceKernel::commonInitialize(const System& system, const NonbondedForce& force, bool usePmeQueue,
        bool deviceIsCpu, bool useFixedPointChargeSpreading, bool useCpuPme) {
    this->usePmeQueue = false;
    this->deviceIsCpu = deviceIsCpu;
    this->useFixedPointChargeSpreading = useFixedPointChargeSpreading;
    this->useCpuPme = useCpuPme;
    ContextSelector selector(cc);
    int forceIndex;
    for (forceIndex = 0; forceIndex < system.getNumForces() && &system.getForce(forceIndex) != &force; ++forceIndex)
        ;
    string prefix = "nonbonded"+cc.intToString(forceIndex)+"_";

    // Detect ConstantPHForce in the System and collect scaled 1-4 exceptions.

    const ConstantPHForce* cphForce = nullptr;
    for (int i = 0; i < system.getNumForces(); i++) {
        cphForce = dynamic_cast<const ConstantPHForce*>(&system.getForce(i));
        if (cphForce != nullptr)
            break;
    }
    hasConstantPH = (cphForce != nullptr);
    map<pair<int, int>, double> scaled14ScaleMap;
    titratableOrigAtoms.clear();
    isTitratableOrig.assign(force.getNumParticles(), 0);
    if (hasConstantPH) {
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
        for (int i = 0; i < cphForce->getNumScaled14Exceptions(); i++) {
            int p1 = 0, p2 = 0;
            double s14 = 0.0;
            cphForce->getScaled14ExceptionParameters(i, p1, p2, s14);
            scaled14ScaleMap[make_pair(min(p1, p2), max(p1, p2))] = s14;
        }
        for (int s = 0; s < cphForce->getNumSites(); s++) {
            int typeIndex = 0, chargeGroup = 0, bufMult = 1;
            double barrier = 0.0;
            bool isBuf = false;
            vector<int> particles;
            vector<double> initLam;
            cphForce->getSiteParameters(s, typeIndex, particles, initLam, barrier, chargeGroup, isBuf, bufMult);
            for (int p : particles) {
                if (p >= 0 && p < (int) isTitratableOrig.size() && !isTitratableOrig[p]) {
                    isTitratableOrig[p] = 1;
                    titratableOrigAtoms.push_back(p);
                }
            }
        }
    }

    // Identify which exceptions are 1-4 interactions.

    set<int> exceptionsWithOffsets;
    for (int i = 0; i < force.getNumExceptionParameterOffsets(); i++) {
        string param;
        int exception;
        double charge, sigma, epsilon;
        force.getExceptionParameterOffset(i, param, exception, charge, sigma, epsilon);
        exceptionsWithOffsets.insert(exception);
    }
    vector<pair<int, int> > exclusions;
    exceptionIndex.assign(force.getNumExceptions(), -1);
    exceptions.clear();
    for (int i = 0; i < force.getNumExceptions(); i++) {
        int particle1, particle2;
        double chargeProd, sigma, epsilon;
        force.getExceptionParameters(i, particle1, particle2, chargeProd, sigma, epsilon);
        exclusions.push_back(pair<int, int>(particle1, particle2));
        bool isCpHScaled14 = (scaled14ScaleMap.find(make_pair(min(particle1, particle2), max(particle1, particle2))) != scaled14ScaleMap.end());
        if (chargeProd != 0.0 || epsilon != 0.0 || exceptionsWithOffsets.find(i) != exceptionsWithOffsets.end() || isCpHScaled14) {
            exceptionIndex[i] = exceptions.size();
            exceptions.push_back(i);
        }
    }

    // Initialize nonbonded interactions.

    int numParticles = force.getNumParticles();
    baseParticleParamVec.assign(cc.getPaddedNumAtoms(), mm_float4(0, 0, 0, 0));
    vector<vector<int> > exclusionList(numParticles);
    hasCoulomb = false;
    hasLJ = false;
    for (int i = 0; i < numParticles; i++) {
        double charge, sigma, epsilon;
        force.getParticleParameters(i, charge, sigma, epsilon);
        baseParticleParamVec[i] = mm_float4(charge, sigma, epsilon, 0);
        exclusionList[i].push_back(i);
        if (charge != 0.0)
            hasCoulomb = true;
        if (epsilon != 0.0)
            hasLJ = true;
    }
    if (hasConstantPH && !hasCoulomb) {
        for (int t = 0; t < cphForce->getNumGroupTypes() && !hasCoulomb; t++) {
            string name;
            int numStates = 0;
            vector<double> q0;
            cphForce->getGroupTypeParameters(t, name, numStates, q0);
            for (double q : q0)
                if (q != 0.0) {
                    hasCoulomb = true;
                    break;
                }
            for (int s = 0; s < numStates && !hasCoulomb; s++) {
                vector<double> qs;
                double pka = 0.0;
                vector<double> coeffs;
                cphForce->getGroupTypeStateParameters(t, s, qs, pka, coeffs);
                for (double q : qs)
                    if (q != 0.0) {
                        hasCoulomb = true;
                        break;
                    }
            }
        }
    }
    for (int i = 0; i < force.getNumParticleParameterOffsets(); i++) {
        string param;
        int particle;
        double charge, sigma, epsilon;
        force.getParticleParameterOffset(i, param, particle, charge, sigma, epsilon);
        if (charge != 0.0)
            hasCoulomb = true;
        if (epsilon != 0.0)
            hasLJ = true;
    }
    for (auto exclusion : exclusions) {
        exclusionList[exclusion.first].push_back(exclusion.second);
        exclusionList[exclusion.second].push_back(exclusion.first);
    }
    nonbondedMethod = CalcNonbondedForceKernel::NonbondedMethod(force.getNonbondedMethod());
    bool useCutoff = (nonbondedMethod != NoCutoff);
    bool usePeriodic = (nonbondedMethod != NoCutoff && nonbondedMethod != CutoffNonPeriodic);
    includeDirectSpace = force.getIncludeDirectSpace();
    useDirectPhiBlockBounds = (includeDirectSpace && useCutoff && (numParticles > 3000 || deviceIsCpu));
    doLJPME = (nonbondedMethod == LJPME && hasLJ);
    usePosqCharges = hasCoulomb ? cc.requestPosqCharges() : false;
    map<string, string> defines;
    defines["HAS_COULOMB"] = (hasCoulomb ? "1" : "0");
    defines["HAS_LENNARD_JONES"] = (hasLJ ? "1" : "0");
    defines["USE_LJ_SWITCH"] = (useCutoff && force.getUseSwitchingFunction() ? "1" : "0");
    double reactionFieldK = 0.0;
    double reactionFieldC = 0.0;
    if (useCutoff) {
        // Compute the reaction field constants.

        reactionFieldK = pow(force.getCutoffDistance(), -3.0)*(force.getReactionFieldDielectric()-1.0)/(2.0*force.getReactionFieldDielectric()+1.0);
        reactionFieldC = (1.0 / force.getCutoffDistance())*(3.0*force.getReactionFieldDielectric())/(2.0*force.getReactionFieldDielectric()+1.0);
        defines["REACTION_FIELD_K"] = cc.doubleToString(reactionFieldK);
        defines["REACTION_FIELD_C"] = cc.doubleToString(reactionFieldC);

        // Compute the switching coefficients.

        if (force.getUseSwitchingFunction()) {
            defines["LJ_SWITCH_CUTOFF"] = cc.doubleToString(force.getSwitchingDistance());
            defines["LJ_SWITCH_C3"] = cc.doubleToString(10/pow(force.getSwitchingDistance()-force.getCutoffDistance(), 3.0));
            defines["LJ_SWITCH_C4"] = cc.doubleToString(15/pow(force.getSwitchingDistance()-force.getCutoffDistance(), 4.0));
            defines["LJ_SWITCH_C5"] = cc.doubleToString(6/pow(force.getSwitchingDistance()-force.getCutoffDistance(), 5.0));
        }
    }
    if (force.getUseDispersionCorrection() && cc.getContextIndex() == 0 && !doLJPME)
        dispersionCoefficient = NonbondedForceImpl::calcDispersionCorrection(system, force);
    else
        dispersionCoefficient = 0.0;
    alpha = 0;
    ewaldSelfEnergy = 0.0;
    totalCharge = 0.0;
    map<string, string> paramsDefines;
    paramsDefines["ONE_4PI_EPS0"] = cc.doubleToString(ONE_4PI_EPS0);
    paramsDefines["EPSILON0"] = cc.doubleToString(EPSILON0);
    paramsDefines["WORK_GROUP_SIZE"] = cc.intToString(cc.ThreadBlockSize);
    paramsDefines["CHARGE_BUFFER_SIZE"] = cc.intToString(cc.getNumThreadBlocks());
    hasOffsets = (force.getNumParticleParameterOffsets() > 0 || force.getNumExceptionParameterOffsets() > 0);
    if (hasOffsets)
        paramsDefines["HAS_OFFSETS"] = "1";
    if (force.getNumParticleParameterOffsets() > 0)
        paramsDefines["HAS_PARTICLE_OFFSETS"] = "1";
    if (force.getNumExceptionParameterOffsets() > 0)
        paramsDefines["HAS_EXCEPTION_OFFSETS"] = "1";
    if (usePosqCharges)
        paramsDefines["USE_POSQ_CHARGES"] = "1";
    if (doLJPME)
        paramsDefines["INCLUDE_LJPME_EXCEPTIONS"] = "1";
    if (hasConstantPH)
        paramsDefines["HAS_CONSTANT_PH"] = "1";
    if (usePeriodic && force.getExceptionsUsePeriodicBoundaryConditions())
        paramsDefines["EXCEPTIONS_ARE_PERIODIC"] = "1";
    if (nonbondedMethod == Ewald) {
        // Compute the Ewald parameters.

        int kmaxx, kmaxy, kmaxz;
        NonbondedForceImpl::calcEwaldParameters(system, force, alpha, kmaxx, kmaxy, kmaxz);
        defines["EWALD_ALPHA"] = cc.doubleToString(alpha);
        defines["TWO_OVER_SQRT_PI"] = cc.doubleToString(2.0/sqrt(M_PI));
        defines["USE_EWALD"] = "1";
        if (cc.getContextIndex() == 0) {
            paramsDefines["INCLUDE_EWALD"] = "1";
            paramsDefines["EWALD_SELF_ENERGY_SCALE"] = cc.doubleToString(ONE_4PI_EPS0*alpha/sqrt(M_PI));
            for (int i = 0; i < numParticles; i++) {
                ewaldSelfEnergy -= baseParticleParamVec[i].x*baseParticleParamVec[i].x*ONE_4PI_EPS0*alpha/sqrt(M_PI);
                totalCharge += baseParticleParamVec[i].x;
            }

            // Create the reciprocal space kernels.

            map<string, string> replacements;
            replacements["NUM_ATOMS"] = cc.intToString(numParticles);
            replacements["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
            replacements["KMAX_X"] = cc.intToString(kmaxx);
            replacements["KMAX_Y"] = cc.intToString(kmaxy);
            replacements["KMAX_Z"] = cc.intToString(kmaxz);
            replacements["EXP_COEFFICIENT"] = cc.doubleToString(-1.0/(4.0*alpha*alpha));
            replacements["ONE_4PI_EPS0"] = cc.doubleToString(ONE_4PI_EPS0);
            replacements["M_PI"] = cc.doubleToString(M_PI);
            if (hasConstantPH)
                replacements["COMPUTE_ELECTROSTATIC_POTENTIAL"] = "1";
            ComputeProgram program = cc.compileProgram(CommonKernelSources::ewald, replacements);
            ewaldSumsKernel = program->createKernel("calculateEwaldCosSinSums");
            ewaldForcesKernel = program->createKernel("calculateEwaldForces");
            int elementSize = (cc.getUseDoublePrecision() ? sizeof(mm_double2) : sizeof(mm_float2));
            cosSinSums.initialize(cc, (2*kmaxx-1)*(2*kmaxy-1)*(2*kmaxz-1), elementSize, "cosSinSums");
        }
    }
    else if (((nonbondedMethod == PME || nonbondedMethod == LJPME) && hasCoulomb) || doLJPME) {
        // Compute the PME parameters.

        NonbondedForceImpl::calcPMEParameters(system, force, alpha, gridSizeX, gridSizeY, gridSizeZ, false);
        gridSizeX = cc.findLegalFFTDimension(gridSizeX);
        gridSizeY = cc.findLegalFFTDimension(gridSizeY);
        gridSizeZ = cc.findLegalFFTDimension(gridSizeZ);
        if (doLJPME) {
            NonbondedForceImpl::calcPMEParameters(system, force, dispersionAlpha, dispersionGridSizeX,
                                                  dispersionGridSizeY, dispersionGridSizeZ, true);
            dispersionGridSizeX = cc.findLegalFFTDimension(dispersionGridSizeX);
            dispersionGridSizeY = cc.findLegalFFTDimension(dispersionGridSizeY);
            dispersionGridSizeZ = cc.findLegalFFTDimension(dispersionGridSizeZ);
        }
        defines["EWALD_ALPHA"] = cc.doubleToString(alpha);
        defines["TWO_OVER_SQRT_PI"] = cc.doubleToString(2.0/sqrt(M_PI));
        defines["USE_EWALD"] = "1";
        defines["DO_LJPME"] = doLJPME ? "1" : "0";
        if (doLJPME) {
            defines["EWALD_DISPERSION_ALPHA"] = cc.doubleToString(dispersionAlpha);
            double invRCut6 = pow(force.getCutoffDistance(), -6);
            double dalphaR = dispersionAlpha * force.getCutoffDistance();
            double dar2 = dalphaR*dalphaR;
            double dar4 = dar2*dar2;
            double multShift6 = -invRCut6*(1.0 - exp(-dar2) * (1.0 + dar2 + 0.5*dar4));
            defines["INVCUT6"] = cc.doubleToString(invRCut6);
            defines["MULTSHIFT6"] = cc.doubleToString(multShift6);
        }
        if (cc.getContextIndex() == 0) {
            paramsDefines["INCLUDE_EWALD"] = "1";
            paramsDefines["EWALD_SELF_ENERGY_SCALE"] = cc.doubleToString(ONE_4PI_EPS0*alpha/sqrt(M_PI));
            for (int i = 0; i < numParticles; i++) {
                ewaldSelfEnergy -= baseParticleParamVec[i].x*baseParticleParamVec[i].x*ONE_4PI_EPS0*alpha/sqrt(M_PI);
                totalCharge += baseParticleParamVec[i].x;
            }
            if (doLJPME) {
                paramsDefines["INCLUDE_LJPME"] = "1";
                paramsDefines["LJPME_SELF_ENERGY_SCALE"] = cc.doubleToString(pow(dispersionAlpha, 6)/3.0);
                for (int i = 0; i < numParticles; i++)
                    ewaldSelfEnergy += baseParticleParamVec[i].z*pow(baseParticleParamVec[i].y*dispersionAlpha, 6)/3.0;
            }
            pmeDefines["PME_ORDER"] = cc.intToString(PmeOrder);
            pmeDefines["NUM_ATOMS"] = cc.intToString(numParticles);
            pmeDefines["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
            pmeDefines["NUM_INDICES"] = "0";
            pmeDefines["RECIP_EXP_FACTOR"] = cc.doubleToString(M_PI*M_PI/(alpha*alpha));
            pmeDefines["GRID_SIZE_X"] = cc.intToString(gridSizeX);
            pmeDefines["GRID_SIZE_Y"] = cc.intToString(gridSizeY);
            pmeDefines["GRID_SIZE_Z"] = cc.intToString(gridSizeZ);
            pmeDefines["EPSILON_FACTOR"] = cc.doubleToString(sqrt(ONE_4PI_EPS0));
            pmeDefines["M_PI"] = cc.doubleToString(M_PI);
            if (useFixedPointChargeSpreading)
                pmeDefines["USE_FIXED_POINT_CHARGE_SPREADING"] = "1";
            if (deviceIsCpu)
                pmeDefines["DEVICE_IS_CPU"] = "1";
            if (hasConstantPH)
                pmeDefines["COMPUTE_ELECTROSTATIC_POTENTIAL"] = "1";
            if (useCpuPme && !doLJPME && usePosqCharges && !hasConstantPH) {
                // Create the CPU PME kernel.

                try {
                    cpuPme = getPlatform().createKernel(CalcPmeReciprocalForceKernel::Name(), *cc.getContextImpl());
                    cpuPme.getAs<CalcPmeReciprocalForceKernel>().initialize(gridSizeX, gridSizeY, gridSizeZ, numParticles, {}, alpha, false);
                    map<string, string> replacements;
                    replacements["CHARGE"] = "pos.w";
                    ComputeProgram program = cc.compileProgram(cc.replaceStrings(CommonKernelSources::pme, replacements), pmeDefines);
                    ComputeKernel addForcesKernel = program->createKernel("addForces");
                    pmeio = new PmeIO(cc, addForcesKernel);
                    cc.addPostComputation(new PmePostComputation(cpuPme, *pmeio));
                }
                catch (OpenMMException& ex) {
                    // The CPU PME plugin isn't available.
                }
            }
            if (pmeio == NULL) {
                // Create required data structures.

                int elementSize = (cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
                int gridElements = gridSizeX*gridSizeY*gridSizeZ;
                if (doLJPME) {
                    gridElements = max(gridElements, dispersionGridSizeX*dispersionGridSizeY*dispersionGridSizeZ);
                }
                pmeGrid1.initialize(cc, gridElements, 2*elementSize, "pmeGrid1");
                pmeGrid2.initialize(cc, gridElements, 2*elementSize, "pmeGrid2");
                if (useFixedPointChargeSpreading)
                    cc.addAutoclearBuffer(pmeGrid2);
                else
                    cc.addAutoclearBuffer(pmeGrid1);
                pmeBsplineModuliX.initialize(cc, gridSizeX, elementSize, "pmeBsplineModuliX");
                pmeBsplineModuliY.initialize(cc, gridSizeY, elementSize, "pmeBsplineModuliY");
                pmeBsplineModuliZ.initialize(cc, gridSizeZ, elementSize, "pmeBsplineModuliZ");
                if (doLJPME) {
                    pmeDispersionBsplineModuliX.initialize(cc, dispersionGridSizeX, elementSize, "pmeDispersionBsplineModuliX");
                    pmeDispersionBsplineModuliY.initialize(cc, dispersionGridSizeY, elementSize, "pmeDispersionBsplineModuliY");
                    pmeDispersionBsplineModuliZ.initialize(cc, dispersionGridSizeZ, elementSize, "pmeDispersionBsplineModuliZ");
                }
                pmeAtomGridIndex.initialize<mm_int2>(cc, numParticles, "pmeAtomGridIndex");
                int energyElementSize = (cc.getUseDoublePrecision() || cc.getUseMixedPrecision() ? sizeof(double) : sizeof(float));
                pmeEnergyBuffer.initialize(cc, cc.getNumThreadBlocks()*ComputeContext::ThreadBlockSize, energyElementSize, "pmeEnergyBuffer");
                cc.clearBuffer(pmeEnergyBuffer);
                sort = cc.createSort(new SortTrait(), cc.getNumAtoms());
                fft = cc.createFFT(gridSizeX, gridSizeY, gridSizeZ, true);
                if (doLJPME)
                    dispersionFft = cc.createFFT(dispersionGridSizeX, dispersionGridSizeY, dispersionGridSizeZ, true);
                this->usePmeQueue = usePmeQueue;
                if (usePmeQueue) {
                    pmeDefines["USE_PME_STREAM"] = "1";
                    pmeQueue = cc.createQueue();
                    int recipForceGroup = force.getReciprocalSpaceForceGroup();
                    if (recipForceGroup < 0)
                        recipForceGroup = force.getForceGroup();
                    pmeSyncEvent = cc.createEvent();
                    paramsSyncEvent = cc.createEvent();
                    cc.addPreComputation(new SyncQueuePreComputation(cc, pmeQueue, pmeSyncEvent, recipForceGroup));
                    cc.addPostComputation(syncQueue = new SyncQueuePostComputation(cc, pmeSyncEvent, pmeEnergyBuffer, recipForceGroup));
                }

                // Initialize the b-spline moduli.

                for (int grid = 0; grid < 2; grid++) {
                    int xsize, ysize, zsize;
                    ComputeArray *xmoduli, *ymoduli, *zmoduli;
                    if (grid == 0) {
                        xsize = gridSizeX;
                        ysize = gridSizeY;
                        zsize = gridSizeZ;
                        xmoduli = &pmeBsplineModuliX;
                        ymoduli = &pmeBsplineModuliY;
                        zmoduli = &pmeBsplineModuliZ;
                    }
                    else {
                        if (!doLJPME)
                            continue;
                        xsize = dispersionGridSizeX;
                        ysize = dispersionGridSizeY;
                        zsize = dispersionGridSizeZ;
                        xmoduli = &pmeDispersionBsplineModuliX;
                        ymoduli = &pmeDispersionBsplineModuliY;
                        zmoduli = &pmeDispersionBsplineModuliZ;
                    }
                    int maxSize = max(max(xsize, ysize), zsize);
                    vector<double> data(PmeOrder);
                    vector<double> ddata(PmeOrder);
                    vector<double> bsplines_data(maxSize);
                    data[PmeOrder-1] = 0.0;
                    data[1] = 0.0;
                    data[0] = 1.0;
                    for (int i = 3; i < PmeOrder; i++) {
                        double div = 1.0/(i-1.0);
                        data[i-1] = 0.0;
                        for (int j = 1; j < (i-1); j++)
                            data[i-j-1] = div*(j*data[i-j-2]+(i-j)*data[i-j-1]);
                        data[0] = div*data[0];
                    }

                    // Differentiate.

                    ddata[0] = -data[0];
                    for (int i = 1; i < PmeOrder; i++)
                        ddata[i] = data[i-1]-data[i];
                    double div = 1.0/(PmeOrder-1);
                    data[PmeOrder-1] = 0.0;
                    for (int i = 1; i < (PmeOrder-1); i++)
                        data[PmeOrder-i-1] = div*(i*data[PmeOrder-i-2]+(PmeOrder-i)*data[PmeOrder-i-1]);
                    data[0] = div*data[0];
                    for (int i = 0; i < maxSize; i++)
                        bsplines_data[i] = 0.0;
                    for (int i = 1; i <= PmeOrder; i++)
                        bsplines_data[i] = data[i-1];

                    // Evaluate the actual bspline moduli for X/Y/Z.

                    for (int dim = 0; dim < 3; dim++) {
                        int ndata = (dim == 0 ? xsize : dim == 1 ? ysize : zsize);
                        vector<double> moduli(ndata);
                        for (int i = 0; i < ndata; i++) {
                            double sc = 0.0;
                            double ss = 0.0;
                            for (int j = 0; j < ndata; j++) {
                                double arg = (2.0*M_PI*i*j)/ndata;
                                sc += bsplines_data[j]*cos(arg);
                                ss += bsplines_data[j]*sin(arg);
                            }
                            moduli[i] = sc*sc+ss*ss;
                        }
                        for (int i = 0; i < ndata; i++)
                            if (moduli[i] < 1.0e-7)
                                moduli[i] = (moduli[(i-1+ndata)%ndata]+moduli[(i+1)%ndata])*0.5;
                        if (dim == 0)
                            xmoduli->upload(moduli, true);
                        else if (dim == 1)
                            ymoduli->upload(moduli, true);
                        else
                            zmoduli->upload(moduli, true);
                    }
                }
            }
        }
    }

    charges.initialize(cc, cc.getPaddedNumAtoms(), cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float), "charges");
    cc.clearBuffer(charges);

    // Add code to subtract off the reciprocal part of excluded interactions.

    titratableExclusionEntries.clear();
    if ((nonbondedMethod == Ewald || nonbondedMethod == PME || nonbondedMethod == LJPME) && pmeio == NULL) {
        int numContexts = cc.getNumContexts();
        int startIndex = cc.getContextIndex()*force.getNumExceptions()/numContexts;
        int endIndex = (cc.getContextIndex()+1)*force.getNumExceptions()/numContexts;
        int numExclusions = endIndex-startIndex;
        if (numExclusions > 0) {
            paramsDefines["HAS_EXCLUSIONS"] = "1";
            vector<vector<int> > atoms(numExclusions, vector<int>(2));
            exclusionAtoms.initialize<mm_int2>(cc, numExclusions, "exclusionAtoms");
            exclusionParams.initialize<mm_float4>(cc, numExclusions, "exclusionParams");
            vector<mm_int2> exclusionAtomsVec(numExclusions);
            for (int i = 0; i < numExclusions; i++) {
                int j = i+startIndex;
                int a1 = exclusions[j].first;
                int a2 = exclusions[j].second;
                exclusionAtomsVec[i] = mm_int2(a1, a2);
                atoms[i][0] = a1;
                atoms[i][1] = a2;
                if (hasConstantPH && (isTitratableOrig[a1] || isTitratableOrig[a2]))
                    titratableExclusionEntries.push_back({i, a1, a2});
            }
            exclusionAtoms.upload(exclusionAtomsVec);
            if (!titratableExclusionEntries.empty()) {
                titratableExclusionsDev.initialize<mm_int4>(cc, titratableExclusionEntries.size(), "titratableExclusions");
                vector<mm_int4> titExclVec(titratableExclusionEntries.size());
                for (size_t i = 0; i < titratableExclusionEntries.size(); i++)
                    titExclVec[i] = mm_int4(titratableExclusionEntries[i].slot, titratableExclusionEntries[i].origAtom1, titratableExclusionEntries[i].origAtom2, 0);
                titratableExclusionsDev.upload(titExclVec);
            }
            map<string, string> replacements;
            replacements["PARAMS"] = cc.getBondedUtilities().addArgument(exclusionParams, "float4");
            replacements["EWALD_ALPHA"] = cc.doubleToString(alpha);
            replacements["TWO_OVER_SQRT_PI"] = cc.doubleToString(2.0/sqrt(M_PI));
            replacements["DO_LJPME"] = doLJPME ? "1" : "0";
            replacements["USE_PERIODIC"] = force.getExceptionsUsePeriodicBoundaryConditions() ? "1" : "0";
            replacements["COMPUTE_ELECTROSTATIC_POTENTIAL"] = (hasConstantPH ? "1" : "0");
            replacements["USE_POSQ_CHARGES"] = (usePosqCharges ? "1" : "0");
            replacements["ONE_4PI_EPS0"] = cc.doubleToString(ONE_4PI_EPS0);
            if (hasConstantPH) {
                replacements["PHI_BUFFER"] = cc.getBondedUtilities().addArgument(cc.getElectrostaticPotential(), "mm_ulong");
                replacements["IS_TITRATABLE"] = cc.getBondedUtilities().addArgument(cc.getIsTitratableAtom(), "int");
                if (!usePosqCharges)
                    replacements["CHARGES"] = cc.getBondedUtilities().addArgument(charges, cc.getUseDoublePrecision() ? "double" : "float");
            }
            if (doLJPME)
                replacements["EWALD_DISPERSION_ALPHA"] = cc.doubleToString(dispersionAlpha);
            if (force.getIncludeDirectSpace())
                cc.getBondedUtilities().addInteraction(atoms, cc.replaceStrings(CommonKernelSources::pmeExclusions, replacements), force.getForceGroup());
        }
    }

    // Add the interaction to the default nonbonded kernel.

    string source = cc.replaceStrings(CommonKernelSources::coulombLennardJones, defines);
    baseParticleParams.initialize<mm_float4>(cc, cc.getPaddedNumAtoms(), "baseParticleParams");
    baseParticleParams.upload(baseParticleParamVec);
    map<string, string> replacements;
    replacements["ONE_4PI_EPS0"] = cc.doubleToString(ONE_4PI_EPS0);
    if (usePosqCharges) {
        replacements["CHARGE1"] = "posq1.w";
        replacements["CHARGE2"] = "posq2.w";
    }
    else {
        replacements["CHARGE1"] = prefix+"charge1";
        replacements["CHARGE2"] = prefix+"charge2";
    }
    if (hasCoulomb && !usePosqCharges)
        cc.getNonbondedUtilities().addParameter(ComputeParameterInfo(charges, prefix+"charge", "real", 1));
    sigmaEpsilon.initialize<mm_float2>(cc, cc.getPaddedNumAtoms(), "sigmaEpsilon");
    if (hasLJ) {
        replacements["SIGMA_EPSILON1"] = prefix+"sigmaEpsilon1";
        replacements["SIGMA_EPSILON2"] = prefix+"sigmaEpsilon2";
        cc.getNonbondedUtilities().addParameter(ComputeParameterInfo(sigmaEpsilon, prefix+"sigmaEpsilon", "float", 2));
    }
    source = cc.replaceStrings(source, replacements);
    if (force.getIncludeDirectSpace())
        cc.getNonbondedUtilities().addInteraction(useCutoff, usePeriodic, true, force.getCutoffDistance(), exclusionList, source, force.getForceGroup(), numParticles > 3000, true);

    // Initialize the exceptions.

    int numContexts = cc.getNumContexts();
    int startIndex = cc.getContextIndex()*exceptions.size()/numContexts;
    int endIndex = (cc.getContextIndex()+1)*exceptions.size()/numContexts;
    int numExceptions = endIndex-startIndex;
    scaled14Entries.clear();
    if (numExceptions > 0) {
        paramsDefines["HAS_EXCEPTIONS"] = "1";
        exceptionAtoms.resize(numExceptions);
        vector<vector<int> > atoms(numExceptions, vector<int>(2));
        exceptionParams.initialize<mm_float4>(cc, numExceptions, "exceptionParams");
        baseExceptionParams.initialize<mm_float4>(cc, numExceptions, "baseExceptionParams");
        baseExceptionParamsVec.resize(numExceptions);
        for (int i = 0; i < numExceptions; i++) {
            double chargeProd, sigma, epsilon;
            force.getExceptionParameters(exceptions[startIndex+i], atoms[i][0], atoms[i][1], chargeProd, sigma, epsilon);
            baseExceptionParamsVec[i] = mm_float4(chargeProd, sigma, epsilon, 0);
            exceptionAtoms[i] = make_pair(atoms[i][0], atoms[i][1]);
            if (hasConstantPH) {
                auto s14It = scaled14ScaleMap.find(make_pair(min(atoms[i][0], atoms[i][1]), max(atoms[i][0], atoms[i][1])));
                if (s14It != scaled14ScaleMap.end())
                    scaled14Entries.push_back({i, atoms[i][0], atoms[i][1], s14It->second});
            }
        }
        baseExceptionParams.upload(baseExceptionParamsVec);
        if (!scaled14Entries.empty()) {
            scaled14Atoms.initialize<mm_int4>(cc, scaled14Entries.size(), "scaled14Atoms");
            scaled14Scales.initialize(cc, scaled14Entries.size(), cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float), "scaled14Scales");
            vector<mm_int4> s14AtomsVec(scaled14Entries.size());
            vector<double> s14ScalesVec(scaled14Entries.size());
            for (size_t i = 0; i < scaled14Entries.size(); i++) {
                s14AtomsVec[i] = mm_int4(scaled14Entries[i].slot, scaled14Entries[i].origAtom1, scaled14Entries[i].origAtom2, 0);
                s14ScalesVec[i] = scaled14Entries[i].coulomb14Scale;
            }
            scaled14Atoms.upload(s14AtomsVec);
            scaled14Scales.upload(s14ScalesVec, true);
        }
        map<string, string> replacements;
        replacements["APPLY_PERIODIC"] = (usePeriodic && force.getExceptionsUsePeriodicBoundaryConditions() ? "1" : "0");
        replacements["PARAMS"] = cc.getBondedUtilities().addArgument(exceptionParams, "float4");
        if (force.getIncludeDirectSpace())
            cc.getBondedUtilities().addInteraction(atoms, cc.replaceStrings(CommonKernelSources::nonbondedExceptions, replacements), force.getForceGroup());
    }
    if (hasConstantPH) {
        const int numTit = static_cast<int>(titratableOrigAtoms.size());
        titratableAtomsNb.initialize<int>(cc, max(1, numTit), "titratableAtomsNb");
        vector<int> titVec(max(1, numTit), 0);
        for (int i = 0; i < numTit; i++)
            titVec[i] = titratableOrigAtoms[i];
        titratableAtomsNb.upload(titVec);

        vector<int> origToTitIdx(numParticles, -1);
        for (int t = 0; t < numTit; t++)
            origToTitIdx[titratableOrigAtoms[t]] = t;

        titDirectExclOffset.assign(numTit + 1, 0);
        titDirectExclOrigPartners.clear();
        vector<mm_int2> blockRangeVec(max(1, numTit), mm_int2(1, 0));
        for (int t = 0; t < numTit; t++) {
            int orig1 = titratableOrigAtoms[t];
            vector<int> partners;
            for (int orig2 : exclusionList[orig1]) {
                if (orig2 != orig1)
                    partners.push_back(orig2);
            }
            std::sort(partners.begin(), partners.end());
            partners.erase(unique(partners.begin(), partners.end()), partners.end());
            titDirectExclOffset[t] = static_cast<int>(titDirectExclOrigPartners.size());
            if (!partners.empty()) {
                int minBlock = partners[0] / ComputeContext::TileSize;
                int maxBlock = minBlock;
                for (int p : partners) {
                    int b = p / ComputeContext::TileSize;
                    minBlock = min(minBlock, b);
                    maxBlock = max(maxBlock, b);
                    titDirectExclOrigPartners.push_back(p);
                }
                blockRangeVec[t] = mm_int2(minBlock, maxBlock);
            }
        }
        titDirectExclOffset[numTit] = static_cast<int>(titDirectExclOrigPartners.size());

        vector<int> directOffsetUpload = titDirectExclOffset;
        if (directOffsetUpload.size() < 2)
            directOffsetUpload.resize(2, 0);
        titDirectExclOffsetDev.initialize<int>(cc, directOffsetUpload.size(), "titDirectExclOffset");
        titDirectExclOffsetDev.upload(directOffsetUpload);

        vector<int> directPartnersUpload = titDirectExclOrigPartners.empty() ? vector<int>(1, 0) : titDirectExclOrigPartners;
        titDirectExclPartnersDev.initialize<int>(cc, directPartnersUpload.size(), "titDirectExclPartners");
        titDirectExclPartnersDev.upload(directPartnersUpload);

        titDirectExclBlockRangeDev.initialize<mm_int2>(cc, blockRangeVec.size(), "titDirectExclBlockRange");
        titDirectExclBlockRangeDev.upload(blockRangeVec);

        vector<vector<pair<int, double> > > s14ByTit(numTit);
        for (const auto& entry : scaled14Entries) {
            int t1 = (entry.origAtom1 >= 0 && entry.origAtom1 < numParticles) ? origToTitIdx[entry.origAtom1] : -1;
            int t2 = (entry.origAtom2 >= 0 && entry.origAtom2 < numParticles) ? origToTitIdx[entry.origAtom2] : -1;
            if (t1 >= 0)
                s14ByTit[t1].push_back(make_pair(entry.origAtom2, entry.coulomb14Scale));
            if (t2 >= 0 && entry.origAtom2 != entry.origAtom1)
                s14ByTit[t2].push_back(make_pair(entry.origAtom1, entry.coulomb14Scale));
        }
        titScaled14Offset.assign(numTit + 1, 0);
        titScaled14OrigPartners.clear();
        vector<double> titScaled14ScalesVec;
        for (int t = 0; t < numTit; t++) {
            titScaled14Offset[t] = static_cast<int>(titScaled14OrigPartners.size());
            for (const auto& pr : s14ByTit[t]) {
                titScaled14OrigPartners.push_back(pr.first);
                titScaled14ScalesVec.push_back(pr.second);
            }
        }
        titScaled14Offset[numTit] = static_cast<int>(titScaled14OrigPartners.size());

        vector<int> s14OffsetUpload = titScaled14Offset;
        if (s14OffsetUpload.size() < 2)
            s14OffsetUpload.resize(2, 0);
        titScaled14OffsetDev.initialize<int>(cc, s14OffsetUpload.size(), "titScaled14Offset");
        titScaled14OffsetDev.upload(s14OffsetUpload);

        vector<int> s14PartnersUpload = titScaled14OrigPartners.empty() ? vector<int>(1, 0) : titScaled14OrigPartners;
        titScaled14PartnersDev.initialize<int>(cc, s14PartnersUpload.size(), "titScaled14Partners");
        titScaled14PartnersDev.upload(s14PartnersUpload);

        vector<double> s14ScalesUpload = titScaled14ScalesVec.empty() ? vector<double>(1, 0.0) : titScaled14ScalesVec;
        titScaled14ScalesDev.initialize(cc, s14ScalesUpload.size(), cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float), "titScaled14Scales");
        titScaled14ScalesDev.upload(s14ScalesUpload, true);

        cc.addReorderListener(new ConstantPHReorderListener(
                cc, scaled14Entries, scaled14Atoms,
                titratableOrigAtoms, titratableAtomsNb,
                titratableExclusionEntries, titratableExclusionsDev,
                titDirectExclOffset, titDirectExclOrigPartners,
                titDirectExclPartnersDev, titDirectExclBlockRangeDev,
                titScaled14OrigPartners, titScaled14PartnersDev));
    }

    // Initialize parameter offsets.

    vector<vector<mm_float4> > particleOffsetVec(force.getNumParticles());
    vector<vector<mm_float4> > exceptionOffsetVec(numExceptions);
    for (int i = 0; i < force.getNumParticleParameterOffsets(); i++) {
        string param;
        int particle;
        double charge, sigma, epsilon;
        force.getParticleParameterOffset(i, param, particle, charge, sigma, epsilon);
        int paramIndex = cc.registerGlobalParam(param);
        paramIndices[param] = paramIndex;
        particleOffsetVec[particle].push_back(mm_float4(charge, sigma, epsilon, (float) paramIndex));
    }
    for (int i = 0; i < force.getNumExceptionParameterOffsets(); i++) {
        string param;
        int exception;
        double charge, sigma, epsilon;
        force.getExceptionParameterOffset(i, param, exception, charge, sigma, epsilon);
        int index = exceptionIndex[exception];
        if (index < startIndex || index >= endIndex)
            continue;
        int paramIndex = cc.registerGlobalParam(param);
        paramIndices[param] = paramIndex;
        exceptionOffsetVec[index-startIndex].push_back(mm_float4(charge, sigma, epsilon, (float) paramIndex));
    }
    for (int i = 0; i < force.getNumGlobalParameters(); i++)
        paramValues[force.getGlobalParameterName(i)] = force.getGlobalParameterDefaultValue(i);
    particleParamOffsets.initialize<mm_float4>(cc, max(force.getNumParticleParameterOffsets(), 1), "particleParamOffsets");
    particleOffsetIndices.initialize<int>(cc, cc.getPaddedNumAtoms()+1, "particleOffsetIndices");
    vector<int> particleOffsetIndicesVec, exceptionOffsetIndicesVec;
    vector<mm_float4> p, e;
    for (int i = 0; i < particleOffsetVec.size(); i++) {
        particleOffsetIndicesVec.push_back(p.size());
        for (int j = 0; j < particleOffsetVec[i].size(); j++)
            p.push_back(particleOffsetVec[i][j]);
    }
    while (particleOffsetIndicesVec.size() < particleOffsetIndices.getSize())
        particleOffsetIndicesVec.push_back(p.size());
    for (int i = 0; i < exceptionOffsetVec.size(); i++) {
        exceptionOffsetIndicesVec.push_back(e.size());
        for (int j = 0; j < exceptionOffsetVec[i].size(); j++)
            e.push_back(exceptionOffsetVec[i][j]);
    }
    exceptionOffsetIndicesVec.push_back(e.size());
    if (force.getNumParticleParameterOffsets() > 0) {
        particleParamOffsets.upload(p);
        particleOffsetIndices.upload(particleOffsetIndicesVec);
    }
    exceptionParamOffsets.initialize<mm_float4>(cc, max((int) e.size(), 1), "exceptionParamOffsets");
    exceptionOffsetIndices.initialize<int>(cc, exceptionOffsetIndicesVec.size(), "exceptionOffsetIndices");
    if (e.size() > 0) {
        exceptionParamOffsets.upload(e);
        exceptionOffsetIndices.upload(exceptionOffsetIndicesVec);
    }
    chargeBuffer.initialize(cc, cc.getNumThreadBlocks(), cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float), "chargeBuffer");
    cc.clearBuffer(chargeBuffer);
    totalChargeBuffer.initialize(cc, 1, cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float), "totalChargeBuffer");
    cc.clearBuffer(totalChargeBuffer);
    if (hasConstantPH) {
        recomputeFixedConstantPHSums();
        uploadTotalChargeBuffer();

        int maxScatterWg = min(deviceIsCpu ? ComputeContext::ThreadBlockSize : 128, cc.getMaxThreadBlockSize());
        scatterWorkGroupSize = 1;
        while (scatterWorkGroupSize * 2 <= maxScatterWg)
            scatterWorkGroupSize *= 2;

        paramsDefines["SCATTER_GROUP_SIZE"] = cc.intToString(scatterWorkGroupSize);
        paramsDefines["DIRECT_PHI_GROUP_SIZE"] = "64";
        useCudaWarpDirectPhi = (!deviceIsCpu && getPlatform().getName() == "CUDA");
        if (useCudaWarpDirectPhi) {
            paramsDefines["CPH_USE_CUDA_WARP_PHI"] = "1";
            int numTit = max(1, (int) titratableOrigAtoms.size());
            int maxBlocks = max(1, cc.getNumThreadBlocks());
            int targetWarps = max(512, maxBlocks * 3);
            int numWorkChunks = useDirectPhiBlockBounds ? max(1, (cc.getNumAtomBlocks() + 31) / 32) : max(1, (numParticles + 31) / 32);
            cudaDirectPhiWarpsPerAtomShift = 0;
            int warpsPerAtom = 1;
            while (cudaDirectPhiWarpsPerAtomShift < 3 && numTit * (warpsPerAtom * 2) <= targetWarps && (warpsPerAtom * 2) <= numWorkChunks) {
                warpsPerAtom *= 2;
                cudaDirectPhiWarpsPerAtomShift++;
            }
            paramsDefines["CPH_WARPS_PER_ATOM_SHIFT"] = cc.intToString(cudaDirectPhiWarpsPerAtomShift);
        }
        paramsDefines["CPH_HAS_COULOMB"] = (hasCoulomb ? "1" : "0");
        paramsDefines["CPH_INCLUDE_DIRECT_SPACE"] = (includeDirectSpace ? "1" : "0");
        paramsDefines["CPH_USE_CUTOFF"] = (useCutoff ? "1" : "0");
        paramsDefines["CPH_USE_PERIODIC"] = (usePeriodic ? "1" : "0");
        bool cphUseEwald = (nonbondedMethod == Ewald || nonbondedMethod == PME || nonbondedMethod == LJPME);
        paramsDefines["CPH_USE_EWALD"] = (cphUseEwald ? "1" : "0");
        paramsDefines["CPH_USE_BLOCK_BOUNDS"] = (useDirectPhiBlockBounds ? "1" : "0");
        paramsDefines["CPH_TILE_SIZE"] = cc.intToString(ComputeContext::TileSize);
        paramsDefines["CPH_NUM_ATOMS"] = cc.intToString(numParticles);
        paramsDefines["CPH_NUM_BLOCKS"] = cc.intToString(cc.getNumAtomBlocks());
        if (useCutoff) {
            paramsDefines["CPH_CUTOFF"] = cc.doubleToString(force.getCutoffDistance());
            paramsDefines["CPH_CUTOFF_SQUARED"] = cc.doubleToString(force.getCutoffDistance() * force.getCutoffDistance());
            paramsDefines["CPH_REACTION_FIELD_K"] = cc.doubleToString(reactionFieldK);
            paramsDefines["CPH_REACTION_FIELD_C"] = cc.doubleToString(reactionFieldC);
        }
        if (cphUseEwald)
            paramsDefines["CPH_EWALD_ALPHA"] = cc.doubleToString(alpha);
        if (!scaled14Entries.empty())
            paramsDefines["HAS_SCALED14"] = "1";
        if (!titratableExclusionEntries.empty())
            paramsDefines["HAS_TITRATABLE_EXCLUSIONS"] = "1";
    }
    recomputeParams = true;

    // Initialize the kernel for updating parameters.

    ComputeProgram program = cc.compileProgram(CommonKernelSources::nonbondedParameters, paramsDefines);
    computeParamsKernel = program->createKernel("computeParameters");
    computeExclusionParamsKernel = program->createKernel("computeExclusionParameters");
    computePlasmaCorrectionKernel = program->createKernel("computePlasmaCorrection");
    if (hasConstantPH) {
        scatterAndUpdateTitratableKernel = program->createKernel("scatterAndUpdateTitratableParameters");
        computeDirectAndSelfPhiKernel = program->createKernel("computeConstantPHDirectAndSelfPhi");
        if (useCudaWarpDirectPhi) {
            int totalWarps = max(1, (int) titratableOrigAtoms.size()) << cudaDirectPhiWarpsPerAtomShift;
            int maxBlocks = max(1, cc.getNumThreadBlocks());
            int blockSize = 32;
            if (totalWarps > maxBlocks * 4)
                blockSize = 256;
            else if (totalWarps >= maxBlocks * 2)
                blockSize = 128;
            else if (totalWarps >= max(1, maxBlocks / 2))
                blockSize = 64;
            int maxAllowed = max(32, (min(cc.getMaxThreadBlockSize(), computeDirectAndSelfPhiKernel->getMaxBlockSize()) / 32) * 32);
            cudaDirectPhiBlockSize = min(blockSize, maxAllowed);
        }
        if (paramsDefines.count("INCLUDE_EWALD") > 0)
            addConstantPHEwaldEnergyKernel = program->createKernel("addConstantPHEwaldEnergy");

        cc.setUpdateNonbondedChargesFromHostCallback([this](const vector<double>& origCharges) {
            ContextSelector selector(cc);
            const int numAtoms = cc.getNumAtoms();
            if ((int) origCharges.size() != numAtoms)
                throw OpenMMException("ConstantPHForce: Charge vector size does not match NonbondedForce particle count.");
            const vector<int>& order = cc.getAtomIndex();
            ewaldSelfEnergy = 0.0;
            totalCharge = 0.0;
            const double selfScale = ONE_4PI_EPS0*alpha/sqrt(M_PI);
            for (int devIdx = 0; devIdx < numAtoms; devIdx++) {
                int origIdx = order[devIdx];
                baseParticleParamVec[devIdx].x = (float) origCharges[origIdx];
                ewaldSelfEnergy -= baseParticleParamVec[devIdx].x*baseParticleParamVec[devIdx].x*selfScale;
                totalCharge += baseParticleParamVec[devIdx].x;
                if (doLJPME)
                    ewaldSelfEnergy += baseParticleParamVec[devIdx].z*pow(baseParticleParamVec[devIdx].y*dispersionAlpha, 6)/3.0;
            }
            baseParticleParams.upload(baseParticleParamVec);
            if (!scaled14Entries.empty()) {
                for (const auto& entry : scaled14Entries)
                    baseExceptionParamsVec[entry.slot].x = (float) (entry.coulomb14Scale * origCharges[entry.origAtom1] * origCharges[entry.origAtom2]);
                baseExceptionParams.upload(baseExceptionParamsVec);
            }
            recomputeFixedConstantPHSums();
            uploadTotalChargeBuffer();
            recomputeParams = true;
        });

        cc.setUpdateNonbondedFromGpuTitratableChargesCallback([this](ArrayInterface& titratableAtomsDev, ArrayInterface& titratableChargesDev, int numTitratable) {
            ContextSelector selector(cc);
            ensureKernelsInitialized();
            if (numTitratable > 0) {
                scatterAndUpdateTitratableKernel->setArg(0, numTitratable);
                scatterAndUpdateTitratableKernel->setArg(1, titratableAtomsDev);
                scatterAndUpdateTitratableKernel->setArg(2, titratableChargesDev);
                if (cc.getUseDoublePrecision())
                    scatterAndUpdateTitratableKernel->setArg(6, fixedTotalCharge);
                else
                    scatterAndUpdateTitratableKernel->setArg(6, (float) fixedTotalCharge);
                scatterAndUpdateTitratableKernel->execute(scatterWorkGroupSize, scatterWorkGroupSize);
            }
            if (hasOffsets)
                recomputeParams = true;
        });

        cc.setFinalizeNonbondedPhiCallback([this]() {
            ContextSelector selector(cc);
            ensureKernelsInitialized();
            bool doDirect = nonbondedDirectComputedThisStep && includeDirectSpace && hasCoulomb;
            bool doSelfAndPlasma = nonbondedReciprocalComputedThisStep && (pmeGrid1.isInitialized() || cosSinSums.isInitialized());
            if ((doDirect || doSelfAndPlasma) && !titratableOrigAtoms.empty() && cc.getContextIndex() == 0) {
                double selfCoeff = 0.0;
                double plasmaFactor = 0.0;
                if (doSelfAndPlasma) {
                    Vec3 a, b, c;
                    cc.getPeriodicBoxVectors(a, b, c);
                    double volume = a[0]*b[1]*c[2];
                    selfCoeff = -2.0*ONE_4PI_EPS0*alpha/sqrt(M_PI);
                    plasmaFactor = -1.0/(4.0*EPSILON0*volume*alpha*alpha);
                }
                computeDirectAndSelfPhiKernel->setArg(1, doDirect ? 1 : 0);
                computeDirectAndSelfPhiKernel->setArg(2, doSelfAndPlasma ? 1 : 0);
                if (cc.getUseDoublePrecision()) {
                    computeDirectAndSelfPhiKernel->setArg(3, selfCoeff);
                    computeDirectAndSelfPhiKernel->setArg(4, plasmaFactor);
                }
                else {
                    computeDirectAndSelfPhiKernel->setArg(3, (float) selfCoeff);
                    computeDirectAndSelfPhiKernel->setArg(4, (float) plasmaFactor);
                }
                setPeriodicBoxArgs(cc, computeDirectAndSelfPhiKernel, 16);
                int numTit = (int) titratableOrigAtoms.size();
                if (useCudaWarpDirectPhi) {
                    int totalWarps = numTit << cudaDirectPhiWarpsPerAtomShift;
                    computeDirectAndSelfPhiKernel->execute(totalWarps * 32, cudaDirectPhiBlockSize);
                }
                else {
                    computeDirectAndSelfPhiKernel->execute(numTit * 64, 64);
                }
            }
        });

        if (!cc.getPendingNonbondedCharges().empty()) {
            cc.getUpdateNonbondedChargesFromHostCallback()(cc.getPendingNonbondedCharges());
            cc.getPendingNonbondedCharges().clear();
        }
    }
    info = new ForceInfo(force, scaled14ScaleMap);
    cc.addForce(info);
}

void CommonCalcNonbondedForceKernel::ensureKernelsInitialized() {
    if (hasInitializedKernel)
        return;
    hasInitializedKernel = true;
    computeParamsKernel->addArg(cc.getEnergyBuffer());
    computeParamsKernel->addArg();
    computeParamsKernel->addArg(cc.getGlobalParamValues());
    computeParamsKernel->addArg(cc.getPaddedNumAtoms());
    computeParamsKernel->addArg(baseParticleParams);
    computeParamsKernel->addArg(cc.getPosq());
    computeParamsKernel->addArg(charges);
    computeParamsKernel->addArg(sigmaEpsilon);
    computeParamsKernel->addArg(particleParamOffsets);
    computeParamsKernel->addArg(particleOffsetIndices);
    computeParamsKernel->addArg(chargeBuffer);
    if (exceptionParams.isInitialized()) {
        computeParamsKernel->addArg((int) exceptionParams.getSize());
        computeParamsKernel->addArg(baseExceptionParams);
        computeParamsKernel->addArg(exceptionParams);
        computeParamsKernel->addArg(exceptionParamOffsets);
        computeParamsKernel->addArg(exceptionOffsetIndices);
    }
    if (exclusionParams.isInitialized()) {
        computeExclusionParamsKernel->addArg(cc.getPosq());
        computeExclusionParamsKernel->addArg(charges);
        computeExclusionParamsKernel->addArg(sigmaEpsilon);
        computeExclusionParamsKernel->addArg((int) exclusionParams.getSize());
        computeExclusionParamsKernel->addArg(exclusionAtoms);
        computeExclusionParamsKernel->addArg(exclusionParams);
    }
    computePlasmaCorrectionKernel->addArg(chargeBuffer);
    computePlasmaCorrectionKernel->addArg(cc.getEnergyBuffer());
    if (cc.getUseDoublePrecision())
        computePlasmaCorrectionKernel->addArg(alpha);
    else
        computePlasmaCorrectionKernel->addArg((float) alpha);
    computePlasmaCorrectionKernel->addArg();
    computePlasmaCorrectionKernel->addArg();
    computePlasmaCorrectionKernel->addArg(totalChargeBuffer);
    if (hasConstantPH) {
        scatterAndUpdateTitratableKernel->addArg();
        scatterAndUpdateTitratableKernel->addArg();
        scatterAndUpdateTitratableKernel->addArg();
        scatterAndUpdateTitratableKernel->addArg(baseParticleParams);
        scatterAndUpdateTitratableKernel->addArg(cc.getPosq());
        scatterAndUpdateTitratableKernel->addArg(charges);
        scatterAndUpdateTitratableKernel->addArg();
        scatterAndUpdateTitratableKernel->addArg(totalChargeBuffer);
        if (!scaled14Entries.empty()) {
            scatterAndUpdateTitratableKernel->addArg((int) scaled14Entries.size());
            scatterAndUpdateTitratableKernel->addArg(scaled14Atoms);
            scatterAndUpdateTitratableKernel->addArg(scaled14Scales);
            scatterAndUpdateTitratableKernel->addArg(baseExceptionParams);
            scatterAndUpdateTitratableKernel->addArg(exceptionParams);
        }
        if (!titratableExclusionEntries.empty()) {
            scatterAndUpdateTitratableKernel->addArg((int) titratableExclusionEntries.size());
            scatterAndUpdateTitratableKernel->addArg(titratableExclusionsDev);
            scatterAndUpdateTitratableKernel->addArg(exclusionParams);
        }

        computeDirectAndSelfPhiKernel->addArg((int) titratableOrigAtoms.size());
        computeDirectAndSelfPhiKernel->addArg();
        computeDirectAndSelfPhiKernel->addArg();
        computeDirectAndSelfPhiKernel->addArg();
        computeDirectAndSelfPhiKernel->addArg();
        computeDirectAndSelfPhiKernel->addArg(titratableAtomsNb);
        computeDirectAndSelfPhiKernel->addArg(cc.getPosq());
        computeDirectAndSelfPhiKernel->addArg(charges);
        computeDirectAndSelfPhiKernel->addArg(totalChargeBuffer);
        computeDirectAndSelfPhiKernel->addArg(titDirectExclOffsetDev);
        computeDirectAndSelfPhiKernel->addArg(titDirectExclPartnersDev);
        computeDirectAndSelfPhiKernel->addArg(titDirectExclBlockRangeDev);
        computeDirectAndSelfPhiKernel->addArg(titScaled14OffsetDev);
        computeDirectAndSelfPhiKernel->addArg(titScaled14PartnersDev);
        computeDirectAndSelfPhiKernel->addArg(titScaled14ScalesDev);
        computeDirectAndSelfPhiKernel->addArg(cc.getElectrostaticPotential());
        for (int i = 0; i < 5; i++)
            computeDirectAndSelfPhiKernel->addArg();
        if (useDirectPhiBlockBounds) {
            computeDirectAndSelfPhiKernel->addArg(cc.getNonbondedUtilities().getBlockCenters());
            computeDirectAndSelfPhiKernel->addArg(cc.getNonbondedUtilities().getBlockBoundingBoxes());
        }

        if (addConstantPHEwaldEnergyKernel != nullptr) {
            addConstantPHEwaldEnergyKernel->addArg((int) titratableOrigAtoms.size());
            addConstantPHEwaldEnergyKernel->addArg(titratableAtomsNb);
            addConstantPHEwaldEnergyKernel->addArg(cc.getPosq());
            addConstantPHEwaldEnergyKernel->addArg(charges);
            addConstantPHEwaldEnergyKernel->addArg(totalChargeBuffer);
            addConstantPHEwaldEnergyKernel->addArg(cc.getEnergyBuffer());
            if (cc.getUseDoublePrecision())
                addConstantPHEwaldEnergyKernel->addArg(alpha);
            else
                addConstantPHEwaldEnergyKernel->addArg((float) alpha);
            addConstantPHEwaldEnergyKernel->addArg();
        }
    }
    if (cosSinSums.isInitialized()) {
        ewaldSumsKernel->addArg(cc.getEnergyBuffer());
        ewaldSumsKernel->addArg(cc.getPosq());
        ewaldSumsKernel->addArg(cosSinSums);
        ewaldSumsKernel->addArg();
        ewaldForcesKernel->addArg(cc.getLongForceBuffer());
        ewaldForcesKernel->addArg(cc.getPosq());
        ewaldForcesKernel->addArg(cosSinSums);
        ewaldForcesKernel->addArg();
        if (hasConstantPH) {
            ewaldForcesKernel->addArg(cc.getElectrostaticPotential());
            ewaldForcesKernel->addArg(cc.getIsTitratableAtom());
        }
    }
    if (pmeGrid1.isInitialized()) {
        // Create kernels for Coulomb PME.

        map<string, string> replacements;
        replacements["CHARGE"] = (usePosqCharges ? "pos.w" : "charges[atom]");
        ComputeProgram program = cc.compileProgram(cc.replaceStrings(CommonKernelSources::pme, replacements), pmeDefines);
        pmeGridIndexKernel = program->createKernel("findAtomGridIndex");
        pmeSpreadChargeKernel = program->createKernel("gridSpreadCharge");
        pmeConvolutionKernel = program->createKernel("reciprocalConvolution");
        pmeEvalEnergyKernel = program->createKernel("gridEvaluateEnergy");
        pmeInterpolateForceKernel = program->createKernel("gridInterpolateForce");
        pmeGridIndexKernel->addArg(cc.getPosq());
        pmeGridIndexKernel->addArg(pmeAtomGridIndex);
        for (int i = 0; i < 8; i++)
            pmeGridIndexKernel->addArg();
        pmeSpreadChargeKernel->addArg(cc.getPosq());
        if (useFixedPointChargeSpreading)
            pmeSpreadChargeKernel->addArg(pmeGrid2);
        else
            pmeSpreadChargeKernel->addArg(pmeGrid1);
        for (int i = 0; i < 8; i++)
            pmeSpreadChargeKernel->addArg();
        pmeSpreadChargeKernel->addArg(pmeAtomGridIndex);
        pmeSpreadChargeKernel->addArg(charges);
        pmeConvolutionKernel->addArg(pmeGrid2);
        pmeConvolutionKernel->addArg(pmeBsplineModuliX);
        pmeConvolutionKernel->addArg(pmeBsplineModuliY);
        pmeConvolutionKernel->addArg(pmeBsplineModuliZ);
        for (int i = 0; i < 3; i++)
            pmeConvolutionKernel->addArg();
        pmeEvalEnergyKernel->addArg(pmeGrid2);
        if (usePmeQueue)
            pmeEvalEnergyKernel->addArg(pmeEnergyBuffer);
        else
            pmeEvalEnergyKernel->addArg(cc.getEnergyBuffer());
        pmeEvalEnergyKernel->addArg(pmeBsplineModuliX);
        pmeEvalEnergyKernel->addArg(pmeBsplineModuliY);
        pmeEvalEnergyKernel->addArg(pmeBsplineModuliZ);
        for (int i = 0; i < 3; i++)
            pmeEvalEnergyKernel->addArg();
        pmeInterpolateForceKernel->addArg(cc.getPosq());
        pmeInterpolateForceKernel->addArg(cc.getLongForceBuffer());
        pmeInterpolateForceKernel->addArg(pmeGrid1);
        for (int i = 0; i < 8; i++)
            pmeInterpolateForceKernel->addArg();
        pmeInterpolateForceKernel->addArg(pmeAtomGridIndex);
        pmeInterpolateForceKernel->addArg(charges);
        if (hasConstantPH) {
            pmeInterpolateForceKernel->addArg(cc.getElectrostaticPotential());
            pmeInterpolateForceKernel->addArg(cc.getIsTitratableAtom());
        }
        if (useFixedPointChargeSpreading) {
            pmeFinishSpreadChargeKernel = program->createKernel("finishSpreadCharge");
            pmeFinishSpreadChargeKernel->addArg(pmeGrid2);
            pmeFinishSpreadChargeKernel->addArg(pmeGrid1);
        }
        if (usePmeQueue)
            syncQueue->setKernel(program->createKernel("addEnergy"));

        if (doLJPME) {
            // Create kernels for LJ PME.

            pmeDefines["EWALD_ALPHA"] = cc.doubleToString(dispersionAlpha);
            pmeDefines["GRID_SIZE_X"] = cc.intToString(dispersionGridSizeX);
            pmeDefines["GRID_SIZE_Y"] = cc.intToString(dispersionGridSizeY);
            pmeDefines["GRID_SIZE_Z"] = cc.intToString(dispersionGridSizeZ);
            pmeDefines["EPSILON_FACTOR"] = "1";
            pmeDefines["RECIP_EXP_FACTOR"] = cc.doubleToString(M_PI*M_PI/(dispersionAlpha*dispersionAlpha));
            pmeDefines["USE_LJPME"] = "1";
            pmeDefines["CHARGE_FROM_SIGEPS"] = "1";
            program = cc.compileProgram(CommonKernelSources::pme, pmeDefines);
            pmeDispersionGridIndexKernel = program->createKernel("findAtomGridIndex");
            pmeDispersionSpreadChargeKernel = program->createKernel("gridSpreadCharge");
            pmeDispersionConvolutionKernel = program->createKernel("reciprocalConvolution");
            pmeDispersionEvalEnergyKernel = program->createKernel("gridEvaluateEnergy");
            pmeDispersionInterpolateForceKernel = program->createKernel("gridInterpolateForce");
            pmeDispersionGridIndexKernel->addArg(cc.getPosq());
            pmeDispersionGridIndexKernel->addArg(pmeAtomGridIndex);
            for (int i = 0; i < 8; i++)
                pmeDispersionGridIndexKernel->addArg();
            pmeDispersionSpreadChargeKernel->addArg(cc.getPosq());
            if (useFixedPointChargeSpreading)
                pmeDispersionSpreadChargeKernel->addArg(pmeGrid2);
            else
                pmeDispersionSpreadChargeKernel->addArg(pmeGrid1);
            for (int i = 0; i < 8; i++)
                pmeDispersionSpreadChargeKernel->addArg();
            pmeDispersionSpreadChargeKernel->addArg(pmeAtomGridIndex);
            pmeDispersionSpreadChargeKernel->addArg(sigmaEpsilon);
            pmeDispersionConvolutionKernel->addArg(pmeGrid2);
            pmeDispersionConvolutionKernel->addArg(pmeDispersionBsplineModuliX);
            pmeDispersionConvolutionKernel->addArg(pmeDispersionBsplineModuliY);
            pmeDispersionConvolutionKernel->addArg(pmeDispersionBsplineModuliZ);
            for (int i = 0; i < 3; i++)
                pmeDispersionConvolutionKernel->addArg();
            pmeDispersionEvalEnergyKernel->addArg(pmeGrid2);
            if (usePmeQueue)
                pmeDispersionEvalEnergyKernel->addArg(pmeEnergyBuffer);
            else
                pmeDispersionEvalEnergyKernel->addArg(cc.getEnergyBuffer());
            pmeDispersionEvalEnergyKernel->addArg(pmeDispersionBsplineModuliX);
            pmeDispersionEvalEnergyKernel->addArg(pmeDispersionBsplineModuliY);
            pmeDispersionEvalEnergyKernel->addArg(pmeDispersionBsplineModuliZ);
            for (int i = 0; i < 3; i++)
                pmeDispersionEvalEnergyKernel->addArg();
            pmeDispersionInterpolateForceKernel->addArg(cc.getPosq());
            pmeDispersionInterpolateForceKernel->addArg(cc.getLongForceBuffer());
            pmeDispersionInterpolateForceKernel->addArg(pmeGrid1);
            for (int i = 0; i < 8; i++)
                pmeDispersionInterpolateForceKernel->addArg();
            pmeDispersionInterpolateForceKernel->addArg(pmeAtomGridIndex);
            pmeDispersionInterpolateForceKernel->addArg(sigmaEpsilon);
            if (useFixedPointChargeSpreading) {
                pmeDispersionFinishSpreadChargeKernel = program->createKernel("finishSpreadCharge");
                pmeDispersionFinishSpreadChargeKernel->addArg(pmeGrid2);
                pmeDispersionFinishSpreadChargeKernel->addArg(pmeGrid1);
            }
        }
    }
}

double CommonCalcNonbondedForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy, bool includeDirect, bool includeReciprocal) {
    ContextSelector selector(cc);
    ensureKernelsInitialized();
    if (!includeDirect && !includeReciprocal)
        return 0.0;
    if (hasConstantPH) {
        if (!cc.getNonbondedComputedThisStep()) {
            cc.setNonbondedComputedThisStep(true);
            nonbondedDirectComputedThisStep = false;
            nonbondedReciprocalComputedThisStep = false;
        }
        if (includeDirect)
            nonbondedDirectComputedThisStep = true;
        if (includeReciprocal)
            nonbondedReciprocalComputedThisStep = true;
    }

    // Update particle and exception parameters.

    for (auto param : paramValues) {
        double value = context.getParameter(param.first);
        if (value != param.second) {
            paramValues[param.first] = value;
            recomputeParams = true;
        }
    }
    double energy = 0.0;
    if (!hasConstantPH && includeReciprocal && (pmeGrid1.isInitialized() || cosSinSums.isInitialized())) {
        Vec3 a, b, c;
        cc.getPeriodicBoxVectors(a, b, c);
        double volume = a[0]*b[1]*c[2];
        energy = (double) ewaldSelfEnergy - totalCharge*totalCharge/(8*EPSILON0*volume*alpha*alpha);
    }
    if (recomputeParams || hasOffsets) {
        computeParamsKernel->setArg(1, (int) (includeEnergy && includeReciprocal));
        computeParamsKernel->execute(cc.getNumAtoms());
        if (exclusionParams.isInitialized())
            computeExclusionParamsKernel->execute(exclusionParams.getSize());
        if (usePmeQueue) {
            paramsSyncEvent->enqueue();
            paramsSyncEvent->queueWait(pmeQueue);
        }
        if (hasOffsets || hasConstantPH) {
            // The Ewald self energy was computed in the kernel.

            energy = 0.0;
            if ((pmeGrid1.isInitialized() || cosSinSums.isInitialized()) && includeReciprocal) {
                // Invoke a kernel to compute the correction for the neutralizing plasma.

                Vec3 a, b, c;
                cc.getPeriodicBoxVectors(a, b, c);
                double volume = a[0]*b[1]*c[2];
                if (cc.getUseDoublePrecision())
                    computePlasmaCorrectionKernel->setArg(3, volume);
                else
                    computePlasmaCorrectionKernel->setArg(3, (float) volume);
                computePlasmaCorrectionKernel->setArg(4, (int) includeEnergy);
                computePlasmaCorrectionKernel->execute(ComputeContext::ThreadBlockSize, ComputeContext::ThreadBlockSize);
            }
        }
        recomputeParams = false;
    }
    else if (hasConstantPH && includeEnergy && includeReciprocal && (pmeGrid1.isInitialized() || cosSinSums.isInitialized())) {
        Vec3 a, b, c;
        cc.getPeriodicBoxVectors(a, b, c);
        double volume = a[0]*b[1]*c[2];
        energy = fixedEwaldSelfEnergy;
        if (cc.getUseDoublePrecision())
            addConstantPHEwaldEnergyKernel->setArg(7, volume);
        else
            addConstantPHEwaldEnergyKernel->setArg(7, (float) volume);
        addConstantPHEwaldEnergyKernel->execute(ComputeContext::ThreadBlockSize, ComputeContext::ThreadBlockSize);
    }
    if (useCpuPme && pmeio != NULL) {
        Vec3 boxVectors[3];
        cc.getPeriodicBoxVectors(boxVectors[0], boxVectors[1], boxVectors[2]);
        cpuPme.getAs<CalcPmeReciprocalForceKernel>().beginComputation(*pmeio, boxVectors, includeEnergy, true, false);
    }

    // Do reciprocal space calculations.

    if (cosSinSums.isInitialized() && includeReciprocal) {
        Vec3 a, b, c;
        cc.getPeriodicBoxVectors(a, b, c);
        if (cc.getUseDoublePrecision()) {
            ewaldSumsKernel->setArg(3, mm_double4(a[0], b[1], c[2], 0));
            ewaldForcesKernel->setArg(3, mm_double4(a[0], b[1], c[2], 0));
        }
        else {
            ewaldSumsKernel->setArg(3, mm_float4((float) a[0], (float) b[1], (float) c[2], 0));
            ewaldForcesKernel->setArg(3, mm_float4((float) a[0], (float) b[1], (float) c[2], 0));
        }
        ewaldSumsKernel->execute(cosSinSums.getSize());
        ewaldForcesKernel->execute(cc.getNumAtoms());
    }
    if (pmeGrid1.isInitialized() && includeReciprocal) {
        if (usePmeQueue)
            cc.setCurrentQueue(pmeQueue);

        // Invert the periodic box vectors.

        Vec3 boxVectors[3];
        cc.getPeriodicBoxVectors(boxVectors[0], boxVectors[1], boxVectors[2]);
        double determinant = boxVectors[0][0]*boxVectors[1][1]*boxVectors[2][2];
        double scale = 1.0/determinant;
        mm_double4 recipBoxVectors[3];
        recipBoxVectors[0] = mm_double4(boxVectors[1][1]*boxVectors[2][2]*scale, 0, 0, 0);
        recipBoxVectors[1] = mm_double4(-boxVectors[1][0]*boxVectors[2][2]*scale, boxVectors[0][0]*boxVectors[2][2]*scale, 0, 0);
        recipBoxVectors[2] = mm_double4((boxVectors[1][0]*boxVectors[2][1]-boxVectors[1][1]*boxVectors[2][0])*scale, -boxVectors[0][0]*boxVectors[2][1]*scale, boxVectors[0][0]*boxVectors[1][1]*scale, 0);
        mm_float4 recipBoxVectorsFloat[3];
        for (int i = 0; i < 3; i++)
            recipBoxVectorsFloat[i] = mm_float4((float) recipBoxVectors[i].x, (float) recipBoxVectors[i].y, (float) recipBoxVectors[i].z, 0);

        // Execute the reciprocal space kernels.

        if (hasCoulomb) {
            if (stepsToSort <= 0 || doLJPME) {
                setPeriodicBoxArgs(cc, pmeGridIndexKernel, 2);
                if (cc.getUseDoublePrecision()) {
                    pmeGridIndexKernel->setArg(7, recipBoxVectors[0]);
                    pmeGridIndexKernel->setArg(8, recipBoxVectors[1]);
                    pmeGridIndexKernel->setArg(9, recipBoxVectors[2]);
                }
                else {
                    pmeGridIndexKernel->setArg(7, recipBoxVectorsFloat[0]);
                    pmeGridIndexKernel->setArg(8, recipBoxVectorsFloat[1]);
                    pmeGridIndexKernel->setArg(9, recipBoxVectorsFloat[2]);
                }
                pmeGridIndexKernel->execute(cc.getNumAtoms());
                sort->sort(pmeAtomGridIndex);
                stepsToSort = (cc.getNumAtoms() > 15000) ? 1 : 3;
            }
            else
                stepsToSort--;
            setPeriodicBoxArgs(cc, pmeSpreadChargeKernel, 2);
            if (cc.getUseDoublePrecision()) {
                pmeSpreadChargeKernel->setArg(7, recipBoxVectors[0]);
                pmeSpreadChargeKernel->setArg(8, recipBoxVectors[1]);
                pmeSpreadChargeKernel->setArg(9, recipBoxVectors[2]);
            }
            else {
                pmeSpreadChargeKernel->setArg(7, recipBoxVectorsFloat[0]);
                pmeSpreadChargeKernel->setArg(8, recipBoxVectorsFloat[1]);
                pmeSpreadChargeKernel->setArg(9, recipBoxVectorsFloat[2]);
            }
            pmeSpreadChargeKernel->execute(PmeOrder*cc.getNumAtoms());
            if (useFixedPointChargeSpreading)
                pmeFinishSpreadChargeKernel->execute(gridSizeX*gridSizeY*gridSizeZ);
            fft->execFFT(pmeGrid1, pmeGrid2, true);
            if (cc.getUseDoublePrecision()) {
                pmeConvolutionKernel->setArg<mm_double4>(4, recipBoxVectors[0]);
                pmeConvolutionKernel->setArg<mm_double4>(5, recipBoxVectors[1]);
                pmeConvolutionKernel->setArg<mm_double4>(6, recipBoxVectors[2]);
                pmeEvalEnergyKernel->setArg<mm_double4>(5, recipBoxVectors[0]);
                pmeEvalEnergyKernel->setArg<mm_double4>(6, recipBoxVectors[1]);
                pmeEvalEnergyKernel->setArg<mm_double4>(7, recipBoxVectors[2]);
            }
            else {
                pmeConvolutionKernel->setArg<mm_float4>(4, recipBoxVectorsFloat[0]);
                pmeConvolutionKernel->setArg<mm_float4>(5, recipBoxVectorsFloat[1]);
                pmeConvolutionKernel->setArg<mm_float4>(6, recipBoxVectorsFloat[2]);
                pmeEvalEnergyKernel->setArg<mm_float4>(5, recipBoxVectorsFloat[0]);
                pmeEvalEnergyKernel->setArg<mm_float4>(6, recipBoxVectorsFloat[1]);
                pmeEvalEnergyKernel->setArg<mm_float4>(7, recipBoxVectorsFloat[2]);
            }
            if (includeEnergy)
                pmeEvalEnergyKernel->execute(gridSizeX*gridSizeY*gridSizeZ);
            pmeConvolutionKernel->execute(gridSizeX*gridSizeY*gridSizeZ);
            fft->execFFT(pmeGrid2, pmeGrid1, false);
            setPeriodicBoxArgs(cc, pmeInterpolateForceKernel, 3);
            if (cc.getUseDoublePrecision()) {
                pmeInterpolateForceKernel->setArg(8, recipBoxVectors[0]);
                pmeInterpolateForceKernel->setArg(9, recipBoxVectors[1]);
                pmeInterpolateForceKernel->setArg(10, recipBoxVectors[2]);
            }
            else {
                pmeInterpolateForceKernel->setArg(8, recipBoxVectorsFloat[0]);
                pmeInterpolateForceKernel->setArg(9, recipBoxVectorsFloat[1]);
                pmeInterpolateForceKernel->setArg(10, recipBoxVectorsFloat[2]);
            }
            if (deviceIsCpu)
                pmeInterpolateForceKernel->execute(cc.getNumThreadBlocks(), 1);
            else
                pmeInterpolateForceKernel->execute(cc.getNumAtoms());
        }

        if (doLJPME && hasLJ) {
            setPeriodicBoxArgs(cc, pmeDispersionGridIndexKernel, 2);
            if (cc.getUseDoublePrecision()) {
                pmeDispersionGridIndexKernel->setArg(7, recipBoxVectors[0]);
                pmeDispersionGridIndexKernel->setArg(8, recipBoxVectors[1]);
                pmeDispersionGridIndexKernel->setArg(9, recipBoxVectors[2]);
            }
            else {
                pmeDispersionGridIndexKernel->setArg(7, recipBoxVectorsFloat[0]);
                pmeDispersionGridIndexKernel->setArg(8, recipBoxVectorsFloat[1]);
                pmeDispersionGridIndexKernel->setArg(9, recipBoxVectorsFloat[2]);
            }
            pmeDispersionGridIndexKernel->execute(cc.getNumAtoms());
            sort->sort(pmeAtomGridIndex);
            if (useFixedPointChargeSpreading)
                cc.clearBuffer(pmeGrid2);
            else
                cc.clearBuffer(pmeGrid1);
            setPeriodicBoxArgs(cc, pmeDispersionSpreadChargeKernel, 2);
            if (cc.getUseDoublePrecision()) {
                pmeDispersionSpreadChargeKernel->setArg(7, recipBoxVectors[0]);
                pmeDispersionSpreadChargeKernel->setArg(8, recipBoxVectors[1]);
                pmeDispersionSpreadChargeKernel->setArg(9, recipBoxVectors[2]);
            }
            else {
                pmeDispersionSpreadChargeKernel->setArg(7, recipBoxVectorsFloat[0]);
                pmeDispersionSpreadChargeKernel->setArg(8, recipBoxVectorsFloat[1]);
                pmeDispersionSpreadChargeKernel->setArg(9, recipBoxVectorsFloat[2]);
            }
            pmeDispersionSpreadChargeKernel->execute(PmeOrder*cc.getNumAtoms());
            if (useFixedPointChargeSpreading)
                pmeDispersionFinishSpreadChargeKernel->execute(gridSizeX*gridSizeY*gridSizeZ);
            dispersionFft->execFFT(pmeGrid1, pmeGrid2, true);
            if (cc.getUseDoublePrecision()) {
                pmeDispersionConvolutionKernel->setArg(4, recipBoxVectors[0]);
                pmeDispersionConvolutionKernel->setArg(5, recipBoxVectors[1]);
                pmeDispersionConvolutionKernel->setArg(6, recipBoxVectors[2]);
                pmeDispersionEvalEnergyKernel->setArg(5, recipBoxVectors[0]);
                pmeDispersionEvalEnergyKernel->setArg(6, recipBoxVectors[1]);
                pmeDispersionEvalEnergyKernel->setArg(7, recipBoxVectors[2]);
            }
            else {
                pmeDispersionConvolutionKernel->setArg(4, recipBoxVectorsFloat[0]);
                pmeDispersionConvolutionKernel->setArg(5, recipBoxVectorsFloat[1]);
                pmeDispersionConvolutionKernel->setArg(6, recipBoxVectorsFloat[2]);
                pmeDispersionEvalEnergyKernel->setArg(5, recipBoxVectorsFloat[0]);
                pmeDispersionEvalEnergyKernel->setArg(6, recipBoxVectorsFloat[1]);
                pmeDispersionEvalEnergyKernel->setArg(7, recipBoxVectorsFloat[2]);
            }
            if (!hasCoulomb)
                cc.clearBuffer(pmeEnergyBuffer);
            if (includeEnergy)
                pmeDispersionEvalEnergyKernel->execute(gridSizeX*gridSizeY*gridSizeZ);
            pmeDispersionConvolutionKernel->execute(gridSizeX*gridSizeY*gridSizeZ);
            dispersionFft->execFFT(pmeGrid2, pmeGrid1, false);
            setPeriodicBoxArgs(cc, pmeDispersionInterpolateForceKernel, 3);
            if (cc.getUseDoublePrecision()) {
                pmeDispersionInterpolateForceKernel->setArg(8, recipBoxVectors[0]);
                pmeDispersionInterpolateForceKernel->setArg(9, recipBoxVectors[1]);
                pmeDispersionInterpolateForceKernel->setArg(10, recipBoxVectors[2]);
            }
            else {
                pmeDispersionInterpolateForceKernel->setArg(8, recipBoxVectorsFloat[0]);
                pmeDispersionInterpolateForceKernel->setArg(9, recipBoxVectorsFloat[1]);
                pmeDispersionInterpolateForceKernel->setArg(10, recipBoxVectorsFloat[2]);
            }
            if (deviceIsCpu)
                pmeDispersionInterpolateForceKernel->execute(cc.getNumThreadBlocks(), 1);
            else
                pmeDispersionInterpolateForceKernel->execute(cc.getNumAtoms());
        }
        if (usePmeQueue) {
            pmeSyncEvent->enqueue();
            cc.restoreDefaultQueue();
        }
    }
    if (dispersionCoefficient != 0.0 && includeDirect) {
        Vec3 a, b, c;
        cc.getPeriodicBoxVectors(a, b, c);
        energy += dispersionCoefficient/(a[0]*b[1]*c[2]);
    }
    return energy;
}

void CommonCalcNonbondedForceKernel::copyParametersToContext(ContextImpl& context, const NonbondedForce& force, int firstParticle, int lastParticle, int firstException, int lastException) {
    // Make sure the new parameters are acceptable.  Only parameters in the changed ranges
    // can have become unacceptable, except that offsets may refer to any exception.

    ContextSelector selector(cc);
    if (force.getNumParticles() != cc.getNumAtoms())
        throw OpenMMException("updateParametersInContext: The number of particles has changed");
    if (force.getNumExceptions() != (int) exceptionIndex.size())
        throw OpenMMException("updateParametersInContext: The number of exceptions has changed");
    if (!hasCoulomb || !hasLJ) {
        for (int i = firstParticle; i <= lastParticle; i++) {
            double charge, sigma, epsilon;
            force.getParticleParameters(i, charge, sigma, epsilon);
            if (!hasCoulomb && charge != 0.0)
                throw OpenMMException("updateParametersInContext: The nonbonded force kernel does not include Coulomb interactions, because all charges were originally 0");
            if (!hasLJ && epsilon != 0.0)
                throw OpenMMException("updateParametersInContext: The nonbonded force kernel does not include Lennard-Jones interactions, because all epsilons were originally 0");
        }
    }
    for (int i = 0; i < force.getNumExceptionParameterOffsets(); i++) {
        string param;
        int exception;
        double charge, sigma, epsilon;
        force.getExceptionParameterOffset(i, param, exception, charge, sigma, epsilon);
        if (exceptionIndex[exception] < 0)
            throw OpenMMException("updateParametersInContext: The set of non-excluded exceptions has changed");
    }
    int numContexts = cc.getNumContexts();
    int startIndex = cc.getContextIndex()*exceptions.size()/numContexts;
    int endIndex = (cc.getContextIndex()+1)*exceptions.size()/numContexts;
    int numExceptions = endIndex-startIndex;

    // Record the exceptions.  An exception that was excluded must stay excluded.  The
    // changed exceptions are contiguous in the force, and exceptionIndex preserves their
    // order, so they are contiguous in this context's array too.

    int first = numExceptions, last = -1;
    for (int i = firstException; i <= lastException; i++) {
        int particle1, particle2;
        double chargeProd, sigma, epsilon;
        force.getExceptionParameters(i, particle1, particle2, chargeProd, sigma, epsilon);
        if (exceptionIndex[i] < 0) {
            if (chargeProd != 0.0 || epsilon != 0.0)
                throw OpenMMException("updateParametersInContext: The set of non-excluded exceptions has changed");
            continue;
        }
        int index = exceptionIndex[i]-startIndex;
        if (index < 0 || index >= numExceptions)
            continue;
        if (make_pair(particle1, particle2) != exceptionAtoms[index])
            throw OpenMMException("updateParametersInContext: The set of non-excluded exceptions has changed");
        baseExceptionParamsVec[index] = mm_float4(chargeProd, sigma, epsilon, 0);
        first = min(first, index);
        last = max(last, index);
    }
    if (first <= last)
        baseExceptionParams.uploadSubArray(&baseExceptionParamsVec[first], first, last-first+1);

    // Record the per-particle parameters.

    if (firstParticle <= lastParticle) {
        for (int i = firstParticle; i <= lastParticle; i++) {
            // Subtract the old contribution to self energy.  Because they are accumulated in fixed point, this is exact.

            mm_float4& params = baseParticleParamVec[i];
            ewaldSelfEnergy += params.x*params.x*ONE_4PI_EPS0*alpha/sqrt(M_PI);
            totalCharge -= params.x;
            if (doLJPME)
                ewaldSelfEnergy -= params.z*pow(params.y*dispersionAlpha, 6)/3.0;

            // Update the parameters.

            double charge, sigma, epsilon;
            force.getParticleParameters(i, charge, sigma, epsilon);
            params = mm_float4(charge, sigma, epsilon, 0);

            // Add in the new contribution to self energy.

            ewaldSelfEnergy -= params.x*params.x*ONE_4PI_EPS0*alpha/sqrt(M_PI);
            totalCharge += params.x;
            if (doLJPME)
                ewaldSelfEnergy += params.z*pow(params.y*dispersionAlpha, 6)/3.0;
        }
        baseParticleParams.uploadSubArray(&baseParticleParamVec[firstParticle], firstParticle, lastParticle-firstParticle+1);
    }

    // Record parameter offsets.

    if (max(force.getNumParticleParameterOffsets(), 1) != particleParamOffsets.getSize())
        throw OpenMMException("updateParametersInContext: The number of particle parameter offsets has changed");
    if (force.getNumParticleParameterOffsets() > 0 || force.getNumExceptionParameterOffsets() > 0) {
        vector<vector<mm_float4> > particleOffsetVec(force.getNumParticles());
        vector<vector<mm_float4> > exceptionOffsetVec(numExceptions);
        for (int i = 0; i < force.getNumParticleParameterOffsets(); i++) {
            string param;
            int particle;
            double charge, sigma, epsilon;
            force.getParticleParameterOffset(i, param, particle, charge, sigma, epsilon);
            auto paramIndex = paramIndices.find(param);
            if (paramIndex == paramIndices.end())
                throw OpenMMException("updateParametersInContext: The parameter of a particle parameter offset has changed");
            particleOffsetVec[particle].push_back(mm_float4(charge, sigma, epsilon, paramIndex->second));
        }
        for (int i = 0; i < force.getNumExceptionParameterOffsets(); i++) {
            string param;
            int exception;
            double charge, sigma, epsilon;
            force.getExceptionParameterOffset(i, param, exception, charge, sigma, epsilon);
            int index = exceptionIndex[exception];
            if (index < startIndex || index >= endIndex)
                continue;
            auto paramIndex = paramIndices.find(param);
            if (paramIndex == paramIndices.end())
                throw OpenMMException("updateParametersInContext: The parameter of an exception parameter offset has changed");
            exceptionOffsetVec[index-startIndex].push_back(mm_float4(charge, sigma, epsilon, paramIndex->second));
        }
        vector<mm_float4> p, e;
        for (int i = 0; i < particleOffsetVec.size(); i++)
            for (int j = 0; j < particleOffsetVec[i].size(); j++)
                p.push_back(particleOffsetVec[i][j]);
        for (int i = 0; i < exceptionOffsetVec.size(); i++)
            for (int j = 0; j < exceptionOffsetVec[i].size(); j++)
                e.push_back(exceptionOffsetVec[i][j]);
        if (force.getNumParticleParameterOffsets() > 0)
            particleParamOffsets.upload(p);
        if (max((int) e.size(), 1) != exceptionParamOffsets.getSize())
            throw OpenMMException("updateParametersInContext: The number of exception parameter offsets has changed");
        if (e.size() > 0)
            exceptionParamOffsets.upload(e);
    }

    // Compute other values.

    if (force.getUseDispersionCorrection() && cc.getContextIndex() == 0 && (nonbondedMethod == CutoffPeriodic || nonbondedMethod == Ewald || nonbondedMethod == PME))
        dispersionCoefficient = NonbondedForceImpl::calcDispersionCorrection(context.getSystem(), force);
    if (force.getNumParticleParameterOffsets() > 0 || force.getNumExceptionParameterOffsets() > 0)
        cc.invalidateMolecules(info, firstParticle <= lastParticle || force.getNumParticleParameterOffsets() > 0,
                               firstException <= lastException || force.getNumExceptionParameterOffsets() > 0);
    else
        cc.invalidateMolecules(info, firstParticle, lastParticle, firstException, lastException);
    if (hasConstantPH) {
        recomputeFixedConstantPHSums();
        uploadTotalChargeBuffer();
    }
    recomputeParams = true;
}

void CommonCalcNonbondedForceKernel::recomputeFixedConstantPHSums() {
    const int numAtoms = cc.getNumAtoms();
    const vector<int>& order = cc.getAtomIndex();
    const double selfScale = ONE_4PI_EPS0*alpha/sqrt(M_PI);
    fixedTotalCharge = 0.0;
    fixedEwaldSelfEnergy = 0.0;
    for (int devIdx = 0; devIdx < numAtoms; devIdx++) {
        int origIdx = order[devIdx];
        const mm_float4& p = baseParticleParamVec[devIdx];
        if (origIdx < (int) isTitratableOrig.size() && !isTitratableOrig[origIdx]) {
            fixedTotalCharge += p.x;
            fixedEwaldSelfEnergy -= p.x*p.x*selfScale;
        }
        if (doLJPME)
            fixedEwaldSelfEnergy += p.z*pow(p.y*dispersionAlpha, 6)/3.0;
    }
}

void CommonCalcNonbondedForceKernel::uploadTotalChargeBuffer() {
    if (cc.getUseDoublePrecision()) {
        vector<double> tc(1, (double) totalCharge);
        totalChargeBuffer.upload(tc);
    }
    else {
        vector<float> tc(1, (float) totalCharge);
        totalChargeBuffer.upload(tc);
    }
}

void CommonCalcNonbondedForceKernel::getPMEParameters(double& alpha, int& nx, int& ny, int& nz) const {
    if (nonbondedMethod != PME)
        throw OpenMMException("getPMEParametersInContext: This Context is not using PME");
    if (useCpuPme)
        cpuPme.getAs<CalcPmeReciprocalForceKernel>().getPMEParameters(alpha, nx, ny, nz);
    else {
        alpha = this->alpha;
        nx = gridSizeX;
        ny = gridSizeY;
        nz = gridSizeZ;
    }
}

void CommonCalcNonbondedForceKernel::getLJPMEParameters(double& alpha, int& nx, int& ny, int& nz) const {
    if (nonbondedMethod != LJPME)
        throw OpenMMException("getPMEParametersInContext: This Context is not using PME");
    if (useCpuPme)
        //cpuPme.getAs<CalcPmeReciprocalForceKernel>().getLJPMEParameters(alpha, nx, ny, nz);
        throw OpenMMException("getPMEParametersInContext: CPUPME has not been implemented for LJPME yet.");
    else {
        alpha = this->dispersionAlpha;
        nx = dispersionGridSizeX;
        ny = dispersionGridSizeY;
        nz = dispersionGridSizeZ;
    }
}
