#ifndef OPENMM_COMMONCALCCONSTANTPHFORCE_H_
#define OPENMM_COMMONCALCCONSTANTPHFORCE_H_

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

#include "openmm/kernels.h"
#include "openmm/ConstantPHForce.h"
#include "openmm/common/ComputeArray.h"
#include "openmm/common/ComputeContext.h"
#include "openmm/internal/ConstantPHMath.h"
#include <string>
#include <vector>

namespace OpenMM {

/**
 * This kernel is invoked by ConstantPHForce to evaluate lambda-space forces and energies
 * and to advance lambda coordinates during constant-pH molecular dynamics on GPU platforms.
 */
class CommonCalcConstantPHForceKernel : public CalcConstantPHForceKernel {
public:
    CommonCalcConstantPHForceKernel(std::string name, const Platform& platform, ComputeContext& cc, const System& system) :
            CalcConstantPHForceKernel(name, platform), cc(cc), pH(7.0), temperature(300.0),
            lambdaMass(5.0), thermostatTau(2.0), calibrationMode(false), checkLambdaBounds(true),
            hasInitializedKernels(false), numCoords(0), numTitratable(0), numConstraints(0),
            workGroupSize(ComputeContext::ThreadBlockSize) {
    }
    ~CommonCalcConstantPHForceKernel();
    /**
     * Initialize the kernel.
     *
     * @param system     the System this kernel will be applied to
     * @param force      the ConstantPHForce this kernel will be used for
     */
    void initialize(const System& system, const ConstantPHForce& force) override;
    /**
     * Execute the kernel to compute lambda-space forces and/or energies.
     *
     * @param context        the context in which to execute this kernel
     * @param includeForces  true if forces should be calculated
     * @param includeEnergy  true if the energy should be calculated
     * @return the potential energy due to the lambda-space terms
     */
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy) override;
    /**
     * Advance the extended lambda coordinates and velocities by one step and scatter
     * updated partial charges into NonbondedForce directly on GPU.
     *
     * @param context    the context in which to execute this kernel
     */
    void postStepUpdate(ContextImpl& context) override;
    /**
     * Copy updated parameters from ConstantPHForce into the Context.
     *
     * @param context    the context to copy parameters to
     * @param force      the ConstantPHForce to copy the parameters from
     */
    void copyParametersToContext(ContextImpl& context, const ConstantPHForce& force) override;
    /**
     * Get the current lambda coordinate values.
     */
    void getLambdas(ContextImpl& context, std::vector<double>& lambdas) override;
    /**
     * Set the current lambda coordinate values and update atomic charges in NonbondedForce.
     */
    void setLambdas(ContextImpl& context, const std::vector<double>& lambdas) override;
    /**
     * Get the current lambda velocities.
     */
    void getLambdaVelocities(ContextImpl& context, std::vector<double>& velocities) override;
    /**
     * Set the current lambda velocities.
     */
    void setLambdaVelocities(ContextImpl& context, const std::vector<double>& velocities) override;
    /**
     * Get the current total dV/dlambda for each lambda coordinate.
     */
    void getDvdl(ContextImpl& context, std::vector<double>& dvdl) override;
    /**
     * Get the individual dV/dlambda components for each lambda coordinate.
     */
    void getDvdlComponents(ContextImpl& context,
                           std::vector<double>& dvdlElec,
                           std::vector<double>& dvdlMM,
                           std::vector<double>& dvdlPH,
                           std::vector<double>& dvdlDwp) override;
    /**
     * Get the lambda-space potential energy components (MM, pH, and double-well).
     */
    void getLambdaPotentialEnergies(ContextImpl& context,
                                    double& energyMM,
                                    double& energyPH,
                                    double& energyDwp) override;
    /**
     * Get the per-atom electrostatic potentials dV_elec/dq_i from the most recent evaluation.
     */
    void getElectrostaticPotentials(ContextImpl& context, std::vector<double>& potentials) override;

private:
    class ForceInfo;
    class ReorderListener;

    void uploadDfArray(ComputeArray& arr, const std::vector<double>& values);
    void downloadDfArray(ComputeArray& arr, std::vector<double>& out, int count);
    void setDfArg(ComputeKernel kernel, int index, double value);
    void rebuildParameterBuffers(bool allocateBuffers);
    void ensureKernelArgsBound();
    void finalizePostPme();
    void checkGpuBoundsError();

    ComputeContext& cc;
    ConstantPHSystemState state;
    std::vector<double> currentCharges;
    double pH, temperature, lambdaMass, thermostatTau;
    bool calibrationMode, checkLambdaBounds, hasInitializedKernels;
    int numCoords, numTitratable, numConstraints, workGroupSize;

    // Host copies of original particle index tables (used by ReorderListener)
    std::vector<int> coordTermOrigAtoms;

    // GPU arrays: dynamic state
    ComputeArray lambdasDev, oldLambdasDev, velocitiesDev;
    ComputeArray dvdlElecDev, dvdlMMDev, dvdlPHDev, dvdlDwpDev, dvdlTotalDev;
    ComputeArray energyMMDev, energyPHDev, energyDwpDev;
    ComputeArray lambdaEnergiesOutDev, boundsErrorDev;

    // GPU arrays: coordinate metadata, DWP, pKa, and phi->dvdlElec reduction
    ComputeArray coordMetaDev, coordBufferMultDev, coordRefPkaDev, dwpParamsDev;
    ComputeArray coordAtomOffsetDev, coordTermAtomsDev, coordTermChargeDiffDev;

    // GPU arrays: 1D & multisite calibration polynomials
    ComputeArray poly1DOffsetDev, poly1DCountDev, poly1DCoeffsDev;
    ComputeArray multiDvdlTermOffsetDev, multiDvdlTermCountDev, multiDvdlTermCoeffsDev;
    ComputeArray multiDvdlTermVarStartDev, multiDvdlTermVarEndDev;
    ComputeArray multiEnergyTermOffsetDev, multiEnergyTermCountDev, multiEnergyTermCoordKDev;
    ComputeArray multiEnergyTermCoeffDiffDev, multiEnergyTermInvDegPlus1Dev;
    ComputeArray multiEnergyTermVarStartDev, multiEnergyTermVarEndDev;
    ComputeArray multiPolyVarCoordDev, multiPolyVarExpDev;

    // GPU arrays: charge scatter & linear constraints
    ComputeArray titratableAtomsDev, titratableChargesDev;
    ComputeArray titratableSiteMetaDev, titratableState0ChargeDev, titratableStateBChargesDev;
    ComputeArray CDev, C0Dev, AinvDev, diffDev, muDev;

    // Compiled GPU kernels
    ComputeKernel reducePhiKernel;
    ComputeKernel evalLambdaKernel;
    ComputeKernel reduceEnergyKernel;
    ComputeKernel leapfrogKernel;
    ComputeKernel bussiKernel;
    ComputeKernel constraintDiffKernel;
    ComputeKernel constraintMuKernel;
    ComputeKernel constraintApplyKernel;
    ComputeKernel checkBoundsKernel;
    ComputeKernel computeChargesKernel;
};

} // namespace OpenMM

#endif /*OPENMM_COMMONCALCCONSTANTPHFORCE_H_*/
