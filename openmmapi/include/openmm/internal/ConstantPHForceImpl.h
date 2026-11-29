#ifndef OPENMM_CONSTANTPHFORCEIMPL_H_
#define OPENMM_CONSTANTPHFORCEIMPL_H_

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

#include "ForceImpl.h"
#include "openmm/ConstantPHForce.h"
#include "openmm/Kernel.h"
#include <map>
#include <string>
#include <vector>

namespace OpenMM {

/**
 * This is the internal implementation of ConstantPHForce.
 */

class OPENMM_EXPORT ConstantPHForceImpl : public ForceImpl {
public:
    ConstantPHForceImpl(const ConstantPHForce& owner);
    ~ConstantPHForceImpl();
    void initialize(ContextImpl& context) override;
    const ConstantPHForce& getOwner() const override {
        return owner;
    }
    void updateContextState(ContextImpl& context, bool& forcesInvalid) override {
        // Lambda integration occurs in postStepUpdate() after MD forces & positions advance.
    }
    double calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool includeEnergy, int groups) override;
    void postStepUpdate(ContextImpl& context) override;
    std::map<std::string, double> getDefaultParameters() override {
        return {};
    }
    std::vector<std::string> getKernelNames() override;
    void updateParametersInContext(ContextImpl& context);
    void getLambdas(ContextImpl& context, std::vector<double>& lambdas);
    void setLambdas(ContextImpl& context, const std::vector<double>& lambdas);
    void getLambdaVelocities(ContextImpl& context, std::vector<double>& velocities);
    void setLambdaVelocities(ContextImpl& context, const std::vector<double>& velocities);
    void getDvdl(ContextImpl& context, std::vector<double>& dvdl);
    void getDvdlComponents(ContextImpl& context,
                           std::vector<double>& dvdlElec,
                           std::vector<double>& dvdlMM,
                           std::vector<double>& dvdlPH,
                           std::vector<double>& dvdlDwp);
    void getLambdaPotentialEnergies(ContextImpl& context,
                                    double& energyMM,
                                    double& energyPH,
                                    double& energyDwp);
    void getElectrostaticPotentials(ContextImpl& context, std::vector<double>& potentials);
private:
    const ConstantPHForce& owner;
    Kernel kernel;
};

} // namespace OpenMM

#endif /*OPENMM_CONSTANTPHFORCEIMPL_H_*/
