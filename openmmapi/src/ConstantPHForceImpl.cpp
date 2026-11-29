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

#include "openmm/internal/ConstantPHForceImpl.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/kernels.h"
#include <sstream>

using namespace OpenMM;
using namespace std;

ConstantPHForceImpl::ConstantPHForceImpl(const ConstantPHForce& owner) : owner(owner) {
    forceGroup = owner.getForceGroup();
}

ConstantPHForceImpl::~ConstantPHForceImpl() {
}

void ConstantPHForceImpl::initialize(ContextImpl& context) {
    const System& system = context.getSystem();
    const int numParticles = system.getNumParticles();
    if (!owner.isCalibrationMode() && owner.getLambdaMass() <= 0.0)
        throw OpenMMException("ConstantPHForce: lambdaMass must be positive for non-calibration simulations.");

    for (int i = 0; i < owner.getNumSites(); ++i) {
        int typeIndex = 0;
        vector<int> particles;
        vector<double> initialLambdas;
        double barrier = 0.0;
        int chargeConstraintGroup = 0;
        bool isBuffer = false;
        int bufferMultiplier = 1;
        owner.getSiteParameters(i, typeIndex, particles, initialLambdas,
                                barrier, chargeConstraintGroup, isBuffer, bufferMultiplier);
        for (int p : particles) {
            if (p < 0 || p >= numParticles) {
                stringstream msg;
                msg << "ConstantPHForce: Site " << i << " contains out-of-range particle index " << p;
                throw OpenMMException(msg.str());
            }
        }
    }

    for (int i = 0; i < owner.getNumScaled14Exceptions(); ++i) {
        int p1 = 0, p2 = 0;
        double scale = 0.0;
        owner.getScaled14ExceptionParameters(i, p1, p2, scale);
        if (p1 < 0 || p1 >= numParticles || p2 < 0 || p2 >= numParticles) {
            stringstream msg;
            msg << "ConstantPHForce: Scaled 1-4 exception " << i << " contains out-of-range particle index";
            throw OpenMMException(msg.str());
        }
    }

    kernel = context.getPlatform().createKernel(CalcConstantPHForceKernel::Name(), context);
    kernel.getAs<CalcConstantPHForceKernel>().initialize(system, owner);
}

double ConstantPHForceImpl::calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool includeEnergy, int groups) {
    if ((groups & (1 << forceGroup)) != 0)
        return kernel.getAs<CalcConstantPHForceKernel>().execute(context, includeForces, includeEnergy);
    return 0.0;
}

void ConstantPHForceImpl::postStepUpdate(ContextImpl& context) {
    kernel.getAs<CalcConstantPHForceKernel>().postStepUpdate(context);
    if (!owner.isCalibrationMode())
        context.systemChanged();
}

std::vector<std::string> ConstantPHForceImpl::getKernelNames() {
    return {CalcConstantPHForceKernel::Name()};
}

void ConstantPHForceImpl::updateParametersInContext(ContextImpl& context) {
    kernel.getAs<CalcConstantPHForceKernel>().copyParametersToContext(context, owner);
    context.systemChanged();
}

void ConstantPHForceImpl::getLambdas(ContextImpl& context, std::vector<double>& lambdas) {
    kernel.getAs<CalcConstantPHForceKernel>().getLambdas(context, lambdas);
}

void ConstantPHForceImpl::setLambdas(ContextImpl& context, const std::vector<double>& lambdas) {
    kernel.getAs<CalcConstantPHForceKernel>().setLambdas(context, lambdas);
    context.systemChanged();
}

void ConstantPHForceImpl::getLambdaVelocities(ContextImpl& context, std::vector<double>& velocities) {
    kernel.getAs<CalcConstantPHForceKernel>().getLambdaVelocities(context, velocities);
}

void ConstantPHForceImpl::setLambdaVelocities(ContextImpl& context, const std::vector<double>& velocities) {
    kernel.getAs<CalcConstantPHForceKernel>().setLambdaVelocities(context, velocities);
}

void ConstantPHForceImpl::getDvdl(ContextImpl& context, std::vector<double>& dvdl) {
    kernel.getAs<CalcConstantPHForceKernel>().getDvdl(context, dvdl);
}

void ConstantPHForceImpl::getDvdlComponents(ContextImpl& context,
                                            std::vector<double>& dvdlElec,
                                            std::vector<double>& dvdlMM,
                                            std::vector<double>& dvdlPH,
                                            std::vector<double>& dvdlDwp) {
    kernel.getAs<CalcConstantPHForceKernel>().getDvdlComponents(context, dvdlElec, dvdlMM, dvdlPH, dvdlDwp);
}

void ConstantPHForceImpl::getLambdaPotentialEnergies(ContextImpl& context,
                                                     double& energyMM,
                                                     double& energyPH,
                                                     double& energyDwp) {
    kernel.getAs<CalcConstantPHForceKernel>().getLambdaPotentialEnergies(context, energyMM, energyPH, energyDwp);
}

void ConstantPHForceImpl::getElectrostaticPotentials(ContextImpl& context, std::vector<double>& potentials) {
    kernel.getAs<CalcConstantPHForceKernel>().getElectrostaticPotentials(context, potentials);
}
