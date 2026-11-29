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

#include "openmm/serialization/ConstantPHForceProxy.h"
#include "openmm/serialization/SerializationNode.h"
#include "openmm/ConstantPHForce.h"
#include "openmm/OpenMMException.h"
#include <string>
#include <vector>

using namespace OpenMM;
using namespace std;

ConstantPHForceProxy::ConstantPHForceProxy() : SerializationProxy("ConstantPHForce") {
}

void ConstantPHForceProxy::serialize(const void* object, SerializationNode& node) const {
    node.setIntProperty("version", 1);
    const ConstantPHForce& force = *reinterpret_cast<const ConstantPHForce*>(object);
    node.setIntProperty("forceGroup", force.getForceGroup());
    node.setStringProperty("name", force.getName());
    node.setDoubleProperty("pH", force.getPH());
    node.setDoubleProperty("temperature", force.getTemperature());
    node.setDoubleProperty("lambdaMass", force.getLambdaMass());
    node.setDoubleProperty("thermostatTau", force.getThermostatTau());
    node.setBoolProperty("calibrationMode", force.isCalibrationMode());
    node.setBoolProperty("useMultiStateConstraints", force.getUseMultiStateConstraints());
    node.setBoolProperty("useChargeConstraints", force.getUseChargeConstraints());
    node.setIntProperty("randomNumberSeed", force.getRandomNumberSeed());
    node.setBoolProperty("checkLambdaBounds", force.getCheckLambdaBounds());

    SerializationNode& groupTypesNode = node.createChildNode("GroupTypes");
    for (int i = 0; i < force.getNumGroupTypes(); ++i) {
        string name;
        int numStates = 1;
        vector<double> state0Charges;
        force.getGroupTypeParameters(i, name, numStates, state0Charges);
        SerializationNode& typeNode = groupTypesNode.createChildNode("GroupType");
        typeNode.setStringProperty("name", name);
        typeNode.setIntProperty("numStates", numStates);
        SerializationNode& state0Node = typeNode.createChildNode("State0Charges");
        for (double q : state0Charges)
            state0Node.createChildNode("Charge").setDoubleProperty("q", q);
        SerializationNode& statesNode = typeNode.createChildNode("States");
        for (int s = 0; s < numStates; ++s) {
            vector<double> charges, dvdlCoeffs;
            double refPka = 0.0;
            force.getGroupTypeStateParameters(i, s, charges, refPka, dvdlCoeffs);
            SerializationNode& stateNode = statesNode.createChildNode("State");
            stateNode.setDoubleProperty("referencePka", refPka);
            SerializationNode& chargesNode = stateNode.createChildNode("Charges");
            for (double q : charges)
                chargesNode.createChildNode("Charge").setDoubleProperty("q", q);
            SerializationNode& coeffsNode = stateNode.createChildNode("DvdlCoefficients");
            for (double c : dvdlCoeffs)
                coeffsNode.createChildNode("Coefficient").setDoubleProperty("c", c);
        }
    }

    SerializationNode& sitesNode = node.createChildNode("Sites");
    for (int i = 0; i < force.getNumSites(); ++i) {
        int typeIndex = 0;
        vector<int> particles;
        vector<double> initialLambdas;
        double barrier = 5.0;
        int chargeConstraintGroup = 0;
        bool isBuffer = false;
        int bufferMultiplier = 1;
        force.getSiteParameters(i, typeIndex, particles, initialLambdas,
                                barrier, chargeConstraintGroup, isBuffer, bufferMultiplier);
        SerializationNode& siteNode = sitesNode.createChildNode("Site");
        siteNode.setIntProperty("typeIndex", typeIndex);
        siteNode.setDoubleProperty("barrier", barrier);
        siteNode.setIntProperty("chargeConstraintGroup", chargeConstraintGroup);
        siteNode.setBoolProperty("isBuffer", isBuffer);
        siteNode.setIntProperty("bufferMultiplier", bufferMultiplier);
        SerializationNode& particlesNode = siteNode.createChildNode("Particles");
        for (int p : particles)
            particlesNode.createChildNode("Particle").setIntProperty("index", p);
        SerializationNode& lambdasNode = siteNode.createChildNode("InitialLambdas");
        for (double lam : initialLambdas)
            lambdasNode.createChildNode("Lambda").setDoubleProperty("value", lam);
    }

    SerializationNode& exceptionsNode = node.createChildNode("Scaled14Exceptions");
    for (int i = 0; i < force.getNumScaled14Exceptions(); ++i) {
        int p1 = 0, p2 = 0;
        double scale = 0.0;
        force.getScaled14ExceptionParameters(i, p1, p2, scale);
        exceptionsNode.createChildNode("Exception")
            .setIntProperty("particle1", p1)
            .setIntProperty("particle2", p2)
            .setDoubleProperty("coulomb14Scale", scale);
    }
}

void* ConstantPHForceProxy::deserialize(const SerializationNode& node) const {
    const int version = node.getIntProperty("version");
    if (version != 1)
        throw OpenMMException("Unsupported version number");
    ConstantPHForce* force = new ConstantPHForce();
    try {
        force->setForceGroup(node.getIntProperty("forceGroup", 0));
        force->setName(node.getStringProperty("name", force->getName()));
        force->setPH(node.getDoubleProperty("pH"));
        force->setTemperature(node.getDoubleProperty("temperature"));
        force->setLambdaMass(node.getDoubleProperty("lambdaMass"));
        force->setThermostatTau(node.getDoubleProperty("thermostatTau"));
        force->setCalibrationMode(node.getBoolProperty("calibrationMode"));
        force->setUseMultiStateConstraints(node.getBoolProperty("useMultiStateConstraints"));
        force->setUseChargeConstraints(node.getBoolProperty("useChargeConstraints"));
        force->setRandomNumberSeed(node.getIntProperty("randomNumberSeed"));
        force->setCheckLambdaBounds(node.getBoolProperty("checkLambdaBounds", true));

        const SerializationNode& groupTypesNode = node.getChildNode("GroupTypes");
        for (const auto& typeNode : groupTypesNode.getChildren()) {
            const string name = typeNode.getStringProperty("name");
            const int numStates = typeNode.getIntProperty("numStates");
            vector<double> state0Charges;
            for (const auto& child : typeNode.getChildNode("State0Charges").getChildren())
                state0Charges.push_back(child.getDoubleProperty("q"));
            const int typeIndex = force->addGroupType(name, numStates, state0Charges);
            const auto& stateChildren = typeNode.getChildNode("States").getChildren();
            if (static_cast<int>(stateChildren.size()) != numStates)
                throw OpenMMException("ConstantPHForceProxy: number of States does not match numStates");
            for (int s = 0; s < numStates; ++s) {
                const SerializationNode& stateNode = stateChildren[s];
                const double refPka = stateNode.getDoubleProperty("referencePka");
                vector<double> charges;
                for (const auto& child : stateNode.getChildNode("Charges").getChildren())
                    charges.push_back(child.getDoubleProperty("q"));
                vector<double> dvdlCoeffs;
                for (const auto& child : stateNode.getChildNode("DvdlCoefficients").getChildren())
                    dvdlCoeffs.push_back(child.getDoubleProperty("c"));
                force->setGroupTypeStateParameters(typeIndex, s, charges, refPka, dvdlCoeffs);
            }
        }

        const SerializationNode& sitesNode = node.getChildNode("Sites");
        for (const auto& siteNode : sitesNode.getChildren()) {
            const int typeIndex = siteNode.getIntProperty("typeIndex");
            const double barrier = siteNode.getDoubleProperty("barrier");
            const int chargeConstraintGroup = siteNode.getIntProperty("chargeConstraintGroup");
            const bool isBuffer = siteNode.getBoolProperty("isBuffer");
            const int bufferMultiplier = siteNode.getIntProperty("bufferMultiplier");
            vector<int> particles;
            for (const auto& child : siteNode.getChildNode("Particles").getChildren())
                particles.push_back(child.getIntProperty("index"));
            vector<double> initialLambdas;
            for (const auto& child : siteNode.getChildNode("InitialLambdas").getChildren())
                initialLambdas.push_back(child.getDoubleProperty("value"));
            force->addSite(typeIndex, particles, initialLambdas, barrier,
                           chargeConstraintGroup, isBuffer, bufferMultiplier);
        }

        const SerializationNode& exceptionsNode = node.getChildNode("Scaled14Exceptions");
        for (const auto& exNode : exceptionsNode.getChildren()) {
            force->addScaled14Exception(exNode.getIntProperty("particle1"),
                                        exNode.getIntProperty("particle2"),
                                        exNode.getDoubleProperty("coulomb14Scale"));
        }
    }
    catch (...) {
        delete force;
        throw;
    }
    return force;
}
