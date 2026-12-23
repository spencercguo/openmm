#ifndef OPENMM_CONSTANTPHFORCE_H_
#define OPENMM_CONSTANTPHFORCE_H_

/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2026 Spencer Guo and the Authors.                   *
 * Authors: Spencer Guo                                                       *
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

#include "Context.h"
#include "Force.h"
#include <string>
#include <vector>
#include "internal/windowsExport.h"

namespace OpenMM {

/**
 * This class implements continuous constant-pH molecular dynamics using extended
 * Lagrangian lambda dynamics (Aho et al., J. Chem. Theory Comput. 2022).
 *
 * Each titratable site or charge-neutralizing proton buffer is associated with
 * one or more continuous alchemical coordinates (lambdas) whose dynamics couple
 * to the electrostatic potential computed by NonbondedForce.  Define chemical
 * species with addGroupType() and setGroupTypeStateParameters(), and register
 * concrete molecular instances with addSite().  Register any 1-4 Coulomb
 * exceptions involving titratable atoms with addScaled14Exception() so their
 * charge products update dynamically as lambda evolves.
 *
 * After modifying force parameters on an existing Context, call
 * updateParametersInContext() to apply the changes without reinitializing the
 * Context.
 */

class OPENMM_EXPORT ConstantPHForce : public Force {
public:
    /**
     * Create a ConstantPHForce with default simulation parameters.
     */
    ConstantPHForce();
    /**
     * Get the simulation pH.
     */
    double getPH() const;
    /**
     * Set the simulation pH.
     *
     * @param pH    the target pH value
     */
    void setPH(double pH);
    /**
     * Get the reference temperature (in K) used for the pH chemical potential
     * and collective lambda thermostat.
     *
     * @return the temperature, measured in K
     */
    double getTemperature() const;
    /**
     * Set the reference temperature (in K) used for the pH chemical potential
     * and collective lambda thermostat.
     *
     * @param temperature    the temperature, measured in K
     */
    void setTemperature(double temperature);
    /**
     * Get the fictitious mass (in kJ/mol * ps^2, matching atomic mass units)
     * assigned to each lambda coordinate.
     *
     * @return the lambda coordinate mass
     */
    double getLambdaMass() const;
    /**
     * Set the fictitious mass (in kJ/mol * ps^2, matching atomic mass units)
     * assigned to each lambda coordinate.
     *
     * @param mass    the lambda coordinate mass
     */
    void setLambdaMass(double mass);
    /**
     * Get the coupling time constant (in ps) for the collective Bussi V-rescale
     * thermostat applied to the lambda coordinates.  Values <= 0 disable the
     * lambda thermostat.
     *
     * @return the thermostat coupling time constant, measured in ps
     */
    double getThermostatTau() const;
    /**
     * Set the coupling time constant (in ps) for the collective Bussi V-rescale
     * thermostat applied to the lambda coordinates.  Values <= 0 disable the
     * lambda thermostat.
     *
     * @param tau    the thermostat coupling time constant, measured in ps
     */
    void setThermostatTau(double tau);
    /**
     * Get whether calibration mode is enabled.  In calibration mode, lambda
     * coordinates and velocities are held fixed while dV/dlambda is accumulated.
     */
    bool isCalibrationMode() const;
    /**
     * Set whether calibration mode is enabled.  In calibration mode, lambda
     * coordinates and velocities are held fixed while dV/dlambda is accumulated.
     *
     * @param calibration    true to enable calibration mode, false for production dynamics
     */
    void setCalibrationMode(bool calibration);
    /**
     * Get whether multisite sum-to-unity constraints are enforced for group
     * types with more than one lambda coordinate.
     */
    bool getUseMultiStateConstraints() const;
    /**
     * Set whether multisite sum-to-unity constraints are enforced for group
     * types with more than one lambda coordinate.
     *
     * @param use    true to enforce multisite constraints
     */
    void setUseMultiStateConstraints(bool use);
    /**
     * Get whether total-charge conservation constraints are enforced within each
     * non-negative charge constraint group.
     */
    bool getUseChargeConstraints() const;
    /**
     * Set whether total-charge conservation constraints are enforced within each
     * non-negative charge constraint group.
     *
     * @param use    true to enforce charge constraints
     */
    void setUseChargeConstraints(bool use);
    /**
     * Get the random number seed used for lambda velocity initialization and
     * the collective V-rescale thermostat.  A value of 0 causes a seed to be
     * chosen automatically.
     */
    int getRandomNumberSeed() const;
    /**
     * Set the random number seed used for lambda velocity initialization and
     * the collective V-rescale thermostat.  A value of 0 causes a seed to be
     * chosen automatically.
     *
     * @param seed    the random number seed
     */
    void setRandomNumberSeed(int seed);
    /**
     * Get whether lambda coordinates are checked to remain within (-0.15, 1.15)
     * after each dynamics step.
     */
    bool getCheckLambdaBounds() const;
    /**
     * Set whether lambda coordinates are checked to remain within (-0.15, 1.15)
     * after each dynamics step.
     *
     * @param check    true to check lambda bounds after each step
     */
    void setCheckLambdaBounds(bool check);
    /**
     * Add a new titratable chemical group type.
     *
     * @param name           a descriptive name for this group type (e.g., "ASP")
     * @param numStates      the number of lambda coordinates per site (1 for two-state, > 1 for multisite)
     * @param state0Charges  the reference state (state 0) partial charges (in e) for each atom in the site
     * @return the index of the group type that was added
     */
    int addGroupType(const std::string& name, int numStates, const std::vector<double>& state0Charges);
    /**
     * Set the parameters for one lambda-controlled state of a group type.
     *
     * @param typeIndex         the index of the group type
     * @param stateIndex        the index of the state within the group type (0 <= stateIndex < numStates)
     * @param charges           the partial charges (in e) for this state, matching the length of state0Charges
     * @param referencePka      the reference pKa value for this state
     * @param dvdlCoefficients  the calibration polynomial coefficients (in kJ/mol)
     */
    void setGroupTypeStateParameters(int typeIndex, int stateIndex,
                                     const std::vector<double>& charges,
                                     double referencePka,
                                     const std::vector<double>& dvdlCoefficients);
    /**
     * Get the number of group types defined in this force.
     */
    int getNumGroupTypes() const;
    /**
     * Get the parameters of a group type.
     *
     * @param typeIndex           the index of the group type
     * @param[out] name           the name of the group type
     * @param[out] numStates      the number of lambda coordinates per site
     * @param[out] state0Charges  the reference state partial charges (in e)
     */
    void getGroupTypeParameters(int typeIndex, std::string& name, int& numStates,
                                std::vector<double>& state0Charges) const;
    /**
     * Get the parameters for one lambda-controlled state of a group type.
     *
     * @param typeIndex              the index of the group type
     * @param stateIndex             the index of the state within the group type
     * @param[out] charges           the partial charges (in e) for this state
     * @param[out] referencePka      the reference pKa value for this state
     * @param[out] dvdlCoefficients  the calibration polynomial coefficients (in kJ/mol)
     */
    void getGroupTypeStateParameters(int typeIndex, int stateIndex,
                                     std::vector<double>& charges,
                                     double& referencePka,
                                     std::vector<double>& dvdlCoefficients) const;
    /**
     * Add a titratable site or proton buffer instance to the system.
     *
     * @param typeIndex              the index of the group type defining this site
     * @param particles              the particle indices for this site (length N for normal sites, or bufferMultiplier*N for buffer sites)
     * @param initialLambdas         initial values for each lambda coordinate of this site (length numStates)
     * @param barrier                the double-well potential barrier height (in kJ/mol)
     * @param chargeConstraintGroup  the charge constraint group ID (non-negative to participate, negative to exclude)
     * @param isBuffer               true if this site represents a proton buffer
     * @param bufferMultiplier       number of identical buffer copies sharing this coordinate (>= 1)
     * @return the index of the site that was added
     */
    int addSite(int typeIndex, const std::vector<int>& particles,
                const std::vector<double>& initialLambdas,
                double barrier = 5.0, int chargeConstraintGroup = 0,
                bool isBuffer = false, int bufferMultiplier = 1);
    /**
     * Get the number of titratable and buffer sites in this force.
     */
    int getNumSites() const;
    /**
     * Get the total number of lambda coordinates across all sites.
     */
    int getNumLambdaCoordinates() const;
    /**
     * Get the parameters for a titratable or buffer site.
     *
     * @param siteIndex                   the index of the site
     * @param[out] typeIndex              the index of the group type
     * @param[out] particles              the particle indices for this site
     * @param[out] initialLambdas         the initial lambda values
     * @param[out] barrier                the double-well barrier height (in kJ/mol)
     * @param[out] chargeConstraintGroup  the charge constraint group ID
     * @param[out] isBuffer               whether this site is a proton buffer
     * @param[out] bufferMultiplier       the buffer copy multiplier
     */
    void getSiteParameters(int siteIndex, int& typeIndex, std::vector<int>& particles,
                           std::vector<double>& initialLambdas, double& barrier,
                           int& chargeConstraintGroup, bool& isBuffer,
                           int& bufferMultiplier) const;
    /**
     * Set the double-well barrier height (in kJ/mol) for an existing site.
     *
     * @param siteIndex    the index of the site
     * @param barrier      the double-well barrier height (in kJ/mol)
     */
    void setSiteBarrier(int siteIndex, double barrier);
    /**
     * Register a 1-4 Coulomb exception involving at least one titratable atom
     * so its NonbondedForce charge product is updated dynamically with lambda.
     *
     * @param particle1       the index of the first particle
     * @param particle2       the index of the second particle
     * @param coulomb14Scale  the 1-4 Coulomb scaling factor
     * @return the index of the scaled 1-4 exception that was added
     */
    int addScaled14Exception(int particle1, int particle2, double coulomb14Scale);
    /**
     * Get the number of registered scaled 1-4 exceptions.
     */
    int getNumScaled14Exceptions() const;
    /**
     * Get the parameters of a registered scaled 1-4 exception.
     *
     * @param index                the index of the scaled 1-4 exception
     * @param[out] particle1       the index of the first particle
     * @param[out] particle2       the index of the second particle
     * @param[out] coulomb14Scale  the 1-4 Coulomb scaling factor
     */
    void getScaled14ExceptionParameters(int index, int& particle1, int& particle2,
                                        double& coulomb14Scale) const;
    /**
     * Get the current lambda coordinate values from a Context.
     *
     * @param context       the Context from which to retrieve the lambda values
     * @param[out] lambdas  the current lambda coordinate values
     */
    void getLambdas(Context& context, std::vector<double>& lambdas) const;
    /**
     * Set the current lambda coordinate values in a Context and update all
     * dependent particle charges and 1-4 exceptions.
     *
     * @param context    the Context in which to update the lambda values
     * @param lambdas    the new lambda coordinate values
     */
    void setLambdas(Context& context, const std::vector<double>& lambdas);
    /**
     * Get the current lambda coordinate velocities (in ps^-1) from a Context.
     *
     * @param context          the Context from which to retrieve the velocities
     * @param[out] velocities  the current lambda velocities (in ps^-1)
     */
    void getLambdaVelocities(Context& context, std::vector<double>& velocities) const;
    /**
     * Set the current lambda coordinate velocities (in ps^-1) in a Context.
     *
     * @param context       the Context in which to update the velocities
     * @param velocities    the new lambda velocities (in ps^-1)
     */
    void setLambdaVelocities(Context& context, const std::vector<double>& velocities);
    /**
     * Get the total dV/dlambda (in kJ/mol) for each lambda coordinate from the
     * most recent force evaluation in a Context.
     *
     * @param context    the Context from which to retrieve dV/dlambda
     * @param[out] dvdl  the total dV/dlambda values (in kJ/mol)
     */
    void getDvdl(Context& context, std::vector<double>& dvdl) const;
    /**
     * Get the decomposed dV/dlambda components (in kJ/mol) for each lambda
     * coordinate from the most recent force evaluation in a Context.
     *
     * @param context        the Context from which to retrieve dV/dlambda components
     * @param[out] dvdlElec  the electrostatic contribution (in kJ/mol)
     * @param[out] dvdlMM    the calibration polynomial contribution (in kJ/mol)
     * @param[out] dvdlPH    the pH chemical potential contribution (in kJ/mol)
     * @param[out] dvdlDwp   the double-well barrier contribution (in kJ/mol)
     */
    void getDvdlComponents(Context& context,
                           std::vector<double>& dvdlElec,
                           std::vector<double>& dvdlMM,
                           std::vector<double>& dvdlPH,
                           std::vector<double>& dvdlDwp) const;
    /**
     * Get the lambda-space potential energy components (in kJ/mol) from the
     * most recent force evaluation in a Context.
     *
     * @param context         the Context from which to retrieve the energies
     * @param[out] energyMM   the total calibration polynomial potential energy (in kJ/mol)
     * @param[out] energyPH   the total pH chemical potential energy (in kJ/mol)
     * @param[out] energyDwp  the total double-well barrier potential energy (in kJ/mol)
     */
    void getLambdaPotentialEnergies(Context& context,
                                    double& energyMM,
                                    double& energyPH,
                                    double& energyDwp) const;
    /**
     * Get the electrostatic potential dV_elec/dq_i (in kJ/(mol*e)) for every
     * particle in the System from the most recent force evaluation in a Context.
     * Note: Values are guaranteed for titratable and buffer particles; non-titratable
     * particles may be zero on GPU platforms.
     *
     * @param context          the Context from which to retrieve the potentials
     * @param[out] potentials  the per-particle electrostatic potentials (in kJ/(mol*e))
     */
    void getElectrostaticPotentials(Context& context, std::vector<double>& potentials) const;
    /**
     * Copy updated Force parameters (such as pH, temperature, lambdaMass,
     * thermostatTau, calibrationMode, site barriers, and group type parameters)
     * into an existing Context without reinitializing it.
     *
     * @param context    the Context to update
     */
    void updateParametersInContext(Context& context);
    /**
     * Compute the 10 double-well potential parameters [s, f, e1, e10, st, m, a, b, k, d]
     * for a given barrier height (in kJ/mol).
     *
     * @param barrier    the target double-well barrier height (in kJ/mol)
     * @return a vector of 10 double-well potential parameters
     */
    static std::vector<double> computeDwpParameters(double barrier);
    /**
     * Returns whether or not this force makes use of periodic boundary
     * conditions.
     */
    bool usesPeriodicBoundaryConditions() const override {
        return false;
    }
protected:
    ForceImpl* createImpl() const override;
private:
    class StateInfo;
    class GroupTypeInfo;
    class SiteInfo;
    class Scaled14ExceptionInfo;
    double pH, temperature, lambdaMass, thermostatTau;
    bool calibrationMode, useMultiStateConstraints, useChargeConstraints, checkLambdaBounds;
    int randomNumberSeed;
    std::vector<GroupTypeInfo> groupTypes;
    std::vector<SiteInfo> sites;
    std::vector<Scaled14ExceptionInfo> scaled14Exceptions;
};

/**
 * This is an internal class used to record state parameters for a GroupType.
 * @private
 */
class ConstantPHForce::StateInfo {
public:
    std::vector<double> charges;
    double referencePka;
    std::vector<double> dvdlCoefficients;
    StateInfo() : referencePka(0.0) {
    }
    StateInfo(const std::vector<double>& charges, double referencePka, const std::vector<double>& dvdlCoefficients) :
        charges(charges), referencePka(referencePka), dvdlCoefficients(dvdlCoefficients) {
    }
};

/**
 * This is an internal class used to record information about a chemical group type.
 * @private
 */
class ConstantPHForce::GroupTypeInfo {
public:
    std::string name;
    int numStates;
    std::vector<double> state0Charges;
    std::vector<StateInfo> states;
    GroupTypeInfo() : numStates(1) {
    }
    GroupTypeInfo(const std::string& name, int numStates, const std::vector<double>& state0Charges) :
        name(name), numStates(numStates), state0Charges(state0Charges),
        states(numStates, StateInfo(state0Charges, 0.0, std::vector<double>())) {
    }
};

/**
 * This is an internal class used to record information about a titratable or buffer site.
 * @private
 */
class ConstantPHForce::SiteInfo {
public:
    int typeIndex;
    std::vector<int> particles;
    std::vector<double> initialLambdas;
    double barrier;
    int chargeConstraintGroup;
    bool isBuffer;
    int bufferMultiplier;
    SiteInfo() : typeIndex(-1), barrier(5.0), chargeConstraintGroup(0), isBuffer(false), bufferMultiplier(1) {
    }
    SiteInfo(int typeIndex, const std::vector<int>& particles, const std::vector<double>& initialLambdas,
             double barrier, int chargeConstraintGroup, bool isBuffer, int bufferMultiplier) :
        typeIndex(typeIndex), particles(particles), initialLambdas(initialLambdas),
        barrier(barrier), chargeConstraintGroup(chargeConstraintGroup),
        isBuffer(isBuffer), bufferMultiplier(bufferMultiplier) {
    }
};

/**
 * This is an internal class used to record information about a scaled 1-4 exception.
 * @private
 */
class ConstantPHForce::Scaled14ExceptionInfo {
public:
    int particle1, particle2;
    double coulomb14Scale;
    Scaled14ExceptionInfo() : particle1(-1), particle2(-1), coulomb14Scale(0.0) {
    }
    Scaled14ExceptionInfo(int particle1, int particle2, double coulomb14Scale) :
        particle1(particle1), particle2(particle2), coulomb14Scale(coulomb14Scale) {
    }
};

} // namespace OpenMM

#endif /*OPENMM_CONSTANTPHFORCE_H_*/
