/**
 * Compute the nonbonded parameters for particles and exceptions.
 */
KERNEL void computeParameters(GLOBAL mixed* RESTRICT energyBuffer, int includeSelfEnergy, GLOBAL real* RESTRICT globalParams,
        int numAtoms, GLOBAL const float4* RESTRICT baseParticleParams, GLOBAL real4* RESTRICT posq, GLOBAL real* RESTRICT charge,
        GLOBAL float2* RESTRICT sigmaEpsilon, GLOBAL float4* RESTRICT particleParamOffsets, GLOBAL int* RESTRICT particleOffsetIndices,
        GLOBAL real* RESTRICT chargeBuffer
#ifdef HAS_EXCEPTIONS
        , int numExceptions, GLOBAL const float4* RESTRICT baseExceptionParams, GLOBAL float4* RESTRICT exceptionParams,
        GLOBAL float4* RESTRICT exceptionParamOffsets, GLOBAL int* RESTRICT exceptionOffsetIndices
#endif
        ) {
    mixed energy = 0;
    real totalCharge = 0;

    // Compute particle parameters.
    
    for (int i = GLOBAL_ID; i < numAtoms; i += GLOBAL_SIZE) {
        float4 params = baseParticleParams[i];
#ifdef HAS_PARTICLE_OFFSETS
        int start = particleOffsetIndices[i], end = particleOffsetIndices[i+1];
        for (int j = start; j < end; j++) {
            float4 offset = particleParamOffsets[j];
            real value = globalParams[(int) offset.w];
            params.x += value*offset.x;
            params.y += value*offset.y;
            params.z += value*offset.z;
        }
#endif
#ifdef USE_POSQ_CHARGES
        posq[i].w = params.x;
#else
        charge[i] = params.x;
#endif
        sigmaEpsilon[i] = make_float2(0.5f*params.y, 2*SQRT(params.z));
        totalCharge += params.x;
#if defined(HAS_OFFSETS) || defined(HAS_CONSTANT_PH)
    #ifdef INCLUDE_EWALD
        energy -= EWALD_SELF_ENERGY_SCALE*params.x*params.x;
    #endif
    #ifdef INCLUDE_LJPME
        real sig3 = params.y*params.y*params.y;
        energy += LJPME_SELF_ENERGY_SCALE*sig3*sig3*params.z;
    #endif
#endif
    }

    // Compute exception parameters.
    
#ifdef HAS_EXCEPTIONS
    for (int i = GLOBAL_ID; i < numExceptions; i += GLOBAL_SIZE) {
        float4 params = baseExceptionParams[i];
#ifdef HAS_EXCEPTION_OFFSETS
        int start = exceptionOffsetIndices[i], end = exceptionOffsetIndices[i+1];
        for (int j = start; j < end; j++) {
            float4 offset = exceptionParamOffsets[j];
            real value = globalParams[(int) offset.w];
            params.x += value*offset.x;
            params.y += value*offset.y;
            params.z += value*offset.z;
        }
#endif
        exceptionParams[i] = make_float4((float) (ONE_4PI_EPS0*params.x), (float) params.y, (float) (4*params.z), 0);
    }
#endif
    if (includeSelfEnergy)
        energyBuffer[GLOBAL_ID] += energy;

    // Record the total charge from particles processed by this block.

#if (defined(HAS_OFFSETS) || defined(HAS_CONSTANT_PH)) && defined(INCLUDE_EWALD)
    LOCAL real temp[WORK_GROUP_SIZE];
    temp[LOCAL_ID] = totalCharge;
    for (int i = 1; i < WORK_GROUP_SIZE; i *= 2) {
        SYNC_THREADS;
        if (LOCAL_ID%(i*2) == 0 && LOCAL_ID+i < WORK_GROUP_SIZE)
            temp[LOCAL_ID] += temp[LOCAL_ID+i];
    }
    if (LOCAL_ID == 0)
        chargeBuffer[GROUP_ID] = temp[0];
#endif
}

/**
 * Compute parameters for subtracting the reciprocal part of excluded interactions.
 */
KERNEL void computeExclusionParameters(GLOBAL real4* RESTRICT posq, GLOBAL real* RESTRICT charge, GLOBAL float2* RESTRICT sigmaEpsilon,
        int numExclusions, GLOBAL const int2* RESTRICT exclusionAtoms, GLOBAL float4* RESTRICT exclusionParams) {
    for (int i = GLOBAL_ID; i < numExclusions; i += GLOBAL_SIZE) {
        int2 atoms = exclusionAtoms[i];
#ifdef USE_POSQ_CHARGES
        real chargeProd = posq[atoms.x].w*posq[atoms.y].w;
#else
        real chargeProd = charge[atoms.x]*charge[atoms.y];
#endif
#ifdef INCLUDE_LJPME_EXCEPTIONS
        float2 sigEps1 = sigmaEpsilon[atoms.x];
        float2 sigEps2 = sigmaEpsilon[atoms.y];
        float sigma = sigEps1.x*sigEps2.x;
        float epsilon = sigEps1.y*sigEps2.y;
#else
        float sigma = 0;
        float epsilon = 0;
#endif
        exclusionParams[i] = make_float4((float) (ONE_4PI_EPS0*chargeProd), sigma, epsilon, 0);
    }
}

/**
 * When using Ewald or PME with parameter offsets, the total charge can change each step.
 * We therefore need to compute the correction for the neutralizing plasma on the GPU.
 * This kernel is executed by a single thread block.
 */
KERNEL void computePlasmaCorrection(GLOBAL real* RESTRICT chargeBuffer, GLOBAL mixed* RESTRICT energyBuffer,
        real alpha, real volume, int includeEnergy, GLOBAL real* RESTRICT totalChargeOut) {
    LOCAL real temp[WORK_GROUP_SIZE];
    real sum = 0;
    for (unsigned int index = LOCAL_ID; index < CHARGE_BUFFER_SIZE; index += LOCAL_SIZE)
        sum += chargeBuffer[index];
    temp[LOCAL_ID] = sum;
    for (int i = 1; i < WORK_GROUP_SIZE; i *= 2) {
        SYNC_THREADS;
        if (LOCAL_ID%(i*2) == 0 && LOCAL_ID+i < WORK_GROUP_SIZE)
            temp[LOCAL_ID] += temp[LOCAL_ID+i];
    }
    if (LOCAL_ID == 0) {
        real totalCharge = temp[0];
        totalChargeOut[0] = totalCharge;
        if (includeEnergy)
            energyBuffer[0] -= totalCharge*totalCharge/(8*EPSILON0*volume*alpha*alpha);
    }
}

#ifdef HAS_CONSTANT_PH
/**
 * Scatter GPU-updated titratable charges directly into baseParticleParams and posq/charge,
 * and update totalChargeBuffer[0] = fixedTotalCharge + sum(titratableCharges).
 */
KERNEL void scatterTitratableCharges(int numTitratable, GLOBAL const int* RESTRICT titratableAtoms,
        GLOBAL const real* RESTRICT titratableCharges, GLOBAL float4* RESTRICT baseParticleParams,
        GLOBAL real4* RESTRICT posq, GLOBAL real* RESTRICT charge,
        real fixedTotalCharge, GLOBAL real* RESTRICT totalChargeBuffer) {
    LOCAL real temp[WORK_GROUP_SIZE];
    real sumQ = 0;
    for (int i = LOCAL_ID; i < numTitratable; i += LOCAL_SIZE) {
        int atom = titratableAtoms[i];
        real q = titratableCharges[i];
        baseParticleParams[atom].x = (float) q;
#ifdef USE_POSQ_CHARGES
        posq[atom].w = q;
#else
        charge[atom] = q;
#endif
        sumQ += q;
    }
    temp[LOCAL_ID] = sumQ;
    for (int i = 1; i < WORK_GROUP_SIZE; i *= 2) {
        SYNC_THREADS;
        if (LOCAL_ID%(i*2) == 0 && LOCAL_ID+i < WORK_GROUP_SIZE)
            temp[LOCAL_ID] += temp[LOCAL_ID+i];
    }
    if (LOCAL_ID == 0)
        totalChargeBuffer[0] = fixedTotalCharge + temp[0];
}

/**
 * Update dynamic scaled 1-4 exception charge products on GPU.
 */
KERNEL void updateScaled14Exceptions(int numScaled14, GLOBAL const int4* RESTRICT scaled14Atoms,
        GLOBAL const real* RESTRICT scaled14Scales, GLOBAL const real4* RESTRICT posq,
        GLOBAL const real* RESTRICT charge, GLOBAL float4* RESTRICT baseExceptionParams,
        GLOBAL float4* RESTRICT exceptionParams) {
    for (int i = GLOBAL_ID; i < numScaled14; i += GLOBAL_SIZE) {
        int4 info = scaled14Atoms[i];
        int slot = info.x;
        int atom1 = info.y;
        int atom2 = info.z;
        real scale14 = scaled14Scales[i];
#ifdef USE_POSQ_CHARGES
        real q1 = posq[atom1].w;
        real q2 = posq[atom2].w;
#else
        real q1 = charge[atom1];
        real q2 = charge[atom2];
#endif
        real qProd = scale14 * q1 * q2;
        baseExceptionParams[slot].x = (float) qProd;
        exceptionParams[slot].x = (float) (ONE_4PI_EPS0 * qProd);
    }
}

/**
 * Update reciprocal exclusion charge products only for exclusions involving titratable atoms.
 */
KERNEL void updateTitratableExclusions(int numTitExclusions, GLOBAL const int4* RESTRICT titExclusions,
        GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT charge,
        GLOBAL float4* RESTRICT exclusionParams) {
    for (int i = GLOBAL_ID; i < numTitExclusions; i += GLOBAL_SIZE) {
        int4 info = titExclusions[i];
        int slot = info.x;
        int atom1 = info.y;
        int atom2 = info.z;
#ifdef USE_POSQ_CHARGES
        real chargeProd = posq[atom1].w * posq[atom2].w;
#else
        real chargeProd = charge[atom1] * charge[atom2];
#endif
        exclusionParams[slot].x = (float) (ONE_4PI_EPS0 * chargeProd);
    }
}

#ifdef INCLUDE_EWALD
/**
 * Add Ewald/PME self-energy of titratable atoms and neutralizing plasma correction to energyBuffer[0].
 */
KERNEL void addConstantPHEwaldEnergy(int numTitratable, GLOBAL const int* RESTRICT titratableAtoms,
        GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT charge,
        GLOBAL const real* RESTRICT totalChargeBuffer, GLOBAL mixed* RESTRICT energyBuffer,
        real alpha, real volume) {
    LOCAL mixed temp[WORK_GROUP_SIZE];
    mixed titSelfEnergy = 0;
    for (int i = LOCAL_ID; i < numTitratable; i += LOCAL_SIZE) {
        int atom = titratableAtoms[i];
#ifdef USE_POSQ_CHARGES
        real q = posq[atom].w;
#else
        real q = charge[atom];
#endif
        titSelfEnergy -= EWALD_SELF_ENERGY_SCALE * q * q;
    }
    temp[LOCAL_ID] = titSelfEnergy;
    for (int i = 1; i < WORK_GROUP_SIZE; i *= 2) {
        SYNC_THREADS;
        if (LOCAL_ID%(i*2) == 0 && LOCAL_ID+i < WORK_GROUP_SIZE)
            temp[LOCAL_ID] += temp[LOCAL_ID+i];
    }
    if (LOCAL_ID == 0) {
        real qTot = totalChargeBuffer[0];
        energyBuffer[0] += temp[0] - qTot*qTot/(8*EPSILON0*volume*alpha*alpha);
    }
}
#endif

/**
 * Accumulate scaled 1-4 exception contributions to per-atom electrostatic potential phiBuffer.
 */
KERNEL void addScaled14Potentials(int numScaled14, GLOBAL const int4* RESTRICT scaled14Atoms,
        GLOBAL const real* RESTRICT scaled14Scales, GLOBAL const real4* RESTRICT posq,
        GLOBAL const real* RESTRICT charge, GLOBAL mm_ulong* RESTRICT phiBuffer,
        GLOBAL const int* RESTRICT isTitratable,
        real4 periodicBoxSize, real4 invPeriodicBoxSize, real4 periodicBoxVecX,
        real4 periodicBoxVecY, real4 periodicBoxVecZ) {
    for (int i = GLOBAL_ID; i < numScaled14; i += GLOBAL_SIZE) {
        int4 info = scaled14Atoms[i];
        int atom1 = info.y;
        int atom2 = info.z;
        int tit1 = isTitratable[atom1];
        int tit2 = isTitratable[atom2];
        if (tit1 == 0 && tit2 == 0)
            continue;
        real scale14 = scaled14Scales[i];
        real4 pos1 = posq[atom1];
        real4 pos2 = posq[atom2];
#ifdef USE_POSQ_CHARGES
        real q1 = pos1.w;
        real q2 = pos2.w;
#else
        real q1 = charge[atom1];
        real q2 = charge[atom2];
#endif
        if (q1 == 0 && q2 == 0)
            continue;
        real3 delta = make_real3(pos2.x-pos1.x, pos2.y-pos1.y, pos2.z-pos1.z);
#ifdef EXCEPTIONS_ARE_PERIODIC
        APPLY_PERIODIC_TO_DELTA(delta)
#endif
        real invR = RSQRT(delta.x*delta.x + delta.y*delta.y + delta.z*delta.z);
        real pref = ONE_4PI_EPS0 * scale14 * invR;
        if (tit1 != 0 && q2 != 0)
            ATOMIC_ADD(&phiBuffer[atom1], (mm_ulong) realToFixedPoint(pref * q2));
        if (tit2 != 0 && q1 != 0)
            ATOMIC_ADD(&phiBuffer[atom2], (mm_ulong) realToFixedPoint(pref * q1));
    }
}

/**
 * Accumulate Ewald/PME self-energy and neutralizing plasma contributions to phiBuffer for titratable atoms.
 */
KERNEL void addSelfAndPlasmaPotentials(int numTitratable, GLOBAL const int* RESTRICT titratableAtoms,
        real selfCoeff, GLOBAL const real* RESTRICT totalChargeBuffer,
        real plasmaFactor, GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT charge,
        GLOBAL mm_ulong* RESTRICT phiBuffer) {
    real plasmaCoeff = totalChargeBuffer[0] * plasmaFactor;
    for (int i = GLOBAL_ID; i < numTitratable; i += GLOBAL_SIZE) {
        int atom = titratableAtoms[i];
#ifdef USE_POSQ_CHARGES
        real q = posq[atom].w;
#else
        real q = charge[atom];
#endif
        real phi = selfCoeff * q + plasmaCoeff;
        if (phi != 0)
            ATOMIC_ADD(&phiBuffer[atom], (mm_ulong) realToFixedPoint(phi));
    }
}
#endif