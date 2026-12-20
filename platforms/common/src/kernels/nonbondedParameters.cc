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
 * Fused GPU parameter update: scatter titratable charges into baseParticleParams and posq/charge,
 * update totalChargeBuffer[0], and update dynamic scaled 1-4 and titratable exclusion parameters.
 */
KERNEL void scatterAndUpdateTitratableParameters(
        int numTitratable,
        GLOBAL const int* RESTRICT titratableAtoms,
        GLOBAL const real* RESTRICT titratableCharges,
        GLOBAL float4* RESTRICT baseParticleParams,
        GLOBAL real4* RESTRICT posq,
        GLOBAL real* RESTRICT charge,
        real fixedTotalCharge,
        GLOBAL real* RESTRICT totalChargeBuffer
#ifdef HAS_SCALED14
        , int numScaled14
        , GLOBAL const int4* RESTRICT scaled14Atoms
        , GLOBAL const real* RESTRICT scaled14Scales
        , GLOBAL float4* RESTRICT baseExceptionParams
        , GLOBAL float4* RESTRICT exceptionParams
#endif
#ifdef HAS_TITRATABLE_EXCLUSIONS
        , int numTitExclusions
        , GLOBAL const int4* RESTRICT titExclusions
        , GLOBAL float4* RESTRICT exclusionParams
#endif
        ) {
    LOCAL real temp[SCATTER_GROUP_SIZE];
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && (SCATTER_GROUP_SIZE >= 32)
    for (int offset = 16; offset > 0; offset >>= 1)
        sumQ += __shfl_down_sync(0xffffffffu, sumQ, offset);
    if ((LOCAL_ID & 31) == 0)
        temp[LOCAL_ID >> 5] = sumQ;
    SYNC_THREADS;
    if (LOCAL_ID == 0) {
        real totalQ = 0;
        for (int w = 0; w < (SCATTER_GROUP_SIZE >> 5); w++)
            totalQ += temp[w];
        totalChargeBuffer[0] = fixedTotalCharge + totalQ;
    }
#else
    temp[LOCAL_ID] = sumQ;
    for (int i = SCATTER_GROUP_SIZE / 2; i > 0; i >>= 1) {
        SYNC_THREADS;
        if (LOCAL_ID < i)
            temp[LOCAL_ID] += temp[LOCAL_ID + i];
    }
    if (LOCAL_ID == 0)
        totalChargeBuffer[0] = fixedTotalCharge + temp[0];
    SYNC_THREADS;
#endif

#ifdef HAS_SCALED14
    for (int i = LOCAL_ID; i < numScaled14; i += LOCAL_SIZE) {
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
#endif

#ifdef HAS_TITRATABLE_EXCLUSIONS
    for (int i = LOCAL_ID; i < numTitExclusions; i += LOCAL_SIZE) {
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
#endif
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
 * Decoupled titratable-only direct-space, scaled 1-4, self, and neutralizing plasma
 * electrostatic potential (phi_i) kernel. One threadgroup of DIRECT_PHI_GROUP_SIZE
 * threads processes one titratable atom without touching the main nonbonded kernel.
 */
KERNEL void computeConstantPHDirectAndSelfPhi(
        int numTitratable,
        int includeDirect,
        int includeSelfAndPlasma,
        real selfCoeff,
        real plasmaFactor,
        GLOBAL const int* RESTRICT titratableAtoms,
        GLOBAL const real4* RESTRICT posq,
        GLOBAL const real* RESTRICT charge,
        GLOBAL const real* RESTRICT totalChargeBuffer,
        GLOBAL const int* RESTRICT titExclOffset,
        GLOBAL const int* RESTRICT titExclPartners,
        GLOBAL const int2* RESTRICT titExclBlockRange,
        GLOBAL const int* RESTRICT titScaled14Offset,
        GLOBAL const int* RESTRICT titScaled14Partners,
        GLOBAL const real* RESTRICT titScaled14Scales,
        GLOBAL mm_ulong* RESTRICT phiBuffer,
        real4 periodicBoxSize,
        real4 invPeriodicBoxSize,
        real4 periodicBoxVecX,
        real4 periodicBoxVecY,
        real4 periodicBoxVecZ
#if CPH_USE_BLOCK_BOUNDS
        , GLOBAL const real4* RESTRICT blockCenter
        , GLOBAL const real4* RESTRICT blockBoundingBox
#endif
        ) {
#ifdef CPH_USE_CUDA_WARP_PHI
#ifndef CPH_WARPS_PER_ATOM_SHIFT
#define CPH_WARPS_PER_ATOM_SHIFT 0
#endif
#define CPH_WARPS_PER_ATOM (1 << CPH_WARPS_PER_ATOM_SHIFT)
#define CPH_WARPS_PER_ATOM_MASK (CPH_WARPS_PER_ATOM - 1)
    const int lane = LOCAL_ID & 31;
    const int warpId = GLOBAL_ID >> 5;
    const int numWarps = GLOBAL_SIZE >> 5;
    const int totalLogicalWarps = numTitratable << CPH_WARPS_PER_ATOM_SHIFT;
    for (int lw = warpId; lw < totalLogicalWarps; lw += numWarps) {
        const int t = lw >> CPH_WARPS_PER_ATOM_SHIFT;
        const int subWarp = lw & CPH_WARPS_PER_ATOM_MASK;
        const int atom1 = titratableAtoms[t];
        const real4 pos1 = posq[atom1];
        real phiAcc = 0;

#if CPH_HAS_COULOMB && CPH_INCLUDE_DIRECT_SPACE
        if (includeDirect != 0) {
            const int exclStart = titExclOffset[t];
            const int exclEnd = titExclOffset[t + 1];
            const int2 exclRange = titExclBlockRange[t];
            const int exclMinBlock = exclRange.x;
            const int exclMaxBlock = exclRange.y;

#if CPH_USE_BLOCK_BOUNDS
            const int isTriclinic = (periodicBoxVecY.x != (real) 0 || periodicBoxVecZ.x != (real) 0 || periodicBoxVecZ.y != (real) 0) ? 1 : 0;
            for (int blockBase = (subWarp << 5); blockBase < CPH_NUM_BLOCKS; blockBase += (CPH_WARPS_PER_ATOM << 5)) {
                int b = blockBase + lane;
                int includeBlock = 0;
                if (b < CPH_NUM_BLOCKS) {
                    real4 bc = blockCenter[b];
                    real4 bs = blockBoundingBox[b];
                    real3 bd = make_real3(pos1.x - bc.x, pos1.y - bc.y, pos1.z - bc.z);
#if CPH_USE_PERIODIC
                    APPLY_PERIODIC_TO_DELTA(bd)
#endif
                    real maxDist = (real) CPH_CUTOFF + bc.w;
                    if (bd.x*bd.x + bd.y*bd.y + bd.z*bd.z < maxDist*maxDist) {
                        real dx = max((real) 0, fabs(bd.x) - bs.x);
                        real dy = max((real) 0, fabs(bd.y) - bs.y);
                        real dz = max((real) 0, fabs(bd.z) - bs.z);
                        includeBlock = (dx*dx + dy*dy + dz*dz < (real) CPH_CUTOFF_SQUARED) ? 1 : 0;
                    }
                    if (isTriclinic && ((real) 0.5f*periodicBoxSize.z - bs.z < (real) CPH_CUTOFF || (real) 0.5f*periodicBoxSize.y - bs.y < (real) CPH_CUTOFF))
                        includeBlock = 1;
                }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                unsigned int mask = __ballot_sync(0xffffffffu, includeBlock != 0);
#else
                unsigned int mask = __ballot(includeBlock != 0);
#endif
                while (mask != 0u) {
                    int bit = __ffs((int) mask) - 1;
                    mask &= mask - 1u;
                    int pb = blockBase + bit;
                    int j = pb * CPH_TILE_SIZE + lane;
                    if (j < CPH_NUM_ATOMS && j != atom1) {
                        bool excluded = false;
                        if (pb >= exclMinBlock && pb <= exclMaxBlock) {
                            for (int e = exclStart; e < exclEnd; e++) {
                                if (titExclPartners[e] == j) {
                                    excluded = true;
                                    break;
                                }
                            }
                        }
                        if (!excluded) {
                            real4 pos2 = posq[j];
#ifdef USE_POSQ_CHARGES
                            real q2 = pos2.w;
#else
                            real q2 = charge[j];
#endif
                            if (q2 != (real) 0) {
                                real3 delta = make_real3(pos2.x - pos1.x, pos2.y - pos1.y, pos2.z - pos1.z);
#if CPH_USE_PERIODIC
                                APPLY_PERIODIC_TO_DELTA(delta)
#endif
                                real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                                if (r2 > (real) 0 && r2 < (real) CPH_CUTOFF_SQUARED) {
                                    real invR = RSQRT(r2);
#if CPH_USE_EWALD
                                    real r = r2 * invR;
                                    real alphaR = (real) CPH_EWALD_ALPHA * r;
                                    real expAlphaRSqr = EXP(-alphaR * alphaR);
#ifdef USE_DOUBLE_PRECISION
                                    real erfcAlphaR = erfc(alphaR);
#else
                                    real erfcT = RECIP(1.0f + 0.3275911f * alphaR);
                                    real erfcAlphaR = (0.254829592f + (-0.284496736f + (1.421413741f + (-1.453152027f + 1.061405429f * erfcT) * erfcT) * erfcT) * erfcT) * erfcT * expAlphaRSqr;
#endif
                                    phiAcc += q2 * erfcAlphaR * invR;
#else
                                    phiAcc += q2 * (invR + (real) CPH_REACTION_FIELD_K * r2 - (real) CPH_REACTION_FIELD_C);
#endif
                                }
                            }
                        }
                    }
                }
            }
#else
            for (int j = (subWarp << 5) + lane; j < CPH_NUM_ATOMS; j += (CPH_WARPS_PER_ATOM << 5)) {
                if (j != atom1) {
                    int pb = j / CPH_TILE_SIZE;
                    bool excluded = false;
                    if (pb >= exclMinBlock && pb <= exclMaxBlock) {
                        for (int e = exclStart; e < exclEnd; e++) {
                            if (titExclPartners[e] == j) {
                                excluded = true;
                                break;
                            }
                        }
                    }
                    if (!excluded) {
                        real4 pos2 = posq[j];
#ifdef USE_POSQ_CHARGES
                        real q2 = pos2.w;
#else
                        real q2 = charge[j];
#endif
                        if (q2 != (real) 0) {
                            real3 delta = make_real3(pos2.x - pos1.x, pos2.y - pos1.y, pos2.z - pos1.z);
#if CPH_USE_PERIODIC
                            APPLY_PERIODIC_TO_DELTA(delta)
#endif
                            real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
#if CPH_USE_CUTOFF
                            if (r2 > (real) 0 && r2 < (real) CPH_CUTOFF_SQUARED)
#else
                            if (r2 > (real) 0)
#endif
                            {
                                real invR = RSQRT(r2);
#if CPH_USE_EWALD
                                real r = r2 * invR;
                                real alphaR = (real) CPH_EWALD_ALPHA * r;
                                real expAlphaRSqr = EXP(-alphaR * alphaR);
#ifdef USE_DOUBLE_PRECISION
                                real erfcAlphaR = erfc(alphaR);
#else
                                real erfcT = RECIP(1.0f + 0.3275911f * alphaR);
                                real erfcAlphaR = (0.254829592f + (-0.284496736f + (1.421413741f + (-1.453152027f + 1.061405429f * erfcT) * erfcT) * erfcT) * erfcT) * erfcT * expAlphaRSqr;
#endif
                                phiAcc += q2 * erfcAlphaR * invR;
#elif CPH_USE_CUTOFF
                                phiAcc += q2 * (invR + (real) CPH_REACTION_FIELD_K * r2 - (real) CPH_REACTION_FIELD_C);
#else
                                phiAcc += q2 * invR;
#endif
                            }
                        }
                    }
                }
            }
#endif

            if (subWarp == 0) {
                const int s14Start = titScaled14Offset[t];
                const int s14End = titScaled14Offset[t + 1];
                for (int s = s14Start + lane; s < s14End; s += 32) {
                    int j = titScaled14Partners[s];
                    real4 pos2 = posq[j];
#ifdef USE_POSQ_CHARGES
                    real q2 = pos2.w;
#else
                    real q2 = charge[j];
#endif
                    if (q2 != (real) 0) {
                        real3 delta = make_real3(pos2.x - pos1.x, pos2.y - pos1.y, pos2.z - pos1.z);
#ifdef EXCEPTIONS_ARE_PERIODIC
                        APPLY_PERIODIC_TO_DELTA(delta)
#endif
                        real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                        if (r2 > (real) 0) {
                            real invR = RSQRT(r2);
                            phiAcc += titScaled14Scales[s] * invR * q2;
                        }
                    }
                }
            }
        }
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        for (int offset = 16; offset > 0; offset >>= 1)
            phiAcc += __shfl_down_sync(0xffffffffu, phiAcc, offset);
#else
        for (int offset = 16; offset > 0; offset >>= 1)
            phiAcc += __shfl_down(phiAcc, offset);
#endif
        if (lane == 0) {
            mixed phiTotal = ((mixed) phiAcc) * ((mixed) ONE_4PI_EPS0);
            if (includeSelfAndPlasma != 0 && subWarp == 0) {
#ifdef USE_POSQ_CHARGES
                real q1 = pos1.w;
#else
                real q1 = charge[atom1];
#endif
                phiTotal += (mixed) (selfCoeff * q1 + totalChargeBuffer[0] * plasmaFactor);
            }
            if (phiTotal != (mixed) 0)
                ATOMIC_ADD(&phiBuffer[atom1], (mm_ulong) ((mm_long) (phiTotal * (mixed) 4294967296.0f)));
        }
    }
#else
    LOCAL real tempPhi[DIRECT_PHI_GROUP_SIZE];
#if CPH_USE_BLOCK_BOUNDS
    LOCAL int scan[DIRECT_PHI_GROUP_SIZE];
    LOCAL int passingBlocks[DIRECT_PHI_GROUP_SIZE];
#endif

    const int tid = LOCAL_ID;
    for (int t = GROUP_ID; t < numTitratable; t += NUM_GROUPS) {
    const int atom1 = titratableAtoms[t];
    const real4 pos1 = posq[atom1];
    real phiAcc = 0;

#if CPH_HAS_COULOMB && CPH_INCLUDE_DIRECT_SPACE
    if (includeDirect != 0) {
        const int exclStart = titExclOffset[t];
        const int exclEnd = titExclOffset[t + 1];
        const int2 exclRange = titExclBlockRange[t];
        const int exclMinBlock = exclRange.x;
        const int exclMaxBlock = exclRange.y;

#if CPH_USE_BLOCK_BOUNDS
        const int isTriclinic = (periodicBoxVecY.x != (real) 0 || periodicBoxVecZ.x != (real) 0 || periodicBoxVecZ.y != (real) 0) ? 1 : 0;
        const int warpInBlock = tid >> 5;
        const int lane = tid & 31;
        for (int blockBase = 0; blockBase < CPH_NUM_BLOCKS; blockBase += DIRECT_PHI_GROUP_SIZE) {
            int b = blockBase + tid;
            int includeBlock = 0;
            if (b < CPH_NUM_BLOCKS) {
                real4 bc = blockCenter[b];
                real4 bs = blockBoundingBox[b];
                real3 bd = make_real3(pos1.x - bc.x, pos1.y - bc.y, pos1.z - bc.z);
#if CPH_USE_PERIODIC
                APPLY_PERIODIC_TO_DELTA(bd)
#endif
                real maxDist = (real) CPH_CUTOFF + bc.w;
                if (bd.x*bd.x + bd.y*bd.y + bd.z*bd.z < maxDist*maxDist) {
                    real dx = max((real) 0, fabs(bd.x) - bs.x);
                    real dy = max((real) 0, fabs(bd.y) - bs.y);
                    real dz = max((real) 0, fabs(bd.z) - bs.z);
                    includeBlock = (dx*dx + dy*dy + dz*dz < (real) CPH_CUTOFF_SQUARED) ? 1 : 0;
                }
                if (isTriclinic && ((real) 0.5f*periodicBoxSize.z - bs.z < (real) CPH_CUTOFF || (real) 0.5f*periodicBoxSize.y - bs.y < (real) CPH_CUTOFF))
                    includeBlock = 1;
            }

            scan[tid] = includeBlock;
            SYNC_THREADS;
            for (int offset = 1; offset < DIRECT_PHI_GROUP_SIZE; offset *= 2) {
                int val = (tid >= offset) ? scan[tid - offset] : 0;
                SYNC_THREADS;
                if (tid >= offset)
                    scan[tid] += val;
                SYNC_THREADS;
            }
            int writeIdx = scan[tid] - 1;
            int numPass = scan[DIRECT_PHI_GROUP_SIZE - 1];
            if (numPass > 0) {
                if (includeBlock != 0)
                    passingBlocks[writeIdx] = b;
                SYNC_THREADS;

                for (int p = warpInBlock; p < numPass; p += 2) {
                    int pb = passingBlocks[p];
                    int j = pb * CPH_TILE_SIZE + lane;
                    if (j < CPH_NUM_ATOMS && j != atom1) {
                        bool excluded = false;
                        if (pb >= exclMinBlock && pb <= exclMaxBlock) {
                            for (int e = exclStart; e < exclEnd; e++) {
                                if (titExclPartners[e] == j) {
                                    excluded = true;
                                    break;
                                }
                            }
                        }
                        if (!excluded) {
                            real4 pos2 = posq[j];
#ifdef USE_POSQ_CHARGES
                            real q2 = pos2.w;
#else
                            real q2 = charge[j];
#endif
                            if (q2 != (real) 0) {
                                real3 delta = make_real3(pos2.x - pos1.x, pos2.y - pos1.y, pos2.z - pos1.z);
#if CPH_USE_PERIODIC
                                APPLY_PERIODIC_TO_DELTA(delta)
#endif
                                real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                                if (r2 > (real) 0 && r2 < (real) CPH_CUTOFF_SQUARED) {
                                    real invR = RSQRT(r2);
#if CPH_USE_EWALD
                                    real r = r2 * invR;
                                    real alphaR = (real) CPH_EWALD_ALPHA * r;
                                    real expAlphaRSqr = EXP(-alphaR * alphaR);
#ifdef USE_DOUBLE_PRECISION
                                    real erfcAlphaR = erfc(alphaR);
#else
                                    real erfcT = RECIP(1.0f + 0.3275911f * alphaR);
                                    real erfcAlphaR = (0.254829592f + (-0.284496736f + (1.421413741f + (-1.453152027f + 1.061405429f * erfcT) * erfcT) * erfcT) * erfcT) * erfcT * expAlphaRSqr;
#endif
                                    phiAcc += q2 * erfcAlphaR * invR;
#else
                                    phiAcc += q2 * (invR + (real) CPH_REACTION_FIELD_K * r2 - (real) CPH_REACTION_FIELD_C);
#endif
                                }
                            }
                        }
                    }
                }
            }
            SYNC_THREADS;
        }
#else
        for (int j = tid; j < CPH_NUM_ATOMS; j += DIRECT_PHI_GROUP_SIZE) {
            if (j != atom1) {
                int pb = j / CPH_TILE_SIZE;
                bool excluded = false;
                if (pb >= exclMinBlock && pb <= exclMaxBlock) {
                    for (int e = exclStart; e < exclEnd; e++) {
                        if (titExclPartners[e] == j) {
                            excluded = true;
                            break;
                        }
                    }
                }
                if (!excluded) {
                    real4 pos2 = posq[j];
#ifdef USE_POSQ_CHARGES
                    real q2 = pos2.w;
#else
                    real q2 = charge[j];
#endif
                    if (q2 != (real) 0) {
                        real3 delta = make_real3(pos2.x - pos1.x, pos2.y - pos1.y, pos2.z - pos1.z);
#if CPH_USE_PERIODIC
                        APPLY_PERIODIC_TO_DELTA(delta)
#endif
                        real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
#if CPH_USE_CUTOFF
                        if (r2 > (real) 0 && r2 < (real) CPH_CUTOFF_SQUARED)
#else
                        if (r2 > (real) 0)
#endif
                        {
                            real invR = RSQRT(r2);
#if CPH_USE_EWALD
                            real r = r2 * invR;
                            real alphaR = (real) CPH_EWALD_ALPHA * r;
                            real expAlphaRSqr = EXP(-alphaR * alphaR);
#ifdef USE_DOUBLE_PRECISION
                            real erfcAlphaR = erfc(alphaR);
#else
                            real erfcT = RECIP(1.0f + 0.3275911f * alphaR);
                            real erfcAlphaR = (0.254829592f + (-0.284496736f + (1.421413741f + (-1.453152027f + 1.061405429f * erfcT) * erfcT) * erfcT) * erfcT) * erfcT * expAlphaRSqr;
#endif
                            phiAcc += q2 * erfcAlphaR * invR;
#elif CPH_USE_CUTOFF
                            phiAcc += q2 * (invR + (real) CPH_REACTION_FIELD_K * r2 - (real) CPH_REACTION_FIELD_C);
#else
                            phiAcc += q2 * invR;
#endif
                        }
                    }
                }
            }
        }
#endif

        const int s14Start = titScaled14Offset[t];
        const int s14End = titScaled14Offset[t + 1];
        for (int s = s14Start + tid; s < s14End; s += DIRECT_PHI_GROUP_SIZE) {
            int j = titScaled14Partners[s];
            real4 pos2 = posq[j];
#ifdef USE_POSQ_CHARGES
            real q2 = pos2.w;
#else
            real q2 = charge[j];
#endif
            if (q2 != (real) 0) {
                real3 delta = make_real3(pos2.x - pos1.x, pos2.y - pos1.y, pos2.z - pos1.z);
#ifdef EXCEPTIONS_ARE_PERIODIC
                APPLY_PERIODIC_TO_DELTA(delta)
#endif
                real r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
                if (r2 > (real) 0) {
                    real invR = RSQRT(r2);
                    phiAcc += titScaled14Scales[s] * invR * q2;
                }
            }
        }
    }
#endif

    tempPhi[tid] = phiAcc;
    for (int offset = DIRECT_PHI_GROUP_SIZE / 2; offset > 0; offset >>= 1) {
        SYNC_THREADS;
        if (tid < offset)
            tempPhi[tid] += tempPhi[tid + offset];
    }
    if (tid == 0) {
        mixed phiTotal = ((mixed) tempPhi[0]) * ((mixed) ONE_4PI_EPS0);
        if (includeSelfAndPlasma != 0) {
#ifdef USE_POSQ_CHARGES
            real q1 = pos1.w;
#else
            real q1 = charge[atom1];
#endif
            phiTotal += (mixed) (selfCoeff * q1 + totalChargeBuffer[0] * plasmaFactor);
        }
        if (phiTotal != (mixed) 0)
            ATOMIC_ADD(&phiBuffer[atom1], (mm_ulong) ((mm_long) (phiTotal * (mixed) 4294967296.0f)));
    }
    SYNC_THREADS;
    }
#endif
}
#endif