/**
 * GPU kernels for ConstantPHForce (Aho et al., JCTC 2022).
 * Uses native double when USE_DOUBLE_PRECISION is defined, and portable
 * double-float (float2) arithmetic otherwise so Metal, OpenCL, CUDA, and HIP
 * all achieve ~1e-14 precision in lambda-space integration and potentials.
 */

#ifdef USE_DOUBLE_PRECISION

typedef double cph_df;

inline DEVICE cph_df df_make(double hi, double lo) {
    return hi + lo;
}

inline DEVICE cph_df df_from_float(float x) {
    return (double) x;
}

inline DEVICE double df_hi(cph_df a) {
    return a;
}

inline DEVICE double df_lo(cph_df a) {
    return 0.0;
}

inline DEVICE cph_df df_neg(cph_df a) {
    return -a;
}

inline DEVICE cph_df df_add(cph_df a, cph_df b) {
    return a + b;
}

inline DEVICE cph_df df_sub(cph_df a, cph_df b) {
    return a - b;
}

inline DEVICE cph_df df_mul(cph_df a, cph_df b) {
    return a * b;
}

inline DEVICE cph_df df_div(cph_df a, cph_df b) {
    return a / b;
}

inline DEVICE cph_df df_sqrt(cph_df a) {
    return (a > 0.0) ? sqrt(a) : 0.0;
}

inline DEVICE bool df_gt(cph_df a, cph_df b) {
    return a > b;
}

inline DEVICE bool df_lt(cph_df a, cph_df b) {
    return a < b;
}

inline DEVICE cph_df df_exp(cph_df a) {
    return exp(a);
}

inline DEVICE cph_df df_erfc(cph_df a) {
    return erfc(a);
}

inline DEVICE cph_df df_from_fixed(mm_ulong rawBits) {
    mm_long raw = (mm_long) rawBits;
    return ((double) raw) * 2.3283064365386962890625e-10;
}

#elif defined(__CUDA_ARCH__) || defined(USE_HIP)

// CUDA compiles Common kernels with --use_fast_math (fmad/ftz/prec-div=false), which
// breaks pure-float Dekker/Knuth double-float error-free transformations.  CUDA and HIP
// always support native IEEE-754 double in device code (unaffected by --use_fast_math),
// so keep the float2 buffer layout while performing each cph_df operation in native double.
typedef float2 cph_df;

inline DEVICE double df_to_double(cph_df a) {
    return (double) a.x + (double) a.y;
}

inline DEVICE cph_df df_from_double(double d) {
    float hi = (float) d;
    float lo = (float) (d - (double) hi);
    return make_float2(hi, lo);
}

inline DEVICE cph_df df_make(float hi, float lo) {
    return make_float2(hi, lo);
}

inline DEVICE cph_df df_from_float(float x) {
    return make_float2(x, 0.0f);
}

inline DEVICE float df_hi(cph_df a) {
    return a.x;
}

inline DEVICE float df_lo(cph_df a) {
    return a.y;
}

inline DEVICE cph_df df_neg(cph_df a) {
    return make_float2(-a.x, -a.y);
}

inline DEVICE cph_df df_add(cph_df a, cph_df b) {
    return df_from_double(df_to_double(a) + df_to_double(b));
}

inline DEVICE cph_df df_sub(cph_df a, cph_df b) {
    return df_from_double(df_to_double(a) - df_to_double(b));
}

inline DEVICE cph_df df_mul(cph_df a, cph_df b) {
    return df_from_double(df_to_double(a) * df_to_double(b));
}

inline DEVICE cph_df df_div(cph_df a, cph_df b) {
    return df_from_double(df_to_double(a) / df_to_double(b));
}

inline DEVICE cph_df df_sqrt(cph_df a) {
    double v = df_to_double(a);
    return (v > 0.0) ? df_from_double(sqrt(v)) : df_from_float(0.0f);
}

inline DEVICE bool df_gt(cph_df a, cph_df b) {
    return df_to_double(a) > df_to_double(b);
}

inline DEVICE bool df_lt(cph_df a, cph_df b) {
    return df_to_double(a) < df_to_double(b);
}

inline DEVICE cph_df df_exp(cph_df a) {
    double v = df_to_double(a);
    if (v < -80.0)
        return df_from_float(0.0f);
    if (v > 80.0)
        return df_from_float(1.0e34f);
    return df_from_double(exp(v));
}

inline DEVICE cph_df df_erfc(cph_df a) {
    return df_from_double(erfc(df_to_double(a)));
}

inline DEVICE cph_df df_from_fixed(mm_ulong rawBits) {
    mm_long raw = (mm_long) rawBits;
    return df_from_double(((double) raw) * 2.3283064365386962890625e-10);
}

#else

typedef float2 cph_df;

inline DEVICE cph_df df_make(float hi, float lo) {
    return make_float2(hi, lo);
}

inline DEVICE cph_df df_from_float(float x) {
    return make_float2(x, 0.0f);
}

inline DEVICE float df_hi(cph_df a) {
    return a.x;
}

inline DEVICE float df_lo(cph_df a) {
    return a.y;
}

inline DEVICE cph_df df_neg(cph_df a) {
    return make_float2(-a.x, -a.y);
}

inline DEVICE cph_df df_quickTwoSum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return make_float2(s, e);
}

inline DEVICE cph_df df_twoSum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return make_float2(s, e);
}

inline DEVICE cph_df df_add(cph_df a, cph_df b) {
    cph_df s = df_twoSum(a.x, b.x);
    cph_df t = df_twoSum(a.y, b.y);
    s.y += t.x;
    s = df_quickTwoSum(s.x, s.y);
    s.y += t.y;
    return df_quickTwoSum(s.x, s.y);
}

inline DEVICE cph_df df_sub(cph_df a, cph_df b) {
    return df_add(a, df_neg(b));
}

inline DEVICE cph_df df_twoProd(float a, float b) {
    float p = a * b;
    float err = fma(a, b, -p);
    return make_float2(p, err);
}

inline DEVICE cph_df df_mul(cph_df a, cph_df b) {
    cph_df p = df_twoProd(a.x, b.x);
    p.y += a.x * b.y + a.y * b.x;
    return df_quickTwoSum(p.x, p.y);
}

inline DEVICE cph_df df_div(cph_df a, cph_df b) {
    float q1 = a.x / b.x;
    cph_df r = df_sub(a, df_mul(df_from_float(q1), b));
    float q2 = r.x / b.x;
    r = df_sub(r, df_mul(df_from_float(q2), b));
    float q3 = r.x / b.x;
    cph_df out = df_quickTwoSum(q1, q2);
    return df_add(out, df_from_float(q3));
}

inline DEVICE cph_df df_sqrt(cph_df a) {
    if (a.x <= 0.0f)
        return df_from_float(0.0f);
    float x = SQRT(a.x);
    cph_df ax = df_from_float(x);
    return df_mul(df_add(ax, df_div(a, ax)), df_from_float(0.5f));
}

inline DEVICE bool df_gt(cph_df a, cph_df b) {
    return (a.x > b.x || (a.x == b.x && a.y > b.y));
}

inline DEVICE bool df_lt(cph_df a, cph_df b) {
    return (a.x < b.x || (a.x == b.x && a.y < b.y));
}

inline DEVICE cph_df df_exp(cph_df a) {
    if (a.x < -80.0f)
        return df_from_float(0.0f);
    if (a.x > 80.0f)
        return df_from_float(1.0e34f);
    int k = (int) floor(a.x * 1.4426950408889634f + 0.5f);
    cph_df ln2 = make_float2(0.6931471825f, -1.904654212e-09f);
    cph_df r = df_sub(a, df_mul(df_from_float((float) k), ln2));
    cph_df term = df_from_float(1.0f);
    cph_df s = term;
    for (int n = 1; n <= 10; n++) {
        term = df_div(df_mul(term, r), df_from_float((float) n));
        s = df_add(s, term);
    }
    float scale = ldexp(1.0f, k);
    return make_float2(s.x * scale, s.y * scale);
}

inline DEVICE cph_df df_erfc(cph_df a) {
    bool isNeg = (a.x < 0.0f || (a.x == 0.0f && a.y < 0.0f));
    cph_df x = isNeg ? df_neg(a) : a;
    cph_df res;
    if (x.x > 6.5f) {
        res = df_from_float(0.0f);
    }
    else if (x.x < 2.0f) {
        cph_df x2 = df_mul(x, x);
        cph_df s = df_from_float(1.0f);
        cph_df term = df_from_float(1.0f);
        for (int n = 1; n <= 28; n++) {
            term = df_div(df_mul(term, df_neg(x2)), df_from_float((float) n));
            s = df_add(s, df_div(term, df_from_float((float) (2 * n + 1))));
        }
        cph_df twoOverSqrtPi = make_float2(1.128379226f, -5.863538277e-08f);
        cph_df erfVal = df_mul(df_mul(twoOverSqrtPi, x), s);
        res = df_sub(df_from_float(1.0f), erfVal);
    }
    else {
        cph_df cf = df_from_float(0.0f);
        for (int k = 28; k >= 1; k--) {
            cf = df_div(df_from_float(0.5f * (float) k), df_add(x, cf));
        }
        cph_df invSqrtPi = make_float2(0.5641896129f, -2.931769139e-08f);
        cph_df expVal = df_exp(df_neg(df_mul(x, x)));
        res = df_div(df_mul(expVal, invSqrtPi), df_add(x, cf));
    }
    return isNeg ? df_sub(df_from_float(2.0f), res) : res;
}

inline DEVICE cph_df df_from_fixed(mm_ulong rawBits) {
    mm_long raw = (mm_long) rawBits;
    mm_long hiInt = raw >> 32;
    mm_long loInt = raw - (hiInt << 32);
    return df_add(df_from_float((float) hiInt),
                  df_from_float(((float) loInt) * 2.3283064365386963e-10f));
}

#endif

inline DEVICE cph_df evalMonomial(int varStart, int varEnd,
        GLOBAL const cph_df* RESTRICT lambdas,
        GLOBAL const int* RESTRICT multiPolyVarCoord,
        GLOBAL const int* RESTRICT multiPolyVarExp) {
    cph_df prod = df_from_float(1.0f);
    for (int v = varStart; v < varEnd; v++) {
        cph_df val = lambdas[multiPolyVarCoord[v]];
        int pw = multiPolyVarExp[v];
        for (int r = 0; r < pw; r++)
            prod = df_mul(prod, val);
    }
    return prod;
}

KERNEL void reducePhiToDvdlElec(
        int numCoords,
        GLOBAL const mm_ulong* RESTRICT phiBuffer,
        GLOBAL const int* RESTRICT coordAtomOffset,
        GLOBAL const int* RESTRICT coordTermAtoms,
        GLOBAL const cph_df* RESTRICT coordTermChargeDiff,
        GLOBAL cph_df* RESTRICT dvdlElec) {
    for (int k = GLOBAL_ID; k < numCoords; k += GLOBAL_SIZE) {
        cph_df sum = df_from_float(0.0f);
        int start = coordAtomOffset[k];
        int end = coordAtomOffset[k + 1];
        for (int idx = start; idx < end; idx++) {
            cph_df phi = df_from_fixed(phiBuffer[coordTermAtoms[idx]]);
            sum = df_add(sum, df_mul(phi, coordTermChargeDiff[idx]));
        }
        dvdlElec[k] = sum;
    }
}

KERNEL void evaluateLambdaForcesAndEnergies(
        int numCoords,
        int useMultiStateConstraints,
        int calibrationMode,
        cph_df pH,
        cph_df kBTln10,
        GLOBAL const cph_df* RESTRICT lambdas,
        GLOBAL const cph_df* RESTRICT dvdlElec,
        GLOBAL const int4* RESTRICT coordMeta,
        GLOBAL const int* RESTRICT coordBufferMult,
        GLOBAL const cph_df* RESTRICT coordRefPka,
        GLOBAL const cph_df* RESTRICT dwpParams,
        GLOBAL const int* RESTRICT poly1DOffset,
        GLOBAL const int* RESTRICT poly1DCount,
        GLOBAL const cph_df* RESTRICT poly1DCoeffs,
        GLOBAL const int* RESTRICT multiDvdlTermOffset,
        GLOBAL const int* RESTRICT multiDvdlTermCount,
        GLOBAL const cph_df* RESTRICT multiDvdlTermCoeffs,
        GLOBAL const int* RESTRICT multiDvdlTermVarStart,
        GLOBAL const int* RESTRICT multiDvdlTermVarEnd,
        GLOBAL const int* RESTRICT multiEnergyTermOffset,
        GLOBAL const int* RESTRICT multiEnergyTermCount,
        GLOBAL const int* RESTRICT multiEnergyTermCoordK,
        GLOBAL const cph_df* RESTRICT multiEnergyTermCoeffDiff,
        GLOBAL const cph_df* RESTRICT multiEnergyTermInvDegPlus1,
        GLOBAL const int* RESTRICT multiEnergyTermVarStart,
        GLOBAL const int* RESTRICT multiEnergyTermVarEnd,
        GLOBAL const int* RESTRICT multiPolyVarCoord,
        GLOBAL const int* RESTRICT multiPolyVarExp,
        GLOBAL cph_df* RESTRICT dvdlMM,
        GLOBAL cph_df* RESTRICT dvdlPH,
        GLOBAL cph_df* RESTRICT dvdlDwp,
        GLOBAL cph_df* RESTRICT dvdlTotal,
        GLOBAL cph_df* RESTRICT energyMM,
        GLOBAL cph_df* RESTRICT energyPH,
        GLOBAL cph_df* RESTRICT energyDwp) {
    for (int k = GLOBAL_ID; k < numCoords; k += GLOBAL_SIZE) {
        int4 meta = coordMeta[k];
        int K = meta.y;
        int stateIdx = meta.z;
        int isBuf = meta.w;
        cph_df mDf = df_from_float((float) coordBufferMult[k]);
        cph_df lam = lambdas[k];

        // 1. Calibration polynomial V^MM and dV^MM/dlambda
        cph_df dvdlSingleMM = df_from_float(0.0f);
        cph_df energySingleMM = df_from_float(0.0f);
        if (useMultiStateConstraints != 0 && K > 1) {
            int tStart = multiDvdlTermOffset[k];
            int tEnd = tStart + multiDvdlTermCount[k];
            for (int t = tStart; t < tEnd; t++) {
                cph_df prod = evalMonomial(multiDvdlTermVarStart[t], multiDvdlTermVarEnd[t],
                                           lambdas, multiPolyVarCoord, multiPolyVarExp);
                dvdlSingleMM = df_sub(dvdlSingleMM, df_mul(multiDvdlTermCoeffs[t], prod));
            }
            if (stateIdx == 0) {
                int eStart = multiEnergyTermOffset[k];
                int eEnd = eStart + multiEnergyTermCount[k];
                for (int t = eStart; t < eEnd; t++) {
                    cph_df prod = evalMonomial(multiEnergyTermVarStart[t], multiEnergyTermVarEnd[t],
                                               lambdas, multiPolyVarCoord, multiPolyVarExp);
                    cph_df term = df_mul(lambdas[multiEnergyTermCoordK[t]],
                                         df_mul(multiEnergyTermCoeffDiff[t],
                                                df_mul(prod, multiEnergyTermInvDegPlus1[t])));
                    energySingleMM = df_add(energySingleMM, term);
                }
            }
        }
        else {
            int cStart = poly1DOffset[k];
            int cCount = poly1DCount[k];
            for (int j = 0; j < cCount; j++)
                dvdlSingleMM = df_sub(df_mul(dvdlSingleMM, lam), poly1DCoeffs[cStart + j]);
            cph_df xp = lam;
            for (int j = cCount - 1, p = 1; j >= 0; j--, p++) {
                energySingleMM = df_sub(energySingleMM, df_div(df_mul(poly1DCoeffs[cStart + j], xp), df_from_float((float) p)));
                xp = df_mul(xp, lam);
            }
        }
        cph_df dMM = df_mul(mDf, dvdlSingleMM);
        cph_df eMM = df_mul(mDf, energySingleMM);

        // 2. pH chemical potential & double-well potential
        cph_df dPH = df_from_float(0.0f);
        cph_df ePH = df_from_float(0.0f);
        cph_df dDwp = df_from_float(0.0f);
        cph_df eDwp = df_from_float(0.0f);
        if (isBuf == 0) {
            int base = 10 * k;
            cph_df s = dwpParams[base + 0];
            cph_df f = dwpParams[base + 1];
            cph_df st = dwpParams[base + 4];
            cph_df m = dwpParams[base + 5];
            cph_df a = dwpParams[base + 6];
            cph_df b = dwpParams[base + 7];
            cph_df kd = dwpParams[base + 8];
            cph_df d = dwpParams[base + 9];

            cph_df refPka = coordRefPka[k];
            cph_df twoA = df_mul(df_from_float(2.0f), a);
            cph_df fiveSt = df_mul(df_from_float(5.0f), st);
            cph_df expArg = df_gt(refPka, pH)
                                ? df_mul(df_neg(fiveSt), df_sub(lam, twoA))
                                : df_mul(df_neg(fiveSt), df_add(df_sub(lam, df_from_float(1.0f)), twoA));
            cph_df pref = df_mul(kBTln10, df_sub(refPka, pH));
            if (df_gt(expArg, df_from_float(5.0f))) {
                cph_df e = df_exp(df_neg(expArg));
                cph_df denom = df_add(df_from_float(1.0f), e);
                ePH = df_div(df_mul(pref, e), denom);
                dPH = df_div(df_mul(df_mul(pref, fiveSt), e), df_mul(denom, denom));
            }
            else {
                cph_df e = df_exp(expArg);
                cph_df denom = df_add(df_from_float(1.0f), e);
                ePH = df_div(pref, denom);
                dPH = df_div(df_mul(df_mul(pref, fiveSt), e), df_mul(denom, denom));
            }

            cph_df sInvSq = df_div(df_from_float(1.0f), df_mul(s, s));
            cph_df aInvSq = df_div(df_from_float(1.0f), df_mul(a, a));
            cph_df devRight = df_sub(df_sub(lam, df_from_float(1.0f)), b);
            cph_df expRight = df_exp(df_mul(df_from_float(-0.5f), df_mul(df_mul(devRight, devRight), aInvSq)));
            cph_df devLeft = df_add(lam, b);
            cph_df expLeft = df_exp(df_mul(df_from_float(-0.5f), df_mul(df_mul(devLeft, devLeft), aInvSq)));
            cph_df devMid = df_sub(lam, df_from_float(0.5f));
            cph_df expMid = df_exp(df_mul(df_from_float(-0.5f), df_mul(df_mul(devMid, devMid), sInvSq)));
            cph_df erfArgRight = df_mul(st, df_sub(df_sub(lam, df_from_float(1.0f)), m));
            cph_df erfArgLeft = df_mul(st, df_add(lam, m));
            cph_df wallTerm = df_mul(df_mul(f, df_from_float(0.5f)),
                                     df_add(df_erfc(df_neg(erfArgRight)), df_erfc(erfArgLeft)));
            eDwp = df_add(df_sub(df_mul(d, expMid), df_mul(kd, df_add(expRight, expLeft))), wallTerm);
            cph_df invSqrtPi = df_make(0.5641896129f, -2.931769139e-08f);
            cph_df wallDeriv = df_mul(df_mul(df_mul(f, st),
                                             df_sub(df_exp(df_neg(df_mul(erfArgRight, erfArgRight))),
                                                    df_exp(df_neg(df_mul(erfArgLeft, erfArgLeft))))),
                                      invSqrtPi);
            dDwp = df_add(df_sub(df_mul(df_mul(kd, df_add(df_mul(devRight, expRight), df_mul(devLeft, expLeft))), aInvSq),
                                 df_mul(df_mul(df_mul(d, devMid), expMid), sInvSq)),
                          wallDeriv);
        }

        cph_df dElec = dvdlElec[k];
        dvdlMM[k] = dMM;
        dvdlPH[k] = dPH;
        dvdlDwp[k] = dDwp;
        energyMM[k] = eMM;
        energyPH[k] = ePH;
        energyDwp[k] = eDwp;
        dvdlTotal[k] = (calibrationMode != 0) ? dElec : df_add(df_add(dElec, dMM), df_add(dPH, dDwp));
    }
}

KERNEL void reduceLambdaEnergies(
        int numCoords,
        int addToEnergyBuffer,
        GLOBAL const cph_df* RESTRICT energyMM,
        GLOBAL const cph_df* RESTRICT energyPH,
        GLOBAL const cph_df* RESTRICT energyDwp,
        GLOBAL cph_df* RESTRICT lambdaEnergiesOut,
        GLOBAL mixed* RESTRICT energyBuffer) {
    LOCAL cph_df tempMM[WORK_GROUP_SIZE];
    LOCAL cph_df tempPH[WORK_GROUP_SIZE];
    LOCAL cph_df tempDwp[WORK_GROUP_SIZE];

    cph_df sMM = df_from_float(0.0f);
    cph_df sPH = df_from_float(0.0f);
    cph_df sDwp = df_from_float(0.0f);
    for (int i = LOCAL_ID; i < numCoords; i += LOCAL_SIZE) {
        sMM = df_add(sMM, energyMM[i]);
        sPH = df_add(sPH, energyPH[i]);
        sDwp = df_add(sDwp, energyDwp[i]);
    }
    tempMM[LOCAL_ID] = sMM;
    tempPH[LOCAL_ID] = sPH;
    tempDwp[LOCAL_ID] = sDwp;
    for (int offset = 1; offset < WORK_GROUP_SIZE; offset *= 2) {
        SYNC_THREADS;
        if (LOCAL_ID % (2 * offset) == 0 && LOCAL_ID + offset < WORK_GROUP_SIZE) {
            tempMM[LOCAL_ID] = df_add(tempMM[LOCAL_ID], tempMM[LOCAL_ID + offset]);
            tempPH[LOCAL_ID] = df_add(tempPH[LOCAL_ID], tempPH[LOCAL_ID + offset]);
            tempDwp[LOCAL_ID] = df_add(tempDwp[LOCAL_ID], tempDwp[LOCAL_ID + offset]);
        }
    }
    if (LOCAL_ID == 0) {
        cph_df totalMM = tempMM[0];
        cph_df totalPH = tempPH[0];
        cph_df totalDwp = tempDwp[0];
        lambdaEnergiesOut[0] = totalMM;
        lambdaEnergiesOut[1] = totalPH;
        lambdaEnergiesOut[2] = totalDwp;
        if (addToEnergyBuffer != 0) {
            cph_df total = df_add(df_add(totalMM, totalPH), totalDwp);
            energyBuffer[0] += ((mixed) df_hi(total)) + ((mixed) df_lo(total));
        }
    }
}

KERNEL void stepLambdaLeapfrog(
        int numCoords,
        cph_df dt,
        cph_df lambdaMass,
        GLOBAL const int* RESTRICT coordBufferMult,
        GLOBAL const cph_df* RESTRICT dvdlElec,
        GLOBAL const cph_df* RESTRICT dvdlMM,
        GLOBAL const cph_df* RESTRICT dvdlPH,
        GLOBAL const cph_df* RESTRICT dvdlDwp,
        GLOBAL const cph_df* RESTRICT dvdlTotal,
        GLOBAL cph_df* RESTRICT lambdas,
        GLOBAL cph_df* RESTRICT oldLambdas,
        GLOBAL cph_df* RESTRICT velocities) {
    for (int i = GLOBAL_ID; i < numCoords; i += GLOBAL_SIZE) {
        int M = coordBufferMult[i];
        cph_df mDf = df_from_float((float) M);
        cph_df invMass = df_div(mDf, lambdaMass);
        cph_df forcePerCopy = (M > 1)
                                  ? df_add(df_add(df_div(dvdlElec[i], mDf), df_div(dvdlMM[i], mDf)),
                                           df_add(dvdlPH[i], dvdlDwp[i]))
                                  : dvdlTotal[i];
        cph_df v = df_sub(velocities[i], df_mul(df_mul(invMass, forcePerCopy), dt));
        cph_df lam = lambdas[i];
        oldLambdas[i] = lam;
        lambdas[i] = df_add(lam, df_mul(v, dt));
        velocities[i] = v;
    }
}

KERNEL void stepLambdaBussiThermostat(
        int numCoords,
        cph_df dt,
        cph_df lambdaMass,
        cph_df factor,
        cph_df ekinRef,
        cph_df invNf,
        cph_df r1,
        cph_df sumR2,
        GLOBAL cph_df* RESTRICT lambdas,
        GLOBAL const cph_df* RESTRICT oldLambdas,
        GLOBAL cph_df* RESTRICT velocities) {
    LOCAL cph_df tempEkin[WORK_GROUP_SIZE];
    LOCAL cph_df sharedAlpha;

    cph_df halfMass = df_mul(df_from_float(0.5f), lambdaMass);
    cph_df ekinSum = df_from_float(0.0f);
    for (int i = LOCAL_ID; i < numCoords; i += LOCAL_SIZE) {
        cph_df v = velocities[i];
        ekinSum = df_add(ekinSum, df_mul(halfMass, df_mul(v, v)));
    }
    tempEkin[LOCAL_ID] = ekinSum;
    for (int offset = 1; offset < WORK_GROUP_SIZE; offset *= 2) {
        SYNC_THREADS;
        if (LOCAL_ID % (2 * offset) == 0 && LOCAL_ID + offset < WORK_GROUP_SIZE)
            tempEkin[LOCAL_ID] = df_add(tempEkin[LOCAL_ID], tempEkin[LOCAL_ID + offset]);
    }
    if (LOCAL_ID == 0) {
        cph_df ekinTotal = tempEkin[0];
        cph_df zero = df_from_float(0.0f);
        cph_df alpha = df_from_float(1.0f);
        if (df_gt(ekinTotal, zero)) {
            cph_df oneMinusF = df_sub(df_from_float(1.0f), factor);
            cph_df r1Sq = df_mul(r1, r1);
            cph_df term1 = df_mul(oneMinusF, df_sub(df_mul(df_mul(ekinRef, df_add(r1Sq, sumR2)), invNf), ekinTotal));
            cph_df crossArg = df_mul(df_mul(df_mul(ekinRef, ekinTotal), invNf), df_mul(oneMinusF, factor));
            cph_df term2 = df_mul(df_from_float(2.0f), df_mul(r1, df_sqrt(crossArg)));
            cph_df ekinNew = df_add(ekinTotal, df_add(term1, term2));
            alpha = df_gt(ekinNew, zero) ? df_sqrt(df_div(ekinNew, ekinTotal)) : zero;
        }
        sharedAlpha = alpha;
    }
    SYNC_THREADS;
    cph_df alpha = sharedAlpha;
    for (int i = LOCAL_ID; i < numCoords; i += LOCAL_SIZE) {
        cph_df v = df_mul(velocities[i], alpha);
        velocities[i] = v;
        lambdas[i] = df_add(oldLambdas[i], df_mul(v, dt));
    }
}

KERNEL void computeConstraintDiff(
        int numConstraints,
        int numCoords,
        GLOBAL const cph_df* RESTRICT C,
        GLOBAL const cph_df* RESTRICT C0,
        GLOBAL const cph_df* RESTRICT lambdas,
        GLOBAL cph_df* RESTRICT diff) {
    for (int r = GLOBAL_ID; r < numConstraints; r += GLOBAL_SIZE) {
        cph_df val = df_from_float(0.0f);
        int base = r * numCoords;
        for (int k = 0; k < numCoords; k++)
            val = df_add(val, df_mul(C[base + k], lambdas[k]));
        diff[r] = df_sub(val, C0[r]);
    }
}

KERNEL void computeConstraintMu(
        int numConstraints,
        GLOBAL const cph_df* RESTRICT Ainv,
        GLOBAL const cph_df* RESTRICT diff,
        GLOBAL cph_df* RESTRICT mu) {
    for (int i = GLOBAL_ID; i < numConstraints; i += GLOBAL_SIZE) {
        cph_df sum = df_from_float(0.0f);
        int base = i * numConstraints;
        for (int j = 0; j < numConstraints; j++)
            sum = df_add(sum, df_mul(Ainv[base + j], diff[j]));
        mu[i] = sum;
    }
}

KERNEL void applyConstraintCorrection(
        int numCoords,
        int numConstraints,
        cph_df invDt,
        GLOBAL const cph_df* RESTRICT C,
        GLOBAL const cph_df* RESTRICT mu,
        GLOBAL const cph_df* RESTRICT oldLambdas,
        GLOBAL cph_df* RESTRICT lambdas,
        GLOBAL cph_df* RESTRICT velocities) {
    for (int k = GLOBAL_ID; k < numCoords; k += GLOBAL_SIZE) {
        cph_df corr = df_from_float(0.0f);
        for (int i = 0; i < numConstraints; i++)
            corr = df_add(corr, df_mul(mu[i], C[i * numCoords + k]));
        cph_df lam = df_sub(lambdas[k], corr);
        lambdas[k] = lam;
        velocities[k] = df_mul(df_sub(lam, oldLambdas[k]), invDt);
    }
}

KERNEL void checkLambdaBoundsKernel(
        int numCoords,
        GLOBAL const cph_df* RESTRICT lambdas,
        GLOBAL int* RESTRICT boundsError) {
    cph_df loBound = df_from_float(-0.15f);
    cph_df hiBound = df_from_float(1.15f);
    for (int i = GLOBAL_ID; i < numCoords; i += GLOBAL_SIZE) {
        cph_df lam = lambdas[i];
        if (!(df_gt(lam, loBound) && df_lt(lam, hiBound)))
            boundsError[0] = i + 1;
    }
}

KERNEL void computeTitratableCharges(
        int numTitratable,
        GLOBAL const int4* RESTRICT titratableSiteMeta,
        GLOBAL const cph_df* RESTRICT titratableState0Charge,
        GLOBAL const cph_df* RESTRICT titratableStateBCharges,
        GLOBAL const cph_df* RESTRICT lambdas,
        GLOBAL real* RESTRICT titratableCharges) {
    cph_df one = df_from_float(1.0f);
    for (int i = GLOBAL_ID; i < numTitratable; i += GLOBAL_SIZE) {
        int4 meta = titratableSiteMeta[i];
        int firstCoord = meta.x;
        int K = meta.y;
        int bOffset = meta.z;
        cph_df q0 = titratableState0Charge[i];
        cph_df q = df_from_float(0.0f);
        for (int k = 0; k < K; k++) {
            cph_df lam = lambdas[firstCoord + k];
            cph_df qB = titratableStateBCharges[bOffset + k];
            q = df_add(q, df_add(df_mul(df_sub(one, lam), q0), df_mul(lam, qB)));
        }
        titratableCharges[i] = (real) df_hi(q);
    }
}
