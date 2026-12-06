#pragma once
#include "ModernModules.h"
#include <array>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

//==============================================================================
// MicroMotionFX v2.0 (Pro CPU / RAM + 0ms en modos vocales)
// - Almacenamiento contiguo L1-friendly + limpieza progresiva en bypass (0 picos)
// - Fast-path de suavizado (evita recomputar LFO inc por muestra en estado estable)
// - 0: Vocal Drift    -> Micro-paneo microscopico alrededor del centro (0ms)
// - 1: Wide Micro-Pan -> Micro-paneo sutil + Widener limpio sobre 220 Hz (0ms)
// - 2: Orbit AM+FM    -> Modulacion creativa con graves alineados en fase
//==============================================================================
class MicroMotionFX
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        const size_t needed = std::max<size_t> (128, static_cast<size_t> (sr * 0.020) + 16);
        bufSize = 1;
        while (bufSize < needed) bufSize <<= 1;
        mask = bufSize - 1;

        // 4 lineas contiguas (delayL, delayR, lowL, lowR) -> ~16 KB totales @ 48 kHz!
        storage.assign (bufSize * 4, 0.0f);
        clearCursor = storage.size();

        xover160.prepare (sr, 160.0f);
        xover220.prepare (sr, 220.0f);

        auto calcAp = [fs] (float hz)
        {
            const float t = std::tan (juce::MathConstants<float>::pi * hz / fs);
            return (t - 1.0f) / (t + 1.0f);
        };
        wideApCoeffL = calcAp (620.0f);
        wideApCoeffR = calcAp (1480.0f);

        smoothCoeff = 1.0f - std::exp (-1.0f / (0.025f * fs));
        wasEnabled = false;
        lastModeIdx = -1;
        reset();
    }

    void reset()
    {
        std::fill (storage.begin(), storage.end(), 0.0f);
        clearCursor = storage.size();
        resetScalarStates();
    }

    void processBuffer (juce::AudioBuffer<float>& buffer, bool enabled, int modeIdx,
                        float rateHz, float depth, float fmScale = 1.0f) noexcept
    {
        if (! enabled || depth <= 0.001f || buffer.getNumChannels() < 2 || buffer.getNumSamples() <= 0)
        {
            if (wasEnabled)
            {
                resetScalarStates();
                clearCursor = 0;
                wasEnabled = false;
            }
            stepProgressiveClear (1024);
            return;
        }

        if (! wasEnabled || modeIdx != lastModeIdx)
        {
            if (! wasEnabled)
            {
                ensureCleared();
                resetScalarStates();
            }
            lastModeIdx = modeIdx;
            wasEnabled = true;
        }

        const float fs = static_cast<float> (sr);
        const float targetRate  = std::clamp (rateHz, 0.05f, 6.0f);
        const float targetDepth = std::clamp (depth, 0.0f, 1.0f);

        if (! smInitialized)
        {
            smRateHz = targetRate;
            smDepth  = targetDepth;
            smInitialized = true;
        }

        const bool needsSmooth = (std::abs (targetRate - smRateHz) > 1.0e-4f)
                              || (std::abs (targetDepth - smDepth) > 1.0e-4f);
        if (! needsSmooth)
        {
            smRateHz = targetRate;
            smDepth  = targetDepth;
        }

        constexpr float twoPi = juce::MathConstants<float>::twoPi;
        const float invFsTwoPi = twoPi / fs;
        auto* L = buffer.getWritePointer (0);
        auto* R = buffer.getWritePointer (1);
        const int numSamples = buffer.getNumSamples();

        float lPh1 = lfoPhase;
        float lPh2 = lfoPhase2;
        float fixedInc = smRateHz * invFsTwoPi;

        if (modeIdx == 0) // 0: VOCAL DRIFT
        {
            for (int i = 0; i < numSamples; ++i)
            {
                if (needsSmooth)
                {
                    smRateHz += smoothCoeff * (targetRate  - smRateHz);
                    smDepth  += smoothCoeff * (targetDepth - smDepth);
                    fixedInc  = smRateHz * invFsTwoPi;
                }

                lPh1 += fixedInc;        if (lPh1 >= twoPi) lPh1 -= twoPi;
                lPh2 += fixedInc * 0.63f; if (lPh2 >= twoPi) lPh2 -= twoPi;

                const float s2   = AnalogDspFast::fastSin (lPh2);
                const float sway = 0.72f * AnalogDspFast::fastSin (lPh1) + 0.28f * s2;
                const float pan  = sway * (0.11f * smDepth);

                const float gainL  = std::sqrt (std::clamp (1.0f - pan, 0.50f, 1.50f));
                const float gainR  = std::sqrt (std::clamp (1.0f + pan, 0.50f, 1.50f));
                const float breath = 1.0f + s2 * (0.025f * smDepth);

                L[i] *= gainL * breath;
                R[i] *= gainR * breath;
            }
            lfoPhase  = lPh1;
            lfoPhase2 = lPh2;
            return;
        }

        if (modeIdx == 1) // 1: WIDE MICRO-PAN
        {
            float apZL = wideApZ1L, apZR = wideApZ1R;
            const float cL = wideApCoeffL, cR = wideApCoeffR;

            for (int i = 0; i < numSamples; ++i)
            {
                if (needsSmooth)
                {
                    smRateHz += smoothCoeff * (targetRate  - smRateHz);
                    smDepth  += smoothCoeff * (targetDepth - smDepth);
                    fixedInc  = smRateHz * invFsTwoPi;
                }

                lPh1 += fixedInc;        if (lPh1 >= twoPi) lPh1 -= twoPi;
                lPh2 += fixedInc * 0.71f; if (lPh2 >= twoPi) lPh2 -= twoPi;

                float lowL = 0.0f, hiL = 0.0f, lowR = 0.0f, hiR = 0.0f;
                xover220.processSample (0, L[i], lowL, hiL);
                xover220.processSample (1, R[i], lowR, hiR);

                const float apL = cL * hiL + apZL; apZL = hiL - cL * apL;
                const float apR = cR * hiR + apZR; apZR = hiR - cR * apR;

                const float midHi      = 0.5f * (hiL + hiR);
                const float sideIn     = 0.5f * (hiL - hiR);
                const float pseudoSide = 0.5f * (apL - apR);
                const float outSide    = sideIn * (1.0f + 0.28f * smDepth) + pseudoSide * (0.34f * smDepth);

                const float sway = 0.75f * AnalogDspFast::fastSin (lPh1)
                                 + 0.25f * AnalogDspFast::fastSin (lPh2);
                const float pan  = sway * (0.15f * smDepth);
                const float gainL = std::sqrt (std::clamp (1.0f - pan, 0.45f, 1.55f));
                const float gainR = std::sqrt (std::clamp (1.0f + pan, 0.45f, 1.55f));

                L[i] = lowL - ((midHi + outSide) * gainL);
                R[i] = lowR - ((midHi - outSide) * gainR);
            }
            wideApZ1L = apZL; wideApZ1R = apZR;
            lfoPhase  = lPh1; lfoPhase2 = lPh2;
            return;
        }

        // 2: ORBIT AM+FM
        const float baseDelaySamps = 0.0025f * fs;
        const float maxFmSamps     = 1.45f * std::clamp (fmScale, 0.25f, 1.0f) * 0.001f * fs;

        float* delayBufL    = storage.data();
        float* delayBufR    = delayBufL + bufSize;
        float* lowDelayBufL = delayBufR + bufSize;
        float* lowDelayBufR = lowDelayBufL + bufSize;
        size_t wp = writePos;
        const size_t lMask = mask;
        const float maxD = static_cast<float> (bufSize - 4);

        auto readFracPtr = [lMask, maxD] (const float* buf, size_t curWp, float delaySamples) noexcept -> float
        {
            const float d = std::clamp (delaySamples, 1.0f, maxD);
            const auto dInt = static_cast<size_t> (d);
            const float frac = d - static_cast<float> (dInt);
            const size_t idx0 = (curWp - dInt) & lMask;
            const size_t idx1 = (idx0 - 1) & lMask;
            return buf[idx0] + frac * (buf[idx1] - buf[idx0]);
        };

        for (int i = 0; i < numSamples; ++i)
        {
            if (needsSmooth)
            {
                smRateHz += smoothCoeff * (targetRate  - smRateHz);
                smDepth  += smoothCoeff * (targetDepth - smDepth);
                fixedInc  = smRateHz * invFsTwoPi;
            }

            lPh1 += fixedInc;        if (lPh1 >= twoPi) lPh1 -= twoPi;
            lPh2 += fixedInc * 1.13f; if (lPh2 >= twoPi) lPh2 -= twoPi;

            const float sin1 = AnalogDspFast::fastSin (lPh1);
            const float sin2 = AnalogDspFast::fastSin (lPh2);

            float lowL = 0.0f, hiL = 0.0f, lowR = 0.0f, hiR = 0.0f;
            xover160.processSample (0, L[i], lowL, hiL);
            xover160.processSample (1, R[i], lowR, hiR);

            lowDelayBufL[wp] = lowL;
            lowDelayBufR[wp] = lowR;
            delayBufL[wp]    = hiL;
            delayBufR[wp]    = hiR;

            const float alignedLowL = readFracPtr (lowDelayBufL, wp, baseDelaySamps);
            const float alignedLowR = readFracPtr (lowDelayBufR, wp, baseDelaySamps);

            float modHiL = readFracPtr (delayBufL, wp, baseDelaySamps + sin1 * maxFmSamps * smDepth);
            float modHiR = readFracPtr (delayBufR, wp, baseDelaySamps - sin2 * maxFmSamps * smDepth);

            modHiL *= 1.0f + sin2 * (0.20f * smDepth);
            modHiR *= 1.0f - sin2 * (0.16f * smDepth);

            const float rotAmt = sin1 * (0.38f * smDepth);
            const float panL = std::sqrt (std::clamp (1.0f - rotAmt, 0.25f, 1.75f));
            const float panR = std::sqrt (std::clamp (1.0f + rotAmt, 0.25f, 1.75f));

            L[i] = alignedLowL - (modHiL * panL);
            R[i] = alignedLowR - (modHiR * panR);

            wp = (wp + 1) & lMask;
        }

        writePos  = wp;
        lfoPhase  = lPh1;
        lfoPhase2 = lPh2;
    }

private:
    void resetScalarStates() noexcept
    {
        writePos = 0;
        xover160.reset();
        xover220.reset();
        wideApZ1L = wideApZ1R = 0.0f;
        lfoPhase = 0.0f;
        lfoPhase2 = 1.5707963f;
        smDepth = 0.0f;
        smRateHz = 0.35f;
        smInitialized = false;
    }

    void stepProgressiveClear (size_t budget) noexcept
    {
        if (clearCursor >= storage.size()) return;
        const size_t n = std::min (budget, storage.size() - clearCursor);
        std::memset (storage.data() + clearCursor, 0, n * sizeof (float));
        clearCursor += n;
    }

    void ensureCleared() noexcept
    {
        if (clearCursor < storage.size())
        {
            std::memset (storage.data() + clearCursor, 0, (storage.size() - clearCursor) * sizeof (float));
            clearCursor = storage.size();
        }
    }

    double sr = 44100.0;
    size_t bufSize = 1024, mask = 1023, writePos = 0, clearCursor = 0;
    std::vector<float> storage;
    LR2SplitStereo xover160, xover220;

    float wideApCoeffL = 0.0f, wideApCoeffR = 0.0f;
    float wideApZ1L = 0.0f, wideApZ1R = 0.0f;

    float smoothCoeff = 0.001f;
    float lfoPhase = 0.0f, lfoPhase2 = 1.5707963f;
    float smDepth = 0.0f, smRateHz = 0.35f;
    bool smInitialized = false;
    bool wasEnabled = false;
    int lastModeIdx = -1;
};
