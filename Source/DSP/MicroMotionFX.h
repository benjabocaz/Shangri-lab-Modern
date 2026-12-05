#pragma once
#include "ModernModules.h"
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>

//==============================================================================
// MicroMotionFX (Inspirado en Waves MondoMod — AM + FM en serie + Rotation)
// Alinea en fase la banda grave (<160 Hz) con el retardo central del FM para
// suma 100% plana sin muescas de cancelacion.
//==============================================================================
class MicroMotionFX
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        size_t needed = static_cast<size_t> (sr * 0.045);
        bufSize = 1;
        while (bufSize < needed) bufSize <<= 1;
        mask = bufSize - 1;

        delayBufL.assign (bufSize, 0.0f);
        delayBufR.assign (bufSize, 0.0f);
        lowDelayBufL.assign (bufSize, 0.0f);
        lowDelayBufR.assign (bufSize, 0.0f);

        xover160.prepare (sr, 160.0f);

        smoothCoeff = 1.0f - std::exp (-1.0f / (0.025f * fs));
        wasEnabled = false;
        reset();
    }

    void reset()
    {
        std::fill (delayBufL.begin(), delayBufL.end(), 0.0f);
        std::fill (delayBufR.begin(), delayBufR.end(), 0.0f);
        std::fill (lowDelayBufL.begin(), lowDelayBufL.end(), 0.0f);
        std::fill (lowDelayBufR.begin(), lowDelayBufR.end(), 0.0f);
        writePos = 0;
        xover160.reset();
        lfoPhase = 0.0f;
        lfoPhase2 = 1.5707963f;
        smDepth = 0.0f;
        smRateHz = 0.35f;
        smInitialized = false;
    }

    // fmScale: 1.0 normal, ~0.65 cuando PHASE SAFE + Mic 2 MicroShift estan activos juntos
    void processBuffer (juce::AudioBuffer<float>& buffer, bool enabled, int modeIdx,
                        float rateHz, float depth, float fmScale = 1.0f) noexcept
    {
        if (! enabled || depth <= 0.001f || buffer.getNumChannels() < 2 || buffer.getNumSamples() <= 0)
        {
            if (wasEnabled)
            {
                reset();
                wasEnabled = false;
            }
            return;
        }

        if (! wasEnabled)
        {
            reset();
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

        float amScale  = 0.14f;
        float fmMaxMs  = 0.85f;
        float rotScale = 0.16f;

        if (modeIdx == 0)
        {
            amScale  = 0.12f;
            fmMaxMs  = 0.70f;
            rotScale = 0.14f;
        }
        else if (modeIdx == 1)
        {
            amScale  = 0.18f;
            fmMaxMs  = 1.65f;
            rotScale = 0.48f;
        }
        else
        {
            amScale  = 0.30f;
            fmMaxMs  = 1.35f;
            rotScale = 0.05f;
        }

        const float baseDelaySamps = 0.0025f * fs; // 2.5 ms centro (alineado en graves y agudos)
        const float maxFmSamps     = fmMaxMs * std::clamp (fmScale, 0.25f, 1.0f) * 0.001f * fs;
        constexpr float twoPi      = juce::MathConstants<float>::twoPi;

        auto* L = buffer.getWritePointer (0);
        auto* R = buffer.getWritePointer (1);
        const int numSamples = buffer.getNumSamples();

        for (int i = 0; i < numSamples; ++i)
        {
            smRateHz += smoothCoeff * (targetRate  - smRateHz);
            smDepth  += smoothCoeff * (targetDepth - smDepth);

            const float inc = twoPi * smRateHz / fs;
            lfoPhase += inc;
            if (lfoPhase >= twoPi) lfoPhase -= twoPi;

            lfoPhase2 += inc * 1.13f;
            if (lfoPhase2 >= twoPi) lfoPhase2 -= twoPi;

            const float sin1 = AnalogDspFast::fastSin (lfoPhase);
            const float sin2 = AnalogDspFast::fastSin (lfoPhase2);

            float lowL = 0.0f, hiL = 0.0f;
            float lowR = 0.0f, hiR = 0.0f;
            xover160.processSample (0, L[i], lowL, hiL);
            xover160.processSample (1, R[i], lowR, hiR);

            // Ambas bandas pasan por el mismo retardo base (2.5 ms) para fase 100% alineada
            lowDelayBufL[writePos] = lowL;
            lowDelayBufR[writePos] = lowR;
            delayBufL[writePos]    = hiL;
            delayBufR[writePos]    = hiR;

            const float alignedLowL = readFrac (lowDelayBufL, baseDelaySamps);
            const float alignedLowR = readFrac (lowDelayBufR, baseDelaySamps);

            const float fmOffsetL = sin1 * maxFmSamps * smDepth;
            const float fmOffsetR = (modeIdx == 2 ? sin1 : -sin2) * maxFmSamps * smDepth;

            float modHiL = readFrac (delayBufL, baseDelaySamps + fmOffsetL);
            float modHiR = readFrac (delayBufR, baseDelaySamps + fmOffsetR);

            const float amGainL = 1.0f + sin2 * (amScale * smDepth);
            const float amGainR = 1.0f - sin2 * (amScale * smDepth * (modeIdx == 2 ? -1.0f : 0.75f));
            modHiL *= amGainL;
            modHiR *= amGainR;

            const float rotAmt = sin1 * (rotScale * smDepth);
            const float panL = std::sqrt (std::clamp (1.0f - rotAmt, 0.25f, 1.75f));
            const float panR = std::sqrt (std::clamp (1.0f + rotAmt, 0.25f, 1.75f));

            L[i] = alignedLowL - (modHiL * panL);
            R[i] = alignedLowR - (modHiR * panR);

            writePos = (writePos + 1) & mask;
        }
    }

private:
    inline float readFrac (const std::vector<float>& buf, float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 1.0f, static_cast<float> (bufSize - 4));
        const auto dInt = static_cast<size_t> (d);
        const float frac = d - static_cast<float> (dInt);
        const size_t idx0 = (writePos - dInt) & mask;
        const size_t idx1 = (idx0 - 1) & mask;
        return buf[idx0] * (1.0f - frac) + buf[idx1] * frac;
    }

    double sr = 44100.0;
    size_t bufSize = 2048, mask = 2047, writePos = 0;
    std::vector<float> delayBufL, delayBufR, lowDelayBufL, lowDelayBufR;
    LR2SplitStereo xover160;

    float smoothCoeff = 0.001f;
    float lfoPhase = 0.0f, lfoPhase2 = 1.5707963f;
    float smDepth = 0.0f, smRateHz = 0.35f;
    bool smInitialized = false;
    bool wasEnabled = false;
};
