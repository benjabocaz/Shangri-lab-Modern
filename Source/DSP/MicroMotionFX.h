#pragma once
#include "ModernModules.h"
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>

//==============================================================================
// MicroMotionFX v1.1 (Ultra eficiente + 0ms en modos vocales)
// - 0: Vocal Drift    -> Micro-paneo microscopico alrededor del centro (CERO FM, 0ms)
// - 1: Wide Micro-Pan -> Micro-paneo sutil + Widener limpio sobre 220 Hz (mono-safe, 0ms)
// - 2: Orbit AM+FM    -> Modulacion creativa clasica con graves alineados en fase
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
        xover220.prepare (sr, 220.0f);

        // 2 All-Pass de 1er orden complementarios para Widener limpio mono-compatible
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
        std::fill (delayBufL.begin(), delayBufL.end(), 0.0f);
        std::fill (delayBufR.begin(), delayBufR.end(), 0.0f);
        std::fill (lowDelayBufL.begin(), lowDelayBufL.end(), 0.0f);
        std::fill (lowDelayBufR.begin(), lowDelayBufR.end(), 0.0f);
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

        if (! wasEnabled || modeIdx != lastModeIdx)
        {
            if (! wasEnabled) reset();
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

        constexpr float twoPi = juce::MathConstants<float>::twoPi;
        auto* L = buffer.getWritePointer (0);
        auto* R = buffer.getWritePointer (1);
        const int numSamples = buffer.getNumSamples();

        //======================================================================
        // MODO 0: VOCAL DRIFT (Micro-paneo microscopico, cero FM, 0ms, ultra CPU)
        //======================================================================
        if (modeIdx == 0)
        {
            for (int i = 0; i < numSamples; ++i)
            {
                smRateHz += smoothCoeff * (targetRate  - smRateHz);
                smDepth  += smoothCoeff * (targetDepth - smDepth);

                const float inc = twoPi * smRateHz / fs;
                lfoPhase += inc;
                if (lfoPhase >= twoPi) lfoPhase -= twoPi;

                lfoPhase2 += inc * 0.63f;
                if (lfoPhase2 >= twoPi) lfoPhase2 -= twoPi;

                // Desplazamiento sutil alrededor del centro (+/- 2% a +/- 11%)
                const float sway = (0.72f * AnalogDspFast::fastSin (lfoPhase)
                                  + 0.28f * AnalogDspFast::fastSin (lfoPhase2));
                const float pan = sway * (0.11f * smDepth);

                // Ley de potencia constante suave (sin saltos de volumen al pasar por el centro)
                const float gainL = std::sqrt (std::clamp (1.0f - pan, 0.50f, 1.50f));
                const float gainR = std::sqrt (std::clamp (1.0f + pan, 0.50f, 1.50f));

                // Micro-respiracion de distancia (max +/- 2.5%)
                const float breath = 1.0f + AnalogDspFast::fastSin (lfoPhase2) * (0.025f * smDepth);

                L[i] *= gainL * breath;
                R[i] *= gainR * breath;
            }
            return;
        }

        //======================================================================
        // MODO 1: WIDE MICRO-PAN (Micro-paneo + Widener limpio sobre 220 Hz, 0ms)
        // Estereoriza senales mono sin perder foco y abre suavemente senales estereo
        //======================================================================
        if (modeIdx == 1)
        {
            for (int i = 0; i < numSamples; ++i)
            {
                smRateHz += smoothCoeff * (targetRate  - smRateHz);
                smDepth  += smoothCoeff * (targetDepth - smDepth);

                const float inc = twoPi * smRateHz / fs;
                lfoPhase += inc;
                if (lfoPhase >= twoPi) lfoPhase -= twoPi;

                lfoPhase2 += inc * 0.71f;
                if (lfoPhase2 >= twoPi) lfoPhase2 -= twoPi;

                // Proteger graves (<220 Hz) en mono/centro intactos
                float lowL = 0.0f, hiL = 0.0f;
                float lowR = 0.0f, hiR = 0.0f;
                xover220.processSample (0, L[i], lowL, hiL);
                xover220.processSample (1, R[i], lowR, hiR);

                // All-pass decorrelador mono-compatible sobre banda media-alta
                const float apL = wideApCoeffL * hiL + wideApZ1L;
                wideApZ1L = hiL - wideApCoeffL * apL;

                const float apR = wideApCoeffR * hiR + wideApZ1R;
                wideApZ1R = hiR - wideApCoeffR * apR;

                // Genera Side limpio incluso si la entrada es 100% mono
                const float midHi  = 0.5f * (hiL + hiR);
                const float sideIn = 0.5f * (hiL - hiR);
                const float pseudoSide = 0.5f * (apL - apR);

                const float wideAmt = 0.34f * smDepth;
                const float outSide = sideIn * (1.0f + 0.28f * smDepth) + pseudoSide * wideAmt;

                float wHiL = midHi + outSide;
                float wHiR = midHi - outSide;

                // Micro-paneo sutil alrededor del centro (+/- 15% max)
                const float sway = 0.75f * AnalogDspFast::fastSin (lfoPhase)
                                 + 0.25f * AnalogDspFast::fastSin (lfoPhase2);
                const float pan = sway * (0.15f * smDepth);
                const float gainL = std::sqrt (std::clamp (1.0f - pan, 0.45f, 1.55f));
                const float gainR = std::sqrt (std::clamp (1.0f + pan, 0.45f, 1.55f));

                wHiL *= gainL;
                wHiR *= gainR;

                // Recombinacion plana LR2: low - high
                L[i] = lowL - wHiL;
                R[i] = lowR - wHiR;
            }
            return;
        }

        //======================================================================
        // MODO 2: ORBIT AM+FM (Creativo clasico con graves alineados en fase)
        //======================================================================
        const float baseDelaySamps = 0.0025f * fs;
        const float maxFmSamps     = 1.45f * std::clamp (fmScale, 0.25f, 1.0f) * 0.001f * fs;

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

            lowDelayBufL[writePos] = lowL;
            lowDelayBufR[writePos] = lowR;
            delayBufL[writePos]    = hiL;
            delayBufR[writePos]    = hiR;

            const float alignedLowL = readFrac (lowDelayBufL, baseDelaySamps);
            const float alignedLowR = readFrac (lowDelayBufR, baseDelaySamps);

            const float fmOffsetL = sin1 * maxFmSamps * smDepth;
            const float fmOffsetR = -sin2 * maxFmSamps * smDepth;

            float modHiL = readFrac (delayBufL, baseDelaySamps + fmOffsetL);
            float modHiR = readFrac (delayBufR, baseDelaySamps + fmOffsetR);

            const float amGainL = 1.0f + sin2 * (0.20f * smDepth);
            const float amGainR = 1.0f - sin2 * (0.16f * smDepth);
            modHiL *= amGainL;
            modHiR *= amGainR;

            const float rotAmt = sin1 * (0.38f * smDepth);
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
