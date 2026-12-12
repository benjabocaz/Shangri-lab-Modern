#pragma once
#include <juce_dsp/juce_dsp.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include "ModernModules.h"
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <memory>
#include <atomic>

//==============================================================================
// Groove / Pulse Engine v2.4 (BPM-Locked via ppqPosition — 0 clics, 4 curvas!)
// 0: Pump 1/4 (Sidechain) | 1: Pulse 1/8 | 2: Gate 1/16 | 3: Reverse Swell 1/2
//==============================================================================
namespace GroovePulseMath
{
    inline float computeGain (int patternIdx, float depth, double beatPos) noexcept
    {
        const float d = std::clamp (depth, 0.0f, 1.0f);
        if (d <= 0.001f) return 1.0f;

        const double safeBeat = beatPos >= 0.0 ? beatPos : 0.0;
        float env = 1.0f;

        if (patternIdx == 0) // Pump 1/4 (Sidechain)
        {
            const float u = static_cast<float> (safeBeat - std::floor (safeBeat));
            if (u < 0.05f)
            {
                const float r = u * 20.0f;
                const float fade = 0.5f + 0.5f * std::cos (r * juce::MathConstants<float>::pi);
                env = 0.14f + 0.86f * fade;
            }
            else
            {
                const float t = (u - 0.05f) / 0.95f;
                env = 0.14f + 0.86f * (1.0f - std::exp (-t * 4.4f)) / (1.0f - std::exp (-4.4f));
            }
        }
        else if (patternIdx == 1) // Pulse 1/8 (Modern)
        {
            const double p8 = safeBeat * 2.0;
            const float u = static_cast<float> (p8 - std::floor (p8));
            env = 0.16f + 0.84f * (0.5f - 0.5f * std::cos (u * juce::MathConstants<float>::twoPi));
        }
        else if (patternIdx == 2) // Gate 1/16 (Chop — bordes coseno sin clics)
        {
            const double p16 = safeBeat * 4.0;
            const float u = static_cast<float> (p16 - std::floor (p16));
            if (u < 0.06f)
                env = 0.10f + 0.90f * (0.5f - 0.5f * std::cos ((u / 0.06f) * juce::MathConstants<float>::pi));
            else if (u < 0.50f)
                env = 1.0f;
            else if (u < 0.56f)
                env = 0.10f + 0.90f * (0.5f + 0.5f * std::cos (((u - 0.50f) / 0.06f) * juce::MathConstants<float>::pi));
            else
                env = 0.10f;
        }
        else // 3: Reverse Swell 1/2
        {
            const double p2 = safeBeat * 0.5;
            const float u = static_cast<float> (p2 - std::floor (p2));
            if (u < 0.93f)
            {
                const float t = u / 0.93f;
                env = 0.12f + 0.88f * (t * t);
            }
            else
            {
                const float r = (u - 0.93f) / 0.07f;
                env = 0.12f + 0.88f * (0.5f + 0.5f * std::cos (r * juce::MathConstants<float>::pi));
            }
        }

        return 1.0f - d * (1.0f - env);
    }
}

//==============================================================================
// Filtro All-Pass de 1er Orden (Decorrelacion de fase transparente)
//==============================================================================
class FirstOrderAllPass
{
public:
    void prepare (double sampleRate, float freqHz)
    {
        const double sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float f = std::clamp (freqHz, 40.0f, static_cast<float> (sr * 0.42));
        const float t = std::tan (juce::MathConstants<float>::pi * f / static_cast<float> (sr));
        coeff = (t - 1.0f) / (t + 1.0f);
        reset();
    }

    void reset() { z1 = 0.0f; }

    inline float processSample (float x) noexcept
    {
        const float y = coeff * x + z1;
        z1 = x - coeff * y;
        return y;
    }

private:
    float coeff = 0.0f;
    float z1 = 0.0f;
};

//==============================================================================
// Difusor All-Pass Estereo Contiguo + Procesamiento por Bloques + Limpieza Progresiva
//==============================================================================
template <int NumStages>
class StereoAllPassDiffuserN
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        static constexpr std::array<float, 4> delayMsL { 4.7f, 7.9f, 12.3f, 18.1f };
        static constexpr std::array<float, 4> delayMsR { 5.3f, 8.7f, 13.7f, 19.9f };

        size_t total = 0;
        for (size_t s = 0; s < static_cast<size_t> (NumStages); ++s)
        {
            lenL[s] = std::max<size_t> (16, static_cast<size_t> (delayMsL[s] * 0.001f * static_cast<float> (sr)));
            lenR[s] = std::max<size_t> (16, static_cast<size_t> (delayMsR[s] * 0.001f * static_cast<float> (sr)));
            offL[s] = total; total += lenL[s];
            offR[s] = total; total += lenR[s];
        }
        storage.assign (total, 0.0f);
        posL.fill (0);
        posR.fill (0);
        clearCursor = storage.size();
    }

    void reset()
    {
        std::fill (storage.begin(), storage.end(), 0.0f);
        posL.fill (0);
        posR.fill (0);
        clearCursor = storage.size();
    }

    void beginProgressiveClear() noexcept
    {
        posL.fill (0);
        posR.fill (0);
        clearCursor = 0;
    }

    void stepProgressiveClear (size_t maxFloats) noexcept
    {
        if (clearCursor >= storage.size()) return;
        const size_t count = std::min (maxFloats, storage.size() - clearCursor);
        std::memset (storage.data() + clearCursor, 0, count * sizeof (float));
        clearCursor += count;
    }

    void ensureCleared() noexcept
    {
        if (clearCursor < storage.size())
        {
            std::memset (storage.data() + clearCursor, 0, (storage.size() - clearCursor) * sizeof (float));
            clearCursor = storage.size();
        }
    }

    inline void processStereo (float& l, float& r, float diffusion) noexcept
    {
        const float g = std::clamp (diffusion, 0.0f, 0.68f);
        if (g < 0.005f) return;

        float* base = storage.data();
        for (size_t s = 0; s < static_cast<size_t> (NumStages); ++s)
        {
            float* bL = base + offL[s];
            const size_t pL = posL[s];
            const float dL = bL[pL];
            const float vL = l - g * dL;
            bL[pL] = vL;
            l = dL + g * vL;
            posL[s] = (pL + 1 < lenL[s]) ? (pL + 1) : 0;

            float* bR = base + offR[s];
            const size_t pR = posR[s];
            const float dR = bR[pR];
            const float vR = r - g * dR;
            bR[pR] = vR;
            r = dR + g * vR;
            posR[s] = (pR + 1 < lenR[s]) ? (pR + 1) : 0;
        }
    }

    inline void processStereoBlock (float* L, float* R, int numSamples, float diffusion) noexcept
    {
        const float g = std::clamp (diffusion, 0.0f, 0.68f);
        if (g < 0.005f || numSamples <= 0) return;

        float* base = storage.data();
        for (size_t s = 0; s < static_cast<size_t> (NumStages); ++s)
        {
            float* bL = base + offL[s];
            const size_t lLen = lenL[s];
            size_t pL = posL[s];
            for (int i = 0; i < numSamples; ++i)
            {
                const float x  = L[i];
                const float dL = bL[pL];
                const float vL = x - g * dL;
                bL[pL] = vL;
                L[i] = dL + g * vL;
                if (++pL >= lLen) pL = 0;
            }
            posL[s] = pL;

            float* bR = base + offR[s];
            const size_t rLen = lenR[s];
            size_t pR = posR[s];
            for (int i = 0; i < numSamples; ++i)
            {
                const float x  = R[i];
                const float dR = bR[pR];
                const float vR = x - g * dR;
                bR[pR] = vR;
                R[i] = dR + g * vR;
                if (++pR >= rLen) pR = 0;
            }
            posR[s] = pR;
        }
    }

private:
    double sr = 44100.0;
    std::vector<float> storage;
    std::array<size_t, NumStages> offL {}, offR {}, lenL {}, lenR {}, posL {}, posR {};
    size_t clearCursor = 0;
};

//==============================================================================
// Pre-Delay Estereo Ajustado al Milimetro (128 KB @ 48 kHz)
//==============================================================================
class TightStereoDelay
{
public:
    void prepare (double sampleRate, float maxDelayMs = 240.0f)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const size_t needed = std::max<size_t> (64, static_cast<size_t> (sr * static_cast<double> (maxDelayMs) * 0.001) + 16);
        bufSize = 1;
        while (bufSize < needed) bufSize <<= 1;
        mask = bufSize - 1;
        storage.assign (bufSize * 2, 0.0f);
        writePos = 0;
        clearCursor = storage.size();
    }

    void reset()
    {
        std::fill (storage.begin(), storage.end(), 0.0f);
        writePos = 0;
        clearCursor = storage.size();
    }

    void beginProgressiveClear() noexcept
    {
        writePos = 0;
        clearCursor = 0;
    }

    void stepProgressiveClear (size_t maxFloats) noexcept
    {
        if (clearCursor >= storage.size()) return;
        const size_t count = std::min (maxFloats, storage.size() - clearCursor);
        std::memset (storage.data() + clearCursor, 0, count * sizeof (float));
        clearCursor += count;
    }

    void ensureCleared() noexcept
    {
        if (clearCursor < storage.size())
        {
            std::memset (storage.data() + clearCursor, 0, (storage.size() - clearCursor) * sizeof (float));
            clearCursor = storage.size();
        }
    }

    float getMaxDelaySamples() const noexcept
    {
        return static_cast<float> (bufSize > 8 ? (bufSize - 8) : 1);
    }

    void processBlock (float* L, float* R, int numSamples,
                       float targetDelaySamples, float& smDelaySamples,
                       float smoothCoeff, bool preMoving) noexcept
    {
        float* bufL = storage.data();
        float* bufR = bufL + bufSize;
        const size_t lMask = mask;
        const float maxD = getMaxDelaySamples();
        size_t wp = writePos;

        if (! preMoving)
        {
            const float d = std::clamp (smDelaySamples, 0.0f, maxD);
            const auto dInt = static_cast<size_t> (d);
            const float frac = d - static_cast<float> (dInt);
            const float oneMinusFrac = 1.0f - frac;

            for (int i = 0; i < numSamples; ++i)
            {
                bufL[wp] = L[i];
                bufR[wp] = R[i];
                const size_t idx0 = (wp - dInt) & lMask;
                const size_t idx1 = (idx0 - 1) & lMask;
                L[i] = bufL[idx0] * oneMinusFrac + bufL[idx1] * frac;
                R[i] = bufR[idx0] * oneMinusFrac + bufR[idx1] * frac;
                wp = (wp + 1) & lMask;
            }
        }
        else
        {
            float smD = smDelaySamples;
            for (int i = 0; i < numSamples; ++i)
            {
                smD += smoothCoeff * (targetDelaySamples - smD);
                const float d = std::clamp (smD, 0.0f, maxD);
                const auto dInt = static_cast<size_t> (d);
                const float frac = d - static_cast<float> (dInt);
                const float oneMinusFrac = 1.0f - frac;

                bufL[wp] = L[i];
                bufR[wp] = R[i];
                const size_t idx0 = (wp - dInt) & lMask;
                const size_t idx1 = (idx0 - 1) & lMask;
                L[i] = bufL[idx0] * oneMinusFrac + bufL[idx1] * frac;
                R[i] = bufR[idx0] * oneMinusFrac + bufR[idx1] * frac;
                wp = (wp + 1) & lMask;
            }
            smDelaySamples = smD;
        }

        writePos = wp;
    }

private:
    double sr = 44100.0;
    size_t bufSize = 16384, mask = 16383, writePos = 0;
    std::vector<float> storage;
    size_t clearCursor = 0;
};

//==============================================================================
// Supresor Dinamico Liviano de 2 Bandas (Bloques en registros CPU)
//==============================================================================
class ModernTwoBandDeHarsh
{
public:
    void prepare (double sampleRate)
    {
        const double sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        mudBp.prepare (sr);   mudBp.setBandPass   (285.0f,  1.20f);
        harshBp.prepare (sr); harshBp.setBandPass (3600.0f, 1.30f);
        sibBp.prepare (sr);   sibBp.setBandPass   (6800.0f, 1.35f);

        atkCoeff    = 1.0f - std::exp (-1.0f / (0.0038f * fs));
        relCoeff    = 1.0f - std::exp (-1.0f / (0.0520f * fs));
        sibAtkCoeff = 1.0f - std::exp (-1.0f / (0.0018f * fs));
        sibRelCoeff = 1.0f - std::exp (-1.0f / (0.0360f * fs));
        reset();
    }

    void reset()
    {
        mudBp.reset(); harshBp.reset(); sibBp.reset();
        refEnv = 0.0f;
        mudEnv.fill (0.0f);
        harshEnv.fill (0.0f);
        sibEnv.fill (0.0f);
    }

    inline void processStereoBlock (float* wetL, float* wetR, const float* dryRefBuf, int numSamples) noexcept
    {
        const float lAtk = atkCoeff, lRel = relCoeff;
        const float lSAtk = sibAtkCoeff, lSRel = sibRelCoeff;
        float lRef  = refEnv;
        float lMud0 = mudEnv[0],   lMud1 = mudEnv[1];
        float lHar0 = harshEnv[0], lHar1 = harshEnv[1];
        float lSib0 = sibEnv[0],   lSib1 = sibEnv[1];

        for (int i = 0; i < numSamples; ++i)
        {
            const float dryRefLevel = dryRefBuf[i];
            lRef += ((dryRefLevel > lRef) ? lAtk : lRel) * (dryRefLevel - lRef);

            const float activeGate  = std::clamp (lRef * 24.0f, 0.0f, 1.0f);
            const float invRefNorm  = 1.0f / (lRef + 0.032f);
            const float mudThresh   = 0.0045f + lRef * 0.21f;
            const float harshThresh = 0.0038f + lRef * 0.17f;
            const float sibThresh   = 0.0030f + lRef * 0.125f;

            float wL = wetL[i];
            const float mudL = mudBp.processSample (0, wL);
            const float absMudL = std::abs (mudL);
            lMud0 += ((absMudL > lMud0) ? lAtk : lRel) * (absMudL - lMud0);
            wL -= mudL * std::clamp (std::max (0.0f, lMud0 - mudThresh) * invRefNorm * 1.85f * activeGate, 0.0f, 0.36f);

            const float harL = harshBp.processSample (0, wL);
            const float absHarL = std::abs (harL);
            lHar0 += ((absHarL > lHar0) ? lAtk : lRel) * (absHarL - lHar0);
            wL -= harL * std::clamp (std::max (0.0f, lHar0 - harshThresh) * invRefNorm * 1.80f * activeGate, 0.0f, 0.30f);

            const float sibL = sibBp.processSample (0, wL);
            const float absSibL = std::abs (sibL);
            lSib0 += ((absSibL > lSib0) ? lSAtk : lSRel) * (absSibL - lSib0);
            wL -= sibL * std::clamp (std::max (0.0f, lSib0 - sibThresh) * invRefNorm * 2.20f * activeGate, 0.0f, 0.42f);
            wetL[i] = wL;

            float wR = wetR[i];
            const float mudR = mudBp.processSample (1, wR);
            const float absMudR = std::abs (mudR);
            lMud1 += ((absMudR > lMud1) ? lAtk : lRel) * (absMudR - lMud1);
            wR -= mudR * std::clamp (std::max (0.0f, lMud1 - mudThresh) * invRefNorm * 1.85f * activeGate, 0.0f, 0.36f);

            const float harR = harshBp.processSample (1, wR);
            const float absHarR = std::abs (harR);
            lHar1 += ((absHarR > lHar1) ? lAtk : lRel) * (absHarR - lHar1);
            wR -= harR * std::clamp (std::max (0.0f, lHar1 - harshThresh) * invRefNorm * 1.80f * activeGate, 0.0f, 0.30f);

            const float sibR = sibBp.processSample (1, wR);
            const float absSibR = std::abs (sibR);
            lSib1 += ((absSibR > lSib1) ? lSAtk : lSRel) * (absSibR - lSib1);
            wR -= sibR * std::clamp (std::max (0.0f, lSib1 - sibThresh) * invRefNorm * 2.20f * activeGate, 0.0f, 0.42f);
            wetR[i] = wR;
        }

        refEnv = lRef;
        mudEnv[0] = lMud0; mudEnv[1] = lMud1;
        harshEnv[0] = lHar0; harshEnv[1] = lHar1;
        sibEnv[0] = lSib0; sibEnv[1] = lSib1;
    }

private:
    StereoBiquad mudBp, harshBp, sibBp;
    float atkCoeff = 0.005f, relCoeff = 0.0004f;
    float sibAtkCoeff = 0.012f, sibRelCoeff = 0.0006f;
    float refEnv = 0.0f;
    std::array<float, 2> mudEnv {}, harshEnv {}, sibEnv {};
};

//==============================================================================
// Mic2DimensionStage v2.3 (Dimension D nivel Roland SDD-320 — Firme en MONO!)
// - LFO triangular lento (~0.27 Hz): velocidad constante sin vibrato audible
// - Matriz BBD 4-tap en cuadratura Side-first: ancho sedoso y 0 comb en MONO
// - Voicing BBD real: HPF 165 Hz + LPF sedoso 8.8 kHz + brillo 4.5 kHz + companding
// - Curva FX/WIDE inteligente: 1.00..1.50 despeja progresivamente el Mid central!
//==============================================================================
class Mic2DimensionStage
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        const size_t needed = std::max<size_t> (256, static_cast<size_t> (sr * 0.032) + 16);
        bufSize = 1;
        while (bufSize < needed) bufSize <<= 1;
        mask = bufSize - 1;

        storage.assign (bufSize * 2, 0.0f);

        hpf.prepare (sr);       hpf.setHighPass (165.0f, 0.7071f);
        lpf.prepare (sr);       lpf.setLowPass  (8800.0f, 0.72f);
        bbdSheen.prepare (sr);  bbdSheen.setPeak (4500.0f, 0.90f, 0.85f);

        smoothCoeff = 1.0f - std::exp (-1.0f / (0.025f * fs));
        lfoInc      = 0.27f / fs; // 0.27 Hz triangular lento (sin efecto vibrato)
        // Retardos base estrictamente simetricos L == R (estilo Roland SDD-320 -> 0 sesgo Haas a la izquierda!)
        baseD1      = 0.0058f * fs;
        baseD2      = 0.0058f * fs;
        baseD3      = 0.0090f * fs;
        baseD4      = 0.0090f * fs;

        reset();
    }

    void reset()
    {
        std::fill (storage.begin(), storage.end(), 0.0f);
        writePos = 0;
        hpf.reset(); lpf.reset(); bbdSheen.reset();
        lfoPhase = 0.0f;
        smDepthY = 0.42f;
        smWidthX = 0.0f;
        smInit = false;
    }

    inline void processStereo (float inL, float inR, float mic2X, float mic2Y, float fxWidth,
                               bool phaseSafe, float& outL, float& outR) noexcept
    {
        const float fs = static_cast<float> (sr);
        const float targetY = std::clamp (mic2Y, 0.0f, 1.0f);
        const float targetX = std::clamp (std::abs (mic2X), 0.0f, 1.0f);

        if (! smInit)
        {
            smDepthY = targetY;
            smWidthX = targetX;
            smInit = true;
        }
        smDepthY += smoothCoeff * (targetY - smDepthY);
        smWidthX += smoothCoeff * (targetX - smWidthX);

        lfoPhase += lfoInc;
        if (lfoPhase >= 1.0f) lfoPhase -= 1.0f;

        // Onda triangular con vertices redondeados (sin esquinas filosas -> 0 micro-quiebres al subir FX/WIDE!)
        auto smoothTri = [] (float ph) noexcept -> float
        {
            const float p = ph - std::floor (ph);
            const float tri = (p < 0.5f) ? (-1.0f + 4.0f * p) : (3.0f - 4.0f * p);
            const float sinApprox = AnalogDspFast::fastSin (p * juce::MathConstants<float>::twoPi);
            return 0.78f * tri - 0.22f * sinApprox;
        };
        const float modA = smoothTri (lfoPhase);
        const float modB = smoothTri (lfoPhase + 0.25f);

        // Excursion contenida tipo SDD-320 (0.35 ms .. 1.35 ms) + offset sutil si PHASE SAFE OFF
        const float modDepthSamps = juce::jmap (smDepthY, 0.0f, 1.0f, 0.00035f, 0.00135f) * fs;
        const float freeOffset    = phaseSafe ? 0.0f : (juce::jmap (smDepthY, 0.0f, 1.0f, 0.0012f, 0.0042f) * fs);

        // Voicing BBD limpio y sedoso (0 saturacion parasita!)
        const float fL = bbdSheen.processSample (0, lpf.processSample (0, hpf.processSample (0, inL)));
        const float fR = bbdSheen.processSample (1, lpf.processSample (1, hpf.processSample (1, inR)));

        float* bufL = storage.data();
        float* bufR = bufL + bufSize;
        bufL[writePos] = fL;
        bufR[writePos] = fR;

        // 4 taps BBD Hermite cubicos en cuadratura
        const float tL1 = readHermite (bufL, baseD1 + freeOffset + modA * modDepthSamps);
        const float tL2 = readHermite (bufL, baseD3 + freeOffset - modB * modDepthSamps * 0.85f);
        const float tR1 = readHermite (bufR, baseD2 + freeOffset - modA * modDepthSamps);
        const float tR2 = readHermite (bufR, baseD4 + freeOffset + modB * modDepthSamps * 0.85f);

        // Matriz Side-first estilo Roland Dimension D (SDD-320):
        // En PHASE SAFE ON mantiene el centro limpio (0 comb-filtering en MONO sobre 1:CLOSE);
        // en PHASE SAFE OFF suma un leve cuerpo vintage de chorus clasico.
        const float crossW = phaseSafe ? 0.50f : 0.40f;
        const float dimL = 0.56f * tL1 - crossW * tR2 + 0.28f * tL2 - (crossW * 0.48f) * tR1;
        const float dimR = 0.56f * tR1 - crossW * tL2 + 0.28f * tR2 - (crossW * 0.48f) * tL1;

        const float wClamped = std::clamp (fxWidth, 0.0f, 1.5f);
        // Curva sedosa FX / WIDE: preserva cuerpo coherente (el ensanche extremo 1.00..1.50 corre via PolyverseWiderStage!)
        const float baseMidScale = phaseSafe ? 0.68f : 0.92f;
        const float midCarve = (wClamped > 1.0f)
            ? juce::jmap (wClamped, 1.0f, 1.5f, baseMidScale, baseMidScale * 0.72f)
            : juce::jmap (wClamped, 0.0f, 1.0f, baseMidScale * 1.08f, baseMidScale);
        const float sideSpread = juce::jmap (smWidthX, 0.0f, 1.0f, 0.82f, 1.32f)
                               * juce::jmap (wClamped, 0.0f, 1.5f, 0.60f, 1.16f);

        const float mid  = 0.5f * (dimL + dimR) * midCarve;
        const float side = 0.5f * (dimL - dimR) * sideSpread;

        outL = mid + side;
        outR = mid - side;

        writePos = (writePos + 1) & mask;
    }

private:
    inline float readHermite (const float* buf, float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 2.0f, static_cast<float> (bufSize - 5));
        const auto dInt = static_cast<size_t> (d);
        const float t = d - static_cast<float> (dInt);
        const size_t i0  = (writePos - dInt) & mask;
        const size_t im1 = (i0 + 1) & mask;
        const size_t i1  = (i0 - 1) & mask;
        const size_t i2  = (i1 - 1) & mask;
        const float ym1 = buf[im1], y0 = buf[i0], y1 = buf[i1], y2 = buf[i2];
        const float c1 = 0.5f * (y1 - ym1);
        const float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
        const float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);
        return ((c3 * t + c2) * t + c1) * t + y0;
    }

    double sr = 44100.0;
    size_t bufSize = 2048, mask = 2047, writePos = 0;
    std::vector<float> storage;
    StereoBiquad hpf, lpf, bbdSheen;
    float smoothCoeff = 0.001f, lfoInc = 0.000006f, lfoPhase = 0.0f;
    float baseD1 = 200.0f, baseD2 = 300.0f, baseD3 = 360.0f, baseD4 = 440.0f;
    float smDepthY = 0.42f, smWidthX = 0.0f;
    bool smInit = false;
};

//==============================================================================
// FarDualMicroShift v2.7 (Estilo Eventide H3000 / Soundtoys MicroShift Real!)
// - Arquitectura Single-Tap-Active: 99% del tiempo corre 1 solo puntero Hermite
//   por lado -> CERO auto-comb-filtering y CERO granulacion metalica!
// - Splice Phase-Locked por correlacion (~1 vez cada 3-5 s, ~0.002% CPU):
//   alinea cresta con cresta el puntero entrante y cruza en 18 ms con ventana
//   Hann de amplitud constante (w1 + w2 == 1.000 exacto -> 0 bombeo ni clics!)
// - Retardos base 100% simetricos L == R + emparejamiento RMS en FMT+ / FMT-
//==============================================================================
class FarDualMicroShift
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        const size_t needed = std::max<size_t> (2048, static_cast<size_t> (sr * 0.110) + 64);
        bufSize = 1;
        while (bufSize < needed) bufSize <<= 1;
        mask = bufSize - 1;

        storage.assign (bufSize * 2, 0.0f);

        inHpf.prepare (sr); inHpf.setHighPass (190.0f, 0.7071f);
        inLpf.prepare (sr); inLpf.setLowPass  (12000.0f, 0.7071f);
        sibBp.prepare (sr); sibBp.setBandPass (6800.0f, 1.40f);

        for (size_t i = 0; i < 3; ++i)
        {
            fmtUp[i].prepare (sr);
            fmtDn[i].prepare (sr);
        }

        smoothCoeff = 1.0f - std::exp (-1.0f / (0.025f * fs));
        sibAtkCoeff = 1.0f - std::exp (-1.0f / (0.0015f * fs));
        sibRelCoeff = 1.0f - std::exp (-1.0f / (0.0320f * fs));
        xfadeInc    = 1.0f / std::max (64.0f, 0.018f * fs); // Crossfade Hann sedoso de 18 ms
        driftInc3   = juce::MathConstants<float>::twoPi * 0.14f / fs;
        driftInc4   = juce::MathConstants<float>::twoPi * 0.19f / fs;

        lastSourceIdx = -1;
        lastFmtAmt    = -1.0f;
        reset();
    }

    void reset()
    {
        std::fill (storage.begin(), storage.end(), 0.0f);
        writePos = 0;
        inHpf.reset();
        inLpf.reset();
        sibBp.reset();
        for (size_t i = 0; i < 3; ++i)
        {
            fmtUp[i].reset();
            fmtDn[i].reset();
        }
        sibEnv.fill (0.0f);
        sibRef = 0.0f;
        driftPh3 = 0.0f;
        driftPh4 = 1.9f;
        smX3 = 0.52f; smY3 = 0.45f;
        smX4 = 0.52f; smY4 = 0.45f;
        smInit = false;
        v3.reset();
        v4.reset();
        lastFmtAmt = -1.0f;
    }

    void setSourceFocus (int sourceIdx) noexcept
    {
        const int s = std::clamp (sourceIdx, 0, 9);
        if (s == lastSourceIdx) return;
        lastSourceIdx = s;

        float cutHz = 195.0f;
        switch (s)
        {
            case 0: cutHz = 215.0f; break;
            case 1: cutHz = 175.0f; break;
            case 2: cutHz = 165.0f; break;
            case 3: cutHz = 170.0f; break;
            case 4:
            case 5: cutHz = 180.0f; break;
            case 6: cutHz = 320.0f; break;
            case 7: cutHz = 170.0f; break;
            case 8: cutHz = 180.0f; break;
            case 9: cutHz = 190.0f; break;
        }
        inHpf.setHighPass (cutHz, 0.7071f);
    }

    void updateFormantFilters (bool formantActive, float avgAbsX) noexcept
    {
        if (! formantActive)
        {
            if (lastFmtAmt >= 0.0f)
            {
                for (size_t i = 0; i < 3; ++i) { fmtUp[i].setBypass(); fmtDn[i].setBypass(); }
                lastFmtAmt = -1.0f;
            }
            return;
        }

        const float amt = juce::jmap (std::clamp (avgAbsX, 0.0f, 1.0f), 0.0f, 1.0f, 0.48f, 1.00f);
        if (std::abs (amt - lastFmtAmt) < 0.015f)
            return;

        lastFmtAmt = amt;
        fmtUp[0].setBell ( 580.0f, -1.7f * amt, 1.10f);
        fmtUp[1].setBell (1650.0f,  1.9f * amt, 1.15f);
        fmtUp[2].setBell (3250.0f,  2.6f * amt, 1.10f);

        fmtDn[0].setBell ( 580.0f,  1.7f * amt, 1.10f);
        fmtDn[1].setBell (1650.0f, -1.9f * amt, 1.15f);
        fmtDn[2].setBell (3250.0f, -2.6f * amt, 1.10f);
    }

    inline void pushInput (float inL, float inR) noexcept
    {
        float fL = inLpf.processSample (0, inHpf.processSample (0, inL));
        float fR = inLpf.processSample (1, inHpf.processSample (1, inR));

        const float absRef = 0.5f * (std::abs (fL) + std::abs (fR));
        sibRef += ((absRef > sibRef) ? sibAtkCoeff : sibRelCoeff) * (absRef - sibRef);
        const float sibTh = 0.003f + sibRef * 0.14f;
        const float invSr = 1.0f / (sibRef + 0.025f);

        const float sbL = sibBp.processSample (0, fL);
        sibEnv[0] += ((std::abs (sbL) > sibEnv[0]) ? sibAtkCoeff : sibRelCoeff) * (std::abs (sbL) - sibEnv[0]);
        fL -= sbL * std::clamp (std::max (0.0f, sibEnv[0] - sibTh) * invSr * 2.25f, 0.0f, 0.55f);

        const float sbR = sibBp.processSample (1, fR);
        sibEnv[1] += ((std::abs (sbR) > sibEnv[1]) ? sibAtkCoeff : sibRelCoeff) * (std::abs (sbR) - sibEnv[1]);
        fR -= sbR * std::clamp (std::max (0.0f, sibEnv[1] - sibTh) * invSr * 2.25f, 0.0f, 0.55f);

        float* ring3 = storage.data();
        float* ring4 = ring3 + bufSize;
        ring3[writePos] = 0.80f * fL + 0.20f * fR;
        ring4[writePos] = 0.20f * fL + 0.80f * fR;
    }

    inline void processStands (float mic3X, float mic3Y, bool active3, float& out3,
                               float mic4X, float mic4Y, bool active4, float& out4,
                               bool phaseSafe, int farMode) noexcept
    {
        const float fs = static_cast<float> (sr);
        const float tx3 = std::clamp (std::abs (mic3X), 0.0f, 1.0f);
        const float ty3 = std::clamp (mic3Y, 0.0f, 1.0f);
        const float tx4 = std::clamp (std::abs (mic4X), 0.0f, 1.0f);
        const float ty4 = std::clamp (mic4Y, 0.0f, 1.0f);

        if (! smInit)
        {
            smX3 = tx3; smY3 = ty3;
            smX4 = tx4; smY4 = ty4;
            smInit = true;
        }
        smX3 += smoothCoeff * (tx3 - smX3);
        smY3 += smoothCoeff * (ty3 - smY3);
        smX4 += smoothCoeff * (tx4 - smX4);
        smY4 += smoothCoeff * (ty4 - smY4);

        constexpr float twoPi = juce::MathConstants<float>::twoPi;
        driftPh3 += driftInc3; if (driftPh3 >= twoPi) driftPh3 -= twoPi;
        driftPh4 += driftInc4; if (driftPh4 >= twoPi) driftPh4 -= twoPi;

        const float* ring3 = storage.data();
        const float* ring4 = ring3 + bufSize;

        // Retardo base pegado tipo Soundtoys MicroShift (4..18 ms Phase Safe / 3..24 ms Free) + 18 ms de recorrido de grano
        const float minBaseMs = phaseSafe ? 0.0040f : 0.0030f;
        const float maxBaseMs = phaseSafe ? 0.0160f : 0.0220f;
        const float sweepSamps = 0.018f * fs;
        const bool isFormant  = (farMode == 2 || farMode == 3);
        const bool isInvert   = (farMode == 3);
        const float pitchSign = isInvert ? -1.0f : 1.0f;

        if (active3)
        {
            const float drift3 = AnalogDspFast::fastSin (driftPh3) * 0.22f;
            const float cents3 = juce::jmap (smX3, 0.0f, 1.0f, 3.0f, 11.5f) + drift3;
            const float ratio3 = AnalogDspFast::fastExp2 ((pitchSign * cents3) / 1200.0f);
            const float baseD3 = juce::jmap (smY3, 0.0f, 1.0f, minBaseMs, maxBaseMs) * fs;

            float s3 = processVoicePhaseLocked (v3, ring3, baseD3, sweepSamps, ratio3, fs);
            if (isFormant)
            {
                auto& bank = isInvert ? fmtDn : fmtUp;
                const float rmsMatch = isInvert ? 1.06f : 0.94f;
                s3 = bank[2].processSample (0, bank[1].processSample (0, bank[0].processSample (0, s3))) * rmsMatch;
            }
            out3 = s3;
        }
        else
        {
            out3 = 0.0f;
        }

        if (active4)
        {
            const float drift4 = AnalogDspFast::fastSin (driftPh4) * 0.22f;
            const float cents4 = juce::jmap (smX4, 0.0f, 1.0f, 3.0f, 11.5f) + drift4;
            const float ratio4 = AnalogDspFast::fastExp2 ((-pitchSign * cents4) / 1200.0f);
            const float baseD4 = juce::jmap (smY4, 0.0f, 1.0f, minBaseMs, maxBaseMs) * fs;

            float s4 = processVoicePhaseLocked (v4, ring4, baseD4, sweepSamps, ratio4, fs);
            if (isFormant)
            {
                auto& bank = isInvert ? fmtUp : fmtDn;
                const float rmsMatch = isInvert ? 0.94f : 1.06f;
                s4 = bank[2].processSample (1, bank[1].processSample (1, bank[0].processSample (1, s4))) * rmsMatch;
            }
            out4 = s4;
        }
        else
        {
            out4 = 0.0f;
        }

        writePos = (writePos + 1) & mask;
    }

private:
    struct SpliceVoice
    {
        float dActive = 0.0f;
        float dNext   = 0.0f;
        float xfade   = 0.0f;
        bool  xfading = false;
        bool  init    = false;

        void reset() noexcept { dActive = dNext = xfade = 0.0f; xfading = false; init = false; }
    };

    // Busqueda de empalme sincronizada por fase (solo corre ~1 vez cada 3-5 segundos!)
    inline float findPhaseLockedDelay (const float* buf, float refDelay, float targetCenter, float fs) const noexcept
    {
        const float maxD = static_cast<float> (bufSize - 24);
        const float searchHalf = 0.0045f * fs; // +/- 4.5 ms cubre un ciclo completo hasta ~110 Hz
        const int halfSamps = std::max (8, static_cast<int> (searchHalf));

        // Huella local de 8 muestras alrededor del puntero saliente (stride 2 -> captura forma y pendiente!)
        float refPat[8];
        const size_t refBase = (writePos - static_cast<size_t> (std::clamp (refDelay, 4.0f, maxD))) & mask;
        for (int k = 0; k < 8; ++k)
            refPat[k] = buf[(refBase - static_cast<size_t> (k * 2)) & mask];

        float bestDelay = std::clamp (targetCenter, 4.0f, maxD);
        float bestErr   = 1.0e30f;

        for (int off = -halfSamps; off <= halfSamps; off += 2)
        {
            const float candD = std::clamp (targetCenter + static_cast<float> (off), 4.0f, maxD);
            const size_t cBase = (writePos - static_cast<size_t> (candD)) & mask;
            float err = 0.0f;
            for (int k = 0; k < 8; ++k)
            {
                const float diff = buf[(cBase - static_cast<size_t> (k * 2)) & mask] - refPat[k];
                err += diff * diff;
            }
            if (err < bestErr)
            {
                bestErr = err;
                bestDelay = candD;
            }
        }
        return bestDelay;
    }

    inline float processVoicePhaseLocked (SpliceVoice& v, const float* buf,
                                          float baseD, float sweepSamps, float ratio, float fs) const noexcept
    {
        const float maxD = static_cast<float> (bufSize - 10);
        const float rate = 1.0f - ratio; // <0 en pitch UP (retardo baja), >0 en pitch DOWN (retardo sube)
        const float loD  = std::clamp (baseD + 0.0020f * fs, 4.0f, maxD - sweepSamps - 4.0f);
        const float hiD  = std::clamp (loD + sweepSamps, loD + 32.0f, maxD - 4.0f);

        if (! v.init)
        {
            v.dActive = (rate < 0.0f) ? hiD : loD;
            v.dNext   = v.dActive;
            v.xfading = false;
            v.xfade   = 0.0f;
            v.init    = true;
        }

        // Si el puntero llego al borde de la ventana (o el usuario movio micY rapido), dispara empalme phase-locked!
        if (! v.xfading)
        {
            const bool needSplice = (rate < 0.0f)
                ? (v.dActive <= loD || v.dActive > hiD + 0.006f * fs)
                : (v.dActive >= hiD || v.dActive < loD - 0.006f * fs);

            if (needSplice)
            {
                const float targetReset = (rate < 0.0f) ? hiD : loD;
                v.dNext   = findPhaseLockedDelay (buf, v.dActive, targetReset, fs);
                v.xfade   = 0.0f;
                v.xfading = true;
            }
        }

        v.dActive = std::clamp (v.dActive + rate, 2.0f, maxD);

        if (! v.xfading)
        {
            // 99% del tiempo: 1 solo puntero Hermite limpio -> 0 auto-comb, 0 granulacion, mitad de CPU!
            return readHermite (buf, v.dActive);
        }

        v.dNext = std::clamp (v.dNext + rate, 2.0f, maxD);
        v.xfade += xfadeInc;

        const float u = std::min (1.0f, v.xfade);
        // Ventana Hann de amplitud constante: wAct + wNext == 1.0000 exacto (0 bombeo de +3 dB!)
        const float wNext = 0.5f - 0.5f * std::cos (juce::MathConstants<float>::pi * u);
        const float wAct  = 1.0f - wNext;
        const float out   = readHermite (buf, v.dActive) * wAct + readHermite (buf, v.dNext) * wNext;

        if (v.xfade >= 1.0f)
        {
            v.dActive = v.dNext;
            v.xfading = false;
            v.xfade   = 0.0f;
        }
        return out;
    }

    inline float readHermite (const float* buf, float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 2.0f, static_cast<float> (bufSize - 5));
        const auto dInt = static_cast<size_t> (d);
        const float t = d - static_cast<float> (dInt);
        const size_t i0  = (writePos - dInt) & mask;
        const size_t im1 = (i0 + 1) & mask;
        const size_t i1  = (i0 - 1) & mask;
        const size_t i2  = (i1 - 1) & mask;
        const float ym1 = buf[im1], y0 = buf[i0], y1 = buf[i1], y2 = buf[i2];
        const float c1 = 0.5f * (y1 - ym1);
        const float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
        const float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);
        return ((c3 * t + c2) * t + c1) * t + y0;
    }

    double sr = 44100.0;
    size_t bufSize = 8192, mask = 8191, writePos = 0;
    std::vector<float> storage;
    StereoBiquad inHpf, inLpf, sibBp;
    std::array<TptSvfStereo, 3> fmtUp, fmtDn;
    std::array<float, 2> sibEnv { 0.0f, 0.0f };
    float sibAtkCoeff = 0.012f, sibRelCoeff = 0.0007f, sibRef = 0.0f;

    float smoothCoeff = 0.001f, xfadeInc = 0.0012f;
    float driftPh3 = 0.0f, driftPh4 = 1.9f, driftInc3 = 0.00002f, driftInc4 = 0.00003f;
    float smX3 = 0.52f, smY3 = 0.45f, smX4 = 0.52f, smY4 = 0.45f;
    bool smInit = false;
    SpliceVoice v3, v4;
    int lastSourceIdx = -1;
    float lastFmtAmt = -1.0f;
};

//==============================================================================
// PolyverseWiderStage v2.7 (Ensanche Estereo 100% Mono-Safe estilo Wider 2.0!)
// - Low Bypass LR2 @ 210 Hz (graves 100% intactos y mono)
// - Cascada de 6 All-Pass espaciados en escala ERB + micro-peine complementario
// - Inyeccion estrictamente anti-simetrica (+W en L, -W en R):
//   al sumar a MONO -> (+W) + (-W) == 0.0000 exacto! 0 granulacion, 0 LFO, 0 comb!
// - Corre UNICAMENTE cuando FX / WIDE > 1.00 (0.0% CPU en <= 1.00!)
//==============================================================================
class PolyverseWiderStage
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        lowBypassHpf.prepare (sr);
        lowBypassHpf.setHighPass (210.0f, 0.7071f);
        sideAirLp.prepare (sr);
        sideAirLp.setLowPass (12500.0f, 0.7071f);

        static constexpr std::array<float, 6> erbFreqs { 320.0f, 610.0f, 1120.0f, 2050.0f, 3700.0f, 6600.0f };
        for (size_t i = 0; i < 6; ++i)
            apStages[i].prepare (sr, erbFreqs[i]);

        const size_t needed = std::max<size_t> (256, static_cast<size_t> (sr * 0.006) + 16);
        bufSize = 1;
        while (bufSize < needed) bufSize <<= 1;
        mask = bufSize - 1;
        combBuf.assign (bufSize, 0.0f);
        tap1 = std::max<size_t> (8, static_cast<size_t> (0.0019f * fs));
        tap2 = std::max<size_t> (12, static_cast<size_t> (0.0031f * fs));
        reset();
    }

    void reset()
    {
        lowBypassHpf.reset();
        sideAirLp.reset();
        for (auto& ap : apStages) ap.reset();
        std::fill (combBuf.begin(), combBuf.end(), 0.0f);
        writePos = 0;
    }

    inline void processStereoBlock (float* L, float* R, int numSamples, float widerAmount01) noexcept
    {
        const float amt = std::clamp (widerAmount01, 0.0f, 1.0f);
        if (amt <= 0.001f || numSamples <= 0) return;

        const float sideGain = amt * 0.64f;
        float* cBuf = combBuf.data();
        const size_t lMask = mask;
        size_t wp = writePos;

        for (int i = 0; i < numSamples; ++i)
        {
            const float mid = 0.5f * (L[i] + R[i]);
            float x = lowBypassHpf.processSample (0, mid);

            // Cascada All-Pass de 6 etapas ERB: magnitud plana 0 dB, dispersion de fase rica
            float disp = x;
            for (size_t s = 0; s < 6; ++s)
                disp = apStages[s].processSample (disp);

            // Micro-peine complementario sutil (1.9 ms - 3.1 ms) solo en Side -> profundidad sin hueco
            cBuf[wp] = disp;
            const float c1 = cBuf[(wp - tap1) & lMask];
            const float c2 = cBuf[(wp - tap2) & lMask];
            wp = (wp + 1u) & lMask;

            const float wSide = sideAirLp.processSample (0, disp * 0.78f + (c1 - c2) * 0.28f) * sideGain;
            L[i] += wSide;
            R[i] -= wSide;
        }
        writePos = wp;
    }

private:
    double sr = 44100.0;
    StereoBiquad lowBypassHpf, sideAirLp;
    std::array<FirstOrderAllPass, 6> apStages;
    std::vector<float> combBuf;
    size_t bufSize = 512, mask = 511, writePos = 0, tap1 = 84, tap2 = 137;
};

//==============================================================================
// ModernHadamardFDN v2.3 Vectorizado en SIMD4 (Bloques + MultiTap + Hermite 4-pt)
//==============================================================================
class ModernHadamardFDN
{
public:
    static constexpr int NumLines = 8;

    void prepare (double sampleRate,
                  const std::array<float, NumLines>& maxDelayMsPerLine = { 36.0f, 45.0f, 56.0f, 67.0f, 79.0f, 93.0f, 108.0f, 125.0f })
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        size_t total = 0;
        for (size_t i = 0; i < NumLines; ++i)
        {
            const size_t needed = std::max<size_t> (128, static_cast<size_t> (sr * static_cast<double> (maxDelayMsPerLine[i]) * 0.001) + 48);
            size_t bSize = 1;
            while (bSize < needed) bSize <<= 1;

            lineOffset[i] = total;
            lineSize[i]   = bSize;
            lineMask[i]   = bSize - 1;
            total += bSize;

            lfoInc[i] = juce::MathConstants<float>::twoPi * lfoRates[i] / fs;
        }

        storage.assign (total, 0.0f);
        dcCoeff       = std::exp (-juce::MathConstants<float>::twoPi * 24.0f / fs);
        rwSmoothCoeff = 1.0f - std::exp (-1.0f / (0.28f * fs));
        reset();
    }

    void reset()
    {
        std::fill (storage.begin(), storage.end(), 0.0f);
        resetScalarStates();
        clearCursor = storage.size();
    }

    void beginProgressiveClear() noexcept
    {
        resetScalarStates();
        clearCursor = 0;
    }

    void stepProgressiveClear (size_t maxFloats) noexcept
    {
        if (clearCursor >= storage.size()) return;
        const size_t count = std::min (maxFloats, storage.size() - clearCursor);
        std::memset (storage.data() + clearCursor, 0, count * sizeof (float));
        clearCursor += count;
    }

    void ensureCleared() noexcept
    {
        if (clearCursor < storage.size())
        {
            std::memset (storage.data() + clearCursor, 0, (storage.size() - clearCursor) * sizeof (float));
            clearCursor = storage.size();
        }
    }

    void setProfile (const std::array<float, NumLines>& delayMs, float rt60Seconds,
                     float dampingAmount44k, float modDepthMs, float lowDecayCutHz = 120.0f)
    {
        const float fs = static_cast<float> (sr);
        rt60 = std::clamp (rt60Seconds, 0.20f, 8.0f);

        const float damp44 = std::clamp (dampingAmount44k, 0.05f, 0.88f);
        damp = std::pow (damp44, 44100.0f / fs);
        modDepthSamples = modDepthMs * 0.001f * fs;

        const float cutHz = std::clamp (lowDecayCutHz, 20.0f, 450.0f);
        hpCoeff = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * cutHz / fs);

        for (size_t i = 0; i < NumLines; ++i)
        {
            const float maxAllowed = static_cast<float> (lineSize[i] > 64 ? (lineSize[i] - 48) : 32);
            baseDelaySamples[i] = std::clamp (delayMs[i] * 0.001f * fs, 32.0f, maxAllowed);
            const float delaySec = baseDelaySamples[i] / fs;
            lineGain[i] = std::min (0.990f, std::pow (10.0f, -3.0f * delaySec / rt60));
        }
    }

    inline void processStereo (float inL, float inR, float& outL, float& outR) noexcept
    {
        processBlockImpl<false> (&inL, &inR, &outL, &outR, nullptr, nullptr, nullptr, nullptr, 1);
    }

    inline void processBlock (const float* inLBuf, const float* inRBuf,
                              float* outLBuf, float* outRBuf, int numSamples) noexcept
    {
        processBlockImpl<false> (inLBuf, inRBuf, outLBuf, outRBuf, nullptr, nullptr, nullptr, nullptr, numSamples);
    }

    inline void processBlockMultiTap (const float* inLBuf, const float* inRBuf,
                                      float* mainLBuf, float* mainRBuf,
                                      float* roomLBuf, float* roomRBuf,
                                      float* farLBuf,  float* farRBuf,
                                      int numSamples) noexcept
    {
        processBlockImpl<true> (inLBuf, inRBuf, mainLBuf, mainRBuf, roomLBuf, roomRBuf, farLBuf, farRBuf, numSamples);
    }

private:
    static inline Simd4::Float4 hermite4 (Simd4::Float4 ym1, Simd4::Float4 y0,
                                          Simd4::Float4 y1,  Simd4::Float4 y2,
                                          Simd4::Float4 t) noexcept
    {
        using F4 = Simd4::Float4;
        const F4 half = F4::set1 (0.5f);
        const F4 c1   = F4::mul (half, F4::sub (y1, ym1));
        const F4 c2   = F4::sub (F4::fma (F4::set1 (2.0f), y1, F4::sub (ym1, F4::mul (F4::set1 (2.5f), y0))),
                                 F4::mul (half, y2));
        const F4 c3   = F4::fma (F4::set1 (1.5f), F4::sub (y0, y1),
                                 F4::mul (half, F4::sub (y2, ym1)));
        return F4::fma (F4::fma (F4::fma (c3, t, c2), t, c1), t, y0);
    }

    template <bool MultiTap>
    inline void processBlockImpl (const float* inLBuf, const float* inRBuf,
                                  float* mainLBuf, float* mainRBuf,
                                  float* roomLBuf, float* roomRBuf,
                                  float* farLBuf,  float* farRBuf,
                                  int numSamples) noexcept
    {
        if (numSamples <= 0) return;

        using F4 = Simd4::Float4;
        constexpr float twoPi = juce::MathConstants<float>::twoPi;
        const F4 twoPiV       = F4::set1 (twoPi);
        const F4 dampV        = F4::set1 (damp);
        const F4 oneMinusDamp = F4::set1 (1.0f - damp);
        const F4 hpCoeffV     = F4::set1 (hpCoeff);
        const F4 neg030V      = F4::set1 (-0.30f);
        const F4 dcCoeffV     = F4::set1 (dcCoeff);
        const F4 rwSmV        = F4::set1 (rwSmoothCoeff);
        const F4 sinW         = F4::set1 (modDepthSamples * 0.50f);
        const F4 rwW          = sinW;
        const F4 normV        = F4::set1 (0.35355339059f);

        const F4 inc0   = F4::load (lfoInc.data());
        const F4 inc1   = F4::load (lfoInc.data() + 4);
        const F4 baseD0 = F4::load (baseDelaySamples.data());
        const F4 baseD1 = F4::load (baseDelaySamples.data() + 4);
        const F4 gain0  = F4::load (lineGain.data());
        const F4 gain1  = F4::load (lineGain.data() + 4);

        F4 ph0   = F4::load (lfoPhase.data());
        F4 ph1   = F4::load (lfoPhase.data() + 4);
        F4 rw0   = F4::load (rwState.data());
        F4 rw1   = F4::load (rwState.data() + 4);
        F4 rwt0  = F4::load (rwTarget.data());
        F4 rwt1  = F4::load (rwTarget.data() + 4);
        F4 lp0   = F4::load (lpState.data());
        F4 lp1   = F4::load (lpState.data() + 4);
        F4 hp0   = F4::load (hpState.data());
        F4 hp1   = F4::load (hpState.data() + 4);
        F4 dcI0  = F4::load (dcIn.data());
        F4 dcI1  = F4::load (dcIn.data() + 4);
        F4 dcO0  = F4::load (dcOut.data());
        F4 dcO1  = F4::load (dcOut.data() + 4);

        float* basePtr = storage.data();
        size_t wp = writePos;
        int lRwCd = rwCountdown;
        std::uint32_t lRng = rngState;

        alignas(16) float dArr[NumLines], sm1Arr[NumLines], s0Arr[NumLines], s1Arr[NumLines], s2Arr[NumLines];
        alignas(16) float fracArr[NumLines], wrArr[NumLines], delArr[NumLines];

        for (int n = 0; n < numSamples; ++n)
        {
            if (--lRwCd <= 0)
            {
                lRwCd = 32;
                alignas(16) float tmpTgt[NumLines];
                for (size_t i = 0; i < NumLines; ++i)
                {
                    lRng ^= lRng << 13;
                    lRng ^= lRng >> 17;
                    lRng ^= lRng << 5;
                    tmpTgt[i] = static_cast<float> (static_cast<std::int32_t> (lRng)) * 4.65661287e-10f;
                }
                rwt0 = F4::load (tmpTgt);
                rwt1 = F4::load (tmpTgt + 4);
            }

            ph0 = F4::add (ph0, inc0);
            ph1 = F4::add (ph1, inc1);
            ph0 = F4::selectGe (ph0, twoPiV, F4::sub (ph0, twoPiV), ph0);
            ph1 = F4::selectGe (ph1, twoPiV, F4::sub (ph1, twoPiV), ph1);

            rw0 = F4::fma (rwSmV, F4::sub (rwt0, rw0), rw0);
            rw1 = F4::fma (rwSmV, F4::sub (rwt1, rw1), rw1);

            const F4 mod0 = F4::fma (Simd4::fastSin4 (ph0), sinW, F4::mul (rw0, rwW));
            const F4 mod1 = F4::fma (Simd4::fastSin4 (ph1), sinW, F4::mul (rw1, rwW));
            F4::add (baseD0, mod0).store (dArr);
            F4::add (baseD1, mod1).store (dArr + 4);

            for (size_t i = 0; i < NumLines; ++i)
            {
                const float d = std::max (2.0f, dArr[i]);
                const auto dInt = static_cast<size_t> (d);
                fracArr[i] = d - static_cast<float> (dInt);
                const size_t m = lineMask[i];
                const float* line = basePtr + lineOffset[i];
                const size_t idx0  = (wp - dInt) & m;
                const size_t idxM1 = (idx0 + 1) & m;
                const size_t idx1  = (idx0 - 1) & m;
                const size_t idx2  = (idx1 - 1) & m;
                sm1Arr[i] = line[idxM1];
                s0Arr[i]  = line[idx0];
                s1Arr[i]  = line[idx1];
                s2Arr[i]  = line[idx2];
            }

            const F4 samp0 = hermite4 (F4::load (sm1Arr),     F4::load (s0Arr),     F4::load (s1Arr),     F4::load (s2Arr),     F4::load (fracArr));
            const F4 samp1 = hermite4 (F4::load (sm1Arr + 4), F4::load (s0Arr + 4), F4::load (s1Arr + 4), F4::load (s2Arr + 4), F4::load (fracArr + 4));

            lp0 = F4::fma (samp0, oneMinusDamp, F4::mul (lp0, dampV));
            lp1 = F4::fma (samp1, oneMinusDamp, F4::mul (lp1, dampV));

            hp0 = F4::fma (hpCoeffV, F4::sub (lp0, hp0), hp0);
            hp1 = F4::fma (hpCoeffV, F4::sub (lp1, hp1), hp1);

            const F4 sh0 = F4::fma (neg030V, hp0, lp0);
            const F4 sh1 = F4::fma (neg030V, hp1, lp1);

            dcO0 = F4::fma (dcCoeffV, dcO0, F4::sub (sh0, dcI0));
            dcO1 = F4::fma (dcCoeffV, dcO1, F4::sub (sh1, dcI1));
            dcI0 = sh0;
            dcI1 = sh1;

            const F4 del0 = F4::mul (dcO0, gain0);
            const F4 del1 = F4::mul (dcO1, gain1);

            const F4 b0   = hadamard4 (del0);
            const F4 b1   = hadamard4 (del1);
            const F4 mix0 = F4::mul (F4::add (b0, b1), normV);
            const F4 mix1 = F4::mul (F4::sub (b0, b1), normV);

            const float sL = inLBuf[n] * 0.35f;
            const float sR = inRBuf[n] * 0.35f;
            F4::add (mix0, F4::set ( sL,  sR,  sR,  sL)).store (wrArr);
            F4::add (mix1, F4::set (-sL, -sR, -sR, -sL)).store (wrArr + 4);

            for (size_t i = 0; i < NumLines; ++i)
                basePtr[lineOffset[i] + (wp & lineMask[i])] = wrArr[i];

            ++wp;

            del0.store (delArr);
            del1.store (delArr + 4);
            mainLBuf[n] = 0.32f * ( delArr[0] - delArr[3] + delArr[5] - delArr[6]);
            mainRBuf[n] = 0.32f * ( delArr[1] - delArr[2] + delArr[4] - delArr[7]);
            if constexpr (MultiTap)
            {
                roomLBuf[n] = 0.32f * (-delArr[0] - delArr[2] + delArr[5] + delArr[7]);
                roomRBuf[n] = 0.32f * (-delArr[1] - delArr[3] + delArr[4] + delArr[6]);
                farLBuf[n]  = 0.32f * (-delArr[1] + delArr[3] + delArr[4] - delArr[6]);
                farRBuf[n]  = 0.32f * (-delArr[0] + delArr[2] + delArr[5] - delArr[7]);
            }
        }

        ph0.store  (lfoPhase.data());     ph1.store  (lfoPhase.data() + 4);
        rw0.store  (rwState.data());      rw1.store  (rwState.data() + 4);
        rwt0.store (rwTarget.data());     rwt1.store (rwTarget.data() + 4);
        lp0.store  (lpState.data());      lp1.store  (lpState.data() + 4);
        hp0.store  (hpState.data());      hp1.store  (hpState.data() + 4);
        dcI0.store (dcIn.data());         dcI1.store (dcIn.data() + 4);
        dcO0.store (dcOut.data());        dcO1.store (dcOut.data() + 4);
        writePos    = wp;
        rwCountdown = lRwCd;
        rngState    = lRng;
    }

    static inline Simd4::Float4 hadamard4 (Simd4::Float4 x) noexcept
    {
        using F4 = Simd4::Float4;
        const F4 sign1 = F4::set (1.0f, -1.0f, 1.0f, -1.0f);
        const F4 sign2 = F4::set (1.0f,  1.0f, -1.0f, -1.0f);

    #if defined(__aarch64__)
        const F4 xe { vtrn1q_f32 (x.v, x.v) };
        const F4 xo { vtrn2q_f32 (x.v, x.v) };
        const F4 a = F4::fma (xo, sign1, xe);
        const F4 lo { vcombine_f32 (vget_low_f32  (a.v), vget_low_f32  (a.v)) };
        const F4 hi { vcombine_f32 (vget_high_f32 (a.v), vget_high_f32 (a.v)) };
        return F4::fma (hi, sign2, lo);
    #elif defined(SHANGRIMODERN_USE_SSE)
        const F4 xe { _mm_shuffle_ps (x.v, x.v, _MM_SHUFFLE (2, 2, 0, 0)) };
        const F4 xo { _mm_shuffle_ps (x.v, x.v, _MM_SHUFFLE (3, 3, 1, 1)) };
        const F4 a = F4::fma (xo, sign1, xe);
        const F4 lo { _mm_shuffle_ps (a.v, a.v, _MM_SHUFFLE (1, 0, 1, 0)) };
        const F4 hi { _mm_shuffle_ps (a.v, a.v, _MM_SHUFFLE (3, 2, 3, 2)) };
        return F4::fma (hi, sign2, lo);
    #else
        alignas(16) float v[4];
        x.store (v);
        const float a0 = v[0] + v[1], a1 = v[0] - v[1];
        const float a2 = v[2] + v[3], a3 = v[2] - v[3];
        return F4::set (a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #endif
    }

    void resetScalarStates() noexcept
    {
        lpState.fill (0.0f);
        hpState.fill (0.0f);
        dcIn.fill (0.0f);
        dcOut.fill (0.0f);
        rwState.fill (0.0f);
        rwTarget.fill (0.0f);
        writePos = 0;
        rwCountdown = 1;
        rngState = 0x5A172026u;
        for (int i = 0; i < NumLines; ++i)
            lfoPhase[static_cast<size_t> (i)] = static_cast<float> (i) * 0.785f;
    }

    static constexpr std::array<float, NumLines> lfoRates {
        0.17f, 0.23f, 0.29f, 0.37f, 0.41f, 0.47f, 0.53f, 0.61f
    };

    double sr = 44100.0;
    size_t writePos = 0, clearCursor = 0;
    int rwCountdown = 1;
    std::uint32_t rngState = 0x5A172026u;
    float rt60 = 1.6f, damp = 0.32f, hpCoeff = 0.015f, dcCoeff = 0.9966f, rwSmoothCoeff = 0.0001f, modDepthSamples = 6.0f;

    std::vector<float> storage;
    std::array<size_t, NumLines> lineOffset {}, lineSize {}, lineMask {};

    alignas(16) std::array<float, NumLines> baseDelaySamples {};
    alignas(16) std::array<float, NumLines> lineGain {};
    alignas(16) std::array<float, NumLines> lpState {};
    alignas(16) std::array<float, NumLines> hpState {};
    alignas(16) std::array<float, NumLines> dcIn {};
    alignas(16) std::array<float, NumLines> dcOut {};
    alignas(16) std::array<float, NumLines> lfoPhase {};
    alignas(16) std::array<float, NumLines> lfoInc {};
    alignas(16) std::array<float, NumLines> rwState {};
    alignas(16) std::array<float, NumLines> rwTarget {};
};

//==============================================================================
// ModernDelayAndChamber v2.3 (Bloques SIMD FDN + Lazy customConvolver + Parallel Punch)
//==============================================================================
class ModernDelayAndChamber
{
public:
    static int getSyncDivisionIndex (float timeParamMs) noexcept
    {
        const float norm = std::clamp (timeParamMs / 600.0f, 0.0f, 0.9999f);
        return std::clamp (static_cast<int> (norm * 6.0f), 0, 5);
    }

    static const char* getSyncDivisionName (int divIdx) noexcept
    {
        static constexpr std::array<const char*, 6> names {
            "1/16", "1/8", "1/8D", "1/4", "1/4D", "1/2"
        };
        return names[static_cast<size_t> (std::clamp (divIdx, 0, 5))];
    }

    static float getSyncDivisionBeats (int divIdx) noexcept
    {
        static constexpr std::array<float, 6> beats {
            0.25f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f
        };
        return beats[static_cast<size_t> (std::clamp (divIdx, 0, 5))];
    }

    void prepare (double sampleRate, int maxBlockSize)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        const size_t needed = std::max<size_t> (4096, static_cast<size_t> (sr * 2.25) + 64);
        dlyBufSize = 1;
        while (dlyBufSize < needed) dlyBufSize <<= 1;
        dlyMask = dlyBufSize - 1;
        dlyStorage.assign (dlyBufSize * 2, 0.0f);
        dlyWritePos = 0;
        dlyClearCursor = dlyStorage.size();

        dlyHp.prepare (sr);    dlyHp.setHighPass (140.0f, 0.7071f);
        dlyLp.prepare (sr);    dlyLp.setLowPass  (8600.0f, 0.72f);
        dlySibBp.prepare (sr); dlySibBp.setBandPass (6800.0f, 1.35f);
        dlySibAtk = 1.0f - std::exp (-1.0f / (0.0018f * fs));
        dlySibRel = 1.0f - std::exp (-1.0f / (0.0320f * fs));

        const size_t chNeeded = std::max<size_t> (64, static_cast<size_t> (sr * 0.044) + 16);
        chErBufSize = 1;
        while (chErBufSize < chNeeded) chErBufSize <<= 1;
        chErMask = chErBufSize - 1;
        chErBuf.assign (chErBufSize, 0.0f);
        chErWritePos = 0;
        chErClearCursor = chErBuf.size();

        static constexpr std::array<float, 8> chMaxMs { 37.0f, 46.0f, 56.0f, 67.0f, 79.0f, 93.0f, 108.0f, 125.0f };
        chamberDiffuser.prepare (sr);
        chamberFdn.prepare (sr, chMaxMs);
        preDelay.prepare (sr, 240.0f);

        chamberInHpf.prepare (sr);
        chamberInLpf.prepare (sr);
        chamberBoomDip.prepare (sr); chamberBoomDip.setPeak (240.0f, -2.0f, 1.05f);
        chamberSubHpf.prepare (sr);  chamberSubHpf.setHighPass (55.0f, 0.7071f);

        chamberPunchComp.prepare (sr);
        chamberPunchComp.configure (2, -20.0f, true, true);

        smoothCoeff  = 1.0f - std::exp (-1.0f / (0.030f * fs));
        duckAtkCoeff    = 1.0f - std::exp (-1.0f / (0.004f * fs));
        duckRelCoeff    = 1.0f - std::exp (-1.0f / (0.145f * fs));
        pulseSmoothCoeff = 1.0f - std::exp (-1.0f / (0.0018f * fs));

        convolverSpec.sampleRate = sr;
        convolverSpec.maximumBlockSize = static_cast<juce::uint32> (maxBlockSize);
        convolverSpec.numChannels = 2;
        if (customConvolver != nullptr)
            customConvolver->prepare (convolverSpec);

        lastChamberIdx = -1;
        lastFdnIdx = -1;
        lastFdnDecay = -1.0f;
        wasActive = false;
        reset();
    }

    void reset()
    {
        std::fill (dlyStorage.begin(), dlyStorage.end(), 0.0f);
        std::fill (chErBuf.begin(), chErBuf.end(), 0.0f);
        dlyClearCursor  = dlyStorage.size();
        chErClearCursor = chErBuf.size();
        resetScalarStates();
        preDelay.reset();
        chamberDiffuser.reset();
        chamberFdn.reset();
    }

    void loadCustomIR (const juce::File& file)
    {
        if (! file.existsAsFile()) return;
        if (customConvolver == nullptr)
        {
            auto conv = std::make_unique<juce::dsp::Convolution>();
            if (convolverSpec.sampleRate > 0.0 && convolverSpec.maximumBlockSize > 0)
                conv->prepare (convolverSpec);
            customConvolver = std::move (conv);
        }
        customConvolver->loadImpulseResponse (file,
                                              juce::dsp::Convolution::Stereo::yes,
                                              juce::dsp::Convolution::Trim::yes,
                                              0);
        customIRLoaded.store (true, std::memory_order_release);
        loadedIRName = file.getFileNameWithoutExtension();
    }

    juce::String getLoadedIRName() const { return loadedIRName; }

    void processStage (const juce::AudioBuffer<float>& feedBuffer,
                       juce::AudioBuffer<float>& outputBuffer,
                       juce::AudioBuffer<float>& scratchBuffer,
                       bool enabled, int modeIdx, float sendMix,
                       float decayParam, float timeOrPreMs, float stereoWidth,
                       bool delaySyncOn, double bpm = 120.0, float extraPreDelayMs = 0.0f,
                       bool chamberParallelPunch = false, float parallelAmt = 0.35f,
                       bool pulseOn = false, int pulsePattern = 0, float pulseDepth = 0.0f,
                       double ppqPosition = 0.0, bool isPlaying = false)
    {
        if (! enabled || sendMix <= 0.001f || feedBuffer.getNumChannels() < 2 || outputBuffer.getNumChannels() < 2)
        {
            if (wasActive)
            {
                resetScalarStates();
                dlyClearCursor  = 0;
                chErClearCursor = 0;
                preDelay.beginProgressiveClear();
                chamberDiffuser.beginProgressiveClear();
                chamberFdn.beginProgressiveClear();
                wasActive = false;
            }
            stepProgressiveClear (2048);
            return;
        }

        if (! wasActive)
        {
            ensureCleared();
            wasActive = true;
        }

        const int numSamples = std::min (feedBuffer.getNumSamples(), outputBuffer.getNumSamples());
        if (scratchBuffer.getNumChannels() < 2 || scratchBuffer.getNumSamples() < numSamples)
            scratchBuffer.setSize (2, numSamples, false, false, true);

        scratchBuffer.copyFrom (0, 0, feedBuffer, 0, 0, numSamples);
        scratchBuffer.copyFrom (1, 0, feedBuffer, 1, 0, numSamples);

        const float fs = static_cast<float> (sr);
        const float extraMs = std::max (0.0f, extraPreDelayMs);
        const auto* fL = feedBuffer.getReadPointer (0);
        const auto* fR = feedBuffer.getReadPointer (1);
        auto* sL = scratchBuffer.getWritePointer (0);
        auto* sR = scratchBuffer.getWritePointer (1);
        auto* mL = outputBuffer.getWritePointer (0);
        auto* mR = outputBuffer.getWritePointer (1);

        if (modeIdx == 0 || modeIdx == 1)
        {
            float baseMsL = std::clamp (timeOrPreMs, 20.0f, 600.0f);
            if (delaySyncOn)
            {
                const double safeBpm = std::clamp (bpm, 55.0, 220.0);
                const float beatMs   = static_cast<float> (60000.0 / safeBpm);
                const int divIdx     = getSyncDivisionIndex (timeOrPreMs);
                baseMsL              = beatMs * getSyncDivisionBeats (divIdx);
            }

            const float delayMsL = baseMsL + extraMs;
            const float delayMsR = (modeIdx == 1 ? (baseMsL * 0.5f) : (baseMsL * 1.015f)) + extraMs;

            const float targetDL = std::clamp (delayMsL * 0.001f * fs, 16.0f, static_cast<float> (dlyBufSize - 64));
            const float targetDR = std::clamp (delayMsR * 0.001f * fs, 16.0f, static_cast<float> (dlyBufSize - 64));
            const float fb = std::clamp ((decayParam - 0.15f) / 0.85f * 0.66f, 0.0f, 0.66f);
            const bool isPingPong = (modeIdx == 1);

            if (! dlySmInit)
            {
                smDelayL = targetDL;
                smDelayR = targetDR;
                dlySmInit = true;
            }

            const bool dlyMoving = (std::abs (targetDL - smDelayL) > 0.05f)
                                || (std::abs (targetDR - smDelayR) > 0.05f);
            if (! dlyMoving) { smDelayL = targetDL; smDelayR = targetDR; }

            float* dlyBufL = dlyStorage.data();
            float* dlyBufR = dlyBufL + dlyBufSize;
            size_t wp = dlyWritePos;
            const size_t lMask = dlyMask;
            const float maxD = static_cast<float> (dlyBufSize - 4);
            float lDuck = duckEnv;
            float lSib0 = dlySibEnv[0], lSib1 = dlySibEnv[1], lSibRef = dlySibRef;
            const float lDAtk = duckAtkCoeff, lDRel = duckRelCoeff;
            const float lSAtk = dlySibAtk,    lSRel = dlySibRel;
            const float midScale  = 0.5f * sendMix * 0.78f;
            const float sideScale = 0.5f * stereoWidth * sendMix * 0.78f;

            auto readRing = [lMask, maxD] (const float* buf, size_t curWp, float delaySamples) noexcept -> float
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
                if (dlyMoving)
                {
                    smDelayL += smoothCoeff * (targetDL - smDelayL);
                    smDelayR += smoothCoeff * (targetDR - smDelayR);
                }

                const float dryRef = 0.5f * (std::abs (fL[i]) + std::abs (fR[i]));
                lDuck += ((dryRef > lDuck) ? lDAtk : lDRel) * (dryRef - lDuck);
                const float duckGain = 1.0f / (1.0f + lDuck * 5.2f);

                const float rawL = readRing (dlyBufL, wp, smDelayL);
                const float rawR = readRing (dlyBufR, wp, smDelayR);

                const float filtL = dlyLp.processSample (0, dlyHp.processSample (0, rawL));
                const float filtR = dlyLp.processSample (1, dlyHp.processSample (1, rawR));

                float inDlyL = sL[i], inDlyR = sR[i];
                lSibRef += ((dryRef > lSibRef) ? lSAtk : lSRel) * (dryRef - lSibRef);
                const float sibTh = 0.003f + lSibRef * 0.14f;
                const float invSr = 1.0f / (lSibRef + 0.025f);
                const float sbL = dlySibBp.processSample (0, inDlyL);
                lSib0 += ((std::abs (sbL) > lSib0) ? lSAtk : lSRel) * (std::abs (sbL) - lSib0);
                inDlyL -= sbL * std::clamp (std::max (0.0f, lSib0 - sibTh) * invSr * 2.10f, 0.0f, 0.48f);
                const float sbR = dlySibBp.processSample (1, inDlyR);
                lSib1 += ((std::abs (sbR) > lSib1) ? lSAtk : lSRel) * (std::abs (sbR) - lSib1);
                inDlyR -= sbR * std::clamp (std::max (0.0f, lSib1 - sibTh) * invSr * 2.10f, 0.0f, 0.48f);

                if (isPingPong)
                {
                    dlyBufL[wp] = AnalogDspFast::fastTanh ((inDlyL * 0.75f + filtR * fb) * 1.02f) * 0.98f;
                    dlyBufR[wp] = AnalogDspFast::fastTanh ((inDlyR * 0.75f + filtL * fb) * 1.02f) * 0.98f;
                }
                else
                {
                    dlyBufL[wp] = AnalogDspFast::fastTanh ((inDlyL + filtL * fb) * 1.02f) * 0.98f;
                    dlyBufR[wp] = AnalogDspFast::fastTanh ((inDlyR + filtR * fb) * 1.02f) * 0.98f;
                }
                wp = (wp + 1) & lMask;

                sL[i] = filtL * duckGain;
                sR[i] = filtR * duckGain;
            }
            dlyWritePos = wp;
            duckEnv = lDuck;
            dlySibEnv[0] = lSib0; dlySibEnv[1] = lSib1; dlySibRef = lSibRef;

            if (chamberParallelPunch && parallelAmt > 0.001f)
                chamberPunchComp.processParallelPunchBlock (sL, sR, numSamples, parallelAmt);

            applyGroovePulse (sL, sR, numSamples, pulseOn, pulsePattern, pulseDepth, bpm, ppqPosition, isPlaying);

            for (int i = 0; i < numSamples; ++i)
            {
                const float mid  = (sL[i] + sR[i]) * midScale;
                const float side = (sL[i] - sR[i]) * sideScale;
                mL[i] += mid + side;
                mR[i] += mid - side;
            }
            return;
        }

        // Modo 5: DELAY + REVERB (Bloques SIMD4 FDN + Diffuser)
        if (modeIdx == 5)
        {
            float baseMsL = std::clamp (timeOrPreMs, 20.0f, 600.0f);
            if (delaySyncOn)
            {
                const double safeBpm = std::clamp (bpm, 55.0, 220.0);
                const float beatMs   = static_cast<float> (60000.0 / safeBpm);
                const int divIdx     = getSyncDivisionIndex (timeOrPreMs);
                baseMsL              = beatMs * getSyncDivisionBeats (divIdx);
            }

            const float delayMsL = baseMsL + extraMs;
            const float delayMsR = (baseMsL * 0.75f) + extraMs;

            const float targetDL = std::clamp (delayMsL * 0.001f * fs, 16.0f, static_cast<float> (dlyBufSize - 64));
            const float targetDR = std::clamp (delayMsR * 0.001f * fs, 16.0f, static_cast<float> (dlyBufSize - 64));
            const float fb = std::clamp ((decayParam - 0.15f) / 0.85f * 0.54f, 0.05f, 0.54f);

            if (! dlySmInit)
            {
                smDelayL = targetDL;
                smDelayR = targetDR;
                dlySmInit = true;
            }
            const bool dlyMoving = (std::abs (targetDL - smDelayL) > 0.05f)
                                || (std::abs (targetDR - smDelayR) > 0.05f);
            if (! dlyMoving) { smDelayL = targetDL; smDelayR = targetDR; }

            if (lastChamberIdx != 2)
            {
                chamberInHpf.setHighPass (155.0f, 0.72f);
                chamberInLpf.setLowPass  (10200.0f, 0.72f);
                lastChamberIdx = 2;
            }

            static constexpr std::array<float, 8> comboDelays { 24.1f, 31.3f, 39.7f, 48.7f, 58.9f, 70.1f, 82.3f, 96.7f };
            if (lastFdnIdx != 2 || std::abs (decayParam - lastFdnDecay) > 0.003f)
            {
                chamberFdn.setProfile (comboDelays, 2.70f * decayParam, 0.24f, 0.46f, 155.0f);
                lastFdnIdx   = 2;
                lastFdnDecay = decayParam;
            }

            float* dlyBufL = dlyStorage.data();
            float* dlyBufR = dlyBufL + dlyBufSize;
            size_t wp = dlyWritePos;
            const size_t lMask = dlyMask;
            const float maxD = static_cast<float> (dlyBufSize - 4);
            float lSib0 = dlySibEnv[0], lSib1 = dlySibEnv[1], lSibRef = dlySibRef;
            const float lSAtk = dlySibAtk, lSRel = dlySibRel;

            auto readRing = [lMask, maxD] (const float* buf, size_t curWp, float delaySamples) noexcept -> float
            {
                const float d = std::clamp (delaySamples, 1.0f, maxD);
                const auto dInt = static_cast<size_t> (d);
                const float frac = d - static_cast<float> (dInt);
                const size_t idx0 = (curWp - dInt) & lMask;
                const size_t idx1 = (idx0 - 1) & lMask;
                return buf[idx0] + frac * (buf[idx1] - buf[idx0]);
            };

            constexpr int kChChunk = 64;
            alignas(16) float tapBufL[kChChunk], tapBufR[kChChunk];
            alignas(16) float revInL[kChChunk],  revInR[kChChunk];
            alignas(16) float revOutL[kChChunk], revOutR[kChChunk];

            for (int off = 0; off < numSamples; off += kChChunk)
            {
                const int n = std::min (kChChunk, numSamples - off);
                for (int k = 0; k < n; ++k)
                {
                    const int i = off + k;
                    if (dlyMoving)
                    {
                        smDelayL += smoothCoeff * (targetDL - smDelayL);
                        smDelayR += smoothCoeff * (targetDR - smDelayR);
                    }

                    float inL = sL[i], inR = sR[i];
                    const float dryRef = 0.5f * (std::abs (fL[i]) + std::abs (fR[i]));
                    lSibRef += ((dryRef > lSibRef) ? lSAtk : lSRel) * (dryRef - lSibRef);
                    const float sibTh = 0.003f + lSibRef * 0.14f;
                    const float invSr = 1.0f / (lSibRef + 0.025f);
                    const float sbL = dlySibBp.processSample (0, inL);
                    lSib0 += ((std::abs (sbL) > lSib0) ? lSAtk : lSRel) * (std::abs (sbL) - lSib0);
                    inL -= sbL * std::clamp (std::max (0.0f, lSib0 - sibTh) * invSr * 2.10f, 0.0f, 0.48f);
                    const float sbR = dlySibBp.processSample (1, inR);
                    lSib1 += ((std::abs (sbR) > lSib1) ? lSAtk : lSRel) * (std::abs (sbR) - lSib1);
                    inR -= sbR * std::clamp (std::max (0.0f, lSib1 - sibTh) * invSr * 2.10f, 0.0f, 0.48f);

                    const float rawL  = readRing (dlyBufL, wp, smDelayL);
                    const float rawR  = readRing (dlyBufR, wp, smDelayR);
                    const float tapL  = dlyLp.processSample (0, dlyHp.processSample (0, rawL));
                    const float tapR  = dlyLp.processSample (1, dlyHp.processSample (1, rawR));

                    dlyBufL[wp] = AnalogDspFast::fastTanh ((inL * 0.78f + tapR * fb) * 1.02f) * 0.98f;
                    dlyBufR[wp] = AnalogDspFast::fastTanh ((inR * 0.78f + tapL * fb) * 1.02f) * 0.98f;
                    wp = (wp + 1) & lMask;

                    tapBufL[k] = tapL;
                    tapBufR[k] = tapR;
                    revInL[k]  = chamberInLpf.processSample (0, chamberInHpf.processSample (0, tapL * 0.78f + inL * 0.24f));
                    revInR[k]  = chamberInLpf.processSample (1, chamberInHpf.processSample (1, tapR * 0.78f + inR * 0.24f));
                }

                chamberDiffuser.processStereoBlock (revInL, revInR, n, 0.58f);
                chamberFdn.processBlock (revInL, revInR, revOutL, revOutR, n);

                for (int k = 0; k < n; ++k)
                {
                    sL[off + k] = tapBufL[k] * 0.52f + revOutL[k] * 0.76f;
                    sR[off + k] = tapBufR[k] * 0.52f + revOutR[k] * 0.76f;
                }
            }
            dlyWritePos = wp;
            dlySibEnv[0] = lSib0; dlySibEnv[1] = lSib1; dlySibRef = lSibRef;

            chamberSubHpf.processStereoBlock  (sL, sR, numSamples);
            chamberBoomDip.processStereoBlock (sL, sR, numSamples);

            if (chamberParallelPunch && parallelAmt > 0.001f)
                chamberPunchComp.processParallelPunchBlock (sL, sR, numSamples, parallelAmt);

            applyGroovePulse (sL, sR, numSamples, pulseOn, pulsePattern, pulseDepth, bpm, ppqPosition, isPlaying);

            float lDuck = duckEnv;
            const float lDAtk = duckAtkCoeff, lDRel = duckRelCoeff;
            const float midGain  = 0.5f * sendMix;
            const float sideGain = 0.5f * stereoWidth * sendMix;
            for (int i = 0; i < numSamples; ++i)
            {
                const float dryRef = 0.5f * (std::abs (fL[i]) + std::abs (fR[i]));
                lDuck += ((dryRef > lDuck) ? lDAtk : lDRel) * (dryRef - lDuck);
                const float duckGain = 1.0f / (1.0f + lDuck * 4.8f);

                const float cL = sL[i] * duckGain;
                const float cR = sR[i] * duckGain;
                const float mid  = (cL + cR) * midGain;
                const float side = (cL - cR) * sideGain;
                mL[i] += mid + side;
                mR[i] += mid - side;
            }
            duckEnv = lDuck;
            return;
        }

        const float preMs = std::clamp (timeOrPreMs, 0.0f, 180.0f);
        const float targetPreSamples = std::clamp ((preMs + extraMs) * 0.001f * fs, 0.0f, preDelay.getMaxDelaySamples());
        if (! preDelayInit)
        {
            smPreDelaySamples = targetPreSamples;
            preDelayInit = true;
        }

        const bool preMoving = std::abs (targetPreSamples - smPreDelaySamples) > 0.05f;
        if (! preMoving)
            smPreDelaySamples = targetPreSamples;

        preDelay.processBlock (sL, sR, numSamples, targetPreSamples, smPreDelaySamples, smoothCoeff, preMoving);

        if (modeIdx == 4 && customIRLoaded.load (std::memory_order_acquire) && customConvolver != nullptr)
        {
            juce::dsp::AudioBlock<float> block (scratchBuffer.getArrayOfWritePointers(), 2, static_cast<size_t> (numSamples));
            juce::dsp::ProcessContextReplacing<float> ctx (block);
            customConvolver->process (ctx);
        }
        else
        {
            const int pIdx = (modeIdx == 3) ? 1 : 0;
            if (pIdx != lastChamberIdx)
            {
                if (pIdx == 0)
                {
                    chamberInHpf.setHighPass (165.0f, 0.72f);
                    chamberInLpf.setLowPass  (9800.0f, 0.72f);
                }
                else
                {
                    chamberInHpf.setHighPass (135.0f, 0.7071f);
                    chamberInLpf.setLowPass  (11800.0f, 0.72f);
                }
                lastChamberIdx = pIdx;
            }

            static constexpr std::array<std::array<float, 8>, 2> profDelays {{
                { 17.3f, 22.9f, 29.3f, 36.7f, 44.3f, 52.9f, 61.7f, 71.9f },
                { 33.1f, 41.9f, 51.7f, 62.3f, 74.9f, 88.7f, 103.1f, 119.3f }
            }};
            static constexpr std::array<float, 2> baseRt60   { 1.85f, 3.40f };
            static constexpr std::array<float, 2> profDamp   { 0.26f, 0.20f };
            static constexpr std::array<float, 2> profLfCut  { 190.0f, 130.0f };
            static constexpr std::array<float, 2> profDiff   { 0.62f, 0.54f };
            static constexpr std::array<float, 2> profMod    { 0.35f, 0.55f };

            const size_t idx = static_cast<size_t> (pIdx);
            if (pIdx != lastFdnIdx || std::abs (decayParam - lastFdnDecay) > 0.003f)
            {
                chamberFdn.setProfile (profDelays[idx], baseRt60[idx] * decayParam,
                                       profDamp[idx], profMod[idx], profLfCut[idx]);
                lastFdnIdx   = pIdx;
                lastFdnDecay = decayParam;
            }

            static constexpr std::array<float, 4> tapMsL { 8.9f, 14.7f, 22.3f, 31.1f };
            static constexpr std::array<float, 4> tapMsR { 10.3f, 16.9f, 25.1f, 34.7f };

            struct ChTap { size_t dInt = 0; float frac = 0.0f; };
            const float maxChD = static_cast<float> (chErBufSize - 4);
            auto mkTap = [maxChD, fs] (float ms) noexcept -> ChTap
            {
                const float d = std::clamp (ms * 0.001f * fs, 0.0f, maxChD);
                const auto di = static_cast<size_t> (d);
                return { di, d - static_cast<float> (di) };
            };
            const std::array<ChTap, 4> cTapL { mkTap (tapMsL[0]), mkTap (tapMsL[1]), mkTap (tapMsL[2]), mkTap (tapMsL[3]) };
            const std::array<ChTap, 4> cTapR { mkTap (tapMsR[0]), mkTap (tapMsR[1]), mkTap (tapMsR[2]), mkTap (tapMsR[3]) };
            const float* chErPtr = chErBuf.data();
            const size_t lChMask = chErMask;
            auto rdTap = [chErPtr, lChMask] (size_t wp, ChTap t) noexcept -> float
            {
                const size_t i0 = (wp - t.dInt) & lChMask;
                const size_t i1 = (i0 - 1) & lChMask;
                return chErPtr[i0] + t.frac * (chErPtr[i1] - chErPtr[i0]);
            };

            const float diffAmt = profDiff[idx];
            constexpr int kChChunk = 64;
            alignas(16) float cInL[kChChunk], cInR[kChChunk], cOutL[kChChunk], cOutR[kChChunk];
            alignas(16) float cErL[kChChunk], cErR[kChChunk];

            size_t wp = chErWritePos;
            for (int off = 0; off < numSamples; off += kChChunk)
            {
                const int n = std::min (kChChunk, numSamples - off);
                for (int k = 0; k < n; ++k)
                {
                    const int i = off + k;
                    float monoIn = 0.5f * (sL[i] + sR[i]);
                    monoIn = chamberInLpf.processSample (0, chamberInHpf.processSample (0, monoIn));
                    chErBuf[wp] = monoIn;

                    const float erL = rdTap (wp, cTapL[0]) * 0.35f - rdTap (wp, cTapL[1]) * 0.25f
                                    + rdTap (wp, cTapL[2]) * 0.22f - rdTap (wp, cTapL[3]) * 0.18f;
                    const float erR = rdTap (wp, cTapR[0]) * 0.35f + rdTap (wp, cTapR[1]) * 0.25f
                                    - rdTap (wp, cTapR[2]) * 0.22f + rdTap (wp, cTapR[3]) * 0.18f;

                    cErL[k] = erL;
                    cErR[k] = erR;
                    cInL[k] = monoIn * 0.65f + erL * 0.68f;
                    cInR[k] = monoIn * 0.65f + erR * 0.68f;
                    wp = (wp + 1) & lChMask;
                }

                chamberDiffuser.processStereoBlock (cInL, cInR, n, diffAmt);
                chamberFdn.processBlock (cInL, cInR, cOutL, cOutR, n);

                for (int k = 0; k < n; ++k)
                {
                    sL[off + k] = cOutL[k] + cErL[k] * 0.22f;
                    sR[off + k] = cOutR[k] + cErR[k] * 0.22f;
                }
            }
            chErWritePos = wp;
        }

        chamberSubHpf.processStereoBlock  (sL, sR, numSamples);
        chamberBoomDip.processStereoBlock (sL, sR, numSamples);

        if (chamberParallelPunch && parallelAmt > 0.001f)
            chamberPunchComp.processParallelPunchBlock (sL, sR, numSamples, parallelAmt);

        applyGroovePulse (sL, sR, numSamples, pulseOn, pulsePattern, pulseDepth, bpm, ppqPosition, isPlaying);

        float lDuck = duckEnv;
        const float lDAtk = duckAtkCoeff, lDRel = duckRelCoeff;
        const float chBoost  = (modeIdx == 4) ? 1.0f : 1.65f; // +4.35 dB makeup real en Modern Plate & Glass Hall
        const float midGain  = 0.5f * sendMix * chBoost;
        const float sideGain = 0.5f * stereoWidth * sendMix * chBoost;

        for (int i = 0; i < numSamples; ++i)
        {
            const float dryRef = 0.5f * (std::abs (fL[i]) + std::abs (fR[i]));
            lDuck += ((dryRef > lDuck) ? lDAtk : lDRel) * (dryRef - lDuck);
            const float duckGain = 1.0f / (1.0f + lDuck * 1.70f);

            const float cL = sL[i] * duckGain;
            const float cR = sR[i] * duckGain;
            const float mid  = (cL + cR) * midGain;
            const float side = (cL - cR) * sideGain;
            mL[i] += mid + side;
            mR[i] += mid - side;
        }
        duckEnv = lDuck;
    }

private:
    void applyGroovePulse (float* L, float* R, int numSamples,
                           bool pulseOn, int patternIdx, float depth,
                           double bpm, double ppqPos, bool isPlaying) noexcept
    {
        const double safeBpm = std::clamp (bpm, 55.0, 220.0);
        const double beatsPerSample = safeBpm / (60.0 * sr);
        double curBeat = isPlaying ? ppqPos : freeBeatPos;

        if (! pulseOn || depth <= 0.001f)
        {
            freeBeatPos = std::fmod (curBeat + beatsPerSample * static_cast<double> (numSamples), 4.0);
            if (std::abs (smPulseGain - 1.0f) < 1e-4f)
            {
                smPulseGain = 1.0f;
                return;
            }
            for (int i = 0; i < numSamples; ++i)
            {
                smPulseGain += pulseSmoothCoeff * (1.0f - smPulseGain);
                L[i] *= smPulseGain;
                R[i] *= smPulseGain;
            }
            return;
        }

        const float lSm = pulseSmoothCoeff;
        float g = smPulseGain;
        for (int i = 0; i < numSamples; ++i)
        {
            const float tgt = GroovePulseMath::computeGain (patternIdx, depth, curBeat);
            g += lSm * (tgt - g);
            L[i] *= g;
            R[i] *= g;
            curBeat += beatsPerSample;
        }
        smPulseGain = g;
        freeBeatPos = std::fmod (curBeat, 4.0);
    }

    void resetScalarStates() noexcept
    {
        dlyWritePos = chErWritePos = 0;
        dlyHp.reset(); dlyLp.reset(); dlySibBp.reset();
        dlySibEnv.fill (0.0f); dlySibRef = 0.0f;
        chamberInHpf.reset(); chamberInLpf.reset();
        chamberBoomDip.reset(); chamberSubHpf.reset();
        chamberPunchComp.reset();
        if (customConvolver != nullptr) customConvolver->reset();
        preDelayInit = false;
        smPreDelaySamples = 0.0f;
        smDelayL = smDelayR = 0.0f;
        dlySmInit = false;
        duckEnv = 0.0f;
        smPulseGain = 1.0f;
        freeBeatPos = 0.0;
    }

    void stepProgressiveClear (size_t budget) noexcept
    {
        if (dlyClearCursor < dlyStorage.size())
        {
            const size_t n = std::min (budget, dlyStorage.size() - dlyClearCursor);
            std::memset (dlyStorage.data() + dlyClearCursor, 0, n * sizeof (float));
            dlyClearCursor += n;
            return;
        }
        if (chErClearCursor < chErBuf.size())
        {
            const size_t n = std::min (budget, chErBuf.size() - chErClearCursor);
            std::memset (chErBuf.data() + chErClearCursor, 0, n * sizeof (float));
            chErClearCursor += n;
            return;
        }
        preDelay.stepProgressiveClear (budget);
        chamberDiffuser.stepProgressiveClear (budget);
        chamberFdn.stepProgressiveClear (budget);
    }

    void ensureCleared() noexcept
    {
        if (dlyClearCursor < dlyStorage.size())
        {
            std::memset (dlyStorage.data() + dlyClearCursor, 0, (dlyStorage.size() - dlyClearCursor) * sizeof (float));
            dlyClearCursor = dlyStorage.size();
        }
        if (chErClearCursor < chErBuf.size())
        {
            std::memset (chErBuf.data() + chErClearCursor, 0, (chErBuf.size() - chErClearCursor) * sizeof (float));
            chErClearCursor = chErBuf.size();
        }
        preDelay.ensureCleared();
        chamberDiffuser.ensureCleared();
        chamberFdn.ensureCleared();
    }

    double sr = 44100.0;
    size_t dlyBufSize = 131072, dlyMask = 131071, dlyWritePos = 0, dlyClearCursor = 0;
    std::vector<float> dlyStorage;

    size_t chErBufSize = 2048, chErMask = 2047, chErWritePos = 0, chErClearCursor = 0;
    std::vector<float> chErBuf;

    StereoBiquad dlyHp, dlyLp, dlySibBp;
    float dlySibAtk = 0.012f, dlySibRel = 0.0007f, dlySibRef = 0.0f;
    std::array<float, 2> dlySibEnv { 0.0f, 0.0f };
    StereoBiquad chamberInHpf, chamberInLpf, chamberBoomDip, chamberSubHpf;
    StereoAllPassDiffuserN<2> chamberDiffuser;
    ModernHadamardFDN chamberFdn;
    ModernDynamicsStage chamberPunchComp;

    TightStereoDelay preDelay;
    juce::dsp::ProcessSpec convolverSpec { 44100.0, 512u, 2u };
    std::unique_ptr<juce::dsp::Convolution> customConvolver;
    std::atomic<bool> customIRLoaded { false };
    juce::String loadedIRName { "No IR Loaded" };

    float smoothCoeff = 0.001f;
    float duckAtkCoeff = 0.005f, duckRelCoeff = 0.0002f, duckEnv = 0.0f;
    float pulseSmoothCoeff = 0.01f, smPulseGain = 1.0f;
    double freeBeatPos = 0.0;
    float smPreDelaySamples = 0.0f, smDelayL = 0.0f, smDelayR = 0.0f;
    bool preDelayInit = false, dlySmInit = false, wasActive = false;
    int lastChamberIdx = -1, lastFdnIdx = -1;
    float lastFdnDecay = -1.0f;
};

//==============================================================================
// Configuracion de Sala Moderna 3D v2.3
//==============================================================================
struct ModernRoomConfig
{
    int modeIdx = 1;       // 0: Reverb (100% Wet), 1: Modern Stage
    int sourceIdx = 0;     // 0..9 (7: Line/Direct, 8: FRFR Cab, 9: Translation / Lo-Fi)
    int monitorModel = 0;  // 0..3 (3: Audiophile Hi-End)
    int translationModel = 0; // 0..6 (Vinyl, Car, Earbuds, Phone, Boombox, Radio, Megaphone)
    int roomIdx = 0;       // 0: Metro / Glass, 1: Modern Dry Booth
    int wallsLive = 1;     // 0: Tight / Controlled, 1: Bright / Open
    bool phaseSafe = true;
    bool phaseInvert = false;
    bool mainStereo = false;
    bool deMudOn = false;

    bool mic2DimMode  = false; // false: Room Pair | true: Dimension D v2 (sin sala)
    int  farMode      = 1;     // 0: Far Room | 1: MicroShift v3 | 2: Formant Double | 3: Formant Invert

    std::uint8_t soloMask = 0;

    float pairSpread = 1.0f;
    float roomAttack = 0.0f;
    float roomAirTail = 0.42f;
    bool roomParallelPunch = false;
    bool mainParallelPunch = false;
    float roomParallelAmt = 0.35f;

    bool   pulseStageOn = false;
    int    pulsePattern = 0;
    float  pulseDepth   = 0.0f;
    double hostBpm      = 120.0;
    double ppqPosition  = 0.0;
    bool   isPlaying    = false;

    std::array<float, 4> micX    { 0.0f,  0.00f, -0.52f, 0.52f };
    std::array<float, 4> micY    { 0.16f, 0.46f,  0.45f, 0.45f };
    std::array<float, 4> micGain { 1.0f,  0.24f,  0.24f, 0.24f };
};

class ModernAcousticEngine
{
public:
    static float computeStandDistanceMeters (int roomIdx, float micX, float micY) noexcept
    {
        const int rIdx = std::clamp (roomIdx, 0, 1);
        const float roomW = (rIdx == 0) ? 24.0f : 11.0f;
        const float roomD = (rIdx == 0) ? 28.0f : 9.5f;
        const float xClamped = std::clamp (micX, -1.0f, 1.0f);
        const float yClamped = std::clamp (micY, 0.0f, 1.0f);
        const float depthFactor = juce::jmap (yClamped, 0.0f, 1.0f, 0.45f, 1.0f);
        const float mx = xClamped * (roomW * 0.42f) * depthFactor;
        const float my = juce::jmap (yClamped, 0.0f, 1.0f, 0.55f, roomD * 0.72f);
        return std::hypot (mx, my);
    }

    static float computeMainDirectDelayMs (int roomIdx, float mic1X, float mic1Y) noexcept
    {
        return (computeStandDistanceMeters (roomIdx, mic1X, mic1Y) / 343.0f) * 1000.0f;
    }

    void prepare (double sampleRate, int maxBlockSize)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);
        srScale44k = 44100.0f / fs;
        smoothCoeff = 1.0f - std::exp (-1.0f / (0.030f * fs));
        smoothInitialized = false;
        smSumNorm = 1.0f;
        wasRoomActive = false;

        transFastCoeff  = 1.0f - std::exp (-1.0f / (0.0018f * fs));
        transSlowCoeff  = 1.0f - std::exp (-1.0f / (0.0280f * fs));
        atkFastCoeff    = 1.0f - std::exp (-1.0f / (0.0025f * fs));
        atkFastRelCoeff = 1.0f - std::exp (-1.0f / (0.0220f * fs));
        atkSlowCoeff    = 1.0f - std::exp (-1.0f / (0.0320f * fs));
        atkSlowRelCoeff = 1.0f - std::exp (-1.0f / (0.1400f * fs));
        atkDipSmCoeff         = 1.0f - std::exp (-1.0f / (0.0030f * fs));
        stagePulseSmoothCoeff = 1.0f - std::exp (-1.0f / (0.0018f * fs));

        const size_t needed = std::max<size_t> (128, static_cast<size_t> (sr * 0.20) + 16);
        erBufSize = 1;
        while (erBufSize < needed) erBufSize <<= 1;
        erMask = erBufSize - 1;
        erStorage.assign (erBufSize * 2, 0.0f);
        erWritePos = 0;
        erClearCursor = erStorage.size();

        static constexpr std::array<float, 8> roomMaxMs { 32.0f, 40.0f, 48.0f, 58.0f, 68.0f, 80.0f, 92.0f, 108.0f };
        roomDiffuser.prepare (sr);
        roomFdn.prepare (sr, roomMaxMs);
        roomCleaner.prepare (sr);
        mic2Dimension.prepare (sr);
        farMicroShift.prepare (sr);
        fxWiderStage.prepare (sr);

        roomPunchComp.prepare (sr);
        roomPunchComp.configure (2, -20.0f, true, true);
        mainParComp.prepare (sr);
        mainParComp.configure (2, -20.0f, true, true);

        pairDecorL.prepare  (sr, 520.0f);
        pairDecorL2.prepare (sr, 1480.0f);
        pairDecorR.prepare  (sr, 780.0f);
        pairDecorR2.prepare (sr, 1960.0f);
        farLDecor.prepare   (sr, 640.0f);
        farLDecor2.prepare  (sr, 1720.0f);
        farRDecor.prepare   (sr, 940.0f);
        farRDecor2.prepare  (sr, 2340.0f);

        ambMicVoice.prepare (sr);
        mic2Eq.prepare (sr);
        mic3Eq.prepare (sr);
        mic4Eq.prepare (sr);

        midPhaseHpf.prepare   (sr); midPhaseHpf.setHighPass   (130.0f, 0.7071f);
        airPhaseHpf.prepare   (sr); airPhaseHpf.setHighPass   (170.0f, 0.7071f);
        deccaPhaseHpf.prepare (sr); deccaPhaseHpf.setHighPass (170.0f, 0.7071f);
        mainProxShelf.prepare (sr);

        roomLowShelf.prepare     (sr);
        roomMidPeak.prepare      (sr);
        roomHighShelf.prepare    (sr);
        roomAirTailShelf.prepare (sr);
        roomBoomDip.prepare      (sr); roomBoomDip.setPeak     (250.0f, -2.5f, 1.05f);
        roomSubHpf.prepare       (sr); roomSubHpf.setHighPass  (50.0f, 0.7071f);
        deMudHpf.prepare         (sr); deMudHpf.setHighPass    (175.0f, 0.7071f);
        deMudDip.prepare         (sr); deMudDip.setPeak        (285.0f, -3.4f, 1.1f);
        fxDeMudDip.prepare       (sr); fxDeMudDip.setPeak      (285.0f, -2.5f, 1.15f);

        delayAndChamber.prepare (sr, maxBlockSize);

        mainAirLpL = mainAirLpR = 0.0f;
        airLpL = airLpR = 0.0f;
        farAirLpL = farAirLpR = 0.0f;
        standErLpL.fill (0.0f);
        standErLpR.fill (0.0f);
        er2DampLpL = er2DampLpR = 0.0f;
        ambTransFastL = ambTransFastR = 0.0f;
        ambTransSlowL = ambTransSlowR = 0.0f;
        atkFastEnv = atkSlowEnv = 0.0f; atkFadePos = 1.0f; atkSmGain = 1.0f; atkArmed = true; smStagePulseGain = 1.0f; stageFreeBeatPos = 0.0;
        smLowDb = smMidDb = smHighDb = 0.0f;

        lastProxDb = -99.0f;
        lastAirTail = -1.0f;
        lastRoomProfileIdx = -1;
        lastRoomProfileWalls = -1;
        lastRoomProfileAir = -1.0f;
        lastPhaseSrcIdx = -1;
        lastMic2DimMode = false;
        lastFarMode = 1;
        lastPhaseSafeState = true;
        lastDeMudState = false;
        lfoPhaseL = 0.0f;
        lfoPhaseR = 1.5707963f;
    }

    void resetRoomState()
    {
        std::fill (erStorage.begin(), erStorage.end(), 0.0f);
        erClearCursor = erStorage.size();
        resetRoomScalarStates();
        roomDiffuser.reset();
        roomFdn.reset();
    }

    void reset()
    {
        resetRoomState();
        delayAndChamber.reset();
        wasRoomActive = false;
        lastAirTail = -1.0f;
        lastRoomProfileIdx = -1;
    }

    void notifyRoomBypassed()
    {
        if (wasRoomActive)
        {
            resetRoomScalarStates();
            erClearCursor = 0;
            roomDiffuser.beginProgressiveClear();
            roomFdn.beginProgressiveClear();
            wasRoomActive = false;
        }
        stepRoomProgressiveClear (2048);
    }

    void loadCustomIR (const juce::File& file) { delayAndChamber.loadCustomIR (file); }
    juce::String getLoadedIRName() const { return delayAndChamber.getLoadedIRName(); }

    void updateMicEq (int micSlot, bool enabled, int eqModel, float hpfHz,
                      int lowFreqIdx, float lowDb,
                      int midFreqIdx, float midDb,
                      int highFreqIdx, float highDb)
    {
        if (micSlot == 2)
            mic2Eq.updateParameters (enabled, eqModel, hpfHz, lowFreqIdx, lowDb, midFreqIdx, midDb, highFreqIdx, highDb);
        else if (micSlot == 3)
            mic3Eq.updateParameters (enabled, eqModel, hpfHz, lowFreqIdx, lowDb, midFreqIdx, midDb, highFreqIdx, highDb);
        else if (micSlot == 4)
            mic4Eq.updateParameters (enabled, eqModel, hpfHz, lowFreqIdx, lowDb, midFreqIdx, midDb, highFreqIdx, highDb);
    }

    void processDelayAndChamber (const juce::AudioBuffer<float>& feedBuffer,
                                 juce::AudioBuffer<float>& outputBuffer,
                                 juce::AudioBuffer<float>& scratchBuffer,
                                 bool enabled, int modeIdx, float sendMix,
                                 float decayParam, float timeOrPreMs, float stereoWidth,
                                 bool delaySyncOn, double bpm, float extraPreDelayMs,
                                 bool chamberParallelPunch, float parallelAmt,
                                 bool pulseOn = false, int pulsePattern = 0, float pulseDepth = 0.0f,
                                 double ppqPosition = 0.0, bool isPlaying = false)
    {
        delayAndChamber.processStage (feedBuffer, outputBuffer, scratchBuffer,
                                      enabled, modeIdx, sendMix, decayParam,
                                      timeOrPreMs, stereoWidth, delaySyncOn, bpm, extraPreDelayMs,
                                      chamberParallelPunch, parallelAmt,
                                      pulseOn, pulsePattern, pulseDepth, ppqPosition, isPlaying);
    }

    void processModernRoom (juce::AudioBuffer<float>& buffer,
                            const ModernRoomConfig& cfg,
                            juce::AudioBuffer<float>* mainTapOut = nullptr)
    {
        if (buffer.getNumChannels() < 2) return;

        if (! wasRoomActive)
        {
            ensureRoomCleared();
            wasRoomActive = true;
        }

        if (cfg.mic2DimMode != lastMic2DimMode)
        {
            mic2Dimension.reset();
            pairDecorL.reset(); pairDecorL2.reset(); pairDecorR.reset(); pairDecorR2.reset();
            midPhaseHpf.reset();
            lastMic2DimMode = cfg.mic2DimMode;
        }
        const int curFarMode = std::clamp (cfg.farMode, 0, 3);
        const bool isFarShift = (curFarMode >= 1);
        if (curFarMode != lastFarMode)
        {
            if ((curFarMode == 0) != (lastFarMode == 0))
            {
                farMicroShift.reset();
                farLDecor.reset(); farLDecor2.reset(); farRDecor.reset(); farRDecor2.reset();
                airPhaseHpf.reset(); deccaPhaseHpf.reset();
            }
            lastFarMode = curFarMode;
        }
        farMicroShift.updateFormantFilters (curFarMode >= 2,
                                            0.5f * (std::abs (cfg.micX[2]) + std::abs (cfg.micX[3])));
        if (cfg.phaseSafe != lastPhaseSafeState)
        {
            pairDecorL.reset(); pairDecorL2.reset(); pairDecorR.reset(); pairDecorR2.reset();
            farLDecor.reset(); farLDecor2.reset(); farRDecor.reset(); farRDecor2.reset();
            midPhaseHpf.reset(); airPhaseHpf.reset(); deccaPhaseHpf.reset();
            lastPhaseSafeState = cfg.phaseSafe;
        }
        if (cfg.deMudOn != lastDeMudState)
        {
            deMudHpf.reset(); deMudDip.reset(); fxDeMudDip.reset();
            lastDeMudState = cfg.deMudOn;
        }

        farMicroShift.setSourceFocus (cfg.sourceIdx);

        if (cfg.sourceIdx != lastPhaseSrcIdx)
        {
            float pairCut = 130.0f, farCut = 175.0f;
            switch (std::clamp (cfg.sourceIdx, 0, 9))
            {
                case 0:
                    pairCut = 170.0f; farCut = 230.0f;
                    ambMicVoice.setHighShelf (7200.0f, -1.4f);
                    break;
                case 1:
                    pairCut = 105.0f; farCut = 145.0f;
                    ambMicVoice.setHighShelf (6400.0f, -2.2f);
                    break;
                case 2:
                    pairCut = 120.0f; farCut = 160.0f;
                    ambMicVoice.setBypass();
                    break;
                case 3:
                    pairCut = 115.0f; farCut = 155.0f;
                    ambMicVoice.setBypass();
                    break;
                case 4:
                case 5:
                    pairCut = 135.0f; farCut = 185.0f;
                    ambMicVoice.setHighShelf (7200.0f, -1.6f);
                    break;
                case 6:
                    pairCut = 175.0f; farCut = 235.0f;
                    ambMicVoice.setHighShelf (5800.0f, -2.0f);
                    break;
                case 7: // Line / Direct
                    pairCut = 115.0f; farCut = 155.0f;
                    ambMicVoice.setBypass();
                    break;
                case 8: // FRFR Cab
                    pairCut = 120.0f; farCut = 160.0f;
                    ambMicVoice.setBypass();
                    break;
                case 9: // Translation / Lo-Fi
                    pairCut = 120.0f; farCut = 165.0f;
                    ambMicVoice.setBypass();
                    break;
            }
            midPhaseHpf.setHighPass   (pairCut, 0.7071f);
            airPhaseHpf.setHighPass   (farCut,  0.7071f);
            deccaPhaseHpf.setHighPass (farCut,  0.7071f);
            lastPhaseSrcIdx = cfg.sourceIdx;
        }

        static constexpr std::array<float, 8> metroDelays { 28.7f, 36.1f, 44.3f, 53.9f, 64.1f, 75.7f, 88.3f, 102.7f };
        static constexpr std::array<float, 8> boothDelays { 11.3f, 14.9f, 19.1f, 23.7f, 28.9f, 34.7f, 41.3f, 48.7f };

        const int rIdx = std::clamp (cfg.roomIdx, 0, 1);
        const int wLive = (cfg.wallsLive != 0) ? 1 : 0;
        const float airTail = std::clamp (cfg.roomAirTail, 0.0f, 1.0f);

        if (std::abs (airTail - lastAirTail) > 0.005f)
        {
            roomAirTailShelf.setHighShelf (8500.0f, juce::jmap (airTail, 0.0f, 1.0f, -1.4f, 2.8f));
            lastAirTail = airTail;
        }

        float targetLowDb = 0.0f, targetMidDb = 0.0f, targetHighDb = 0.0f;
        float lowFreq = 120.0f, midFreq = 1850.0f, midQ = 0.95f, highFreq = 9800.0f;
        float baseRt60 = 1.65f, damp44 = 0.30f, lfCutHz = 125.0f;
        float erDamp44 = 0.20f, er2Damp44 = 0.38f, fdnModMs = 0.42f;

        if (rIdx == 0)
        {
            lowFreq = 115.0f; midFreq = 1950.0f; midQ = 0.92f; highFreq = 10200.0f;
            targetLowDb  = wLive ?  1.2f : -0.4f;
            targetMidDb  = wLive ?  0.3f : -0.4f;
            targetHighDb = wLive ?  1.8f : -0.8f;
            baseRt60     = wLive ? 2.10f : 1.15f;
            damp44       = wLive ? 0.22f : 0.54f;
            lfCutHz      = wLive ? 115.0f : 185.0f;
            erDamp44     = wLive ? 0.16f : 0.46f;
            er2Damp44    = wLive ? 0.32f : 0.60f;
            fdnModMs     = wLive ? 0.48f : 0.24f;
        }
        else
        {
            lowFreq = 135.0f; midFreq = 2200.0f; midQ = 1.00f; highFreq = 9500.0f;
            targetLowDb  = wLive ?  0.4f : -1.0f;
            targetMidDb  = wLive ?  0.2f : -0.6f;
            targetHighDb = wLive ?  1.2f : -1.4f;
            baseRt60     = wLive ? 0.72f : 0.36f;
            damp44       = wLive ? 0.38f : 0.72f;
            lfCutHz      = wLive ? 150.0f : 230.0f;
            erDamp44     = wLive ? 0.28f : 0.62f;
            er2Damp44    = wLive ? 0.48f : 0.76f;
            fdnModMs     = wLive ? 0.25f : 0.12f;
        }

        const bool roomOrWallChanged = (rIdx != lastRoomProfileIdx || wLive != lastRoomProfileWalls);
        if (roomOrWallChanged)
        {
            if (rIdx == 0)
            {
                roomSubHpf.setHighPass (wLive ? 48.0f : 65.0f, 0.7071f);
                roomBoomDip.setPeak (240.0f, wLive ? -2.2f : -3.4f, 1.05f);
            }
            else
            {
                roomSubHpf.setHighPass (wLive ? 65.0f : 82.0f, 0.72f);
                roomBoomDip.setPeak (270.0f, wLive ? -2.8f : -4.0f, 1.15f);
            }
        }

        if (roomOrWallChanged || std::abs (airTail - lastRoomProfileAir) > 0.004f)
        {
            const float effRt60 = baseRt60 * (0.90f + airTail * 0.24f);
            const float effDamp = std::clamp (damp44 - airTail * 0.12f, 0.10f, 0.85f);
            const auto& activeDelays = (rIdx == 0) ? metroDelays : boothDelays;
            roomFdn.setProfile (activeDelays, effRt60, effDamp, fdnModMs, lfCutHz);
            lastRoomProfileIdx   = rIdx;
            lastRoomProfileWalls = wLive;
            lastRoomProfileAir   = airTail;
        }

        const float erDampCoeff  = std::pow (erDamp44,  srScale44k);
        const float er2DampCoeff = std::pow (er2Damp44, srScale44k);
        const float roomDiffAmt  = (rIdx == 0) ? (wLive ? 0.50f : 0.28f) : (wLive ? 0.30f : 0.16f);

        const float roomW = (rIdx == 0) ? 24.0f : 11.0f;
        const float roomD = (rIdx == 0) ? 28.0f : 9.5f;
        const float roomH = (rIdx == 0) ? 10.5f : 3.6f;
        const float speed = 343.0f;
        const float wallRef = (rIdx == 0) ? (wLive ? 0.68f : 0.40f) : (wLive ? 0.42f : 0.22f);
        const float wallRef2 = wallRef * (wLive ? 0.55f : 0.36f);
        const float critDistM = roomD * (wLive ? 0.25f : 0.42f);

        float srcHeightZ = 1.65f, sideErGain = 1.0f, floorErGain = 1.0f, proxMaxDb = 2.2f;
        switch (std::clamp (cfg.sourceIdx, 0, 9))
        {
            case 0: srcHeightZ = 1.80f; sideErGain = 0.86f; floorErGain = 0.76f; proxMaxDb = 2.6f; break;
            case 1: srcHeightZ = 1.15f; sideErGain = 1.20f; floorErGain = 1.22f; proxMaxDb = 1.6f; break;
            case 2: srcHeightZ = 1.45f; sideErGain = 1.15f; floorErGain = 0.92f; proxMaxDb = 1.5f; break;
            case 3:
                srcHeightZ = (cfg.monitorModel == 3) ? 1.25f : 1.70f;
                sideErGain = 1.00f; floorErGain = 0.92f; proxMaxDb = 1.8f;
                break;
            case 7: srcHeightZ = 0.95f; sideErGain = 1.00f; floorErGain = 0.92f; proxMaxDb = 1.8f; break;
            case 8: srcHeightZ = 0.75f; sideErGain = 1.06f; floorErGain = 1.18f; proxMaxDb = 2.1f; break;
            case 9:
            {
                const int tm = std::clamp (cfg.translationModel, 0, 6);
                if (tm == 1)      { srcHeightZ = 1.05f; sideErGain = 0.95f; floorErGain = 0.95f; proxMaxDb = 1.6f; } // Car Cabin
                else              { srcHeightZ = 1.00f; sideErGain = 0.94f; floorErGain = 0.96f; proxMaxDb = 1.8f; } // Table devices
                break;
            }
            default: srcHeightZ = 0.85f; sideErGain = 1.05f; floorErGain = 1.15f; proxMaxDb = 2.2f; break;
        }
        const float micHeightZ = 1.60f;
        const float fs = static_cast<float> (sr);

        std::uint8_t effectiveMask = cfg.soloMask;
        if (cfg.modeIdx == 0)
            effectiveMask &= static_cast<std::uint8_t> (~0x01u);
        const bool anySoloActive = (effectiveMask != 0);

        std::array<float, 4> distMeters {};
        std::array<float, 4> targetPanL {}, targetPanR {};
        std::array<float, 4> targetDelay {};
        std::array<float, 4> targetGain {};
        std::array<float, 4> targetMicY {};
        std::array<float, 4> targetDirWeight {};
        std::array<float, 4> targetAmbWeight {};
        std::array<float, 4> targetWallDelayL {}, targetWallDelayR {}, targetWallGainL {}, targetWallGainR {};

        std::array<std::array<float, 6>, 4> targetStandEr {};
        const float ceilImageZ  = std::max (2.0f, 2.0f * roomH - srcHeightZ - micHeightZ);
        const float floorImageZ = srcHeightZ + micHeightZ;

        for (size_t s = 0; s < 4; ++s)
        {
            const bool mutedByReverb = (cfg.modeIdx == 0 && s == 0);
            const bool bitSet        = ((effectiveMask >> s) & 0x01u) != 0;
            const bool mutedBySolo   = anySoloActive && (! bitSet);

            targetGain[s] = (mutedBySolo || mutedByReverb) ? 0.0f : cfg.micGain[s];
            targetMicY[s] = cfg.micY[s];

            const float depthFactor = juce::jmap (cfg.micY[s], 0.0f, 1.0f, 0.45f, 1.0f);
            const float mx = cfg.micX[s] * (roomW * 0.42f) * depthFactor;
            const float my = juce::jmap (cfg.micY[s], 0.0f, 1.0f, 0.55f, roomD * 0.72f);
            distMeters[s] = std::hypot (mx, my);

            const float dLW  = std::hypot (roomW + mx, my);
            const float dRW  = std::hypot (roomW - mx, my);
            const float dFl  = std::hypot (distMeters[s], floorImageZ);
            const float dCl  = std::hypot (distMeters[s], ceilImageZ);
            const float dBkL = std::hypot (mx + roomW * 0.20f, std::max (3.0f, 1.85f * roomD - my));
            const float dBkR = std::hypot (mx - roomW * 0.20f, std::max (3.0f, 1.85f * roomD - my));

            targetStandEr[s] = {
                (dLW  / speed) * fs, (dRW  / speed) * fs,
                (dFl  / speed) * fs, (dCl  / speed) * fs,
                (dBkL / speed) * fs, (dBkR / speed) * fs
            };

            const float dcFactor = distMeters[s] / std::max (1.2f, critDistM);
            const float rawDirW  = 1.0f / (1.0f + dcFactor * (s == 0 ? 0.48f : 0.90f));
            targetDirWeight[s] = (s == 0) ? rawDirW : std::max (0.42f, rawDirW);
            targetAmbWeight[s] = std::clamp (0.22f + (1.0f - rawDirW) * 1.18f, 0.18f, 1.40f);

            const float distWallL = std::max (0.60f, (roomW * 0.5f) + mx);
            const float distWallR = std::max (0.60f, (roomW * 0.5f) - mx);
            const float latBase   = (wLive ? 0.30f : 0.14f) * sideErGain;
            targetWallDelayL[s] = ((distMeters[s] + distWallL * 1.25f) / speed) * fs;
            targetWallDelayR[s] = ((distMeters[s] + distWallR * 1.25f) / speed) * fs;
            targetWallGainL[s]  = latBase / (1.0f + distWallL * 0.25f);
            targetWallGainR[s]  = latBase / (1.0f + distWallR * 0.25f);

            float pan = 0.0f;
            if (isFarShift && s == 2)
                pan = std::clamp (cfg.micX[2] * 0.42f - 0.62f, -0.98f, 0.35f);
            else if (isFarShift && s == 3)
                pan = std::clamp (cfg.micX[3] * 0.42f + 0.62f, -0.35f, 0.98f);
            else
            {
                const float panScale = (s == 0) ? 0.55f : (s == 1 ? 0.75f : 0.94f);
                pan = std::clamp (cfg.micX[s] * panScale, -0.96f, 0.96f);
            }
            const float ang = (pan + 1.0f) * juce::MathConstants<float>::pi * 0.25f;
            targetPanL[s] = std::cos (ang) * 1.414f;
            targetPanR[s] = std::sin (ang) * 1.414f;

            targetDelay[s] = cfg.phaseSafe ? 0.0f : ((distMeters[s] / speed) * fs);
        }

        constexpr float targetSumNorm = 1.0f;

        const float proxDb = juce::jmap (std::clamp (distMeters[0], 0.5f, 2.5f), 0.5f, 2.5f, proxMaxDb, 0.0f);
        if (std::abs (proxDb - lastProxDb) > 0.05f)
        {
            mainProxShelf.setLowShelf (135.0f, proxDb);
            lastProxDb = proxDb;
        }

        const float centerY  = roomD * 0.35f;
        const float dCenterW = std::hypot (roomW, centerY);
        const float ceil2Z   = std::max (2.0f, 1.6f * roomH - srcHeightZ - micHeightZ);
        const float dWLR     = std::hypot (1.85f * roomW, centerY + 1.8f);
        const float dWRL     = std::hypot (1.85f * roomW, centerY + 2.2f);
        const float dWL_Ceil = std::hypot (dCenterW,        ceil2Z);
        const float dWR_Ceil = std::hypot (dCenterW + 0.4f, ceil2Z);

        std::array<float, 4> targetEr2Samples {
            (dWLR     / speed) * fs, (dWRL     / speed) * fs,
            (dWL_Ceil / speed) * fs, (dWR_Ceil / speed) * fs
        };

        const int numSamples = buffer.getNumSamples();

        if (! smoothInitialized)
        {
            smDelay = targetDelay; smPanL = targetPanL; smPanR = targetPanR;
            smGain = targetGain; smMicY = targetMicY;
            smDirWeight = targetDirWeight; smAmbWeight = targetAmbWeight;
            smWallDelayL = targetWallDelayL; smWallDelayR = targetWallDelayR;
            smWallGainL = targetWallGainL; smWallGainR = targetWallGainR;
            smStandEr = targetStandEr; smEr2Samples = targetEr2Samples;
            smSumNorm = targetSumNorm;
            smLowDb = targetLowDb; smMidDb = targetMidDb; smHighDb = targetHighDb;
            roomLowShelf.setLowShelf (lowFreq, smLowDb);
            roomMidPeak.setPeak (midFreq, smMidDb, midQ);
            roomHighShelf.setHighShelf (highFreq, smHighDb);
            smoothInitialized = true;
        }
        else
        {
            const float blockAlpha = 1.0f - std::exp (-static_cast<float> (numSamples) / (0.030f * fs));
            if (roomOrWallChanged || std::abs (targetLowDb - smLowDb) > 0.005f
                || std::abs (targetMidDb - smMidDb) > 0.005f || std::abs (targetHighDb - smHighDb) > 0.005f)
            {
                smLowDb  += blockAlpha * (targetLowDb  - smLowDb);
                smMidDb  += blockAlpha * (targetMidDb  - smMidDb);
                smHighDb += blockAlpha * (targetHighDb - smHighDb);
                if (std::abs (targetLowDb  - smLowDb)  <= 0.005f) smLowDb  = targetLowDb;
                if (std::abs (targetMidDb  - smMidDb)  <= 0.005f) smMidDb  = targetMidDb;
                if (std::abs (targetHighDb - smHighDb) <= 0.005f) smHighDb = targetHighDb;

                roomLowShelf.setLowShelf (lowFreq, smLowDb);
                roomMidPeak.setPeak (midFreq, smMidDb, midQ);
                roomHighShelf.setHighShelf (highFreq, smHighDb);
            }
        }

        const float pairW = std::clamp (cfg.pairSpread, 0.0f, 1.5f);
        const float polaritySign = cfg.phaseInvert ? -1.0f : 1.0f;

        const float airMax44 = (rIdx == 0) ? (wLive ? 0.44f : 0.58f) : (wLive ? 0.56f : 0.68f);
        const float airMaxCoeff     = std::pow (airMax44, srScale44k);
        const float pairAirMaxCoeff = std::pow (airMax44 * 0.90f, srScale44k);
        const float mainAirMaxCoeff = std::pow (0.30f, srScale44k);

        const float lfoIncL = juce::MathConstants<float>::twoPi * 0.37f / fs;
        const float lfoIncR = juce::MathConstants<float>::twoPi * 0.43f / fs;
        const float modDepthSamps = 0.00024f * fs;

        const float mainCloseAmbFloor = (rIdx == 0 && wLive) ? 0.09f : 0.02f;
        constexpr float reMicUnityMakeup = 1.14f;
        constexpr float twoPi = juce::MathConstants<float>::twoPi;
        const float oneMinusErDamp  = 1.0f - erDampCoeff;
        const float oneMinusEr2Damp = 1.0f - er2DampCoeff;
        const float oneMinusTransF  = 1.0f - transFastCoeff;
        const float oneMinusTransS  = 1.0f - transSlowCoeff;
        const float outGainSign     = polaritySign * reMicUnityMakeup;

        auto* left  = buffer.getWritePointer (0);
        auto* right = buffer.getWritePointer (1);
        float* erBufL = erStorage.data();
        float* erBufR = erBufL + erBufSize;

        // Deteccion granular por atril + ER2 (0 suavizado / clamps en atriles estacionarios!)
        const bool sumNormMoving = (std::abs (targetSumNorm - smSumNorm) > 1e-4f);
        if (! sumNormMoving) smSumNorm = targetSumNorm;

        bool er2Moving = false;
        for (size_t e2 = 0; e2 < 4; ++e2)
            if (std::abs (targetEr2Samples[e2] - smEr2Samples[e2]) > 1e-3f) { er2Moving = true; break; }
        if (! er2Moving) smEr2Samples = targetEr2Samples;

        std::array<bool, 4> standActive {
            (targetGain[0] > 0.0005f || smGain[0] > 0.0005f),
            (targetGain[1] > 0.0005f || smGain[1] > 0.0005f),
            (targetGain[2] > 0.0005f || smGain[2] > 0.0005f),
            (targetGain[3] > 0.0005f || smGain[3] > 0.0005f)
        };

        std::array<bool, 4> standMoving { false, false, false, false };
        for (size_t s = 0; s < 4; ++s)
        {
            if (! standActive[s])
            {
                smDelay[s] = targetDelay[s]; smPanL[s] = targetPanL[s]; smPanR[s] = targetPanR[s];
                smGain[s] = targetGain[s]; smMicY[s] = targetMicY[s];
                smDirWeight[s] = targetDirWeight[s]; smAmbWeight[s] = targetAmbWeight[s];
                smWallDelayL[s] = targetWallDelayL[s]; smWallDelayR[s] = targetWallDelayR[s];
                smWallGainL[s] = targetWallGainL[s]; smWallGainR[s] = targetWallGainR[s];
                smStandEr[s] = targetStandEr[s];
                continue;
            }
            const bool isFxParallelStand = (s == 1 && cfg.mic2DimMode)
                                        || ((s == 2 || s == 3) && isFarShift);
            bool mv = false;
            if (isFxParallelStand)
            {
                // En Dim D / MicroShift los retardos de sala no corren: sincroniza sus estados para 0 trabajo inutil
                smDelay[s]      = targetDelay[s];
                smWallDelayL[s] = targetWallDelayL[s];
                smWallDelayR[s] = targetWallDelayR[s];
                smStandEr[s]    = targetStandEr[s];
                mv = (std::abs (targetPanL[s] - smPanL[s]) > 1e-4f
                   || std::abs (targetPanR[s] - smPanR[s]) > 1e-4f
                   || std::abs (targetGain[s] - smGain[s]) > 1e-4f
                   || std::abs (targetMicY[s] - smMicY[s]) > 1e-4f);
            }
            else
            {
                mv = (std::abs (targetDelay[s]      - smDelay[s])      > 1e-3f
                   || std::abs (targetPanL[s]       - smPanL[s])       > 1e-4f
                   || std::abs (targetPanR[s]       - smPanR[s])       > 1e-4f
                   || std::abs (targetGain[s]       - smGain[s])       > 1e-4f
                   || std::abs (targetMicY[s]       - smMicY[s])       > 1e-4f
                   || std::abs (targetWallDelayL[s] - smWallDelayL[s]) > 1e-3f
                   || std::abs (targetWallDelayR[s] - smWallDelayR[s]) > 1e-3f);
                if (! mv)
                    for (size_t e = 0; e < 6; ++e)
                        if (std::abs (targetStandEr[s][e] - smStandEr[s][e]) > 1e-3f) { mv = true; break; }
            }

            standMoving[s] = mv;
            if (! mv)
            {
                smDelay[s] = targetDelay[s]; smPanL[s] = targetPanL[s]; smPanR[s] = targetPanR[s];
                smGain[s] = targetGain[s]; smMicY[s] = targetMicY[s];
                smDirWeight[s] = targetDirWeight[s]; smAmbWeight[s] = targetAmbWeight[s];
                smWallDelayL[s] = targetWallDelayL[s]; smWallDelayR[s] = targetWallDelayR[s];
                smWallGainL[s] = targetWallGainL[s]; smWallGainR[s] = targetWallGainR[s];
                smStandEr[s] = targetStandEr[s];
            }
        }

        const bool stand0Active   = standActive[0];
        const bool stand1Active   = standActive[1];
        const bool stand2Active   = standActive[2];
        const bool stand3Active   = standActive[3];

        const bool mic2RoomActive = (! cfg.mic2DimMode)  && stand1Active;
        const bool mic3RoomActive = (! isFarShift) && stand2Active;
        const bool mic4RoomActive = (! isFarShift) && stand3Active;
        const bool anyRoomAmbActive = mic2RoomActive || mic3RoomActive || mic4RoomActive;
        const bool needRoomFdn = anyRoomAmbActive
                              || (stand0Active && (targetMicY[0] > 0.04f || mainCloseAmbFloor > 0.01f));

        const bool dim2Active     = cfg.mic2DimMode  && stand1Active;
        const bool shift3Active   = isFarShift && stand2Active;
        const bool shift4Active   = isFarShift && stand3Active;
        const bool anyShiftActive = shift3Active || shift4Active;
        const bool anyFxActive    = dim2Active || anyShiftActive;

        const bool doPhaseSafe    = cfg.phaseSafe;
        const bool doMainStereo   = cfg.mainStereo;
        const bool doDeMud        = cfg.deMudOn;
        const bool doParPunch     = cfg.roomParallelPunch && (cfg.roomParallelAmt > 0.001f);
        const bool doMainParPunch = cfg.mainParallelPunch && (cfg.roomParallelAmt > 0.001f) && stand0Active;
        const float roomAtk       = std::clamp (cfg.roomAttack, 0.0f, 1.0f);
        const float atkRampSec    = 0.015f + std::pow (roomAtk, 1.30f) * 0.165f;
        const float atkRampInc    = 1.0f / (atkRampSec * fs);
        const float atkMinGain    = 1.0f - 0.88f * roomAtk;
        const int  srcMode        = cfg.sourceIdx;

        const bool doMic2Eq = stand1Active && mic2Eq.isActive();
        const bool doMic3Eq = stand2Active && mic3Eq.isActive();
        const bool doMic4Eq = stand3Active && mic4Eq.isActive();

        const bool captureMainTap = (mainTapOut != nullptr)
                                 && (cfg.modeIdx == 1)
                                 && (mainTapOut->getNumChannels() >= 2)
                                 && (mainTapOut->getNumSamples() >= numSamples);
        float* mainTapL = captureMainTap ? mainTapOut->getWritePointer (0) : nullptr;
        float* mainTapR = captureMainTap ? mainTapOut->getWritePointer (1) : nullptr;

        constexpr int kChunk = 64;
        const float maxErD = static_cast<float> (erBufSize > static_cast<size_t> (kChunk + 10) ? (erBufSize - kChunk - 6) : 4);

        for (size_t s = 0; s < 4; ++s)
        {
            targetDelay[s]      = std::clamp (targetDelay[s],      0.0f, maxErD);
            targetWallDelayL[s] = std::clamp (targetWallDelayL[s], 0.0f, maxErD);
            targetWallDelayR[s] = std::clamp (targetWallDelayR[s], 0.0f, maxErD);
            for (size_t e = 0; e < 6; ++e)
                targetStandEr[s][e] = std::clamp (targetStandEr[s][e], 0.0f, maxErD);
            if (! standMoving[s])
            {
                smDelay[s] = targetDelay[s]; smWallDelayL[s] = targetWallDelayL[s]; smWallDelayR[s] = targetWallDelayR[s];
                smStandEr[s] = targetStandEr[s];
            }
            else
            {
                smDelay[s] = std::clamp (smDelay[s], 0.0f, maxErD);
                smWallDelayL[s] = std::clamp (smWallDelayL[s], 0.0f, maxErD);
                smWallDelayR[s] = std::clamp (smWallDelayR[s], 0.0f, maxErD);
                for (size_t e = 0; e < 6; ++e)
                    smStandEr[s][e] = std::clamp (smStandEr[s][e], 0.0f, maxErD);
            }
        }
        for (size_t e2 = 0; e2 < 4; ++e2)
        {
            targetEr2Samples[e2] = std::clamp (targetEr2Samples[e2], 0.0f, maxErD);
            if (! er2Moving) smEr2Samples[e2] = targetEr2Samples[e2];
            else             smEr2Samples[e2] = std::clamp (smEr2Samples[e2], 0.0f, maxErD);
        }

        struct StaticTap { size_t dInt = 0; float frac = 0.0f; };
        auto makeTap = [maxErD] (float dSamps) noexcept -> StaticTap
        {
            const float d = std::clamp (dSamps, 0.0f, maxErD);
            const auto di = static_cast<size_t> (d);
            return { di, d - static_cast<float> (di) };
        };
        auto readTap = [lMask = erMask] (const float* buf, size_t wPos, StaticTap t) noexcept -> float
        {
            const size_t i0 = (wPos - t.dInt) & lMask;
            const size_t i1 = (i0 - 1) & lMask;
            return buf[i0] + t.frac * (buf[i1] - buf[i0]);
        };
        auto readTapHermite = [lMask = erMask] (const float* buf, size_t wPos, StaticTap t) noexcept -> float
        {
            if (t.dInt == 0)
            {
                const size_t i0 = wPos & lMask;
                const size_t i1 = (i0 - 1) & lMask;
                return buf[i0] + t.frac * (buf[i1] - buf[i0]);
            }
            const size_t i0  = (wPos - t.dInt) & lMask;
            const size_t im1 = (i0 + 1) & lMask;
            const size_t i1  = (i0 - 1) & lMask;
            const size_t i2  = (i1 - 1) & lMask;
            const float ym1 = buf[im1], y0 = buf[i0], y1 = buf[i1], y2 = buf[i2];
            const float c1 = 0.5f * (y1 - ym1);
            const float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
            const float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);
            return ((c3 * t.frac + c2) * t.frac + c1) * t.frac + y0;
        };
        auto readFracFast = [lMask = erMask] (const float* buf, size_t wPos, float d) noexcept -> float
        {
            if (d < 1.0f)
            {
                const float frac = std::max (0.0f, d);
                const size_t i0 = wPos & lMask;
                const size_t i1 = (i0 - 1) & lMask;
                return buf[i0] + frac * (buf[i1] - buf[i0]);
            }
            const auto dInt = static_cast<size_t> (d);
            const float t = d - static_cast<float> (dInt);
            const size_t i0  = (wPos - dInt) & lMask;
            const size_t im1 = (i0 + 1) & lMask;
            const size_t i1  = (i0 - 1) & lMask;
            const size_t i2  = (i1 - 1) & lMask;
            const float ym1 = buf[im1], y0 = buf[i0], y1 = buf[i1], y2 = buf[i2];
            const float c1 = 0.5f * (y1 - ym1);
            const float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
            const float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);
            return ((c3 * t + c2) * t + c1) * t + y0;
        };

        std::array<StaticTap, 4> stEr2Tap {};
        if (! er2Moving)
            for (size_t e2 = 0; e2 < 4; ++e2) stEr2Tap[e2] = makeTap (smEr2Samples[e2]);

        std::array<StaticTap, 4> stDelTap {}, stWallLTap {}, stWallRTap {};
        std::array<std::array<StaticTap, 6>, 4> stStandErTap {};
        std::array<float, 4> stG {}, stDirW {}, stAmbW {}, stAirC {}, stLatScale {};
        const float pairSideDirScale = juce::jmap (pairW, 0.0f, 1.5f, 0.50f, 1.25f);
        const bool isTransMono   = (srcMode == 9) && (cfg.translationModel == 5 || cfg.translationModel == 6 || ! doMainStereo);
        const bool isMonoSrcFold = (((srcMode == 0 || srcMode == 7 || srcMode == 8) && ! doMainStereo) || srcMode == 4 || srcMode == 6 || isTransMono);
        const bool isMonCrossSrc = (srcMode == 3);

        // Curva FX / WIDE calibrada:
        // 0.00..1.00 = apertura estereo natural preservando cuerpo coherente (0 granulacion)
        // 1.00..1.50 = activa PolyverseWiderStage (+W/-W 100% mono-safe!) en vez de vaciar el Mid!
        const float shMidBase  = doPhaseSafe ? 0.84f : 1.00f;
        const float shMidCarve = (pairW > 1.0f)
            ? juce::jmap (pairW, 1.0f, 1.5f, shMidBase, shMidBase * 0.72f)
            : juce::jmap (pairW, 0.0f, 1.0f, shMidBase * 1.08f, shMidBase);
        const float shWidth    = juce::jmap (pairW, 0.0f, 1.5f, 0.58f, 1.18f);
        const float fxWiderAmt = (pairW > 1.002f) ? std::clamp ((pairW - 1.0f) * 2.0f, 0.0f, 1.0f) : 0.0f;

        auto updateStandDerivedWeights = [&] (size_t s) noexcept
        {
            const float ys = smMicY[s];
            if (s == 0)
            {
                stG[0]        = smGain[0] * smDirWeight[0];
                stDirW[0]     = juce::jmap (ys, 0.0f, 1.0f, 0.98f, 0.34f);
                stAmbW[0]     = juce::jmap (ys, 0.0f, 1.0f, mainCloseAmbFloor, 0.68f) * smAmbWeight[0];
                stAirC[0]     = ys * mainAirMaxCoeff;
                stLatScale[0] = juce::jmap (ys, 0.0f, 1.0f, wLive ? 0.20f : 0.05f, 0.42f);
            }
            else if (s == 1)
            {
                stG[1]        = smGain[1] * 0.85f * smDirWeight[1];
                stDirW[1]     = juce::jmap (ys, 0.0f, 1.0f, 0.74f, 0.18f);
                stAmbW[1]     = juce::jmap (ys, 0.0f, 1.0f, 0.25f, 0.90f) * smAmbWeight[1];
                stAirC[1]     = juce::jmap (ys, 0.0f, 1.0f, 0.0f, pairAirMaxCoeff);
                stLatScale[1] = juce::jmap (ys, 0.0f, 1.0f, 0.32f, 1.10f);
            }
            else
            {
                stG[s]        = smGain[s] * 0.80f * smDirWeight[s];
                stDirW[s]     = juce::jmap (ys, 0.0f, 1.0f, 0.70f, 0.22f);
                stAmbW[s]     = juce::jmap (ys, 0.0f, 1.0f, 0.22f, 1.00f) * smAmbWeight[s];
                stAirC[s]     = juce::jmap (ys, 0.0f, 1.0f, 0.0f, airMaxCoeff);
                stLatScale[s] = juce::jmap (ys, 0.0f, 1.0f, 0.32f, 0.96f);
            }
        };

        for (size_t s = 0; s < 4; ++s)
        {
            if (! standActive[s]) continue;
            updateStandDerivedWeights (s);
            if (! standMoving[s])
            {
                stDelTap[s]   = makeTap (smDelay[s]);
                stWallLTap[s] = makeTap (smWallDelayL[s]);
                stWallRTap[s] = makeTap (smWallDelayR[s]);
                for (size_t e = 0; e < 6; ++e) stStandErTap[s][e] = makeTap (smStandEr[s][e]);
            }
        }

        const float chunkWeightAlpha = 1.0f - std::exp (-static_cast<float> (kChunk) / (0.030f * fs));
        alignas(16) float mainBufL[kChunk], mainBufR[kChunk];
        alignas(16) float ambBufL[kChunk],  ambBufR[kChunk];
        alignas(16) float fxBufL[kChunk],   fxBufR[kChunk];
        alignas(16) float mic2BufL[kChunk], mic2BufR[kChunk];
        alignas(16) float mic3Buf[kChunk],  mic3PanLG[kChunk], mic3PanRG[kChunk];
        alignas(16) float mic4Buf[kChunk],  mic4PanLG[kChunk], mic4PanRG[kChunk];
        alignas(16) float er2BufL[kChunk],  er2BufR[kChunk];
        alignas(16) float fdnInBufL[kChunk], fdnInBufR[kChunk];
        alignas(16) float fdnOutBufL[kChunk], fdnOutBufR[kChunk];
        alignas(16) float fdnRoomOutL[kChunk], fdnRoomOutR[kChunk];
        alignas(16) float fdnFarOutL[kChunk],  fdnFarOutR[kChunk];
        alignas(16) float dryRefBuf[kChunk], normBuf[kChunk];

        for (int offset = 0; offset < numSamples; offset += kChunk)
        {
            const int chunk = std::min (kChunk, numSamples - offset);
            const size_t chunkStartWp = erWritePos;

            // Fase 1: Escribir fuente en buffer ER + nube de 2do orden y entrada del FDN
            {
                size_t wp = chunkStartWp;
                float lSmEr2[4];
                if (er2Moving)
                    for (size_t e2 = 0; e2 < 4; ++e2) lSmEr2[e2] = smEr2Samples[e2];

                for (int k = 0; k < chunk; ++k)
                {
                    const int i = offset + k;
                    const float dryL = left[i];
                    const float dryR = right[i];
                    dryRefBuf[k] = 0.5f * (std::abs (dryL) + std::abs (dryR));

                    float srcL = dryL, srcR = dryR;
                    if (isMonoSrcFold)
                        srcL = srcR = 0.5f * (dryL + dryR);
                    else if (isMonCrossSrc)
                    {
                        srcL = dryL * 0.84f + dryR * 0.16f;
                        srcR = dryR * 0.84f + dryL * 0.16f;
                    }

                    erBufL[wp] = srcL;
                    erBufR[wp] = srcR;

                    if (needRoomFdn)
                    {
                        float r2_0L, r2_1R, r2_2L, r2_3R;
                        if (! er2Moving)
                        {
                            r2_0L = readTap (erBufL, wp, stEr2Tap[0]);
                            r2_1R = readTap (erBufR, wp, stEr2Tap[1]);
                            r2_2L = readTap (erBufL, wp, stEr2Tap[2]);
                            r2_3R = readTap (erBufR, wp, stEr2Tap[3]);
                        }
                        else
                        {
                            for (size_t e2 = 0; e2 < 4; ++e2)
                                lSmEr2[e2] += smoothCoeff * (targetEr2Samples[e2] - lSmEr2[e2]);
                            r2_0L = readFracFast (erBufL, wp, lSmEr2[0]);
                            r2_1R = readFracFast (erBufR, wp, lSmEr2[1]);
                            r2_2L = readFracFast (erBufL, wp, lSmEr2[2]);
                            r2_3R = readFracFast (erBufR, wp, lSmEr2[3]);
                        }

                        const float rawEr2L = (r2_0L * 0.34f + r2_1R * 0.24f + r2_2L * 0.28f) * wallRef2;
                        const float rawEr2R = (r2_1R * 0.34f + r2_0L * 0.24f + r2_3R * 0.28f) * wallRef2;

                        er2DampLpL = rawEr2L * oneMinusEr2Damp + er2DampLpL * er2DampCoeff;
                        er2DampLpR = rawEr2R * oneMinusEr2Damp + er2DampLpR * er2DampCoeff;
                        er2BufL[k]   = er2DampLpL;
                        er2BufR[k]   = er2DampLpR;
                        fdnInBufL[k] = srcL + er2DampLpL * 0.56f;
                        fdnInBufR[k] = srcR + er2DampLpR * 0.56f;
                    }
                    else
                    {
                        er2BufL[k] = er2BufR[k] = 0.0f;
                    }
                    wp = (wp + 1) & erMask;
                }
                if (er2Moving && needRoomFdn)
                    for (size_t e2 = 0; e2 < 4; ++e2) smEr2Samples[e2] = lSmEr2[e2];
            }

            // Fase 2: Difusor AllPass + Hadamard FDN SIMD Multi-Tap en bloque de 64 muestras!
            if (needRoomFdn)
            {
                roomDiffuser.processStereoBlock (fdnInBufL, fdnInBufR, chunk, roomDiffAmt);
                roomFdn.processBlockMultiTap (fdnInBufL, fdnInBufR,
                                              fdnOutBufL, fdnOutBufR,
                                              fdnRoomOutL, fdnRoomOutR,
                                              fdnFarOutL, fdnFarOutR, chunk);
            }
            else
            {
                const size_t clrBytes = static_cast<size_t> (chunk) * sizeof (float);
                std::memset (fdnOutBufL,  0, clrBytes);
                std::memset (fdnOutBufR,  0, clrBytes);
                std::memset (fdnRoomOutL, 0, clrBytes);
                std::memset (fdnRoomOutR, 0, clrBytes);
                std::memset (fdnFarOutL,  0, clrBytes);
                std::memset (fdnFarOutR,  0, clrBytes);
            }

            const float cAlpha = (chunk == kChunk) ? chunkWeightAlpha
                                                   : (1.0f - std::exp (-static_cast<float> (chunk) / (0.030f * fs)));
            for (size_t s = 0; s < 4; ++s)
            {
                if (! standActive[s] || ! standMoving[s]) continue;
                smMicY[s]      += cAlpha * (targetMicY[s]      - smMicY[s]);
                smDirWeight[s] += cAlpha * (targetDirWeight[s] - smDirWeight[s]);
                smAmbWeight[s] += cAlpha * (targetAmbWeight[s] - smAmbWeight[s]);
                smWallGainL[s] += cAlpha * (targetWallGainL[s] - smWallGainL[s]);
                smWallGainR[s] += cAlpha * (targetWallGainR[s] - smWallGainR[s]);
                updateStandDerivedWeights (s);
            }

            const bool mv0 = standMoving[0];
            const bool mv1 = standMoving[1];
            const bool mv2 = standMoving[2];
            const bool mv3 = standMoving[3];

            // Fase 3: Mezcla de los 4 atriles
            erWritePos = chunkStartWp;
            for (int k = 0; k < chunk; ++k)
            {
                if (sumNormMoving)
                    smSumNorm += smoothCoeff * (targetSumNorm - smSumNorm);

                lfoPhaseL += lfoIncL; if (lfoPhaseL >= twoPi) lfoPhaseL -= twoPi;
                lfoPhaseR += lfoIncR; if (lfoPhaseR >= twoPi) lfoPhaseR -= twoPi;

                normBuf[k] = smSumNorm * outGainSign;

                const size_t wp  = erWritePos;
                const float srcL = erBufL[wp];
                const float srcR = erBufR[wp];
                const float er2L = er2BufL[k];
                const float er2R = er2BufR[k];
                const float fdnL     = fdnOutBufL[k];
                const float fdnR     = fdnOutBufR[k];
                const float fdnRoomL = fdnRoomOutL[k];
                const float fdnRoomR = fdnRoomOutR[k];
                const float fdnFarL  = fdnFarOutL[k];
                const float fdnFarR  = fdnFarOutR[k];

                float mL = 0.0f, mR = 0.0f;
                float aL = 0.0f, aR = 0.0f;
                float fL = 0.0f, fR = 0.0f;

                // ATRIL 1: CLOSE / FOCUS
                if (stand0Active)
                {
                    if (mv0)
                    {
                        smDelay[0]      += smoothCoeff * (targetDelay[0]      - smDelay[0]);
                        smPanL[0]       += smoothCoeff * (targetPanL[0]       - smPanL[0]);
                        smPanR[0]       += smoothCoeff * (targetPanR[0]       - smPanR[0]);
                        smGain[0]       += smoothCoeff * (targetGain[0]       - smGain[0]);
                        smWallDelayL[0] += smoothCoeff * (targetWallDelayL[0] - smWallDelayL[0]);
                        smWallDelayR[0] += smoothCoeff * (targetWallDelayR[0] - smWallDelayR[0]);
                        if (needRoomFdn)
                            for (size_t e = 0; e < 6; ++e)
                                smStandEr[0][e] += smoothCoeff * (targetStandEr[0][e] - smStandEr[0][e]);
                    }

                    const float g            = mv0 ? (smGain[0] * smDirWeight[0]) : stG[0];
                    const float dirW         = stDirW[0];
                    const float ambW         = stAmbW[0];
                    const float mainAirCoeff = stAirC[0];
                    const float latScale     = stLatScale[0];

                    float dirL = mainProxShelf.processSample (0, mv0 ? readFracFast (erBufL, wp, smDelay[0]) : readTapHermite (erBufL, wp, stDelTap[0]));
                    float dirR = mainProxShelf.processSample (1, mv0 ? readFracFast (erBufR, wp, smDelay[0]) : readTapHermite (erBufR, wp, stDelTap[0]));

                    mainAirLpL = dirL * (1.0f - mainAirCoeff) + mainAirLpL * mainAirCoeff;
                    mainAirLpR = dirR * (1.0f - mainAirCoeff) + mainAirLpR * mainAirCoeff;
                    dirL = mainAirLpL; dirR = mainAirLpR;

                    const float latL = (mv0 ? readFracFast (erBufL, wp, smWallDelayL[0]) : readTap (erBufL, wp, stWallLTap[0])) * smWallGainL[0] * latScale;
                    const float latR = (mv0 ? readFracFast (erBufR, wp, smWallDelayR[0]) : readTap (erBufR, wp, stWallRTap[0])) * smWallGainR[0] * latScale;

                    float erCardL = 0.0f, erCardR = 0.0f;
                    if (needRoomFdn)
                    {
                        float rLW, rRW, rFlL, rFlR, rClL, rClR, rBkL, rBkR;
                        if (! mv0)
                        {
                            const auto& t0 = stStandErTap[0];
                            rLW  = readTap (erBufL, wp, t0[0]); rRW  = readTap (erBufR, wp, t0[1]);
                            rFlL = readTap (erBufL, wp, t0[2]); rFlR = readTap (erBufR, wp, t0[2]);
                            rClL = readTap (erBufL, wp, t0[3]); rClR = readTap (erBufR, wp, t0[3]);
                            rBkL = readTap (erBufL, wp, t0[4]); rBkR = readTap (erBufR, wp, t0[5]);
                        }
                        else
                        {
                            const auto& e0 = smStandEr[0];
                            rLW  = readFracFast (erBufL, wp, e0[0]); rRW  = readFracFast (erBufR, wp, e0[1]);
                            rFlL = readFracFast (erBufL, wp, e0[2]); rFlR = readFracFast (erBufR, wp, e0[2]);
                            rClL = readFracFast (erBufL, wp, e0[3]); rClR = readFracFast (erBufR, wp, e0[3]);
                            rBkL = readFracFast (erBufL, wp, e0[4]); rBkR = readFracFast (erBufR, wp, e0[5]);
                        }

                        const float erSideL = (rLW * 0.44f + rRW * 0.26f) * sideErGain;
                        const float erSideR = (rRW * 0.44f + rLW * 0.26f) * sideErGain;
                        const float erVertL = rFlL * 0.26f * floorErGain + rClR * 0.22f;
                        const float erVertR = rFlR * 0.26f * floorErGain + rClL * 0.22f;
                        const float erBackL = rBkL * 0.22f + rBkR * 0.14f;
                        const float erBackR = rBkR * 0.22f + rBkL * 0.14f;

                        const float rawC_L = (erSideL * 0.65f + erVertL * 0.85f + erBackL * 0.25f) * wallRef + er2L * 0.65f;
                        const float rawC_R = (erSideR * 0.65f + erVertR * 0.85f + erBackR * 0.25f) * wallRef + er2R * 0.65f;
                        standErLpL[0] = rawC_L * oneMinusErDamp + standErLpL[0] * erDampCoeff;
                        standErLpR[0] = rawC_R * oneMinusErDamp + standErLpR[0] * erDampCoeff;
                        erCardL = standErLpL[0];
                        erCardR = standErLpR[0];
                    }

                    float sL = dirL * dirW + latL + (erCardL * 0.70f + fdnL * 0.44f) * ambW;
                    float sR = dirR * dirW + latR + (erCardR * 0.70f + fdnR * 0.44f) * ambW;

                    if (! doMainStereo)
                        sL = sR = 0.5f * (sL + sR);

                    mL = sL * smPanL[0] * g;
                    mR = sR * smPanR[0] * g;
                }

                // ATRIL 2: DIMENSION D v2 (paralelo puro) vs ROOM PAIR (3D ER independientes)
                if (stand1Active)
                {
                    if (mv1)
                    {
                        smDelay[1]      += smoothCoeff * (targetDelay[1]      - smDelay[1]);
                        smPanL[1]       += smoothCoeff * (targetPanL[1]       - smPanL[1]);
                        smPanR[1]       += smoothCoeff * (targetPanR[1]       - smPanR[1]);
                        smGain[1]       += smoothCoeff * (targetGain[1]       - smGain[1]);
                        smWallDelayL[1] += smoothCoeff * (targetWallDelayL[1] - smWallDelayL[1]);
                        smWallDelayR[1] += smoothCoeff * (targetWallDelayR[1] - smWallDelayR[1]);
                        if (! cfg.mic2DimMode)
                            for (size_t e = 0; e < 6; ++e)
                                smStandEr[1][e] += smoothCoeff * (targetStandEr[1][e] - smStandEr[1][e]);
                    }

                    if (cfg.mic2DimMode)
                    {
                        float dL = 0.0f, dR = 0.0f;
                        mic2Dimension.processStereo (srcL, srcR, cfg.micX[1], smMicY[1], pairW, doPhaseSafe, dL, dR);
                        const float g = smGain[1] * 1.13f; // +3 dB makeup vs modos de sala
                        if (doMic2Eq)
                        {
                            mic2BufL[k] = dL * g;
                            mic2BufR[k] = dR * g;
                        }
                        else
                        {
                            fL += dL * g;
                            fR += dR * g;
                        }
                    }
                    else
                    {
                        const float g            = mv1 ? (smGain[1] * 0.85f * smDirWeight[1]) : stG[1];
                        const float dirW         = stDirW[1];
                        const float ambW         = stAmbW[1];
                        const float pairAirCoeff = stAirC[1];
                        const float latScale     = stLatScale[1];

                        float dirL = mv1 ? readFracFast (erBufL, wp, smDelay[1]) : readTapHermite (erBufL, wp, stDelTap[1]);
                        float dirR = mv1 ? readFracFast (erBufR, wp, smDelay[1]) : readTapHermite (erBufR, wp, stDelTap[1]);

                        airLpL = dirL * (1.0f - pairAirCoeff) + airLpL * pairAirCoeff;
                        airLpR = dirR * (1.0f - pairAirCoeff) + airLpR * pairAirCoeff;
                        dirL = airLpL; dirR = airLpR;

                        const float midDir  = 0.5f * (dirL + dirR);
                        const float sideDir = 0.5f * (dirL - dirR) * pairSideDirScale;
                        const float pL = (midDir + sideDir) * dirW;
                        const float pR = (midDir - sideDir) * dirW;

                        const float latL = (mv1 ? readFracFast (erBufL, wp, smWallDelayL[1]) : readTap (erBufL, wp, stWallLTap[1])) * smWallGainL[1] * latScale;
                        const float latR = (mv1 ? readFracFast (erBufR, wp, smWallDelayR[1]) : readTap (erBufR, wp, stWallRTap[1])) * smWallGainR[1] * latScale;

                        float rLW, rRW, rFlL, rFlR, rClL, rClR, rBkL, rBkR;
                        if (! mv1)
                        {
                            const auto& t1 = stStandErTap[1];
                            rLW  = readTap (erBufL, wp, t1[0]); rRW  = readTap (erBufR, wp, t1[1]);
                            rFlL = readTap (erBufL, wp, t1[2]); rFlR = readTap (erBufR, wp, t1[2]);
                            rClL = readTap (erBufL, wp, t1[3]); rClR = readTap (erBufR, wp, t1[3]);
                            rBkL = readTap (erBufL, wp, t1[4]); rBkR = readTap (erBufR, wp, t1[5]);
                        }
                        else
                        {
                            const auto& e1 = smStandEr[1];
                            rLW  = readFracFast (erBufL, wp, e1[0]); rRW  = readFracFast (erBufR, wp, e1[1]);
                            rFlL = readFracFast (erBufL, wp, e1[2]); rFlR = readFracFast (erBufR, wp, e1[2]);
                            rClL = readFracFast (erBufL, wp, e1[3]); rClR = readFracFast (erBufR, wp, e1[3]);
                            rBkL = readFracFast (erBufL, wp, e1[4]); rBkR = readFracFast (erBufR, wp, e1[5]);
                        }

                        const float erSideL = (rLW * 0.44f + rRW * 0.26f) * sideErGain;
                        const float erSideR = (rRW * 0.44f + rLW * 0.26f) * sideErGain;
                        const float erVertL = rFlL * 0.26f * floorErGain + rClR * 0.22f;
                        const float erVertR = rFlR * 0.26f * floorErGain + rClL * 0.22f;
                        const float erBackL = rBkL * 0.22f + rBkR * 0.14f;
                        const float erBackR = rBkR * 0.22f + rBkL * 0.14f;

                        const float rawF8_L = (erSideL * 1.25f + erVertL * 0.45f + erBackL * 0.80f) * wallRef + er2L * 1.05f;
                        const float rawF8_R = (erSideR * 1.25f + erVertR * 0.45f + erBackR * 0.80f) * wallRef + er2R * 1.05f;
                        standErLpL[1] = rawF8_L * oneMinusErDamp + standErLpL[1] * erDampCoeff;
                        standErLpR[1] = rawF8_R * oneMinusErDamp + standErLpR[1] * erDampCoeff;

                        float rL = latL + (standErLpL[1] * 0.76f + fdnRoomL * 0.88f) * ambW;
                        float rR = latR + (standErLpR[1] * 0.76f + fdnRoomR * 0.88f) * ambW;

                        if (doPhaseSafe)
                        {
                            rL = pairDecorL2.processSample (pairDecorL.processSample (midPhaseHpf.processSample (0, rL)));
                            rR = pairDecorR2.processSample (pairDecorR.processSample (midPhaseHpf.processSample (1, rR)));
                        }

                        const float rMid  = 0.5f * (rL + rR);
                        const float rSide = 0.5f * (rL - rR) * pairW;
                        const float m2L = (pL + rMid + rSide) * smPanL[1] * g;
                        const float m2R = (pR + rMid - rSide) * smPanR[1] * g;
                        if (doMic2Eq)
                        {
                            mic2BufL[k] = m2L;
                            mic2BufR[k] = m2R;
                        }
                        else
                        {
                            aL += m2L;
                            aR += m2R;
                        }
                    }
                }

                // ATRILES 3 Y 4: MICROSHIFT v2 (paralelo puro) vs FAR ROOM (3D ER independientes)
                if (isFarShift)
                {
                    if (anyShiftActive)
                    {
                        if (mv2)
                        {
                            smPanL[2] += smoothCoeff * (targetPanL[2] - smPanL[2]);
                            smPanR[2] += smoothCoeff * (targetPanR[2] - smPanR[2]);
                            smGain[2] += smoothCoeff * (targetGain[2] - smGain[2]);
                        }
                        if (mv3)
                        {
                            smPanL[3] += smoothCoeff * (targetPanL[3] - smPanL[3]);
                            smPanR[3] += smoothCoeff * (targetPanR[3] - smPanR[3]);
                            smGain[3] += smoothCoeff * (targetGain[3] - smGain[3]);
                        }

                        farMicroShift.pushInput (srcL, srcR);
                        float sh3 = 0.0f, sh4 = 0.0f;
                        farMicroShift.processStands (cfg.micX[2], smMicY[2], shift3Active, sh3,
                                                     cfg.micX[3], smMicY[3], shift4Active, sh4, doPhaseSafe, curFarMode);

                        // Si hay EQ en Mic 3 o Mic 4, acumulamos por separado y aplicamos EQ + M/S al final del chunk!
                        if (doMic3Eq || doMic4Eq)
                        {
                            mic3Buf[k]   = shift3Active ? sh3 : 0.0f;
                            mic3PanLG[k] = shift3Active ? (smPanL[2] * smGain[2] * 1.05f) : 0.0f;
                            mic3PanRG[k] = shift3Active ? (smPanR[2] * smGain[2] * 1.05f) : 0.0f;
                            mic4Buf[k]   = shift4Active ? sh4 : 0.0f;
                            mic4PanLG[k] = shift4Active ? (smPanL[3] * smGain[3] * 1.05f) : 0.0f;
                            mic4PanRG[k] = shift4Active ? (smPanR[3] * smGain[3] * 1.05f) : 0.0f;
                        }
                        else
                        {
                            float sL = 0.0f, sR = 0.0f;
                            if (shift3Active)
                            {
                                const float g3 = smGain[2] * 1.05f; // +3 dB makeup vs modos de sala
                                sL += sh3 * smPanL[2] * g3;
                                sR += sh3 * smPanR[2] * g3;
                            }
                            if (shift4Active)
                            {
                                const float g4 = smGain[3] * 1.05f; // +3 dB makeup vs modos de sala
                                sL += sh4 * smPanL[3] * g4;
                                sR += sh4 * smPanR[3] * g4;
                            }

                            const float shMid  = 0.5f * (sL + sR) * shMidCarve;
                            const float shSide = 0.5f * (sL - sR) * shWidth;
                            fL += (shMid + shSide);
                            fR += (shMid - shSide);
                        }
                    }
                }
                else
                {
                    if (stand2Active)
                    {
                        if (mv2)
                        {
                            smDelay[2]      += smoothCoeff * (targetDelay[2]      - smDelay[2]);
                            smPanL[2]       += smoothCoeff * (targetPanL[2]       - smPanL[2]);
                            smPanR[2]       += smoothCoeff * (targetPanR[2]       - smPanR[2]);
                            smGain[2]       += smoothCoeff * (targetGain[2]       - smGain[2]);
                            smWallDelayL[2] += smoothCoeff * (targetWallDelayL[2] - smWallDelayL[2]);
                            smWallDelayR[2] += smoothCoeff * (targetWallDelayR[2] - smWallDelayR[2]);
                            for (size_t e = 0; e < 6; ++e)
                                smStandEr[2][e] += smoothCoeff * (targetStandEr[2][e] - smStandEr[2][e]);
                        }

                        const float g           = mv2 ? (smGain[2] * 0.80f * smDirWeight[2]) : stG[2];
                        const float farDirW     = stDirW[2];
                        const float farAmbW     = stAmbW[2];
                        const float farAirCoeff = stAirC[2];
                        const float latScale    = stLatScale[2];

                        float dirMonoL;
                        if (! mv2 && doPhaseSafe)
                            dirMonoL = 0.65f * readTapHermite (erBufL, wp, stDelTap[2]) + 0.35f * readTapHermite (erBufR, wp, stDelTap[2]);
                        else
                        {
                            const float modL = doPhaseSafe ? 0.0f : (AnalogDspFast::fastSin (lfoPhaseL) * modDepthSamps);
                            const float dFarL = std::clamp (smDelay[2] + modL, 0.0f, maxErD);
                            dirMonoL = 0.65f * readFracFast (erBufL, wp, dFarL) + 0.35f * readFracFast (erBufR, wp, dFarL);
                        }
                        farAirLpL = dirMonoL * (1.0f - farAirCoeff) + farAirLpL * farAirCoeff;
                        dirMonoL = farAirLpL;

                        float latL, erSide2, erVert2, erBack2;
                        if (! mv2)
                        {
                            latL = (readTap (erBufL, wp, stWallLTap[2]) * smWallGainL[2]
                                  + readTap (erBufR, wp, stWallRTap[2]) * smWallGainR[2] * 0.50f) * latScale;
                            const auto& t2 = stStandErTap[2];
                            erSide2 = (readTap (erBufL, wp, t2[0]) * 0.44f + readTap (erBufR, wp, t2[1]) * 0.26f) * sideErGain;
                            erVert2 = readTap (erBufL, wp, t2[2]) * 0.26f * floorErGain + readTap (erBufR, wp, t2[3]) * 0.22f;
                            erBack2 = readTap (erBufL, wp, t2[4]) * 0.22f + readTap (erBufR, wp, t2[5]) * 0.14f;
                        }
                        else
                        {
                            latL = (readFracFast (erBufL, wp, smWallDelayL[2]) * smWallGainL[2]
                                  + readFracFast (erBufR, wp, smWallDelayR[2]) * smWallGainR[2] * 0.50f) * latScale;
                            const auto& e2 = smStandEr[2];
                            erSide2 = (readFracFast (erBufL, wp, e2[0]) * 0.44f + readFracFast (erBufR, wp, e2[1]) * 0.26f) * sideErGain;
                            erVert2 = readFracFast (erBufL, wp, e2[2]) * 0.26f * floorErGain + readFracFast (erBufR, wp, e2[3]) * 0.22f;
                            erBack2 = readFracFast (erBufL, wp, e2[4]) * 0.22f + readFracFast (erBufR, wp, e2[5]) * 0.14f;
                        }
                        const float rawEr2 = (erSide2 + erVert2 + erBack2) * wallRef + er2L;
                        standErLpL[2] = rawEr2 * oneMinusErDamp + standErLpL[2] * erDampCoeff;

                        const float rL = latL + (standErLpL[2] * 0.74f + fdnFarL * 0.92f) * farAmbW;
                        float capsuleL = dirMonoL * farDirW + rL;

                        if (doPhaseSafe)
                            capsuleL = farLDecor2.processSample (farLDecor.processSample (airPhaseHpf.processSample (0, capsuleL)));

                        if (doMic3Eq)
                        {
                            mic3Buf[k]   = capsuleL;
                            mic3PanLG[k] = smPanL[2] * g;
                            mic3PanRG[k] = smPanR[2] * g;
                        }
                        else
                        {
                            aL += capsuleL * smPanL[2] * g;
                            aR += capsuleL * smPanR[2] * g;
                        }
                    }

                    if (stand3Active)
                    {
                        if (mv3)
                        {
                            smDelay[3]      += smoothCoeff * (targetDelay[3]      - smDelay[3]);
                            smPanL[3]       += smoothCoeff * (targetPanL[3]       - smPanL[3]);
                            smPanR[3]       += smoothCoeff * (targetPanR[3]       - smPanR[3]);
                            smGain[3]       += smoothCoeff * (targetGain[3]       - smGain[3]);
                            smWallDelayL[3] += smoothCoeff * (targetWallDelayL[3] - smWallDelayL[3]);
                            smWallDelayR[3] += smoothCoeff * (targetWallDelayR[3] - smWallDelayR[3]);
                            for (size_t e = 0; e < 6; ++e)
                                smStandEr[3][e] += smoothCoeff * (targetStandEr[3][e] - smStandEr[3][e]);
                        }

                        const float g           = mv3 ? (smGain[3] * 0.80f * smDirWeight[3]) : stG[3];
                        const float farDirW     = stDirW[3];
                        const float farAmbW     = stAmbW[3];
                        const float farAirCoeff = stAirC[3];
                        const float latScale    = stLatScale[3];

                        float dirMonoR;
                        if (! mv3 && doPhaseSafe)
                            dirMonoR = 0.35f * readTapHermite (erBufL, wp, stDelTap[3]) + 0.65f * readTapHermite (erBufR, wp, stDelTap[3]);
                        else
                        {
                            const float modR = doPhaseSafe ? 0.0f : (AnalogDspFast::fastSin (lfoPhaseR) * modDepthSamps);
                            const float dFarR = std::clamp (smDelay[3] + modR, 0.0f, maxErD);
                            dirMonoR = 0.35f * readFracFast (erBufL, wp, dFarR) + 0.65f * readFracFast (erBufR, wp, dFarR);
                        }
                        farAirLpR = dirMonoR * (1.0f - farAirCoeff) + farAirLpR * farAirCoeff;
                        dirMonoR = farAirLpR;

                        float latR, erSide3, erVert3, erBack3;
                        if (! mv3)
                        {
                            latR = (readTap (erBufR, wp, stWallRTap[3]) * smWallGainR[3]
                                  + readTap (erBufL, wp, stWallLTap[3]) * smWallGainL[3] * 0.50f) * latScale;
                            const auto& t3 = stStandErTap[3];
                            erSide3 = (readTap (erBufR, wp, t3[1]) * 0.44f + readTap (erBufL, wp, t3[0]) * 0.26f) * sideErGain;
                            erVert3 = readTap (erBufR, wp, t3[2]) * 0.26f * floorErGain + readTap (erBufL, wp, t3[3]) * 0.22f;
                            erBack3 = readTap (erBufR, wp, t3[5]) * 0.22f + readTap (erBufL, wp, t3[4]) * 0.14f;
                        }
                        else
                        {
                            latR = (readFracFast (erBufR, wp, smWallDelayR[3]) * smWallGainR[3]
                                  + readFracFast (erBufL, wp, smWallDelayL[3]) * smWallGainL[3] * 0.50f) * latScale;
                            const auto& e3 = smStandEr[3];
                            erSide3 = (readFracFast (erBufR, wp, e3[1]) * 0.44f + readFracFast (erBufL, wp, e3[0]) * 0.26f) * sideErGain;
                            erVert3 = readFracFast (erBufR, wp, e3[2]) * 0.26f * floorErGain + readFracFast (erBufL, wp, e3[3]) * 0.22f;
                            erBack3 = readFracFast (erBufR, wp, e3[5]) * 0.22f + readFracFast (erBufL, wp, e3[4]) * 0.14f;
                        }
                        const float rawEr3 = (erSide3 + erVert3 + erBack3) * wallRef + er2R;
                        standErLpR[3] = rawEr3 * oneMinusErDamp + standErLpR[3] * erDampCoeff;

                        const float rR = latR + (standErLpR[3] * 0.74f + fdnFarR * 0.92f) * farAmbW;
                        float capsuleR = dirMonoR * farDirW + rR;

                        if (doPhaseSafe)
                            capsuleR = farRDecor2.processSample (farRDecor.processSample (deccaPhaseHpf.processSample (1, capsuleR)));

                        if (doMic4Eq)
                        {
                            mic4Buf[k]   = capsuleR;
                            mic4PanLG[k] = smPanL[3] * g;
                            mic4PanRG[k] = smPanR[3] * g;
                        }
                        else
                        {
                            aL += capsuleR * smPanL[3] * g;
                            aR += capsuleR * smPanR[3] * g;
                        }
                    }
                }

                mainBufL[k] = mL;
                mainBufR[k] = mR;
                ambBufL[k]  = aL;
                ambBufR[k]  = aR;
                fxBufL[k]   = fL;
                fxBufR[k]   = fR;

                erWritePos = (wp + 1) & erMask;
            }

            // Aplicar EQ independiente de Mic 2 (tanto en ROOM PAIR como en DIM D!)
            if (doMic2Eq)
            {
                mic2Eq.processStereoBlock (mic2BufL, mic2BufR, chunk);
                if (cfg.mic2DimMode)
                {
                    for (int k = 0; k < chunk; ++k)
                    {
                        fxBufL[k] += mic2BufL[k];
                        fxBufR[k] += mic2BufR[k];
                    }
                }
                else
                {
                    for (int k = 0; k < chunk; ++k)
                    {
                        ambBufL[k] += mic2BufL[k];
                        ambBufR[k] += mic2BufR[k];
                    }
                }
            }

            // Aplicar EQ independiente de Mic 3 y Mic 4 (tanto en FAR ROOM como en MICROSHIFT!)
            if (isFarShift)
            {
                if (anyShiftActive && (doMic3Eq || doMic4Eq))
                {
                    if (doMic3Eq && shift3Active)
                        mic3Eq.processMonoBlock (mic3Buf, chunk);
                    if (doMic4Eq && shift4Active)
                        mic4Eq.processMonoBlock (mic4Buf, chunk);

                    for (int k = 0; k < chunk; ++k)
                    {
                        const float sL = mic3Buf[k] * mic3PanLG[k] + mic4Buf[k] * mic4PanLG[k];
                        const float sR = mic3Buf[k] * mic3PanRG[k] + mic4Buf[k] * mic4PanRG[k];
                        const float shMid  = 0.5f * (sL + sR) * shMidCarve;
                        const float shSide = 0.5f * (sL - sR) * shWidth;
                        fxBufL[k] += shMid + shSide;
                        fxBufR[k] += shMid - shSide;
                    }
                }
            }
            else
            {
                if (doMic3Eq)
                {
                    mic3Eq.processMonoBlock (mic3Buf, chunk);
                    for (int k = 0; k < chunk; ++k)
                    {
                        const float c = mic3Buf[k];
                        ambBufL[k] += c * mic3PanLG[k];
                        ambBufR[k] += c * mic3PanRG[k];
                    }
                }
                if (doMic4Eq)
                {
                    mic4Eq.processMonoBlock (mic4Buf, chunk);
                    for (int k = 0; k < chunk; ++k)
                    {
                        const float c = mic4Buf[k];
                        ambBufL[k] += c * mic4PanLG[k];
                        ambBufR[k] += c * mic4PanRG[k];
                    }
                }
            }

            // Ensanche estilo Polyverse Wider 2.0 (100% mono-safe, 0 granulacion!) cuando FX/WIDE > 1.00
            if (anyFxActive && fxWiderAmt > 0.001f)
                fxWiderStage.processStereoBlock (fxBufL, fxBufR, chunk, fxWiderAmt);

            // DE-MUD sutil en Dim D / MicroShift cuando esta activo
            if (anyFxActive && doDeMud)
                fxDeMudDip.processStereoBlock (fxBufL, fxBufR, chunk);

            // STAGE ATTACK: fade-in real sobre Mics 2-4 (tanto Room como FX paralelos) llegando a 1.000 exacto!
            if (roomAtk > 0.002f && (anyRoomAmbActive || anyFxActive))
            {
                float lFast = atkFastEnv, lSlow = atkSlowEnv;
                float lPos  = atkFadePos, lGain = atkSmGain;
                bool  lArm  = atkArmed;

                const float lFAtk = atkFastCoeff, lFRel = atkFastRelCoeff;
                const float lSAtk = atkSlowCoeff, lSRel = atkSlowRelCoeff;
                const float lDipC = atkDipSmCoeff, lInc = atkRampInc, lMin = atkMinGain;

                for (int k = 0; k < chunk; ++k)
                {
                    const float x = dryRefBuf[k];
                    lFast += ((x > lFast) ? lFAtk : lFRel) * (x - lFast);
                    lSlow += ((x > lSlow) ? lSAtk : lSRel) * (x - lSlow);

                    if (lArm)
                    {
                        if (lFast > 0.012f && lFast > lSlow * 1.55f + 0.008f)
                        {
                            lPos = 0.0f;
                            lArm = false;
                        }
                    }
                    else if (lFast <= lSlow * 1.12f + 0.004f)
                    {
                        lArm = true;
                    }

                    if (lPos < 1.0f)
                        lPos = std::min (1.0f, lPos + lInc);

                    const float curve   = lPos * lPos * (3.0f - 2.0f * lPos);
                    const float targetG = lMin + (1.0f - lMin) * curve;
                    lGain = (targetG < lGain) ? (lGain + lDipC * (targetG - lGain)) : targetG;

                    if (anyRoomAmbActive) { ambBufL[k] *= lGain; ambBufR[k] *= lGain; }
                    if (anyFxActive)      { fxBufL[k]  *= lGain; fxBufR[k]  *= lGain; }
                }

                atkFastEnv = lFast; atkSlowEnv = lSlow;
                atkFadePos = lPos;  atkSmGain  = lGain;
                atkArmed   = lArm;
            }
            else if (roomAtk <= 0.002f)
            {
                atkFadePos = 1.0f;
                atkSmGain  = 1.0f;
                atkArmed   = true;
            }

            // GROOVE / PULSE (+STAGE): bombea Mics 2-4 clavado al BPM dejando 1:CLOSE 100% firme al frente!
            if (anyRoomAmbActive || anyFxActive)
            {
                const double safeBpm = std::clamp (cfg.hostBpm, 55.0, 220.0);
                const double bps     = safeBpm / (60.0 * sr);
                double beatCur = cfg.isPlaying ? (cfg.ppqPosition + bps * static_cast<double> (offset)) : stageFreeBeatPos;

                if (cfg.pulseStageOn && cfg.pulseDepth > 0.002f)
                {
                    float gP = smStagePulseGain;
                    const float pSm = stagePulseSmoothCoeff;
                    for (int k = 0; k < chunk; ++k)
                    {
                        const float tgt = GroovePulseMath::computeGain (cfg.pulsePattern, cfg.pulseDepth, beatCur);
                        gP += pSm * (tgt - gP);
                        if (anyRoomAmbActive) { ambBufL[k] *= gP; ambBufR[k] *= gP; }
                        if (anyFxActive)      { fxBufL[k]  *= gP; fxBufR[k]  *= gP; }
                        beatCur += bps;
                    }
                    smStagePulseGain = gP;
                    if (! cfg.isPlaying) stageFreeBeatPos = std::fmod (beatCur, 4.0);
                }
                else if (std::abs (smStagePulseGain - 1.0f) > 1e-4f)
                {
                    float gP = smStagePulseGain;
                    const float pSm = stagePulseSmoothCoeff;
                    for (int k = 0; k < chunk; ++k)
                    {
                        gP += pSm * (1.0f - gP);
                        if (anyRoomAmbActive) { ambBufL[k] *= gP; ambBufR[k] *= gP; }
                        if (anyFxActive)      { fxBufL[k]  *= gP; fxBufR[k]  *= gP; }
                    }
                    smStagePulseGain = gP;
                }
                else
                {
                    smStagePulseGain = 1.0f;
                    if (! cfg.isPlaying) stageFreeBeatPos = std::fmod (beatCur + bps * static_cast<double> (chunk), 4.0);
                }
            }

            if (anyRoomAmbActive)
            {
                for (int k = 0; k < chunk; ++k)
                {
                    const float absL = std::abs (ambBufL[k]);
                    const float absR = std::abs (ambBufR[k]);
                    ambTransFastL = transFastCoeff * absL + oneMinusTransF * ambTransFastL;
                    ambTransSlowL = transSlowCoeff * absL + oneMinusTransS * ambTransSlowL;
                    ambTransFastR = transFastCoeff * absR + oneMinusTransF * ambTransFastR;
                    ambTransSlowR = transSlowCoeff * absR + oneMinusTransS * ambTransSlowR;

                    ambBufL[k] /= (1.0f + std::max (0.0f, ambTransFastL - ambTransSlowL) * 1.45f);
                    ambBufR[k] /= (1.0f + std::max (0.0f, ambTransFastR - ambTransSlowR) * 1.45f);
                }

                roomCleaner.processStereoBlock (ambBufL, ambBufR, dryRefBuf, chunk);

                ambMicVoice.processStereoBlock      (ambBufL, ambBufR, chunk);
                roomSubHpf.processStereoBlock       (ambBufL, ambBufR, chunk);
                roomBoomDip.processStereoBlock      (ambBufL, ambBufR, chunk);
                roomLowShelf.processStereoBlock     (ambBufL, ambBufR, chunk);
                roomMidPeak.processStereoBlock      (ambBufL, ambBufR, chunk);
                roomHighShelf.processStereoBlock    (ambBufL, ambBufR, chunk);
                roomAirTailShelf.processStereoBlock (ambBufL, ambBufR, chunk);

                if (doDeMud)
                {
                    deMudHpf.processStereoBlock (ambBufL, ambBufR, chunk);
                    deMudDip.processStereoBlock (ambBufL, ambBufR, chunk);
                }

                if (doParPunch)
                    roomPunchComp.processParallelPunchBlock (ambBufL, ambBufR, chunk, cfg.roomParallelAmt);
            }

            if (doMainParPunch)
                mainParComp.processParallelPunchBlock (mainBufL, mainBufR, chunk, cfg.roomParallelAmt);

            if (anyRoomAmbActive)
            {
                if (captureMainTap)
                {
                    for (int k = 0; k < chunk; ++k)
                    {
                        const float sc = normBuf[k];
                        mainTapL[offset + k] = mainBufL[k] * sc;
                        mainTapR[offset + k] = mainBufR[k] * sc;
                        left[offset + k]     = (mainBufL[k] + ambBufL[k] + fxBufL[k]) * sc;
                        right[offset + k]    = (mainBufR[k] + ambBufR[k] + fxBufR[k]) * sc;
                    }
                }
                else
                {
                    for (int k = 0; k < chunk; ++k)
                    {
                        const float sc = normBuf[k];
                        left[offset + k]  = (mainBufL[k] + ambBufL[k] + fxBufL[k]) * sc;
                        right[offset + k] = (mainBufR[k] + ambBufR[k] + fxBufR[k]) * sc;
                    }
                }
            }
            else
            {
                if (captureMainTap)
                {
                    for (int k = 0; k < chunk; ++k)
                    {
                        const float sc = normBuf[k];
                        mainTapL[offset + k] = mainBufL[k] * sc;
                        mainTapR[offset + k] = mainBufR[k] * sc;
                        left[offset + k]     = (mainBufL[k] + fxBufL[k]) * sc;
                        right[offset + k]    = (mainBufR[k] + fxBufR[k]) * sc;
                    }
                }
                else
                {
                    for (int k = 0; k < chunk; ++k)
                    {
                        const float sc = normBuf[k];
                        left[offset + k]  = (mainBufL[k] + fxBufL[k]) * sc;
                        right[offset + k] = (mainBufR[k] + fxBufR[k]) * sc;
                    }
                }
            }
        }
    }

private:
    void resetRoomScalarStates() noexcept
    {
        erWritePos = 0;
        smoothInitialized = false;
        smSumNorm = 1.0f;
        pairDecorL.reset(); pairDecorL2.reset(); pairDecorR.reset(); pairDecorR2.reset();
        farLDecor.reset(); farLDecor2.reset(); farRDecor.reset(); farRDecor2.reset();
        ambMicVoice.reset();
        mic2Eq.reset(); mic3Eq.reset(); mic4Eq.reset();
        roomCleaner.reset();
        mic2Dimension.reset();
        farMicroShift.reset();
        fxWiderStage.reset();
        roomPunchComp.reset();
        mainParComp.reset();
        midPhaseHpf.reset(); airPhaseHpf.reset(); deccaPhaseHpf.reset();
        mainProxShelf.reset();
        roomLowShelf.reset(); roomMidPeak.reset(); roomHighShelf.reset(); roomAirTailShelf.reset();
        roomBoomDip.reset(); roomSubHpf.reset();
        deMudHpf.reset(); deMudDip.reset(); fxDeMudDip.reset();
        mainAirLpL = mainAirLpR = 0.0f;
        airLpL = airLpR = 0.0f;
        farAirLpL = farAirLpR = 0.0f;
        standErLpL.fill (0.0f);
        standErLpR.fill (0.0f);
        er2DampLpL = er2DampLpR = 0.0f;
        ambTransFastL = ambTransFastR = 0.0f;
        ambTransSlowL = ambTransSlowR = 0.0f;
        atkFastEnv = atkSlowEnv = 0.0f; atkFadePos = 1.0f; atkSmGain = 1.0f; atkArmed = true; smStagePulseGain = 1.0f; stageFreeBeatPos = 0.0;
    }

    void stepRoomProgressiveClear (size_t budget) noexcept
    {
        if (erClearCursor < erStorage.size())
        {
            const size_t n = std::min (budget, erStorage.size() - erClearCursor);
            std::memset (erStorage.data() + erClearCursor, 0, n * sizeof (float));
            erClearCursor += n;
            return;
        }
        roomDiffuser.stepProgressiveClear (budget);
        roomFdn.stepProgressiveClear (budget);
    }

    void ensureRoomCleared() noexcept
    {
        if (erClearCursor < erStorage.size())
        {
            std::memset (erStorage.data() + erClearCursor, 0, (erStorage.size() - erClearCursor) * sizeof (float));
            erClearCursor = erStorage.size();
        }
        roomDiffuser.ensureCleared();
        roomFdn.ensureCleared();
    }

    double sr = 44100.0;
    float srScale44k = 1.0f;
    size_t erBufSize = 16384, erMask = 16383, erWritePos = 0, erClearCursor = 0;
    std::vector<float> erStorage;

    float mainAirLpL = 0.0f, mainAirLpR = 0.0f;
    float airLpL = 0.0f, airLpR = 0.0f;
    float farAirLpL = 0.0f, farAirLpR = 0.0f;
    std::array<float, 4> standErLpL {}, standErLpR {};
    float er2DampLpL = 0.0f, er2DampLpR = 0.0f;

    float transFastCoeff = 0.01f, transSlowCoeff = 0.001f;
    float ambTransFastL = 0.0f, ambTransFastR = 0.0f;
    float ambTransSlowL = 0.0f, ambTransSlowR = 0.0f;
    float atkFastCoeff = 0.008f, atkFastRelCoeff = 0.001f;
    float atkSlowCoeff = 0.0007f, atkSlowRelCoeff = 0.00015f, atkDipSmCoeff = 0.007f;
    float atkFastEnv = 0.0f, atkSlowEnv = 0.0f;
    float atkFadePos = 1.0f, atkSmGain = 1.0f;
    bool  atkArmed   = true;
    float  stagePulseSmoothCoeff = 0.012f;
    float  smStagePulseGain      = 1.0f;
    double stageFreeBeatPos      = 0.0;

    float smLowDb = 0.0f, smMidDb = 0.0f, smHighDb = 0.0f;
    float smSumNorm = 1.0f;
    bool wasRoomActive = false;

    float lastProxDb = -99.0f;
    float lastAirTail = -1.0f;
    int lastRoomProfileIdx = -1;
    int lastRoomProfileWalls = -1;
    float lastRoomProfileAir = -1.0f;
    int lastPhaseSrcIdx = -1;
    bool lastMic2DimMode = false;
    int lastFarMode = 1;
    bool lastPhaseSafeState = true;
    bool lastDeMudState = false;

    float lfoPhaseL = 0.0f, lfoPhaseR = 1.5707963f;

    float smoothCoeff = 0.001f;
    bool smoothInitialized = false;
    std::array<float, 4> smDelay {}, smPanL {}, smPanR {}, smGain {}, smMicY {};
    std::array<float, 4> smDirWeight {}, smAmbWeight {};
    std::array<float, 4> smWallDelayL {}, smWallDelayR {}, smWallGainL {}, smWallGainR {};
    std::array<std::array<float, 6>, 4> smStandEr {};
    std::array<float, 4> smEr2Samples {};

    FirstOrderAllPass pairDecorL, pairDecorL2, pairDecorR, pairDecorR2;
    FirstOrderAllPass farLDecor, farLDecor2, farRDecor, farRDecor2;
    StereoAllPassDiffuserN<4> roomDiffuser;
    ModernTwoBandDeHarsh roomCleaner;
    Mic2DimensionStage mic2Dimension;
    FarDualMicroShift farMicroShift;
    PolyverseWiderStage fxWiderStage;
    StereoBiquad ambMicVoice;
    ModernChannelEq1x mic2Eq, mic3Eq, mic4Eq;
    StereoBiquad midPhaseHpf, airPhaseHpf, deccaPhaseHpf, mainProxShelf;
    StereoBiquad roomLowShelf, roomMidPeak, roomHighShelf, roomAirTailShelf;
    StereoBiquad roomBoomDip, roomSubHpf, deMudHpf, deMudDip, fxDeMudDip;
    ModernHadamardFDN roomFdn;
    ModernDynamicsStage roomPunchComp, mainParComp;
    ModernDelayAndChamber delayAndChamber;
};
