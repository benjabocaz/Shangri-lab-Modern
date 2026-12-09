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
#include <atomic>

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
// Difusor All-Pass Estereo Contiguo + Limpieza Progresiva en Bypass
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

private:
    double sr = 44100.0;
    std::vector<float> storage;
    std::array<size_t, NumStages> offL {}, offR {}, lenL {}, lenR {}, posL {}, posR {};
    size_t clearCursor = 0;
};

//==============================================================================
// Pre-Delay Estereo Ajustado al Milimetro (128 KB @ 48 kHz vs 512 KB DelayLine)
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
// Supresor Dinamico Liviano de 2 Bandas (v2.0 — Bloques en registros CPU)
// Controla suavemente: 1) Barro (~285 Hz) y 2) Sibilancia / Filo (~6.5 kHz)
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
// Mic2DimensionStage v3.0 (Roland SDD-320 BBD Real: Pre-Comp + Pre-Emph + Bucket Sat + Post-Exp)
//==============================================================================
class Mic2DimensionStage
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        const size_t needed = std::max<size_t> (256, static_cast<size_t> (sr * 0.025) + 16);
        bufSize = 1;
        while (bufSize < needed) bufSize <<= 1;
        mask = bufSize - 1;

        storage.assign (bufSize * 2, 0.0f);

        hpf.prepare (sr);       hpf.setHighPass     (155.0f, 0.7071f);
        preEmph.prepare (sr);   preEmph.setHighShelf(3400.0f,  2.8f);
        bbdClkLp.prepare (sr);  bbdClkLp.setLowPass (11600.0f, 0.74f);
        deEmph.prepare (sr);    deEmph.setHighShelf (3400.0f, -2.8f);

        smoothCoeff = 1.0f - std::exp (-1.0f / (0.025f * fs));
        compAtk     = 1.0f - std::exp (-1.0f / (0.0045f * fs));
        compRel     = 1.0f - std::exp (-1.0f / (0.0650f * fs));
        lfoInc      = juce::MathConstants<float>::twoPi * 0.42f / fs;
        baseDelayL  = 0.0062f * fs;
        baseDelayR  = 0.0094f * fs;

        reset();
    }

    void reset()
    {
        std::fill (storage.begin(), storage.end(), 0.0f);
        writePos = 0;
        hpf.reset(); preEmph.reset(); bbdClkLp.reset(); deEmph.reset();
        lfoPhase = 0.0f;
        smDepthY = 0.42f;
        smWidthX = 0.0f;
        compEnvL = compEnvR = 0.0f;
        smInit = false;
    }

    inline void processStereo (float inL, float inR, float mic2X, float mic2Y, float fxWidth,
                               float& outL, float& outR) noexcept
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

        constexpr float twoPi = juce::MathConstants<float>::twoPi;
        lfoPhase += lfoInc;
        if (lfoPhase >= twoPi) lfoPhase -= twoPi;

        const float mod = AnalogDspFast::fastSin (lfoPhase);
        const float modDepthSamps = juce::jmap (smDepthY, 0.0f, 1.0f, 0.00055f, 0.00210f) * fs;

        // 1. Pre-enfasis + Compresor NE570 2:1 antes de entrar al chip BBD
        const float fL = preEmph.processSample (0, hpf.processSample (0, inL));
        const float fR = preEmph.processSample (1, hpf.processSample (1, inR));

        const float absL = std::abs (fL);
        const float absR = std::abs (fR);
        compEnvL += ((absL > compEnvL) ? compAtk : compRel) * (absL - compEnvL);
        compEnvR += ((absR > compEnvR) ? compAtk : compRel) * (absR - compEnvR);

        constexpr float envFloor = 0.018f;
        const float compGainL = 1.0f / std::sqrt (compEnvL + envFloor);
        const float compGainR = 1.0f / std::sqrt (compEnvR + envFloor);

        float* bufL = storage.data();
        float* bufR = bufL + bufSize;
        bufL[writePos] = AnalogDspFast::fastTanh (fL * compGainL * 0.42f) / 0.42f;
        bufR[writePos] = AnalogDspFast::fastTanh (fR * compGainR * 0.42f) / 0.42f;

        // 2. Lectura BBD + filtro de reloj anti-alias (11.6 kHz) + saturacion de cubeta
        float tapL = bbdClkLp.processSample (0, readFrac (bufL, baseDelayL + mod * modDepthSamps));
        float tapR = bbdClkLp.processSample (1, readFrac (bufR, baseDelayR - mod * modDepthSamps));

        // 3. Expansor complementario 1:2 + De-enfasis (restaura dinamica con textura sedosa BBD)
        tapL = deEmph.processSample (0, tapL * std::sqrt (compEnvL + envFloor));
        tapR = deEmph.processSample (1, tapR * std::sqrt (compEnvR + envFloor));

        const float dimL =  0.76f * tapL - 0.34f * tapR;
        const float dimR = -0.34f * tapL + 0.76f * tapR;

        const float spread = juce::jmap (smWidthX, 0.0f, 1.0f, 0.72f, 1.48f)
                           * juce::jmap (std::clamp (fxWidth, 0.0f, 1.5f), 0.0f, 1.5f, 0.65f, 1.25f);
        const float mid  = 0.5f * (dimL + dimR);
        const float side = 0.5f * (dimL - dimR) * spread;

        outL = mid + side;
        outR = mid - side;

        writePos = (writePos + 1) & mask;
    }

private:
    inline float readFrac (const float* buf, float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 1.0f, static_cast<float> (bufSize - 4));
        const auto dInt = static_cast<size_t> (d);
        const float frac = d - static_cast<float> (dInt);
        const size_t idx0 = (writePos - dInt) & mask;
        const size_t idx1 = (idx0 - 1) & mask;
        return buf[idx0] + frac * (buf[idx1] - buf[idx0]);
    }

    double sr = 44100.0;
    size_t bufSize = 2048, mask = 2047, writePos = 0;
    std::vector<float> storage;
    StereoBiquad hpf, preEmph, bbdClkLp, deEmph;
    float smoothCoeff = 0.001f, compAtk = 0.005f, compRel = 0.0003f;
    float lfoInc = 0.00005f, lfoPhase = 0.0f;
    float baseDelayL = 270.0f, baseDelayR = 415.0f;
    float smDepthY = 0.42f, smWidthX = 0.0f;
    float compEnvL = 0.0f, compEnvR = 0.0f;
    bool smInit = false;
};

//==============================================================================
// FarDualMicroShift v3.0 (Pitch-Synchronous Correlation-Locked Splicing — Eventide/H3000 Smoothness)
// Busqueda de correlacion 2-etapas (Coarse+Fine) ejecutada SOLO al cruzar la frontera de grano (~0.05% CPU!)
//==============================================================================
class FarDualMicroShift
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        // Buffer de ~120 ms (8192 muestras @ 48 kHz = 64 KB) con margen amplio para lag de correlacion +-6.5 ms
        const size_t needed = std::max<size_t> (2048, static_cast<size_t> (sr * 0.120) + 256);
        bufSize = 1;
        while (bufSize < needed) bufSize <<= 1;
        mask = bufSize - 1;

        storage.assign (bufSize * 2, 0.0f);

        inHpf.prepare (sr); inHpf.setHighPass (210.0f, 0.7071f);
        inLpf.prepare (sr); inLpf.setLowPass  (14500.0f, 0.7071f);

        smoothCoeff    = 1.0f - std::exp (-1.0f / (0.025f * fs));
        grainWinSamps  = 0.036f * fs;
        invGrainWin    = 1.0f / grainWinSamps;
        safetyOffset4  = 0.0018f * fs;
        maxSearchSamps = std::min (320, std::max (64, static_cast<int> (0.0064f * fs)));
        corrWinSamps   = std::min (128, std::max (32, static_cast<int> (0.0024f * fs)));
        initLockAt     = static_cast<int> (0.085f * fs);

        lastSourceIdx = -1;
        reset();
    }

    void reset()
    {
        std::fill (storage.begin(), storage.end(), 0.0f);
        writePos = 0;
        inHpf.reset();
        inLpf.reset();
        grainPhase3 = 0.0f; prevPh3B = 0.5f; lag3A = 0.0f; lag3B = 0.0f;
        grainPhase4 = 0.5f; prevPh4B = 0.0f; lag4A = 0.0f; lag4B = 0.0f;
        sampleCounter = 0;
        didInitLock3 = didInitLock4 = false;
        smX3 = 0.52f; smY3 = 0.45f;
        smX4 = 0.52f; smY4 = 0.45f;
        lastCachedX3 = -1.0f;
        lastCachedX4 = -1.0f;
        smInit = false;
    }

    void setSourceFocus (int sourceIdx) noexcept
    {
        const int s = std::clamp (sourceIdx, 0, 6);
        if (s == lastSourceIdx) return;
        lastSourceIdx = s;

        float cutHz = 210.0f;
        switch (s)
        {
            case 0: cutHz = 210.0f; break;
            case 1: cutHz = 175.0f; break;
            case 2: cutHz = 170.0f; break;
            case 3: cutHz = 180.0f; break;
            case 4:
            case 5: cutHz = 185.0f; break;
            case 6: cutHz = 320.0f; break;
        }
        inHpf.setHighPass (cutHz, 0.7071f);
    }

    inline void pushInput (float inL, float inR) noexcept
    {
        const float fL = inLpf.processSample (0, inHpf.processSample (0, inL));
        const float fR = inLpf.processSample (1, inHpf.processSample (1, inR));
        float* ring3 = storage.data();
        float* ring4 = ring3 + bufSize;
        ring3[writePos] = 0.75f * fL + 0.25f * fR;
        ring4[writePos] = 0.25f * fL + 0.75f * fR;
    }

    inline void processStands (float mic3X, float mic3Y, bool active3, float& out3,
                               float mic4X, float mic4Y, bool active4, float& out4) noexcept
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
            lastCachedX3 = -1.0f;
            lastCachedX4 = -1.0f;
        }
        smX3 += smoothCoeff * (tx3 - smX3);
        smY3 += smoothCoeff * (ty3 - smY3);
        smX4 += smoothCoeff * (tx4 - smX4);
        smY4 += smoothCoeff * (ty4 - smY4);

        const float* ring3 = storage.data();
        const float* ring4 = ring3 + bufSize;
        if (sampleCounter <= initLockAt) ++sampleCounter;

        auto stepPitchSyncChannel = [this] (const float* buf, float& phA, float& prevPhB,
                                            float& lagA, float& lagB, bool& didInit,
                                            float inc, float baseDelay) noexcept -> float
        {
            phA += inc;
            bool wrappedA = false;
            if (phA < 0.0f)       { phA += 1.0f; wrappedA = true; }
            else if (phA >= 1.0f) { phA -= 1.0f; wrappedA = true; }

            const float phB = (phA >= 0.5f) ? (phA - 0.5f) : (phA + 0.5f);
            const bool wrappedB = (std::abs (phB - prevPhB) > 0.5f);
            prevPhB = phB;

            if (! didInit && sampleCounter >= initLockAt)
            {
                lagB = findBestSpliceLag (buf, baseDelay + phA * grainWinSamps + lagA, baseDelay + phB * grainWinSamps);
                didInit = true;
            }
            if (wrappedA)
                lagA = findBestSpliceLag (buf, baseDelay + phB * grainWinSamps + lagB, baseDelay + phA * grainWinSamps);
            if (wrappedB)
                lagB = findBestSpliceLag (buf, baseDelay + phA * grainWinSamps + lagA, baseDelay + phB * grainWinSamps);

            // Ventana Hann de amplitud constante exacta: sin^2(pi*phA) + sin^2(pi*phB) == 1.0
            const float sA = AnalogDspFast::fastSin (phA * juce::MathConstants<float>::pi);
            const float wA = sA * sA;
            const float wB = 1.0f - wA;
            return readFrac (buf, baseDelay + phA * grainWinSamps + lagA) * wA
                 + readFrac (buf, baseDelay + phB * grainWinSamps + lagB) * wB;
        };

        if (active3)
        {
            if (std::abs (smX3 - lastCachedX3) > 1.0e-4f)
            {
                const float centsUp = juce::jmap (smX3, 0.0f, 1.0f, 3.5f, 16.0f);
                const float ratioUp = AnalogDspFast::fastExp2 (centsUp / 1200.0f);
                cachedInc3   = (1.0f - ratioUp) * invGrainWin;
                lastCachedX3 = smX3;
            }
            const float baseD3 = juce::jmap (smY3, 0.0f, 1.0f, 0.0085f, 0.0265f) * fs;
            out3 = stepPitchSyncChannel (ring3, grainPhase3, prevPh3B, lag3A, lag3B, didInitLock3, cachedInc3, baseD3);
        }
        else
        {
            out3 = 0.0f;
        }

        if (active4)
        {
            if (std::abs (smX4 - lastCachedX4) > 1.0e-4f)
            {
                const float centsDn = juce::jmap (smX4, 0.0f, 1.0f, 3.5f, 16.0f);
                const float ratioDn = AnalogDspFast::fastExp2 (-centsDn / 1200.0f);
                cachedInc4   = (1.0f - ratioDn) * invGrainWin;
                lastCachedX4 = smX4;
            }
            const float baseD4 = juce::jmap (smY4, 0.0f, 1.0f, 0.0085f, 0.0265f) * fs + safetyOffset4;
            out4 = stepPitchSyncChannel (ring4, grainPhase4, prevPh4B, lag4A, lag4B, didInitLock4, cachedInc4, baseD4);
        }
        else
        {
            out4 = 0.0f;
        }

        writePos = (writePos + 1) & mask;
    }

private:
    // Busqueda de correlacion normalizada 2 etapas (Coarse 16x -> Fine 2x) para anclar el periodo vocal/guitarra
    float findBestSpliceLag (const float* buf, float refDelay, float candBaseDelay) const noexcept
    {
        const int maxSafeD = static_cast<int> (bufSize) - corrWinSamps - 16;
        const int dRef     = std::clamp (static_cast<int> (refDelay), 16, maxSafeD);
        const int lo       = std::max (-maxSearchSamps, 16 - static_cast<int> (candBaseDelay));
        const int hi       = std::min ( maxSearchSamps, maxSafeD - static_cast<int> (candBaseDelay));
        if (lo >= hi) return 0.0f;

        float bestCorr = -1.0e9f;
        int bestOff = 0;
        bool hasEnergy = false;

        for (int off = lo; off <= hi; off += 16)
        {
            const int dCand = static_cast<int> (candBaseDelay) + off;
            float corr = 0.0f, eA = 1.0e-9f, eB = 1.0e-9f;
            for (int k = 0; k < corrWinSamps; k += 8)
            {
                const float a = buf[(writePos - static_cast<size_t> (dRef  + k)) & mask];
                const float b = buf[(writePos - static_cast<size_t> (dCand + k)) & mask];
                corr += a * b; eA += a * a; eB += b * b;
            }
            if (eA > 1.0e-6f && eB > 1.0e-6f)
            {
                hasEnergy = true;
                const float nc = corr / std::sqrt (eA * eB);
                if (nc > bestCorr) { bestCorr = nc; bestOff = off; }
            }
        }
        if (! hasEnergy) return 0.0f;

        int fineBest = bestOff;
        bestCorr = -1.0e9f;
        const int fLo = std::max (lo, bestOff - 16);
        const int fHi = std::min (hi, bestOff + 16);
        for (int off = fLo; off <= fHi; off += 2)
        {
            const int dCand = static_cast<int> (candBaseDelay) + off;
            float corr = 0.0f, eA = 1.0e-9f, eB = 1.0e-9f;
            for (int k = 0; k < corrWinSamps; k += 4)
            {
                const float a = buf[(writePos - static_cast<size_t> (dRef  + k)) & mask];
                const float b = buf[(writePos - static_cast<size_t> (dCand + k)) & mask];
                corr += a * b; eA += a * a; eB += b * b;
            }
            const float nc = corr / std::sqrt (eA * eB);
            if (nc > bestCorr) { bestCorr = nc; fineBest = off; }
        }
        return static_cast<float> (fineBest);
    }

    inline float readFrac (const float* buf, float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 1.0f, static_cast<float> (bufSize - 4));
        const auto dInt = static_cast<size_t> (d);
        const float frac = d - static_cast<float> (dInt);
        const size_t idx0 = (writePos - dInt) & mask;
        const size_t idx1 = (idx0 - 1) & mask;
        return buf[idx0] + frac * (buf[idx1] - buf[idx0]);
    }

    double sr = 44100.0;
    size_t bufSize = 8192, mask = 8191, writePos = 0;
    std::vector<float> storage;
    StereoBiquad inHpf, inLpf;

    float smoothCoeff = 0.001f;
    float grainWinSamps = 1587.0f, invGrainWin = 1.0f / 1587.0f, safetyOffset4 = 80.0f;
    int maxSearchSamps = 304, corrWinSamps = 96, initLockAt = 4000, sampleCounter = 0;
    float grainPhase3 = 0.0f, prevPh3B = 0.5f, lag3A = 0.0f, lag3B = 0.0f;
    float grainPhase4 = 0.5f, prevPh4B = 0.0f, lag4A = 0.0f, lag4B = 0.0f;
    bool didInitLock3 = false, didInitLock4 = false;
    float smX3 = 0.52f, smY3 = 0.45f, smX4 = 0.52f, smY4 = 0.45f;
    float lastCachedX3 = -1.0f, lastCachedX4 = -1.0f;
    float cachedInc3 = -0.00001f, cachedInc4 = 0.00001f;
    bool smInit = false;
    int lastSourceIdx = -1;
};

//==============================================================================
// ModernHadamardFDN de 8 Lineas Vectorizado en SIMD4 (Apple NEON / x86 SSE)
// - Buffers ajustados por linea (~160 KB Sala / ~184 KB Chamber vs 512 KB c/u)
// - Almacenamiento contiguo + limpieza progresiva en bypass (cero picos CPU)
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
        dcCoeff = std::exp (-juce::MathConstants<float>::twoPi * 24.0f / fs);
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
        using F4 = Simd4::Float4;
        constexpr float twoPi = juce::MathConstants<float>::twoPi;
        const F4 twoPiV       = F4::set1 (twoPi);
        const F4 modDepthV    = F4::set1 (modDepthSamples);
        const F4 dampV        = F4::set1 (damp);
        const F4 oneMinusDamp = F4::set1 (1.0f - damp);
        const F4 hpCoeffV     = F4::set1 (hpCoeff);
        const F4 neg030V      = F4::set1 (-0.30f);
        const F4 dcCoeffV     = F4::set1 (dcCoeff);

        // 1. 8 LFOs en 2 registros SIMD4
        F4 ph0 = F4::add (F4::load (lfoPhase.data()),     F4::load (lfoInc.data()));
        F4 ph1 = F4::add (F4::load (lfoPhase.data() + 4), F4::load (lfoInc.data() + 4));
        ph0 = F4::selectGe (ph0, twoPiV, F4::sub (ph0, twoPiV), ph0);
        ph1 = F4::selectGe (ph1, twoPiV, F4::sub (ph1, twoPiV), ph1);
        ph0.store (lfoPhase.data());
        ph1.store (lfoPhase.data() + 4);

        const F4 d0V = F4::fma (Simd4::fastSin4 (ph0), modDepthV, F4::load (baseDelaySamples.data()));
        const F4 d1V = F4::fma (Simd4::fastSin4 (ph1), modDepthV, F4::load (baseDelaySamples.data() + 4));

        alignas(16) float dArr[NumLines];
        d0V.store (dArr);
        d1V.store (dArr + 4);

        // 2. Lectura interpolada de las 8 lineas contiguas
        alignas(16) float s0Arr[NumLines], s1Arr[NumLines], fracArr[NumLines];
        const float* basePtr = storage.data();
        const size_t wp = writePos;

        for (size_t i = 0; i < NumLines; ++i)
        {
            const float d = dArr[i];
            const auto dInt = static_cast<size_t> (d);
            fracArr[i] = d - static_cast<float> (dInt);
            const size_t m = lineMask[i];
            const float* line = basePtr + lineOffset[i];
            const size_t idx0 = (wp - dInt) & m;
            const size_t idx1 = (idx0 - 1) & m;
            s0Arr[i] = line[idx0];
            s1Arr[i] = line[idx1];
        }

        const F4 frac0 = F4::load (fracArr);
        const F4 frac1 = F4::load (fracArr + 4);
        const F4 samp0 = F4::fma (frac0, F4::sub (F4::load (s1Arr),     F4::load (s0Arr)),     F4::load (s0Arr));
        const F4 samp1 = F4::fma (frac1, F4::sub (F4::load (s1Arr + 4), F4::load (s0Arr + 4)), F4::load (s0Arr + 4));

        // 3. Damping LP + Low-Decay HP + DC Blocker + Ganancia RT60 en SIMD4
        F4 lp0 = F4::fma (samp0, oneMinusDamp, F4::mul (F4::load (lpState.data()),     dampV));
        F4 lp1 = F4::fma (samp1, oneMinusDamp, F4::mul (F4::load (lpState.data() + 4), dampV));
        lp0.store (lpState.data());
        lp1.store (lpState.data() + 4);

        F4 hp0 = F4::load (hpState.data());
        F4 hp1 = F4::load (hpState.data() + 4);
        hp0 = F4::fma (hpCoeffV, F4::sub (lp0, hp0), hp0);
        hp1 = F4::fma (hpCoeffV, F4::sub (lp1, hp1), hp1);
        hp0.store (hpState.data());
        hp1.store (hpState.data() + 4);

        const F4 sh0 = F4::fma (neg030V, hp0, lp0);
        const F4 sh1 = F4::fma (neg030V, hp1, lp1);

        const F4 dc0 = F4::fma (dcCoeffV, F4::load (dcOut.data()),     F4::sub (sh0, F4::load (dcIn.data())));
        const F4 dc1 = F4::fma (dcCoeffV, F4::load (dcOut.data() + 4), F4::sub (sh1, F4::load (dcIn.data() + 4)));
        sh0.store (dcIn.data());
        sh1.store (dcIn.data() + 4);
        dc0.store (dcOut.data());
        dc1.store (dcOut.data() + 4);

        const F4 del0 = F4::mul (dc0, F4::load (lineGain.data()));
        const F4 del1 = F4::mul (dc1, F4::load (lineGain.data() + 4));

        // 4. Matriz Hadamard 8x8 exacta en SIMD4
        const F4 b0   = hadamard4 (del0);
        const F4 b1   = hadamard4 (del1);
        const F4 norm = F4::set1 (0.35355339059f);
        const F4 mix0 = F4::mul (F4::add (b0, b1), norm);
        const F4 mix1 = F4::mul (F4::sub (b0, b1), norm);

        const float sL = inL * 0.35f;
        const float sR = inR * 0.35f;
        const F4 wr0 = F4::add (mix0, F4::set ( sL,  sR,  sR,  sL));
        const F4 wr1 = F4::add (mix1, F4::set (-sL, -sR, -sR, -sL));

        alignas(16) float wrArr[NumLines];
        wr0.store (wrArr);
        wr1.store (wrArr + 4);

        float* wBase = storage.data();
        for (size_t i = 0; i < NumLines; ++i)
            wBase[lineOffset[i] + (wp & lineMask[i])] = wrArr[i];

        writePos = wp + 1;

        alignas(16) float delArr[NumLines];
        del0.store (delArr);
        del1.store (delArr + 4);

        outL = 0.32f * (delArr[0] - delArr[3] + delArr[5] - delArr[6]);
        outR = 0.32f * (delArr[1] - delArr[2] + delArr[4] - delArr[7]);
    }

private:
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
        writePos = 0;
        for (int i = 0; i < NumLines; ++i)
            lfoPhase[static_cast<size_t> (i)] = static_cast<float> (i) * 0.785f;
    }

    static constexpr std::array<float, NumLines> lfoRates {
        0.17f, 0.23f, 0.29f, 0.37f, 0.41f, 0.47f, 0.53f, 0.61f
    };

    double sr = 44100.0;
    size_t writePos = 0, clearCursor = 0;
    float rt60 = 1.6f, damp = 0.32f, hpCoeff = 0.015f, dcCoeff = 0.9966f, modDepthSamples = 6.0f;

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
};

//==============================================================================
// ModernHadamardFDN16 v3.0 (16 Lineas en 4 Registros SIMD4 NEON/SSE)
// - Matriz Hadamard 16x16 ortogonal exacta (norm = 0.25) -> doble densidad modal
// - RT60 real de 3 bandas (Low < 240 Hz, Mid, High > 3.8 kHz) 100% pasivo y SIMD4
// - Modulacion organica no periodica (Filtered Random Walk sub-rate + LFO irracional)
// - Almacenamiento contiguo ajustado (~360 KB @ 48 kHz, L2-friendly)
//==============================================================================
class ModernHadamardFDN16
{
public:
    static constexpr int NumLines = 16;

    void prepare (double sampleRate,
                  const std::array<float, NumLines>& maxDelayMsPerLine = {
                      26.0f, 30.0f, 34.0f, 39.0f, 44.0f, 50.0f, 56.0f, 63.0f,
                      70.0f, 77.0f, 84.0f, 92.0f, 100.0f, 108.0f, 116.0f, 125.0f })
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        size_t total = 0;
        for (size_t i = 0; i < NumLines; ++i)
        {
            const size_t needed = std::max<size_t> (128, static_cast<size_t> (sr * static_cast<double> (maxDelayMsPerLine[i]) * 0.001) + 56);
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
        lowSplitCoeff = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 240.0f  / fs);
        hiSplitCoeff  = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 3800.0f / fs);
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

    void setProfile3Band (const std::array<float, NumLines>& delayMs,
                          float rt60LowSec, float rt60MidSec, float rt60HighSec,
                          float modDepthMs)
    {
        const float fs = static_cast<float> (sr);
        const float rL = std::clamp (rt60LowSec,  0.18f, 8.5f);
        const float rM = std::clamp (rt60MidSec,  0.18f, 8.5f);
        const float rH = std::clamp (rt60HighSec, 0.12f, 7.0f);
        modDepthSamples = modDepthMs * 0.001f * fs;

        for (size_t i = 0; i < NumLines; ++i)
        {
            const float maxAllowed = static_cast<float> (lineSize[i] > 64 ? (lineSize[i] - 56) : 32);
            baseDelaySamples[i] = std::clamp (delayMs[i] * 0.001f * fs, 32.0f, maxAllowed);
            const float dSec = baseDelaySamples[i] / fs;
            gainLow[i]  = std::min (0.990f, std::pow (10.0f, -3.0f * dSec / rL));
            gainMid[i]  = std::min (0.990f, std::pow (10.0f, -3.0f * dSec / rM));
            gainHigh[i] = std::min (0.985f, std::pow (10.0f, -3.0f * dSec / rH));
        }
    }

    inline void processStereo (float inL, float inR, float& outL, float& outR) noexcept
    {
        using F4 = Simd4::Float4;
        constexpr float twoPi = juce::MathConstants<float>::twoPi;

        // 0. Actualiza objetivos del Random Walk organico cada 32 muestras (sub-rate, ~0% CPU!)
        if (--rwCountdown <= 0)
        {
            rwCountdown = 32;
            for (size_t i = 0; i < NumLines; ++i)
            {
                rngState ^= rngState << 13;
                rngState ^= rngState >> 17;
                rngState ^= rngState << 5;
                // Mapeo rapido a [-1, +1]
                const float r = static_cast<float> (static_cast<std::int32_t> (rngState)) * 4.65661287e-10f;
                rwTarget[i] = r;
            }
        }

        const F4 twoPiV     = F4::set1 (twoPi);
        const F4 rwSmV      = F4::set1 (rwSmoothCoeff);
        const F4 sinW       = F4::set1 (0.45f * modDepthSamples);
        const F4 rwW        = F4::set1 (0.55f * modDepthSamples);
        const F4 loSplitV   = F4::set1 (lowSplitCoeff);
        const F4 hiSplitV   = F4::set1 (hiSplitCoeff);
        const F4 dcCoeffV   = F4::set1 (dcCoeff);

        // 1. 16 LFOs + 16 Random Walks en 4 registros SIMD4
        alignas(16) float dArr[NumLines];
        for (size_t q = 0; q < 4; ++q)
        {
            const size_t off = q * 4;
            F4 ph = F4::add (F4::load (lfoPhase.data() + off), F4::load (lfoInc.data() + off));
            ph = F4::selectGe (ph, twoPiV, F4::sub (ph, twoPiV), ph);
            ph.store (lfoPhase.data() + off);

            F4 rw = F4::load (rwState.data() + off);
            rw = F4::fma (rwSmV, F4::sub (F4::load (rwTarget.data() + off), rw), rw);
            rw.store (rwState.data() + off);

            const F4 modV = F4::fma (Simd4::fastSin4 (ph), sinW, F4::mul (rw, rwW));
            const F4 dV   = F4::add (F4::load (baseDelaySamples.data() + off), modV);
            dV.store (dArr + off);
        }

        // 2. Lectura interpolada de las 16 lineas contiguas
        alignas(16) float s0Arr[NumLines], s1Arr[NumLines], fracArr[NumLines];
        const float* basePtr = storage.data();
        const size_t wp = writePos;

        for (size_t i = 0; i < NumLines; ++i)
        {
            const float d = dArr[i];
            const auto dInt = static_cast<size_t> (d);
            fracArr[i] = d - static_cast<float> (dInt);
            const size_t m = lineMask[i];
            const float* line = basePtr + lineOffset[i];
            const size_t idx0 = (wp - dInt) & m;
            const size_t idx1 = (idx0 - 1) & m;
            s0Arr[i] = line[idx0];
            s1Arr[i] = line[idx1];
        }

        // 3. RT60 Real de 3 Bandas (Low / Mid / High) + DC Blocker en 4 registros SIMD4
        F4 del[4];
        for (size_t q = 0; q < 4; ++q)
        {
            const size_t off = q * 4;
            const F4 s0   = F4::load (s0Arr + off);
            const F4 samp = F4::fma (F4::load (fracArr + off), F4::sub (F4::load (s1Arr + off), s0), s0);

            F4 lo = F4::load (loState.data() + off);
            lo = F4::fma (loSplitV, F4::sub (samp, lo), lo);
            lo.store (loState.data() + off);

            F4 hiLp = F4::load (hiLpState.data() + off);
            hiLp = F4::fma (hiSplitV, F4::sub (samp, hiLp), hiLp);
            hiLp.store (hiLpState.data() + off);

            const F4 mid  = F4::sub (hiLp, lo);
            const F4 high = F4::sub (samp, hiLp);

            // Suma exacta 3 bandas: gL*lo + gM*mid + gH*high (estrictamente pasivo <= 0.990!)
            const F4 shaped = F4::fma (high, F4::load (gainHigh.data() + off),
                              F4::fma (mid,  F4::load (gainMid.data()  + off),
                                       F4::mul (lo, F4::load (gainLow.data() + off))));

            const F4 dc = F4::fma (dcCoeffV, F4::load (dcOut.data() + off),
                                   F4::sub (shaped, F4::load (dcIn.data() + off)));
            shaped.store (dcIn.data() + off);
            dc.store (dcOut.data() + off);
            del[q] = dc;
        }

        // 4. Matriz Hadamard 16x16 ortogonal exacta en SIMD4 (norm = 1/sqrt(16) = 0.25)
        const F4 h0 = hadamard4 (del[0]);
        const F4 h1 = hadamard4 (del[1]);
        const F4 h2 = hadamard4 (del[2]);
        const F4 h3 = hadamard4 (del[3]);

        const F4 a0 = F4::add (h0, h1);
        const F4 a1 = F4::sub (h0, h1);
        const F4 a2 = F4::add (h2, h3);
        const F4 a3 = F4::sub (h2, h3);

        const F4 norm = F4::set1 (0.25f);
        const F4 m0 = F4::mul (F4::add (a0, a2), norm);
        const F4 m1 = F4::mul (F4::add (a1, a3), norm);
        const F4 m2 = F4::mul (F4::sub (a0, a2), norm);
        const F4 m3 = F4::mul (F4::sub (a1, a3), norm);

        const float sL = inL * 0.25f;
        const float sR = inR * 0.25f;
        const F4 wr0 = F4::add (m0, F4::set ( sL,  sR,  sR,  sL));
        const F4 wr1 = F4::add (m1, F4::set (-sL, -sR,  sL,  sR));
        const F4 wr2 = F4::add (m2, F4::set ( sR, -sL, -sR,  sL));
        const F4 wr3 = F4::add (m3, F4::set (-sR,  sL, -sL, -sR));

        alignas(16) float wrArr[NumLines];
        wr0.store (wrArr);
        wr1.store (wrArr + 4);
        wr2.store (wrArr + 8);
        wr3.store (wrArr + 12);

        float* wBase = storage.data();
        for (size_t i = 0; i < NumLines; ++i)
            wBase[lineOffset[i] + (wp & lineMask[i])] = wrArr[i];

        writePos = wp + 1;

        alignas(16) float delArr[NumLines];
        del[0].store (delArr);
        del[1].store (delArr + 4);
        del[2].store (delArr + 8);
        del[3].store (delArr + 12);

        // 8 taps balanceados a L y 8 a R (calibrado a igual sonoridad que el FDN de 8 lineas)
        outL = 0.228f * (delArr[0] - delArr[3] + delArr[5] - delArr[6] + delArr[8]  - delArr[11] + delArr[13] - delArr[14]);
        outR = 0.228f * (delArr[1] - delArr[2] + delArr[4] - delArr[7] + delArr[9]  - delArr[10] + delArr[12] - delArr[15]);
    }

private:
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
        loState.fill (0.0f);
        hiLpState.fill (0.0f);
        dcIn.fill (0.0f);
        dcOut.fill (0.0f);
        rwState.fill (0.0f);
        rwTarget.fill (0.0f);
        writePos = 0;
        rwCountdown = 1;
        rngState = 0x5A172077u;
        for (int i = 0; i < NumLines; ++i)
            lfoPhase[static_cast<size_t> (i)] = static_cast<float> (i) * 0.392699f;
    }

    static constexpr std::array<float, NumLines> lfoRates {
        0.13f, 0.17f, 0.19f, 0.23f, 0.27f, 0.31f, 0.35f, 0.39f,
        0.43f, 0.47f, 0.52f, 0.57f, 0.61f, 0.67f, 0.71f, 0.77f
    };

    double sr = 44100.0;
    size_t writePos = 0, clearCursor = 0;
    int rwCountdown = 1;
    std::uint32_t rngState = 0x5A172077u;
    float lowSplitCoeff = 0.03f, hiSplitCoeff = 0.38f, dcCoeff = 0.9966f;
    float rwSmoothCoeff = 0.0001f, modDepthSamples = 6.0f;

    std::vector<float> storage;
    std::array<size_t, NumLines> lineOffset {}, lineSize {}, lineMask {};

    alignas(16) std::array<float, NumLines> baseDelaySamples {};
    alignas(16) std::array<float, NumLines> gainLow {};
    alignas(16) std::array<float, NumLines> gainMid {};
    alignas(16) std::array<float, NumLines> gainHigh {};
    alignas(16) std::array<float, NumLines> loState {};
    alignas(16) std::array<float, NumLines> hiLpState {};
    alignas(16) std::array<float, NumLines> dcIn {};
    alignas(16) std::array<float, NumLines> dcOut {};
    alignas(16) std::array<float, NumLines> lfoPhase {};
    alignas(16) std::array<float, NumLines> lfoInc {};
    alignas(16) std::array<float, NumLines> rwState {};
    alignas(16) std::array<float, NumLines> rwTarget {};
};

//==============================================================================
// ModernDelayAndChamber v2.0 (SIMD FDN + TightStereoDelay + Limpieza Progresiva)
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

        // Buffer de delay contiguo (hasta 2.25 s para 1/2 @ 55 BPM)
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

        // Chamber ER max tap = 34.7 ms -> 44 ms (8 KB @ 48 kHz vs 32 KB en v1.3)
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

        smoothCoeff  = 1.0f - std::exp (-1.0f / (0.030f * fs));
        duckAtkCoeff = 1.0f - std::exp (-1.0f / (0.004f * fs));
        duckRelCoeff = 1.0f - std::exp (-1.0f / (0.145f * fs));

        juce::dsp::ProcessSpec spec;
        spec.sampleRate = sr;
        spec.maximumBlockSize = static_cast<juce::uint32> (maxBlockSize);
        spec.numChannels = 2;
        customConvolver.prepare (spec);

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
        customConvolver.loadImpulseResponse (file,
                                             juce::dsp::Convolution::Stereo::yes,
                                             juce::dsp::Convolution::Trim::yes,
                                             0);
        customIRLoaded.store (true);
        loadedIRName = file.getFileNameWithoutExtension();
    }

    juce::String getLoadedIRName() const { return loadedIRName; }

    void processStage (const juce::AudioBuffer<float>& feedBuffer,
                       juce::AudioBuffer<float>& outputBuffer,
                       juce::AudioBuffer<float>& scratchBuffer,
                       bool enabled, int modeIdx, float sendMix,
                       float decayParam, float timeOrPreMs, float stereoWidth,
                       bool delaySyncOn, double bpm = 120.0, float extraPreDelayMs = 0.0f)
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

                // De-esser paralelo suave (6.8 kHz) en la entrada del delay para que las "S" no reboten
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

                const float mid  = (filtL + filtR) * midScale  * duckGain;
                const float side = (filtL - filtR) * sideScale * duckGain;
                mL[i] += mid + side;
                mR[i] += mid - side;
            }
            dlyWritePos = wp;
            duckEnv = lDuck;
            dlySibEnv[0] = lSib0; dlySibEnv[1] = lSib1; dlySibRef = lSibRef;
            return;
        }

        // Modo 5: DELAY + REVERB (Ecos sincronizados de-esseados -> Nebulosa Modern Plate/Hall, 0 RAM extra)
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

            for (int i = 0; i < numSamples; ++i)
            {
                if (dlyMoving)
                {
                    smDelayL += smoothCoeff * (targetDL - smDelayL);
                    smDelayR += smoothCoeff * (targetDR - smDelayR);
                }

                // 1. De-esser paralelo suave (6.8 kHz) en la entrada del combo Delay + Reverb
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

                // 2. Ping-Pong Sync Delay limpio
                const float rawL  = readRing (dlyBufL, wp, smDelayL);
                const float rawR  = readRing (dlyBufR, wp, smDelayR);
                const float tapL  = dlyLp.processSample (0, dlyHp.processSample (0, rawL));
                const float tapR  = dlyLp.processSample (1, dlyHp.processSample (1, rawR));

                dlyBufL[wp] = AnalogDspFast::fastTanh ((inL * 0.78f + tapR * fb) * 1.02f) * 0.98f;
                dlyBufR[wp] = AnalogDspFast::fastTanh ((inR * 0.78f + tapL * fb) * 1.02f) * 0.98f;
                wp = (wp + 1) & lMask;

                // 3. Los ecos entran al difusor + FDN Modern Plate/Hall (Delay -> Reverb en serie/hibrido)
                float revInL = chamberInLpf.processSample (0, chamberInHpf.processSample (0, tapL * 0.78f + inL * 0.24f));
                float revInR = chamberInLpf.processSample (1, chamberInHpf.processSample (1, tapR * 0.78f + inR * 0.24f));
                chamberDiffuser.processStereo (revInL, revInR, 0.58f);

                float revOutL = 0.0f, revOutR = 0.0f;
                chamberFdn.processStereo (revInL, revInR, revOutL, revOutR);

                sL[i] = tapL * 0.52f + revOutL * 0.76f;
                sR[i] = tapR * 0.52f + revOutR * 0.76f;
            }
            dlyWritePos = wp;
            dlySibEnv[0] = lSib0; dlySibEnv[1] = lSib1; dlySibRef = lSibRef;

            chamberSubHpf.processStereoBlock  (sL, sR, numSamples);
            chamberBoomDip.processStereoBlock (sL, sR, numSamples);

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

        if (modeIdx == 4 && customIRLoaded.load())
        {
            juce::dsp::AudioBlock<float> block (scratchBuffer.getArrayOfWritePointers(), 2, static_cast<size_t> (numSamples));
            juce::dsp::ProcessContextReplacing<float> ctx (block);
            customConvolver.process (ctx);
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
            const std::array<float, 4> tapL {
                tapMsL[0] * 0.001f * fs, tapMsL[1] * 0.001f * fs,
                tapMsL[2] * 0.001f * fs, tapMsL[3] * 0.001f * fs
            };
            const std::array<float, 4> tapR {
                tapMsR[0] * 0.001f * fs, tapMsR[1] * 0.001f * fs,
                tapMsR[2] * 0.001f * fs, tapMsR[3] * 0.001f * fs
            };

            const float diffAmt = profDiff[idx];
            for (int i = 0; i < numSamples; ++i)
            {
                float monoIn = 0.5f * (sL[i] + sR[i]);
                monoIn = chamberInLpf.processSample (0, chamberInHpf.processSample (0, monoIn));
                chErBuf[chErWritePos] = monoIn;

                const float erL = readChEr (tapL[0]) * 0.35f - readChEr (tapL[1]) * 0.25f
                                + readChEr (tapL[2]) * 0.22f - readChEr (tapL[3]) * 0.18f;
                const float erR = readChEr (tapR[0]) * 0.35f + readChEr (tapR[1]) * 0.25f
                                - readChEr (tapR[2]) * 0.22f + readChEr (tapR[3]) * 0.18f;

                float fInL = monoIn * 0.65f + erL * 0.68f;
                float fInR = monoIn * 0.65f + erR * 0.68f;
                chamberDiffuser.processStereo (fInL, fInR, diffAmt);

                float fOutL = 0.0f, fOutR = 0.0f;
                chamberFdn.processStereo (fInL, fInR, fOutL, fOutR);

                sL[i] = fOutL + erL * 0.22f;
                sR[i] = fOutR + erR * 0.22f;
                chErWritePos = (chErWritePos + 1) & chErMask;
            }
        }

        chamberSubHpf.processStereoBlock  (sL, sR, numSamples);
        chamberBoomDip.processStereoBlock (sL, sR, numSamples);

        float lDuck = duckEnv;
        const float lDAtk = duckAtkCoeff, lDRel = duckRelCoeff;
        const float midGain  = 0.5f * sendMix;
        const float sideGain = 0.5f * stereoWidth * sendMix;

        for (int i = 0; i < numSamples; ++i)
        {
            const float dryRef = 0.5f * (std::abs (fL[i]) + std::abs (fR[i]));
            lDuck += ((dryRef > lDuck) ? lDAtk : lDRel) * (dryRef - lDuck);
            const float duckGain = 1.0f / (1.0f + lDuck * 4.5f);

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
    void resetScalarStates() noexcept
    {
        dlyWritePos = chErWritePos = 0;
        dlyHp.reset(); dlyLp.reset(); dlySibBp.reset();
        dlySibEnv.fill (0.0f); dlySibRef = 0.0f;
        chamberInHpf.reset(); chamberInLpf.reset();
        chamberBoomDip.reset(); chamberSubHpf.reset();
        customConvolver.reset();
        preDelayInit = false;
        smPreDelaySamples = 0.0f;
        smDelayL = smDelayR = 0.0f;
        dlySmInit = false;
        duckEnv = 0.0f;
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

    inline float readChEr (float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 0.0f, static_cast<float> (chErBufSize - 4));
        const auto dInt = static_cast<size_t> (d);
        const float frac = d - static_cast<float> (dInt);
        const size_t idx0 = (chErWritePos - dInt) & chErMask;
        const size_t idx1 = (idx0 - 1) & chErMask;
        return chErBuf[idx0] + frac * (chErBuf[idx1] - chErBuf[idx0]);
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

    TightStereoDelay preDelay;
    juce::dsp::Convolution customConvolver;
    std::atomic<bool> customIRLoaded { false };
    juce::String loadedIRName { "No IR Loaded" };

    float smoothCoeff = 0.001f;
    float duckAtkCoeff = 0.005f, duckRelCoeff = 0.0002f, duckEnv = 0.0f;
    float smPreDelaySamples = 0.0f, smDelayL = 0.0f, smDelayR = 0.0f;
    bool preDelayInit = false, dlySmInit = false, wasActive = false;
    int lastChamberIdx = -1, lastFdnIdx = -1;
    float lastFdnDecay = -1.0f;
};

//==============================================================================
// Configuracion de Sala Moderna 3D v2.0
// - Atril 2: mic2DimMode = false (ROOM PAIR) | true (DIM D paralelo sin sala)
// - Atriles 3 & 4: farShiftMode = true (MICROSHIFT L/R sin sala) | false (FAR L/R sala)
//==============================================================================
struct ModernRoomConfig
{
    int modeIdx = 1;       // 0: Reverb (100% Wet), 1: Modern Stage
    int sourceIdx = 0;     // 0..6
    int roomIdx = 0;       // 0: Metro / Glass, 1: Modern Dry Booth
    int wallsLive = 1;     // 0: Tight / Controlled, 1: Bright / Open
    bool phaseSafe = true;
    bool phaseInvert = false;
    bool mainStereo = false;
    bool deMudOn = false;

    bool mic2DimMode  = false; // false: Room Pair | true: Dimension D (sin sala)
    bool farShiftMode = true;  // true: MicroShift L/R (sin sala) | false: Far Room Mics

    std::uint8_t soloMask = 0;

    float pairSpread = 1.0f;
    float roomAirTail = 0.42f;
    bool roomParallelPunch = false;
    float roomParallelAmt = 0.35f;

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

        transFastCoeff = 1.0f - std::exp (-1.0f / (0.0018f * fs));
        transSlowCoeff = 1.0f - std::exp (-1.0f / (0.0280f * fs));

        // Buffer ER contiguo ajustado a Metro/Glass (max ~172 ms -> 200 ms = 128 KB @ 48 kHz vs 256 KB!)
        const size_t needed = std::max<size_t> (128, static_cast<size_t> (sr * 0.20) + 16);
        erBufSize = 1;
        while (erBufSize < needed) erBufSize <<= 1;
        erMask = erBufSize - 1;
        erStorage.assign (erBufSize * 2, 0.0f);
        erWritePos = 0;
        erClearCursor = erStorage.size();

        static constexpr std::array<float, 16> roomMaxMs {
            26.0f, 30.0f, 35.0f, 40.0f, 46.0f, 52.0f, 58.0f, 65.0f,
            72.0f, 79.0f, 87.0f, 95.0f, 103.0f, 111.0f, 118.0f, 126.0f
        };
        roomDiffuser.prepare (sr);
        roomFdn.prepare (sr, roomMaxMs);
        erMatLowCoeff = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 320.0f / fs);
        // Precalcula 16 taps dispersos de Velvet Noise (6.3 ms .. 41.9 ms) en samples exactos (0 RAM extra!)
        static constexpr std::array<float, 16> vMsL {
            6.3f,  8.7f, 10.9f, 13.1f, 15.7f, 18.1f, 20.9f, 23.3f,
           25.7f, 28.3f, 30.7f, 33.1f, 35.9f, 38.3f, 40.1f, 41.9f
        };
        static constexpr std::array<float, 16> vMsR {
            6.9f,  9.1f, 11.3f, 13.9f, 16.3f, 18.9f, 21.3f, 23.9f,
           26.3f, 28.9f, 31.3f, 33.9f, 36.3f, 38.9f, 40.7f, 42.3f
        };
        for (size_t v = 0; v < 16; ++v)
        {
            velvetTapL[v] = static_cast<size_t> (std::max (16.0f, vMsL[v] * 0.001f * fs));
            velvetTapR[v] = static_cast<size_t> (std::max (16.0f, vMsR[v] * 0.001f * fs));
        }
        roomCleaner.prepare (sr);
        mic2Dimension.prepare (sr);
        farMicroShift.prepare (sr);

        roomPunchComp.prepare (sr);
        roomPunchComp.configure (2, -20.0f, true, true);

        pairDecorL.prepare  (sr, 520.0f);
        pairDecorL2.prepare (sr, 1480.0f);
        pairDecorR.prepare  (sr, 780.0f);
        pairDecorR2.prepare (sr, 1960.0f);
        farLDecor.prepare   (sr, 640.0f);
        farLDecor2.prepare  (sr, 1720.0f);
        farRDecor.prepare   (sr, 940.0f);
        farRDecor2.prepare  (sr, 2340.0f);

        mainMicVoice.prepare (sr);
        ambMicVoice.prepare (sr);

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

        delayAndChamber.prepare (sr, maxBlockSize);

        mainAirLpL = mainAirLpR = 0.0f;
        airLpL = airLpR = 0.0f;
        farAirLpL = farAirLpR = 0.0f;
        standErLpL.fill (0.0f);
        standErLpR.fill (0.0f);
        standErLoL.fill (0.0f);
        standErLoR.fill (0.0f);
        velvetLpL = velvetLpR = 0.0f;
        er2DampLpL = er2DampLpR = 0.0f;
        ambTransFastL = ambTransFastR = 0.0f;
        ambTransSlowL = ambTransSlowR = 0.0f;
        smLowDb = smMidDb = smHighDb = 0.0f;

        lastProxDb = -99.0f;
        lastAirTail = -1.0f;
        lastRoomProfileIdx = -1;
        lastRoomProfileWalls = -1;
        lastRoomProfileAir = -1.0f;
        lastPhaseSrcIdx = -1;
        lastMic2DimMode = false;
        lastFarShiftMode = true;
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

    void processDelayAndChamber (const juce::AudioBuffer<float>& feedBuffer,
                                 juce::AudioBuffer<float>& outputBuffer,
                                 juce::AudioBuffer<float>& scratchBuffer,
                                 bool enabled, int modeIdx, float sendMix,
                                 float decayParam, float timeOrPreMs, float stereoWidth,
                                 bool delaySyncOn, double bpm, float extraPreDelayMs)
    {
        delayAndChamber.processStage (feedBuffer, outputBuffer, scratchBuffer,
                                      enabled, modeIdx, sendMix, decayParam,
                                      timeOrPreMs, stereoWidth, delaySyncOn, bpm, extraPreDelayMs);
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
            lastMic2DimMode = cfg.mic2DimMode;
        }
        if (cfg.farShiftMode != lastFarShiftMode)
        {
            farMicroShift.reset();
            lastFarShiftMode = cfg.farShiftMode;
        }

        farMicroShift.setSourceFocus (cfg.sourceIdx);

        if (cfg.sourceIdx != lastPhaseSrcIdx)
        {
            // v2.2.0: 1:CLOSE 100% fiel a la consola (sin EQ oculto mainMicVoice); solo fisica real de distancia y sala
            mainMicVoice.setBypass();
            float pairCut = 130.0f, farCut = 175.0f;
            switch (std::clamp (cfg.sourceIdx, 0, 6))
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
            }
            midPhaseHpf.setHighPass   (pairCut, 0.7071f);
            airPhaseHpf.setHighPass   (farCut,  0.7071f);
            deccaPhaseHpf.setHighPass (farCut,  0.7071f);
            lastPhaseSrcIdx = cfg.sourceIdx;
        }

        static constexpr std::array<float, 16> metroDelays {
            22.3f, 26.9f, 31.7f, 37.1f, 42.3f, 47.9f, 53.7f, 59.9f,
            66.1f, 72.7f, 79.3f, 86.3f, 93.7f, 101.3f, 109.7f, 118.7f
        };
        static constexpr std::array<float, 16> boothDelays {
             9.1f, 11.3f, 13.7f, 16.3f, 19.1f, 22.1f, 25.3f, 28.7f,
            32.1f, 35.7f, 39.3f, 43.1f, 46.7f, 50.1f, 53.3f, 56.3f
        };

        const int rIdx = std::clamp (cfg.roomIdx, 0, 1);
        const int wLive = (cfg.wallsLive != 0) ? 1 : 0;
        const float airTail = std::clamp (cfg.roomAirTail, 0.0f, 1.0f);

        if (std::abs (airTail - lastAirTail) > 0.005f)
        {
            // Esquina en 8.5 kHz (por encima de sibilancia 6-7 kHz) para aire Hi-Fi sedoso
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
            // RT60 Real de 3 Bandas: graves/medios calidos florecen distinto a los agudos segun material!
            const float effRt60Mid  = baseRt60 * (0.90f + airTail * 0.24f);
            const float lowMul      = (rIdx == 0) ? (wLive ? 1.08f : 0.78f) : (wLive ? 0.84f : 0.70f);
            const float highMulBase = (rIdx == 0) ? (wLive ? 0.70f : 0.44f) : (wLive ? 0.56f : 0.34f);
            const float effRt60Low  = effRt60Mid * lowMul;
            const float effRt60High = effRt60Mid * std::clamp (highMulBase + airTail * 0.24f, 0.25f, 0.96f);
            const auto& activeDelays = (rIdx == 0) ? metroDelays : boothDelays;
            roomFdn.setProfile3Band (activeDelays, effRt60Low, effRt60Mid, effRt60High, fdnModMs);
            (void) damp44; (void) lfCutHz;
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
        switch (std::clamp (cfg.sourceIdx, 0, 6))
        {
            case 0: srcHeightZ = 1.80f; sideErGain = 0.86f; floorErGain = 0.76f; proxMaxDb = 2.6f; break;
            case 1: srcHeightZ = 1.15f; sideErGain = 1.20f; floorErGain = 1.22f; proxMaxDb = 1.6f; break;
            case 2: srcHeightZ = 1.45f; sideErGain = 1.15f; floorErGain = 0.92f; proxMaxDb = 1.5f; break;
            case 3: srcHeightZ = 1.70f; sideErGain = 1.00f; floorErGain = 0.92f; proxMaxDb = 1.8f; break;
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
        std::array<std::array<float, 6>, 4> targetStandPolar {};
        const float ceilImageZ  = std::max (2.0f, 2.0f * roomH - srcHeightZ - micHeightZ);
        const float floorImageZ = srcHeightZ + micHeightZ;
        const float aimDz = srcHeightZ - micHeightZ;

        // Patron polar fisico real por atril: 0=Cardioide (0.50), 1=Fig-8/Blumlein (0.80), 2/3=Sub-Cardioide/Omni (0.18)
        static constexpr std::array<float, 4> standPolarAlpha { 0.50f, 0.80f, 0.18f, 0.18f };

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

            // Reflexiones tempranas 3D de 1er orden independientes por atril (paredes, piso, techo y fondo)
            const float dLW  = std::hypot (roomW + mx, my);
            const float dRW  = std::hypot (roomW - mx, my);
            const float dFl  = std::hypot (distMeters[s], floorImageZ);
            const float dCl  = std::hypot (distMeters[s], ceilImageZ);
            const float bkDy = std::max (3.0f, 1.85f * roomD - my);
            const float dBkL = std::hypot (mx + roomW * 0.20f, bkDy);
            const float dBkR = std::hypot (mx - roomW * 0.20f, bkDy);

            targetStandEr[s] = {
                (dLW  / speed) * fs, (dRW  / speed) * fs,
                (dFl  / speed) * fs, (dCl  / speed) * fs,
                (dBkL / speed) * fs, (dBkR / speed) * fs
            };

            // Patron polar fisico real G(theta) = (1 - alpha) + alpha * cos(theta) segun vector 3D real!
            const float aimLen = std::sqrt (mx * mx + my * my + aimDz * aimDz) + 1.0e-5f;
            const float ax = -mx / aimLen, ay = -my / aimLen, az = aimDz / aimLen;
            const float alpha = standPolarAlpha[s];
            auto polarGain = [ax, ay, az, alpha] (float vx, float vy, float vz) noexcept -> float
            {
                const float invL = 1.0f / (std::sqrt (vx * vx + vy * vy + vz * vz) + 1.0e-5f);
                const float cosT = (vx * ax + vy * ay + vz * az) * invL;
                return (1.0f - alpha) + alpha * cosT;
            };
            targetStandPolar[s] = {
                polarGain (-roomW - mx,         -my,   aimDz),          // Pared Izq
                polarGain ( roomW - mx,         -my,   aimDz),          // Pared Der
                polarGain (-mx,                 -my,  -floorImageZ),    // Piso
                polarGain (-mx,                 -my,   ceilImageZ),     // Techo
                polarGain (-roomW * 0.20f - mx,  bkDy, aimDz),          // Fondo Izq (trasero)
                polarGain ( roomW * 0.20f - mx,  bkDy, aimDz)           // Fondo Der (trasero)
            };

            const float dcFactor = distMeters[s] / std::max (1.2f, critDistM);
            const float rawDirW  = 1.0f / (1.0f + dcFactor * (s == 0 ? 0.48f : 0.90f));
            // Piso sutil (0.42) en atriles de sala secundarios para que no se apaguen al fondo sin inflar presets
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
            if (cfg.farShiftMode && s == 2)
                pan = std::clamp (cfg.micX[2] * 0.45f - 0.52f, -0.96f, 0.40f);
            else if (cfg.farShiftMode && s == 3)
                pan = std::clamp (cfg.micX[3] * 0.45f + 0.52f, -0.40f, 0.96f);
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

        // Suma aditiva pura de consola: subir ROOM/DIM o SHF/FAR nunca baja la presencia de 1:CLOSE!
        constexpr float targetSumNorm = 1.0f;

        const float proxDb = juce::jmap (std::clamp (distMeters[0], 0.5f, 2.5f), 0.5f, 2.5f, proxMaxDb, 0.0f);
        if (std::abs (proxDb - lastProxDb) > 0.05f)
        {
            mainProxShelf.setLowShelf (135.0f, proxDb);
            lastProxDb = proxDb;
        }

        // Nube difusa de 2do orden anclada al centro acustico fijo de la sala:
        // mover 2:ROOM o 3/4:FAR (o alternar DIM D / MICROSHIFT) nunca desplaza ni altera el timbre de 1:CLOSE
        const float centerY  = roomD * 0.35f;
        const float dCenterW = std::hypot (roomW, centerY);
        const float ceil2Z   = std::max (2.0f, 1.6f * roomH - srcHeightZ - micHeightZ);
        const float dWLR     = std::hypot (1.85f * roomW, centerY + 1.8f);
        const float dWRL     = std::hypot (1.85f * roomW, centerY + 2.2f);
        const float dWL_Ceil = std::hypot (dCenterW,        ceil2Z);
        const float dWR_Ceil = std::hypot (dCenterW + 0.4f, ceil2Z);

        const std::array<float, 4> targetEr2Samples {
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
            smStandEr = targetStandEr; smStandPolar = targetStandPolar; smEr2Samples = targetEr2Samples;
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
        constexpr float reMicUnityMakeup = 1.38f;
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
        float dummyGr = 0.0f;

        bool needsSmoothing = (std::abs (targetSumNorm - smSumNorm) > 1e-4f);
        if (! needsSmoothing)
        {
            for (size_t s = 0; s < 4; ++s)
            {
                if (std::abs (targetDelay[s] - smDelay[s]) > 1e-3f
                    || std::abs (targetPanL[s] - smPanL[s]) > 1e-4f
                    || std::abs (targetPanR[s] - smPanR[s]) > 1e-4f
                    || std::abs (targetGain[s] - smGain[s]) > 1e-4f
                    || std::abs (targetMicY[s] - smMicY[s]) > 1e-4f
                    || std::abs (targetWallDelayL[s] - smWallDelayL[s]) > 1e-3f
                    || std::abs (targetWallDelayR[s] - smWallDelayR[s]) > 1e-3f)
                {
                    needsSmoothing = true;
                    break;
                }
            }
        }
        if (! needsSmoothing)
        {
            for (size_t s = 0; s < 4 && ! needsSmoothing; ++s)
                for (size_t e = 0; e < 6; ++e)
                    if (std::abs (targetStandEr[s][e] - smStandEr[s][e]) > 1e-3f
                        || std::abs (targetStandPolar[s][e] - smStandPolar[s][e]) > 1e-3f) { needsSmoothing = true; break; }
        }
        if (! needsSmoothing)
        {
            for (size_t e2 = 0; e2 < 4; ++e2)
                if (std::abs (targetEr2Samples[e2] - smEr2Samples[e2]) > 1e-3f) { needsSmoothing = true; break; }
        }

        if (! needsSmoothing)
        {
            smDelay = targetDelay; smPanL = targetPanL; smPanR = targetPanR;
            smGain = targetGain; smMicY = targetMicY;
            smDirWeight = targetDirWeight; smAmbWeight = targetAmbWeight;
            smWallDelayL = targetWallDelayL; smWallDelayR = targetWallDelayR;
            smWallGainL = targetWallGainL; smWallGainR = targetWallGainR;
            smStandEr = targetStandEr; smStandPolar = targetStandPolar; smEr2Samples = targetEr2Samples;
            smSumNorm = targetSumNorm;
        }

        const bool stand0Active   = (targetGain[0] > 0.0005f || smGain[0] > 0.0005f);
        const bool stand1Active   = (targetGain[1] > 0.0005f || smGain[1] > 0.0005f);
        const bool stand2Active   = (targetGain[2] > 0.0005f || smGain[2] > 0.0005f);
        const bool stand3Active   = (targetGain[3] > 0.0005f || smGain[3] > 0.0005f);

        const bool mic2RoomActive = (! cfg.mic2DimMode)  && stand1Active;
        const bool mic3RoomActive = (! cfg.farShiftMode) && stand2Active;
        const bool mic4RoomActive = (! cfg.farShiftMode) && stand3Active;
        const bool anyRoomAmbActive = mic2RoomActive || mic3RoomActive || mic4RoomActive;
        const bool needRoomFdn = anyRoomAmbActive
                              || (stand0Active && (targetMicY[0] > 0.04f || mainCloseAmbFloor > 0.01f));

        const bool shift3Active   = cfg.farShiftMode && stand2Active;
        const bool shift4Active   = cfg.farShiftMode && stand3Active;
        const bool anyShiftActive = shift3Active || shift4Active;

        const bool doPhaseSafe  = cfg.phaseSafe;
        const bool doMainStereo = cfg.mainStereo;
        const bool doDeMud      = cfg.deMudOn;
        const bool doParPunch   = cfg.roomParallelPunch && (cfg.roomParallelAmt > 0.001f);
        const int  srcMode      = cfg.sourceIdx;

        const bool captureMainTap = (mainTapOut != nullptr)
                                 && (cfg.modeIdx == 1)
                                 && (mainTapOut->getNumChannels() >= 2)
                                 && (mainTapOut->getNumSamples() >= numSamples);
        float* mainTapL = captureMainTap ? mainTapOut->getWritePointer (0) : nullptr;
        float* mainTapR = captureMainTap ? mainTapOut->getWritePointer (1) : nullptr;

        // Procesamiento en mini-bloques de 64 muestras (vive en L1 + cadenas EQ/Comp por bloque)
        constexpr int kChunk = 64;
        alignas(16) float mainBufL[kChunk], mainBufR[kChunk];
        alignas(16) float ambBufL[kChunk],  ambBufR[kChunk];
        alignas(16) float fxBufL[kChunk],   fxBufR[kChunk];
        alignas(16) float dryRefBuf[kChunk], normBuf[kChunk];

        for (int offset = 0; offset < numSamples; offset += kChunk)
        {
            const int chunk = std::min (kChunk, numSamples - offset);

            for (int k = 0; k < chunk; ++k)
            {
                const int i = offset + k;

                if (needsSmoothing)
                {
                    for (size_t s = 0; s < 4; ++s)
                    {
                        smDelay[s]      += smoothCoeff * (targetDelay[s]      - smDelay[s]);
                        smPanL[s]       += smoothCoeff * (targetPanL[s]       - smPanL[s]);
                        smPanR[s]       += smoothCoeff * (targetPanR[s]       - smPanR[s]);
                        smGain[s]       += smoothCoeff * (targetGain[s]       - smGain[s]);
                        smMicY[s]       += smoothCoeff * (targetMicY[s]       - smMicY[s]);
                        smDirWeight[s]  += smoothCoeff * (targetDirWeight[s]  - smDirWeight[s]);
                        smAmbWeight[s]  += smoothCoeff * (targetAmbWeight[s]  - smAmbWeight[s]);
                        smWallDelayL[s] += smoothCoeff * (targetWallDelayL[s] - smWallDelayL[s]);
                        smWallDelayR[s] += smoothCoeff * (targetWallDelayR[s] - smWallDelayR[s]);
                        smWallGainL[s]  += smoothCoeff * (targetWallGainL[s]  - smWallGainL[s]);
                        smWallGainR[s]  += smoothCoeff * (targetWallGainR[s]  - smWallGainR[s]);
                    }
                    for (size_t s = 0; s < 4; ++s)
                        for (size_t e = 0; e < 6; ++e)
                        {
                            smStandEr[s][e]    += smoothCoeff * (targetStandEr[s][e]    - smStandEr[s][e]);
                            smStandPolar[s][e] += smoothCoeff * (targetStandPolar[s][e] - smStandPolar[s][e]);
                        }
                    for (size_t e2 = 0; e2 < 4; ++e2)
                        smEr2Samples[e2] += smoothCoeff * (targetEr2Samples[e2] - smEr2Samples[e2]);

                    smSumNorm += smoothCoeff * (targetSumNorm - smSumNorm);
                }

                lfoPhaseL += lfoIncL;
                if (lfoPhaseL >= twoPi) lfoPhaseL -= twoPi;
                lfoPhaseR += lfoIncR;
                if (lfoPhaseR >= twoPi) lfoPhaseR -= twoPi;

                const float dryL = left[i];
                const float dryR = right[i];
                dryRefBuf[k] = 0.5f * (std::abs (dryL) + std::abs (dryR));
                normBuf[k]   = smSumNorm * outGainSign;

                float srcL = dryL, srcR = dryR;
                if ((srcMode == 0 && ! doMainStereo) || srcMode == 4 || srcMode == 6)
                {
                    srcL = srcR = 0.5f * (dryL + dryR);
                }
                else if (srcMode == 3)
                {
                    srcL = dryL * 0.84f + dryR * 0.16f;
                    srcR = dryR * 0.84f + dryL * 0.16f;
                }

                erBufL[erWritePos] = srcL;
                erBufR[erWritePos] = srcR;

                float er2L = 0.0f, er2R = 0.0f;
                float fdnL = 0.0f, fdnR = 0.0f;
                float velL = 0.0f, velR = 0.0f;

                // Absorcion de superficie 2 bandas: Vidrio/Metro (fresco en medios-altos) vs Madera/Cabina (calido/absorbido)
                const float matLowBody = (rIdx == 0) ? (wLive ? 0.92f : 1.06f) : (wLive ? 0.96f : 0.86f);
                const float matHiBody  = (rIdx == 0) ? (wLive ? 1.06f : 0.86f) : (wLive ? 0.92f : 0.72f);

                if (needRoomFdn)
                {
                    const float r2_0L = readFracPtr (erBufL, smEr2Samples[0]);
                    const float r2_1R = readFracPtr (erBufR, smEr2Samples[1]);
                    const float r2_2L = readFracPtr (erBufL, smEr2Samples[2]);
                    const float r2_3R = readFracPtr (erBufR, smEr2Samples[3]);

                    const float rawEr2L = (r2_0L * 0.34f + r2_1R * 0.24f + r2_2L * 0.28f) * wallRef2;
                    const float rawEr2R = (r2_1R * 0.34f + r2_0L * 0.24f + r2_3R * 0.28f) * wallRef2;

                    er2DampLpL = rawEr2L * oneMinusEr2Damp + er2DampLpL * er2DampCoeff;
                    er2DampLpR = rawEr2R * oneMinusEr2Damp + er2DampLpR * er2DampCoeff;
                    er2L = er2DampLpL; er2R = er2DampLpR;

                    // Cuerpo temprano hibrido Velvet Noise (~42 ms, 0 ms latencia, 0 RAM extra!)
                    // 16 taps dispersos con signos alternos y decaimiento exponencial fisico del cuarto
                    static constexpr std::array<float, 16> vW {
                        0.125f, -0.118f,  0.111f, -0.104f,  0.097f, -0.090f,  0.083f, -0.076f,
                        0.069f, -0.062f,  0.056f, -0.050f,  0.044f, -0.039f,  0.034f, -0.029f
                    };
                    float vSumL = 0.0f, vSumR = 0.0f;
                    for (size_t v = 0; v < 16; ++v)
                    {
                        vSumL += erBufL[(erWritePos - velvetTapL[v]) & erMask] * vW[v];
                        vSumR += erBufR[(erWritePos - velvetTapR[v]) & erMask] * vW[v];
                    }
                    const float vScale = wallRef * (wLive ? 0.56f : 0.36f);
                    velvetLpL = (vSumL * vScale) * oneMinusErDamp + velvetLpL * erDampCoeff;
                    velvetLpR = (vSumR * vScale) * oneMinusErDamp + velvetLpR * erDampCoeff;
                    velL = velvetLpL;
                    velR = velvetLpR;

                    float fdnInL = srcL + er2L * 0.48f + velL * 0.30f;
                    float fdnInR = srcR + er2R * 0.48f + velR * 0.30f;
                    roomDiffuser.processStereo (fdnInL, fdnInR, roomDiffAmt);
                    roomFdn.processStereo (fdnInL, fdnInR, fdnL, fdnR);
                }

                float mL = 0.0f, mR = 0.0f;
                float aL = 0.0f, aR = 0.0f;
                float fL = 0.0f, fR = 0.0f;

                // ATRIL 1: CLOSE / FOCUS (Reflexiones 3D independientes + amortiguamiento real de pared)
                if (stand0Active)
                {
                    const float g = smGain[0] * smDirWeight[0];
                    const float yDist = smMicY[0];
                    const float dirW = juce::jmap (yDist, 0.0f, 1.0f, 0.98f, 0.34f);
                    const float ambW = juce::jmap (yDist, 0.0f, 1.0f, mainCloseAmbFloor, 0.68f) * smAmbWeight[0];

                    float dirL = mainProxShelf.processSample (0, readFracPtr (erBufL, smDelay[0]));
                    float dirR = mainProxShelf.processSample (1, readFracPtr (erBufR, smDelay[0]));

                    const float mainAirCoeff = yDist * mainAirMaxCoeff;
                    mainAirLpL = dirL * (1.0f - mainAirCoeff) + mainAirLpL * mainAirCoeff;
                    mainAirLpR = dirR * (1.0f - mainAirCoeff) + mainAirLpR * mainAirCoeff;
                    dirL = mainAirLpL; dirR = mainAirLpR;

                    const float latScale = juce::jmap (yDist, 0.0f, 1.0f, wLive ? 0.20f : 0.05f, 0.42f);
                    const float latL = readFracPtr (erBufL, smWallDelayL[0]) * smWallGainL[0] * latScale;
                    const float latR = readFracPtr (erBufR, smWallDelayR[0]) * smWallGainR[0] * latScale;

                    float erCardL = 0.0f, erCardR = 0.0f;
                    if (needRoomFdn)
                    {
                        const auto& e0 = smStandEr[0];
                        const auto& p0 = smStandPolar[0];
                        const float rLW = readFracPtr (erBufL, e0[0]) * p0[0];
                        const float rRW = readFracPtr (erBufR, e0[1]) * p0[1];
                        const float rFlL = readFracPtr (erBufL, e0[2]) * p0[2];
                        const float rFlR = readFracPtr (erBufR, e0[2]) * p0[2];
                        const float rClL = readFracPtr (erBufL, e0[3]) * p0[3];
                        const float rClR = readFracPtr (erBufR, e0[3]) * p0[3];
                        const float rBkL = readFracPtr (erBufL, e0[4]) * p0[4];
                        const float rBkR = readFracPtr (erBufR, e0[5]) * p0[5];

                        const float erSideL = (rLW * 0.48f + rRW * 0.28f) * sideErGain;
                        const float erSideR = (rRW * 0.48f + rLW * 0.28f) * sideErGain;
                        const float erVertL = rFlL * 0.28f * floorErGain + rClR * 0.24f;
                        const float erVertR = rFlR * 0.28f * floorErGain + rClL * 0.24f;
                        const float erBackL = rBkL * 0.26f + rBkR * 0.16f;
                        const float erBackR = rBkR * 0.26f + rBkL * 0.16f;

                        const float rawC_L = (erSideL + erVertL + erBackL) * wallRef + er2L * 0.52f + velL * 0.24f;
                        const float rawC_R = (erSideR + erVertR + erBackR) * wallRef + er2R * 0.52f + velR * 0.24f;
                        standErLpL[0] = rawC_L * oneMinusErDamp + standErLpL[0] * erDampCoeff;
                        standErLpR[0] = rawC_R * oneMinusErDamp + standErLpR[0] * erDampCoeff;
                        standErLoL[0] += erMatLowCoeff * (standErLpL[0] - standErLoL[0]);
                        standErLoR[0] += erMatLowCoeff * (standErLpR[0] - standErLoR[0]);
                        erCardL = standErLoL[0] * matLowBody + (standErLpL[0] - standErLoL[0]) * matHiBody;
                        erCardR = standErLoR[0] * matLowBody + (standErLpR[0] - standErLoR[0]) * matHiBody;
                    }

                    float sL = dirL * dirW + latL + (erCardL * 0.70f + fdnL * 0.44f) * ambW;
                    float sR = dirR * dirW + latR + (erCardR * 0.70f + fdnR * 0.44f) * ambW;

                    sL = mainMicVoice.processSample (0, sL);
                    sR = mainMicVoice.processSample (1, sR);

                    if (! doMainStereo)
                        sL = sR = 0.5f * (sL + sR);

                    mL = sL * smPanL[0] * g;
                    mR = sR * smPanR[0] * g;
                }

                // ATRIL 2: DIMENSION D (paralelo puro sin sala) vs ROOM PAIR (3D ER independientes)
                if (stand1Active)
                {
                    if (cfg.mic2DimMode)
                    {
                        float dL = 0.0f, dR = 0.0f;
                        mic2Dimension.processStereo (srcL, srcR, cfg.micX[1], smMicY[1], pairW, dL, dR);
                        const float g = smGain[1] * 0.78f;
                        fL += dL * g;
                        fR += dR * g;
                    }
                    else
                    {
                        const float g = smGain[1] * 0.85f * smDirWeight[1];
                        const float yDist = smMicY[1];
                        const float dirW = juce::jmap (yDist, 0.0f, 1.0f, 0.74f, 0.18f);
                        const float ambW = juce::jmap (yDist, 0.0f, 1.0f, 0.25f, 0.90f) * smAmbWeight[1];

                        float dirL = readFracPtr (erBufL, smDelay[1]);
                        float dirR = readFracPtr (erBufR, smDelay[1]);

                        const float pairAirCoeff = juce::jmap (yDist, 0.0f, 1.0f, 0.0f, pairAirMaxCoeff);
                        airLpL = dirL * (1.0f - pairAirCoeff) + airLpL * pairAirCoeff;
                        airLpR = dirR * (1.0f - pairAirCoeff) + airLpR * pairAirCoeff;
                        dirL = airLpL; dirR = airLpR;

                        const float midDir  = 0.5f * (dirL + dirR);
                        const float sideDir = 0.5f * (dirL - dirR) * juce::jmap (pairW, 0.0f, 1.5f, 0.50f, 1.25f);
                        const float pL = (midDir + sideDir) * dirW;
                        const float pR = (midDir - sideDir) * dirW;

                        const float latScale = juce::jmap (yDist, 0.0f, 1.0f, 0.32f, 1.10f);
                        const float latL = readFracPtr (erBufL, smWallDelayL[1]) * smWallGainL[1] * latScale;
                        const float latR = readFracPtr (erBufR, smWallDelayR[1]) * smWallGainR[1] * latScale;

                        const auto& e1 = smStandEr[1];
                        const auto& p1 = smStandPolar[1];
                        const float rLW = readFracPtr (erBufL, e1[0]) * p1[0];
                        const float rRW = readFracPtr (erBufR, e1[1]) * p1[1];
                        const float rFlL = readFracPtr (erBufL, e1[2]) * p1[2];
                        const float rFlR = readFracPtr (erBufR, e1[2]) * p1[2];
                        const float rClL = readFracPtr (erBufL, e1[3]) * p1[3];
                        const float rClR = readFracPtr (erBufR, e1[3]) * p1[3];
                        const float rBkL = readFracPtr (erBufL, e1[4]) * p1[4];
                        const float rBkR = readFracPtr (erBufR, e1[5]) * p1[5];

                        const float erSideL = (rLW * 0.56f + rRW * 0.34f) * sideErGain;
                        const float erSideR = (rRW * 0.56f + rLW * 0.34f) * sideErGain;
                        const float erVertL = rFlL * 0.24f * floorErGain + rClR * 0.22f;
                        const float erVertR = rFlR * 0.24f * floorErGain + rClL * 0.22f;
                        const float erBackL = rBkL * 0.34f + rBkR * 0.22f;
                        const float erBackR = rBkR * 0.34f + rBkL * 0.22f;

                        const float rawF8_L = (erSideL + erVertL + erBackL) * wallRef + er2L * 0.85f + velL * 0.42f;
                        const float rawF8_R = (erSideR + erVertR + erBackR) * wallRef + er2R * 0.85f + velR * 0.42f;
                        standErLpL[1] = rawF8_L * oneMinusErDamp + standErLpL[1] * erDampCoeff;
                        standErLpR[1] = rawF8_R * oneMinusErDamp + standErLpR[1] * erDampCoeff;
                        standErLoL[1] += erMatLowCoeff * (standErLpL[1] - standErLoL[1]);
                        standErLoR[1] += erMatLowCoeff * (standErLpR[1] - standErLoR[1]);
                        const float er1L = standErLoL[1] * matLowBody + (standErLpL[1] - standErLoL[1]) * matHiBody;
                        const float er1R = standErLoR[1] * matLowBody + (standErLpR[1] - standErLoR[1]) * matHiBody;

                        float rL = latL + (er1L * 0.76f + fdnL * 0.88f) * ambW;
                        float rR = latR + (er1R * 0.76f + fdnR * 0.88f) * ambW;

                        if (doPhaseSafe)
                        {
                            rL = pairDecorL2.processSample (pairDecorL.processSample (midPhaseHpf.processSample (0, rL)));
                            rR = pairDecorR2.processSample (pairDecorR.processSample (midPhaseHpf.processSample (1, rR)));
                        }

                        const float rMid  = 0.5f * (rL + rR);
                        const float rSide = 0.5f * (rL - rR) * pairW;

                        aL += (pL + rMid + rSide) * smPanL[1] * g;
                        aR += (pR + rMid - rSide) * smPanR[1] * g;
                    }
                }

                // ATRILES 3 Y 4: MICROSHIFT (paralelo puro sin sala) vs FAR ROOM (3D ER independientes)
                if (cfg.farShiftMode)
                {
                    if (anyShiftActive)
                    {
                        farMicroShift.pushInput (srcL, srcR);
                        float sh3 = 0.0f, sh4 = 0.0f;
                        farMicroShift.processStands (cfg.micX[2], smMicY[2], shift3Active, sh3,
                                                     cfg.micX[3], smMicY[3], shift4Active, sh4);

                        float sL = 0.0f, sR = 0.0f;
                        if (shift3Active)
                        {
                            const float g3 = smGain[2] * 0.74f;
                            sL += sh3 * smPanL[2] * g3;
                            sR += sh3 * smPanR[2] * g3;
                        }
                        if (shift4Active)
                        {
                            const float g4 = smGain[3] * 0.74f;
                            sL += sh4 * smPanL[3] * g4;
                            sR += sh4 * smPanR[3] * g4;
                        }

                        const float shWidth = juce::jmap (pairW, 0.0f, 1.5f, 0.55f, 1.32f);
                        const float shMid   = 0.5f * (sL + sR);
                        const float shSide  = 0.5f * (sL - sR) * shWidth;
                        fL += (shMid + shSide);
                        fR += (shMid - shSide);
                    }
                }
                else
                {
                    if (stand2Active)
                    {
                        const float g = smGain[2] * 0.80f * smDirWeight[2];
                        const float yDist = smMicY[2];
                        const float farDirW = juce::jmap (yDist, 0.0f, 1.0f, 0.70f, 0.22f);
                        const float farAmbW = juce::jmap (yDist, 0.0f, 1.0f, 0.22f, 1.00f) * smAmbWeight[2];
                        const float modL = doPhaseSafe ? 0.0f : (AnalogDspFast::fastSin (lfoPhaseL) * modDepthSamps);
                        const float dFarL = smDelay[2] + modL;

                        float dirMonoL = 0.65f * readFracPtr (erBufL, dFarL) + 0.35f * readFracPtr (erBufR, dFarL);
                        const float farAirCoeff = juce::jmap (yDist, 0.0f, 1.0f, 0.0f, airMaxCoeff);
                        farAirLpL = dirMonoL * (1.0f - farAirCoeff) + farAirLpL * farAirCoeff;
                        dirMonoL = farAirLpL;

                        const float latScale = juce::jmap (yDist, 0.0f, 1.0f, 0.32f, 0.96f);
                        const float latL = (readFracPtr (erBufL, smWallDelayL[2]) * smWallGainL[2]
                                         + readFracPtr (erBufR, smWallDelayR[2]) * smWallGainR[2] * 0.50f) * latScale;

                        const auto& e2 = smStandEr[2];
                        const auto& p2 = smStandPolar[2];
                        const float erSide2 = (readFracPtr (erBufL, e2[0]) * p2[0] * 0.44f + readFracPtr (erBufR, e2[1]) * p2[1] * 0.26f) * sideErGain;
                        const float erVert2 = readFracPtr (erBufL, e2[2]) * p2[2] * 0.26f * floorErGain + readFracPtr (erBufR, e2[3]) * p2[3] * 0.22f;
                        const float erBack2 = readFracPtr (erBufL, e2[4]) * p2[4] * 0.24f + readFracPtr (erBufR, e2[5]) * p2[5] * 0.16f;
                        const float rawEr2  = (erSide2 + erVert2 + erBack2) * wallRef + er2L * 0.82f + velL * 0.44f;
                        standErLpL[2] = rawEr2 * oneMinusErDamp + standErLpL[2] * erDampCoeff;
                        standErLoL[2] += erMatLowCoeff * (standErLpL[2] - standErLoL[2]);
                        const float er2Out = standErLoL[2] * matLowBody + (standErLpL[2] - standErLoL[2]) * matHiBody;

                        const float rL = latL + (er2Out * 0.74f + fdnL * 0.92f) * farAmbW;
                        float capsuleL = dirMonoL * farDirW + rL;

                        if (doPhaseSafe)
                            capsuleL = farLDecor2.processSample (farLDecor.processSample (airPhaseHpf.processSample (0, capsuleL)));

                        aL += capsuleL * smPanL[2] * g;
                        aR += capsuleL * smPanR[2] * g;
                    }

                    if (stand3Active)
                    {
                        const float g = smGain[3] * 0.80f * smDirWeight[3];
                        const float yDist = smMicY[3];
                        const float farDirW = juce::jmap (yDist, 0.0f, 1.0f, 0.70f, 0.22f);
                        const float farAmbW = juce::jmap (yDist, 0.0f, 1.0f, 0.22f, 1.00f) * smAmbWeight[3];
                        const float modR = doPhaseSafe ? 0.0f : (AnalogDspFast::fastSin (lfoPhaseR) * modDepthSamps);
                        const float dFarR = smDelay[3] + modR;

                        float dirMonoR = 0.35f * readFracPtr (erBufL, dFarR) + 0.65f * readFracPtr (erBufR, dFarR);
                        const float farAirCoeff = juce::jmap (yDist, 0.0f, 1.0f, 0.0f, airMaxCoeff);
                        farAirLpR = dirMonoR * (1.0f - farAirCoeff) + farAirLpR * farAirCoeff;
                        dirMonoR = farAirLpR;

                        const float latScale = juce::jmap (yDist, 0.0f, 1.0f, 0.32f, 0.96f);
                        const float latR = (readFracPtr (erBufR, smWallDelayR[3]) * smWallGainR[3]
                                         + readFracPtr (erBufL, smWallDelayL[3]) * smWallGainL[3] * 0.50f) * latScale;

                        const auto& e3 = smStandEr[3];
                        const auto& p3 = smStandPolar[3];
                        const float erSide3 = (readFracPtr (erBufR, e3[1]) * p3[1] * 0.44f + readFracPtr (erBufL, e3[0]) * p3[0] * 0.26f) * sideErGain;
                        const float erVert3 = readFracPtr (erBufR, e3[2]) * p3[2] * 0.26f * floorErGain + readFracPtr (erBufL, e3[3]) * p3[3] * 0.22f;
                        const float erBack3 = readFracPtr (erBufR, e3[5]) * p3[5] * 0.24f + readFracPtr (erBufL, e3[4]) * p3[4] * 0.16f;
                        const float rawEr3  = (erSide3 + erVert3 + erBack3) * wallRef + er2R * 0.82f + velR * 0.44f;
                        standErLpR[3] = rawEr3 * oneMinusErDamp + standErLpR[3] * erDampCoeff;
                        standErLoR[3] += erMatLowCoeff * (standErLpR[3] - standErLoR[3]);
                        const float er3Out = standErLoR[3] * matLowBody + (standErLpR[3] - standErLoR[3]) * matHiBody;

                        const float rR = latR + (er3Out * 0.74f + fdnR * 0.92f) * farAmbW;
                        float capsuleR = dirMonoR * farDirW + rR;

                        if (doPhaseSafe)
                            capsuleR = farRDecor2.processSample (farRDecor.processSample (deccaPhaseHpf.processSample (1, capsuleR)));

                        aL += capsuleR * smPanL[3] * g;
                        aR += capsuleR * smPanR[3] * g;
                    }
                }

                mainBufL[k] = mL;
                mainBufR[k] = mR;
                ambBufL[k]  = aL;
                ambBufR[k]  = aR;
                fxBufL[k]   = fL;
                fxBufR[k]   = fR;

                erWritePos = (erWritePos + 1) & erMask;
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
                    roomPunchComp.processStereoBlock (ambBufL, ambBufR, chunk, cfg.roomParallelAmt, dummyGr);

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
        mainMicVoice.reset(); ambMicVoice.reset();
        roomCleaner.reset();
        mic2Dimension.reset();
        farMicroShift.reset();
        roomPunchComp.reset();
        midPhaseHpf.reset(); airPhaseHpf.reset(); deccaPhaseHpf.reset();
        mainProxShelf.reset();
        roomLowShelf.reset(); roomMidPeak.reset(); roomHighShelf.reset(); roomAirTailShelf.reset();
        roomBoomDip.reset(); roomSubHpf.reset();
        deMudHpf.reset(); deMudDip.reset();
        mainAirLpL = mainAirLpR = 0.0f;
        airLpL = airLpR = 0.0f;
        farAirLpL = farAirLpR = 0.0f;
        standErLpL.fill (0.0f);
        standErLpR.fill (0.0f);
        standErLoL.fill (0.0f);
        standErLoR.fill (0.0f);
        velvetLpL = velvetLpR = 0.0f;
        er2DampLpL = er2DampLpR = 0.0f;
        ambTransFastL = ambTransFastR = 0.0f;
        ambTransSlowL = ambTransSlowR = 0.0f;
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

    inline float readFracPtr (const float* buf, float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 0.0f, static_cast<float> (erBufSize - 4));
        const auto dInt = static_cast<size_t> (d);
        const float frac = d - static_cast<float> (dInt);
        const size_t idx0 = (erWritePos - dInt) & erMask;
        const size_t idx1 = (idx0 - 1) & erMask;
        return buf[idx0] + frac * (buf[idx1] - buf[idx0]);
    }

    double sr = 44100.0;
    float srScale44k = 1.0f;
    size_t erBufSize = 16384, erMask = 16383, erWritePos = 0, erClearCursor = 0;
    std::vector<float> erStorage;

    float mainAirLpL = 0.0f, mainAirLpR = 0.0f;
    float airLpL = 0.0f, airLpR = 0.0f;
    float farAirLpL = 0.0f, farAirLpR = 0.0f;
    std::array<float, 4> standErLpL {}, standErLpR {};
    std::array<float, 4> standErLoL {}, standErLoR {};
    float erMatLowCoeff = 0.04f;
    std::array<size_t, 16> velvetTapL {}, velvetTapR {};
    float velvetLpL = 0.0f, velvetLpR = 0.0f;
    float er2DampLpL = 0.0f, er2DampLpR = 0.0f;

    float transFastCoeff = 0.01f, transSlowCoeff = 0.001f;
    float ambTransFastL = 0.0f, ambTransFastR = 0.0f;
    float ambTransSlowL = 0.0f, ambTransSlowR = 0.0f;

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
    bool lastFarShiftMode = true;

    float lfoPhaseL = 0.0f, lfoPhaseR = 1.5707963f;

    float smoothCoeff = 0.001f;
    bool smoothInitialized = false;
    std::array<float, 4> smDelay {}, smPanL {}, smPanR {}, smGain {}, smMicY {};
    std::array<float, 4> smDirWeight {}, smAmbWeight {};
    std::array<float, 4> smWallDelayL {}, smWallDelayR {}, smWallGainL {}, smWallGainR {};
    std::array<std::array<float, 6>, 4> smStandEr {};
    std::array<std::array<float, 6>, 4> smStandPolar {};
    std::array<float, 4> smEr2Samples {};

    FirstOrderAllPass pairDecorL, pairDecorL2, pairDecorR, pairDecorR2;
    FirstOrderAllPass farLDecor, farLDecor2, farRDecor, farRDecor2;
    StereoAllPassDiffuserN<4> roomDiffuser;
    ModernTwoBandDeHarsh roomCleaner;
    Mic2DimensionStage mic2Dimension;
    FarDualMicroShift farMicroShift;
    StereoBiquad mainMicVoice, ambMicVoice;
    StereoBiquad midPhaseHpf, airPhaseHpf, deccaPhaseHpf, mainProxShelf;
    StereoBiquad roomLowShelf, roomMidPeak, roomHighShelf, roomAirTailShelf;
    StereoBiquad roomBoomDip, roomSubHpf, deMudHpf, deMudDip;
    ModernHadamardFDN16 roomFdn;
    ModernDynamicsStage roomPunchComp;
    ModernDelayAndChamber delayAndChamber;
};
