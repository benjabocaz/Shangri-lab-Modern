#pragma once
#include <juce_dsp/juce_dsp.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include "ModernModules.h"
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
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
// Difusor All-Pass Estereo de 4 Etapas (Acustica moderna limpia)
//==============================================================================
class StereoAllPassDiffuser
{
public:
    static constexpr int NumStages = 4;

    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        static constexpr std::array<float, NumStages> delayMsL { 4.7f, 7.9f, 12.3f, 18.1f };
        static constexpr std::array<float, NumStages> delayMsR { 5.3f, 8.7f, 13.7f, 19.9f };

        for (size_t s = 0; s < NumStages; ++s)
        {
            const size_t lenL = std::max<size_t> (16, static_cast<size_t> (delayMsL[s] * 0.001f * static_cast<float> (sr)));
            const size_t lenR = std::max<size_t> (16, static_cast<size_t> (delayMsR[s] * 0.001f * static_cast<float> (sr)));
            bufL[s].assign (lenL, 0.0f);
            bufR[s].assign (lenR, 0.0f);
            posL[s] = 0;
            posR[s] = 0;
        }
    }

    void reset()
    {
        for (size_t s = 0; s < NumStages; ++s)
        {
            std::fill (bufL[s].begin(), bufL[s].end(), 0.0f);
            std::fill (bufR[s].begin(), bufR[s].end(), 0.0f);
            posL[s] = 0;
            posR[s] = 0;
        }
    }

    inline void processStereo (float& l, float& r, float diffusion) noexcept
    {
        const float g = std::clamp (diffusion, 0.0f, 0.68f);
        if (g < 0.005f) return;

        for (size_t s = 0; s < NumStages; ++s)
        {
            auto& bL = bufL[s];
            const size_t pL = posL[s];
            const float dL = bL[pL];
            const float vL = l - g * dL;
            bL[pL] = vL;
            l = dL + g * vL;
            posL[s] = (pL + 1 < bL.size()) ? (pL + 1) : 0;

            auto& bR = bufR[s];
            const size_t pR = posR[s];
            const float dR = bR[pR];
            const float vR = r - g * dR;
            bR[pR] = vR;
            r = dR + g * vR;
            posR[s] = (pR + 1 < bR.size()) ? (pR + 1) : 0;
        }
    }

private:
    double sr = 44100.0;
    std::array<std::vector<float>, NumStages> bufL, bufR;
    std::array<size_t, NumStages> posL {}, posR {};
};

//==============================================================================
// Supresor Dinamico de 4 Bandas (Estilo Soothe 0ms — Salas Brillantes sin Chillon)
// Controla: 1) Barro (210-400 Hz), 2) Caja/Nasal (900-1450 Hz),
//           3) Aspereza (2.5-5.0 kHz), 4) Sibilancia/Brillo filo (6.2-9.5 kHz)
//==============================================================================
class ModernFourBandDeHarsh
{
public:
    void prepare (double sampleRate)
    {
        const double sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        // 1 filtro Band-Pass por banda (mitad de CPU que HPF+LPF)
        mudBp.prepare (sr);   mudBp.setBandPass   (290.0f,  1.25f);
        boxBp.prepare (sr);   boxBp.setBandPass   (1150.0f, 1.45f);
        harshBp.prepare (sr); harshBp.setBandPass (3600.0f, 1.35f);
        sibBp.prepare (sr);   sibBp.setBandPass   (7800.0f, 1.50f);

        atkCoeff = 1.0f - std::exp (-1.0f / (0.0030f * fs));
        relCoeff = 1.0f - std::exp (-1.0f / (0.0480f * fs));
        reset();
    }

    void reset()
    {
        mudBp.reset(); boxBp.reset(); harshBp.reset(); sibBp.reset();
        refEnv = 0.0f;
        mudEnv.fill (0.0f); boxEnv.fill (0.0f); harshEnv.fill (0.0f); sibEnv.fill (0.0f);
    }

    inline void processStereo (float& wetL, float& wetR, float dryRefLevel) noexcept
    {
        const float rCoeff = (dryRefLevel > refEnv) ? atkCoeff : relCoeff;
        refEnv += rCoeff * (dryRefLevel - refEnv);

        const float activeGate = std::clamp (refEnv * 24.0f, 0.0f, 1.0f);
        const float invRefNorm = 1.0f / (refEnv + 0.032f);

        const float mudThresh   = 0.0045f + refEnv * 0.20f;
        const float boxThresh   = 0.0040f + refEnv * 0.18f;
        const float harshThresh = 0.0035f + refEnv * 0.15f;
        const float sibThresh   = 0.0028f + refEnv * 0.12f;

        auto cleanChannel = [&] (int ch, float& w) noexcept
        {
            const auto c = static_cast<size_t> (ch);

            const float mudBand = mudBp.processSample (ch, w);
            const float absMud = std::abs (mudBand);
            mudEnv[c] += ((absMud > mudEnv[c]) ? atkCoeff : relCoeff) * (absMud - mudEnv[c]);
            w -= mudBand * std::clamp (std::max (0.0f, mudEnv[c] - mudThresh) * invRefNorm * 2.0f * activeGate, 0.0f, 0.40f);

            const float boxBand = boxBp.processSample (ch, w);
            const float absBox = std::abs (boxBand);
            boxEnv[c] += ((absBox > boxEnv[c]) ? atkCoeff : relCoeff) * (absBox - boxEnv[c]);
            w -= boxBand * std::clamp (std::max (0.0f, boxEnv[c] - boxThresh) * invRefNorm * 1.9f * activeGate, 0.0f, 0.36f);

            const float harshBand = harshBp.processSample (ch, w);
            const float absHarsh = std::abs (harshBand);
            harshEnv[c] += ((absHarsh > harshEnv[c]) ? atkCoeff : relCoeff) * (absHarsh - harshEnv[c]);
            w -= harshBand * std::clamp (std::max (0.0f, harshEnv[c] - harshThresh) * invRefNorm * 2.1f * activeGate, 0.0f, 0.38f);

            const float sibBand = sibBp.processSample (ch, w);
            const float absSib = std::abs (sibBand);
            sibEnv[c] += ((absSib > sibEnv[c]) ? atkCoeff : relCoeff) * (absSib - sibEnv[c]);
            w -= sibBand * std::clamp (std::max (0.0f, sibEnv[c] - sibThresh) * invRefNorm * 2.4f * activeGate, 0.0f, 0.46f);
        };

        cleanChannel (0, wetL);
        cleanChannel (1, wetR);
    }

private:
    StereoBiquad mudBp, boxBp, harshBp, sibBp;
    float atkCoeff = 0.005f, relCoeff = 0.0004f;
    float refEnv = 0.0f;
    std::array<float, 2> mudEnv {}, boxEnv {}, harshEnv {}, sibEnv {};
};

//==============================================================================
// Mic2DynamicMicroShift (MicroShift 3D en el Mic 2: Tight cerca, Loose lejos)
// Foco de frecuencia automatico segun SOURCE under the hood + graves protegidos
//==============================================================================
class Mic2DynamicMicroShift
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        size_t needed = static_cast<size_t> (sr * 0.120);
        bufSize = 1;
        while (bufSize < needed) bufSize <<= 1;
        mask = bufSize - 1;

        ringL.assign (bufSize, 0.0f);
        ringR.assign (bufSize, 0.0f);
        lowBufL.assign (bufSize, 0.0f);
        lowBufR.assign (bufSize, 0.0f);

        xoverBand.prepare (sr, 240.0f);
        smoothCoeff = 1.0f - std::exp (-1.0f / (0.025f * fs));
        lastSourceIdx = -1;
        reset();
    }

    void reset()
    {
        std::fill (ringL.begin(), ringL.end(), 0.0f);
        std::fill (ringR.begin(), ringR.end(), 0.0f);
        std::fill (lowBufL.begin(), lowBufL.end(), 0.0f);
        std::fill (lowBufR.begin(), lowBufR.end(), 0.0f);
        writePos = 0;
        xoverBand.reset();
        grainPhaseL = 0.0f;
        grainPhaseR = 0.5f;
        smDepthY = 0.42f;
        smDetuneX = 0.0f;
        smInitialized = false;
    }

    void setSourceFocus (int sourceIdx) noexcept
    {
        const int s = std::clamp (sourceIdx, 0, 6);
        if (s == lastSourceIdx) return;
        lastSourceIdx = s;

        float splitHz = 240.0f;
        switch (s)
        {
            case 0: splitHz = 260.0f; break;
            case 1: splitHz = 220.0f; break;
            case 2: splitHz = 190.0f; break;
            case 3: splitHz = 210.0f; break;
            case 4:
            case 5: splitHz = 185.0f; break;
            case 6: splitHz = 360.0f; break;
        }
        xoverBand.prepare (sr, splitHz);
    }

    // mic2X (-1..1): abs(mic2X) controla DETUNE estatico (+/- 4 cents centro .. +/- 15 cents bordes)
    // mic2Y (0..1):  controla DELAY (0 = Tight ~5 ms .. 1 = Loose ~22 ms)
    inline void processStereo (float& inL, float& inR, float mic2X, float mic2Y, float pairSpread) noexcept
    {
        const float fs = static_cast<float> (sr);
        const float targetY = std::clamp (mic2Y, 0.0f, 1.0f);
        const float targetX = std::clamp (std::abs (mic2X), 0.0f, 1.0f);

        if (! smInitialized)
        {
            smDepthY  = targetY;
            smDetuneX = targetX;
            smInitialized = true;
        }
        smDepthY  += smoothCoeff * (targetY - smDepthY);
        smDetuneX += smoothCoeff * (targetX - smDetuneX);

        // Eje Y: Tight (5 ms) -> Loose (22 ms)
        const float baseDelaySamps = juce::jmap (smDepthY, 0.0f, 1.0f, 0.0050f, 0.0220f) * fs;
        const float grainWinSamps  = 0.036f * fs; // Ventana 36 ms suave con crossfade Hann

        // Eje X: Detune estatico en cents (+cents en L, -cents en R, sin vaiven LFO)
        const float detuneCents = juce::jmap (smDetuneX, 0.0f, 1.0f, 4.5f, 15.5f);
        const float ratioUp     = AnalogDspFast::fastExp2 ( detuneCents / 1200.0f);
        const float ratioDown   = AnalogDspFast::fastExp2 (-detuneCents / 1200.0f);

        // Velocidad de lectura de los granos (en ciclos de ventana por muestra)
        const float incUp   = (1.0f - ratioUp)   / grainWinSamps; // negativo -> lectura avanza hacia adelante
        const float incDown = (1.0f - ratioDown) / grainWinSamps; // positivo -> lectura retrasa suavemente

        grainPhaseL += incUp;
        if (grainPhaseL < 0.0f)  grainPhaseL += 1.0f;
        if (grainPhaseL >= 1.0f) grainPhaseL -= 1.0f;

        grainPhaseR += incDown;
        if (grainPhaseR < 0.0f)  grainPhaseR += 1.0f;
        if (grainPhaseR >= 1.0f) grainPhaseR -= 1.0f;

        float lowL = 0.0f, hiL = 0.0f;
        float lowR = 0.0f, hiR = 0.0f;
        xoverBand.processSample (0, inL, lowL, hiL);
        xoverBand.processSample (1, inR, lowR, hiR);

        ringL[writePos]   = hiL;
        ringR[writePos]   = hiR;
        lowBufL[writePos] = lowL;
        lowBufR[writePos] = lowR;

        // Doble grano desfasado 0.5 con ventana triangular/Hann para cero clicks
        auto readGrain = [&] (const std::vector<float>& buf, float ph, float extraDelay) noexcept -> float
        {
            const float ph2 = (ph >= 0.5f) ? (ph - 0.5f) : (ph + 0.5f);
            const float w1  = 0.5f - 0.5f * AnalogDspFast::fastSin ((ph  * 2.0f - 0.5f) * juce::MathConstants<float>::pi);
            const float w2  = 0.5f - 0.5f * AnalogDspFast::fastSin ((ph2 * 2.0f - 0.5f) * juce::MathConstants<float>::pi);
            const float s1  = readFrac (buf, baseDelaySamps + extraDelay + ph  * grainWinSamps);
            const float s2  = readFrac (buf, baseDelaySamps + extraDelay + ph2 * grainWinSamps);
            return s1 * w1 + s2 * w2;
        };

        // L ligeramente mas adelantado (+cents), R con leve desfase extra (-cents)
        const float shL = readGrain (ringL, grainPhaseL, 0.0f);
        const float shR = readGrain (ringR, grainPhaseR, 0.0022f * fs);

        const float widthGain = juce::jmap (std::clamp (pairSpread, 0.0f, 1.5f), 0.0f, 1.5f, 0.72f, 1.25f);
        const float midHi  = 0.5f * (shL + shR);
        const float sideHi = 0.5f * (shL - shR) * widthGain;

        const float alignedLowL = readFrac (lowBufL, baseDelaySamps);
        const float alignedLowR = readFrac (lowBufR, baseDelaySamps);

        inL = alignedLowL - (midHi + sideHi);
        inR = alignedLowR - (midHi - sideHi);

        writePos = (writePos + 1) & mask;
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
    size_t bufSize = 8192, mask = 8191, writePos = 0;
    std::vector<float> ringL, ringR, lowBufL, lowBufR;
    LR2SplitStereo xoverBand;

    float smoothCoeff = 0.001f;
    float grainPhaseL = 0.0f, grainPhaseR = 0.5f;
    float smDepthY = 0.42f, smDetuneX = 0.0f;
    bool smInitialized = false;
    int lastSourceIdx = -1;
};

//==============================================================================
// Hadamard FDN de 8 Lineas (Acustica moderna limpia y sedosa)
//==============================================================================
class ModernHadamardFDN
{
public:
    static constexpr int NumLines = 8;

    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        size_t needed = static_cast<size_t> (sr * 0.25);
        bufSize = 1;
        while (bufSize < needed) bufSize <<= 1;
        mask = bufSize - 1;

        for (auto& line : lines) line.assign (bufSize, 0.0f);
        for (size_t i = 0; i < NumLines; ++i)
            lfoInc[i] = juce::MathConstants<float>::twoPi * lfoRates[i] / fs;

        dcCoeff = std::exp (-juce::MathConstants<float>::twoPi * 24.0f / fs);
        reset();
    }

    void reset()
    {
        for (auto& line : lines) std::fill (line.begin(), line.end(), 0.0f);
        lpState.fill (0.0f);
        hpState.fill (0.0f);
        dcIn.fill (0.0f);
        dcOut.fill (0.0f);
        writePos = 0;
        for (int i = 0; i < NumLines; ++i)
            lfoPhase[static_cast<size_t> (i)] = static_cast<float> (i) * 0.785f;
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
            baseDelaySamples[i] = std::clamp (delayMs[i] * 0.001f * fs,
                                              32.0f, static_cast<float> (bufSize - 64));
            const float delaySec = baseDelaySamples[i] / fs;
            lineGain[i] = std::min (0.990f, std::pow (10.0f, -3.0f * delaySec / rt60));
        }
    }

    inline void processStereo (float inL, float inR, float& outL, float& outR) noexcept
    {
        const float oneMinusDamp = 1.0f - damp;
        constexpr float twoPi = juce::MathConstants<float>::twoPi;
        std::array<float, NumLines> delayed {};

        for (size_t i = 0; i < NumLines; ++i)
        {
            lfoPhase[i] += lfoInc[i];
            if (lfoPhase[i] >= twoPi)
                lfoPhase[i] -= twoPi;

            const float d = baseDelaySamples[i] + AnalogDspFast::fastSin (lfoPhase[i]) * modDepthSamples;
            const auto dInt = static_cast<size_t> (d);
            const float frac = d - static_cast<float> (dInt);

            const size_t idx0 = (writePos - dInt) & mask;
            const size_t idx1 = (idx0 - 1) & mask;
            const float sample = lines[i][idx0] * (1.0f - frac) + lines[i][idx1] * frac;

            lpState[i] = sample * oneMinusDamp + lpState[i] * damp;

            hpState[i] += hpCoeff * (lpState[i] - hpState[i]);
            const float shaped = lpState[i] - hpState[i] * 0.30f;

            const float dc = shaped - dcIn[i] + dcCoeff * dcOut[i];
            dcIn[i] = shaped;
            dcOut[i] = dc;
            delayed[i] = dc * lineGain[i];
        }

        const float a0 = delayed[0] + delayed[1], a1 = delayed[0] - delayed[1];
        const float a2 = delayed[2] + delayed[3], a3 = delayed[2] - delayed[3];
        const float a4 = delayed[4] + delayed[5], a5 = delayed[4] - delayed[5];
        const float a6 = delayed[6] + delayed[7], a7 = delayed[6] - delayed[7];

        const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

        constexpr float norm = 0.35355339059f;
        std::array<float, NumLines> mixed {
            (b0 + b4) * norm, (b1 + b5) * norm, (b2 + b6) * norm, (b3 + b7) * norm,
            (b0 - b4) * norm, (b1 - b5) * norm, (b2 - b6) * norm, (b3 - b7) * norm
        };

        const float sL = inL * 0.35f, sR = inR * 0.35f;
        lines[0][writePos] = mixed[0] + sL; lines[1][writePos] = mixed[1] + sR;
        lines[2][writePos] = mixed[2] + sR; lines[3][writePos] = mixed[3] + sL;
        lines[4][writePos] = mixed[4] - sL; lines[5][writePos] = mixed[5] - sR;
        lines[6][writePos] = mixed[6] - sR; lines[7][writePos] = mixed[7] - sL;
        writePos = (writePos + 1) & mask;

        outL = 0.32f * (delayed[0] - delayed[3] + delayed[5] - delayed[6]);
        outR = 0.32f * (delayed[1] - delayed[2] + delayed[4] - delayed[7]);
    }

private:
    static constexpr std::array<float, NumLines> lfoRates {
        0.17f, 0.23f, 0.29f, 0.37f, 0.41f, 0.47f, 0.53f, 0.61f
    };

    double sr = 44100.0;
    size_t bufSize = 16384, mask = 16383, writePos = 0;
    float rt60 = 1.6f, damp = 0.32f, hpCoeff = 0.015f, dcCoeff = 0.9966f, modDepthSamples = 6.0f;
    std::array<std::vector<float>, NumLines> lines;
    std::array<float, NumLines> baseDelaySamples {}, lineGain {}, lpState {}, hpState {}, dcIn {}, dcOut {}, lfoPhase {}, lfoInc {};
};

//==============================================================================
// ModernDelayAndChamber (Rack Derecho):
// 0: Digital Delay Sync | 1: Ping-Pong Clean | 2: Modern Plate | 3: Glass Hall | 4: Custom WAV IR
// Incluye Auto-Ducking limpio para que el delay/reverb nunca enturbie la voz/fuente
//==============================================================================
class ModernDelayAndChamber
{
public:
    void prepare (double sampleRate, int maxBlockSize)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        // Buffer de hasta 2.0 segundos por canal para delays musicales y ping-pong
        size_t needed = static_cast<size_t> (sr * 2.0);
        dlyBufSize = 1;
        while (dlyBufSize < needed) dlyBufSize <<= 1;
        dlyMask = dlyBufSize - 1;

        dlyBufL.assign (dlyBufSize, 0.0f);
        dlyBufR.assign (dlyBufSize, 0.0f);
        dlyWritePos = 0;

        dlyHp.prepare (sr); dlyHp.setHighPass (140.0f, 0.7071f);
        dlyLp.prepare (sr); dlyLp.setLowPass  (9500.0f, 0.7071f);

        size_t chNeeded = static_cast<size_t> (sr * 0.12);
        chErBufSize = 1;
        while (chErBufSize < chNeeded) chErBufSize <<= 1;
        chErMask = chErBufSize - 1;
        chErBuf.assign (chErBufSize, 0.0f);
        chErWritePos = 0;

        chamberDiffuser.prepare (sr);
        chamberFdn.prepare (sr);
        chamberCleaner.prepare (sr);

        chamberInHpf.prepare (sr);
        chamberInLpf.prepare (sr);
        chamberBoomDip.prepare (sr);  chamberBoomDip.setPeak (240.0f, -2.0f, 1.05f);
        chamberSubHpf.prepare (sr);   chamberSubHpf.setHighPass (55.0f, 0.7071f);

        smoothCoeff  = 1.0f - std::exp (-1.0f / (0.030f * fs));
        duckAtkCoeff = 1.0f - std::exp (-1.0f / (0.004f * fs));
        duckRelCoeff = 1.0f - std::exp (-1.0f / (0.145f * fs));

        juce::dsp::ProcessSpec spec;
        spec.sampleRate = sr;
        spec.maximumBlockSize = static_cast<juce::uint32> (maxBlockSize);
        spec.numChannels = 2;

        preDelay.prepare (spec);
        customConvolver.prepare (spec);

        lastChamberIdx = -1;
        lastFdnIdx = -1;
        lastFdnDecay = -1.0f;
        wasActive = false;
        reset();
    }

    void reset()
    {
        std::fill (dlyBufL.begin(), dlyBufL.end(), 0.0f);
        std::fill (dlyBufR.begin(), dlyBufR.end(), 0.0f);
        dlyWritePos = 0;
        dlyHp.reset(); dlyLp.reset();

        std::fill (chErBuf.begin(), chErBuf.end(), 0.0f);
        chErWritePos = 0;
        chamberDiffuser.reset();
        chamberFdn.reset();
        chamberCleaner.reset();
        chamberInHpf.reset(); chamberInLpf.reset();
        chamberBoomDip.reset(); chamberSubHpf.reset();

        preDelay.reset();
        customConvolver.reset();
        preDelayInit = false;
        smPreDelaySamples = 0.0f;
        smDelayL = smDelayR = 0.0f;
        dlySmInit = false;
        duckEnv = 0.0f;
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

    // rateParam (0..150): en modos Delay (0,1) actúa como tiempo/subdivision en ms (o sync);
    // en modos Chamber/IR actúa como Pre-Delay en ms.
    // decayParam (0.15..1.0): feedback en delays, o RT60 decay en chambers.
    void processStage (const juce::AudioBuffer<float>& feedBuffer,
                      juce::AudioBuffer<float>& outputBuffer,
                      juce::AudioBuffer<float>& scratchBuffer,
                      bool enabled, int modeIdx, float sendMix,
                      float decayParam, float timeOrPreMs, float stereoWidth,
                      double bpm = 120.0, float extraPreDelayMs = 0.0f)
    {
        if (! enabled || sendMix <= 0.001f || feedBuffer.getNumChannels() < 2 || outputBuffer.getNumChannels() < 2)
        {
            if (wasActive)
            {
                reset();
                wasActive = false;
            }
            return;
        }
        wasActive = true;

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

        if (modeIdx == 0 || modeIdx == 1) // 0: Digital Delay Sync | 1: Ping-Pong Clean
        {
            // Cuantizacion musical sutil alrededor del BPM del host (corchea / negra con puntillo / semicorchea)
            const double safeBpm = std::clamp (bpm, 55.0, 220.0);
            const float beatMs = static_cast<float> (60000.0 / safeBpm);
            const std::array<float, 4> noteCandidates {
                beatMs * 0.25f, // 1/16
                beatMs * 0.50f, // 1/8
                beatMs * 0.75f, // 1/8 dotted
                beatMs * 1.00f  // 1/4
            };

            float bestMs = std::clamp (timeOrPreMs, 25.0f, 800.0f);
            float bestDiff = 1e9f;
            for (float cand : noteCandidates)
            {
                if (cand >= 25.0f && cand <= 850.0f)
                {
                    const float diff = std::abs (cand - bestMs);
                    if (diff < bestDiff)
                    {
                        bestDiff = diff;
                        bestMs = cand;
                    }
                }
            }
            // Mezcla 75% cuantizada al tempo + 25% libre para ajuste fino
            const float musicalMsL = bestMs * 0.75f + std::clamp (timeOrPreMs, 25.0f, 800.0f) * 0.25f + extraMs;
            const float musicalMsR = (modeIdx == 1 ? (bestMs * 0.5f) : (bestMs * 1.02f)) + extraMs;

            const float targetDL = std::clamp (musicalMsL * 0.001f * fs, 16.0f, static_cast<float> (dlyBufSize - 64));
            const float targetDR = std::clamp (musicalMsR * 0.001f * fs, 16.0f, static_cast<float> (dlyBufSize - 64));
            const float fb = std::clamp ((decayParam - 0.15f) / 0.85f * 0.66f, 0.0f, 0.66f);
            const bool isPingPong = (modeIdx == 1);

            if (! dlySmInit)
            {
                smDelayL = targetDL;
                smDelayR = targetDR;
                dlySmInit = true;
            }

            for (int i = 0; i < numSamples; ++i)
            {
                smDelayL += smoothCoeff * (targetDL - smDelayL);
                smDelayR += smoothCoeff * (targetDR - smDelayR);

                const float dryRef = 0.5f * (std::abs (fL[i]) + std::abs (fR[i]));
                duckEnv += ((dryRef > duckEnv) ? duckAtkCoeff : duckRelCoeff) * (dryRef - duckEnv);
                const float duckGain = 1.0f / (1.0f + duckEnv * 5.2f);

                const float rawL = readDelayFrac (dlyBufL, smDelayL);
                const float rawR = readDelayFrac (dlyBufR, smDelayR);

                const float filtL = dlyLp.processSample (0, dlyHp.processSample (0, rawL));
                const float filtR = dlyLp.processSample (1, dlyHp.processSample (1, rawR));

                if (isPingPong)
                {
                    dlyBufL[dlyWritePos] = AnalogDspFast::fastTanh ((sL[i] * 0.75f + filtR * fb) * 1.02f) * 0.98f;
                    dlyBufR[dlyWritePos] = AnalogDspFast::fastTanh ((sR[i] * 0.75f + filtL * fb) * 1.02f) * 0.98f;
                }
                else
                {
                    dlyBufL[dlyWritePos] = AnalogDspFast::fastTanh ((sL[i] + filtL * fb) * 1.02f) * 0.98f;
                    dlyBufR[dlyWritePos] = AnalogDspFast::fastTanh ((sR[i] + filtR * fb) * 1.02f) * 0.98f;
                }
                dlyWritePos = (dlyWritePos + 1) & dlyMask;

                const float mid  = 0.5f * (filtL + filtR);
                const float side = 0.5f * (filtL - filtR) * stereoWidth;
                mL[i] += (mid + side) * sendMix * duckGain * 0.78f;
                mR[i] += (mid - side) * sendMix * duckGain * 0.78f;
            }
            return;
        }

        // Pre-delay para Modern Plate (2), Glass Hall (3) y Custom WAV IR (4)
        const float targetPreSamples = std::clamp ((timeOrPreMs + extraMs) * 0.001f * fs, 0.0f, 65530.0f);
        if (! preDelayInit)
        {
            smPreDelaySamples = targetPreSamples;
            preDelayInit = true;
        }
        for (int i = 0; i < numSamples; ++i)
        {
            smPreDelaySamples += smoothCoeff * (targetPreSamples - smPreDelaySamples);
            preDelay.setDelay (smPreDelaySamples);
            preDelay.pushSample (0, sL[i]); sL[i] = preDelay.popSample (0);
            preDelay.pushSample (1, sR[i]); sR[i] = preDelay.popSample (1);
        }

        if (modeIdx == 4 && customIRLoaded.load())
        {
            juce::dsp::AudioBlock<float> block (scratchBuffer.getArrayOfWritePointers(), 2, static_cast<size_t> (numSamples));
            juce::dsp::ProcessContextReplacing<float> ctx (block);
            customConvolver.process (ctx);
        }
        else
        {
            // 2: Modern Plate | 3: Glass Hall
            const int pIdx = (modeIdx == 3) ? 1 : 0;
            if (pIdx != lastChamberIdx)
            {
                if (pIdx == 0) // Modern Plate (denso, definido, limpio)
                {
                    chamberInHpf.setHighPass (160.0f, 0.72f);
                    chamberInLpf.setLowPass  (10500.0f, 0.72f);
                }
                else // Glass Hall (espacioso, brillante y sedoso)
                {
                    chamberInHpf.setHighPass (130.0f, 0.7071f);
                    chamberInLpf.setLowPass  (12500.0f, 0.7071f);
                }
                lastChamberIdx = pIdx;
            }

            static constexpr std::array<std::array<float, 8>, 2> profDelays {{
                { 17.3f, 22.9f, 29.3f, 36.7f, 44.3f, 52.9f, 61.7f, 71.9f }, // Plate moderno
                { 33.1f, 41.9f, 51.7f, 62.3f, 74.9f, 88.7f, 103.1f, 119.3f } // Glass Hall
            }};
            static constexpr std::array<float, 2> baseRt60   { 1.85f, 3.40f };
            static constexpr std::array<float, 2> profDamp   { 0.24f, 0.18f };
            static constexpr std::array<float, 2> profLfCut  { 190.0f, 130.0f };
            static constexpr std::array<float, 2> profDiff   { 0.64f, 0.56f };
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
                chamberDiffuser.processStereo (fInL, fInR, profDiff[idx]);

                float fOutL = 0.0f, fOutR = 0.0f;
                chamberFdn.processStereo (fInL, fInR, fOutL, fOutR);

                sL[i] = fOutL + erL * 0.22f;
                sR[i] = fOutR + erR * 0.22f;
                chErWritePos = (chErWritePos + 1) & chErMask;
            }
        }

        // Supresor 4 bandas + auto-ducking en la salida del rack derecho
        for (int i = 0; i < numSamples; ++i)
        {
            const float dryRef = 0.5f * (std::abs (fL[i]) + std::abs (fR[i]));
            duckEnv += ((dryRef > duckEnv) ? duckAtkCoeff : duckRelCoeff) * (dryRef - duckEnv);
            const float duckGain = 1.0f / (1.0f + duckEnv * 4.5f);

            float cL = chamberBoomDip.processSample (0, chamberSubHpf.processSample (0, sL[i]));
            float cR = chamberBoomDip.processSample (1, chamberSubHpf.processSample (1, sR[i]));
            chamberCleaner.processStereo (cL, cR, dryRef);

            const float mid  = 0.5f * (cL + cR);
            const float side = 0.5f * (cL - cR) * stereoWidth;
            mL[i] += (mid + side) * sendMix * duckGain;
            mR[i] += (mid - side) * sendMix * duckGain;
        }
    }

private:
    inline float readDelayFrac (const std::vector<float>& buf, float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 1.0f, static_cast<float> (dlyBufSize - 4));
        const auto dInt = static_cast<size_t> (d);
        const float frac = d - static_cast<float> (dInt);
        const size_t idx0 = (dlyWritePos - dInt) & dlyMask;
        const size_t idx1 = (idx0 - 1) & dlyMask;
        return buf[idx0] * (1.0f - frac) + buf[idx1] * frac;
    }

    inline float readChEr (float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 0.0f, static_cast<float> (chErBufSize - 4));
        const auto dInt = static_cast<size_t> (d);
        const float frac = d - static_cast<float> (dInt);
        const size_t idx0 = (chErWritePos - dInt) & chErMask;
        const size_t idx1 = (idx0 - 1) & chErMask;
        return chErBuf[idx0] * (1.0f - frac) + chErBuf[idx1] * frac;
    }

    double sr = 44100.0;
    size_t dlyBufSize = 131072, dlyMask = 131071, dlyWritePos = 0;
    std::vector<float> dlyBufL, dlyBufR;

    size_t chErBufSize = 8192, chErMask = 8191, chErWritePos = 0;
    std::vector<float> chErBuf;

    StereoBiquad dlyHp, dlyLp;
    StereoBiquad chamberInHpf, chamberInLpf, chamberBoomDip, chamberSubHpf;
    StereoAllPassDiffuser chamberDiffuser;
    ModernHadamardFDN chamberFdn;
    ModernFourBandDeHarsh chamberCleaner;

    juce::dsp::DelayLine<float, juce::dsp::DelayLineInterpolationTypes::Linear> preDelay { 65536 };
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
// Configuracion de Sala Moderna 3D (2 Salas: 0 Metro/Glass, 1 Modern Dry Booth)
// + Solo Multiple (soloMask de 4 bits) + LINK 3+4 + Mic 2 MicroShift 3D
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

    // Mascara de 4 bits para Solo Multiple (bit 0 = mic 1 .. bit 3 = mic 4; 0 = sin solo)
    std::uint8_t soloMask = 0;

    float pairSpread = 1.0f;
    float roomAirTail = 0.42f;
    bool roomParallelPunch = false;
    float roomParallelAmt = 0.35f;

    std::array<float, 4> micX    { 0.0f, -0.28f, -0.58f, 0.58f };
    std::array<float, 4> micY    { 0.16f,  0.52f,  0.80f, 0.80f };
    std::array<float, 4> micGain { 1.0f,   0.30f,  0.0f,  0.0f };
};

class ModernAcousticEngine
{
public:
    static float computeMainDirectDelayMs (int roomIdx, float mic1X, float mic1Y) noexcept
    {
        const int rIdx = std::clamp (roomIdx, 0, 1);
        const float roomW = (rIdx == 0) ? 24.0f : 11.0f;
        const float roomD = (rIdx == 0) ? 28.0f : 9.5f;
        const float depthFactor = juce::jmap (mic1Y, 0.0f, 1.0f, 0.45f, 1.0f);
        const float mx = mic1X * (roomW * 0.42f) * depthFactor;
        const float my = juce::jmap (mic1Y, 0.0f, 1.0f, 0.55f, roomD * 0.72f);
        return (std::hypot (mx, my) / 343.0f) * 1000.0f;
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

        size_t needed = static_cast<size_t> (sr * 0.45);
        erBufSize = 1;
        while (erBufSize < needed) erBufSize <<= 1;
        erMask = erBufSize - 1;

        erBufL.assign (erBufSize, 0.0f);
        erBufR.assign (erBufSize, 0.0f);
        erWritePos = 0;

        roomDiffuser.prepare (sr);
        roomFdn.prepare (sr);
        roomCleaner.prepare (sr);
        mic2MicroShift.prepare (sr);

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
        ensSpreadL.prepare  (sr, 420.0f);
        ensSpreadR.prepare  (sr, 1180.0f);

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
        erDampLpL = erDampLpR = 0.0f;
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
        lfoPhaseL = 0.0f;
        lfoPhaseR = 1.5707963f;
    }

    void resetRoomState()
    {
        std::fill (erBufL.begin(), erBufL.end(), 0.0f);
        std::fill (erBufR.begin(), erBufR.end(), 0.0f);
        erWritePos = 0;
        smoothInitialized = false;
        smSumNorm = 1.0f;
        pairDecorL.reset(); pairDecorL2.reset(); pairDecorR.reset(); pairDecorR2.reset();
        farLDecor.reset(); farLDecor2.reset(); farRDecor.reset(); farRDecor2.reset();
        ensSpreadL.reset(); ensSpreadR.reset();
        mainMicVoice.reset(); ambMicVoice.reset();
        roomDiffuser.reset();
        roomFdn.reset();
        roomCleaner.reset();
        mic2MicroShift.reset();
        roomPunchComp.reset();
        midPhaseHpf.reset(); airPhaseHpf.reset(); deccaPhaseHpf.reset();
        mainProxShelf.reset();
        roomLowShelf.reset(); roomMidPeak.reset(); roomHighShelf.reset(); roomAirTailShelf.reset();
        roomBoomDip.reset(); roomSubHpf.reset();
        deMudHpf.reset(); deMudDip.reset();
        mainAirLpL = mainAirLpR = 0.0f;
        airLpL = airLpR = 0.0f;
        farAirLpL = farAirLpR = 0.0f;
        erDampLpL = erDampLpR = 0.0f;
        er2DampLpL = er2DampLpR = 0.0f;
        ambTransFastL = ambTransFastR = 0.0f;
        ambTransSlowL = ambTransSlowR = 0.0f;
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
            resetRoomState();
            wasRoomActive = false;
        }
    }

    void loadCustomIR (const juce::File& file) { delayAndChamber.loadCustomIR (file); }
    juce::String getLoadedIRName() const { return delayAndChamber.getLoadedIRName(); }

    void processDelayAndChamber (const juce::AudioBuffer<float>& feedBuffer,
                                 juce::AudioBuffer<float>& outputBuffer,
                                 juce::AudioBuffer<float>& scratchBuffer,
                                 bool enabled, int modeIdx, float sendMix,
                                 float decayParam, float timeOrPreMs, float stereoWidth,
                                 double bpm, float extraPreDelayMs)
    {
        delayAndChamber.processStage (feedBuffer, outputBuffer, scratchBuffer,
                                      enabled, modeIdx, sendMix, decayParam,
                                      timeOrPreMs, stereoWidth, bpm, extraPreDelayMs);
    }

    void processModernRoom (juce::AudioBuffer<float>& buffer, const ModernRoomConfig& cfg)
    {
        if (buffer.getNumChannels() < 2) return;
        wasRoomActive = true;

        mic2MicroShift.setSourceFocus (cfg.sourceIdx);

        if (cfg.sourceIdx != lastPhaseSrcIdx)
        {
            float pairCut = 130.0f, farCut = 175.0f;
            switch (std::clamp (cfg.sourceIdx, 0, 6))
            {
                case 0:
                    pairCut = 170.0f; farCut = 230.0f;
                    mainMicVoice.setHighShelf (11000.0f, 1.3f);
                    ambMicVoice.setHighShelf  (10000.0f, -0.5f);
                    break;
                case 1:
                    pairCut = 105.0f; farCut = 145.0f;
                    mainMicVoice.setPeak      (3500.0f, 0.9f, 0.9f);
                    ambMicVoice.setHighShelf  (6400.0f, -2.2f);
                    break;
                case 2:
                    pairCut = 120.0f; farCut = 160.0f;
                    mainMicVoice.setHighShelf (12500.0f, 1.1f);
                    ambMicVoice.setHighShelf  (11500.0f, 0.9f);
                    break;
                case 3:
                    pairCut = 115.0f; farCut = 155.0f;
                    mainMicVoice.setBypass();
                    ambMicVoice.setBypass();
                    break;
                case 4:
                case 5:
                    pairCut = 135.0f; farCut = 185.0f;
                    mainMicVoice.setPeak      (2600.0f, 1.2f, 1.05f);
                    ambMicVoice.setHighShelf  (7200.0f, -1.6f);
                    break;
                case 6:
                    pairCut = 175.0f; farCut = 235.0f;
                    mainMicVoice.setLowShelf  (95.0f, 1.1f);
                    ambMicVoice.setHighShelf  (5800.0f, -2.0f);
                    break;
            }
            midPhaseHpf.setHighPass   (pairCut, 0.7071f);
            airPhaseHpf.setHighPass   (farCut,  0.7071f);
            deccaPhaseHpf.setHighPass (farCut,  0.7071f);
            lastPhaseSrcIdx = cfg.sourceIdx;
        }

        // 2 Salas Modernas:
        // 0: Metro / Glass (hormigon pulido, vidrio y LEDs — amplia y brillante)
        // 1: Modern Dry Booth (cabina moderna controlada — seca, limpia y con pegada)
        static constexpr std::array<float, 8> metroDelays { 28.7f, 36.1f, 44.3f, 53.9f, 64.1f, 75.7f, 88.3f, 102.7f };
        static constexpr std::array<float, 8> boothDelays { 11.3f, 14.9f, 19.1f, 23.7f, 28.9f, 34.7f, 41.3f, 48.7f };

        const int rIdx = std::clamp (cfg.roomIdx, 0, 1);
        const int wLive = (cfg.wallsLive != 0) ? 1 : 0; // 0: Tight / Controlled, 1: Bright / Open
        const float airTail = std::clamp (cfg.roomAirTail, 0.0f, 1.0f);

        if (std::abs (airTail - lastAirTail) > 0.005f)
        {
            roomAirTailShelf.setHighShelf (7500.0f, juce::jmap (airTail, 0.0f, 1.0f, -1.2f, 3.2f));
            lastAirTail = airTail;
        }

        float targetLowDb = 0.0f, targetMidDb = 0.0f, targetHighDb = 0.0f;
        float lowFreq = 120.0f, midFreq = 1850.0f, midQ = 0.95f, highFreq = 9800.0f;
        float baseRt60 = 1.65f, damp44 = 0.30f, lfCutHz = 125.0f;
        float erDamp44 = 0.20f, er2Damp44 = 0.38f, fdnModMs = 0.42f;

        if (rIdx == 0) // Metro / Glass
        {
            lowFreq = 115.0f; midFreq = 1950.0f; midQ = 0.92f; highFreq = 10200.0f;
            targetLowDb  = wLive ?  1.2f : -0.4f;
            targetMidDb  = wLive ?  1.0f : -0.2f;
            targetHighDb = wLive ?  1.8f : -0.8f;
            baseRt60     = wLive ? 2.10f : 1.15f;
            damp44       = wLive ? 0.22f : 0.54f;
            lfCutHz      = wLive ? 115.0f : 185.0f;
            erDamp44     = wLive ? 0.16f : 0.46f;
            er2Damp44    = wLive ? 0.32f : 0.60f;
            fdnModMs     = wLive ? 0.48f : 0.24f;
        }
        else // Modern Dry Booth
        {
            lowFreq = 135.0f; midFreq = 2200.0f; midQ = 1.00f; highFreq = 9500.0f;
            targetLowDb  = wLive ?  0.4f : -1.0f;
            targetMidDb  = wLive ?  0.8f : -0.5f;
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

        // Solo Multiple: si soloMask != 0, solo los bits activos suenan (y bit 0 se ignora en modeIdx==0)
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

        float sumW = 0.0f, avgMx = 0.0f, avgMy = 0.0f;
        float totalGainSum = 0.0f;

        for (size_t s = 0; s < 4; ++s)
        {
            const bool mutedByReverb = (cfg.modeIdx == 0 && s == 0);
            const bool bitSet        = ((effectiveMask >> s) & 0x01u) != 0;
            const bool mutedBySolo   = anySoloActive && (! bitSet);

            targetGain[s] = (mutedBySolo || mutedByReverb) ? 0.0f : cfg.micGain[s];
            totalGainSum += targetGain[s];
            targetMicY[s] = cfg.micY[s];

            const float depthFactor = juce::jmap (cfg.micY[s], 0.0f, 1.0f, 0.45f, 1.0f);
            const float mx = cfg.micX[s] * (roomW * 0.42f) * depthFactor;
            const float my = juce::jmap (cfg.micY[s], 0.0f, 1.0f, 0.55f, roomD * 0.72f);
            distMeters[s] = std::hypot (mx, my);

            if (targetGain[s] > 0.005f)
            {
                avgMx += mx * targetGain[s];
                avgMy += my * targetGain[s];
                sumW  += targetGain[s];
            }

            const float dcFactor = distMeters[s] / std::max (1.2f, critDistM);
            targetDirWeight[s] = 1.0f / (1.0f + dcFactor * (s == 0 ? 0.48f : 0.90f));
            targetAmbWeight[s] = std::clamp (0.22f + (1.0f - targetDirWeight[s]) * 1.18f, 0.18f, 1.40f);

            const float distWallL = std::max (0.60f, (roomW * 0.5f) + mx);
            const float distWallR = std::max (0.60f, (roomW * 0.5f) - mx);
            const float latBase   = (wLive ? 0.30f : 0.14f) * sideErGain;
            targetWallDelayL[s] = ((distMeters[s] + distWallL * 1.25f) / speed) * fs;
            targetWallDelayR[s] = ((distMeters[s] + distWallR * 1.25f) / speed) * fs;
            targetWallGainL[s]  = latBase / (1.0f + distWallL * 0.25f);
            targetWallGainR[s]  = latBase / (1.0f + distWallR * 0.25f);

            const float panScale = (s == 0) ? 0.55f : (s == 1 ? 0.75f : 0.94f);
            const float pan = std::clamp (cfg.micX[s] * panScale, -0.96f, 0.96f);
            const float ang = (pan + 1.0f) * juce::MathConstants<float>::pi * 0.25f;
            targetPanL[s] = std::cos (ang) * 1.414f;
            targetPanR[s] = std::sin (ang) * 1.414f;

            targetDelay[s] = cfg.phaseSafe ? 0.0f : ((distMeters[s] / speed) * fs);
        }

        const float targetSumNorm = (totalGainSum > 1.15f) ? (1.0f / std::sqrt (totalGainSum * 0.86f)) : 1.0f;

        if (sumW > 0.001f) { avgMx /= sumW; avgMy /= sumW; }
        else               { avgMx = 0.0f;  avgMy = roomD * 0.25f; }

        const float proxDb = juce::jmap (std::clamp (distMeters[0], 0.5f, 2.5f), 0.5f, 2.5f, proxMaxDb, 0.0f);
        if (std::abs (proxDb - lastProxDb) > 0.05f)
        {
            mainProxShelf.setLowShelf (135.0f, proxDb);
            lastProxDb = proxDb;
        }

        const float dLeftWall  = std::hypot (roomW + avgMx, avgMy);
        const float dRightWall = std::hypot (roomW - avgMx, avgMy);
        const float dFloor     = std::hypot (avgMy, srcHeightZ + micHeightZ);
        const float dCeil      = std::hypot (avgMy, std::max (2.0f, 2.0f * roomH - srcHeightZ - micHeightZ));
        const float dBackL     = std::hypot (avgMx + roomW * 0.20f, std::max (3.0f, 1.85f * roomD - avgMy));
        const float dBackR     = std::hypot (avgMx - roomW * 0.20f, std::max (3.0f, 1.85f * roomD - avgMy));

        const float dWLR        = std::hypot (1.85f * roomW - avgMx, avgMy + 1.8f);
        const float dWRL        = std::hypot (1.85f * roomW + avgMx, avgMy + 2.2f);
        const float dWL_Ceil    = std::hypot (dLeftWall,  std::max (2.0f, 1.6f * roomH - srcHeightZ - micHeightZ));
        const float dWR_Ceil    = std::hypot (dRightWall, std::max (2.0f, 1.6f * roomH - srcHeightZ - micHeightZ));
        const float dWL_Floor   = std::hypot (dLeftWall,  srcHeightZ + micHeightZ);
        const float dWR_Floor   = std::hypot (dRightWall, srcHeightZ + micHeightZ);
        const float dBack_CeilL = std::hypot (dBackL, roomH * 1.15f);
        const float dBack_CeilR = std::hypot (dBackR, roomH * 1.25f);

        const std::array<float, 6> targetErSamples {
            (dLeftWall  / speed) * fs, (dRightWall / speed) * fs,
            (dFloor     / speed) * fs, (dCeil      / speed) * fs,
            (dBackL     / speed) * fs, (dBackR     / speed) * fs
        };

        const std::array<float, 8> targetEr2Samples {
            (dWLR        / speed) * fs, (dWRL        / speed) * fs,
            (dWL_Ceil    / speed) * fs, (dWR_Ceil    / speed) * fs,
            (dWL_Floor   / speed) * fs, (dWR_Floor   / speed) * fs,
            (dBack_CeilL / speed) * fs, (dBack_CeilR / speed) * fs
        };

        const int numSamples = buffer.getNumSamples();

        if (! smoothInitialized)
        {
            smDelay = targetDelay; smPanL = targetPanL; smPanR = targetPanR;
            smGain = targetGain; smMicY = targetMicY;
            smDirWeight = targetDirWeight; smAmbWeight = targetAmbWeight;
            smWallDelayL = targetWallDelayL; smWallDelayR = targetWallDelayR;
            smWallGainL = targetWallGainL; smWallGainR = targetWallGainR;
            smErSamples = targetErSamples; smEr2Samples = targetEr2Samples;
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

        auto* left  = buffer.getWritePointer (0);
        auto* right = buffer.getWritePointer (1);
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
            for (size_t e = 0; e < 6; ++e)
                if (std::abs (targetErSamples[e] - smErSamples[e]) > 1e-3f) { needsSmoothing = true; break; }
        }
        if (! needsSmoothing)
        {
            for (size_t e2 = 0; e2 < 8; ++e2)
                if (std::abs (targetEr2Samples[e2] - smEr2Samples[e2]) > 1e-3f) { needsSmoothing = true; break; }
        }

        if (! needsSmoothing)
        {
            smDelay = targetDelay; smPanL = targetPanL; smPanR = targetPanR;
            smGain = targetGain; smMicY = targetMicY;
            smDirWeight = targetDirWeight; smAmbWeight = targetAmbWeight;
            smWallDelayL = targetWallDelayL; smWallDelayR = targetWallDelayR;
            smWallGainL = targetWallGainL; smWallGainR = targetWallGainR;
            smErSamples = targetErSamples; smEr2Samples = targetEr2Samples;
            smSumNorm = targetSumNorm;
        }

        for (int i = 0; i < numSamples; ++i)
        {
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
                for (size_t e = 0; e < 6; ++e)
                    smErSamples[e] += smoothCoeff * (targetErSamples[e] - smErSamples[e]);
                for (size_t e2 = 0; e2 < 8; ++e2)
                    smEr2Samples[e2] += smoothCoeff * (targetEr2Samples[e2] - smEr2Samples[e2]);

                smSumNorm += smoothCoeff * (targetSumNorm - smSumNorm);
            }

            lfoPhaseL += lfoIncL;
            if (lfoPhaseL >= twoPi) lfoPhaseL -= twoPi;
            lfoPhaseR += lfoIncR;
            if (lfoPhaseR >= twoPi) lfoPhaseR -= twoPi;

            const float dryL = left[i];
            const float dryR = right[i];
            const float dryRef = 0.5f * (std::abs (dryL) + std::abs (dryR));

            float srcL = dryL, srcR = dryR;
            if (cfg.sourceIdx == 0 || cfg.sourceIdx == 4 || cfg.sourceIdx == 6)
            {
                srcL = srcR = 0.5f * (dryL + dryR);
            }
            else if (cfg.sourceIdx == 2)
            {
                srcL = 0.72f * dryL + 0.28f * ensSpreadL.processSample (dryR);
                srcR = 0.72f * dryR + 0.28f * ensSpreadR.processSample (dryL);
            }
            else if (cfg.sourceIdx == 3)
            {
                srcL = dryL * 0.84f + dryR * 0.16f;
                srcR = dryR * 0.84f + dryL * 0.16f;
            }

            erBufL[erWritePos] = srcL;
            erBufR[erWritePos] = srcR;

            const float erSideL = (readFrac (erBufL, smErSamples[0]) * 0.44f + readFrac (erBufR, smErSamples[1]) * 0.26f) * sideErGain;
            const float erSideR = (readFrac (erBufR, smErSamples[1]) * 0.44f + readFrac (erBufL, smErSamples[0]) * 0.26f) * sideErGain;
            const float erVertL = readFrac (erBufL, smErSamples[2]) * 0.26f * floorErGain + readFrac (erBufR, smErSamples[3]) * 0.22f;
            const float erVertR = readFrac (erBufR, smErSamples[2]) * 0.26f * floorErGain + readFrac (erBufL, smErSamples[3]) * 0.22f;
            const float erBackL = readFrac (erBufL, smErSamples[4]) * 0.22f + readFrac (erBufR, smErSamples[5]) * 0.14f;
            const float erBackR = readFrac (erBufR, smErSamples[5]) * 0.22f + readFrac (erBufL, smErSamples[4]) * 0.14f;

            float er2L = (readFrac (erBufL, smEr2Samples[0]) * 0.22f
                        + readFrac (erBufR, smEr2Samples[1]) * 0.18f
                        + readFrac (erBufL, smEr2Samples[2]) * 0.20f
                        + readFrac (erBufR, smEr2Samples[4]) * 0.18f
                        + readFrac (erBufL, smEr2Samples[6]) * 0.15f) * wallRef2;

            float er2R = (readFrac (erBufR, smEr2Samples[1]) * 0.22f
                        + readFrac (erBufL, smEr2Samples[0]) * 0.18f
                        + readFrac (erBufR, smEr2Samples[3]) * 0.20f
                        + readFrac (erBufL, smEr2Samples[5]) * 0.18f
                        + readFrac (erBufR, smEr2Samples[7]) * 0.15f) * wallRef2;

            er2DampLpL = er2L * oneMinusEr2Damp + er2DampLpL * er2DampCoeff;
            er2DampLpR = er2R * oneMinusEr2Damp + er2DampLpR * er2DampCoeff;
            er2L = er2DampLpL; er2R = er2DampLpR;

            float erFullL = (erSideL + erVertL + erBackL) * wallRef + er2L;
            float erFullR = (erSideR + erVertR + erBackR) * wallRef + er2R;

            erDampLpL = erFullL * oneMinusErDamp + erDampLpL * erDampCoeff;
            erDampLpR = erFullR * oneMinusErDamp + erDampLpR * erDampCoeff;
            const float erL = erDampLpL;
            const float erR = erDampLpR;

            const float erCardL = (erSideL * 0.65f + erVertL * 0.85f + erBackL * 0.25f) * wallRef + er2L * 0.65f;
            const float erCardR = (erSideR * 0.65f + erVertR * 0.85f + erBackR * 0.25f) * wallRef + er2R * 0.65f;
            const float erFig8L = (erSideL * 1.25f + erVertL * 0.45f + erBackL * 0.80f) * wallRef + er2L * 1.05f;
            const float erFig8R = (erSideR * 1.25f + erVertR * 0.45f + erBackR * 0.80f) * wallRef + er2R * 1.05f;

            float fdnInL = srcL + erL * 0.34f;
            float fdnInR = srcR + erR * 0.34f;
            roomDiffuser.processStereo (fdnInL, fdnInR, roomDiffAmt);

            float fdnL = 0.0f, fdnR = 0.0f;
            roomFdn.processStereo (fdnInL, fdnInR, fdnL, fdnR);

            float mainL = 0.0f, mainR = 0.0f;
            float ambL  = 0.0f, ambR  = 0.0f;

            // ATRIL 1: CLOSE / FOCUS (ancla limpia)
            if (smGain[0] > 0.0005f)
            {
                const float g = smGain[0] * smDirWeight[0];
                const float yDist = smMicY[0];
                const float dirW = juce::jmap (yDist, 0.0f, 1.0f, 0.98f, 0.34f);
                const float ambW = juce::jmap (yDist, 0.0f, 1.0f, mainCloseAmbFloor, 0.68f) * smAmbWeight[0];

                float dirL = mainProxShelf.processSample (0, readFrac (erBufL, smDelay[0]));
                float dirR = mainProxShelf.processSample (1, readFrac (erBufR, smDelay[0]));

                const float mainAirCoeff = yDist * mainAirMaxCoeff;
                mainAirLpL = dirL * (1.0f - mainAirCoeff) + mainAirLpL * mainAirCoeff;
                mainAirLpR = dirR * (1.0f - mainAirCoeff) + mainAirLpR * mainAirCoeff;
                dirL = mainAirLpL; dirR = mainAirLpR;

                const float latScale = juce::jmap (yDist, 0.0f, 1.0f, wLive ? 0.20f : 0.05f, 0.42f);
                const float latL = readFrac (erBufL, smWallDelayL[0]) * smWallGainL[0] * latScale;
                const float latR = readFrac (erBufR, smWallDelayR[0]) * smWallGainR[0] * latScale;

                float sL = dirL * dirW + latL + (erCardL * 0.70f + fdnL * 0.44f) * ambW;
                float sR = dirR * dirW + latR + (erCardR * 0.70f + fdnR * 0.44f) * ambW;

                sL = mainMicVoice.processSample (0, sL);
                sR = mainMicVoice.processSample (1, sR);

                if (! cfg.mainStereo)
                    sL = sR = 0.5f * (sL + sR);

                mainL += sL * smPanL[0] * g;
                mainR += sR * smPanR[0] * g;
            }

            // ATRIL 2: SHIFT PAIR (MicroShift 3D: Tight cerca -> Loose lejos)
            if (smGain[1] > 0.0005f)
            {
                const float g = smGain[1] * 0.85f * smDirWeight[1];
                const float yDist = smMicY[1];
                const float dirW = juce::jmap (yDist, 0.0f, 1.0f, 0.74f, 0.18f);
                const float ambW = juce::jmap (yDist, 0.0f, 1.0f, 0.25f, 0.90f) * smAmbWeight[1];

                float dirL = readFrac (erBufL, smDelay[1]);
                float dirR = readFrac (erBufR, smDelay[1]);

                const float pairAirCoeff = juce::jmap (yDist, 0.0f, 1.0f, 0.0f, pairAirMaxCoeff);
                airLpL = dirL * (1.0f - pairAirCoeff) + airLpL * pairAirCoeff;
                airLpR = dirR * (1.0f - pairAirCoeff) + airLpR * pairAirCoeff;
                dirL = airLpL; dirR = airLpR;

                const float latScale = juce::jmap (yDist, 0.0f, 1.0f, 0.32f, 1.10f);
                const float latL = readFrac (erBufL, smWallDelayL[1]) * smWallGainL[1] * latScale;
                const float latR = readFrac (erBufR, smWallDelayR[1]) * smWallGainR[1] * latScale;

                float shL = dirL * dirW + latL + (erFig8L * 0.76f + fdnL * 0.88f) * ambW;
                float shR = dirR * dirW + latR + (erFig8R * 0.76f + fdnR * 0.88f) * ambW;

                if (cfg.phaseSafe)
                {
                    shL = pairDecorL2.processSample (pairDecorL.processSample (midPhaseHpf.processSample (0, shL)));
                    shR = pairDecorR2.processSample (pairDecorR.processSample (midPhaseHpf.processSample (1, shR)));
                }

                // Aplica el MicroShift 3D sensible a distancia Y y apertura pairW
                mic2MicroShift.processStereo (shL, shR, cfg.micX[1], yDist, pairW);

                ambL += shL * smPanL[1] * g;
                ambR += shR * smPanR[1] * g;
            }

            // ATRIL 3: FAR L (ambiente moderno limpio)
            if (smGain[2] > 0.0005f)
            {
                const float g = smGain[2] * 0.80f * smDirWeight[2];
                const float yDist = smMicY[2];
                const float farDirW = juce::jmap (yDist, 0.0f, 1.0f, 0.70f, 0.22f);
                const float farAmbW = juce::jmap (yDist, 0.0f, 1.0f, 0.22f, 1.00f) * smAmbWeight[2];
                const float modL = cfg.phaseSafe ? 0.0f : (AnalogDspFast::fastSin (lfoPhaseL) * modDepthSamps);
                const float dFarL = smDelay[2] + modL;

                float dirMonoL = 0.65f * readFrac (erBufL, dFarL) + 0.35f * readFrac (erBufR, dFarL);
                const float farAirCoeff = juce::jmap (yDist, 0.0f, 1.0f, 0.0f, airMaxCoeff);
                farAirLpL = dirMonoL * (1.0f - farAirCoeff) + farAirLpL * farAirCoeff;
                dirMonoL = farAirLpL;

                const float latScale = juce::jmap (yDist, 0.0f, 1.0f, 0.32f, 0.96f);
                const float latL = (readFrac (erBufL, smWallDelayL[2]) * smWallGainL[2]
                                 + readFrac (erBufR, smWallDelayR[2]) * smWallGainR[2] * 0.50f) * latScale;
                float rL = latL + (erL * 0.74f + fdnL * 0.92f) * farAmbW;

                if (cfg.phaseSafe)
                    rL = farLDecor2.processSample (farLDecor.processSample (airPhaseHpf.processSample (0, rL)));

                const float capsuleL = dirMonoL * farDirW + rL;
                ambL += capsuleL * smPanL[2] * g;
                ambR += capsuleL * smPanR[2] * g;
            }

            // ATRIL 4: FAR R (ambiente moderno limpio)
            if (smGain[3] > 0.0005f)
            {
                const float g = smGain[3] * 0.80f * smDirWeight[3];
                const float yDist = smMicY[3];
                const float farDirW = juce::jmap (yDist, 0.0f, 1.0f, 0.70f, 0.22f);
                const float farAmbW = juce::jmap (yDist, 0.0f, 1.0f, 0.22f, 1.00f) * smAmbWeight[3];
                const float modR = cfg.phaseSafe ? 0.0f : (AnalogDspFast::fastSin (lfoPhaseR) * modDepthSamps);
                const float dFarR = smDelay[3] + modR;

                float dirMonoR = 0.35f * readFrac (erBufL, dFarR) + 0.65f * readFrac (erBufR, dFarR);
                const float farAirCoeff = juce::jmap (yDist, 0.0f, 1.0f, 0.0f, airMaxCoeff);
                farAirLpR = dirMonoR * (1.0f - farAirCoeff) + farAirLpR * farAirCoeff;
                dirMonoR = farAirLpR;

                const float latScale = juce::jmap (yDist, 0.0f, 1.0f, 0.32f, 0.96f);
                const float latR = (readFrac (erBufR, smWallDelayR[3]) * smWallGainR[3]
                                 + readFrac (erBufL, smWallDelayL[3]) * smWallGainL[3] * 0.50f) * latScale;
                float rR = latR + (erR * 0.74f + fdnR * 0.92f) * farAmbW;

                if (cfg.phaseSafe)
                    rR = farRDecor2.processSample (farRDecor.processSample (deccaPhaseHpf.processSample (1, rR)));

                const float capsuleR = dirMonoR * farDirW + rR;
                ambL += capsuleR * smPanL[3] * g;
                ambR += capsuleR * smPanR[3] * g;
            }

            // Control suave de transientes en ambiente
            const float absAmbL = std::abs (ambL);
            const float absAmbR = std::abs (ambR);
            ambTransFastL = transFastCoeff * absAmbL + oneMinusTransF * ambTransFastL;
            ambTransSlowL = transSlowCoeff * absAmbL + oneMinusTransS * ambTransSlowL;
            ambTransFastR = transFastCoeff * absAmbR + oneMinusTransF * ambTransFastR;
            ambTransSlowR = transSlowCoeff * absAmbR + oneMinusTransS * ambTransSlowR;

            const float excessL = std::max (0.0f, ambTransFastL - ambTransSlowL);
            const float excessR = std::max (0.0f, ambTransFastR - ambTransSlowR);
            ambL /= (1.0f + excessL * 1.45f);
            ambR /= (1.0f + excessR * 1.45f);

            // Soothe 4 bandas under the hood (evita barro, caja, aspereza y sibilancias en salas brillantes)
            roomCleaner.processStereo (ambL, ambR, dryRef);

            ambL = ambMicVoice.processSample (0, ambL);
            ambR = ambMicVoice.processSample (1, ambR);

            ambL = roomAirTailShelf.processSample (0, roomHighShelf.processSample (0, roomMidPeak.processSample (0,
                   roomLowShelf.processSample (0, roomBoomDip.processSample (0, roomSubHpf.processSample (0, ambL))))));
            ambR = roomAirTailShelf.processSample (1, roomHighShelf.processSample (1, roomMidPeak.processSample (1,
                   roomLowShelf.processSample (1, roomBoomDip.processSample (1, roomSubHpf.processSample (1, ambR))))));

            if (cfg.deMudOn)
            {
                ambL = deMudDip.processSample (0, deMudHpf.processSample (0, ambL));
                ambR = deMudDip.processSample (1, deMudHpf.processSample (1, ambR));
            }

            if (cfg.roomParallelPunch && cfg.roomParallelAmt > 0.001f)
                roomPunchComp.processStereoSample (ambL, ambR, cfg.roomParallelAmt, dummyGr);

            const float mixL = (mainL + ambL) * smSumNorm;
            const float mixR = (mainR + ambR) * smSumNorm;

            left[i]  = mixL * polaritySign * reMicUnityMakeup;
            right[i] = mixR * polaritySign * reMicUnityMakeup;

            erWritePos = (erWritePos + 1) & erMask;
        }
    }

private:
    inline float readFrac (const std::vector<float>& buf, float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 0.0f, static_cast<float> (erBufSize - 4));
        const auto dInt = static_cast<size_t> (d);
        const float frac = d - static_cast<float> (dInt);
        const size_t idx0 = (erWritePos - dInt) & erMask;
        const size_t idx1 = (idx0 - 1) & erMask;
        return buf[idx0] * (1.0f - frac) + buf[idx1] * frac;
    }

    double sr = 44100.0;
    float srScale44k = 1.0f;
    size_t erBufSize = 32768, erMask = 32767, erWritePos = 0;
    std::vector<float> erBufL, erBufR;

    float mainAirLpL = 0.0f, mainAirLpR = 0.0f;
    float airLpL = 0.0f, airLpR = 0.0f;
    float farAirLpL = 0.0f, farAirLpR = 0.0f;
    float erDampLpL = 0.0f, erDampLpR = 0.0f;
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

    float lfoPhaseL = 0.0f, lfoPhaseR = 1.5707963f;

    float smoothCoeff = 0.001f;
    bool smoothInitialized = false;
    std::array<float, 4> smDelay {}, smPanL {}, smPanR {}, smGain {}, smMicY {};
    std::array<float, 4> smDirWeight {}, smAmbWeight {};
    std::array<float, 4> smWallDelayL {}, smWallDelayR {}, smWallGainL {}, smWallGainR {};
    std::array<float, 6> smErSamples {};
    std::array<float, 8> smEr2Samples {};

    FirstOrderAllPass pairDecorL, pairDecorL2, pairDecorR, pairDecorR2;
    FirstOrderAllPass farLDecor, farLDecor2, farRDecor, farRDecor2;
    FirstOrderAllPass ensSpreadL, ensSpreadR;
    StereoAllPassDiffuser roomDiffuser;
    ModernFourBandDeHarsh roomCleaner;
    Mic2DynamicMicroShift mic2MicroShift;
    StereoBiquad mainMicVoice, ambMicVoice;
    StereoBiquad midPhaseHpf, airPhaseHpf, deccaPhaseHpf, mainProxShelf;
    StereoBiquad roomLowShelf, roomMidPeak, roomHighShelf, roomAirTailShelf;
    StereoBiquad roomBoomDip, roomSubHpf, deMudHpf, deMudDip;
    ModernHadamardFDN roomFdn;
    ModernDynamicsStage roomPunchComp;
    ModernDelayAndChamber delayAndChamber;
};
