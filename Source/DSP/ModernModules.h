#pragma once
#include <juce_dsp/juce_dsp.h>
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <atomic>

namespace AnalogDspFast
{
    inline float fastTanh (float x) noexcept
    {
        const float xc = std::clamp (x, -3.0f, 3.0f);
        const float x2 = xc * xc;
        return xc * (27.0f + x2) / (27.0f + 9.0f * x2);
    }

    inline float fastAtan (float x) noexcept
    {
        const float ax = std::abs (x);
        if (ax <= 1.0f)
            return x / (1.0f + 0.28125f * x * x);
        constexpr float halfPi = juce::MathConstants<float>::halfPi;
        const float inv = x / (x * x + 0.28125f);
        return (x > 0.0f ? halfPi : -halfPi) - inv;
    }

    inline float fastSin (float phaseRad) noexcept
    {
        constexpr float pi    = juce::MathConstants<float>::pi;
        constexpr float twoPi = juce::MathConstants<float>::twoPi;
        const float p = (phaseRad <= pi) ? phaseRad : (phaseRad - twoPi);

        constexpr float B = 4.0f / pi;
        constexpr float C = -4.0f / (pi * pi);
        constexpr float P = 0.225f;
        const float y = B * p + C * p * std::abs (p);
        return P * (y * std::abs (y) - y) + y;
    }

    inline float fastLog2 (float x) noexcept
    {
        const float xc = std::max (x, 1.0e-12f);
        std::uint32_t bits = 0;
        std::memcpy (&bits, &xc, sizeof (bits));
        const float expPart = static_cast<float> (static_cast<std::int32_t> (bits >> 23) - 127);
        bits = (bits & 0x007fffffu) | 0x3f800000u;
        float m = 1.0f;
        std::memcpy (&m, &bits, sizeof (m));
        const float f = m - 1.0f;
        return expPart + f * (1.4425449f + f * (-0.7181452f + f * (0.4575491f + f * (-0.2779053f + f * 0.0961797f))));
    }

    inline float fastExp2 (float x) noexcept
    {
        const float xc = std::clamp (x, -120.0f, 120.0f);
        const float fl = std::floor (xc);
        const int k = static_cast<int> (fl);
        const float f = xc - fl;
        const float p = 1.0f + f * (0.6931472f + f * (0.2402265f + f * (0.0555041f + f * 0.0111222f)));
        const std::uint32_t scaleBits = static_cast<std::uint32_t> (k + 127) << 23;
        float scale = 1.0f;
        std::memcpy (&scale, &scaleBits, sizeof (scale));
        return p * scale;
    }

    inline float fastGainToDb (float lin) noexcept
    {
        return 6.020599913f * fastLog2 (std::max (lin, 1.0e-6f));
    }

    inline float fastDbToGain (float db) noexcept
    {
        return fastExp2 (std::clamp (db, -120.0f, 36.0f) * 0.1660964047f);
    }
}

//==============================================================================
// Filtro Biquad Estereo (con bypass rapido real y Band-Pass optimizado 0 dB)
//==============================================================================
class StereoBiquad
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        reset();
    }

    void reset()
    {
        z1 = { 0.0f, 0.0f };
        z2 = { 0.0f, 0.0f };
    }

    void setBypass() { active = false; b0 = 1.0f; b1 = b2 = a1 = a2 = 0.0f; }

    void setHighPass (float freq, float q = 0.7071f)
    {
        active = true;
        freq = std::clamp (freq, 18.0f, static_cast<float> (sr * 0.45));
        const float w0 = juce::MathConstants<float>::twoPi * freq / static_cast<float> (sr);
        const float cosw = std::cos (w0);
        const float alpha = std::sin (w0) / (2.0f * q);
        setNormalized ((1.0f + cosw) * 0.5f, -(1.0f + cosw), (1.0f + cosw) * 0.5f,
                       1.0f + alpha, -2.0f * cosw, 1.0f - alpha);
    }

    void setLowPass (float freq, float q = 0.7071f)
    {
        active = true;
        freq = std::clamp (freq, 40.0f, static_cast<float> (sr * 0.45));
        const float w0 = juce::MathConstants<float>::twoPi * freq / static_cast<float> (sr);
        const float cosw = std::cos (w0);
        const float alpha = std::sin (w0) / (2.0f * q);
        setNormalized ((1.0f - cosw) * 0.5f, 1.0f - cosw, (1.0f - cosw) * 0.5f,
                       1.0f + alpha, -2.0f * cosw, 1.0f - alpha);
    }

    void setBandPass (float freq, float q = 1.0f)
    {
        active = true;
        freq = std::clamp (freq, 30.0f, static_cast<float> (sr * 0.45));
        const float w0 = juce::MathConstants<float>::twoPi * freq / static_cast<float> (sr);
        const float cosw = std::cos (w0);
        const float alpha = std::sin (w0) / (2.0f * std::max (0.15f, q));
        setNormalized (alpha, 0.0f, -alpha,
                       1.0f + alpha, -2.0f * cosw, 1.0f - alpha);
    }

    void setPeak (float freq, float gainDb, float q = 1.0f)
    {
        if (std::abs (gainDb) < 0.01f) { setBypass(); return; }
        active = true;
        freq = std::clamp (freq, 20.0f, static_cast<float> (sr * 0.45));
        const float A = std::pow (10.0f, gainDb / 40.0f);
        const float w0 = juce::MathConstants<float>::twoPi * freq / static_cast<float> (sr);
        const float cosw = std::cos (w0);
        const float alpha = std::sin (w0) / (2.0f * q);
        setNormalized (1.0f + alpha * A, -2.0f * cosw, 1.0f - alpha * A,
                       1.0f + alpha / A, -2.0f * cosw, 1.0f - alpha / A);
    }

    void setLowShelf (float freq, float gainDb)
    {
        if (std::abs (gainDb) < 0.01f) { setBypass(); return; }
        active = true;
        freq = std::clamp (freq, 20.0f, static_cast<float> (sr * 0.45));
        const float A = std::pow (10.0f, gainDb / 40.0f);
        const float w0 = juce::MathConstants<float>::twoPi * freq / static_cast<float> (sr);
        const float cosw = std::cos (w0);
        const float sq = std::sqrt (2.0f * A) * std::sin (w0);
        setNormalized (A * ((A + 1.0f) - (A - 1.0f) * cosw + sq),
                       2.0f * A * ((A - 1.0f) - (A + 1.0f) * cosw),
                       A * ((A + 1.0f) - (A - 1.0f) * cosw - sq),
                       (A + 1.0f) + (A - 1.0f) * cosw + sq,
                       -2.0f * ((A - 1.0f) + (A + 1.0f) * cosw),
                       (A + 1.0f) + (A - 1.0f) * cosw - sq);
    }

    void setHighShelf (float freq, float gainDb)
    {
        if (std::abs (gainDb) < 0.01f) { setBypass(); return; }
        active = true;
        freq = std::clamp (freq, 20.0f, static_cast<float> (sr * 0.45));
        const float A = std::pow (10.0f, gainDb / 40.0f);
        const float w0 = juce::MathConstants<float>::twoPi * freq / static_cast<float> (sr);
        const float cosw = std::cos (w0);
        const float sq = std::sqrt (2.0f * A) * std::sin (w0);
        setNormalized (A * ((A + 1.0f) + (A - 1.0f) * cosw + sq),
                       -2.0f * A * ((A - 1.0f) + (A + 1.0f) * cosw),
                       A * ((A + 1.0f) + (A - 1.0f) * cosw - sq),
                       (A + 1.0f) - (A - 1.0f) * cosw + sq,
                       2.0f * ((A - 1.0f) - (A + 1.0f) * cosw),
                       (A + 1.0f) - (A - 1.0f) * cosw - sq);
    }

    inline float processSample (int ch, float x) noexcept
    {
        if (! active) return x;
        const auto c = static_cast<size_t> (ch & 1);
        const float y = b0 * x + z1[c];
        z1[c] = b1 * x - a1 * y + z2[c];
        z2[c] = b2 * x - a2 * y;
        return y;
    }

    void processBuffer (juce::AudioBuffer<float>& buffer) noexcept
    {
        if (! active) return;
        const int numCh = std::min (2, buffer.getNumChannels());
        const int numSamples = buffer.getNumSamples();
        for (int ch = 0; ch < numCh; ++ch)
        {
            auto* data = buffer.getWritePointer (ch);
            for (int i = 0; i < numSamples; ++i)
                data[i] = processSample (ch, data[i]);
        }
    }

private:
    void setNormalized (float nb0, float nb1, float nb2, float na0, float na1, float na2)
    {
        const float inv = 1.0f / na0;
        b0 = nb0 * inv; b1 = nb1 * inv; b2 = nb2 * inv;
        a1 = na1 * inv; a2 = na2 * inv;
    }

    double sr = 44100.0;
    bool active = false;
    float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    std::array<float, 2> z1 { 0.0f, 0.0f };
    std::array<float, 2> z2 { 0.0f, 0.0f };
};

//==============================================================================
// Crossover Linkwitz-Riley 2do Orden (12 dB/oct) Estereo
// Suma plana exacta: low - high = All-Pass (0.0000 dB ripple)
//==============================================================================
class LR2SplitStereo
{
public:
    void prepare (double sampleRate, float cutoffHz)
    {
        const double sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fc = std::clamp (cutoffHz, 25.0f, static_cast<float> (sr * 0.42));
        const float k = std::tan (juce::MathConstants<float>::pi * fc / static_cast<float> (sr));
        const float inv = 1.0f / (1.0f + k);
        lpB0 = k * inv;
        hpB0 = inv;
        a1   = (k - 1.0f) * inv;
        reset();
    }

    void reset()
    {
        lp1X.fill (0.0f); lp1Y.fill (0.0f); lp2X.fill (0.0f); lp2Y.fill (0.0f);
        hp1X.fill (0.0f); hp1Y.fill (0.0f); hp2X.fill (0.0f); hp2Y.fill (0.0f);
    }

    inline void processSample (int ch, float x, float& lowOut, float& highOut) noexcept
    {
        const auto c = static_cast<size_t> (ch & 1);

        const float l1 = lpB0 * (x + lp1X[c]) - a1 * lp1Y[c];
        lp1X[c] = x; lp1Y[c] = l1;
        const float l2 = lpB0 * (l1 + lp2X[c]) - a1 * lp2Y[c];
        lp2X[c] = l1; lp2Y[c] = l2;
        lowOut = l2;

        const float h1 = hpB0 * (x - hp1X[c]) - a1 * hp1Y[c];
        hp1X[c] = x; hp1Y[c] = h1;
        const float h2 = hpB0 * (h1 - hp2X[c]) - a1 * hp2Y[c];
        hp2X[c] = h1; hp2Y[c] = h2;
        highOut = h2;
    }

private:
    float lpB0 = 0.05f, hpB0 = 0.95f, a1 = -0.9f;
    std::array<float, 2> lp1X {}, lp1Y {}, lp2X {}, lp2Y {};
    std::array<float, 2> hp1X {}, hp1Y {}, hp2X {}, hp2Y {};
};

//==============================================================================
// Crossover 3 Bandas LR2 Estereo (Suma 100% plana: low_ap - mid + high)
//==============================================================================
class LR2ThreeBandStereo
{
public:
    void prepare (double sampleRate, float lowMidHz = 180.0f, float midHighHz = 2500.0f)
    {
        const double sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        splitLow.prepare (sr, lowMidHz);
        splitHigh.prepare (sr, midHighHz);

        const float fc = std::clamp (midHighHz, 40.0f, static_cast<float> (sr * 0.42));
        const float k = std::tan (juce::MathConstants<float>::pi * fc / static_cast<float> (sr));
        apCoeff = (k - 1.0f) / (k + 1.0f);
        reset();
    }

    void reset()
    {
        splitLow.reset();
        splitHigh.reset();
        apZ1.fill (0.0f);
    }

    inline void processSample (int ch, float x, float& low, float& mid, float& high) noexcept
    {
        const auto c = static_cast<size_t> (ch & 1);
        float rawLow = 0.0f, midHigh = 0.0f;
        splitLow.processSample (ch, x, rawLow, midHigh);

        const float lowAligned = apCoeff * rawLow + apZ1[c];
        apZ1[c] = rawLow - apCoeff * lowAligned;
        low = lowAligned;

        splitHigh.processSample (ch, midHigh, mid, high);
    }

private:
    LR2SplitStereo splitLow, splitHigh;
    float apCoeff = 0.0f;
    std::array<float, 2> apZ1 { 0.0f, 0.0f };
};

//==============================================================================
// Filtro TPT State Variable Filter (Zero-Delay Feedback — ultra limpio a 1x)
//==============================================================================
class TptSvfStereo
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        reset();
    }

    void reset()
    {
        ic1eq = { 0.0f, 0.0f };
        ic2eq = { 0.0f, 0.0f };
        hp1State = { 0.0f, 0.0f };
    }

    void setBypass()
    {
        active = false;
        thirdOrderHp = false;
    }

    void setHighPass (float freq, float q = 0.7071f, bool is18dB = false)
    {
        active = true;
        thirdOrderHp = is18dB;
        freq = std::clamp (freq, 18.0f, static_cast<float> (sr * 0.44));
        const float g = std::tan (juce::MathConstants<float>::pi * freq / static_cast<float> (sr));
        const float k = 1.0f / std::max (0.1f, q);
        a1 = 1.0f / (1.0f + g * (g + k));
        a2 = g * a1;
        a3 = g * a2;
        m0 = 1.0f; m1 = -k; m2 = -1.0f;
        hp1Coeff = g / (1.0f + g);
    }

    void setBell (float freq, float gainDb, float q = 1.0f)
    {
        if (std::abs (gainDb) < 0.01f) { setBypass(); return; }
        active = true;
        thirdOrderHp = false;
        freq = std::clamp (freq, 20.0f, static_cast<float> (sr * 0.44));
        const float A = std::pow (10.0f, gainDb / 40.0f);
        const float g = std::tan (juce::MathConstants<float>::pi * freq / static_cast<float> (sr));
        const float k = 1.0f / (std::max (0.1f, q) * A);
        a1 = 1.0f / (1.0f + g * (g + k));
        a2 = g * a1;
        a3 = g * a2;
        m0 = 1.0f; m1 = k * (A * A - 1.0f); m2 = 0.0f;
    }

    void setLowShelf (float freq, float gainDb, float q = 0.7071f)
    {
        if (std::abs (gainDb) < 0.01f) { setBypass(); return; }
        active = true;
        thirdOrderHp = false;
        freq = std::clamp (freq, 20.0f, static_cast<float> (sr * 0.44));
        const float A = std::pow (10.0f, gainDb / 40.0f);
        const float g = std::tan (juce::MathConstants<float>::pi * freq / static_cast<float> (sr)) / std::sqrt (A);
        const float k = 1.0f / std::max (0.25f, q);
        a1 = 1.0f / (1.0f + g * (g + k));
        a2 = g * a1;
        a3 = g * a2;
        m0 = 1.0f; m1 = k * (A - 1.0f); m2 = (A * A - 1.0f);
    }

    void setHighShelf (float freq, float gainDb, float q = 0.7071f)
    {
        if (std::abs (gainDb) < 0.01f) { setBypass(); return; }
        active = true;
        thirdOrderHp = false;
        freq = std::clamp (freq, 20.0f, static_cast<float> (sr * 0.44));
        const float A = std::pow (10.0f, gainDb / 40.0f);
        const float g = std::tan (juce::MathConstants<float>::pi * freq / static_cast<float> (sr)) * std::sqrt (A);
        const float k = 1.0f / std::max (0.25f, q);
        a1 = 1.0f / (1.0f + g * (g + k));
        a2 = g * a1;
        a3 = g * a2;
        m0 = A * A; m1 = k * (1.0f - A) * A; m2 = (1.0f - A * A);
    }

    inline float processSample (int ch, float v0) noexcept
    {
        if (! active) return v0;
        const auto c = static_cast<size_t> (ch & 1);

        const float v3 = v0 - ic2eq[c];
        const float v1 = a1 * ic1eq[c] + a2 * v3;
        const float v2 = ic2eq[c] + a2 * ic1eq[c] + a3 * v3;
        ic1eq[c] = 2.0f * v1 - ic1eq[c];
        ic2eq[c] = 2.0f * v2 - ic2eq[c];

        float out = m0 * v0 + m1 * v1 + m2 * v2;

        if (thirdOrderHp)
        {
            const float lp = hp1State[c] + hp1Coeff * (out - hp1State[c]);
            hp1State[c] = 2.0f * lp - hp1State[c];
            out -= lp;
        }
        return out;
    }

private:
    double sr = 44100.0;
    bool active = false;
    bool thirdOrderHp = false;
    float a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m0 = 1.0f, m1 = 0.0f, m2 = 0.0f;
    float hp1Coeff = 0.0f;
    std::array<float, 2> ic1eq { 0.0f, 0.0f };
    std::array<float, 2> ic2eq { 0.0f, 0.0f };
    std::array<float, 2> hp1State { 0.0f, 0.0f };
};

//==============================================================================
// EP-1 GLUE & PREAMP (v1.3 — Autentico Bandpass Maestro Echoplex EP-1 + Low Rec LR2)
// - EP-1 Pure (0ms): Bandpass real colorido donde los bajos casi se esfuman
//   (-16 dB @ 140 Hz, -22 dB @ 100 Hz) y medios/presencia saltan al frente con
//   cabezal de cinta (LPF hasta 9.6 kHz + All-Pass 950 Hz).
// - EP-1 Glue + Low Rec: Crossover LR2 coherente en fase a 210 Hz: la banda alta
//   recibe el MISMO caracter EP-1 potente y colorido mientras los graves (<210 Hz)
//   vuelven limpios y solidos sin cancelaciones ni barro.
//==============================================================================
class EP1LinearStage
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        lowRecSplit.prepare (sr, 210.0f);
        lowRecSubHpf.prepare (sr);
        lowRecSubHpf.setHighPass (34.0f, 0.7071f);

        ep1Hpf.prepare (sr);
        ep1LowDip.prepare (sr);
        ep1LowRecover.prepare (sr);
        ep1MidFocus.prepare (sr);
        ep1PresFocus.prepare (sr);
        ep1TapeLpf.prepare (sr);

        const float t = std::tan (juce::MathConstants<float>::pi * 950.0f / fs);
        ep1ApCoeff = (t - 1.0f) / (t + 1.0f);

        lastCircuit = -1;
        lastGlue = -1.0f;
        reset();
    }

    void reset()
    {
        lowRecSplit.reset();
        lowRecSubHpf.reset();
        ep1Hpf.reset(); ep1LowDip.reset(); ep1LowRecover.reset();
        ep1MidFocus.reset(); ep1PresFocus.reset(); ep1TapeLpf.reset();
        apZ1.fill (0.0f);
    }

    void configure (int circuit, float glueAmount)
    {
        const int c = std::clamp (circuit, 0, 3);
        const float g = std::clamp (glueAmount, 0.0f, 1.0f);
        if (c == lastCircuit && std::abs (g - lastGlue) < 0.003f)
            return;

        lastCircuit = c;
        lastGlue    = g;

        ep1Hpf.setBypass();
        ep1LowDip.setBypass();
        ep1LowRecover.setBypass();
        ep1MidFocus.setBypass();
        ep1PresFocus.setBypass();
        ep1TapeLpf.setBypass();
        useHeadAllPass = false;
        useLowRecSplit = false;

        if (g <= 0.003f)
        {
            anyActive = false;
            return;
        }

        const float gc = std::sqrt (g);

        ep1OutTrim = 1.0f;
        if (c == 0) // EP-1 Glue + Low Rec (LR2 a 210 Hz: super-bandpass EP-1 arriba + bajos limpios abajo)
        {
            anyActive = true;
            useHeadAllPass = true;
            useLowRecSplit = true;
            ep1OutTrim = 1.0f - 0.18f * gc;
            ep1MidFocus.setPeak  (1450.0f, 4.6f * gc, 0.78f);
            ep1PresFocus.setPeak (3400.0f, 2.8f * gc, 1.05f);
            ep1TapeLpf.setLowPass (juce::jmap (gc, 0.0f, 1.0f, 20500.0f, 9600.0f), 0.72f);
        }
        else if (c == 1) // EP-1 Pure (0ms) — Super-bandpass Echoplex limpio donde los bajos casi se esfuman
        {
            anyActive = true;
            useHeadAllPass = true;
            ep1OutTrim = 1.0f - 0.18f * gc;
            ep1Hpf.setHighPass    (juce::jmap (gc, 0.0f, 1.0f, 35.0f, 255.0f), 0.72f);
            ep1LowDip.setLowShelf (260.0f, -5.8f * gc);
            ep1MidFocus.setPeak   (1450.0f, 4.6f * gc, 0.78f);
            ep1PresFocus.setPeak  (3400.0f, 2.8f * gc, 1.05f);
            ep1TapeLpf.setLowPass (juce::jmap (gc, 0.0f, 1.0f, 20500.0f, 9600.0f), 0.72f);
        }
        else if (c == 2) // Modern Solid-State
        {
            anyActive = true;
            ep1LowRecover.setLowShelf (95.0f, 0.8f * gc);
            ep1PresFocus.setPeak      (2900.0f, 1.1f * gc, 0.90f);
        }
        else // 3: Hi-Fi Tube
        {
            anyActive = true;
            ep1LowRecover.setLowShelf (115.0f, 1.2f * gc);
            ep1TapeLpf.setHighShelf   (10500.0f, 1.4f * gc);
        }
    }

    inline float processSample (int ch, float x) noexcept
    {
        if (! anyActive) return x;
        const auto c = static_cast<size_t> (ch & 1);

        if (useLowRecSplit)
        {
            float lowPart = 0.0f, hiPart = 0.0f;
            lowRecSplit.processSample (ch, x, lowPart, hiPart);

            const float cleanLow = lowRecSubHpf.processSample (ch, lowPart);

            hiPart = ep1MidFocus.processSample  (ch, hiPart);
            hiPart = ep1PresFocus.processSample (ch, hiPart);
            hiPart = ep1TapeLpf.processSample   (ch, hiPart);

            // Recombinacion plana LR2: low - high
            float out = cleanLow - hiPart;

            const float apOut = ep1ApCoeff * out + apZ1[c];
            apZ1[c] = out - ep1ApCoeff * apOut;
            return apOut * ep1OutTrim;
        }

        x = ep1Hpf.processSample        (ch, x);
        x = ep1LowDip.processSample     (ch, x);
        x = ep1MidFocus.processSample   (ch, x);
        x = ep1PresFocus.processSample  (ch, x);
        x = ep1TapeLpf.processSample    (ch, x);

        if (useHeadAllPass)
        {
            const float apOut = ep1ApCoeff * x + apZ1[c];
            apZ1[c] = x - ep1ApCoeff * apOut;
            x = apOut;
        }

        x = ep1LowRecover.processSample (ch, x);
        return x * ep1OutTrim;
    }

private:
    double sr = 44100.0;
    int lastCircuit = -1;
    float lastGlue = -1.0f;
    float ep1ApCoeff = 0.0f;
    float ep1OutTrim = 1.0f;
    bool anyActive = false;
    bool useHeadAllPass = false;
    bool useLowRecSplit = false;
    std::array<float, 2> apZ1 { 0.0f, 0.0f };
    LR2SplitStereo lowRecSplit;
    StereoBiquad lowRecSubHpf;
    StereoBiquad ep1Hpf, ep1LowDip, ep1LowRecover, ep1MidFocus, ep1PresFocus, ep1TapeLpf;
};

class EP1NonlinearStage
{
public:
    void prepare (double sampleRate)
    {
        const double sr = sampleRate > 0.0 ? sampleRate : 88200.0;
        dcCoeff = std::exp (-juce::MathConstants<float>::twoPi * 5.0f / static_cast<float> (sr));
        reset();
    }

    void reset()
    {
        dcIn.fill (0.0f);
        dcOut.fill (0.0f);
    }

    inline float processSample (int ch, float x, int circuit, float glueAmount) noexcept
    {
        const float g = std::clamp (glueAmount, 0.0f, 1.0f);
        if (g <= 0.003f) return x;

        const auto c = static_cast<size_t> (ch & 1);
        const float gc = std::sqrt (g);
        float y = x;

        if (circuit == 0 || circuit == 1) // Maestro EP-1 (6EU7 limpio, Drive = 0): cohesion microscopica sin saturar (<0.5% THD)
        {
            const float pre   = 0.25f + gc * 0.20f;
            const float bias  = 0.020f * gc;
            const float bTanh = AnalogDspFast::fastTanh (bias);
            const float slope = std::max (0.25f, 1.0f - bTanh * bTanh);
            y = (AnalogDspFast::fastTanh (x * pre + bias) - bTanh) / (pre * slope);
        }
        else if (circuit == 2) // Modern Solid-State
        {
            const float pre = 1.0f + gc * 2.65f;
            const float xIn = x * pre;
            y = (xIn / std::sqrt (1.0f + 0.68f * xIn * xIn)) / pre;
        }
        else // 3: Hi-Fi Tube
        {
            const float pre    = 1.0f + gc * 2.85f;
            const float bias1  = 0.24f * gc;
            const float b1Tanh = AnalogDspFast::fastTanh (bias1);
            const float s1     = std::max (0.25f, 1.0f - b1Tanh * b1Tanh);
            const float y1     = (AnalogDspFast::fastTanh (x * pre + bias1) - b1Tanh) / (pre * s1);

            const float pre2   = pre * 1.15f;
            const float bias2  = bias1 * 1.40f;
            const float b2Tanh = AnalogDspFast::fastTanh (bias2);
            const float s2     = std::max (0.25f, 1.0f - b2Tanh * b2Tanh);
            const float y2     = (AnalogDspFast::fastTanh (x * pre2 + bias2) - b2Tanh) / (pre2 * s2);

            y = 0.82f * y1 + 0.18f * y2;
        }

        const float dc = y - dcIn[c] + dcCoeff * dcOut[c];
        dcIn[c] = y;
        dcOut[c] = dc;
        return dc;
    }

private:
    float dcCoeff = 0.9996f;
    std::array<float, 2> dcIn { 0.0f, 0.0f };
    std::array<float, 2> dcOut { 0.0f, 0.0f };
};

//==============================================================================
// FreshAirExciterStage (Estilo Fresh Air + Nuro Mid/High Air & Air Exciter)
// Corre a 2x HQ en MIXING (cero aliasing) y a 1x en TRACKING 0ms
//==============================================================================
class FreshAirExciterStage
{
public:
    void prepare (double sampleRate)
    {
        const double sr = sampleRate > 0.0 ? sampleRate : 88200.0;
        const float fs = static_cast<float> (sr);

        midAirBp.prepare (sr);   midAirBp.setBandPass (3600.0f, 0.72f);
        highAirHp.prepare (sr);  highAirHp.setHighPass (8200.0f, 0.7071f);
        harmFeedHp.prepare (sr); harmFeedHp.setHighPass (2200.0f, 0.7071f);
        harmOutHp.prepare (sr);  harmOutHp.setHighPass (6200.0f, 0.7071f);
        silkLpf.prepare (sr);    silkLpf.setLowPass (19200.0f, 0.68f);
        sibGuardBp.prepare (sr); sibGuardBp.setBandPass (7200.0f, 1.55f);

        sibAtkCoeff = 1.0f - std::exp (-1.0f / (0.0012f * fs));
        sibRelCoeff = 1.0f - std::exp (-1.0f / (0.0300f * fs));
        refAtkCoeff = 1.0f - std::exp (-1.0f / (0.0040f * fs));
        refRelCoeff = 1.0f - std::exp (-1.0f / (0.0550f * fs));
        airAtkCoeff = 1.0f - std::exp (-1.0f / (0.0030f * fs));
        airRelCoeff = 1.0f - std::exp (-1.0f / (0.0450f * fs));

        reset();
    }

    void reset()
    {
        midAirBp.reset(); highAirHp.reset();
        harmFeedHp.reset(); harmOutHp.reset();
        silkLpf.reset(); sibGuardBp.reset();
        sibEnv.fill (0.0f);
        refEnv.fill (0.0f);
        hiAirEnv.fill (0.0f);
    }

    inline float processSample (int ch, float x, float airAmount) noexcept
    {
        const float a = std::clamp (airAmount, 0.0f, 1.0f);
        if (a <= 0.002f) return x;

        const auto c = static_cast<size_t> (ch & 1);
        const float absX = std::abs (x);
        refEnv[c] += ((absX > refEnv[c]) ? refAtkCoeff : refRelCoeff) * (absX - refEnv[c]);

        const float midAir = midAirBp.processSample (ch, x);

        const float rawHiAir = highAirHp.processSample (ch, x);
        const float absHi = std::abs (rawHiAir);
        hiAirEnv[c] += ((absHi > hiAirEnv[c]) ? airAtkCoeff : airRelCoeff) * (absHi - hiAirEnv[c]);
        const float hiCompGain = 1.18f / (1.0f + hiAirEnv[c] * 3.2f);
        const float highAir = rawHiAir * hiCompGain;

        const float feed = harmFeedHp.processSample (ch, x);
        const float normScale = std::clamp (0.28f / (refEnv[c] + 0.045f), 1.0f, 5.2f);
        const float driven = feed * normScale * (1.25f + a * 0.95f);

        constexpr float bias = 0.38f;
        const float bTanh = AnalogDspFast::fastTanh (bias);
        const float slope = 1.0f - bTanh * bTanh;
        const float rawHarm = (AnalogDspFast::fastTanh (driven + bias) - bTanh - driven * slope) / normScale;
        const float cleanHarm = harmOutHp.processSample (ch, rawHarm);

        const float sibSig = std::abs (sibGuardBp.processSample (ch, x));
        sibEnv[c] += ((sibSig > sibEnv[c]) ? sibAtkCoeff : sibRelCoeff) * (sibSig - sibEnv[c]);
        const float sibOver = std::max (0.0f, sibEnv[c] - (0.018f + refEnv[c] * 0.22f));
        const float sibDuck = std::clamp (1.0f / (1.0f + sibOver * 11.0f), 0.68f, 1.0f);

        const float airCurve = 0.65f * a + 0.35f * a * a;
        const float midAdd   = midAir    * (airCurve * 0.68f) * (0.78f + 0.22f * sibDuck);
        const float highAdd  = highAir   * (airCurve * 1.95f) * sibDuck;
        const float harmAdd  = cleanHarm * (airCurve * 2.40f) * sibDuck;

        const float excitedSilk = silkLpf.processSample (ch, midAdd + highAdd + harmAdd);
        return x + excitedSilk;
    }

private:
    float sibAtkCoeff = 0.02f, sibRelCoeff = 0.001f;
    float refAtkCoeff = 0.006f, refRelCoeff = 0.0004f;
    float airAtkCoeff = 0.008f, airRelCoeff = 0.0005f;
    StereoBiquad midAirBp, highAirHp, harmFeedHp, harmOutHp, silkLpf, sibGuardBp;
    std::array<float, 2> sibEnv { 0.0f, 0.0f };
    std::array<float, 2> refEnv { 0.0f, 0.0f };
    std::array<float, 2> hiAirEnv { 0.0f, 0.0f };
};

//==============================================================================
// Modelado de Gabinetes (Guitar Mono/Stereo, Bass Amp)
//==============================================================================
class CabinetVoicingStage
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);
        exAtkCoeffGtr  = 1.0f - std::exp (-1.0f / (0.003f * fs));
        exAtkCoeffBass = 1.0f - std::exp (-1.0f / (0.014f * fs));
        exRelCoeff     = 1.0f - std::exp (-1.0f / (0.065f * fs));
        exLowCoeff     = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 160.0f / fs);
        palmLowCoeff   = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 140.0f / fs);
        palmHighCoeff  = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 260.0f / fs);

        for (int ch = 0; ch < 2; ++ch)
        {
            hpf[ch].prepare (sr); lpf1[ch].prepare (sr); lpf2[ch].prepare (sr);
            boxRes[ch].prepare (sr); cabBody[ch].prepare (sr);
            coneNotch1[ch].prepare (sr); coneNotch2[ch].prepare (sr); coneEdge[ch].prepare (sr);
        }
        reset();
    }

    void reset()
    {
        exLowState.fill (0.0f); exEnv.fill (0.0f);
        palmLowState.fill (0.0f); palmHighState.fill (0.0f); palmEnv.fill (0.0f);
        for (int ch = 0; ch < 2; ++ch)
        {
            hpf[ch].reset(); lpf1[ch].reset(); lpf2[ch].reset();
            boxRes[ch].reset(); cabBody[ch].reset();
            coneNotch1[ch].reset(); coneNotch2[ch].reset(); coneEdge[ch].reset();
        }
    }

    void configure (int sourceIdx, float driveAmount, float offAxisNorm = 0.0f)
    {
        active = false;
        stereoSpreadAmount = 0.0f;
        isBassCab = false;
        cabDrive = std::clamp (driveAmount, 0.0f, 1.0f);
        const float offAx = std::clamp (offAxisNorm, 0.0f, 1.0f);

        for (int ch = 0; ch < 2; ++ch)
        {
            hpf[ch].setBypass(); lpf1[ch].setBypass(); lpf2[ch].setBypass();
            boxRes[ch].setBypass(); cabBody[ch].setBypass();
            coneNotch1[ch].setBypass(); coneNotch2[ch].setBypass(); coneEdge[ch].setBypass();
        }

        if (sourceIdx == 4)
        {
            active = true;
            const float beamCut = juce::jmap (offAx, 0.0f, 1.0f, 5800.0f, 3600.0f);
            const float edgeDb  = juce::jmap (offAx, 0.0f, 1.0f, 3.4f, 0.6f) + cabDrive * 1.2f;
            for (int ch = 0; ch < 2; ++ch)
            {
                hpf[ch].setHighPass (84.0f, 0.85f);
                boxRes[ch].setPeak (118.0f, 3.2f, 2.2f);
                cabBody[ch].setPeak (480.0f, 1.8f + cabDrive * 0.9f, 1.15f);
                coneNotch1[ch].setPeak (1150.0f, -4.0f, 3.6f);
                coneNotch2[ch].setPeak (3150.0f, -3.2f, 4.2f);
                coneEdge[ch].setPeak (2250.0f, edgeDb, 1.75f);
                lpf1[ch].setLowPass (beamCut, 0.82f);
                lpf2[ch].setLowPass (beamCut * 1.08f, 0.72f);
            }
        }
        else if (sourceIdx == 5)
        {
            active = true;
            stereoSpreadAmount = 0.36f;
            const float beamCutL = juce::jmap (offAx, 0.0f, 1.0f, 6200.0f, 3850.0f);
            const float beamCutR = juce::jmap (offAx, 0.0f, 1.0f, 5400.0f, 3400.0f);

            hpf[0].setHighPass (80.0f, 0.84f);
            boxRes[0].setPeak (124.0f, 3.0f, 2.1f);
            cabBody[0].setPeak (540.0f, 1.6f + cabDrive * 0.9f, 1.1f);
            coneNotch1[0].setPeak (1280.0f, -3.8f, 3.8f);
            coneNotch2[0].setPeak (3400.0f, -3.0f, 4.4f);
            coneEdge[0].setPeak (2550.0f, juce::jmap (offAx, 0.0f, 1.0f, 3.8f, 0.9f) + cabDrive * 1.3f, 1.8f);
            lpf1[0].setLowPass (beamCutL, 0.80f);
            lpf2[0].setLowPass (beamCutL * 1.08f, 0.72f);

            hpf[1].setHighPass (90.0f, 0.80f);
            boxRes[1].setPeak (108.0f, 3.4f, 1.9f);
            cabBody[1].setPeak (410.0f, 2.4f + cabDrive * 1.0f, 1.2f);
            coneNotch1[1].setPeak (980.0f, -3.4f, 3.4f);
            coneNotch2[1].setPeak (2850.0f, -3.5f, 4.0f);
            coneEdge[1].setPeak (1950.0f, juce::jmap (offAx, 0.0f, 1.0f, 2.8f, 0.5f) + cabDrive * 1.1f, 1.55f);
            lpf1[1].setLowPass (beamCutR, 0.85f);
            lpf2[1].setLowPass (beamCutR * 1.10f, 0.74f);
        }
        else if (sourceIdx == 6)
        {
            active = true;
            isBassCab = true;
            const float tweeterCut = juce::jmap (offAx, 0.0f, 1.0f, 4800.0f, 2900.0f);
            for (int ch = 0; ch < 2; ++ch)
            {
                hpf[ch].setHighPass (32.0f, 0.85f);
                boxRes[ch].setPeak (66.0f, 3.5f + cabDrive * 1.0f, 1.35f);
                cabBody[ch].setPeak (780.0f, 2.5f + cabDrive * 1.4f, 1.35f);
                coneNotch1[ch].setPeak (360.0f, -2.4f, 2.1f);
                coneNotch2[ch].setPeak (1850.0f, -2.2f, 2.8f);
                coneEdge[ch].setPeak (2600.0f, juce::jmap (offAx, 0.0f, 1.0f, 1.8f, -0.4f), 1.6f);
                lpf1[ch].setLowPass (tweeterCut, 0.82f);
                lpf2[ch].setLowPass (tweeterCut * 1.12f, 0.72f);
            }
        }
    }

    void processBuffer (juce::AudioBuffer<float>& buffer) noexcept
    {
        if (! active || buffer.getNumChannels() < 2) return;

        const int numSamples = buffer.getNumSamples();
        auto* L = buffer.getWritePointer (0);
        auto* R = buffer.getWritePointer (1);
        const float atkCoeff = isBassCab ? exAtkCoeffBass : exAtkCoeffGtr;
        const float satDrive = 1.06f + cabDrive * (isBassCab ? 0.85f : 1.15f);
        const float bias = (isBassCab ? 0.03f : 0.045f) * cabDrive;
        const float biasTanh = AnalogDspFast::fastTanh (bias);
        const float invNorm = 1.0f / (1.0f + cabDrive * 0.45f);

        auto processChannel = [&] (int ch, float x) noexcept -> float
        {
            const auto c = static_cast<size_t> (ch & 1);
            exLowState[c] += exLowCoeff * (x - exLowState[c]);
            const float absLow = std::abs (exLowState[c]);
            exEnv[c] += ((absLow > exEnv[c]) ? atkCoeff : exRelCoeff) * (absLow - exEnv[c]);
            const float excursionComp = 1.0f / (1.0f + exEnv[c] * (isBassCab ? 0.75f : 0.52f));

            float y = (AnalogDspFast::fastTanh (x * satDrive + bias) - biasTanh) * invNorm;
            y *= excursionComp;

            y = hpf[c].processSample (ch, y);
            y = boxRes[c].processSample (ch, y);
            y = cabBody[c].processSample (ch, y);
            y = coneNotch1[c].processSample (ch, y);
            y = coneNotch2[c].processSample (ch, y);
            y = coneEdge[c].processSample (ch, y);
            y = lpf1[c].processSample (ch, y);
            y = lpf2[c].processSample (ch, y);

            palmLowState[c]  += palmLowCoeff  * (y - palmLowState[c]);
            palmHighState[c] += palmHighCoeff * (y - palmHighState[c]);
            const float palmBand = palmHighState[c] - palmLowState[c];
            const float absPalm = std::abs (palmBand);
            palmEnv[c] += ((absPalm > palmEnv[c]) ? atkCoeff : exRelCoeff) * (absPalm - palmEnv[c]);
            const float palmOver = std::max (0.0f, palmEnv[c] - 0.055f);
            const float palmDuck = std::clamp (palmOver * (isBassCab ? 1.30f : 1.75f), 0.0f, 0.28f);
            y -= palmBand * palmDuck;

            if (isBassCab)
            {
                y *= 0.74f;
                y = AnalogDspFast::fastTanh (y * 0.92f) / 0.92f;
            }
            return y;
        };

        for (int i = 0; i < numSamples; ++i)
        {
            if (stereoSpreadAmount <= 0.001f)
            {
                const float out = processChannel (0, 0.5f * (L[i] + R[i]));
                L[i] = R[i] = out;
            }
            else
            {
                const float outL = processChannel (0, L[i]);
                const float outR = processChannel (1, R[i]);
                const float mid  = 0.5f * (outL + outR);
                const float side = 0.5f * (outL - outR) * (1.0f + stereoSpreadAmount);
                L[i] = mid + side;
                R[i] = mid - side;
            }
        }
    }

private:
    double sr = 44100.0;
    bool active = false, isBassCab = false;
    float cabDrive = 0.2f, stereoSpreadAmount = 0.0f;
    float exAtkCoeffGtr = 0.005f, exAtkCoeffBass = 0.0016f, exRelCoeff = 0.0003f, exLowCoeff = 0.02f;
    float palmLowCoeff = 0.015f, palmHighCoeff = 0.030f;
    std::array<float, 2> exLowState {}, exEnv {}, palmLowState {}, palmHighState {}, palmEnv {};
    std::array<StereoBiquad, 2> hpf, lpf1, lpf2, boxRes, cabBody, coneNotch1, coneNotch2, coneEdge;
};

//==============================================================================
// Modelado de Monitores Modernos (Hi-Fi Reference, NS-10, Club Sub-Monitor)
//==============================================================================
class MonitorVoicingStage
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);
        atkCoeff  = 1.0f - std::exp (-1.0f / (0.0025f * fs));
        relCoeff  = 1.0f - std::exp (-1.0f / (0.0550f * fs));
        lowCoeff  = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 150.0f  / fs);
        highCoeff = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 2400.0f / fs);
        dcCoeff   = std::exp (-juce::MathConstants<float>::twoPi * 5.0f / fs);

        hpf.prepare (sr); boxRes.prepare (sr); midDip.prepare (sr);
        hornPeak.prepare (sr); hornNotch.prepare (sr); lpf.prepare (sr);
        reset();
    }

    void reset()
    {
        apZ1.fill (0.0f); lowState.fill (0.0f); highState.fill (0.0f);
        lowEnv.fill (0.0f); highEnv.fill (0.0f); dcIn.fill (0.0f); dcOut.fill (0.0f);
        hpf.reset(); boxRes.reset(); midDip.reset();
        hornPeak.reset(); hornNotch.reset(); lpf.reset();
    }

    void configure (bool isMonitorSource, int monitorIdx, float driveAmount, float offAxisNorm)
    {
        active = isMonitorSource;
        if (! active) return;

        model = std::clamp (monitorIdx, 0, 2);
        drive = std::clamp (driveAmount, 0.0f, 1.0f);
        const float offAx = std::clamp (offAxisNorm, 0.0f, 1.0f);

        float xoverHz = 1800.0f;
        if (model == 0)
        {
            xoverHz = 1800.0f;
            const float hfCut = juce::jmap (offAx, 0.0f, 1.0f, 18500.0f, 12500.0f);
            hpf.setHighPass    (32.0f, 0.72f);
            boxRes.setPeak     (58.0f, 1.2f, 1.4f);
            midDip.setPeak     (450.0f, -0.5f, 1.1f);
            hornPeak.setPeak   (3200.0f, juce::jmap (offAx, 0.0f, 1.0f, 1.1f, 0.2f), 1.0f);
            hornNotch.setBypass();
            lpf.setLowPass     (hfCut, 0.7071f);
        }
        else if (model == 1)
        {
            xoverHz = 2000.0f;
            const float hfCut = juce::jmap (offAx, 0.0f, 1.0f, 12600.0f, 7800.0f);
            hpf.setHighPass    (88.0f, 0.68f);
            boxRes.setPeak     (125.0f, 1.1f, 1.2f);
            midDip.setPeak     (380.0f, -1.8f, 1.15f);
            hornPeak.setPeak   (1650.0f, juce::jmap (offAx, 0.0f, 1.0f, 4.6f, 2.4f), 0.92f);
            hornNotch.setPeak  (5200.0f, -1.4f, 2.4f);
            lpf.setLowPass     (hfCut, 0.76f);
        }
        else
        {
            xoverHz = 1700.0f;
            const float hfCut = juce::jmap (offAx, 0.0f, 1.0f, 15200.0f, 9200.0f);
            hpf.setHighPass    (42.0f, 0.80f);
            boxRes.setPeak     (75.0f, 2.2f, 1.4f);
            midDip.setPeak     (480.0f, -1.4f, 1.2f);
            hornPeak.setPeak   (2900.0f, juce::jmap (offAx, 0.0f, 1.0f, 2.6f, 0.8f), 1.2f);
            hornNotch.setPeak  (6400.0f, -1.5f, 2.8f);
            lpf.setLowPass     (hfCut, 0.75f);
        }

        const float t = std::tan (juce::MathConstants<float>::pi * xoverHz / static_cast<float> (sr));
        apCoeff = (t - 1.0f) / (t + 1.0f);
    }

    void processBuffer (juce::AudioBuffer<float>& buffer) noexcept
    {
        if (! active || buffer.getNumChannels() < 2) return;

        const int numCh = std::min (2, buffer.getNumChannels());
        const int numSamples = buffer.getNumSamples();
        const float normG = 1.0f / (1.0f + drive * 0.25f);

        for (int ch = 0; ch < numCh; ++ch)
        {
            const auto c = static_cast<size_t> (ch);
            auto* data = buffer.getWritePointer (ch);

            for (int i = 0; i < numSamples; ++i)
            {
                float x = data[i];
                x = hpf.processSample (ch, x);
                x = boxRes.processSample (ch, x);
                x = midDip.processSample (ch, x);
                x = hornPeak.processSample (ch, x);
                x = hornNotch.processSample (ch, x);
                x = lpf.processSample (ch, x);

                const float apOut = apCoeff * x + apZ1[c];
                apZ1[c] = x - apCoeff * apOut;
                x = apOut;

                lowState[c]  += lowCoeff  * (x - lowState[c]);
                highState[c] += highCoeff * (x - highState[c]);
                const float absL = std::abs (lowState[c]);
                lowEnv[c] += ((absL > lowEnv[c]) ? atkCoeff : relCoeff) * (absL - lowEnv[c]);

                const float g = (1.03f + drive * 0.30f) / (1.0f + lowEnv[c] * 0.28f);
                const float y = (x * g / std::sqrt (1.0f + 0.20f * x * x * g * g)) * normG;

                const float dc = y - dcIn[c] + dcCoeff * dcOut[c];
                dcIn[c] = y; dcOut[c] = dc;
                data[i] = dc;
            }
        }
    }

private:
    double sr = 44100.0;
    bool active = false;
    int model = 0;
    float drive = 0.2f, apCoeff = 0.0f;
    float atkCoeff = 0.005f, relCoeff = 0.0004f, lowCoeff = 0.02f, highCoeff = 0.25f, dcCoeff = 0.9993f;
    std::array<float, 2> apZ1 {}, lowState {}, highState {}, lowEnv {}, highEnv {}, dcIn {}, dcOut {};
    StereoBiquad hpf, boxRes, midDip, hornPeak, hornNotch, lpf;
};

//==============================================================================
// ModernSurgicalEQ (4 EQs a 1x — cero aliasing, cero saturacion oculta)
//==============================================================================
class ModernSurgicalEQ
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        hpf.prepare (sr);
        low.prepare (sr);
        popMudDip.prepare (sr);
        mid.prepare (sr);
        high.prepare (sr);
        reset();
    }

    void reset()
    {
        hpf.reset(); low.reset(); popMudDip.reset(); mid.reset(); high.reset();
    }

    void updateParameters (int eqModel, float hpfHz,
                           int lowFreqIdx, float lowDb,
                           int midFreqIdx, float midDb,
                           int highFreqIdx, float highDb)
    {
        static constexpr std::array<float, 3> lowFreqs  { 60.0f, 110.0f, 220.0f };
        static constexpr std::array<float, 4> midFreqs  { 700.0f, 1600.0f, 3200.0f, 4800.0f };
        static constexpr std::array<float, 3> highFreqs { 10000.0f, 12000.0f, 16000.0f };

        const float fLow  = lowFreqs[static_cast<size_t> (std::clamp (lowFreqIdx, 0, 2))];
        const float fMid  = midFreqs[static_cast<size_t> (std::clamp (midFreqIdx, 0, 3))];
        const float fHigh = highFreqs[static_cast<size_t> (std::clamp (highFreqIdx, 0, 2))];

        const int model = std::clamp (eqModel, 0, 3);
        popMudDip.setBypass();

        if (hpfHz > 22.0f)
            hpf.setHighPass (hpfHz, (model == 0 || model == 3) ? 0.78f : 0.7071f, (model == 0 || model == 3));
        else
            hpf.setBypass();

        if (model == 0)
        {
            low.setLowShelf  (fLow,  lowDb,  0.7071f);
            mid.setBell      (fMid,  midDb,  1.60f);
            high.setHighShelf(fHigh, highDb, 0.7071f);
        }
        else if (model == 1)
        {
            low.setLowShelf  (fLow,  lowDb,  0.48f);
            mid.setBell      (fMid,  midDb,  0.58f);
            high.setHighShelf(fHigh, highDb, 0.48f);
        }
        else if (model == 2)
        {
            low.setLowShelf  (fLow * 0.92f, lowDb * 1.08f, 0.60f);
            if (lowDb > 0.25f)
                popMudDip.setBell (fLow * 2.20f, -lowDb * 0.34f, 1.15f);
            mid.setBell      (fMid, midDb, 0.92f);
            high.setHighShelf(fHigh * 0.85f, highDb * 1.12f, 0.52f);
        }
        else
        {
            const float lowQ  = 0.72f + std::abs (lowDb)  * 0.045f;
            const float midQ  = 0.65f + std::abs (midDb)  * 0.160f;
            const float highQ = 0.72f + std::abs (highDb) * 0.045f;
            low.setLowShelf  (fLow,  lowDb,  lowQ);
            mid.setBell      (fMid,  midDb,  midQ);
            high.setHighShelf(fHigh, highDb, highQ);
        }
    }

    inline void processSample (int ch, float& x) noexcept
    {
        x = hpf.processSample       (ch, x);
        x = low.processSample       (ch, x);
        x = popMudDip.processSample (ch, x);
        x = mid.processSample       (ch, x);
        x = high.processSample      (ch, x);
    }

private:
    double sr = 44100.0;
    TptSvfStereo hpf, low, popMudDip, mid, high;
};

//==============================================================================
// ModernDynamicsStage v1.3 (Siempre a 1x — Detector Hibrido RMS+Pico + Auto-Gain)
// 0: OTT (3-Band Up/Down) | 1: Multipressor (3-Band Clean) | 2: Modern VCA (SSL Bus)
// - Auto-Gain Inteligente RMS: iguala automaticamente el nivel de salida al nivel
//   previo al compresor (+0.4 dB presente) sin importar el Threshold ni el nivel
//   de entrada (-24 a -6 dBFS). Cero caidas de volumen!
//==============================================================================
class ModernDynamicsStage
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        xover.prepare (sr, 180.0f, 2500.0f);
        scHpf.prepare (sr);
        scHpf.setHighPass (110.0f, 0.7071f);

        static constexpr std::array<float, 3> atkMs { 14.0f, 8.0f, 5.2f };
        static constexpr std::array<float, 3> relMs { 160.0f, 105.0f, 98.0f };
        for (size_t b = 0; b < 3; ++b)
        {
            bandAtk[b] = std::exp (-1.0f / (0.001f * atkMs[b] * fs));
            bandRel[b] = std::exp (-1.0f / (0.001f * relMs[b] * fs));
        }

        bandRmsCoeff = 1.0f - std::exp (-1.0f / (0.035f * fs));
        agcRmsCoeff  = 1.0f - std::exp (-1.0f / (0.180f * fs));
        agcSmCoeff   = 1.0f - std::exp (-1.0f / (0.220f * fs));

        vcaAtk = std::exp (-1.0f / (0.008f * fs));
        vcaRel = std::exp (-1.0f / (0.095f * fs));
        parAtk = std::exp (-1.0f / (0.0005f * fs));
        parRel = std::exp (-1.0f / (0.055f * fs));

        reset();
    }

    void reset()
    {
        xover.reset();
        scHpf.reset();
        for (size_t b = 0; b < 3; ++b)
        {
            bandEnv[b].fill (0.0f);
            bandRmsSq[b].fill (0.0f);
        }
        preRmsSq = 0.0f;
        postRmsSq = 0.0f;
        autoTrimDb = 0.0f;
        vcaEnv.fill (0.0f);
        parEnv = 0.0f;
        gainReductionDb.store (0.0f);
    }

    void configure (int compType, float thresholdDb, bool useScFilter, bool linkStereo)
    {
        const int nextModel = std::clamp (compType, 0, 2);
        if (nextModel != model)
        {
            preRmsSq = 0.0f;
            postRmsSq = 0.0f;
            autoTrimDb = 0.0f;
        }
        model = nextModel;
        threshDb = std::clamp (thresholdDb, -40.0f, 0.0f);
        scFilterOn = useScFilter;
        stereoLinked = linkStereo;
    }

    inline void processStereoSample (float& inL, float& inR, float wetMix, float& frameMaxGr) noexcept
    {
        if (model == 2)
        {
            processModernVca (inL, inR, wetMix, frameMaxGr);
            return;
        }

        float lowL = 0.0f, midL = 0.0f, hiL = 0.0f;
        float lowR = 0.0f, midR = 0.0f, hiR = 0.0f;
        xover.processSample (0, inL, lowL, midL, hiL);
        xover.processSample (1, inR, lowR, midR, hiR);

        std::array<float, 3> bL { lowL, midL, hiL };
        std::array<float, 3> bR { lowR, midR, hiR };

        static constexpr std::array<float, 3> bandTrimDb   {  0.0f, -1.0f, -1.5f };
        static constexpr std::array<float, 3> maxUpBoostDb {  6.5f,  7.5f,  5.2f };
        const bool isOtt = (model == 0);
        constexpr float kneeDb = 6.0f;

        float maxBandGr = 0.0f;

        for (size_t b = 0; b < 3; ++b)
        {
            const bool lowVocalFocus = (b == 0 && scFilterOn);
            const float downThresh = threshDb + bandTrimDb[b] + (lowVocalFocus ? 4.0f : 0.0f);
            const float upThresh   = downThresh - 10.0f; // mas cercano para que el upward OTT realmente levante cuerpo

            auto computeGainDb = [&] (float level) noexcept -> float
            {
                const float db = AnalogDspFast::fastGainToDb (level + 1.0e-6f);
                float gainDeltaDb = 0.0f;

                const float diff = db - downThresh;
                float over = 0.0f;
                if (2.0f * diff >= -kneeDb)
                {
                    if (2.0f * std::abs (diff) <= kneeDb)
                        over = (diff + kneeDb * 0.5f) * (diff + kneeDb * 0.5f) / (2.0f * kneeDb);
                    else
                        over = diff;
                }
                if (over > 0.0f)
                {
                    const float downRatio = isOtt ? (lowVocalFocus ? 2.8f : 4.5f) : (lowVocalFocus ? 2.0f : 2.8f);
                    gainDeltaDb -= over * (1.0f - 1.0f / downRatio);
                }

                if (isOtt && ! lowVocalFocus && db < upThresh && db > -56.0f)
                {
                    const float under = upThresh - db;
                    const float noiseGate = std::clamp ((db + 56.0f) / 10.0f, 0.0f, 1.0f);
                    const float upBoost = std::min (under * 0.42f, maxUpBoostDb[b]) * noiseGate;
                    gainDeltaDb += upBoost;
                }

                // Auto-makeup base proporcional al threshold (ajustado luego por el igualador RMS)
                float makeup = isOtt
                    ? std::clamp ((-downThresh - 8.0f) * 0.38f, 0.0f, 10.0f)
                    : std::clamp ((-downThresh - 8.0f) * 0.32f, 0.0f,  8.5f);
                if (lowVocalFocus) makeup *= 0.60f;

                return gainDeltaDb + makeup;
            };

            if (stereoLinked)
            {
                const float detPk = std::max (std::abs (bL[b]), std::abs (bR[b]));
                const float coeff = (detPk > bandEnv[b][0]) ? bandAtk[b] : bandRel[b];
                bandEnv[b][0] = coeff * bandEnv[b][0] + (1.0f - coeff) * detPk;
                bandEnv[b][1] = bandEnv[b][0];

                const float sq = 0.5f * (bL[b] * bL[b] + bR[b] * bR[b]);
                bandRmsSq[b][0] += bandRmsCoeff * (sq - bandRmsSq[b][0]);
                bandRmsSq[b][1]  = bandRmsSq[b][0];

                // Detector hibrido: 55% RMS + 45% Pico (no se deja enganar por transientes sueltos)
                const float detHybrid = 0.55f * std::sqrt (std::max (0.0f, bandRmsSq[b][0])) + 0.45f * bandEnv[b][0];

                const float gDb  = computeGainDb (detHybrid);
                const float gLin = AnalogDspFast::fastDbToGain (gDb);
                bL[b] *= gLin;
                bR[b] *= gLin;
                if (-gDb > maxBandGr) maxBandGr = -gDb;
            }
            else
            {
                const float detPkL = std::abs (bL[b]);
                const float detPkR = std::abs (bR[b]);
                const float cL = (detPkL > bandEnv[b][0]) ? bandAtk[b] : bandRel[b];
                const float cR = (detPkR > bandEnv[b][1]) ? bandAtk[b] : bandRel[b];
                bandEnv[b][0] = cL * bandEnv[b][0] + (1.0f - cL) * detPkL;
                bandEnv[b][1] = cR * bandEnv[b][1] + (1.0f - cR) * detPkR;

                bandRmsSq[b][0] += bandRmsCoeff * (bL[b] * bL[b] - bandRmsSq[b][0]);
                bandRmsSq[b][1] += bandRmsCoeff * (bR[b] * bR[b] - bandRmsSq[b][1]);

                const float detHybL = 0.55f * std::sqrt (std::max (0.0f, bandRmsSq[b][0])) + 0.45f * bandEnv[b][0];
                const float detHybR = 0.55f * std::sqrt (std::max (0.0f, bandRmsSq[b][1])) + 0.45f * bandEnv[b][1];

                const float gDbL = computeGainDb (detHybL);
                const float gDbR = computeGainDb (detHybR);
                bL[b] *= AnalogDspFast::fastDbToGain (gDbL);
                bR[b] *= AnalogDspFast::fastDbToGain (gDbR);
                const float gr = std::max (-gDbL, -gDbR);
                if (gr > maxBandGr) maxBandGr = gr;
            }
        }

        float compL = bL[0] - bL[1] + bL[2];
        float compR = bR[0] - bR[1] + bR[2];

        // Igualador dinamico RMS (mantiene el volumen resultante parejo o +0.4 dB vs entrada!)
        const float inEnergy   = 0.5f * (inL * inL + inR * inR);
        const float postEnergy = 0.5f * (compL * compL + compR * compR);
        preRmsSq  += agcRmsCoeff * (inEnergy   - preRmsSq);
        postRmsSq += agcRmsCoeff * (postEnergy - postRmsSq);

        const float preRms = std::sqrt (std::max (0.0f, preRmsSq));
        if (preRms > 0.0063f) // Solo ajusta con senal activa > -44 dBFS (nunca bombea silencios)
        {
            const float postRms  = std::sqrt (std::max (0.0f, postRmsSq));
            const float ratioDb  = AnalogDspFast::fastGainToDb ((preRms + 1.0e-6f) / (postRms + 1.0e-6f)) + 0.4f;
            const float wantTrim = std::clamp (ratioDb, -2.5f, 12.5f);
            autoTrimDb += agcSmCoeff * (wantTrim - autoTrimDb);
        }

        const float trimLin = AnalogDspFast::fastDbToGain (autoTrimDb);
        compL *= trimLin;
        compR *= trimLin;

        const float dryMix = 1.0f - wetMix;
        inL = inL * dryMix + compL * wetMix;
        inR = inR * dryMix + compR * wetMix;

        if (maxBandGr > frameMaxGr) frameMaxGr = maxBandGr;
    }

    inline void processParallelPunch (float& inL, float& inR, float amount) noexcept
    {
        if (amount <= 0.001f) return;
        const float det = std::max (std::abs (inL), std::abs (inR));
        const float c = (det > parEnv) ? parAtk : parRel;
        parEnv = c * parEnv + (1.0f - c) * det;

        const float db = AnalogDspFast::fastGainToDb (parEnv + 1.0e-6f);
        const float over = std::max (0.0f, db - (-24.0f));
        const float grDb = over * (1.0f - 1.0f / 10.0f);
        const float gLin = AnalogDspFast::fastDbToGain (-grDb + 5.5f);

        const float pL = AnalogDspFast::fastTanh (inL * gLin * 0.92f) / 0.92f;
        const float pR = AnalogDspFast::fastTanh (inR * gLin * 0.92f) / 0.92f;
        inL += (pL - inL) * amount;
        inR += (pR - inR) * amount;
    }

    void publishGr (float maxGr) noexcept { gainReductionDb.store (std::clamp (maxGr, 0.0f, 24.0f), std::memory_order_relaxed); }
    float getGainReductionDb() const { return gainReductionDb.load (std::memory_order_relaxed); }

private:
    inline void processModernVca (float& inL, float& inR, float wetMix, float& frameMaxGr) noexcept
    {
        float detL = scFilterOn ? scHpf.processSample (0, inL) : inL;
        float detR = scFilterOn ? scHpf.processSample (1, inR) : inR;

        constexpr float ratio = 4.0f;
        constexpr float kneeDb = 5.0f;
        const float makeupLin = AnalogDspFast::fastDbToGain (std::clamp ((-threshDb - 10.0f) * 0.34f, 0.0f, 9.5f));

        auto calcGr = [&] (int ch, float level) noexcept -> float
        {
            const auto c = static_cast<size_t> (ch & 1);
            const float coeff = (level > vcaEnv[c]) ? vcaAtk : vcaRel;
            vcaEnv[c] = coeff * vcaEnv[c] + (1.0f - coeff) * level;

            const float db = AnalogDspFast::fastGainToDb (vcaEnv[c] + 1.0e-6f);
            const float diff = db - threshDb;
            float over = 0.0f;
            if (2.0f * diff >= -kneeDb)
            {
                if (2.0f * std::abs (diff) <= kneeDb)
                    over = (diff + kneeDb * 0.5f) * (diff + kneeDb * 0.5f) / (2.0f * kneeDb);
                else
                    over = diff;
            }
            return over * (1.0f - 1.0f / ratio);
        };

        float grL = 0.0f, grR = 0.0f;
        if (stereoLinked)
        {
            const float det = std::max (std::abs (detL), std::abs (detR));
            grL = grR = calcGr (0, det);
            vcaEnv[1] = vcaEnv[0];
        }
        else
        {
            grL = calcGr (0, std::abs (detL));
            grR = calcGr (1, std::abs (detR));
        }

        const float compL = inL * AnalogDspFast::fastDbToGain (-grL) * makeupLin;
        const float compR = inR * AnalogDspFast::fastDbToGain (-grR) * makeupLin;

        const float dryMix = 1.0f - wetMix;
        inL = inL * dryMix + compL * wetMix;
        inR = inR * dryMix + compR * wetMix;

        const float m = std::max (grL, grR);
        if (m > frameMaxGr) frameMaxGr = m;
    }

    double sr = 44100.0;
    int model = 0;
    float threshDb = -16.0f;
    bool scFilterOn = false, stereoLinked = true;

    LR2ThreeBandStereo xover;
    StereoBiquad scHpf;
    std::array<float, 3> bandAtk {}, bandRel {};
    std::array<std::array<float, 2>, 3> bandEnv {};
    std::array<std::array<float, 2>, 3> bandRmsSq {};
    float bandRmsCoeff = 0.001f, agcRmsCoeff = 0.0002f, agcSmCoeff = 0.0001f;
    float preRmsSq = 0.0f, postRmsSq = 0.0f, autoTrimDb = 0.0f;

    float vcaAtk = 0.98f, vcaRel = 0.999f;
    std::array<float, 2> vcaEnv { 0.0f, 0.0f };
    float parAtk = 0.95f, parRel = 0.998f, parEnv = 0.0f;
    std::atomic<float> gainReductionDb { 0.0f };
};

//==============================================================================
// ModernConsoleChain (Arquitectura 2x Inteligente — Ultra bajo CPU)
//==============================================================================
class ModernConsoleChain
{
public:
    ModernConsoleChain()
        : oversampling (2, 1, juce::dsp::Oversampling<float>::filterHalfBandPolyphaseIIR, true)
    {}

    void prepare (double baseSampleRate, int maxBlockSize)
    {
        oversampling.initProcessing (static_cast<size_t> (maxBlockSize));
        const double osRate = baseSampleRate * 2.0;

        bypassLatencySamples = std::max (0, static_cast<int> (oversampling.getLatencyInSamples()));
        bypassDelayL.assign (static_cast<size_t> (bypassLatencySamples + 1), 0.0f);
        bypassDelayR.assign (static_cast<size_t> (bypassLatencySamples + 1), 0.0f);
        bypassWritePos = 0;

        ep1Lin1x.prepare (baseSampleRate);
        eqLin1x.prepare  (baseSampleRate);
        dyn1x.prepare    (baseSampleRate);

        ep1Sat2x.prepare (osRate);
        ep1Sat1x.prepare (baseSampleRate);
        air2x.prepare    (osRate);
        air1x.prepare    (baseSampleRate);

        hqInitialized = false;
        wasBypassedHq = false;
        reset();
    }

    void reset()
    {
        oversampling.reset();
        std::fill (bypassDelayL.begin(), bypassDelayL.end(), 0.0f);
        std::fill (bypassDelayR.begin(), bypassDelayR.end(), 0.0f);
        bypassWritePos = 0;
        ep1Lin1x.reset();
        eqLin1x.reset();
        dyn1x.reset();
        ep1Sat2x.reset(); ep1Sat1x.reset();
        air2x.reset();    air1x.reset();
        activeGrDb.store (0.0f);
    }

    int getOversampledLatencySamples() const
    {
        return static_cast<int> (oversampling.getLatencyInSamples());
    }

    float getMainCompGrDb() const { return activeGrDb.load (std::memory_order_relaxed); }

    void updatePreamp (int circuit, float glueDrive)
    {
        ep1Lin1x.configure (circuit, glueDrive);
    }

    void updateEq (int eqModel, float hpfHz,
                   int lowFreqIdx, float lowDb,
                   int midFreqIdx, float midDb,
                   int highFreqIdx, float highDb,
                   float airAmt)
    {
        eqLin1x.updateParameters (eqModel, hpfHz, lowFreqIdx, lowDb, midFreqIdx, midDb, highFreqIdx, highDb);
        currentAirAmt = std::clamp (airAmt, 0.0f, 1.0f);
    }

    void configureComps (int compType, float thresholdDb, bool useScFilter, bool linkStereo)
    {
        dyn1x.configure (compType, thresholdDb, useScFilter, linkStereo);
    }

    struct ChainSettings
    {
        bool hqOversampling = true;
        int routingOrder = 0;
        bool eqOn = true;
        bool compOn = true;
        float compMix = 1.0f;
        bool parallelOn = false;
        float parallelAmount = 0.35f;
        int preampCircuit = 0;
        float glueDrive = 0.25f;
    };

    void processBlock (juce::AudioBuffer<float>& buffer, const ChainSettings& s)
    {
        if (buffer.getNumChannels() < 2 || buffer.getNumSamples() <= 0) return;

        if (! hqInitialized)
        {
            lastHqActive = s.hqOversampling;
            hqInitialized = true;
        }
        else if (s.hqOversampling != lastHqActive)
        {
            oversampling.reset();
            ep1Sat2x.reset(); ep1Sat1x.reset();
            air2x.reset();    air1x.reset();
            lastHqActive = s.hqOversampling;
        }

        const bool preampActive   = (s.glueDrive > 0.003f);
        const bool airActive      = s.eqOn && (currentAirAmt > 0.002f);
        const bool parallelActive = s.parallelOn && (s.parallelAmount > 0.001f);
        const bool compBeforeEq   = (s.routingOrder == 1);

        auto runEqLinear1x = [&] ()
        {
            if (! s.eqOn) return;
            auto* ptrL = buffer.getWritePointer (0);
            auto* ptrR = buffer.getWritePointer (1);
            const int n = buffer.getNumSamples();
            for (int i = 0; i < n; ++i)
            {
                eqLin1x.processSample (0, ptrL[i]);
                eqLin1x.processSample (1, ptrR[i]);
            }
        };

        auto runEp1Linear1x = [&] ()
        {
            if (! preampActive) return;
            auto* ptrL = buffer.getWritePointer (0);
            auto* ptrR = buffer.getWritePointer (1);
            const int n = buffer.getNumSamples();
            for (int i = 0; i < n; ++i)
            {
                ptrL[i] = ep1Lin1x.processSample (0, ptrL[i]);
                ptrR[i] = ep1Lin1x.processSample (1, ptrR[i]);
            }
        };

        auto runDynamics1x = [&] ()
        {
            if (! (s.compOn || parallelActive))
            {
                activeGrDb.store (0.0f, std::memory_order_relaxed);
                return;
            }
            auto* ptrL = buffer.getWritePointer (0);
            auto* ptrR = buffer.getWritePointer (1);
            const int n = buffer.getNumSamples();
            float maxGr = 0.0f;
            for (int i = 0; i < n; ++i)
            {
                float L = ptrL[i];
                float R = ptrR[i];
                if (s.compOn)       dyn1x.processStereoSample (L, R, s.compMix, maxGr);
                if (parallelActive) dyn1x.processParallelPunch (L, R, s.parallelAmount);
                ptrL[i] = L;
                ptrR[i] = R;
            }
            dyn1x.publishGr (maxGr);
            activeGrDb.store (maxGr, std::memory_order_relaxed);
        };

        auto runNonlinearStage = [&] ()
        {
            if (! (preampActive || airActive))
            {
                if (s.hqOversampling && bypassLatencySamples > 0)
                {
                    if (! wasBypassedHq)
                    {
                        std::fill (bypassDelayL.begin(), bypassDelayL.end(), 0.0f);
                        std::fill (bypassDelayR.begin(), bypassDelayR.end(), 0.0f);
                        bypassWritePos = 0;
                        wasBypassedHq = true;
                    }
                    auto* L = buffer.getWritePointer (0);
                    auto* R = buffer.getWritePointer (1);
                    const int n = buffer.getNumSamples();
                    const size_t len = bypassDelayL.size();
                    for (int i = 0; i < n; ++i)
                    {
                        const size_t readPos = (bypassWritePos + len - static_cast<size_t> (bypassLatencySamples)) % len;
                        bypassDelayL[bypassWritePos] = L[i];
                        bypassDelayR[bypassWritePos] = R[i];
                        L[i] = bypassDelayL[readPos];
                        R[i] = bypassDelayR[readPos];
                        bypassWritePos = (bypassWritePos + 1) % len;
                    }
                }
                return;
            }

            if (s.hqOversampling)
            {
                if (wasBypassedHq)
                {
                    oversampling.reset();
                    wasBypassedHq = false;
                }
                juce::dsp::AudioBlock<float> block (buffer);
                auto upBlock = oversampling.processSamplesUp (block);
                auto* uL = upBlock.getChannelPointer (0);
                auto* uR = upBlock.getChannelPointer (1);
                const size_t upN = upBlock.getNumSamples();
                for (size_t i = 0; i < upN; ++i)
                {
                    float L = uL[i], R = uR[i];
                    if (preampActive)
                    {
                        L = ep1Sat2x.processSample (0, L, s.preampCircuit, s.glueDrive);
                        R = ep1Sat2x.processSample (1, R, s.preampCircuit, s.glueDrive);
                    }
                    if (airActive)
                    {
                        L = air2x.processSample (0, L, currentAirAmt);
                        R = air2x.processSample (1, R, currentAirAmt);
                    }
                    uL[i] = L; uR[i] = R;
                }
                oversampling.processSamplesDown (block);
            }
            else
            {
                auto* L = buffer.getWritePointer (0);
                auto* R = buffer.getWritePointer (1);
                const int n = buffer.getNumSamples();
                for (int i = 0; i < n; ++i)
                {
                    if (preampActive)
                    {
                        L[i] = ep1Sat1x.processSample (0, L[i], s.preampCircuit, s.glueDrive);
                        R[i] = ep1Sat1x.processSample (1, R[i], s.preampCircuit, s.glueDrive);
                    }
                    if (airActive)
                    {
                        L[i] = air1x.processSample (0, L[i], currentAirAmt);
                        R[i] = air1x.processSample (1, R[i], currentAirAmt);
                    }
                }
            }
        };

        if (compBeforeEq)
        {
            runEp1Linear1x();
            runDynamics1x();
            runEqLinear1x();
            runNonlinearStage();
        }
        else
        {
            runEp1Linear1x();
            runEqLinear1x();
            runNonlinearStage();
            runDynamics1x();
        }
    }

private:
    juce::dsp::Oversampling<float> oversampling;
    std::vector<float> bypassDelayL, bypassDelayR;
    int bypassLatencySamples = 0;
    size_t bypassWritePos = 0;
    bool wasBypassedHq = false;

    EP1LinearStage ep1Lin1x;
    ModernSurgicalEQ eqLin1x;
    ModernDynamicsStage dyn1x;

    EP1NonlinearStage ep1Sat2x, ep1Sat1x;
    FreshAirExciterStage air2x, air1x;

    float currentAirAmt = 0.0f;
    bool hqInitialized = false;
    bool lastHqActive = true;
    std::atomic<float> activeGrDb { 0.0f };
};
