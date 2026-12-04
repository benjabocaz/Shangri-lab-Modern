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
// Filtro Biquad Estereo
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

    void setBypass() { b0 = 1.0f; b1 = b2 = a1 = a2 = 0.0f; }

    void setHighPass (float freq, float q = 0.7071f)
    {
        freq = std::clamp (freq, 18.0f, static_cast<float> (sr * 0.45));
        const float w0 = juce::MathConstants<float>::twoPi * freq / static_cast<float> (sr);
        const float cosw = std::cos (w0);
        const float alpha = std::sin (w0) / (2.0f * q);
        setNormalized ((1.0f + cosw) * 0.5f, -(1.0f + cosw), (1.0f + cosw) * 0.5f,
                       1.0f + alpha, -2.0f * cosw, 1.0f - alpha);
    }

    void setLowPass (float freq, float q = 0.7071f)
    {
        freq = std::clamp (freq, 40.0f, static_cast<float> (sr * 0.45));
        const float w0 = juce::MathConstants<float>::twoPi * freq / static_cast<float> (sr);
        const float cosw = std::cos (w0);
        const float alpha = std::sin (w0) / (2.0f * q);
        setNormalized ((1.0f - cosw) * 0.5f, 1.0f - cosw, (1.0f - cosw) * 0.5f,
                       1.0f + alpha, -2.0f * cosw, 1.0f - alpha);
    }

    void setPeak (float freq, float gainDb, float q = 1.0f)
    {
        if (std::abs (gainDb) < 0.01f) { setBypass(); return; }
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
        const auto c = static_cast<size_t> (ch & 1);
        const float y = b0 * x + z1[c];
        z1[c] = b1 * x - a1 * y + z2[c];
        z2[c] = b2 * x - a2 * y;
        return y;
    }

    void processBuffer (juce::AudioBuffer<float>& buffer) noexcept
    {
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

        // 2 etapas LP de 1er orden en cascada
        const float l1 = lpB0 * (x + lp1X[c]) - a1 * lp1Y[c];
        lp1X[c] = x; lp1Y[c] = l1;
        const float l2 = lpB0 * (l1 + lp2X[c]) - a1 * lp2Y[c];
        lp2X[c] = l1; lp2Y[c] = l2;
        lowOut = l2;

        // 2 etapas HP de 1er orden en cascada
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

        // All-pass de 1er orden en la banda grave para alinear fase con (mid - high)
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
// Filtro TPT State Variable Filter (Zero-Delay Feedback — ultra limpio)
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
// EP-1 GLUE & PREAMP (Truco Maestro EP-1 a 0ms + Low Recover + Circuitos Hi-Fi)
// 0: EP-1 Glue + Low Rec | 1: EP-1 Pure (0ms) | 2: Modern Solid-State | 3: Hi-Fi Tube
//==============================================================================
class EP1GluePreampStage
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 176400.0;
        const float fs = static_cast<float> (sr);

        // Curva Maestro EP-1 (cabezal de cinta + preamp valvular a 0 ms)
        ep1Hpf.prepare (sr);        ep1Hpf.setHighPass (72.0f, 0.65f);
        ep1LowDip.prepare (sr);     ep1LowDip.setLowShelf (190.0f, -2.6f);
        ep1MidFocus.prepare (sr);   ep1MidFocus.setPeak (1350.0f, 2.3f, 0.85f);
        ep1PresFocus.prepare (sr);  ep1PresFocus.setPeak (3600.0f, 1.4f, 1.15f);
        ep1TapeRoll.prepare (sr);   ep1TapeRoll.setLowPass (13800.0f, 0.68f);

        // Compensacion automatica de graves/medios-graves (Low Recover)
        ep1LowRecover.prepare (sr); ep1LowRecover.setLowShelf (165.0f, 2.8f);

        // All-pass de fase del cabezal EP-1 (~950 Hz)
        const float t = std::tan (juce::MathConstants<float>::pi * 950.0f / fs);
        ep1ApCoeff = (t - 1.0f) / (t + 1.0f);

        dcCoeff = std::exp (-juce::MathConstants<float>::twoPi * 5.0f / fs);
        reset();
    }

    void reset()
    {
        ep1Hpf.reset(); ep1LowDip.reset(); ep1MidFocus.reset();
        ep1PresFocus.reset(); ep1TapeRoll.reset(); ep1LowRecover.reset();
        apZ1.fill (0.0f);
        dcIn.fill (0.0f);
        dcOut.fill (0.0f);
    }

    inline float processSample (int ch, float x, int circuit, float glueAmount) noexcept
    {
        const auto c = static_cast<size_t> (ch & 1);
        const float g = std::clamp (glueAmount, 0.0f, 1.0f);
        if (g <= 0.002f) return x;

        float y = x;

        if (circuit == 0 || circuit == 1) // EP-1 GLUE (+ Low Rec o Pure 0ms)
        {
            // Paso por circuito EP-1 (curva + micro-fase + calidez de valvula limpia)
            float ep = ep1Hpf.processSample (ch, x);
            ep = ep1LowDip.processSample (ch, ep);
            ep = ep1MidFocus.processSample (ch, ep);
            ep = ep1PresFocus.processSample (ch, ep);
            ep = ep1TapeRoll.processSample (ch, ep);

            const float apOut = ep1ApCoeff * ep + apZ1[c];
            apZ1[c] = ep - ep1ApCoeff * apOut;
            ep = apOut;

            // Micro-compresion/saturacion suave de cabezal sin ensuciar
            const float pre = 1.0f + g * 0.42f;
            const float bias = 0.018f * g;
            ep = (AnalogDspFast::fastTanh (ep * pre + bias) - AnalogDspFast::fastTanh (bias)) / (1.0f + g * 0.38f);

            if (circuit == 0)
                ep = ep1LowRecover.processSample (ch, ep);

            // Mezcla proporcional con la perilla GLUE (0..100%)
            y = x * (1.0f - g) + ep * g;
        }
        else if (circuit == 2) // Modern Solid-State (buffer discreto limpio + punch)
        {
            const float pre = 1.0f + g * 0.55f;
            const float xIn = x * pre;
            const float shaped = xIn / std::sqrt (1.0f + 0.22f * xIn * xIn);
            y = shaped / (1.0f + g * 0.50f);
        }
        else // 3: Hi-Fi Tube (brillo armonico par sedoso)
        {
            const float pre = 1.0f + g * 0.72f;
            const float bias = 0.032f * g;
            const float xIn = x * pre + bias;
            const float shaped = (xIn >= 0.0f)
                ? (AnalogDspFast::fastTanh (xIn * 1.04f) * (1.0f / 1.04f))
                : ((2.0f / juce::MathConstants<float>::pi) * AnalogDspFast::fastAtan (xIn * 0.94f) * 1.04f);
            y = (shaped - AnalogDspFast::fastTanh (bias * 1.04f) * (1.0f / 1.04f)) / (1.0f + g * 0.68f);
        }

        const float dc = y - dcIn[c] + dcCoeff * dcOut[c];
        dcIn[c] = y;
        dcOut[c] = dc;
        return dc;
    }

private:
    double sr = 176400.0;
    float ep1ApCoeff = 0.0f;
    float dcCoeff = 0.9998f;
    StereoBiquad ep1Hpf, ep1LowDip, ep1MidFocus, ep1PresFocus, ep1TapeRoll, ep1LowRecover;
    std::array<float, 2> apZ1 { 0.0f, 0.0f };
    std::array<float, 2> dcIn { 0.0f, 0.0f };
    std::array<float, 2> dcOut { 0.0f, 0.0f };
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
// Modelado de Monitores Modernos (Barefoot/Genelec Main, NS-10, Modern PA)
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
        if (model == 0) // Hi-Fi Reference Main (Genelec / Barefoot style)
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
        else if (model == 1) // NS-10 Nearfield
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
        else // Club / Studio Sub-Monitor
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
// ModernSurgicalEQ (4 EQs Ultra Limpios + 5ta Perilla AIR estilo Fresh Air)
// Cero saturacion oculta en las bandas EQ + proteccion anti-sibilancias en AIR
//==============================================================================
class ModernSurgicalEQ
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        hpf.prepare (sr);
        low.prepare (sr);
        mid.prepare (sr);
        high.prepare (sr);

        // Fresh Air (Mid Air ~3.5 kHz + High Air ~12 kHz) + De-esser dinamico en 6.5 kHz+
        midAirBp.prepare (sr);    midAirBp.setPeak (3600.0f, 6.0f, 0.85f);
        midAirHp.prepare (sr);    midAirHp.setHighPass (2200.0f, 0.7071f);
        midAirLp.prepare (sr);    midAirLp.setLowPass  (6200.0f, 0.7071f);
        highAirHp.prepare (sr);   highAirHp.setHighPass (9200.0f, 0.7071f);
        sibGuardHp.prepare (sr);  sibGuardHp.setHighPass (6400.0f, 0.7071f);

        sibAtkCoeff = 1.0f - std::exp (-1.0f / (0.0012f * fs));
        sibRelCoeff = 1.0f - std::exp (-1.0f / (0.0320f * fs));
        refAtkCoeff = 1.0f - std::exp (-1.0f / (0.0040f * fs));
        refRelCoeff = 1.0f - std::exp (-1.0f / (0.0550f * fs));

        reset();
    }

    void reset()
    {
        hpf.reset(); low.reset(); mid.reset(); high.reset();
        midAirBp.reset(); midAirHp.reset(); midAirLp.reset();
        highAirHp.reset(); sibGuardHp.reset();
        sibEnv.fill (0.0f);
        refEnv.fill (0.0f);
    }

    // eqModel: 0 = Modern Surgical (Pro), 1 = Modern Mastering, 2 = Pop Air EQ, 3 = SSL Clean
    void updateParameters (int eqModel, float hpfHz,
                           int lowFreqIdx, float lowDb,
                           int midFreqIdx, float midDb,
                           int highFreqIdx, float highDb,
                           float airAmt)
    {
        static constexpr std::array<float, 3> lowFreqs  { 60.0f, 110.0f, 220.0f };
        static constexpr std::array<float, 4> midFreqs  { 700.0f, 1600.0f, 3200.0f, 4800.0f };
        static constexpr std::array<float, 3> highFreqs { 10000.0f, 12000.0f, 16000.0f };

        const float fLow  = lowFreqs[static_cast<size_t> (std::clamp (lowFreqIdx, 0, 2))];
        const float fMid  = midFreqs[static_cast<size_t> (std::clamp (midFreqIdx, 0, 3))];
        const float fHigh = highFreqs[static_cast<size_t> (std::clamp (highFreqIdx, 0, 2))];

        const int model = std::clamp (eqModel, 0, 3);
        airAmount = std::clamp (airAmt, 0.0f, 1.0f);

        if (hpfHz > 22.0f)
            hpf.setHighPass (hpfHz, (model == 0 || model == 3) ? 0.78f : 0.7071f, (model == 0 || model == 3));
        else
            hpf.setBypass();

        if (model == 0) // Modern Surgical (Pro-Q clean)
        {
            low.setLowShelf  (fLow,  lowDb,  0.7071f);
            mid.setBell      (fMid,  midDb,  1.45f);
            high.setHighShelf(fHigh, highDb, 0.7071f);
        }
        else if (model == 1) // Modern Mastering (curvas amplias y sedosas)
        {
            low.setLowShelf  (fLow,  lowDb,  0.55f);
            mid.setBell      (fMid,  midDb,  0.65f);
            high.setHighShelf(fHigh, highDb, 0.58f);
        }
        else if (model == 2) // Pop Air EQ (foco vocal y brillo abierto)
        {
            low.setLowShelf  (fLow,  lowDb,  0.68f);
            mid.setBell      (fMid,  midDb,  0.95f);
            high.setHighShelf(fHigh * 0.92f, highDb * 1.08f, 0.62f);
        }
        else // 3: SSL Clean
        {
            low.setLowShelf  (fLow,  lowDb,  0.92f);
            mid.setBell      (fMid,  midDb,  1.85f);
            high.setHighShelf(fHigh, highDb, 0.90f);
        }
    }

    inline void processSample (int ch, float& x) noexcept
    {
        const auto c = static_cast<size_t> (ch & 1);

        x = hpf.processSample  (ch, x);
        x = low.processSample  (ch, x);
        x = mid.processSample  (ch, x);
        x = high.processSample (ch, x);

        if (airAmount > 0.002f)
        {
            const float absX = std::abs (x);
            refEnv[c] += ((absX > refEnv[c]) ? refAtkCoeff : refRelCoeff) * (absX - refEnv[c]);

            // Banda Mid Air (2.2 - 6.2 kHz) + High Air (9.2 kHz+) con micro-excitacion suave
            float midAir  = midAirLp.processSample (ch, midAirHp.processSample (ch, x));
            float highAir = highAirHp.processSample (ch, x);

            // Micro-excitacion par/impar ultra limpia (estilo Fresh Air)
            midAir  = AnalogDspFast::fastTanh (midAir * 1.45f) * 0.72f;
            highAir = AnalogDspFast::fastTanh (highAir * 1.60f) * 0.68f;

            // Proteccion dinamica anti-sibilancias sobre el aire anadido
            const float sibSig = std::abs (sibGuardHp.processSample (ch, x));
            sibEnv[c] += ((sibSig > sibEnv[c]) ? sibAtkCoeff : sibRelCoeff) * (sibSig - sibEnv[c]);
            const float sibOver = std::max (0.0f, sibEnv[c] - (0.018f + refEnv[c] * 0.20f));
            const float sibDuck = 1.0f / (1.0f + sibOver * 14.0f);

            const float midAdd  = midAir  * (airAmount * 0.34f) * (0.65f + 0.35f * sibDuck);
            const float highAdd = highAir * (airAmount * 0.62f) * sibDuck;
            x += midAdd + highAdd;
        }
    }

private:
    double sr = 44100.0;
    float airAmount = 0.0f;
    float sibAtkCoeff = 0.02f, sibRelCoeff = 0.001f;
    float refAtkCoeff = 0.006f, refRelCoeff = 0.0004f;
    TptSvfStereo hpf, low, mid, high;
    StereoBiquad midAirBp, midAirHp, midAirLp, highAirHp, sibGuardHp;
    std::array<float, 2> sibEnv { 0.0f, 0.0f };
    std::array<float, 2> refEnv { 0.0f, 0.0f };
};

//==============================================================================
// ModernDynamicsStage (Corre a 1x para ultra bajo CPU!)
// 0: OTT (3-Band Up/Down) | 1: Multipressor (3-Band Clean) | 2: Modern VCA (SSL Bus)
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

        // Constantes de tiempo por banda (Low mas lento, High mas rapido)
        static constexpr std::array<float, 3> atkMs { 14.0f, 7.5f, 3.2f };
        static constexpr std::array<float, 3> relMs { 155.0f, 95.0f, 58.0f };
        for (size_t b = 0; b < 3; ++b)
        {
            bandAtk[b] = std::exp (-1.0f / (0.001f * atkMs[b] * fs));
            bandRel[b] = std::exp (-1.0f / (0.001f * relMs[b] * fs));
        }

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
            bandEnv[b].fill (0.0f);
        vcaEnv.fill (0.0f);
        parEnv = 0.0f;
        gainReductionDb.store (0.0f);
    }

    void configure (int compType, float thresholdDb, bool useScFilter, bool linkStereo)
    {
        model = std::clamp (compType, 0, 2);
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

        // Split 3 bandas Linkwitz-Riley (suma 100% plana: low - mid + high)
        float lowL = 0.0f, midL = 0.0f, hiL = 0.0f;
        float lowR = 0.0f, midR = 0.0f, hiR = 0.0f;
        xover.processSample (0, inL, lowL, midL, hiL);
        xover.processSample (1, inR, lowR, midR, hiR);

        std::array<float, 3> bL { lowL, midL, hiL };
        std::array<float, 3> bR { lowR, midR, hiR };

        // Umbrales relativos por banda (calibrados a espectro musical moderno)
        static constexpr std::array<float, 3> bandTrimDb { 0.0f, -1.5f, -3.5f };
        const bool isOtt = (model == 0);

        float maxBandGr = 0.0f;

        for (size_t b = 0; b < 3; ++b)
        {
            const float downThresh = threshDb + bandTrimDb[b];
            const float upThresh   = downThresh - 16.0f; // banda de upward compression en OTT

            auto computeGainDb = [&] (float level) noexcept -> float
            {
                const float db = AnalogDspFast::fastGainToDb (level + 1.0e-6f);
                float gainDeltaDb = 0.0f;

                // Compresion hacia abajo (Downward)
                if (db > downThresh)
                {
                    const float over = db - downThresh;
                    const float downRatio = isOtt ? 6.5f : 3.2f;
                    gainDeltaDb -= over * (1.0f - 1.0f / downRatio);
                }

                // Compresion hacia arriba (Upward — solo en OTT, con puerta suave para no subir ruido)
                if (isOtt && db < upThresh && db > -56.0f)
                {
                    const float under = upThresh - db;
                    const float noiseGate = std::clamp ((db + 56.0f) / 10.0f, 0.0f, 1.0f);
                    const float upBoost = std::min (under * 0.42f, 9.5f) * noiseGate;
                    gainDeltaDb += upBoost;
                }

                // Makeup suave por banda
                const float makeup = isOtt
                    ? std::clamp ((-downThresh - 12.0f) * 0.16f, 0.0f, 4.5f)
                    : std::clamp ((-downThresh - 10.0f) * 0.22f, 0.0f, 5.5f);
                return gainDeltaDb + makeup;
            };

            if (stereoLinked)
            {
                const float det = std::max (std::abs (bL[b]), std::abs (bR[b]));
                const float coeff = (det > bandEnv[b][0]) ? bandAtk[b] : bandRel[b];
                bandEnv[b][0] = coeff * bandEnv[b][0] + (1.0f - coeff) * det;
                bandEnv[b][1] = bandEnv[b][0];

                const float gDb = computeGainDb (bandEnv[b][0]);
                const float gLin = AnalogDspFast::fastDbToGain (gDb);
                bL[b] *= gLin;
                bR[b] *= gLin;
                if (-gDb > maxBandGr) maxBandGr = -gDb;
            }
            else
            {
                const float detL = std::abs (bL[b]);
                const float detR = std::abs (bR[b]);
                bandEnv[b][0] = ((detL > bandEnv[b][0]) ? bandAtk[b] : bandRel[b]) * bandEnv[b][0]
                              + (1.0f - ((detL > bandEnv[b][0]) ? bandAtk[b] : bandRel[b])) * detL;
                bandEnv[b][1] = ((detR > bandEnv[b][1]) ? bandAtk[b] : bandRel[b]) * bandEnv[b][1]
                              + (1.0f - ((detR > bandEnv[b][1]) ? bandAtk[b] : bandRel[b])) * detR;

                const float gDbL = computeGainDb (bandEnv[b][0]);
                const float gDbR = computeGainDb (bandEnv[b][1]);
                bL[b] *= AnalogDspFast::fastDbToGain (gDbL);
                bR[b] *= AnalogDspFast::fastDbToGain (gDbR);
                const float gr = std::max (-gDbL, -gDbR);
                if (gr > maxBandGr) maxBandGr = gr;
            }
        }

        // Recombinacion plana LR2: low - mid + high
        const float compL = bL[0] - bL[1] + bL[2];
        const float compR = bR[0] - bR[1] + bR[2];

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
        constexpr float kneeDb = 4.0f;
        const float makeupLin = AnalogDspFast::fastDbToGain (std::clamp ((-threshDb - 10.0f) * 0.30f, 0.0f, 8.5f));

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
    float vcaAtk = 0.98f, vcaRel = 0.999f;
    std::array<float, 2> vcaEnv { 0.0f, 0.0f };
    float parAtk = 0.95f, parRel = 0.998f, parEnv = 0.0f;
    std::atomic<float> gainReductionDb { 0.0f };
};

//==============================================================================
// ModernConsoleChain: Preamp 4x HQ (solo cuando GLUE > 0) + EQ & OTT/Multi a 1x
//==============================================================================
class ModernConsoleChain
{
public:
    ModernConsoleChain()
        : oversampling (2, 2, juce::dsp::Oversampling<float>::filterHalfBandPolyphaseIIR, true)
    {}

    void prepare (double baseSampleRate, int maxBlockSize)
    {
        oversampling.initProcessing (static_cast<size_t> (maxBlockSize));
        const double osRate = baseSampleRate * 4.0;

        bypassLatencySamples = std::max (0, static_cast<int> (oversampling.getLatencyInSamples()));
        bypassDelayL.assign (static_cast<size_t> (bypassLatencySamples + 1), 0.0f);
        bypassDelayR.assign (static_cast<size_t> (bypassLatencySamples + 1), 0.0f);
        bypassWritePos = 0;

        preamp4x.prepare (osRate);
        preamp1x.prepare (baseSampleRate);

        eq1x.prepare (baseSampleRate);
        dyn1x.prepare (baseSampleRate);

        hqInitialized = false;
        wasBypassedPreampHq = false;
        reset();
    }

    void reset()
    {
        oversampling.reset();
        std::fill (bypassDelayL.begin(), bypassDelayL.end(), 0.0f);
        std::fill (bypassDelayR.begin(), bypassDelayR.end(), 0.0f);
        bypassWritePos = 0;
        preamp4x.reset();
        preamp1x.reset();
        eq1x.reset();
        dyn1x.reset();
        activeGrDb.store (0.0f);
    }

    int getOversampledLatencySamples() const
    {
        return static_cast<int> (oversampling.getLatencyInSamples());
    }

    float getMainCompGrDb() const { return activeGrDb.load (std::memory_order_relaxed); }

    void updateEq (int eqModel, float hpfHz,
                   int lowFreqIdx, float lowDb,
                   int midFreqIdx, float midDb,
                   int highFreqIdx, float highDb,
                   float airAmt)
    {
        eq1x.updateParameters (eqModel, hpfHz, lowFreqIdx, lowDb, midFreqIdx, midDb, highFreqIdx, highDb, airAmt);
    }

    void configureComps (int compType, float thresholdDb, bool useScFilter, bool linkStereo)
    {
        dyn1x.configure (compType, thresholdDb, useScFilter, linkStereo);
    }

    struct ChainSettings
    {
        bool hqOversampling = true;
        int routingOrder = 0; // 0: EQ -> Comp, 1: Comp -> EQ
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
            preamp4x.reset();
            preamp1x.reset();
            lastHqActive = s.hqOversampling;
        }

        const bool preampActive = (s.glueDrive > 0.003f);

        // 1. Etapa EP-1 Glue & Preamp (4x HQ solo si esta activo; si no, delay exacto de latencia)
        if (preampActive)
        {
            if (s.hqOversampling)
            {
                if (wasBypassedPreampHq)
                {
                    oversampling.reset();
                    wasBypassedPreampHq = false;
                }
                juce::dsp::AudioBlock<float> block (buffer);
                auto upBlock = oversampling.processSamplesUp (block);
                auto* uL = upBlock.getChannelPointer (0);
                auto* uR = upBlock.getChannelPointer (1);
                const size_t upN = upBlock.getNumSamples();
                for (size_t i = 0; i < upN; ++i)
                {
                    uL[i] = preamp4x.processSample (0, uL[i], s.preampCircuit, s.glueDrive);
                    uR[i] = preamp4x.processSample (1, uR[i], s.preampCircuit, s.glueDrive);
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
                    L[i] = preamp1x.processSample (0, L[i], s.preampCircuit, s.glueDrive);
                    R[i] = preamp1x.processSample (1, R[i], s.preampCircuit, s.glueDrive);
                }
            }
        }
        else if (s.hqOversampling && bypassLatencySamples > 0)
        {
            if (! wasBypassedPreampHq)
            {
                std::fill (bypassDelayL.begin(), bypassDelayL.end(), 0.0f);
                std::fill (bypassDelayR.begin(), bypassDelayR.end(), 0.0f);
                bypassWritePos = 0;
                wasBypassedPreampHq = true;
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

        // 2. EQ Quirurgico + Fresh Air + OTT/Multipressor/VCA a 1x (ultra eficiente en CPU)
        const bool parallelActive = s.parallelOn && (s.parallelAmount > 0.001f);
        if (! (s.eqOn || s.compOn || parallelActive))
        {
            activeGrDb.store (0.0f, std::memory_order_relaxed);
            return;
        }

        const bool compBeforeEq = (s.routingOrder == 1);
        auto* ptrL = buffer.getWritePointer (0);
        auto* ptrR = buffer.getWritePointer (1);
        const int numSamples = buffer.getNumSamples();
        float maxGr = 0.0f;

        for (int i = 0; i < numSamples; ++i)
        {
            float L = ptrL[i];
            float R = ptrR[i];

            if (compBeforeEq)
            {
                if (s.compOn) dyn1x.processStereoSample (L, R, s.compMix, maxGr);
                if (s.eqOn)   { eq1x.processSample (0, L); eq1x.processSample (1, R); }
            }
            else
            {
                if (s.eqOn)   { eq1x.processSample (0, L); eq1x.processSample (1, R); }
                if (s.compOn) dyn1x.processStereoSample (L, R, s.compMix, maxGr);
            }

            if (parallelActive)
                dyn1x.processParallelPunch (L, R, s.parallelAmount);

            ptrL[i] = L;
            ptrR[i] = R;
        }

        dyn1x.publishGr (maxGr);
        activeGrDb.store (maxGr, std::memory_order_relaxed);
    }

private:
    juce::dsp::Oversampling<float> oversampling;
    std::vector<float> bypassDelayL, bypassDelayR;
    int bypassLatencySamples = 0;
    size_t bypassWritePos = 0;
    bool wasBypassedPreampHq = false;

    EP1GluePreampStage preamp4x, preamp1x;
    ModernSurgicalEQ eq1x;
    ModernDynamicsStage dyn1x;

    bool hqInitialized = false;
    bool lastHqActive = true;
    std::atomic<float> activeGrDb { 0.0f };
};
