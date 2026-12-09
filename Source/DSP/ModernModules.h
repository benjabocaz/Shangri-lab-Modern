#pragma once
#include <juce_dsp/juce_dsp.h>
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <atomic>

#if defined(__ARM_NEON) || defined(__aarch64__)
 #include <arm_neon.h>
 #define SHANGRIMODERN_USE_NEON 1
#elif defined(__SSE__) || defined(_M_X64)
 #include <xmmintrin.h>
 #define SHANGRIMODERN_USE_SSE 1
#endif

//==============================================================================
// Vector SIMD Portable de 4 floats (Apple Silicon NEON / x86 SSE / Fallback)
// Usado por ModernHadamardFDN (8 lineas = 2 registros SIMD de 4 canales)
//==============================================================================
namespace Simd4
{
#if defined(SHANGRIMODERN_USE_NEON)
    struct Float4
    {
        float32x4_t v;

        static inline Float4 set1 (float x) noexcept                    { return { vdupq_n_f32 (x) }; }
        static inline Float4 set (float a, float b, float c, float d) noexcept
        {
            alignas(16) const float tmp[4] { a, b, c, d };
            return { vld1q_f32 (tmp) };
        }
        static inline Float4 load (const float* p) noexcept             { return { vld1q_f32 (p) }; }
        inline void store (float* p) const noexcept                     { vst1q_f32 (p, v); }

        static inline Float4 add (Float4 a, Float4 b) noexcept          { return { vaddq_f32 (a.v, b.v) }; }
        static inline Float4 sub (Float4 a, Float4 b) noexcept          { return { vsubq_f32 (a.v, b.v) }; }
        static inline Float4 mul (Float4 a, Float4 b) noexcept          { return { vmulq_f32 (a.v, b.v) }; }
        static inline Float4 fma (Float4 a, Float4 b, Float4 c) noexcept{ return { vfmaq_f32 (c.v, a.v, b.v) }; }
        static inline Float4 abs (Float4 a) noexcept                    { return { vabsq_f32 (a.v) }; }
        static inline Float4 selectGe (Float4 lhs, Float4 rhs, Float4 ifGe, Float4 ifLt) noexcept
        {
            return { vbslq_f32 (vcgeq_f32 (lhs.v, rhs.v), ifGe.v, ifLt.v) };
        }
    };
#elif defined(SHANGRIMODERN_USE_SSE)
    struct Float4
    {
        __m128 v;

        static inline Float4 set1 (float x) noexcept                    { return { _mm_set1_ps (x) }; }
        static inline Float4 set (float a, float b, float c, float d) noexcept
        {
            return { _mm_set_ps (d, c, b, a) };
        }
        static inline Float4 load (const float* p) noexcept             { return { _mm_loadu_ps (p) }; }
        inline void store (float* p) const noexcept                     { _mm_storeu_ps (p, v); }

        static inline Float4 add (Float4 a, Float4 b) noexcept          { return { _mm_add_ps (a.v, b.v) }; }
        static inline Float4 sub (Float4 a, Float4 b) noexcept          { return { _mm_sub_ps (a.v, b.v) }; }
        static inline Float4 mul (Float4 a, Float4 b) noexcept          { return { _mm_mul_ps (a.v, b.v) }; }
        static inline Float4 fma (Float4 a, Float4 b, Float4 c) noexcept{ return { _mm_add_ps (_mm_mul_ps (a.v, b.v), c.v) }; }
        static inline Float4 abs (Float4 a) noexcept                    { return { _mm_andnot_ps (_mm_set1_ps (-0.0f), a.v) }; }
        static inline Float4 selectGe (Float4 lhs, Float4 rhs, Float4 ifGe, Float4 ifLt) noexcept
        {
            const __m128 m = _mm_cmpge_ps (lhs.v, rhs.v);
            return { _mm_or_ps (_mm_and_ps (m, ifGe.v), _mm_andnot_ps (m, ifLt.v)) };
        }
    };
#else
    struct Float4
    {
        alignas(16) float v[4];

        static inline Float4 set1 (float x) noexcept                    { return {{ x, x, x, x }}; }
        static inline Float4 set (float a, float b, float c, float d) noexcept { return {{ a, b, c, d }}; }
        static inline Float4 load (const float* p) noexcept             { return {{ p[0], p[1], p[2], p[3] }}; }
        inline void store (float* p) const noexcept                     { p[0] = v[0]; p[1] = v[1]; p[2] = v[2]; p[3] = v[3]; }

        static inline Float4 add (Float4 a, Float4 b) noexcept          { return {{ a.v[0]+b.v[0], a.v[1]+b.v[1], a.v[2]+b.v[2], a.v[3]+b.v[3] }}; }
        static inline Float4 sub (Float4 a, Float4 b) noexcept          { return {{ a.v[0]-b.v[0], a.v[1]-b.v[1], a.v[2]-b.v[2], a.v[3]-b.v[3] }}; }
        static inline Float4 mul (Float4 a, Float4 b) noexcept          { return {{ a.v[0]*b.v[0], a.v[1]*b.v[1], a.v[2]*b.v[2], a.v[3]*b.v[3] }}; }
        static inline Float4 fma (Float4 a, Float4 b, Float4 c) noexcept{ return {{ a.v[0]*b.v[0]+c.v[0], a.v[1]*b.v[1]+c.v[1], a.v[2]*b.v[2]+c.v[2], a.v[3]*b.v[3]+c.v[3] }}; }
        static inline Float4 abs (Float4 a) noexcept                    { return {{ std::abs(a.v[0]), std::abs(a.v[1]), std::abs(a.v[2]), std::abs(a.v[3]) }}; }
        static inline Float4 selectGe (Float4 lhs, Float4 rhs, Float4 ifGe, Float4 ifLt) noexcept
        {
            return {{ lhs.v[0] >= rhs.v[0] ? ifGe.v[0] : ifLt.v[0],
                      lhs.v[1] >= rhs.v[1] ? ifGe.v[1] : ifLt.v[1],
                      lhs.v[2] >= rhs.v[2] ? ifGe.v[2] : ifLt.v[2],
                      lhs.v[3] >= rhs.v[3] ? ifGe.v[3] : ifLt.v[3] }};
        }
    };
#endif

    inline Float4 fastSin4 (Float4 phaseRad) noexcept
    {
        constexpr float pi    = juce::MathConstants<float>::pi;
        constexpr float twoPi = juce::MathConstants<float>::twoPi;
        const Float4 piV    = Float4::set1 (pi);
        const Float4 twoPiV = Float4::set1 (twoPi);
        const Float4 p = Float4::selectGe (phaseRad, piV, Float4::sub (phaseRad, twoPiV), phaseRad);

        const Float4 B = Float4::set1 (4.0f / pi);
        const Float4 C = Float4::set1 (-4.0f / (pi * pi));
        const Float4 P = Float4::set1 (0.225f);

        const Float4 y = Float4::fma (Float4::mul (C, p), Float4::abs (p), Float4::mul (B, p));
        return Float4::fma (P, Float4::sub (Float4::mul (y, Float4::abs (y)), y), y);
    }
}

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
// Filtro Biquad Estereo (v2.0 — Procesamiento por bloques en registros CPU)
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

    bool isActive() const noexcept { return active; }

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

    inline void processStereoBlock (float* L, float* R, int numSamples) noexcept
    {
        if (! active) return;
        const float lb0 = b0, lb1 = b1, lb2 = b2, la1 = a1, la2 = a2;
        float z1L = z1[0], z2L = z2[0];
        float z1R = z1[1], z2R = z2[1];

        for (int i = 0; i < numSamples; ++i)
        {
            const float xL = L[i];
            const float yL = lb0 * xL + z1L;
            z1L = lb1 * xL - la1 * yL + z2L;
            z2L = lb2 * xL - la2 * yL;
            L[i] = yL;

            const float xR = R[i];
            const float yR = lb0 * xR + z1R;
            z1R = lb1 * xR - la1 * yR + z2R;
            z2R = lb2 * xR - la2 * yR;
            R[i] = yR;
        }

        z1[0] = z1L; z2[0] = z2L;
        z1[1] = z1R; z2[1] = z2R;
    }

    void processBuffer (juce::AudioBuffer<float>& buffer) noexcept
    {
        if (! active) return;
        const int numCh = std::min (2, buffer.getNumChannels());
        const int numSamples = buffer.getNumSamples();
        if (numCh == 2)
        {
            processStereoBlock (buffer.getWritePointer (0), buffer.getWritePointer (1), numSamples);
            return;
        }
        if (numCh == 1)
        {
            auto* data = buffer.getWritePointer (0);
            const float lb0 = b0, lb1 = b1, lb2 = b2, la1 = a1, la2 = a2;
            float z1L = z1[0], z2L = z2[0];
            for (int i = 0; i < numSamples; ++i)
            {
                const float x = data[i];
                const float y = lb0 * x + z1L;
                z1L = lb1 * x - la1 * y + z2L;
                z2L = lb2 * x - la2 * y;
                data[i] = y;
            }
            z1[0] = z1L; z2[0] = z2L;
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
// Filtro TPT State Variable Filter (v3.0 — Per-Channel Analog Tolerance + Inductor Saturation)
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

    bool isActive() const noexcept { return active; }

    void setBypass()
    {
        active = false;
        thirdOrderHp = false;
        inductorK = 0.0f;
    }

    void setHighPass (float freq, float q = 0.7071f, bool is18dB = false, float tolFreqFrac = 0.0f)
    {
        active = true;
        thirdOrderHp = is18dB;
        inductorK = 0.0f;
        for (size_t c = 0; c < 2; ++c)
        {
            const float fMul = (c == 0) ? (1.0f + tolFreqFrac) : (1.0f - tolFreqFrac);
            const float f = std::clamp (freq * fMul, 18.0f, static_cast<float> (sr * 0.44));
            const float g = std::tan (juce::MathConstants<float>::pi * f / static_cast<float> (sr));
            const float k = 1.0f / std::max (0.1f, q);
            a1[c] = 1.0f / (1.0f + g * (g + k));
            a2[c] = g * a1[c];
            a3[c] = g * a2[c];
            m0[c] = 1.0f; m1[c] = -k; m2[c] = -1.0f;
            hp1Coeff[c] = g / (1.0f + g);
        }
    }

    void setBell (float freq, float gainDb, float q = 1.0f,
                  float tolFreqFrac = 0.0f, float tolGainDb = 0.0f, float inductorSat = 0.0f)
    {
        if (std::abs (gainDb) < 0.01f) { setBypass(); return; }
        active = true;
        thirdOrderHp = false;
        inductorK = std::clamp (inductorSat, 0.0f, 0.25f);
        for (size_t c = 0; c < 2; ++c)
        {
            const float fMul = (c == 0) ? (1.0f + tolFreqFrac) : (1.0f - tolFreqFrac);
            const float gAdd = (c == 0) ? tolGainDb : -tolGainDb;
            const float f = std::clamp (freq * fMul, 20.0f, static_cast<float> (sr * 0.44));
            const float A = std::pow (10.0f, (gainDb + gAdd) / 40.0f);
            const float g = std::tan (juce::MathConstants<float>::pi * f / static_cast<float> (sr));
            const float k = 1.0f / (std::max (0.1f, q) * A);
            a1[c] = 1.0f / (1.0f + g * (g + k));
            a2[c] = g * a1[c];
            a3[c] = g * a2[c];
            m0[c] = 1.0f; m1[c] = k * (A * A - 1.0f); m2[c] = 0.0f;
        }
    }

    void setLowShelf (float freq, float gainDb, float q = 0.7071f,
                      float tolFreqFrac = 0.0f, float tolGainDb = 0.0f, float inductorSat = 0.0f)
    {
        if (std::abs (gainDb) < 0.01f) { setBypass(); return; }
        active = true;
        thirdOrderHp = false;
        inductorK = std::clamp (inductorSat, 0.0f, 0.25f);
        for (size_t c = 0; c < 2; ++c)
        {
            const float fMul = (c == 0) ? (1.0f + tolFreqFrac) : (1.0f - tolFreqFrac);
            const float gAdd = (c == 0) ? tolGainDb : -tolGainDb;
            const float f = std::clamp (freq * fMul, 20.0f, static_cast<float> (sr * 0.44));
            const float A = std::pow (10.0f, (gainDb + gAdd) / 40.0f);
            const float g = std::tan (juce::MathConstants<float>::pi * f / static_cast<float> (sr)) / std::sqrt (A);
            const float k = 1.0f / std::max (0.25f, q);
            a1[c] = 1.0f / (1.0f + g * (g + k));
            a2[c] = g * a1[c];
            a3[c] = g * a2[c];
            m0[c] = 1.0f; m1[c] = k * (A - 1.0f); m2[c] = (A * A - 1.0f);
        }
    }

    void setHighShelf (float freq, float gainDb, float q = 0.7071f,
                       float tolFreqFrac = 0.0f, float tolGainDb = 0.0f)
    {
        if (std::abs (gainDb) < 0.01f) { setBypass(); return; }
        active = true;
        thirdOrderHp = false;
        inductorK = 0.0f;
        for (size_t c = 0; c < 2; ++c)
        {
            const float fMul = (c == 0) ? (1.0f + tolFreqFrac) : (1.0f - tolFreqFrac);
            const float gAdd = (c == 0) ? tolGainDb : -tolGainDb;
            const float f = std::clamp (freq * fMul, 20.0f, static_cast<float> (sr * 0.44));
            const float A = std::pow (10.0f, (gainDb + gAdd) / 40.0f);
            const float g = std::tan (juce::MathConstants<float>::pi * f / static_cast<float> (sr)) * std::sqrt (A);
            const float k = 1.0f / std::max (0.25f, q);
            a1[c] = 1.0f / (1.0f + g * (g + k));
            a2[c] = g * a1[c];
            a3[c] = g * a2[c];
            m0[c] = A * A; m1[c] = k * (1.0f - A) * A; m2[c] = (1.0f - A * A);
        }
    }

    inline void processStereoBlock (float* L, float* R, int numSamples) noexcept
    {
        if (! active) return;

        const float la1L = a1[0], la2L = a2[0], la3L = a3[0];
        const float lm0L = m0[0], lm1L = m1[0], lm2L = m2[0];
        const float la1R = a1[1], la2R = a2[1], la3R = a3[1];
        const float lm0R = m0[1], lm1R = m1[1], lm2R = m2[1];
        float ic1L = ic1eq[0], ic2L = ic2eq[0];
        float ic1R = ic1eq[1], ic2R = ic2eq[1];

        if (thirdOrderHp)
        {
            const float lhpL = hp1Coeff[0], lhpR = hp1Coeff[1];
            float hpL = hp1State[0], hpR = hp1State[1];
            for (int i = 0; i < numSamples; ++i)
            {
                const float v0L = L[i];
                const float v3L = v0L - ic2L;
                const float v1L = la1L * ic1L + la2L * v3L;
                const float v2L = ic2L + la2L * ic1L + la3L * v3L;
                ic1L = 2.0f * v1L - ic1L;
                ic2L = 2.0f * v2L - ic2L;
                float outL = lm0L * v0L + lm1L * v1L + lm2L * v2L;
                const float lpL = hpL + lhpL * (outL - hpL);
                hpL = 2.0f * lpL - hpL;
                L[i] = outL - lpL;

                const float v0R = R[i];
                const float v3R = v0R - ic2R;
                const float v1R = la1R * ic1R + la2R * v3R;
                const float v2R = ic2R + la2R * ic1R + la3R * v3R;
                ic1R = 2.0f * v1R - ic1R;
                ic2R = 2.0f * v2R - ic2R;
                float outR = lm0R * v0R + lm1R * v1R + lm2R * v2R;
                const float lpR = hpR + lhpR * (outR - hpR);
                hpR = 2.0f * lpR - hpR;
                R[i] = outR - lpR;
            }
            hp1State[0] = hpL;
            hp1State[1] = hpR;
        }
        else if (inductorK > 0.0005f)
        {
            // Micro-saturacion dentro del inductor resonante (nodo bandpass v1):
            // aporta densidad harmonica musical proporcional al boost sin tocar la fase lineal
            const float kInd = inductorK;
            for (int i = 0; i < numSamples; ++i)
            {
                const float v0L = L[i];
                const float v3L = v0L - ic2L;
                float v1L = la1L * ic1L + la2L * v3L;
                const float v2L = ic2L + la2L * ic1L + la3L * v3L;
                const float v1SatL = v1L / (1.0f + kInd * v1L * v1L);
                ic1L = 2.0f * v1SatL - ic1L;
                ic2L = 2.0f * v2L - ic2L;
                L[i] = lm0L * v0L + lm1L * v1SatL + lm2L * v2L;

                const float v0R = R[i];
                const float v3R = v0R - ic2R;
                float v1R = la1R * ic1R + la2R * v3R;
                const float v2R = ic2R + la2R * ic1R + la3R * v3R;
                const float v1SatR = v1R / (1.0f + kInd * v1R * v1R);
                ic1R = 2.0f * v1SatR - ic1R;
                ic2R = 2.0f * v2R - ic2R;
                R[i] = lm0R * v0R + lm1R * v1SatR + lm2R * v2R;
            }
        }
        else
        {
            for (int i = 0; i < numSamples; ++i)
            {
                const float v0L = L[i];
                const float v3L = v0L - ic2L;
                const float v1L = la1L * ic1L + la2L * v3L;
                const float v2L = ic2L + la2L * ic1L + la3L * v3L;
                ic1L = 2.0f * v1L - ic1L;
                ic2L = 2.0f * v2L - ic2L;
                L[i] = lm0L * v0L + lm1L * v1L + lm2L * v2L;

                const float v0R = R[i];
                const float v3R = v0R - ic2R;
                const float v1R = la1R * ic1R + la2R * v3R;
                const float v2R = ic2R + la2R * ic1R + la3R * v3R;
                ic1R = 2.0f * v1R - ic1R;
                ic2R = 2.0f * v2R - ic2R;
                R[i] = lm0R * v0R + lm1R * v1R + lm2R * v2R;
            }
        }

        ic1eq[0] = ic1L; ic2eq[0] = ic2L;
        ic1eq[1] = ic1R; ic2eq[1] = ic2R;
    }

private:
    double sr = 44100.0;
    bool active = false;
    bool thirdOrderHp = false;
    float inductorK = 0.0f;
    std::array<float, 2> a1 { 0.0f, 0.0f }, a2 { 0.0f, 0.0f }, a3 { 0.0f, 0.0f };
    std::array<float, 2> m0 { 1.0f, 1.0f }, m1 { 0.0f, 0.0f }, m2 { 0.0f, 0.0f };
    std::array<float, 2> hp1Coeff { 0.0f, 0.0f };
    std::array<float, 2> ic1eq { 0.0f, 0.0f };
    std::array<float, 2> ic2eq { 0.0f, 0.0f };
    std::array<float, 2> hp1State { 0.0f, 0.0f };
};

//==============================================================================
// EP-1 GLUE & PREAMP (v2.0 — Bloques en registros CPU + Switch fuera del loop)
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

        if (c == 0) // EP-1 Glue + Low Rec
        {
            anyActive = true;
            useHeadAllPass = true;
            useLowRecSplit = true;
            ep1OutTrim = 1.0f - 0.18f * gc;
            ep1MidFocus.setPeak  (1450.0f, 4.6f * gc, 0.78f);
            ep1PresFocus.setPeak (3400.0f, 2.8f * gc, 1.05f);
            ep1TapeLpf.setLowPass (juce::jmap (gc, 0.0f, 1.0f, 20500.0f, 9600.0f), 0.72f);
        }
        else if (c == 1) // EP-1 Pure (0ms)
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

    inline void processStereoBlock (float* L, float* R, int numSamples) noexcept
    {
        if (! anyActive || numSamples <= 0) return;

        const float lApC   = ep1ApCoeff;
        const float lTrim  = ep1OutTrim;

        if (useLowRecSplit)
        {
            float lAp0 = apZ1[0], lAp1 = apZ1[1];
            for (int i = 0; i < numSamples; ++i)
            {
                float lowL = 0.0f, hiL = 0.0f;
                lowRecSplit.processSample (0, L[i], lowL, hiL);
                const float cleanLowL = lowRecSubHpf.processSample (0, lowL);
                hiL = ep1TapeLpf.processSample (0, ep1PresFocus.processSample (0, ep1MidFocus.processSample (0, hiL)));
                const float outL = cleanLowL - hiL;
                const float apL  = lApC * outL + lAp0;
                lAp0 = outL - lApC * apL;
                L[i] = apL * lTrim;

                float lowR = 0.0f, hiR = 0.0f;
                lowRecSplit.processSample (1, R[i], lowR, hiR);
                const float cleanLowR = lowRecSubHpf.processSample (1, lowR);
                hiR = ep1TapeLpf.processSample (1, ep1PresFocus.processSample (1, ep1MidFocus.processSample (1, hiR)));
                const float outR = cleanLowR - hiR;
                const float apR  = lApC * outR + lAp1;
                lAp1 = outR - lApC * apR;
                R[i] = apR * lTrim;
            }
            apZ1[0] = lAp0;
            apZ1[1] = lAp1;
            return;
        }

        ep1Hpf.processStereoBlock        (L, R, numSamples);
        ep1LowDip.processStereoBlock     (L, R, numSamples);
        ep1MidFocus.processStereoBlock   (L, R, numSamples);
        ep1PresFocus.processStereoBlock  (L, R, numSamples);
        ep1TapeLpf.processStereoBlock    (L, R, numSamples);

        if (useHeadAllPass)
        {
            float lAp0 = apZ1[0], lAp1 = apZ1[1];
            for (int i = 0; i < numSamples; ++i)
            {
                const float xL = L[i];
                const float yL = lApC * xL + lAp0;
                lAp0 = xL - lApC * yL;
                L[i] = yL;

                const float xR = R[i];
                const float yR = lApC * xR + lAp1;
                lAp1 = xR - lApC * yR;
                R[i] = yR;
            }
            apZ1[0] = lAp0;
            apZ1[1] = lAp1;
        }

        ep1LowRecover.processStereoBlock (L, R, numSamples);

        if (std::abs (lTrim - 1.0f) > 1.0e-5f)
        {
            for (int i = 0; i < numSamples; ++i)
            {
                L[i] *= lTrim;
                R[i] *= lTrim;
            }
        }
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
        const float fs = static_cast<float> (sr);
        dcCoeff     = std::exp (-juce::MathConstants<float>::twoPi * 5.0f / fs);
        fluxCoeffEp = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 118.0f / fs);
        fluxCoeffTb = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 96.0f  / fs);
        hystCoeff   = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 340.0f / fs);
        reset();
    }

    void reset()
    {
        dcIn.fill (0.0f);
        dcOut.fill (0.0f);
        fluxState.fill (0.0f);
        hystState.fill (0.0f);
    }

    void processStereoBlock (float* L, float* R, size_t numSamples, int circuit, float glueAmount) noexcept
    {
        const float g = std::clamp (glueAmount, 0.0f, 1.0f);
        if (g <= 0.003f || numSamples == 0) return;

        const float gc   = std::sqrt (g);
        const float lDcC = dcCoeff;
        const float lHys = hystCoeff;
        float* ptrs[2] { L, R };

        // Micro-asimetria fisica L vs R (+-1.2% tolerancia de transformador/valvula)
        static constexpr std::array<float, 2> chTol { 1.012f, 0.988f };

        if (circuit == 0 || circuit == 1) // EP-1: Transformador V/f (satura redondo en graves, limpia agudos) + Valvula suave
        {
            const float lFlx   = fluxCoeffEp;
            const float coreG  = 1.0f + gc * 2.15f;
            const float coreB  = 0.11f * gc;
            const float coreBt = AnalogDspFast::fastTanh (coreB);
            const float invCrS = 1.0f / (coreG * std::max (0.28f, 1.0f - coreBt * coreBt));

            const float pre    = 0.28f + gc * 0.24f;
            const float bias   = 0.024f * gc;
            const float bTanh  = AnalogDspFast::fastTanh (bias);
            const float invPS  = 1.0f / (pre * std::max (0.25f, 1.0f - bTanh * bTanh));

            for (size_t c = 0; c < 2; ++c)
            {
                float* data = ptrs[c];
                float lIn = dcIn[c], lOut = dcOut[c], lFl = fluxState[c], lHy = hystState[c];
                const float cCoreG = coreG * chTol[c];
                const float cInvCr = invCrS / chTol[c];

                for (size_t i = 0; i < numSamples; ++i)
                {
                    const float x = data[i];
                    // B ~ V/f: el nucleo magnetico integra y satura los graves antes que los agudos
                    lFl += lFlx * (x - lFl);
                    const float hi = x - lFl;
                    const float satF = (AnalogDspFast::fastTanh (lFl * cCoreG + coreB) - coreBt) * cInvCr;
                    lHy += lHys * (satF - lHy);
                    const float iron = hi + (0.72f * satF + 0.28f * lHy);

                    const float y  = (AnalogDspFast::fastTanh (iron * pre + bias) - bTanh) * invPS;
                    const float dc = y - lIn + lDcC * lOut;
                    lIn = y; lOut = dc;
                    data[i] = dc;
                }
                dcIn[c] = lIn; dcOut[c] = lOut; fluxState[c] = lFl; hystState[c] = lHy;
            }
        }
        else if (circuit == 2) // Modern Solid-State: discreto rapido + ligero nucleo de salida
        {
            const float lFlx   = fluxCoeffEp;
            const float coreG  = 1.0f + gc * 0.95f;
            const float invCrG = 1.0f / coreG;
            const float pre    = 1.0f + gc * 2.55f;
            const float invPre = 1.0f / pre;

            for (size_t c = 0; c < 2; ++c)
            {
                float* data = ptrs[c];
                float lIn = dcIn[c], lOut = dcOut[c], lFl = fluxState[c];
                const float cPre = pre * chTol[c];
                const float cInv = invPre / chTol[c];

                for (size_t i = 0; i < numSamples; ++i)
                {
                    const float x = data[i];
                    lFl += lFlx * (x - lFl);
                    const float satF = AnalogDspFast::fastTanh (lFl * coreG) * invCrG;
                    const float xIn = ((x - lFl) + satF) * cPre;
                    const float y   = (xIn / std::sqrt (1.0f + 0.65f * xIn * xIn)) * cInv;
                    const float dc  = y - lIn + lDcC * lOut;
                    lIn = y; lOut = dc;
                    data[i] = dc;
                }
                dcIn[c] = lIn; dcOut[c] = lOut; fluxState[c] = lFl;
            }
        }
        else // 3: Hi-Fi Tube: Transformador V/f profundo (96 Hz) + doble triodo asimetrico
        {
            const float lFlx   = fluxCoeffTb;
            const float coreG  = 1.0f + gc * 2.55f;
            const float coreB  = 0.14f * gc;
            const float coreBt = AnalogDspFast::fastTanh (coreB);
            const float invCrS = 1.0f / (coreG * std::max (0.25f, 1.0f - coreBt * coreBt));

            const float pre    = 1.0f + gc * 2.65f;
            const float bias1  = 0.22f * gc;
            const float b1Tanh = AnalogDspFast::fastTanh (bias1);
            const float invPS1 = 0.82f / (pre * std::max (0.25f, 1.0f - b1Tanh * b1Tanh));

            const float pre2   = pre * 1.15f;
            const float bias2  = bias1 * 1.40f;
            const float b2Tanh = AnalogDspFast::fastTanh (bias2);
            const float invPS2 = 0.18f / (pre2 * std::max (0.25f, 1.0f - b2Tanh * b2Tanh));

            for (size_t c = 0; c < 2; ++c)
            {
                float* data = ptrs[c];
                float lIn = dcIn[c], lOut = dcOut[c], lFl = fluxState[c], lHy = hystState[c];
                const float cCoreG = coreG * chTol[c];
                const float cInvCr = invCrS / chTol[c];

                for (size_t i = 0; i < numSamples; ++i)
                {
                    const float x = data[i];
                    lFl += lFlx * (x - lFl);
                    const float hi = x - lFl;
                    const float satF = (AnalogDspFast::fastTanh (lFl * cCoreG + coreB) - coreBt) * cInvCr;
                    lHy += lHys * (satF - lHy);
                    const float iron = hi + (0.68f * satF + 0.32f * lHy);

                    const float y  = (AnalogDspFast::fastTanh (iron * pre + bias1) - b1Tanh) * invPS1
                                   + (AnalogDspFast::fastTanh (iron * pre2 + bias2) - b2Tanh) * invPS2;
                    const float dc = y - lIn + lDcC * lOut;
                    lIn = y; lOut = dc;
                    data[i] = dc;
                }
                dcIn[c] = lIn; dcOut[c] = lOut; fluxState[c] = lFl; hystState[c] = lHy;
            }
        }
    }

private:
    float dcCoeff = 0.9996f, fluxCoeffEp = 0.008f, fluxCoeffTb = 0.0068f, hystCoeff = 0.024f;
    std::array<float, 2> dcIn { 0.0f, 0.0f };
    std::array<float, 2> dcOut { 0.0f, 0.0f };
    std::array<float, 2> fluxState { 0.0f, 0.0f };
    std::array<float, 2> hystState { 0.0f, 0.0f };
};

//==============================================================================
// FreshAirExciterStage (v2.0 — Bloques en registros CPU, corre a 2x HQ en Mixing)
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
        sibGuardBp.prepare (sr); sibGuardBp.setBandPass (6800.0f, 1.45f);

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

    void processStereoBlock (float* L, float* R, size_t numSamples, float airAmount) noexcept
    {
        const float a = std::clamp (airAmount, 0.0f, 1.0f);
        if (a <= 0.002f || numSamples == 0) return;

        constexpr float bias = 0.38f;
        const float bTanh = AnalogDspFast::fastTanh (bias);
        const float slope = 1.0f - bTanh * bTanh;
        const float drvMul   = 1.25f + a * 0.95f;
        const float airCurve = 0.65f * a + 0.35f * a * a;
        const float midGain  = airCurve * 0.68f;
        const float hiGain   = airCurve * 1.95f;
        const float harmGain = airCurve * 2.40f;

        float* ptrs[2] { L, R };
        for (size_t c = 0; c < 2; ++c)
        {
            const int ch = static_cast<int> (c);
            float* data = ptrs[c];
            float lRef = refEnv[c], lHi = hiAirEnv[c], lSib = sibEnv[c];

            for (size_t i = 0; i < numSamples; ++i)
            {
                const float x = data[i];
                const float absX = std::abs (x);
                lRef += ((absX > lRef) ? refAtkCoeff : refRelCoeff) * (absX - lRef);

                const float midAir = midAirBp.processSample (ch, x);

                const float rawHiAir = highAirHp.processSample (ch, x);
                const float absHi = std::abs (rawHiAir);
                lHi += ((absHi > lHi) ? airAtkCoeff : airRelCoeff) * (absHi - lHi);
                const float highAir = rawHiAir * (1.18f / (1.0f + lHi * 3.2f));

                const float feed = harmFeedHp.processSample (ch, x);
                const float normScale = std::clamp (0.28f / (lRef + 0.045f), 1.0f, 5.2f);
                const float driven = feed * normScale * drvMul;
                const float rawHarm = (AnalogDspFast::fastTanh (driven + bias) - bTanh - driven * slope) / normScale;
                const float cleanHarm = harmOutHp.processSample (ch, rawHarm);

                const float sibSig = std::abs (sibGuardBp.processSample (ch, x));
                lSib += ((sibSig > lSib) ? sibAtkCoeff : sibRelCoeff) * (sibSig - lSib);
                const float sibOver = std::max (0.0f, lSib - (0.018f + lRef * 0.22f));
                const float sibDuck = std::clamp (1.0f / (1.0f + sibOver * 13.0f), 0.58f, 1.0f);

                const float excited = midAir * midGain * (0.78f + 0.22f * sibDuck)
                                    + (highAir * hiGain + cleanHarm * harmGain) * sibDuck;
                data[i] = x + silkLpf.processSample (ch, excited);
            }

            refEnv[c] = lRef; hiAirEnv[c] = lHi; sibEnv[c] = lSib;
        }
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
// TransducerMicroIR v3.0 (FIR de 128/256 taps SIMD4 NEON/SSE — 0 ms de latencia)
// Sintetiza en prepare() la difraccion real de bafle + modos de ruptura de cono
// exactos a la frecuencia de muestreo del host (44.1 / 48 / 88.2 / 96 kHz).
// En Vocals / Drums / Synth queda 100% apagado (0% CPU).
//==============================================================================
class TransducerMicroIR
{
public:
    struct BaffleTap { float delayMs; float gain; };
    struct ConeMode  { float freqHz;  float gainDb; float q; };

    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        // 128 taps @ 44.1/48 kHz (~2.67 ms), 256 taps @ 88.2/96 kHz (~2.67 ms) -> multiplo exacto de 4 (SIMD4)
        numTaps = (sr > 56000.0) ? 256 : 128;
        ringL.assign (static_cast<size_t> (numTaps * 2), 0.0f);
        ringR.assign (static_cast<size_t> (numTaps * 2), 0.0f);
        wp = 0;
    }

    void reset()
    {
        std::fill (ringL.begin(), ringL.end(), 0.0f);
        std::fill (ringR.begin(), ringR.end(), 0.0f);
        wp = 0;
    }

    int getNumTaps() const noexcept { return numTaps; }

    std::vector<float> synthesizeKernel (const std::vector<BaffleTap>& baffleTaps,
                                         const std::vector<ConeMode>& coneModes) const
    {
        const int N = numTaps;
        const float fs = static_cast<float> (sr);
        std::vector<float> h (static_cast<size_t> (N), 0.0f);
        h[0] = 1.0f;

        // 1. Reflexiones de difraccion de borde del bafle (fraccionarias en ms reales)
        for (const auto& bt : baffleTaps)
        {
            const float d = bt.delayMs * 0.001f * fs;
            const int i0 = static_cast<int> (std::floor (d));
            const float frac = d - static_cast<float> (i0);
            if (i0 >= 1 && i0 < N - 1)
            {
                h[static_cast<size_t> (i0)]     += bt.gain * (1.0f - frac);
                h[static_cast<size_t> (i0 + 1)] += bt.gain * frac;
            }
        }

        // 2. Cascada de modos fisicos de ruptura de cono y guia de ondas
        for (const auto& cm : coneModes)
        {
            if (cm.freqHz >= fs * 0.44f) continue;
            StereoBiquad f;
            f.prepare (sr);
            f.setPeak (cm.freqHz, cm.gainDb, cm.q);
            for (int i = 0; i < N; ++i)
                h[static_cast<size_t> (i)] = f.processSample (0, h[static_cast<size_t> (i)]);
        }

        // 3. Ventana coseno suave en el ultimo 25% de los taps (cola < -75 dB, cero ringing)
        const int taperN = std::max (16, N / 4);
        for (int i = 0; i < taperN; ++i)
        {
            const int idx = N - taperN + i;
            const float w = 0.5f * (1.0f + std::cos (juce::MathConstants<float>::pi * static_cast<float> (i + 1) / static_cast<float> (taperN)));
            h[static_cast<size_t> (idx)] *= w;
        }

        // 4. Normalizacion de sonoridad en banda media (300..1200 Hz) para cambio de modelo sin saltos de nivel
        float magSum = 0.0f;
        static constexpr std::array<float, 5> refHz { 280.0f, 440.0f, 650.0f, 900.0f, 1150.0f };
        for (float fHz : refHz)
        {
            const float w = juce::MathConstants<float>::twoPi * fHz / fs;
            float re = 0.0f, im = 0.0f;
            for (int i = 0; i < N; ++i)
            {
                const float ang = w * static_cast<float> (i);
                const float hi  = h[static_cast<size_t> (i)];
                re += hi * std::cos (ang);
                im -= hi * std::sin (ang);
            }
            magSum += std::hypot (re, im);
        }
        const float avgMag = std::max (0.1f, magSum / static_cast<float> (refHz.size()));
        const float invNorm = 1.0f / avgMag;
        for (float& v : h) v *= invNorm;

        return h;
    }

    inline void processStereoBlock (float* L, float* R, int numSamples,
                                    const float* irL, const float* irR) noexcept
    {
        using F4 = Simd4::Float4;
        const int N = numTaps;
        float* bufL = ringL.data();
        float* bufR = ringR.data();
        int curWp = wp;

        for (int i = 0; i < numSamples; ++i)
        {
            curWp = (curWp == 0) ? (N - 1) : (curWp - 1);
            bufL[curWp] = bufL[curWp + N] = L[i];
            bufR[curWp] = bufR[curWp + N] = R[i];

            const float* srcL = bufL + curWp;
            const float* srcR = bufR + curWp;
            F4 accL = F4::set1 (0.0f);
            F4 accR = F4::set1 (0.0f);

            for (int k = 0; k < N; k += 4)
            {
                accL = F4::fma (F4::load (srcL + k), F4::load (irL + k), accL);
                accR = F4::fma (F4::load (srcR + k), F4::load (irR + k), accR);
            }

            alignas(16) float tmpL[4], tmpR[4];
            accL.store (tmpL);
            accR.store (tmpR);
            L[i] = (tmpL[0] + tmpL[1]) + (tmpL[2] + tmpL[3]);
            R[i] = (tmpR[0] + tmpR[1]) + (tmpR[2] + tmpR[3]);
        }
        wp = curWp;
    }

private:
    double sr = 44100.0;
    int numTaps = 128;
    int wp = 0;
    std::vector<float> ringL, ringR;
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
        microIr.prepare (sr);
        irCabMono = microIr.synthesizeKernel (
            { { 0.48f, -0.13f }, { 0.82f, 0.095f }, { 1.26f, -0.075f }, { 1.72f, 0.050f }, { 2.15f, -0.032f } },
            { { 720.0f, 1.4f, 3.2f }, { 1080.0f, -2.2f, 4.2f }, { 1680.0f, 1.8f, 3.4f }, { 2480.0f, 1.5f, 3.0f }, { 3250.0f, -2.4f, 4.5f }, { 4350.0f, 1.2f, 3.8f } });
        irCabStL = microIr.synthesizeKernel (
            { { 0.44f, -0.12f }, { 0.78f, 0.090f }, { 1.18f, -0.070f }, { 1.64f, 0.048f }, { 2.08f, -0.028f } },
            { { 790.0f, 1.2f, 3.0f }, { 1220.0f, -2.0f, 4.0f }, { 1920.0f, 1.6f, 3.2f }, { 2720.0f, 1.8f, 3.0f }, { 3550.0f, -2.2f, 4.2f }, { 4600.0f, 1.0f, 3.6f } });
        irCabStR = microIr.synthesizeKernel (
            { { 0.52f, -0.14f }, { 0.88f, 0.100f }, { 1.34f, -0.078f }, { 1.80f, 0.052f }, { 2.22f, -0.034f } },
            { { 640.0f, 1.6f, 2.8f }, { 960.0f, -2.1f, 3.8f }, { 1540.0f, 1.5f, 3.0f }, { 2180.0f, 1.4f, 3.2f }, { 2980.0f, -2.5f, 4.2f }, { 3950.0f, 1.1f, 3.6f } });
        irCabBass = microIr.synthesizeKernel (
            { { 0.56f, -0.11f }, { 0.98f, 0.085f }, { 1.48f, -0.062f }, { 1.96f, 0.040f } },
            { { 320.0f, -1.4f, 2.6f }, { 620.0f, 1.2f, 2.4f }, { 1120.0f, -1.8f, 3.2f }, { 1780.0f, 1.3f, 3.0f }, { 2750.0f, -1.5f, 3.4f } });
        reset();
    }

    void reset()
    {
        exLowState.fill (0.0f); exEnv.fill (0.0f);
        palmLowState.fill (0.0f); palmHighState.fill (0.0f); palmEnv.fill (0.0f);
        microIr.reset();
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
        cabModel = sourceIdx;
        cabDrive = std::clamp (driveAmount, 0.0f, 1.0f);
        const float offAx = std::clamp (offAxisNorm, 0.0f, 1.0f);

        for (int ch = 0; ch < 2; ++ch)
        {
            hpf[ch].setBypass(); lpf1[ch].setBypass(); lpf2[ch].setBypass();
            boxRes[ch].setBypass(); cabBody[ch].setBypass();
            coneNotch1[ch].setBypass(); coneNotch2[ch].setBypass(); coneEdge[ch].setBypass();
        }

        // v2.2.0: EQ de gabinete desacoplado de GLUE/DRIVE (DRIVE solo empuja saturacion y compresion de cono)
        if (sourceIdx == 4)
        {
            active = true;
            const float beamCut = juce::jmap (offAx, 0.0f, 1.0f, 5800.0f, 3600.0f);
            const float edgeDb  = juce::jmap (offAx, 0.0f, 1.0f, 2.6f, 0.5f);
            for (int ch = 0; ch < 2; ++ch)
            {
                hpf[ch].setHighPass (84.0f, 0.85f);
                boxRes[ch].setPeak (118.0f, 3.0f, 2.1f);
                cabBody[ch].setPeak (480.0f, 1.8f, 1.15f);
                coneNotch1[ch].setPeak (1150.0f, -3.8f, 3.5f);
                coneNotch2[ch].setPeak (3150.0f, -3.0f, 4.0f);
                coneEdge[ch].setPeak (2250.0f, edgeDb, 1.65f);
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
            boxRes[0].setPeak (124.0f, 2.8f, 2.0f);
            cabBody[0].setPeak (540.0f, 1.6f, 1.1f);
            coneNotch1[0].setPeak (1280.0f, -3.6f, 3.6f);
            coneNotch2[0].setPeak (3400.0f, -2.8f, 4.2f);
            coneEdge[0].setPeak (2550.0f, juce::jmap (offAx, 0.0f, 1.0f, 2.8f, 0.7f), 1.70f);
            lpf1[0].setLowPass (beamCutL, 0.80f);
            lpf2[0].setLowPass (beamCutL * 1.08f, 0.72f);

            hpf[1].setHighPass (90.0f, 0.80f);
            boxRes[1].setPeak (108.0f, 3.2f, 1.9f);
            cabBody[1].setPeak (410.0f, 2.2f, 1.2f);
            coneNotch1[1].setPeak (980.0f, -3.2f, 3.3f);
            coneNotch2[1].setPeak (2850.0f, -3.2f, 3.8f);
            coneEdge[1].setPeak (1950.0f, juce::jmap (offAx, 0.0f, 1.0f, 2.4f, 0.5f), 1.55f);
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
                boxRes[ch].setPeak (66.0f, 3.2f, 1.35f);
                cabBody[ch].setPeak (780.0f, 2.2f, 1.35f);
                coneNotch1[ch].setPeak (360.0f, -2.4f, 2.1f);
                coneNotch2[ch].setPeak (1850.0f, -2.2f, 2.8f);
                coneEdge[ch].setPeak (2600.0f, juce::jmap (offAx, 0.0f, 1.0f, 1.6f, -0.4f), 1.6f);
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

        // Micro-IR de difraccion de bafle + ruptura real de cono (SIMD4, 0 ms)
        const float* kL = (cabModel == 5) ? irCabStL.data() : (isBassCab ? irCabBass.data() : irCabMono.data());
        const float* kR = (cabModel == 5) ? irCabStR.data() : kL;
        microIr.processStereoBlock (L, R, numSamples, kL, kR);
    }

private:
    double sr = 44100.0;
    bool active = false, isBassCab = false;
    int cabModel = 4;
    TransducerMicroIR microIr;
    std::vector<float> irCabMono, irCabStL, irCabStR, irCabBass;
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
        microIr.prepare (sr);
        // 0: Hi-Fi Reference (guia de ondas redondeada, difraccion minima y aire limpio para sintes!)
        irMon[0] = microIr.synthesizeKernel (
            { { 0.42f, -0.055f }, { 0.68f, -0.038f }, { 1.05f, 0.022f }, { 1.52f, -0.014f } },
            { { 620.0f, -0.4f, 2.2f }, { 1180.0f, 0.5f, 2.8f }, { 2450.0f, -0.6f, 3.2f }, { 4600.0f, 0.7f, 2.6f }, { 8800.0f, 0.5f, 2.0f } });
        // 1: NS-10 Nearfield (bordes rectangulares de madera + ruptura clasica de cono blanco de papel)
        irMon[1] = microIr.synthesizeKernel (
            { { 0.36f, -0.105f }, { 0.58f, -0.085f }, { 0.89f, 0.052f }, { 1.28f, -0.042f }, { 1.74f, 0.024f } },
            { { 940.0f, 1.1f, 2.6f }, { 1420.0f, -1.0f, 3.8f }, { 2180.0f, 1.4f, 2.9f }, { 3350.0f, -1.6f, 3.6f }, { 4850.0f, 1.2f, 3.2f }, { 7600.0f, -1.3f, 2.8f } });
        // 2: Club Sub-Monitor (reflexiones de garganta de trompeta + caja trapezoidal de club)
        irMon[2] = microIr.synthesizeKernel (
            { { 0.28f, -0.090f }, { 0.51f, 0.070f }, { 0.84f, -0.065f }, { 1.22f, 0.045f }, { 1.68f, -0.032f } },
            { { 780.0f, -0.9f, 2.4f }, { 1380.0f, 1.3f, 2.8f }, { 2250.0f, -1.5f, 3.8f }, { 3650.0f, 1.2f, 3.0f }, { 5900.0f, -1.7f, 3.4f }, { 9200.0f, 1.0f, 2.6f } });
        reset();
    }

    void reset()
    {
        apZ1.fill (0.0f); lowState.fill (0.0f); highState.fill (0.0f);
        lowEnv.fill (0.0f); highEnv.fill (0.0f); dcIn.fill (0.0f); dcOut.fill (0.0f);
        hpf.reset(); boxRes.reset(); midDip.reset();
        hornPeak.reset(); hornNotch.reset(); lpf.reset();
        microIr.reset();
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
            // NS-10 Nearfield calibrado: caja sellada natural (~70 Hz) y medios firmes sin caricatura nasal
            xoverHz = 2000.0f;
            const float hfCut = juce::jmap (offAx, 0.0f, 1.0f, 13200.0f, 8200.0f);
            hpf.setHighPass    (70.0f, 0.70f);
            boxRes.setPeak     (115.0f, 1.0f, 1.2f);
            midDip.setPeak     (380.0f, -1.4f, 1.15f);
            hornPeak.setPeak   (1700.0f, juce::jmap (offAx, 0.0f, 1.0f, 3.0f, 1.5f), 0.95f);
            hornNotch.setPeak  (5200.0f, -1.2f, 2.4f);
            lpf.setLowPass     (hfCut, 0.74f);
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

        const int numSamples = buffer.getNumSamples();
        auto* pL = buffer.getWritePointer (0);
        auto* pR = buffer.getWritePointer (1);

        hpf.processStereoBlock       (pL, pR, numSamples);
        boxRes.processStereoBlock    (pL, pR, numSamples);
        midDip.processStereoBlock    (pL, pR, numSamples);
        hornPeak.processStereoBlock  (pL, pR, numSamples);
        hornNotch.processStereoBlock (pL, pR, numSamples);
        lpf.processStereoBlock       (pL, pR, numSamples);

        const float normRef  = 1.0f / (1.0f + drive * 0.20f);
        const float normNs10 = 1.0f / (1.0f + drive * 0.32f);
        float* ptrs[2] { pL, pR };

        for (size_t c = 0; c < 2; ++c)
        {
            float* data = ptrs[c];
            float lAp = apZ1[c], lLow = lowState[c], lHi = highState[c];
            float lEnv = lowEnv[c], lHEnv = highEnv[c], lDcIn = dcIn[c], lDcOut = dcOut[c];

            for (int i = 0; i < numSamples; ++i)
            {
                float x = data[i];
                const float apOut = apCoeff * x + lAp;
                lAp = x - apCoeff * apOut;
                x = apOut;

                lLow += lowCoeff * (x - lLow);
                const float absL = std::abs (lLow);
                lEnv += ((absL > lEnv) ? atkCoeff : relCoeff) * (absL - lEnv);

                float y = x;
                if (model == 0) // Hi-Fi Reference: respuesta limpia, rapida y transparente
                {
                    const float g = (1.02f + drive * 0.22f) / (1.0f + lEnv * 0.16f);
                    y = (x * g / std::sqrt (1.0f + 0.14f * x * x * g * g)) * normRef;
                }
                else if (model == 1) // NS-10 Nearfield: compresion organica de cono de papel en transientes
                {
                    const float paperComp = 1.0f / (1.0f + lEnv * 0.44f);
                    const float g = 1.05f + drive * 0.42f;
                    y = (x * paperComp * g) / std::sqrt (1.0f + 0.34f * x * x * g * g);
                    y *= normNs10;
                }
                else // Club Sub-Monitor: sub con pegada + driver de agudos con compresion dinamica propia
                {
                    lHi += highCoeff * (x - lHi);
                    const float highs = x - lHi;
                    const float absH  = std::abs (highs);
                    lHEnv += ((absH > lHEnv) ? atkCoeff : relCoeff) * (absH - lHEnv);

                    const float hornDrive = 1.08f + drive * 0.58f + lHEnv * 0.80f;
                    const float satHighs  = AnalogDspFast::fastTanh (highs * hornDrive) / hornDrive;
                    const float lowsComp  = lHi / (1.0f + lEnv * 0.36f);
                    y = lowsComp + satHighs;
                }

                const float dc = y - lDcIn + dcCoeff * lDcOut;
                lDcIn = y; lDcOut = dc;
                data[i] = dc;
            }
            apZ1[c] = lAp; lowState[c] = lLow; highState[c] = lHi;
            lowEnv[c] = lEnv; highEnv[c] = lHEnv; dcIn[c] = lDcIn; dcOut[c] = lDcOut;
        }

        // Micro-IR de difraccion de bafle + ruptura real de cono/trompeta (tecnica Swedien sintes->monitores!)
        const float* kIr = irMon[static_cast<size_t> (std::clamp (model, 0, 2))].data();
        microIr.processStereoBlock (pL, pR, numSamples, kIr, kIr);
    }

private:
    double sr = 44100.0;
    bool active = false;
    int model = 0;
    float drive = 0.2f, apCoeff = 0.0f;
    float atkCoeff = 0.005f, relCoeff = 0.0004f, lowCoeff = 0.02f, highCoeff = 0.25f, dcCoeff = 0.9993f;
    std::array<float, 2> apZ1 {}, lowState {}, highState {}, lowEnv {}, highEnv {}, dcIn {}, dcOut {};
    StereoBiquad hpf, boxRes, midDip, hornPeak, hornNotch, lpf;
    TransducerMicroIR microIr;
    std::array<std::vector<float>, 3> irMon;
};

//==============================================================================
// ModernSurgicalEQ (v2.1 — Low/Mid 1x + Banda Aguda De-Cramped 2x HQ)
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
        reset();
    }

    void reset()
    {
        hpf.reset(); low.reset(); popMudDip.reset(); mid.reset();
    }

    void updateParameters (int eqModel, float hpfHz,
                           int lowFreqIdx, float lowDb,
                           int midFreqIdx, float midDb,
                           int /*highFreqIdx*/, float /*highDb*/)
    {
        static constexpr std::array<float, 3> lowFreqs { 60.0f, 110.0f, 220.0f };
        static constexpr std::array<float, 5> midFreqs { 350.0f, 700.0f, 1600.0f, 3200.0f, 4800.0f };

        const float fLow = lowFreqs[static_cast<size_t> (std::clamp (lowFreqIdx, 0, 2))];
        const float fMid = midFreqs[static_cast<size_t> (std::clamp (midFreqIdx, 0, 4))];

        const int model = std::clamp (eqModel, 0, 3);
        popMudDip.setBypass();

        // Micro-tolerancias analogicas L/R + saturacion dentro del inductor en boosts de Low/Mid
        const float tolF = (model == 0) ? 0.0045f : ((model == 3) ? 0.0085f : 0.0115f);
        const float tolG = (model == 0) ? 0.04f   : ((model == 3) ? 0.08f   : 0.11f);
        const float indScale = (model == 0) ? 0.004f : ((model == 3) ? 0.008f : 0.014f);
        const float indLow   = (lowDb > 0.25f) ? std::clamp (lowDb * indScale, 0.0f, 0.14f) : 0.0f;
        const float indMid   = (midDb > 0.25f) ? std::clamp (midDb * indScale, 0.0f, 0.14f) : 0.0f;

        if (hpfHz > 22.0f)
            hpf.setHighPass (hpfHz, (model == 0 || model == 3) ? 0.78f : 0.7071f, (model == 0 || model == 3), tolF * 0.6f);
        else
            hpf.setBypass();

        if (model == 0)
        {
            low.setLowShelf (fLow, lowDb, 0.7071f, tolF, tolG, indLow);
            mid.setBell     (fMid, midDb, 1.60f,  -tolF, tolG, indMid);
        }
        else if (model == 1)
        {
            low.setLowShelf (fLow, lowDb, 0.48f,  tolF, tolG, indLow);
            mid.setBell     (fMid, midDb, 0.58f, -tolF, tolG, indMid);
        }
        else if (model == 2)
        {
            low.setLowShelf (fLow * 0.92f, lowDb * 1.08f, 0.60f, tolF, tolG, indLow);
            if (lowDb > 0.25f)
                popMudDip.setBell (fLow * 2.20f, -lowDb * 0.34f, 1.15f, -tolF * 0.5f, 0.0f, 0.0f);
            mid.setBell (fMid, midDb, 0.92f, -tolF, tolG, indMid);
        }
        else
        {
            const float lowQ = 0.72f + std::abs (lowDb) * 0.045f;
            const float midQ = 0.65f + std::abs (midDb) * 0.160f;
            low.setLowShelf (fLow, lowDb, lowQ,  tolF, tolG, indLow);
            mid.setBell     (fMid, midDb, midQ, -tolF, tolG, indMid);
        }
    }

    inline void processStereoBlock (float* L, float* R, int numSamples) noexcept
    {
        hpf.processStereoBlock       (L, R, numSamples);
        low.processStereoBlock       (L, R, numSamples);
        popMudDip.processStereoBlock (L, R, numSamples);
        mid.processStereoBlock       (L, R, numSamples);
    }

private:
    double sr = 44100.0;
    TptSvfStereo hpf, low, popMudDip, mid;
};

// Banda aguda moderna (10/12/16 kHz) corriendo dentro del bloque 2x HQ
// Elimina el cramping de Nyquist en 44.1/48 kHz sin agregar latencia extra
class ModernEqHighStage
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 88200.0;
        high.prepare (sr);
        reset();
    }

    void reset()
    {
        high.reset();
    }

    void updateParameters (int eqModel, int highFreqIdx, float highDb)
    {
        static constexpr std::array<float, 3> highFreqs { 10000.0f, 12000.0f, 16000.0f };
        const float fHigh = highFreqs[static_cast<size_t> (std::clamp (highFreqIdx, 0, 2))];
        const int model = std::clamp (eqModel, 0, 3);

        const float tolF = (model == 0) ? 0.0045f : ((model == 3) ? 0.0085f : 0.0110f);
        const float tolG = (model == 0) ? 0.04f   : ((model == 3) ? 0.08f   : 0.10f);

        if (model == 0)
            high.setHighShelf (fHigh, highDb, 0.7071f, tolF, tolG);
        else if (model == 1)
            high.setHighShelf (fHigh, highDb, 0.48f,   tolF, tolG);
        else if (model == 2)
            high.setHighShelf (fHigh * 0.85f, highDb * 1.12f, 0.52f, tolF, tolG);
        else
        {
            const float highQ = 0.72f + std::abs (highDb) * 0.045f;
            high.setHighShelf (fHigh, highDb, highQ, tolF, tolG);
        }

        anyActive = high.isActive();
    }

    bool isActive() const noexcept { return anyActive; }

    inline void processStereoBlock (float* L, float* R, int numSamples) noexcept
    {
        if (! anyActive) return;
        high.processStereoBlock (L, R, numSamples);
    }

private:
    double sr = 88200.0;
    bool anyActive = false;
    TptSvfStereo high;
};

//==============================================================================
// ModernDynamicsStage v2.0 (Bloques en registros CPU + Auto-Gain RMS inteligente)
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

        vcaAtk     = std::exp (-1.0f / (0.008f * fs));
        vcaRel     = std::exp (-1.0f / (0.068f * fs));
        vcaRelSlow = std::exp (-1.0f / (0.280f * fs));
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
        vcaSlowEnv.fill (0.0f);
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

    inline void processStereoBlock (float* L, float* R, int numSamples, float wetMix, float& frameMaxGr) noexcept
    {
        if (model == 2)
        {
            processModernVcaBlock (L, R, numSamples, wetMix, frameMaxGr);
            return;
        }

        static constexpr std::array<float, 3> bandTrimDb   {  0.0f, -1.0f, -1.5f };
        static constexpr std::array<float, 3> maxUpBoostDb {  6.5f,  7.5f,  5.2f };
        const bool isOtt  = (model == 0);
        const bool doLink = stereoLinked;
        const bool doSc   = scFilterOn;
        const float dryMix = 1.0f - wetMix;
        constexpr float kneeDb = 6.0f;

        std::array<float, 3> downTh {}, upTh {}, downSlope {}, baseMakeup {};
        for (size_t b = 0; b < 3; ++b)
        {
            const bool lowVocalFocus = (b == 0 && doSc);
            downTh[b] = threshDb + bandTrimDb[b] + (lowVocalFocus ? 4.0f : 0.0f);
            upTh[b]   = downTh[b] - 10.0f;
            const float ratio = isOtt ? (lowVocalFocus ? 2.8f : 4.5f) : (lowVocalFocus ? 2.0f : 2.8f);
            downSlope[b] = 1.0f - 1.0f / ratio;
            float mk = isOtt
                ? std::clamp ((-downTh[b] - 8.0f) * 0.38f, 0.0f, 10.0f)
                : std::clamp ((-downTh[b] - 8.0f) * 0.32f, 0.0f,  8.5f);
            if (lowVocalFocus) mk *= 0.60f;
            baseMakeup[b] = mk;
        }

        float lPreRms  = preRmsSq;
        float lPostRms = postRmsSq;
        float lTrimDb  = autoTrimDb;
        float maxGr    = frameMaxGr;

        for (int i = 0; i < numSamples; ++i)
        {
            const float inL = L[i];
            const float inR = R[i];

            float lowL = 0.0f, midL = 0.0f, hiL = 0.0f;
            float lowR = 0.0f, midR = 0.0f, hiR = 0.0f;
            xover.processSample (0, inL, lowL, midL, hiL);
            xover.processSample (1, inR, lowR, midR, hiR);

            float bL[3] { lowL, midL, hiL };
            float bR[3] { lowR, midR, hiR };
            float maxBandGr = 0.0f;

            for (size_t b = 0; b < 3; ++b)
            {
                const bool doUp = isOtt && ! (b == 0 && doSc);
                const float dTh = downTh[b], uTh = upTh[b], dSl = downSlope[b], bMk = baseMakeup[b], maxUp = maxUpBoostDb[b];

                auto computeGainDb = [&] (float level) noexcept -> float
                {
                    const float db = AnalogDspFast::fastGainToDb (level + 1.0e-6f);
                    float gainDeltaDb = 0.0f;

                    const float diff = db - dTh;
                    float over = 0.0f;
                    if (2.0f * diff >= -kneeDb)
                    {
                        if (2.0f * std::abs (diff) <= kneeDb)
                            over = (diff + kneeDb * 0.5f) * (diff + kneeDb * 0.5f) / (2.0f * kneeDb);
                        else
                            over = diff;
                    }
                    if (over > 0.0f)
                        gainDeltaDb -= over * dSl;

                    if (doUp && db < uTh && db > -56.0f)
                    {
                        const float under = uTh - db;
                        const float noiseGate = std::clamp ((db + 56.0f) * 0.10f, 0.0f, 1.0f);
                        gainDeltaDb += std::min (under * 0.42f, maxUp) * noiseGate;
                    }

                    return gainDeltaDb + bMk;
                };

                if (doLink)
                {
                    const float detPk = std::max (std::abs (bL[b]), std::abs (bR[b]));
                    const float coeff = (detPk > bandEnv[b][0]) ? bandAtk[b] : bandRel[b];
                    bandEnv[b][0] = coeff * bandEnv[b][0] + (1.0f - coeff) * detPk;
                    bandEnv[b][1] = bandEnv[b][0];

                    const float sq = 0.5f * (bL[b] * bL[b] + bR[b] * bR[b]);
                    bandRmsSq[b][0] += bandRmsCoeff * (sq - bandRmsSq[b][0]);
                    bandRmsSq[b][1]  = bandRmsSq[b][0];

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

            const float inEnergy   = 0.5f * (inL * inL + inR * inR);
            const float postEnergy = 0.5f * (compL * compL + compR * compR);
            lPreRms  += agcRmsCoeff * (inEnergy   - lPreRms);
            lPostRms += agcRmsCoeff * (postEnergy - lPostRms);

            const float preRms = std::sqrt (std::max (0.0f, lPreRms));
            if (preRms > 0.0063f)
            {
                const float postRms  = std::sqrt (std::max (0.0f, lPostRms));
                const float ratioDb  = AnalogDspFast::fastGainToDb ((preRms + 1.0e-6f) / (postRms + 1.0e-6f)) + 0.4f;
                const float wantTrim = std::clamp (ratioDb, -2.5f, 12.5f);
                lTrimDb += agcSmCoeff * (wantTrim - lTrimDb);
            }

            const float trimLin = AnalogDspFast::fastDbToGain (lTrimDb);
            L[i] = inL * dryMix + (compL * trimLin) * wetMix;
            R[i] = inR * dryMix + (compR * trimLin) * wetMix;

            if (maxBandGr > maxGr) maxGr = maxBandGr;
        }

        preRmsSq   = lPreRms;
        postRmsSq  = lPostRms;
        autoTrimDb = lTrimDb;
        frameMaxGr = maxGr;
    }

    inline void processParallelPunchBlock (float* L, float* R, int numSamples, float amount) noexcept
    {
        if (amount <= 0.001f || numSamples <= 0) return;

        float lEnv = parEnv;
        const float lAtk = parAtk, lRel = parRel;

        for (int i = 0; i < numSamples; ++i)
        {
            const float xL = L[i], xR = R[i];
            const float det = std::max (std::abs (xL), std::abs (xR));
            const float c = (det > lEnv) ? lAtk : lRel;
            lEnv = c * lEnv + (1.0f - c) * det;

            const float db   = AnalogDspFast::fastGainToDb (lEnv + 1.0e-6f);
            const float over = std::max (0.0f, db + 24.0f);
            const float grDb = over * 0.90f;
            const float gLin = AnalogDspFast::fastDbToGain (-grDb + 5.5f);

            const float pL = AnalogDspFast::fastTanh (xL * gLin * 0.92f) * (1.0f / 0.92f);
            const float pR = AnalogDspFast::fastTanh (xR * gLin * 0.92f) * (1.0f / 0.92f);
            L[i] = xL + (pL - xL) * amount;
            R[i] = xR + (pR - xR) * amount;
        }

        parEnv = lEnv;
    }

    void publishGr (float maxGr) noexcept { gainReductionDb.store (std::clamp (maxGr, 0.0f, 24.0f), std::memory_order_relaxed); }
    float getGainReductionDb() const { return gainReductionDb.load (std::memory_order_relaxed); }

private:
    inline void processModernVcaBlock (float* L, float* R, int numSamples, float wetMix, float& frameMaxGr) noexcept
    {
        constexpr float slope  = 1.0f - 1.0f / 4.0f;
        constexpr float kneeDb = 5.0f;
        const float makeupLin  = AnalogDspFast::fastDbToGain (std::clamp ((-threshDb - 10.0f) * 0.34f, 0.0f, 9.5f));
        const float dryMix     = 1.0f - wetMix;
        const bool doSc        = scFilterOn;
        const bool doLink      = stereoLinked;
        const float lAtk = vcaAtk, lRelF = vcaRel, lRelS = vcaRelSlow, lTh = threshDb;

        float env0 = vcaEnv[0], env1 = vcaEnv[1];
        float sEnv0 = vcaSlowEnv[0], sEnv1 = vcaSlowEnv[1];
        float maxGr = frameMaxGr;

        // Auto-Release dual tipo SSL G-Bus: rapido en picos breves (68 ms) + memoria musical sostenida (280 ms)
        auto calcGr = [lAtk, lRelF, lRelS, lTh] (float& envF, float& envS, float level) noexcept -> float
        {
            envF = ((level > envF) ? lAtk : lRelF) * envF + (1.0f - ((level > envF) ? lAtk : lRelF)) * level;
            envS = ((level > envS) ? lAtk : lRelS) * envS + (1.0f - ((level > envS) ? lAtk : lRelS)) * level;
            const float effEnv = std::max (envF, envS * 0.86f);

            const float db   = AnalogDspFast::fastGainToDb (effEnv + 1.0e-6f);
            const float diff = db - lTh;
            float over = 0.0f;
            if (2.0f * diff >= -kneeDb)
            {
                if (2.0f * std::abs (diff) <= kneeDb)
                    over = (diff + kneeDb * 0.5f) * (diff + kneeDb * 0.5f) / (2.0f * kneeDb);
                else
                    over = diff;
            }
            return over * slope;
        };

        for (int i = 0; i < numSamples; ++i)
        {
            const float inL = L[i], inR = R[i];
            const float detL = doSc ? scHpf.processSample (0, inL) : inL;
            const float detR = doSc ? scHpf.processSample (1, inR) : inR;

            float grL = 0.0f, grR = 0.0f;
            if (doLink)
            {
                grL = grR = calcGr (env0, sEnv0, std::max (std::abs (detL), std::abs (detR)));
                env1  = env0;
                sEnv1 = sEnv0;
            }
            else
            {
                grL = calcGr (env0, sEnv0, std::abs (detL));
                grR = calcGr (env1, sEnv1, std::abs (detR));
            }

            // Etapa de salida VCA/transformador constante (peso y presencia incluso a 0-1 dB GR)
            float compL = inL * AnalogDspFast::fastDbToGain (-grL) * makeupLin;
            float compR = inR * AnalogDspFast::fastDbToGain (-grR) * makeupLin;
            const float stageDrv = 1.06f + std::clamp (0.5f * (grL + grR) * 0.025f, 0.0f, 0.28f);
            compL = AnalogDspFast::fastTanh (compL * stageDrv) / stageDrv;
            compR = AnalogDspFast::fastTanh (compR * stageDrv) / stageDrv;

            L[i] = inL * dryMix + compL * wetMix;
            R[i] = inR * dryMix + compR * wetMix;

            const float m = std::max (grL, grR);
            if (m > maxGr) maxGr = m;
        }

        vcaEnv[0] = env0;
        vcaEnv[1] = env1;
        vcaSlowEnv[0] = sEnv0;
        vcaSlowEnv[1] = sEnv1;
        frameMaxGr = maxGr;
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

    float vcaAtk = 0.98f, vcaRel = 0.999f, vcaRelSlow = 0.9996f;
    std::array<float, 2> vcaEnv     { 0.0f, 0.0f };
    std::array<float, 2> vcaSlowEnv { 0.0f, 0.0f };
    float parAtk = 0.95f, parRel = 0.998f, parEnv = 0.0f;
    std::atomic<float> gainReductionDb { 0.0f };
};

//==============================================================================
// ModernConsoleChain v2.0 (2x HQ Inteligente — Bloques en registros CPU)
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

        eqHigh2x.prepare (osRate);
        eqHigh1x.prepare (baseSampleRate);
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
        eqHigh2x.reset(); eqHigh1x.reset();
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
        eqLin1x.updateParameters  (eqModel, hpfHz, lowFreqIdx, lowDb, midFreqIdx, midDb, highFreqIdx, highDb);
        eqHigh2x.updateParameters (eqModel, highFreqIdx, highDb);
        eqHigh1x.updateParameters (eqModel, highFreqIdx, highDb);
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
            eqHigh2x.reset(); eqHigh1x.reset();
            ep1Sat2x.reset(); ep1Sat1x.reset();
            air2x.reset();    air1x.reset();
            lastHqActive = s.hqOversampling;
        }

        const bool preampActive   = (s.glueDrive > 0.003f);
        const bool eqHighActive   = s.eqOn && eqHigh2x.isActive();
        const bool airActive      = s.eqOn && (currentAirAmt > 0.002f);
        const bool parallelActive = s.parallelOn && (s.parallelAmount > 0.001f);
        const bool compBeforeEq   = (s.routingOrder == 1);

        const int n = buffer.getNumSamples();
        auto* ptrL = buffer.getWritePointer (0);
        auto* ptrR = buffer.getWritePointer (1);

        auto runEqLinear1x = [&] ()
        {
            if (s.eqOn)
                eqLin1x.processStereoBlock (ptrL, ptrR, n);
        };

        auto runEp1Linear1x = [&] ()
        {
            if (preampActive)
                ep1Lin1x.processStereoBlock (ptrL, ptrR, n);
        };

        auto runDynamics1x = [&] ()
        {
            if (! (s.compOn || parallelActive))
            {
                activeGrDb.store (0.0f, std::memory_order_relaxed);
                return;
            }
            float maxGr = 0.0f;
            if (s.compOn)
                dyn1x.processStereoBlock (ptrL, ptrR, n, s.compMix, maxGr);
            if (parallelActive)
                dyn1x.processParallelPunchBlock (ptrL, ptrR, n, s.parallelAmount);
            dyn1x.publishGr (maxGr);
            activeGrDb.store (maxGr, std::memory_order_relaxed);
        };

        auto runNonlinearStage = [&] ()
        {
            if (! (eqHighActive || preampActive || airActive))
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
                    const size_t len = bypassDelayL.size();
                    for (int i = 0; i < n; ++i)
                    {
                        const size_t readPos = (bypassWritePos + len - static_cast<size_t> (bypassLatencySamples)) % len;
                        bypassDelayL[bypassWritePos] = ptrL[i];
                        bypassDelayR[bypassWritePos] = ptrR[i];
                        ptrL[i] = bypassDelayL[readPos];
                        ptrR[i] = bypassDelayR[readPos];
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

                // Banda aguda 10/12/16 kHz a 2x HQ (cero cramping analogico) antes de EP-1 Sat y Fresh Air
                if (eqHighActive)
                    eqHigh2x.processStereoBlock (uL, uR, static_cast<int> (upN));
                if (preampActive)
                    ep1Sat2x.processStereoBlock (uL, uR, upN, s.preampCircuit, s.glueDrive);
                if (airActive)
                    air2x.processStereoBlock (uL, uR, upN, currentAirAmt);

                oversampling.processSamplesDown (block);
            }
            else
            {
                const auto uN = static_cast<size_t> (n);
                if (eqHighActive)
                    eqHigh1x.processStereoBlock (ptrL, ptrR, n);
                if (preampActive)
                    ep1Sat1x.processStereoBlock (ptrL, ptrR, uN, s.preampCircuit, s.glueDrive);
                if (airActive)
                    air1x.processStereoBlock (ptrL, ptrR, uN, currentAirAmt);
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

        // Micro-crosstalk inductivo de consola analogica (-62 dB) + tolerancia de bus L/R (+-0.06 dB)
        if (preampActive || s.eqOn || s.compOn)
        {
            constexpr float xtalk = 0.00079f; // -62 dB
            constexpr float keep  = 1.0f - xtalk;
            constexpr float trimL = 1.0069f;  // +0.06 dB
            constexpr float trimR = 0.9931f;  // -0.06 dB
            for (int i = 0; i < n; ++i)
            {
                const float oL = ptrL[i];
                const float oR = ptrR[i];
                ptrL[i] = (oL * keep + oR * xtalk) * trimL;
                ptrR[i] = (oR * keep + oL * xtalk) * trimR;
            }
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
    ModernEqHighStage eqHigh2x, eqHigh1x;
    ModernDynamicsStage dyn1x;

    EP1NonlinearStage ep1Sat2x, ep1Sat1x;
    FreshAirExciterStage air2x, air1x;

    float currentAirAmt = 0.0f;
    bool hqInitialized = false;
    bool lastHqActive = true;
    std::atomic<float> activeGrDb { 0.0f };
};
