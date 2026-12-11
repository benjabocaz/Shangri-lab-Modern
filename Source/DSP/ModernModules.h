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
// Filtro Biquad Estereo (v2.3 — Bloques estereo y monocanal en registros CPU)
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

    inline void processChannelBlock (int ch, float* data, int numSamples) noexcept
    {
        if (! active) return;
        const auto c = static_cast<size_t> (ch & 1);
        const float lb0 = b0, lb1 = b1, lb2 = b2, la1 = a1, la2 = a2;
        float lz1 = z1[c], lz2 = z2[c];

        for (int i = 0; i < numSamples; ++i)
        {
            const float x = data[i];
            const float y = lb0 * x + lz1;
            lz1 = lb1 * x - la1 * y + lz2;
            lz2 = lb2 * x - la2 * y;
            data[i] = y;
        }

        z1[c] = lz1;
        z2[c] = lz2;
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
            processChannelBlock (0, buffer.getWritePointer (0), numSamples);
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
// Filtro TPT State Variable Filter (v2.3 — Bloques Stereo y Mono en registros CPU)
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

    inline void processMonoBlock (float* buf, int numSamples) noexcept
    {
        if (! active) return;

        const float la1 = a1, la2 = a2, la3 = a3;
        const float lm0 = m0, lm1 = m1, lm2 = m2;
        float ic1 = ic1eq[0], ic2 = ic2eq[0];

        if (! thirdOrderHp)
        {
            for (int i = 0; i < numSamples; ++i)
            {
                const float v0 = buf[i];
                const float v3 = v0 - ic2;
                const float v1 = la1 * ic1 + la2 * v3;
                const float v2 = ic2 + la2 * ic1 + la3 * v3;
                ic1 = 2.0f * v1 - ic1;
                ic2 = 2.0f * v2 - ic2;
                buf[i] = lm0 * v0 + lm1 * v1 + lm2 * v2;
            }
        }
        else
        {
            const float lhp1 = hp1Coeff;
            float hp = hp1State[0];
            for (int i = 0; i < numSamples; ++i)
            {
                const float v0 = buf[i];
                const float v3 = v0 - ic2;
                const float v1 = la1 * ic1 + la2 * v3;
                const float v2 = ic2 + la2 * ic1 + la3 * v3;
                ic1 = 2.0f * v1 - ic1;
                ic2 = 2.0f * v2 - ic2;
                const float out = lm0 * v0 + lm1 * v1 + lm2 * v2;
                const float lp  = hp + lhp1 * (out - hp);
                hp = 2.0f * lp - hp;
                buf[i] = out - lp;
            }
            hp1State[0] = hp;
        }

        ic1eq[0] = ic1;
        ic2eq[0] = ic2;
    }

    inline void processStereoBlock (float* L, float* R, int numSamples) noexcept
    {
        if (! active) return;

        const float la1 = a1, la2 = a2, la3 = a3;
        const float lm0 = m0, lm1 = m1, lm2 = m2;
        float ic1L = ic1eq[0], ic2L = ic2eq[0];
        float ic1R = ic1eq[1], ic2R = ic2eq[1];

        if (! thirdOrderHp)
        {
            for (int i = 0; i < numSamples; ++i)
            {
                const float v0L = L[i];
                const float v3L = v0L - ic2L;
                const float v1L = la1 * ic1L + la2 * v3L;
                const float v2L = ic2L + la2 * ic1L + la3 * v3L;
                ic1L = 2.0f * v1L - ic1L;
                ic2L = 2.0f * v2L - ic2L;
                L[i] = lm0 * v0L + lm1 * v1L + lm2 * v2L;

                const float v0R = R[i];
                const float v3R = v0R - ic2R;
                const float v1R = la1 * ic1R + la2 * v3R;
                const float v2R = ic2R + la2 * ic1R + la3 * v3R;
                ic1R = 2.0f * v1R - ic1R;
                ic2R = 2.0f * v2R - ic2R;
                R[i] = lm0 * v0R + lm1 * v1R + lm2 * v2R;
            }
        }
        else
        {
            const float lhp1 = hp1Coeff;
            float hpL = hp1State[0], hpR = hp1State[1];
            for (int i = 0; i < numSamples; ++i)
            {
                const float v0L = L[i];
                const float v3L = v0L - ic2L;
                const float v1L = la1 * ic1L + la2 * v3L;
                const float v2L = ic2L + la2 * ic1L + la3 * v3L;
                ic1L = 2.0f * v1L - ic1L;
                ic2L = 2.0f * v2L - ic2L;
                float outL = lm0 * v0L + lm1 * v1L + lm2 * v2L;
                const float lpL = hpL + lhp1 * (outL - hpL);
                hpL = 2.0f * lpL - hpL;
                L[i] = outL - lpL;

                const float v0R = R[i];
                const float v3R = v0R - ic2R;
                const float v1R = la1 * ic1R + la2 * v3R;
                const float v2R = ic2R + la2 * ic1R + la3 * v3R;
                ic1R = 2.0f * v1R - ic1R;
                ic2R = 2.0f * v2R - ic2R;
                float outR = lm0 * v0R + lm1 * v1R + lm2 * v2R;
                const float lpR = hpR + lhp1 * (outR - hpR);
                hpR = 2.0f * lpR - hpR;
                R[i] = outR - lpR;
            }
            hp1State[0] = hpL;
            hp1State[1] = hpR;
        }

        ic1eq[0] = ic1L; ic2eq[0] = ic2L;
        ic1eq[1] = ic1R; ic2eq[1] = ic2R;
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
// EP-1 GLUE & 7-PREAMP ENGINE v2.4 (Curva sedosa progresiva + Headroom limpio!)
// 0: EP-1 Glue + Low Rec | 1: EP-1 Pure (0ms) | 2: Modern Clean (SS)
// 3: Hi-Fi Tube | 4: Neve Class-A | 5: Pultec 12AX7 | 6: API 2520
//==============================================================================
class EP1LinearStage
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        lowRecSplit.prepare (sr, 200.0f);
        lowRecSubHpf.prepare (sr);
        lowRecSubHpf.setHighPass (30.0f, 0.7071f);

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
        const int c = std::clamp (circuit, 0, 6);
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

        // Curva progresiva sedosa: 0.00..0.40 = pegamento sutil y limpio; >0.60 = caracter notorio
        const float gc = g * (0.45f + 0.55f * g);
        ep1OutTrim = 1.0f;

        if (c == 0) // EP-1 Glue + Low Rec
        {
            anyActive = true;
            useHeadAllPass = true;
            useLowRecSplit = true;
            ep1OutTrim = 1.0f - 0.14f * gc;
            ep1MidFocus.setPeak  (1450.0f, 2.8f * gc, 0.80f);
            ep1PresFocus.setPeak (3400.0f, 1.7f * gc, 1.05f);
            ep1TapeLpf.setLowPass (juce::jmap (gc, 0.0f, 1.0f, 21000.0f, 11800.0f), 0.7071f);
        }
        else if (c == 1) // EP-1 Pure (0ms)
        {
            anyActive = true;
            useHeadAllPass = true;
            ep1OutTrim = 1.0f - 0.14f * gc;
            ep1Hpf.setHighPass    (juce::jmap (gc, 0.0f, 1.0f, 28.0f, 195.0f), 0.7071f);
            ep1LowDip.setLowShelf (240.0f, -4.0f * gc);
            ep1MidFocus.setPeak   (1450.0f, 2.8f * gc, 0.80f);
            ep1PresFocus.setPeak  (3400.0f, 1.7f * gc, 1.05f);
            ep1TapeLpf.setLowPass (juce::jmap (gc, 0.0f, 1.0f, 21000.0f, 11800.0f), 0.7071f);
        }
        else if (c == 2) // Modern Clean (SS)
        {
            anyActive = true;
            ep1LowRecover.setLowShelf (85.0f, 0.55f * gc);
            ep1PresFocus.setPeak      (3100.0f, 0.65f * gc, 0.90f);
        }
        else if (c == 3) // Hi-Fi Tube
        {
            anyActive = true;
            ep1LowRecover.setLowShelf (105.0f, 0.90f * gc);
            ep1TapeLpf.setHighShelf   (11500.0f, 0.95f * gc);
        }
        else if (c == 4) // Neve Class-A (de Studios)
        {
            anyActive = true;
            ep1LowRecover.setLowShelf (110.0f, 1.10f * gc);
            ep1TapeLpf.setHighShelf   (14500.0f, -0.75f * gc);
        }
        else if (c == 5) // Pultec 12AX7 (de Studios)
        {
            anyActive = true;
            ep1LowRecover.setLowShelf (72.0f, 0.95f * gc);
            ep1TapeLpf.setHighShelf   (12000.0f, 0.85f * gc);
        }
        else // 6: API 2520 (de Studios)
        {
            anyActive = true;
            ep1MidFocus.setPeak (1750.0f, 1.25f * gc, 0.85f);
            ep1LowDip.setLowShelf (48.0f, -0.45f * gc);
        }
    }

    inline void processStereoBlock (float* L, float* R, int numSamples) noexcept
    {
        if (! anyActive || numSamples <= 0) return;

        const float lApC  = ep1ApCoeff;
        const float lTrim = ep1OutTrim;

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
        dcCoeff       = std::exp (-juce::MathConstants<float>::twoPi * 5.0f / fs);
        fluxCoeff     = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 85.0f / fs);
        hystCoeff     = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 300.0f / fs);
        sagAtkCoeff   = 1.0f - std::exp (-1.0f / (0.0030f * fs));
        sagRelCoeff   = 1.0f - std::exp (-1.0f / (0.0550f * fs));
        slewScale     = fs / 44100.0f;
        invSlewScale  = 44100.0f / fs;
        reset();
    }

    void reset()
    {
        dcIn.fill (0.0f);
        dcOut.fill (0.0f);
        fluxState.fill (0.0f);
        hystState.fill (0.0f);
        sagEnv.fill (0.0f);
        slewState.fill (0.0f);
    }

    void processStereoBlock (float* L, float* R, size_t numSamples, int circuit, float glueAmount) noexcept
    {
        const float g = std::clamp (glueAmount, 0.0f, 1.0f);
        if (g <= 0.003f || numSamples == 0) return;

        // Curva progresiva sedosa: cero distorsion accidental a 0.20..0.35!
        const float gc = g * (0.40f + 0.60f * g);
        const float lDcC = dcCoeff;
        float* ptrs[2] { L, R };

        if (circuit == 0 || circuit == 1) // EP-1 Tape / Preamp Glue (limpio y compacto)
        {
            const float pre   = 0.22f + gc * 0.28f;
            const float bias  = 0.018f * gc;
            const float bTanh = AnalogDspFast::fastTanh (bias);
            const float invPS = 1.0f / (pre * std::max (0.25f, 1.0f - bTanh * bTanh));

            for (size_t c = 0; c < 2; ++c)
            {
                float* data = ptrs[c];
                float lIn = dcIn[c], lOut = dcOut[c];
                for (size_t i = 0; i < numSamples; ++i)
                {
                    const float y  = (AnalogDspFast::fastTanh (data[i] * pre + bias) - bTanh) * invPS;
                    const float dc = y - lIn + lDcC * lOut;
                    lIn = y; lOut = dc;
                    data[i] = dc;
                }
                dcIn[c] = lIn; dcOut[c] = lOut;
            }
        }
        else if (circuit == 2) // Modern Clean (SS) — ultra transparente con sheen sutil
        {
            const float pre    = 1.0f + gc * 1.10f;
            const float invPre = 1.0f / pre;

            for (size_t c = 0; c < 2; ++c)
            {
                float* data = ptrs[c];
                float lIn = dcIn[c], lOut = dcOut[c];
                for (size_t i = 0; i < numSamples; ++i)
                {
                    const float xIn = data[i] * pre;
                    const float y   = (xIn / std::sqrt (1.0f + 0.34f * xIn * xIn)) * invPre;
                    const float dc  = y - lIn + lDcC * lOut;
                    lIn = y; lOut = dc;
                    data[i] = dc;
                }
                dcIn[c] = lIn; dcOut[c] = lOut;
            }
        }
        else if (circuit == 3) // Hi-Fi Tube — armonico par dulce y sedoso
        {
            const float pre   = 1.0f + gc * 1.35f;
            const float bias  = 0.14f * gc;
            const float bTanh = AnalogDspFast::fastTanh (bias);
            const float invPS = 1.0f / (pre * std::max (0.25f, 1.0f - bTanh * bTanh));

            for (size_t c = 0; c < 2; ++c)
            {
                float* data = ptrs[c];
                float lIn = dcIn[c], lOut = dcOut[c];
                for (size_t i = 0; i < numSamples; ++i)
                {
                    const float y  = (AnalogDspFast::fastTanh (data[i] * pre + bias) - bTanh) * invPS;
                    const float dc = y - lIn + lDcC * lOut;
                    lIn = y; lOut = dc;
                    data[i] = dc;
                }
                dcIn[c] = lIn; dcOut[c] = lOut;
            }
        }
        else if (circuit == 4) // Neve Class-A (de Studios — transformador Marinair sedoso)
        {
            const float pre      = 1.0f + gc * 1.45f;
            const float invPre   = 1.0f / pre;
            const float fluxAdd  = 0.095f * gc;
            const float magMul   = 1.0f + gc * 1.20f;
            const float invFlux  = 1.0f / (1.0f + gc * 1.05f);
            const float bias0    = 0.11f * gc;
            const float biasSag  = 0.03f * gc;

            for (size_t c = 0; c < 2; ++c)
            {
                float* data = ptrs[c];
                float lFlux = fluxState[c], lHyst = hystState[c], lSag = sagEnv[c];
                float lIn = dcIn[c], lOut = dcOut[c];
                for (size_t i = 0; i < numSamples; ++i)
                {
                    const float x = data[i];
                    const float ax = std::abs (x);
                    lSag  += ((ax > lSag) ? sagAtkCoeff : sagRelCoeff) * (ax - lSag);
                    lFlux += fluxCoeff * (x - lFlux);
                    const float satFlux = AnalogDspFast::fastTanh (lFlux * magMul) * invFlux;
                    lHyst += hystCoeff * (satFlux - lHyst);
                    const float coreFlux = 0.65f * satFlux + 0.35f * lHyst;

                    const float bias  = bias0 + biasSag * lSag;
                    const float bTanh = AnalogDspFast::fastTanh (bias);
                    const float slope = std::max (0.25f, 1.0f - bTanh * bTanh);
                    const float y     = (AnalogDspFast::fastTanh ((x + coreFlux * fluxAdd) * pre + bias) - bTanh) * (invPre / slope);
                    const float dc    = y - lIn + lDcC * lOut;
                    lIn = y; lOut = dc;
                    data[i] = dc;
                }
                fluxState[c] = lFlux; hystState[c] = lHyst; sagEnv[c] = lSag;
                dcIn[c] = lIn; dcOut[c] = lOut;
            }
        }
        else if (circuit == 5) // Pultec 12AX7 (de Studios — valvula calida con sag suave)
        {
            const float preBase = 1.0f + gc * 1.50f;
            const float sagMul  = 0.22f * gc;
            const float fluxAdd = 0.08f * gc;
            const float magMul  = 1.0f + gc * 1.10f;
            const float invFlux = 1.0f / (1.0f + gc * 0.95f);
            const float bias    = 0.16f * gc;
            const float bTanh   = AnalogDspFast::fastTanh (bias);
            const float invS    = 1.0f / std::max (0.25f, 1.0f - bTanh * bTanh);

            for (size_t c = 0; c < 2; ++c)
            {
                float* data = ptrs[c];
                float lFlux = fluxState[c], lHyst = hystState[c], lSag = sagEnv[c];
                float lIn = dcIn[c], lOut = dcOut[c];
                for (size_t i = 0; i < numSamples; ++i)
                {
                    const float x = data[i];
                    const float ax = std::abs (x);
                    lSag  += ((ax > lSag) ? sagAtkCoeff : sagRelCoeff) * (ax - lSag);
                    lFlux += fluxCoeff * (x - lFlux);
                    const float satFlux = AnalogDspFast::fastTanh (lFlux * magMul) * invFlux;
                    lHyst += hystCoeff * (satFlux - lHyst);
                    const float coreFlux = 0.65f * satFlux + 0.35f * lHyst;

                    const float pre = preBase / (1.0f + lSag * sagMul);
                    const float y   = (AnalogDspFast::fastTanh ((x + coreFlux * fluxAdd) * pre + bias) - bTanh) * (invS / pre);
                    const float dc  = y - lIn + lDcC * lOut;
                    lIn = y; lOut = dc;
                    data[i] = dc;
                }
                fluxState[c] = lFlux; hystState[c] = lHyst; sagEnv[c] = lSag;
                dcIn[c] = lIn; dcOut[c] = lOut;
            }
        }
        else // 6: API 2520 (de Studios — op-amp discreto punchy y limpio)
        {
            const float pre        = 1.0f + gc * 1.55f;
            const float invPre     = 1.0f / pre;
            const float maxSlew    = juce::jmap (gc, 0.0f, 1.0f, 0.85f, 0.32f);
            const float slewInMul  = slewScale / maxSlew;
            const float slewOutMul = maxSlew * invSlewScale;

            for (size_t c = 0; c < 2; ++c)
            {
                float* data = ptrs[c];
                float lSlew = slewState[c], lIn = dcIn[c], lOut = dcOut[c];
                for (size_t i = 0; i < numSamples; ++i)
                {
                    const float x     = data[i];
                    const float delta = x - lSlew;
                    lSlew += AnalogDspFast::fastTanh (delta * slewInMul) * slewOutMul;
                    const float xIn   = lSlew * pre;
                    const float y     = (xIn / std::sqrt (1.0f + 0.52f * xIn * xIn)) * invPre;
                    const float dc    = y - lIn + lDcC * lOut;
                    lIn = y; lOut = dc;
                    data[i] = dc;
                }
                slewState[c] = lSlew;
                dcIn[c] = lIn; dcOut[c] = lOut;
            }
        }
    }

private:
    float dcCoeff = 0.9996f, fluxCoeff = 0.01f, hystCoeff = 0.02f;
    float sagAtkCoeff = 0.004f, sagRelCoeff = 0.0003f;
    float slewScale = 1.0f, invSlewScale = 1.0f;
    std::array<float, 2> dcIn { 0.0f, 0.0f }, dcOut { 0.0f, 0.0f };
    std::array<float, 2> fluxState { 0.0f, 0.0f }, hystState { 0.0f, 0.0f };
    std::array<float, 2> sagEnv { 0.0f, 0.0f }, slewState { 0.0f, 0.0f };
};

//==============================================================================
// FreshAirExciterStage v2.4 (Seda pura estilo Maag Air Band + Dolby A — 0 Fizz!)
// - High-shelf sedoso 11.5 kHz + banda de aire 17.5 kHz con nivelador optico suave
// - De-esser protector en 6.8 kHz (levanta aire entre silabas, doma "S" al instante)
// - Micro 2do armonico puro (> 9.5 kHz) sin overdrive rasposo en medios-agudos
//==============================================================================
class FreshAirExciterStage
{
public:
    void prepare (double sampleRate)
    {
        const double sr = sampleRate > 0.0 ? sampleRate : 88200.0;
        const float fs = static_cast<float> (sr);

        silkHp.prepare (sr);      silkHp.setHighPass     (9600.0f, 0.62f);
        ultraAirHp.prepare (sr);  ultraAirHp.setHighPass (15200.0f, 0.60f);
        harmFeedBp.prepare (sr);  harmFeedBp.setBandPass (5200.0f, 0.85f);
        harmOutHp.prepare (sr);   harmOutHp.setHighPass  (9800.0f, 0.7071f);
        silkLpf.prepare (sr);     silkLpf.setLowPass     (20500.0f, 0.65f);
        sibGuardBp.prepare (sr);  sibGuardBp.setBandPass (6800.0f, 1.50f);

        sibAtkCoeff = 1.0f - std::exp (-1.0f / (0.0010f * fs));
        sibRelCoeff = 1.0f - std::exp (-1.0f / (0.0280f * fs));
        refAtkCoeff = 1.0f - std::exp (-1.0f / (0.0045f * fs));
        refRelCoeff = 1.0f - std::exp (-1.0f / (0.0600f * fs));
        airAtkCoeff = 1.0f - std::exp (-1.0f / (0.0025f * fs));
        airRelCoeff = 1.0f - std::exp (-1.0f / (0.0480f * fs));

        reset();
    }

    void reset()
    {
        silkHp.reset(); ultraAirHp.reset();
        harmFeedBp.reset(); harmOutHp.reset();
        silkLpf.reset(); sibGuardBp.reset();
        sibEnv.fill (0.0f);
        refEnv.fill (0.0f);
        hiAirEnv.fill (0.0f);
    }

    void processStereoBlock (float* L, float* R, size_t numSamples, float airAmount) noexcept
    {
        const float a = std::clamp (airAmount, 0.0f, 1.0f);
        if (a <= 0.002f || numSamples == 0) return;

        // Curva sedosa musical (equivale aprox. a 0..+6.5 dB de aire sedoso sin fatiga)
        const float curve     = a * (0.55f + 0.45f * a);
        const float silkGain  = curve * 0.92f;
        const float ultraGain = curve * 0.68f;
        const float harmGain  = curve * 0.22f;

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

                // Banda principal de seda (> 9.6 kHz) + ultra-aire (> 15.2 kHz)
                const float rawSilk  = silkHp.processSample (ch, x);
                const float rawUltra = ultraAirHp.processSample (ch, x);

                // Nivelador dinamico suave estilo Dolby A: levanta aire sutil sin estridencia en picos
                const float absHi = std::abs (rawSilk);
                lHi += ((absHi > lHi) ? airAtkCoeff : airRelCoeff) * (absHi - lHi);
                const float dolbyLift = 1.16f / (1.0f + lHi * 4.5f);

                // 2do armonico puro ultra-limpio (x^2 filtrado > 9.8 kHz, sin distorsion impar!)
                const float feed = std::clamp (harmFeedBp.processSample (ch, x), -0.9f, 0.9f);
                const float evenHarm = harmOutHp.processSample (ch, feed * feed * 1.45f);

                // Guardia de sibilancia 6.8 kHz (agacha aire cuando entra una "S" filosa)
                const float sibSig = std::abs (sibGuardBp.processSample (ch, x));
                lSib += ((sibSig > lSib) ? sibAtkCoeff : sibRelCoeff) * (sibSig - lSib);
                const float sibOver = std::max (0.0f, lSib - (0.014f + lRef * 0.18f));
                const float sibDuck = std::clamp (1.0f / (1.0f + sibOver * 18.0f), 0.38f, 1.0f);

                const float airSum = ((rawSilk * silkGain + rawUltra * ultraGain) * dolbyLift
                                     + evenHarm * harmGain) * sibDuck;
                data[i] = x + silkLpf.processSample (ch, airSum);
            }

            refEnv[c] = lRef; hiAirEnv[c] = lHi; sibEnv[c] = lSib;
        }
    }

private:
    float sibAtkCoeff = 0.02f, sibRelCoeff = 0.001f;
    float refAtkCoeff = 0.006f, refRelCoeff = 0.0004f;
    float airAtkCoeff = 0.008f, airRelCoeff = 0.0005f;
    StereoBiquad silkHp, ultraAirHp, harmFeedBp, harmOutHp, silkLpf, sibGuardBp;
    std::array<float, 2> sibEnv { 0.0f, 0.0f };
    std::array<float, 2> refEnv { 0.0f, 0.0f };
    std::array<float, 2> hiAirEnv { 0.0f, 0.0f };
};

//==============================================================================
// ModernWeightStage v2.4 (Sub-Armonicos limpios tipo RBass / MaxxBass — 0 Barro!)
// - Aisla < 115 Hz via LR2, genera 2do + 3er armonico enfocado en 70..230 Hz
// - Gate por envolvente: 0 ruido en silencios, suma paralela respetando fase sub!
//==============================================================================
class ModernWeightStage
{
public:
    void prepare (double sampleRate)
    {
        const double sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        subSplit.prepare (sr, 115.0f);
        harmHpf.prepare (sr); harmHpf.setHighPass (68.0f, 0.72f);
        harmLpf.prepare (sr); harmLpf.setLowPass  (235.0f, 0.72f);
        mudDip.prepare (sr);  mudDip.setPeak      (300.0f, -2.6f, 1.15f);

        envAtk = 1.0f - std::exp (-1.0f / (0.006f * fs));
        envRel = 1.0f - std::exp (-1.0f / (0.075f * fs));
        dcCoeff = std::exp (-juce::MathConstants<float>::twoPi * 18.0f / fs);
        reset();
    }

    void reset()
    {
        subSplit.reset();
        harmHpf.reset(); harmLpf.reset(); mudDip.reset();
        subEnv.fill (0.0f);
        dcIn.fill (0.0f);
        dcOut.fill (0.0f);
    }

    void processStereoBlock (float* L, float* R, int numSamples, float weightAmount) noexcept
    {
        const float w = std::clamp (weightAmount, 0.0f, 1.0f);
        if (w <= 0.002f || numSamples <= 0) return;

        const float curve = w * (0.60f + 0.40f * w);
        const float harmBlend = curve * 0.72f;
        const float subTight  = curve * 0.14f;
        const float lAtk = envAtk, lRel = envRel, lDc = dcCoeff;

        float* ptrs[2] { L, R };
        for (size_t c = 0; c < 2; ++c)
        {
            const int ch = static_cast<int> (c);
            float* data = ptrs[c];
            float lEnv = subEnv[c], lDcI = dcIn[c], lDcO = dcOut[c];

            for (int i = 0; i < numSamples; ++i)
            {
                const float x = data[i];
                float sub = 0.0f, hi = 0.0f;
                subSplit.processSample (ch, x, sub, hi);

                const float absSub = std::abs (sub);
                lEnv += ((absSub > lEnv) ? lAtk : lRel) * (absSub - lEnv);
                const float gate = std::clamp ((lEnv - 0.0025f) * 40.0f, 0.0f, 1.0f);

                // Generacion limpia de 2do armonico (sub^2) + 3er armonico suave (fastTanh)
                const float norm = std::clamp (0.28f / (lEnv + 0.040f), 1.0f, 3.8f);
                const float sN   = std::clamp (sub * norm, -1.2f, 1.2f);
                const float rawH = (0.58f * (sN * sN) + 0.42f * (AnalogDspFast::fastTanh (sN * 1.45f) - sN * 0.92f)) / norm;

                const float dcH = rawH - lDcI + lDc * lDcO;
                lDcI = rawH; lDcO = dcH;

                float shaped = mudDip.processSample (ch, harmLpf.processSample (ch, harmHpf.processSample (ch, dcH)));
                shaped *= gate * harmBlend;

                // Suma paralela sin tocar la fase del original (+ toque sutil de cuerpo sub)
                data[i] = x + shaped + sub * (subTight * gate);
            }

            subEnv[c] = lEnv; dcIn[c] = lDcI; dcOut[c] = lDcO;
        }
    }

private:
    LR2SplitStereo subSplit;
    StereoBiquad harmHpf, harmLpf, mudDip;
    float envAtk = 0.004f, envRel = 0.0003f, dcCoeff = 0.997f;
    std::array<float, 2> subEnv { 0.0f, 0.0f };
    std::array<float, 2> dcIn   { 0.0f, 0.0f };
    std::array<float, 2> dcOut  { 0.0f, 0.0f };
};

//==============================================================================
// Modelado de Gabinetes + FRFR Cab (v2.3 — Bloques en registros CPU + updateOffAxisOnly)
// 4: Guitar Mono | 5: Guitar Stereo | 6: Bass Amp | 7: Line/Direct | 8: FRFR Cab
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

        for (size_t ch = 0; ch < 2; ++ch)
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
        for (size_t ch = 0; ch < 2; ++ch)
        {
            hpf[ch].reset(); lpf1[ch].reset(); lpf2[ch].reset();
            boxRes[ch].reset(); cabBody[ch].reset();
            coneNotch1[ch].reset(); coneNotch2[ch].reset(); coneEdge[ch].reset();
        }
    }

    void configure (int sourceIdx, int subTypeIdx, float driveAmount, float offAxisNorm = 0.0f, bool stereoMode = false)
    {
        active = false;
        stereoSpreadAmount = 0.0f;
        isBassCab = false;
        isFrfr = false;
        keepStereo = false;
        configuredSrcIdx = sourceIdx;
        configuredSubIdx = std::clamp (subTypeIdx, 0, 3);
        cabDrive = std::clamp (driveAmount, 0.0f, 1.0f);

        for (size_t ch = 0; ch < 2; ++ch)
        {
            hpf[ch].setBypass(); lpf1[ch].setBypass(); lpf2[ch].setBypass();
            boxRes[ch].setBypass(); cabBody[ch].setBypass();
            coneNotch1[ch].setBypass(); coneNotch2[ch].setBypass(); coneEdge[ch].setBypass();
        }

        if (sourceIdx == 4)
        {
            active = true;
            for (size_t ch = 0; ch < 2; ++ch)
            {
                hpf[ch].setHighPass (84.0f, 0.85f);
                boxRes[ch].setPeak (118.0f, 3.0f, 2.1f);
                cabBody[ch].setPeak (480.0f, 1.8f, 1.15f);
                coneNotch1[ch].setPeak (1150.0f, -3.8f, 3.5f);
                coneNotch2[ch].setPeak (3150.0f, -3.0f, 4.0f);
            }
        }
        else if (sourceIdx == 5)
        {
            active = true;
            stereoSpreadAmount = 0.36f;

            hpf[0].setHighPass (80.0f, 0.84f);
            boxRes[0].setPeak (124.0f, 2.8f, 2.0f);
            cabBody[0].setPeak (540.0f, 1.6f, 1.1f);
            coneNotch1[0].setPeak (1280.0f, -3.6f, 3.6f);
            coneNotch2[0].setPeak (3400.0f, -2.8f, 4.2f);

            hpf[1].setHighPass (90.0f, 0.80f);
            boxRes[1].setPeak (108.0f, 3.2f, 1.9f);
            cabBody[1].setPeak (410.0f, 2.2f, 1.2f);
            coneNotch1[1].setPeak (980.0f, -3.2f, 3.3f);
            coneNotch2[1].setPeak (2850.0f, -3.2f, 3.8f);
        }
        else if (sourceIdx == 6)
        {
            active = true;
            isBassCab = true;
            for (size_t ch = 0; ch < 2; ++ch)
            {
                hpf[ch].setHighPass (32.0f, 0.85f);
                boxRes[ch].setPeak (66.0f, 3.2f, 1.35f);
                cabBody[ch].setPeak (780.0f, 2.2f, 1.35f);
                coneNotch1[ch].setPeak (360.0f, -2.4f, 2.1f);
                coneNotch2[ch].setPeak (1850.0f, -2.2f, 2.8f);
            }
        }
        else if (sourceIdx == 8) // FRFR Cab (0: Guitar 12" White, 1: Bass 15", 2: Studio Flat)
        {
            active = true;
            isFrfr = true;
            keepStereo = stereoMode;

            if (configuredSubIdx == 0)
            {
                for (size_t ch = 0; ch < 2; ++ch)
                {
                    hpf[ch].setHighPass (52.0f, 0.75f);
                    boxRes[ch].setPeak (112.0f, 1.8f, 1.30f);
                    cabBody[ch].setPeak (260.0f, -0.8f, 1.10f);
                    coneNotch1[ch].setPeak (2200.0f, -0.9f, 2.20f);
                }
            }
            else if (configuredSubIdx == 1)
            {
                isBassCab = true;
                for (size_t ch = 0; ch < 2; ++ch)
                {
                    hpf[ch].setHighPass (30.0f, 0.75f);
                    boxRes[ch].setPeak (74.0f, 2.2f, 1.35f);
                    cabBody[ch].setPeak (275.0f, -1.3f, 1.15f);
                    coneNotch1[ch].setPeak (1400.0f, -0.8f, 2.20f);
                }
            }
            else if (configuredSubIdx == 2)
            {
                for (size_t ch = 0; ch < 2; ++ch)
                {
                    hpf[ch].setHighPass (38.0f, 0.7071f);
                    boxRes[ch].setPeak (95.0f, 1.0f, 1.20f);
                }
            }
            else // 3: FRFR Studio (Wide 10" Coaxial)
            {
                for (size_t ch = 0; ch < 2; ++ch)
                {
                    hpf[ch].setHighPass (44.0f, 0.72f);
                    boxRes[ch].setPeak (88.0f, 1.3f, 1.25f);
                    cabBody[ch].setPeak (320.0f, -0.7f, 1.15f);
                }
            }
        }

        if (active)
            updateOffAxisOnly (offAxisNorm);
    }

    void updateOffAxisOnly (float offAxisNorm) noexcept
    {
        if (! active) return;
        const float offAx = std::clamp (offAxisNorm, 0.0f, 1.0f);
        const size_t numActiveCh = (stereoSpreadAmount > 0.001f || keepStereo) ? 2u : 1u;

        if (configuredSrcIdx == 4)
        {
            const float beamCut = juce::jmap (offAx, 0.0f, 1.0f, 5800.0f, 3600.0f);
            const float edgeDb  = juce::jmap (offAx, 0.0f, 1.0f, 2.6f, 0.5f);
            for (size_t ch = 0; ch < numActiveCh; ++ch)
            {
                coneEdge[ch].setPeak (2250.0f, edgeDb, 1.65f);
                lpf1[ch].setLowPass (beamCut, 0.82f);
                lpf2[ch].setLowPass (beamCut * 1.08f, 0.72f);
            }
        }
        else if (configuredSrcIdx == 5)
        {
            const float beamCutL = juce::jmap (offAx, 0.0f, 1.0f, 6200.0f, 3850.0f);
            const float beamCutR = juce::jmap (offAx, 0.0f, 1.0f, 5400.0f, 3400.0f);
            coneEdge[0].setPeak (2550.0f, juce::jmap (offAx, 0.0f, 1.0f, 2.8f, 0.7f), 1.70f);
            lpf1[0].setLowPass (beamCutL, 0.80f);
            lpf2[0].setLowPass (beamCutL * 1.08f, 0.72f);
            coneEdge[1].setPeak (1950.0f, juce::jmap (offAx, 0.0f, 1.0f, 2.4f, 0.5f), 1.55f);
            lpf1[1].setLowPass (beamCutR, 0.85f);
            lpf2[1].setLowPass (beamCutR * 1.10f, 0.74f);
        }
        else if (configuredSrcIdx == 6)
        {
            const float tweeterCut = juce::jmap (offAx, 0.0f, 1.0f, 4800.0f, 2900.0f);
            const float edgeDb = juce::jmap (offAx, 0.0f, 1.0f, 1.6f, -0.4f);
            for (size_t ch = 0; ch < numActiveCh; ++ch)
            {
                coneEdge[ch].setPeak (2600.0f, edgeDb, 1.6f);
                lpf1[ch].setLowPass (tweeterCut, 0.82f);
                lpf2[ch].setLowPass (tweeterCut * 1.12f, 0.72f);
            }
        }
        else if (configuredSrcIdx == 8)
        {
            if (configuredSubIdx == 0)
            {
                const float hfCut  = juce::jmap (offAx, 0.0f, 1.0f, 14800.0f, 8600.0f);
                const float edgeDb = juce::jmap (offAx, 0.0f, 1.0f, 0.8f, -1.2f);
                for (size_t ch = 0; ch < numActiveCh; ++ch)
                {
                    coneEdge[ch].setPeak (4800.0f, edgeDb, 1.20f);
                    lpf1[ch].setLowPass (hfCut, 0.72f);
                }
            }
            else if (configuredSubIdx == 1)
            {
                const float hfCut  = juce::jmap (offAx, 0.0f, 1.0f, 11800.0f, 6800.0f);
                const float edgeDb = juce::jmap (offAx, 0.0f, 1.0f, 1.4f, -0.4f);
                for (size_t ch = 0; ch < numActiveCh; ++ch)
                {
                    coneEdge[ch].setPeak (3200.0f, edgeDb, 1.35f);
                    lpf1[ch].setLowPass (hfCut, 0.74f);
                }
            }
            else if (configuredSubIdx == 2)
            {
                const float hfCut = juce::jmap (offAx, 0.0f, 1.0f, 16800.0f, 10200.0f);
                for (size_t ch = 0; ch < numActiveCh; ++ch)
                    lpf1[ch].setLowPass (hfCut, 0.7071f);
            }
            else
            {
                const float hfCut = juce::jmap (offAx, 0.0f, 1.0f, 18200.0f, 11400.0f);
                const float edgeDb = juce::jmap (offAx, 0.0f, 1.0f, 1.1f, -0.4f);
                for (size_t ch = 0; ch < numActiveCh; ++ch)
                {
                    coneEdge[ch].setPeak (8500.0f, edgeDb, 0.90f);
                    lpf1[ch].setLowPass (hfCut, 0.7071f);
                }
            }
        }
    }

    void processBuffer (juce::AudioBuffer<float>& buffer) noexcept
    {
        if (! active || buffer.getNumChannels() < 2) return;

        const int numSamples = buffer.getNumSamples();
        if (numSamples <= 0) return;

        auto* L = buffer.getWritePointer (0);
        auto* R = buffer.getWritePointer (1);

        const float atkCoeff = isBassCab ? exAtkCoeffBass : exAtkCoeffGtr;
        const float satDrive = isFrfr
            ? (1.03f + cabDrive * (isBassCab ? 0.45f : 0.62f))
            : (1.06f + cabDrive * (isBassCab ? 0.85f : 1.15f));
        const float bias = (isFrfr ? 0.020f : (isBassCab ? 0.030f : 0.045f)) * cabDrive;
        const float biasTanh = AnalogDspFast::fastTanh (bias);
        const float invNorm  = 1.0f / (1.0f + cabDrive * (isFrfr ? 0.26f : 0.45f));
        const float exWeight = isFrfr ? (isBassCab ? 0.38f : 0.26f) : (isBassCab ? 0.75f : 0.52f);
        const float palmMax  = isFrfr ? 0.14f : 0.28f;
        const float palmSens = isBassCab ? 1.30f : 1.75f;
        const float bassTrim = isFrfr ? 0.90f : 0.74f;
        constexpr float invBassSat = 1.0f / 0.92f;

        auto processSingleChannelBlock = [&] (int ch, float* data) noexcept
        {
            const auto c = static_cast<size_t> (ch & 1);

            float lExLow = exLowState[c], lExEnv = exEnv[c];
            const float lExLowC = exLowCoeff, lExRel = exRelCoeff;
            for (int i = 0; i < numSamples; ++i)
            {
                const float x = data[i];
                lExLow += lExLowC * (x - lExLow);
                const float absLow = std::abs (lExLow);
                lExEnv += ((absLow > lExEnv) ? atkCoeff : lExRel) * (absLow - lExEnv);
                const float excursionComp = 1.0f / (1.0f + lExEnv * exWeight);
                data[i] = (AnalogDspFast::fastTanh (x * satDrive + bias) - biasTanh) * invNorm * excursionComp;
            }
            exLowState[c] = lExLow;
            exEnv[c]      = lExEnv;

            hpf[c].processChannelBlock        (ch, data, numSamples);
            boxRes[c].processChannelBlock     (ch, data, numSamples);
            cabBody[c].processChannelBlock    (ch, data, numSamples);
            coneNotch1[c].processChannelBlock (ch, data, numSamples);
            coneNotch2[c].processChannelBlock (ch, data, numSamples);
            coneEdge[c].processChannelBlock   (ch, data, numSamples);
            lpf1[c].processChannelBlock       (ch, data, numSamples);
            lpf2[c].processChannelBlock       (ch, data, numSamples);

            float lPLow = palmLowState[c], lPHigh = palmHighState[c], lPEnv = palmEnv[c];
            const float lPLowC = palmLowCoeff, lPHighC = palmHighCoeff;
            if (isBassCab)
            {
                for (int i = 0; i < numSamples; ++i)
                {
                    float y = data[i];
                    lPLow  += lPLowC  * (y - lPLow);
                    lPHigh += lPHighC * (y - lPHigh);
                    const float palmBand = lPHigh - lPLow;
                    const float absPalm  = std::abs (palmBand);
                    lPEnv += ((absPalm > lPEnv) ? atkCoeff : lExRel) * (absPalm - lPEnv);
                    const float palmOver = std::max (0.0f, lPEnv - 0.055f);
                    y -= palmBand * std::clamp (palmOver * palmSens, 0.0f, palmMax);
                    y *= bassTrim;
                    data[i] = AnalogDspFast::fastTanh (y * 0.92f) * invBassSat;
                }
            }
            else
            {
                for (int i = 0; i < numSamples; ++i)
                {
                    float y = data[i];
                    lPLow  += lPLowC  * (y - lPLow);
                    lPHigh += lPHighC * (y - lPHigh);
                    const float palmBand = lPHigh - lPLow;
                    const float absPalm  = std::abs (palmBand);
                    lPEnv += ((absPalm > lPEnv) ? atkCoeff : lExRel) * (absPalm - lPEnv);
                    const float palmOver = std::max (0.0f, lPEnv - 0.055f);
                    data[i] = y - palmBand * std::clamp (palmOver * palmSens, 0.0f, palmMax);
                }
            }
            palmLowState[c]  = lPLow;
            palmHighState[c] = lPHigh;
            palmEnv[c]       = lPEnv;
        };

        if (stereoSpreadAmount <= 0.001f && ! keepStereo)
        {
            for (int i = 0; i < numSamples; ++i)
                L[i] = 0.5f * (L[i] + R[i]);
            processSingleChannelBlock (0, L);
            std::memcpy (R, L, static_cast<size_t> (numSamples) * sizeof (float));
        }
        else if (keepStereo && stereoSpreadAmount <= 0.001f)
        {
            processSingleChannelBlock (0, L);
            processSingleChannelBlock (1, R);
        }
        else
        {
            processSingleChannelBlock (0, L);
            processSingleChannelBlock (1, R);
            const float spreadMul = 1.0f + stereoSpreadAmount;
            for (int i = 0; i < numSamples; ++i)
            {
                const float mid  = 0.5f * (L[i] + R[i]);
                const float side = 0.5f * (L[i] - R[i]) * spreadMul;
                L[i] = mid + side;
                R[i] = mid - side;
            }
        }
    }

private:
    double sr = 44100.0;
    bool active = false, isBassCab = false, isFrfr = false, keepStereo = false;
    int configuredSrcIdx = -1, configuredSubIdx = 0;
    float cabDrive = 0.2f, stereoSpreadAmount = 0.0f;
    float exAtkCoeffGtr = 0.005f, exAtkCoeffBass = 0.0016f, exRelCoeff = 0.0003f, exLowCoeff = 0.02f;
    float palmLowCoeff = 0.015f, palmHighCoeff = 0.030f;
    std::array<float, 2> exLowState {}, exEnv {}, palmLowState {}, palmHighState {}, palmEnv {};
    std::array<StereoBiquad, 2> hpf, lpf1, lpf2, boxRes, cabBody, coneNotch1, coneNotch2, coneEdge;
};

//==============================================================================
// Modelado de Monitores Modernos v2.5 (Hi-Fi Ref, NS-10, Club Sub, Audiophile Hi-End)
// - PHASE SAFE ON: 100% coherencia de fase L/R (0 ms retardo, 0 comb en MONO)
// - PHASE SAFE OFF: en Audiophile activa crossfeed acustico de torres (0.18 ms ITD)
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
        xfeedLpCoeff = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 1100.0f / fs);
        sideAirCoeff = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 10000.0f / fs);
        dcCoeff   = std::exp (-juce::MathConstants<float>::twoPi * 5.0f / fs);
        xfeedDelaySamps = std::clamp (0.00018f * fs, 1.0f, 48.0f);

        hpf.prepare (sr); boxRes.prepare (sr); midDip.prepare (sr);
        hornPeak.prepare (sr); hornNotch.prepare (sr); airShelf.prepare (sr); lpf.prepare (sr);
        subTightSplit.prepare (sr, 80.0f);
        reset();
    }

    void reset()
    {
        apZ1.fill (0.0f); ap2Z1.fill (0.0f);
        lowState.fill (0.0f); highState.fill (0.0f);
        lowEnv.fill (0.0f); highEnv.fill (0.0f);
        dcIn.fill (0.0f); dcOut.fill (0.0f);
        xfeedLpState.fill (0.0f);
        sideAirState = 0.0f;
        xfeedBufL.fill (0.0f); xfeedBufR.fill (0.0f);
        xfeedWp = 0;
        hpf.reset(); boxRes.reset(); midDip.reset();
        hornPeak.reset(); hornNotch.reset(); airShelf.reset(); lpf.reset();
        subTightSplit.reset();
    }

    void configure (bool isMonitorSource, int monitorIdx, float driveAmount, float offAxisNorm, bool phaseSafeMode = true)
    {
        active = isMonitorSource;
        if (! active) return;

        model = std::clamp (monitorIdx, 0, 3);
        drive = std::clamp (driveAmount, 0.0f, 1.0f);
        phaseSafe = phaseSafeMode;

        airShelf.setBypass();
        useSecondAp = false;

        float xoverHz  = 1800.0f;
        float xover2Hz = 3800.0f;

        if (model == 0)
        {
            xoverHz = 1800.0f;
            hpf.setHighPass    (32.0f, 0.72f);
            boxRes.setPeak     (58.0f, 1.2f, 1.4f);
            midDip.setPeak     (450.0f, -0.5f, 1.1f);
            hornNotch.setBypass();
        }
        else if (model == 1)
        {
            xoverHz = 2000.0f;
            hpf.setHighPass    (70.0f, 0.70f);
            boxRes.setPeak     (115.0f, 1.0f, 1.2f);
            midDip.setPeak     (380.0f, -1.4f, 1.15f);
            hornNotch.setPeak  (5200.0f, -1.2f, 2.4f);
        }
        else if (model == 2)
        {
            xoverHz = 1700.0f;
            hpf.setHighPass    (42.0f, 0.80f);
            boxRes.setPeak     (75.0f, 2.2f, 1.4f);
            midDip.setPeak     (480.0f, -1.4f, 1.2f);
            hornNotch.setPeak  (6400.0f, -1.5f, 2.8f);
        }
        else // 3: Audiophile Hi-End (B&W 800 Diamond / VSX Audiophile Reference)
        {
            xoverHz     = 350.0f;
            xover2Hz    = 3800.0f;
            useSecondAp = true;
            hpf.setHighPass    (24.0f, 0.72f);
            boxRes.setPeak     (40.0f, 1.6f, 1.05f);
            midDip.setPeak     (185.0f, -0.9f, 1.20f);
            hornNotch.setPeak  (6000.0f, -0.6f, 2.20f);
        }

        const float fs = static_cast<float> (sr);
        const float t1 = std::tan (juce::MathConstants<float>::pi * xoverHz / fs);
        apCoeff = (t1 - 1.0f) / (t1 + 1.0f);
        const float t2 = std::tan (juce::MathConstants<float>::pi * xover2Hz / fs);
        ap2Coeff = (t2 - 1.0f) / (t2 + 1.0f);

        updateOffAxisOnly (offAxisNorm);
    }

    void updateOffAxisOnly (float offAxisNorm) noexcept
    {
        if (! active) return;
        const float offAx = std::clamp (offAxisNorm, 0.0f, 1.0f);
        if (model == 0)
        {
            hornPeak.setPeak (3200.0f, juce::jmap (offAx, 0.0f, 1.0f, 1.1f, 0.2f), 1.0f);
            lpf.setLowPass   (juce::jmap (offAx, 0.0f, 1.0f, 18500.0f, 12500.0f), 0.7071f);
        }
        else if (model == 1)
        {
            hornPeak.setPeak (1700.0f, juce::jmap (offAx, 0.0f, 1.0f, 3.0f, 1.5f), 0.95f);
            lpf.setLowPass   (juce::jmap (offAx, 0.0f, 1.0f, 13200.0f, 8200.0f), 0.74f);
        }
        else if (model == 2)
        {
            hornPeak.setPeak (2900.0f, juce::jmap (offAx, 0.0f, 1.0f, 2.6f, 0.8f), 1.2f);
            lpf.setLowPass   (juce::jmap (offAx, 0.0f, 1.0f, 15200.0f, 9200.0f), 0.75f);
        }
        else // 3: Audiophile Hi-End (Tweeter de diamante + Kevlar/cobre revelador)
        {
            hornPeak.setPeak   (2300.0f, juce::jmap (offAx, 0.0f, 1.0f, 0.70f, 0.15f), 0.90f);
            airShelf.setHighShelf (14500.0f, juce::jmap (offAx, 0.0f, 1.0f, 1.80f, 0.30f));
            lpf.setLowPass     (juce::jmap (offAx, 0.0f, 1.0f, 21500.0f, 14500.0f), 0.68f);
        }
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
        airShelf.processStereoBlock  (pL, pR, numSamples);
        lpf.processStereoBlock       (pL, pR, numSamples);

        const float normRef  = 1.0f / (1.0f + drive * 0.20f);
        const float normNs10 = 1.0f / (1.0f + drive * 0.32f);
        const float classABias = 0.032f * (0.25f + drive);
        const float classABiasTanh = AnalogDspFast::fastTanh (classABias);
        const float classAInvSlope = 1.0f / std::max (0.35f, 1.0f - classABiasTanh * classABiasTanh);
        const float classAGain = 1.0f + drive * 0.22f;
        const float classAInvG = 1.0f / classAGain;
        float* ptrs[2] { pL, pR };

        for (size_t c = 0; c < 2; ++c)
        {
            float* data = ptrs[c];
            float lAp = apZ1[c], lAp2 = ap2Z1[c], lLow = lowState[c], lHi = highState[c];
            float lEnv = lowEnv[c], lHEnv = highEnv[c], lDcIn = dcIn[c], lDcOut = dcOut[c];

            for (int i = 0; i < numSamples; ++i)
            {
                float x = data[i];
                const float apOut = apCoeff * x + lAp;
                lAp = x - apCoeff * apOut;
                x = apOut;

                if (useSecondAp)
                {
                    const float ap2Out = ap2Coeff * x + lAp2;
                    lAp2 = x - ap2Coeff * ap2Out;
                    x = ap2Out;
                }

                lLow += lowCoeff * (x - lLow);
                const float absL = std::abs (lLow);
                lEnv += ((absL > lEnv) ? atkCoeff : relCoeff) * (absL - lEnv);

                float y = x;
                if (model == 0)
                {
                    const float g = (1.02f + drive * 0.22f) / (1.0f + lEnv * 0.16f);
                    y = (x * g / std::sqrt (1.0f + 0.14f * x * x * g * g)) * normRef;
                }
                else if (model == 1)
                {
                    const float paperComp = 1.0f / (1.0f + lEnv * 0.44f);
                    const float g = 1.05f + drive * 0.42f;
                    y = (x * paperComp * g) / std::sqrt (1.0f + 0.34f * x * x * g * g);
                    y *= normNs10;
                }
                else if (model == 2)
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
                else // 3: Audiophile Hi-End (Etapa Clase-A sedosa + excursion ultra controlada)
                {
                    const float sag = 1.0f / (1.0f + lEnv * 0.08f);
                    const float xIn = x * classAGain * sag;
                    y = (AnalogDspFast::fastTanh (xIn + classABias) - classABiasTanh) * (classAInvG * classAInvSlope);
                }

                const float dc = y - lDcIn + dcCoeff * lDcOut;
                lDcIn = y; lDcOut = dc;
                data[i] = dc;
            }
            apZ1[c] = lAp; ap2Z1[c] = lAp2; lowState[c] = lLow; highState[c] = lHi;
            lowEnv[c] = lEnv; highEnv[c] = lHEnv; dcIn[c] = lDcIn; dcOut[c] = lDcOut;
        }

        // Etapa espacial Audiophile Hi-End:
        // - PHASE SAFE ON: anclaje sub <80 Hz via LR2 emparejado en Mid/Side + micro-aire >10 kHz en Side (0 ms, 0 comb!)
        // - PHASE SAFE OFF: agrega crossfeed acustico de torres en triangulo (0.18 ms ITD, LPF <1.1 kHz, -18 dB)
        if (model == 3)
        {
            float lSideAir = sideAirState;
            const float lAirC = sideAirCoeff;

            if (phaseSafe)
            {
                for (int i = 0; i < numSamples; ++i)
                {
                    const float mid  = 0.5f * (pL[i] + pR[i]);
                    const float side = 0.5f * (pL[i] - pR[i]);

                    float mLo = 0.0f, mHi = 0.0f, sLo = 0.0f, sHi = 0.0f;
                    subTightSplit.processSample (0, mid,  mLo, mHi);
                    subTightSplit.processSample (1, side, sLo, sHi);

                    const float outMid  = mLo - mHi;
                    const float outSideBase = sLo * 0.85f - sHi;
                    lSideAir += lAirC * (outSideBase - lSideAir);
                    const float outSide = outSideBase + (outSideBase - lSideAir) * 0.10f;

                    pL[i] = (outMid + outSide) * 0.94f;
                    pR[i] = (outMid - outSide) * 0.94f;
                }
            }
            else
            {
                const size_t dInt = static_cast<size_t> (xfeedDelaySamps);
                const float frac  = xfeedDelaySamps - static_cast<float> (dInt);
                float lpL = xfeedLpState[0], lpR = xfeedLpState[1];
                size_t wp = xfeedWp;

                for (int i = 0; i < numSamples; ++i)
                {
                    const float xL = pL[i], xR = pR[i];
                    xfeedBufL[wp] = xL;
                    xfeedBufR[wp] = xR;

                    const size_t i0 = (wp - dInt) & 63u;
                    const size_t i1 = (i0 - 1u) & 63u;
                    const float dL = xfeedBufL[i0] + frac * (xfeedBufL[i1] - xfeedBufL[i0]);
                    const float dR = xfeedBufR[i0] + frac * (xfeedBufR[i1] - xfeedBufR[i0]);

                    lpL += xfeedLpCoeff * (dL - lpL);
                    lpR += xfeedLpCoeff * (dR - lpR);

                    pL[i] = (xL * 0.94f + lpR * 0.115f) * 0.94f;
                    pR[i] = (xR * 0.94f + lpL * 0.115f) * 0.94f;
                    wp = (wp + 1u) & 63u;
                }
                xfeedLpState[0] = lpL; xfeedLpState[1] = lpR;
                xfeedWp = wp;
            }
            sideAirState = lSideAir;
        }
    }

private:
    double sr = 44100.0;
    bool active = false, phaseSafe = true, useSecondAp = false;
    int model = 0;
    float drive = 0.2f, apCoeff = 0.0f, ap2Coeff = 0.0f;
    float atkCoeff = 0.005f, relCoeff = 0.0004f, lowCoeff = 0.02f, highCoeff = 0.25f, dcCoeff = 0.9993f;
    float xfeedLpCoeff = 0.12f, sideAirCoeff = 0.60f, xfeedDelaySamps = 8.0f, sideAirState = 0.0f;
    size_t xfeedWp = 0;

    std::array<float, 2> apZ1 {}, ap2Z1 {}, lowState {}, highState {}, lowEnv {}, highEnv {}, dcIn {}, dcOut {}, xfeedLpState {};
    std::array<float, 64> xfeedBufL {}, xfeedBufR {};
    StereoBiquad hpf, boxRes, midDip, hornPeak, hornNotch, airShelf, lpf;
    LR2SplitStereo subTightSplit;
};

//==============================================================================
// TranslationVoicingStage v2.5.1 (Identidades fisicas 100% diferenciadas)
// 8 modelos fisicos en 1 pool fijo (< 8 KB RAM, 0 ms latencia, < 0.4% CPU):
// 0: Vinyl Player     (42 Hz - 10.2 kHz ST / 75 Hz - 7.4 kHz Mono, wow ~3c + crackle sutil audible)
// 1: Car Cabin (SUV)  (30 Hz - 14.8 kHz, cabin gain 52 Hz + puerta 115 Hz + hoyo tapiz 320 Hz)
// 2: Club PA (Stacks) (32 Hz - 16.5 kHz, sub MONO <105 Hz + hueco 220 Hz + horn titanio)
// 3: Earbuds (Open)   (105 Hz - 15.8 kHz, graves delgados + in-head ancho + brillo 3.2/8.5 kHz)
// 4: Smartphone       (500 Hz - 8.2 kHz 24dB/oct, carcasa estrecha 1.05/2.3 kHz, 90% mono + DSP lim)
// 5: Boombox / BT     (65 Hz - 13.8 kHz, joroba radiadores 92 Hz + Dynamic Bass Protection pumping)
// 6: Vintage Radio AM (230 Hz - 3.6 kHz 24dB/oct, nogal 420 Hz + cono 4" + triodo + estatica AM)
// 7: Megaphone (Horn) (620 Hz - 5.0 kHz 24dB/oct, hueco + formantes + clipping + resonador metalico)
//==============================================================================
class TranslationVoicingStage
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        const float fs = static_cast<float> (sr);

        const size_t needed = std::max<size_t> (512, static_cast<size_t> (sr * 0.030) + 32);
        bufSize = 1;
        while (bufSize < needed) bufSize <<= 1;
        bufMask = bufSize - 1;
        delayStorage.assign (bufSize * 2, 0.0f);

        hpf1.prepare (sr); hpf2.prepare (sr);
        b1.prepare (sr);   b2.prepare (sr);   b3.prepare (sr);   b4.prepare (sr);
        lpf1.prepare (sr); lpf2.prepare (sr);

        vinylMonoSplit.prepare (sr, 140.0f);
        club3Band.prepare      (sr, 105.0f, 2200.0f);
        phoneBassSplit.prepare (sr, 300.0f);
        phoneHarmBp.prepare    (sr); phoneHarmBp.setBandPass (680.0f,  1.15f);
        crackleBp.prepare      (sr); crackleBp.setBandPass   (3200.0f, 0.85f);
        amStaticBp.prepare     (sr); amStaticBp.setBandPass  (1650.0f, 1.15f);

        gateAtkCoeff  = 1.0f - std::exp (-1.0f / (0.008f * fs));
        gateRelCoeff  = 1.0f - std::exp (-1.0f / (0.140f * fs));
        lowDetCoeff   = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 145.0f / fs);
        hiDetCoeff    = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 3400.0f / fs);
        dcCoeff       = std::exp (-juce::MathConstants<float>::twoPi * 6.0f / fs);

        wowInc     = juce::MathConstants<float>::twoPi * 0.555f / fs;
        flutterInc = juce::MathConstants<float>::twoPi * 3.80f  / fs;

        carLpCoeff   = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 4800.0f / fs);
        clubLpCoeff  = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 3200.0f / fs);
        phoneLpCoeff = 1.0f - std::exp (-juce::MathConstants<float>::twoPi * 4200.0f / fs);

        reset();
    }

    void reset()
    {
        std::fill (delayStorage.begin(), delayStorage.end(), 0.0f);
        writePos = 0;
        hpf1.reset(); hpf2.reset();
        b1.reset();   b2.reset();   b3.reset();   b4.reset();
        lpf1.reset(); lpf2.reset();
        vinylMonoSplit.reset();
        club3Band.reset();
        phoneBassSplit.reset();
        phoneHarmBp.reset();
        crackleBp.reset();
        amStaticBp.reset();

        ap1Z1.fill (0.0f); ap2Z1.fill (0.0f);
        lowState.fill (0.0f); hiState.fill (0.0f);
        envA.fill (0.0f); envB.fill (0.0f);
        dcIn.fill (0.0f); dcOut.fill (0.0f);
        erLpState.fill (0.0f);
        hornFbState = 0.0f;
        gateEnv = 0.0f;
        cracklePulse = 0.0f;
        wowPhase = 0.0f; flutterPhase = 1.1f;
        rngState = 0x9E3779B9u;
    }

    void configure (bool isTransSource, int transModelIdx, float driveAmount,
                    float offAxisNorm, bool stereoFlag, bool phaseSafeMode)
    {
        const int nextModel = std::clamp (transModelIdx, 0, 7);
        const bool wasActive = active;
        active = isTransSource;
        if (! active)
        {
            if (wasActive) reset();
            return;
        }

        if (! wasActive || nextModel != model || phaseSafeMode != phaseSafe)
            reset();

        model      = nextModel;
        drive      = std::clamp (driveAmount, 0.0f, 1.0f);
        stereoMode = stereoFlag;
        phaseSafe  = phaseSafeMode;

        hpf1.setBypass(); hpf2.setBypass();
        b1.setBypass();   b2.setBypass();   b3.setBypass();   b4.setBypass();
        lpf1.setBypass(); lpf2.setBypass();
        useAp1 = false; useAp2 = false;
        outTrim = 1.0f;

        const float fs = static_cast<float> (sr);
        float ap1Hz = 180.0f, ap2Hz = 2800.0f;

        switch (model)
        {
            case 0: // Vinyl Player (LP 33 1/3 Stereo / 45 RPM Mono — calido y organico incluso en voces!)
                if (stereoMode)
                {
                    hpf1.setHighPass (42.0f, 0.72f);
                    b1.setPeak       (110.0f,  2.4f, 0.85f);
                    b2.setPeak       (550.0f,  1.6f, 0.80f);
                    b3.setPeak       (3400.0f,-1.5f, 1.15f);
                    b4.setPeak       (7800.0f, 1.6f, 2.20f);
                    outTrim = 0.96f;
                }
                else
                {
                    hpf1.setHighPass (75.0f, 0.78f);
                    b1.setPeak       (160.0f,  2.2f, 0.90f);
                    b2.setPeak       (880.0f,  3.0f, 0.90f);
                    b3.setPeak       (3800.0f,-1.8f, 1.20f);
                    outTrim = 0.95f;
                }
                break;

            case 1: // Car Cabin (SUV — cabin gain 52 Hz + puerta 115 Hz + absorcion tapiz 320 Hz + parabrisas)
                useAp1 = true; useAp2 = true;
                ap1Hz = 180.0f; ap2Hz = 2800.0f;
                hpf1.setHighPass (30.0f, 0.85f);
                b1.setPeak       (52.0f,   4.0f, 1.15f);
                b2.setPeak       (115.0f,  2.4f, 1.35f);
                b3.setPeak       (320.0f, -3.5f, 1.05f);
                b4.setPeak       (2400.0f, 2.4f, 1.25f);
                outTrim = 0.85f;
                break;

            case 2: // Club PA (Line Array + Dual-18 Subs — pecho 50 Hz + hueco barro 220 Hz + horn)
                hpf1.setHighPass (32.0f, 0.80f);
                hpf2.setHighPass (30.0f, 0.7071f);
                b1.setPeak       (50.0f,   4.2f, 1.15f);
                b2.setPeak       (220.0f, -3.2f, 1.15f);
                b3.setPeak       (2850.0f, 2.8f, 1.05f);
                b4.setPeak       (7500.0f, 1.6f, 1.10f);
                outTrim = 0.84f;
                break;

            case 3: // Earbuds / Semi-Open (AirPods-style — graves delgados sin sub + canal auditivo cristalino!)
                hpf1.setHighPass (105.0f, 0.68f);
                b1.setPeak       (180.0f, -2.5f, 0.90f);
                b2.setPeak       (520.0f, -1.8f, 1.10f);
                b3.setPeak       (3200.0f, 3.6f, 1.40f);
                b4.setPeak       (8500.0f, 3.0f, 1.85f);
                outTrim = 0.92f;
                break;

            case 4: // Smartphone Speaker (500 Hz - 8.2 kHz 24dB/oct — carcasa chica, estrecha, 90% mono!)
                hpf1.setHighPass (500.0f, 0.85f);
                hpf2.setHighPass (480.0f, 0.62f);
                b1.setPeak       (1050.0f, 4.2f, 1.90f);
                b2.setPeak       (2300.0f, 4.6f, 1.65f);
                b3.setPeak       (3600.0f,-4.2f, 3.00f);
                b4.setPeak       (5200.0f, 2.2f, 2.10f);
                outTrim = 1.18f;
                break;

            case 5: // Boombox / BT Speaker (muere bajo 65 Hz, joroba radiadores pasivos 92 Hz + pumping!)
                hpf1.setHighPass (65.0f, 0.90f);
                hpf2.setHighPass (62.0f, 0.65f);
                b1.setPeak       (92.0f,   4.8f, 1.45f);
                b2.setPeak       (340.0f, -2.8f, 1.15f);
                b3.setPeak       (4200.0f, 2.5f, 1.15f);
                b4.setPeak       (8800.0f, 1.6f, 1.30f);
                outTrim = 0.85f;
                break;

            case 6: // Vintage Radio (AM Tube — caja madera nogal 420 Hz, cono 4" 1.4 kHz, oscuro >3.6 kHz)
                hpf1.setHighPass (230.0f, 0.84f);
                hpf2.setHighPass (215.0f, 0.62f);
                b1.setPeak       (420.0f,  4.0f, 2.10f);
                b2.setPeak       (1400.0f, 4.5f, 1.35f);
                b3.setPeak       (2400.0f,-2.8f, 3.00f);
                outTrim = 1.05f;
                break;

            default: // 7: Megaphone (Bullhorn — hueco sin cuerpo <620 Hz, nasal agresivo + notch anti-dolor)
                hpf1.setHighPass (620.0f, 0.88f);
                hpf2.setHighPass (580.0f, 0.64f);
                b1.setPeak       (1150.0f, 5.0f, 2.80f);
                b2.setPeak       (2200.0f, 5.6f, 2.30f);
                b3.setPeak       (2850.0f,-4.4f, 3.40f);
                b4.setPeak       (3550.0f, 3.0f, 2.90f);
                outTrim = 0.98f;
                break;
        }

        const float t1 = std::tan (juce::MathConstants<float>::pi * ap1Hz / fs);
        ap1Coeff = (t1 - 1.0f) / (t1 + 1.0f);
        const float t2 = std::tan (juce::MathConstants<float>::pi * ap2Hz / fs);
        ap2Coeff = (t2 - 1.0f) / (t2 + 1.0f);

        if (model == 4 || model == 7) // Smartphone / Megaphone (limitador rapido)
        {
            dynAtkCoeff = 1.0f - std::exp (-1.0f / (0.0010f * fs));
            dynRelCoeff = 1.0f - std::exp (-1.0f / (0.0360f * fs));
        }
        else if (model == 6) // Vintage Radio Tube
        {
            dynAtkCoeff = 1.0f - std::exp (-1.0f / (0.0040f * fs));
            dynRelCoeff = 1.0f - std::exp (-1.0f / (0.0850f * fs));
        }
        else
        {
            dynAtkCoeff = 1.0f - std::exp (-1.0f / (0.0070f * fs));
            dynRelCoeff = 1.0f - std::exp (-1.0f / (0.0720f * fs));
        }

        updateOffAxisOnly (offAxisNorm);
    }

    void updateOffAxisOnly (float offAxisNorm) noexcept
    {
        if (! active) return;
        const float offAx = std::clamp (offAxisNorm, 0.0f, 1.0f);

        switch (model)
        {
            case 0: // Vinyl (24 dB/oct rolloff suave de aguja -> cambio tonal inmediato en voces y masters)
            {
                const float c1 = stereoMode ? juce::jmap (offAx, 0.0f, 1.0f, 10200.0f, 7000.0f)
                                            : juce::jmap (offAx, 0.0f, 1.0f,  7400.0f, 5200.0f);
                lpf1.setLowPass (c1, 0.76f);
                lpf2.setLowPass (c1 * 1.22f, 0.64f);
                break;
            }
            case 1: // Car Cabin
                lpf1.setLowPass (juce::jmap (offAx, 0.0f, 1.0f, 14800.0f,  9800.0f), 0.72f);
                break;
            case 2: // Club PA
                lpf1.setLowPass (juce::jmap (offAx, 0.0f, 1.0f, 16500.0f,  9500.0f), 0.74f);
                break;
            case 3: // Earbuds (brillo abierto in-ear)
                lpf1.setLowPass (juce::jmap (offAx, 0.0f, 1.0f, 15800.0f, 11200.0f), 0.70f);
                break;
            case 4: // Smartphone (techo cerrado 8.2 kHz 24 dB/oct -> cero aire Hi-Fi!)
            {
                const float cut = juce::jmap (offAx, 0.0f, 1.0f, 8200.0f, 5800.0f);
                lpf1.setLowPass (cut, 0.80f);
                lpf2.setLowPass (cut * 1.15f, 0.64f);
                break;
            }
            case 5: // Boombox
                lpf1.setLowPass (juce::jmap (offAx, 0.0f, 1.0f, 13800.0f,  8800.0f), 0.76f);
                break;
            case 6: // Vintage Radio (AM 24 dB/oct IF LPF)
            {
                const float cut = juce::jmap (offAx, 0.0f, 1.0f, 3600.0f, 2400.0f);
                lpf1.setLowPass (cut, 0.84f);
                lpf2.setLowPass (cut * 1.06f, 0.65f);
                break;
            }
            default: // 7: Megaphone
            {
                const float cut = juce::jmap (offAx, 0.0f, 1.0f, 5000.0f, 3500.0f);
                lpf1.setLowPass (cut, 0.82f);
                lpf2.setLowPass (cut * 1.08f, 0.65f);
                break;
            }
        }
    }

    void processBuffer (juce::AudioBuffer<float>& buffer) noexcept
    {
        if (! active || buffer.getNumChannels() < 2) return;
        const int numSamples = buffer.getNumSamples();
        if (numSamples <= 0) return;

        auto* L = buffer.getWritePointer (0);
        auto* R = buffer.getWritePointer (1);
        const float fs = static_cast<float> (sr);

        const bool forceMono = (model == 6 || model == 7)
                            || ((model == 0 || model == 4 || model == 5) && ! stereoMode);
        if (forceMono)
        {
            for (int i = 0; i < numSamples; ++i)
                L[i] = R[i] = 0.5f * (L[i] + R[i]);
        }

        // Smartphone: pista sutil psicoacustica de bajo hacia 680 Hz (sugiere el bombo sin devolver graves reales)
        if (model == 4)
        {
            const float harmAmt = 0.10f + drive * 0.10f;
            for (int i = 0; i < numSamples; ++i)
            {
                float loL = 0.0f, hiL = 0.0f, loR = 0.0f, hiR = 0.0f;
                phoneBassSplit.processSample (0, L[i], loL, hiL);
                phoneBassSplit.processSample (1, R[i], loR, hiR);
                const float hL = phoneHarmBp.processSample (0, AnalogDspFast::fastTanh (loL * 2.4f) + 0.35f * loL * loL);
                const float hR = phoneHarmBp.processSample (1, AnalogDspFast::fastTanh (loR * 2.4f) + 0.35f * loR * loR);
                L[i] += hL * harmAmt;
                R[i] += hR * harmAmt;
            }
        }

        hpf1.processStereoBlock (L, R, numSamples);
        hpf2.processStereoBlock (L, R, numSamples);
        b1.processStereoBlock   (L, R, numSamples);
        b2.processStereoBlock   (L, R, numSamples);
        b3.processStereoBlock   (L, R, numSamples);
        b4.processStereoBlock   (L, R, numSamples);
        lpf1.processStereoBlock (L, R, numSamples);
        lpf2.processStereoBlock (L, R, numSamples);

        if (useAp1)
        {
            float z1L = ap1Z1[0], z1R = ap1Z1[1];
            float z2L = ap2Z1[0], z2R = ap2Z1[1];
            for (int i = 0; i < numSamples; ++i)
            {
                const float y1L = ap1Coeff * L[i] + z1L; z1L = L[i] - ap1Coeff * y1L; L[i] = y1L;
                const float y1R = ap1Coeff * R[i] + z1R; z1R = R[i] - ap1Coeff * y1R; R[i] = y1R;
                if (useAp2)
                {
                    const float y2L = ap2Coeff * L[i] + z2L; z2L = L[i] - ap2Coeff * y2L; L[i] = y2L;
                    const float y2R = ap2Coeff * R[i] + z2R; z2R = R[i] - ap2Coeff * y2R; R[i] = y2R;
                }
            }
            ap1Z1[0] = z1L; ap1Z1[1] = z1R;
            ap2Z1[0] = z2L; ap2Z1[1] = z2R;
        }

        float* bufL = delayStorage.data();
        float* bufR = bufL + bufSize;
        size_t wp   = writePos;
        const size_t lMask = bufMask;
        const float maxD   = static_cast<float> (bufSize - 6);

        auto readHermite = [lMask, maxD] (const float* buf, size_t curWp, float delaySamps) noexcept -> float
        {
            const float d = std::clamp (delaySamps, 2.0f, maxD);
            const auto di = static_cast<size_t> (d);
            const float t = d - static_cast<float> (di);
            const size_t i0  = (curWp - di) & lMask;
            const size_t im1 = (i0 + 1u) & lMask;
            const size_t i1  = (i0 - 1u) & lMask;
            const size_t i2  = (i1 - 1u) & lMask;
            const float ym1 = buf[im1], y0 = buf[i0], y1 = buf[i1], y2 = buf[i2];
            const float c1 = 0.5f * (y1 - ym1);
            const float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
            const float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);
            return ((c3 * t + c2) * t + c1) * t + y0;
        };

        auto readLin = [lMask, maxD] (const float* buf, size_t curWp, float delaySamps) noexcept -> float
        {
            const float d = std::clamp (delaySamps, 1.0f, maxD);
            const auto di = static_cast<size_t> (d);
            const float f = d - static_cast<float> (di);
            const size_t i0 = (curWp - di) & lMask;
            const size_t i1 = (i0 - 1u) & lMask;
            return buf[i0] + f * (buf[i1] - buf[i0]);
        };

        if (model == 0) // VINYL PLAYER (wow organico ~3c, pinch warmth, crackle sutil audible con auto-gate)
        {
            constexpr float twoPi = juce::MathConstants<float>::twoPi;
            const float baseD = 0.0045f * fs;
            const float wowDepthSamps = juce::jmap (drive, 0.0f, 1.0f, 0.00045f, 0.00145f) * fs;
            const float fltDepthSamps = wowDepthSamps * 0.18f;
            const float crackleAmt    = std::clamp ((drive - 0.03f) / 0.97f, 0.0f, 1.0f);
            const float crackleGain   = crackleAmt * 0.0220f;
            const float surfaceGain   = crackleAmt * 0.0014f;
            const float crackleRate   = (2.2f + crackleAmt * 5.0f) / fs;
            const float pinchAmt      = 0.22f + drive * 0.45f;
            const float bodySat       = 1.06f + drive * 0.34f;
            const float invBodySat    = 1.0f / bodySat;

            float lWow = wowPhase, lFlt = flutterPhase;
            float lGate = gateEnv, lCrk = cracklePulse;
            float lHi0 = hiState[0], lHi1 = hiState[1];
            float lDcI0 = dcIn[0], lDcO0 = dcOut[0], lDcI1 = dcIn[1], lDcO1 = dcOut[1];

            for (int i = 0; i < numSamples; ++i)
            {
                float xL = L[i], xR = R[i];
                const float inLvl = 0.5f * (std::abs (xL) + std::abs (xR));
                lGate += ((inLvl > lGate) ? gateAtkCoeff : gateRelCoeff) * (inLvl - lGate);
                const float activeGate = std::clamp ((lGate - 0.00008f) * 280.0f, 0.0f, 1.0f);

                // Filtro eliptico de surco (<140 Hz MONO) con LR2 emparejado en Mid y Side -> 0 muesca de fase!
                if (stereoMode)
                {
                    const float mid  = 0.5f * (xL + xR);
                    const float side = 0.5f * (xL - xR);
                    float mLo = 0.0f, mHi = 0.0f, sLo = 0.0f, sHi = 0.0f;
                    vinylMonoSplit.processSample (0, mid,  mLo, mHi);
                    vinylMonoSplit.processSample (1, side, sLo, sHi);
                    const float outMid  = mLo - mHi;
                    const float outSide = (-sHi) * 0.88f; // diafonia resistiva de capsula MM (~-24 dB, 0 ms)
                    xL = outMid + outSide;
                    xR = outMid - outSide;
                }

                // Serie pura compartida L & R (mismo plato giratorio -> 0 grados desfase L/R!)
                bufL[wp] = xL;
                bufR[wp] = xR;

                lWow += wowInc;     if (lWow >= twoPi) lWow -= twoPi;
                lFlt += flutterInc; if (lFlt >= twoPi) lFlt -= twoPi;
                const float dTap = baseD + AnalogDspFast::fastSin (lWow) * wowDepthSamps
                                         + AnalogDspFast::fastSin (lFlt) * fltDepthSamps;

                float yL = readHermite (bufL, wp, dTap);
                float yR = readHermite (bufR, wp, dTap);
                wp = (wp + 1u) & lMask;

                // Calidez de capsula + pinch-effect en agudos > 3.4 kHz (redondea "S" y platillos)
                lHi0 += hiDetCoeff * (yL - lHi0);
                lHi1 += hiDetCoeff * (yR - lHi1);
                const float hiL = yL - lHi0, hiR = yR - lHi1;
                const float loL = AnalogDspFast::fastTanh (lHi0 * bodySat) * invBodySat;
                const float loR = AnalogDspFast::fastTanh (lHi1 * bodySat) * invBodySat;
                yL = loL + AnalogDspFast::fastTanh (hiL * (1.0f + pinchAmt) + 0.035f * pinchAmt) / (1.0f + pinchAmt);
                yR = loR + AnalogDspFast::fastTanh (hiR * (1.0f + pinchAmt) + 0.035f * pinchAmt) / (1.0f + pinchAmt);

                // Crackle sutil y musical + piso de surco con compuerta reactiva (0.0f en silencio -> Auto-Sleep OK!)
                if (crackleAmt > 0.001f && activeGate > 0.001f)
                {
                    if (nextRand01() < crackleRate)
                        lCrk = (0.40f + 0.60f * nextRand01()) * (nextRand01() > 0.5f ? 1.0f : -1.0f);
                    lCrk *= 0.80f;
                    const float surf = (nextRand01() * 2.0f - 1.0f) * surfaceGain;
                    const float tex  = crackleBp.processSample (0, (lCrk * crackleGain + surf)) * activeGate;
                    yL += tex;
                    yR += tex * 0.85f;
                }
                else
                {
                    lCrk = 0.0f;
                }

                const float dcL = yL - lDcI0 + dcCoeff * lDcO0; lDcI0 = yL; lDcO0 = dcL;
                const float dcR = yR - lDcI1 + dcCoeff * lDcO1; lDcI1 = yR; lDcO1 = dcR;
                L[i] = dcL * outTrim;
                R[i] = dcR * outTrim;
            }
            wowPhase = lWow; flutterPhase = lFlt;
            gateEnv = lGate; cracklePulse = lCrk;
            hiState[0] = lHi0; hiState[1] = lHi1;
            dcIn[0] = lDcI0; dcOut[0] = lDcO0; dcIn[1] = lDcI1; dcOut[1] = lDcO1;
            writePos = wp;
            return;
        }

        if (model == 1) // CAR CABIN (SUV)
        {
            const float d1 = 0.0013f * fs, d2 = 0.0029f * fs, d3 = 0.0048f * fs, d4 = 0.0079f * fs;
            const float satG = 1.06f + drive * 0.58f;
            const float invG = 1.0f / satG;
            float lLow0 = lowState[0], lLow1 = lowState[1];
            float lEnv0 = envA[0],     lEnv1 = envA[1];
            float lErL  = erLpState[0], lErR = erLpState[1];

            for (int i = 0; i < numSamples; ++i)
            {
                float yL = L[i], yR = R[i];

                lLow0 += lowDetCoeff * (yL - lLow0);
                lLow1 += lowDetCoeff * (yR - lLow1);
                const float absLo = std::max (std::abs (lLow0), std::abs (lLow1));
                lEnv0 += ((absLo > lEnv0) ? dynAtkCoeff : dynRelCoeff) * (absLo - lEnv0);
                const float doorComp = 1.0f / (1.0f + lEnv0 * (0.42f + drive * 0.28f));
                yL = lLow0 * doorComp + (yL - lLow0);
                yR = lLow1 * doorComp + (yR - lLow1);

                yL = AnalogDspFast::fastTanh (yL * satG) * invG;
                yR = AnalogDspFast::fastTanh (yR * satG) * invG;

                if (! phaseSafe)
                {
                    bufL[wp] = yL;
                    bufR[wp] = yR;
                    const float rawErL = readLin (bufL, wp, d1) * 0.44f + readLin (bufR, wp, d3) * 0.34f + readLin (bufL, wp, d4) * 0.22f;
                    const float rawErR = readLin (bufR, wp, d2) * 0.44f + readLin (bufL, wp, d3) * 0.34f + readLin (bufR, wp, d4) * 0.22f;
                    lErL += carLpCoeff * (rawErL - lErL);
                    lErR += carLpCoeff * (rawErR - lErR);
                    yL += lErL * 0.19f;
                    yR += lErR * 0.19f;
                    wp = (wp + 1u) & lMask;
                }

                L[i] = yL * outTrim;
                R[i] = yR * outTrim;
            }
            lowState[0] = lLow0; lowState[1] = lLow1;
            envA[0] = lEnv0; envA[1] = lEnv1;
            erLpState[0] = lErL; erLpState[1] = lErR;
            writePos = wp;
            return;
        }

        if (model == 2) // CLUB PA (Line Array + Dual-18 Subs)
        {
            const float dFloor = 0.0115f * fs, dWall = 0.0182f * fs;
            const float hornDrv = 1.10f + drive * 0.68f;
            const float invHorn = 1.0f / hornDrv;
            float lSubEnv = envA[0], lHornEnv = envB[0];
            float lErL = erLpState[0], lErR = erLpState[1];

            for (int i = 0; i < numSamples; ++i)
            {
                float loL = 0.0f, midL = 0.0f, hiL = 0.0f;
                float loR = 0.0f, midR = 0.0f, hiR = 0.0f;
                club3Band.processSample (0, L[i], loL, midL, hiL);
                club3Band.processSample (1, R[i], loR, midR, hiR);

                const float subMono = 0.5f * (loL + loR);
                const float absSub  = std::abs (subMono);
                lSubEnv += ((absSub > lSubEnv) ? dynAtkCoeff : dynRelCoeff) * (absSub - lSubEnv);
                const float subOut = AnalogDspFast::fastTanh ((subMono / (1.0f + lSubEnv * 0.60f)) * 1.10f) * 0.93f;

                const float absHi = std::max (std::abs (hiL), std::abs (hiR));
                lHornEnv += ((absHi > lHornEnv) ? dynAtkCoeff : dynRelCoeff) * (absHi - lHornEnv);
                const float hComp = 1.0f / (1.0f + lHornEnv * (0.48f + drive * 0.35f));
                const float hOutL = AnalogDspFast::fastTanh (hiL * hComp * hornDrv) * invHorn;
                const float hOutR = AnalogDspFast::fastTanh (hiR * hComp * hornDrv) * invHorn;

                float yL = subOut - midL + hOutL;
                float yR = subOut - midR + hOutR;

                if (! phaseSafe)
                {
                    bufL[wp] = yL;
                    bufR[wp] = yR;
                    const float rawL = readLin (bufL, wp, dFloor) * 0.55f + readLin (bufR, wp, dWall) * 0.45f;
                    const float rawR = readLin (bufR, wp, dFloor) * 0.55f + readLin (bufL, wp, dWall) * 0.45f;
                    lErL += clubLpCoeff * (rawL - lErL);
                    lErR += clubLpCoeff * (rawR - lErR);
                    yL += lErL * 0.20f;
                    yR += lErR * 0.20f;
                    wp = (wp + 1u) & lMask;
                }

                L[i] = yL * outTrim;
                R[i] = yR * outTrim;
            }
            envA[0] = lSubEnv; envB[0] = lHornEnv;
            erLpState[0] = lErL; erLpState[1] = lErR;
            writePos = wp;
            return;
        }

        if (model == 3) // EARBUDS (Semi-Open — graves delgados + in-head ancho, opuesto al Smartphone!)
        {
            const float microG = 1.02f + drive * 0.28f;
            const float invMG  = 1.0f / microG;
            const float sideBoost = stereoMode ? 1.12f : 1.0f; // Exposicion in-head (0 ms, 0 comb!)
            float lLow0 = lowState[0], lLow1 = lowState[1], lEnv = envA[0];

            for (int i = 0; i < numSamples; ++i)
            {
                const float mid  = 0.5f * (L[i] + R[i]);
                const float side = 0.5f * (L[i] - R[i]) * sideBoost;
                float yL = mid + side, yR = mid - side;

                lLow0 += lowDetCoeff * (yL - lLow0);
                lLow1 += lowDetCoeff * (yR - lLow1);
                const float absLo = std::max (std::abs (lLow0), std::abs (lLow1));
                lEnv += ((absLo > lEnv) ? dynAtkCoeff : dynRelCoeff) * (absLo - lEnv);
                const float bassControl = 1.0f / (1.0f + std::max (0.0f, lEnv - 0.11f) * 1.85f);
                yL = lLow0 * bassControl + (yL - lLow0);
                yR = lLow1 * bassControl + (yR - lLow1);

                L[i] = AnalogDspFast::fastTanh (yL * microG) * (invMG * outTrim);
                R[i] = AnalogDspFast::fastTanh (yR * microG) * (invMG * outTrim);
            }
            lowState[0] = lLow0; lowState[1] = lLow1; envA[0] = lEnv;
            return;
        }

        if (model == 4) // SMARTPHONE SPEAKER (500 Hz - 8.2 kHz, 90% mono, limitador DSP rapido)
        {
            const float dDesk = 0.0009f * fs;
            const float coilG = 1.18f + drive * 1.15f;
            const float invCG = 1.0f / (1.0f + drive * 0.68f);
            float lEnv = envA[0], lErL = erLpState[0], lErR = erLpState[1];
            float lHiL = hiState[0], lHiR = hiState[1];

            for (int i = 0; i < numSamples; ++i)
            {
                float yL = L[i], yR = R[i];
                if (stereoMode)
                {
                    const float mid  = 0.5f * (yL + yR);
                    const float side = 0.5f * (yL - yR) * 0.12f; // 90% mono estrecho de celular
                    yL = mid + side;
                    yR = mid - side;
                }

                const float pk = std::max (std::abs (yL), std::abs (yR));
                lEnv += ((pk > lEnv) ? dynAtkCoeff : dynRelCoeff) * (pk - lEnv);
                const float limG = 1.0f / (1.0f + std::max (0.0f, lEnv - 0.09f) * 5.2f);

                yL = AnalogDspFast::fastTanh (yL * limG * coilG) * invCG;
                yR = AnalogDspFast::fastTanh (yR * limG * coilG) * invCG;

                if (! phaseSafe)
                {
                    bufL[wp] = yL; bufR[wp] = yR;
                    lErL += phoneLpCoeff * (readLin (bufL, wp, dDesk) - lErL);
                    lErR += phoneLpCoeff * (readLin (bufR, wp, dDesk) - lErR);
                    yL += lErL * 0.21f;
                    yR += lErR * 0.21f;
                    wp = (wp + 1u) & lMask;

                    if (stereoMode)
                    {
                        lHiL += hiDetCoeff * (yL - lHiL);
                        lHiR += hiDetCoeff * (yR - lHiR);
                        yL += (yL - lHiL) * 0.14f;
                        yR -= (yR - lHiR) * 0.12f;
                    }
                }

                L[i] = yL * outTrim;
                R[i] = yR * outTrim;
            }
            envA[0] = lEnv; erLpState[0] = lErL; erLpState[1] = lErR;
            hiState[0] = lHiL; hiState[1] = lHiR;
            writePos = wp;
            return;
        }

        if (model == 5) // BOOMBOX / BT SPEAKER (JBL-style: 32% stereo + Dynamic Bass Protection pumping)
        {
            const float satG = 1.08f + drive * 0.58f;
            const float invG = 1.0f / satG;
            const float sideW = stereoMode ? 0.32f : 0.0f;
            float lLow0 = lowState[0], lLow1 = lowState[1], lBassEnv = envA[0];

            for (int i = 0; i < numSamples; ++i)
            {
                const float mid  = 0.5f * (L[i] + R[i]);
                const float side = 0.5f * (L[i] - R[i]) * sideW;
                float yL = mid + side, yR = mid - side;

                lLow0 += lowDetCoeff * (yL - lLow0);
                lLow1 += lowDetCoeff * (yR - lLow1);
                const float absLo = std::max (std::abs (lLow0), std::abs (lLow1));
                lBassEnv += ((absLo > lBassEnv) ? dynAtkCoeff : dynRelCoeff) * (absLo - lBassEnv);
                const float bassOver = std::max (0.0f, lBassEnv - 0.085f);
                const float lowProt  = 1.0f / (1.0f + bassOver * (2.6f + drive * 1.6f));
                const float midPump  = 1.0f / (1.0f + bassOver * 0.92f);

                yL = lLow0 * lowProt + (yL - lLow0) * midPump;
                yR = lLow1 * lowProt + (yR - lLow1) * midPump;

                L[i] = AnalogDspFast::fastTanh (yL * satG) * (invG * outTrim);
                R[i] = AnalogDspFast::fastTanh (yR * satG) * (invG * outTrim);
            }
            lowState[0] = lLow0; lowState[1] = lLow1; envA[0] = lBassEnv;
            return;
        }

        if (model == 6) // VINTAGE RADIO (AM TUBE — Mono puntual, nogal calido, oscuro >3.6 kHz)
        {
            const float tubeG = 1.22f + drive * 1.50f;
            const float bias  = 0.082f * (0.35f + drive);
            const float bTanh = AnalogDspFast::fastTanh (bias);
            const float invTG = 1.0f / ((1.0f + drive * 0.88f) * std::max (0.35f, 1.0f - bTanh * bTanh));
            const float staticAmt = std::clamp ((drive - 0.22f) / 0.78f, 0.0f, 1.0f) * 0.0032f;

            float lEnv = envA[0], lGate = gateEnv, lDcI = dcIn[0], lDcO = dcOut[0];

            for (int i = 0; i < numSamples; ++i)
            {
                const float x = L[i];
                const float ax = std::abs (x);
                lEnv  += ((ax > lEnv)  ? dynAtkCoeff  : dynRelCoeff)  * (ax - lEnv);
                lGate += ((ax > lGate) ? gateAtkCoeff : gateRelCoeff) * (ax - lGate);
                const float comp = 1.0f / (1.0f + std::max (0.0f, lEnv - 0.075f) * 2.6f);

                float y = (AnalogDspFast::fastTanh (x * comp * tubeG + bias) - bTanh) * invTG;

                if (staticAmt > 1.0e-6f && lGate > 0.0001f)
                {
                    const float ag = std::clamp ((lGate - 0.0001f) * 240.0f, 0.0f, 1.0f);
                    const float st = amStaticBp.processSample (0, nextRand01() * 2.0f - 1.0f) * staticAmt * ag;
                    y += st;
                }

                const float dc = y - lDcI + dcCoeff * lDcO;
                lDcI = y; lDcO = dc;
                L[i] = R[i] = dc * outTrim;
            }
            envA[0] = lEnv; gateEnv = lGate; dcIn[0] = lDcI; dcOut[0] = lDcO;
            return;
        }

        // 7: MEGAPHONE (BULLHORN — Mono puntual, hueco, agresivo + resonador metalico en FREE DELAY)
        {
            const float dHorn1 = 0.00068f * fs, dHorn2 = 0.00142f * fs;
            const float ampG   = 1.55f + drive * 2.60f;
            const float bias   = 0.13f * (0.35f + drive);
            const float bTanh  = AnalogDspFast::fastTanh (bias);
            const float invAG  = 1.0f / ((1.0f + drive * 1.25f) * std::max (0.28f, 1.0f - bTanh * bTanh));
            float lEnv = envA[0], lFb = hornFbState, lDcI = dcIn[0], lDcO = dcOut[0];

            for (int i = 0; i < numSamples; ++i)
            {
                const float x = L[i];
                const float ax = std::abs (x);
                lEnv += ((ax > lEnv) ? dynAtkCoeff : dynRelCoeff) * (ax - lEnv);
                const float lim = 1.0f / (1.0f + std::max (0.0f, lEnv - 0.075f) * 4.8f);

                float y = (AnalogDspFast::fastTanh (x * lim * ampG + bias) - bTanh) * invAG;

                if (! phaseSafe)
                {
                    bufL[wp] = y + lFb * 0.22f;
                    const float r1 = readLin (bufL, wp, dHorn1);
                    const float r2 = readLin (bufL, wp, dHorn2);
                    lFb = 0.62f * r1 - 0.38f * r2;
                    y = y * 0.76f + lFb * 0.38f;
                    wp = (wp + 1u) & lMask;
                }

                const float dc = y - lDcI + dcCoeff * lDcO;
                lDcI = y; lDcO = dc;
                L[i] = R[i] = dc * outTrim;
            }
            envA[0] = lEnv; hornFbState = lFb; dcIn[0] = lDcI; dcOut[0] = lDcO;
            writePos = wp;
        }
    }

private:
    inline float nextRand01() noexcept
    {
        rngState ^= rngState << 13;
        rngState ^= rngState >> 17;
        rngState ^= rngState << 5;
        return static_cast<float> (rngState & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    }

    double sr = 44100.0;
    bool active = false, stereoMode = true, phaseSafe = true;
    bool useAp1 = false, useAp2 = false;
    int model = 0;
    float drive = 0.25f, outTrim = 1.0f;
    float ap1Coeff = 0.0f, ap2Coeff = 0.0f;
    float dynAtkCoeff = 0.005f, dynRelCoeff = 0.0004f;
    float gateAtkCoeff = 0.003f, gateRelCoeff = 0.0002f;
    float lowDetCoeff = 0.02f, hiDetCoeff = 0.35f, dcCoeff = 0.9992f;
    float wowInc = 0.00008f, flutterInc = 0.0005f;
    float carLpCoeff = 0.45f, clubLpCoeff = 0.35f, phoneLpCoeff = 0.42f;
    float wowPhase = 0.0f, flutterPhase = 1.1f;
    float gateEnv = 0.0f, cracklePulse = 0.0f, hornFbState = 0.0f;
    std::uint32_t rngState = 0x9E3779B9u;

    size_t bufSize = 2048, bufMask = 2047, writePos = 0;
    std::vector<float> delayStorage;

    std::array<float, 2> ap1Z1 {}, ap2Z1 {}, lowState {}, hiState {}, envA {}, envB {}, dcIn {}, dcOut {}, erLpState {};
    StereoBiquad hpf1, hpf2, b1, b2, b3, b4, lpf1, lpf2;
    StereoBiquad phoneHarmBp, crackleBp, amStaticBp;
    LR2SplitStereo vinylMonoSplit, phoneBassSplit;
    LR2ThreeBandStereo club3Band;
};

//==============================================================================
// ModernSurgicalEQ v2.4 — 7 Consolas (3 Modernas + 4 Clasicas de Studios!)
// 0: Modern Surgical (Pro) | 1: Modern Mastering | 2: Pop Air EQ
// 3: Neve 1073 | 4: Pultec EQP-1A | 5: API 550A | 6: SSL 4000E
//==============================================================================
class ModernSurgicalEQ
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 44100.0;
        hpf.prepare (sr);
        charLow.prepare (sr);
        low.prepare (sr);
        dipBand.prepare (sr);
        mid.prepare (sr);
        reset();
    }

    void reset()
    {
        hpf.reset(); charLow.reset(); low.reset(); dipBand.reset(); mid.reset();
    }

    void updateParameters (int eqModel, float hpfHz,
                           int lowFreqIdx, float lowDb,
                           int midFreqIdx, float midDb,
                           int /*highFreqIdx*/, float /*highDb*/)
    {
        static constexpr std::array<std::array<float, 5>, 7> lowFreqTable {{
            { 40.0f,  60.0f, 110.0f, 180.0f, 250.0f }, // 0: Modern Surgical (Pro)
            { 30.0f,  55.0f, 100.0f, 160.0f, 240.0f }, // 1: Modern Mastering
            { 45.0f,  75.0f, 110.0f, 180.0f, 260.0f }, // 2: Pop Air EQ
            { 35.0f,  60.0f, 110.0f, 220.0f, 300.0f }, // 3: Neve 1073
            { 20.0f,  30.0f,  60.0f, 100.0f, 160.0f }, // 4: Pultec EQP-1A
            { 50.0f, 100.0f, 200.0f, 300.0f, 400.0f }, // 5: API 550A
            { 40.0f,  80.0f, 140.0f, 240.0f, 400.0f }  // 6: SSL 4000E
        }};
        static constexpr std::array<std::array<float, 5>, 7> midFreqTable {{
            { 350.0f, 700.0f, 1600.0f, 3200.0f, 4800.0f }, // 0: Modern Surgical (Pro)
            { 250.0f, 600.0f, 1400.0f, 2800.0f, 5000.0f }, // 1: Modern Mastering
            { 320.0f, 750.0f, 1800.0f, 3500.0f, 5500.0f }, // 2: Pop Air EQ
            { 360.0f, 700.0f, 1600.0f, 3200.0f, 4800.0f }, // 3: Neve 1073
            { 200.0f, 300.0f,  500.0f,  700.0f, 1500.0f }, // 4: Pultec EQP-1A
            { 400.0f, 800.0f, 1500.0f, 3000.0f, 5000.0f }, // 5: API 550A
            { 350.0f, 800.0f, 1800.0f, 3500.0f, 6000.0f }  // 6: SSL 4000E
        }};

        const int model = std::clamp (eqModel, 0, 6);
        const auto mIdx = static_cast<size_t> (model);
        const float fLow = lowFreqTable[mIdx][static_cast<size_t> (std::clamp (lowFreqIdx, 0, 4))];
        const float fMid = midFreqTable[mIdx][static_cast<size_t> (std::clamp (midFreqIdx, 0, 4))];

        charLow.setBypass();
        dipBand.setBypass();

        const bool steep18 = (model == 0 || model == 3 || model == 6);
        if (hpfHz > 22.0f)
            hpf.setHighPass (hpfHz, steep18 ? 0.78f : 0.7071f, steep18);
        else
            hpf.setBypass();

        if (model == 0) // Modern Surgical (Pro)
        {
            low.setLowShelf (fLow, lowDb, 0.7071f);
            mid.setBell     (fMid, midDb, 1.60f);
        }
        else if (model == 1) // Modern Mastering
        {
            low.setLowShelf (fLow, lowDb, 0.48f);
            mid.setBell     (fMid, midDb, 0.58f);
        }
        else if (model == 2) // Pop Air EQ
        {
            low.setLowShelf (fLow * 0.92f, lowDb * 1.08f, 0.60f);
            if (lowDb > 0.25f)
                dipBand.setBell (fLow * 2.20f, -lowDb * 0.34f, 1.15f);
            mid.setBell (fMid, midDb, 0.92f);
        }
        else if (model == 3) // Neve 1073 (Studios)
        {
            charLow.setLowShelf (105.0f, 0.50f, 0.65f);
            low.setLowShelf     (fLow, lowDb, 0.56f);
            mid.setBell         (fMid, midDb, 0.72f + std::abs (midDb) * 0.025f);
        }
        else if (model == 4) // Pultec EQP-1A (Studios)
        {
            charLow.setLowShelf (68.0f, 0.45f, 0.60f);
            low.setLowShelf     (fLow, lowDb * 1.10f, 0.54f);
            if (lowDb > 0.30f)
                dipBand.setBell (fLow * 2.35f, -lowDb * 0.46f, 1.05f);
            mid.setBell (fMid, midDb, 0.56f);
        }
        else if (model == 5) // API 550A (Studios — Proportional Q)
        {
            charLow.setLowShelf (44.0f, -0.35f, 0.72f);
            const float lowQ = 0.72f + std::abs (lowDb) * 0.068f;
            const float midQ = 0.58f + std::abs (midDb) * 0.190f;
            low.setLowShelf (fLow, lowDb, lowQ);
            mid.setBell     (fMid, midDb, midQ);
        }
        else // 6: SSL 4000E (Studios)
        {
            const float lowQ = 0.80f + std::abs (lowDb) * 0.040f;
            const float midQ = 0.85f + std::abs (midDb) * 0.150f;
            low.setLowShelf (fLow, lowDb, lowQ);
            mid.setBell     (fMid, midDb, midQ);
        }
    }

    inline void processStereoBlock (float* L, float* R, int numSamples) noexcept
    {
        hpf.processStereoBlock     (L, R, numSamples);
        charLow.processStereoBlock (L, R, numSamples);
        low.processStereoBlock     (L, R, numSamples);
        dipBand.processStereoBlock (L, R, numSamples);
        mid.processStereoBlock     (L, R, numSamples);
    }

    inline void processMonoBlock (float* buf, int numSamples) noexcept
    {
        hpf.processMonoBlock     (buf, numSamples);
        charLow.processMonoBlock (buf, numSamples);
        low.processMonoBlock     (buf, numSamples);
        dipBand.processMonoBlock (buf, numSamples);
        mid.processMonoBlock     (buf, numSamples);
    }

private:
    double sr = 44100.0;
    TptSvfStereo hpf, charLow, low, dipBand, mid;
};

// Banda aguda (7 consolas x 5 frecuencias) corriendo dentro del bloque 2x HQ
class ModernEqHighStage
{
public:
    void prepare (double sampleRate)
    {
        sr = sampleRate > 0.0 ? sampleRate : 88200.0;
        charHigh.prepare (sr);
        high.prepare (sr);
        highSoften.prepare (sr);
        reset();
    }

    void reset()
    {
        charHigh.reset();
        high.reset();
        highSoften.reset();
    }

    void updateParameters (int eqModel, int highFreqIdx, float highDb)
    {
        static constexpr std::array<std::array<float, 5>, 7> highFreqTable {{
            { 6000.0f, 10000.0f, 12000.0f, 16000.0f, 20000.0f }, // 0: Modern Surgical (Pro)
            { 8000.0f, 10000.0f, 12000.0f, 16000.0f, 20000.0f }, // 1: Modern Mastering
            { 6000.0f,  8000.0f, 12000.0f, 16000.0f, 20000.0f }, // 2: Pop Air EQ
            { 8000.0f, 10000.0f, 12000.0f, 16000.0f, 20000.0f }, // 3: Neve 1073
            { 3000.0f,  5000.0f,  8000.0f, 12000.0f, 16000.0f }, // 4: Pultec EQP-1A
            { 5000.0f,  7000.0f, 10000.0f, 12500.0f, 15000.0f }, // 5: API 550A
            { 6000.0f,  9000.0f, 12000.0f, 15000.0f, 18000.0f }  // 6: SSL 4000E
        }};

        const int model = std::clamp (eqModel, 0, 6);
        const float fHigh = highFreqTable[static_cast<size_t> (model)][static_cast<size_t> (std::clamp (highFreqIdx, 0, 4))];

        charHigh.setBypass();
        highSoften.setBypass();

        if (model == 0) // Modern Surgical
            high.setHighShelf (fHigh, highDb, 0.7071f);
        else if (model == 1) // Modern Mastering
            high.setHighShelf (fHigh, highDb, 0.48f);
        else if (model == 2) // Pop Air EQ
            high.setHighShelf (fHigh * 0.85f, highDb * 1.10f, 0.52f);
        else if (model == 3) // Neve 1073
        {
            charHigh.setHighShelf (16500.0f, -0.55f, 0.70f);
            high.setHighShelf     (fHigh, highDb, 0.58f);
        }
        else if (model == 4) // Pultec EQP-1A
        {
            charHigh.setBell (12500.0f, 0.40f, 0.62f);
            high.setBell     (fHigh, highDb * 1.06f, 0.62f);
            if (highDb > 0.5f)
                highSoften.setHighShelf (17500.0f, -highDb * 0.14f, 0.70f);
        }
        else if (model == 5) // API 550A
        {
            const float highQ = 0.70f + std::abs (highDb) * 0.062f;
            high.setHighShelf (fHigh, highDb, highQ);
        }
        else // 6: SSL 4000E
        {
            const float highQ = 0.76f + std::abs (highDb) * 0.045f;
            high.setHighShelf (fHigh, highDb, highQ);
        }

        anyActive = charHigh.isActive() || high.isActive() || highSoften.isActive();
    }

    bool isActive() const noexcept { return anyActive; }

    inline void processStereoBlock (float* L, float* R, int numSamples) noexcept
    {
        if (! anyActive) return;
        charHigh.processStereoBlock   (L, R, numSamples);
        high.processStereoBlock       (L, R, numSamples);
        highSoften.processStereoBlock (L, R, numSamples);
    }

    inline void processMonoBlock (float* buf, int numSamples) noexcept
    {
        if (! anyActive) return;
        charHigh.processMonoBlock   (buf, numSamples);
        high.processMonoBlock       (buf, numSamples);
        highSoften.processMonoBlock (buf, numSamples);
    }

private:
    double sr = 88200.0;
    bool anyActive = false;
    TptSvfStereo charHigh, high, highSoften;
};

//==============================================================================
// ModernChannelEq1x (EQ independiente por microfono 2/3/4 — 7 modelos!)
// 0 muestras de latencia, 0.0% CPU en OFF o cuando todas las bandas estan planas
//==============================================================================
class ModernChannelEq1x
{
public:
    void prepare (double sampleRate)
    {
        linStage.prepare  (sampleRate);
        highStage.prepare (sampleRate);
        reset();
    }

    void reset()
    {
        linStage.reset();
        highStage.reset();
    }

    void updateParameters (bool enabled, int eqModel, float hpfHz,
                           int lowFreqIdx, float lowDb,
                           int midFreqIdx, float midDb,
                           int highFreqIdx, float highDb)
    {
        if (! enabled)
        {
            if (active) reset();
            active = false;
            return;
        }

        const bool anyBandMoved = (hpfHz > 22.0f)
                               || (std::abs (lowDb)  >= 0.01f)
                               || (std::abs (midDb)  >= 0.01f)
                               || (std::abs (highDb) >= 0.01f);
        if (! anyBandMoved)
        {
            if (active) reset();
            active = false;
            return;
        }

        const int m = std::clamp (eqModel, 0, 6);
        linStage.updateParameters  (m, hpfHz, lowFreqIdx, lowDb, midFreqIdx, midDb, highFreqIdx, highDb);
        highStage.updateParameters (m, highFreqIdx, highDb);
        active = true;
    }

    bool isActive() const noexcept { return active; }

    inline void processStereoBlock (float* L, float* R, int numSamples) noexcept
    {
        if (! active) return;
        linStage.processStereoBlock  (L, R, numSamples);
        highStage.processStereoBlock (L, R, numSamples);
    }

    inline void processMonoBlock (float* buf, int numSamples) noexcept
    {
        if (! active) return;
        linStage.processMonoBlock  (buf, numSamples);
        highStage.processMonoBlock (buf, numSamples);
    }

private:
    bool active = false;
    ModernSurgicalEQ  linStage;
    ModernEqHighStage highStage;
};

//==============================================================================
// ModernDynamicsStage (Bloques en registros CPU + Auto-Gain RMS inteligente)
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
                const float ratioDb  = AnalogDspFast::fastGainToDb ((preRms + 1.0e-6f) / (postRms + 1.0e-6f));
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

            const float compL = inL * AnalogDspFast::fastDbToGain (-grL) * makeupLin;
            const float compR = inR * AnalogDspFast::fastDbToGain (-grR) * makeupLin;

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
// ModernConsoleChain v2.4 (2x HQ Inteligente + AIR & WGT Simultaneos!)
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
        weight1x.prepare (baseSampleRate);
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
        weight1x.reset();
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
    void  clearGr() noexcept      { activeGrDb.store (0.0f, std::memory_order_relaxed); }

    void updatePreamp (int circuit, float glueDrive)
    {
        ep1Lin1x.configure (circuit, glueDrive);
    }

    void updateEq (int eqModel, float hpfHz,
                   int lowFreqIdx, float lowDb,
                   int midFreqIdx, float midDb,
                   int highFreqIdx, float highDb,
                   float airAmt, float weightAmt)
    {
        eqLin1x.updateParameters  (eqModel, hpfHz, lowFreqIdx, lowDb, midFreqIdx, midDb, highFreqIdx, highDb);
        eqHigh2x.updateParameters (eqModel, highFreqIdx, highDb);
        eqHigh1x.updateParameters (eqModel, highFreqIdx, highDb);
        currentAirAmt    = std::clamp (airAmt,    0.0f, 1.0f);
        currentWeightAmt = std::clamp (weightAmt, 0.0f, 1.0f);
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
        const bool weightActive   = s.eqOn && (currentWeightAmt > 0.002f);
        const bool parallelActive = s.parallelOn && (s.parallelAmount > 0.001f);
        const bool compBeforeEq   = (s.routingOrder == 1);

        const int n = buffer.getNumSamples();
        auto* ptrL = buffer.getWritePointer (0);
        auto* ptrR = buffer.getWritePointer (1);

        auto runEqLinear1x = [&] ()
        {
            if (s.eqOn)
            {
                eqLin1x.processStereoBlock (ptrL, ptrR, n);
                if (weightActive)
                    weight1x.processStereoBlock (ptrL, ptrR, n, currentWeightAmt);
            }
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
    }

private:
    juce::dsp::Oversampling<float> oversampling;
    std::vector<float> bypassDelayL, bypassDelayR;
    int bypassLatencySamples = 0;
    size_t bypassWritePos = 0;
    bool wasBypassedHq = false;

    EP1LinearStage ep1Lin1x;
    ModernSurgicalEQ eqLin1x;
    ModernWeightStage weight1x;
    ModernEqHighStage eqHigh2x, eqHigh1x;
    ModernDynamicsStage dyn1x;

    EP1NonlinearStage ep1Sat2x, ep1Sat1x;
    FreshAirExciterStage air2x, air1x;

    float currentAirAmt = 0.0f;
    float currentWeightAmt = 0.0f;
    bool hqInitialized = false;
    bool lastHqActive = true;
    std::atomic<float> activeGrDb { 0.0f };
};
