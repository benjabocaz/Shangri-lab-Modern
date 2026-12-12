#include "PluginEditor.h"
#include <queue>

#if HAS_CUSTOM_ASSETS
 #include "BinaryData.h"
#endif

namespace
{
    juce::Image fitImageToMax (const juce::Image& img, int maxW, int maxH)
    {
        if (! img.isValid()) return img;
        const int w = img.getWidth();
        const int h = img.getHeight();
        if (w <= maxW && h <= maxH) return img;

        const float scale = std::min (static_cast<float> (maxW) / static_cast<float> (w),
                                      static_cast<float> (maxH) / static_cast<float> (h));
        const int nw = std::max (1, static_cast<int> (std::round (w * scale)));
        const int nh = std::max (1, static_cast<int> (std::round (h * scale)));
        return img.rescaled (nw, nh, juce::Graphics::highResamplingQuality);
    }

    void removeGreenScreen (juce::Image& img, bool trimBottomBand = false)
    {
        if (! img.isValid()) return;

        juce::Image argb = img.convertedToFormat (juce::Image::ARGB);
        const int w = argb.getWidth();
        const int h = argb.getHeight();
        const int effectiveBottom = trimBottomBand ? static_cast<int> (h * 0.84f) : h;

        juce::Image::BitmapData data (argb, juce::Image::BitmapData::readWrite);

        for (int y = 0; y < h; ++y)
        {
            for (int x = 0; x < w; ++x)
            {
                if (y >= effectiveBottom)
                {
                    data.setPixelColour (x, y, juce::Colour (0x00000000));
                    continue;
                }

                const auto px = data.getPixelColour (x, y);
                const int r = static_cast<int> (px.getRed());
                const int g = static_cast<int> (px.getGreen());
                const int b = static_cast<int> (px.getBlue());

                const int excessGreen = g - std::max (r, b);

                if (g > 85 && excessGreen > 34)
                {
                    data.setPixelColour (x, y, juce::Colour (0x00000000));
                }
                else if (g > 70 && excessGreen > 14)
                {
                    const float spill = std::clamp ((static_cast<float> (excessGreen) - 14.0f) / 22.0f, 0.0f, 1.0f);
                    const int newAlpha = static_cast<int> (std::round (px.getAlpha() * (1.0f - spill)));
                    const int clampedG = std::min (g, std::max (r, b) + 12);
                    data.setPixelColour (x, y, juce::Colour::fromRGBA (static_cast<juce::uint8> (r),
                                                                      static_cast<juce::uint8> (clampedG),
                                                                      static_cast<juce::uint8> (b),
                                                                      static_cast<juce::uint8> (std::clamp (newAlpha, 0, 255))));
                }
            }
        }

        img = argb;
    }

    // Recorte inteligente para FRFR Guitar Blanco, FRFR Bass y Line / Direct:
    // Respeta transparencia PNG nativa, green screen o fondo uniforme via BFS desde bordes exteriores.
    void prepareSmartSourceCutout (juce::Image& img)
    {
        if (! img.isValid()) return;

        juce::Image argb = img.convertedToFormat (juce::Image::ARGB);
        const int w = argb.getWidth();
        const int h = argb.getHeight();
        if (w < 4 || h < 4) { img = argb; return; }

        bool alreadyTransparent = false;
        bool isGreenBg = false;
        int bgR = 255, bgG = 255, bgB = 255;

        {
            juce::Image::BitmapData data (argb, juce::Image::BitmapData::readOnly);
            const auto c0 = data.getPixelColour (0, 0);
            const auto c1 = data.getPixelColour (w - 1, 0);
            const auto c2 = data.getPixelColour (0, h - 1);
            const auto c3 = data.getPixelColour (w - 1, h - 1);

            if (c0.getAlpha() < 24 && c1.getAlpha() < 24 && c2.getAlpha() < 24 && c3.getAlpha() < 24)
                alreadyTransparent = true;

            bgR = (static_cast<int> (c0.getRed())   + c1.getRed()   + c2.getRed()   + c3.getRed())   / 4;
            bgG = (static_cast<int> (c0.getGreen()) + c1.getGreen() + c2.getGreen() + c3.getGreen()) / 4;
            bgB = (static_cast<int> (c0.getBlue())  + c1.getBlue()  + c2.getBlue()  + c3.getBlue())  / 4;

            if (! alreadyTransparent && bgG > 90 && (bgG - std::max (bgR, bgB)) > 32)
                isGreenBg = true;
        }

        if (isGreenBg)
        {
            removeGreenScreen (argb, false);
        }
        else if (! alreadyTransparent)
        {
            juce::Image::BitmapData data (argb, juce::Image::BitmapData::readWrite);
            std::vector<std::uint8_t> visited (static_cast<size_t> (w * h), 0);
            std::queue<int> q;

            auto isBgLike = [&] (int x, int y) noexcept -> bool
            {
                const auto px = data.getPixelColour (x, y);
                const int dr = std::abs (static_cast<int> (px.getRed())   - bgR);
                const int dg = std::abs (static_cast<int> (px.getGreen()) - bgG);
                const int db = std::abs (static_cast<int> (px.getBlue())  - bgB);
                return (dr + dg + db) <= 46;
            };

            auto pushIfBg = [&] (int x, int y)
            {
                const int idx = y * w + x;
                if (! visited[static_cast<size_t> (idx)] && isBgLike (x, y))
                {
                    visited[static_cast<size_t> (idx)] = 1;
                    q.push (idx);
                }
            };

            for (int x = 0; x < w; ++x) { pushIfBg (x, 0); pushIfBg (x, h - 1); }
            for (int y = 0; y < h; ++y) { pushIfBg (0, y); pushIfBg (w - 1, y); }

            while (! q.empty())
            {
                const int idx = q.front();
                q.pop();
                const int x = idx % w;
                const int y = idx / w;
                data.setPixelColour (x, y, juce::Colour (0x00000000));

                if (x > 0)     pushIfBg (x - 1, y);
                if (x + 1 < w) pushIfBg (x + 1, y);
                if (y > 0)     pushIfBg (x, y - 1);
                if (y + 1 < h) pushIfBg (x, y + 1);
            }

            for (int y = 1; y < h - 1; ++y)
            {
                for (int x = 1; x < w - 1; ++x)
                {
                    const size_t idx = static_cast<size_t> (y * w + x);
                    if (visited[idx]) continue;
                    const int bgNeighbors = static_cast<int> (visited[idx - 1]) + static_cast<int> (visited[idx + 1])
                                          + static_cast<int> (visited[idx - static_cast<size_t> (w)])
                                          + static_cast<int> (visited[idx + static_cast<size_t> (w)]);
                    if (bgNeighbors > 0)
                    {
                        const auto px = data.getPixelColour (x, y);
                        const int dr = std::abs (static_cast<int> (px.getRed())   - bgR);
                        const int dg = std::abs (static_cast<int> (px.getGreen()) - bgG);
                        const int db = std::abs (static_cast<int> (px.getBlue())  - bgB);
                        const int diff = dr + dg + db;
                        if (diff < 88)
                        {
                            const float a = std::clamp ((static_cast<float> (diff) - 36.0f) / 52.0f, 0.0f, 1.0f);
                            data.setPixelColour (x, y, px.withMultipliedAlpha (a));
                        }
                    }
                }
            }
        }

        int minX = w, minY = h, maxX = -1, maxY = -1;
        {
            juce::Image::BitmapData data (argb, juce::Image::BitmapData::readOnly);
            for (int y = 0; y < h; ++y)
            {
                for (int x = 0; x < w; ++x)
                {
                    if (data.getPixelColour (x, y).getAlpha() > 14)
                    {
                        if (x < minX) minX = x;
                        if (x > maxX) maxX = x;
                        if (y < minY) minY = y;
                        if (y > maxY) maxY = y;
                    }
                }
            }
        }

        if (maxX >= minX && maxY >= minY)
            img = argb.getClippedImage ({ minX, minY, maxX - minX + 1, maxY - minY + 1 }).createCopy();
        else
            img = argb;
    }

    struct ModernRoomGeometry
    {
        float yTopRatio  = 0.62f;
        float yBotRatio  = 0.96f;
        float backHalfW  = 0.22f;
        float frontHalfW = 0.365f;
        float minScale   = 0.64f;
        float maxScale   = 1.15f;
    };

    ModernRoomGeometry getModernRoomGeometry (int /*roomIdx*/) noexcept
    {
        // Trapezoide acotado al piso real: los atriles 3/4:FMT nunca pisan los ventanales laterales!
        return { 0.62f, 0.96f, 0.22f, 0.365f, 0.64f, 1.15f };
    }
}

//==============================================================================
// SharedModernAssets (Lazy Loading de salas y 9 fuentes — ~70% menos RAM UI!)
//==============================================================================
juce::Image SharedModernAssets::loadBinaryResourceImage (int resIdx)
{
#if HAS_CUSTOM_ASSETS
    if (resIdx < 0 || resIdx >= BinaryData::namedResourceListSize)
        return {};
    int dataSize = 0;
    if (const char* data = BinaryData::getNamedResource (BinaryData::namedResourceList[resIdx], dataSize))
        return juce::ImageFileFormat::loadFrom (data, static_cast<size_t> (dataSize));
#else
    (void) resIdx;
#endif
    return {};
}

SharedModernAssets::SharedModernAssets()
{
#if HAS_CUSTOM_ASSETS
    for (int i = 0; i < BinaryData::namedResourceListSize; ++i)
    {
        const juce::String resName (BinaryData::namedResourceList[i]);

        if (resName.containsIgnoreCase ("room_metro") || resName.containsIgnoreCase ("metro"))
            roomResIdx[0] = i;
        else if (resName.containsIgnoreCase ("room_booth") || resName.containsIgnoreCase ("booth"))
            roomResIdx[1] = i;
        else if (resName.containsIgnoreCase ("audiophile_hiend"))
            audiophileResIdx = i;
        else if (resName.containsIgnoreCase ("vinyl_turntable"))
            translationResIdx[0] = i;
        else if (resName.containsIgnoreCase ("car_cabin"))
            translationResIdx[1] = i;
        else if (resName.containsIgnoreCase ("earbuds_binaural"))
            translationResIdx[2] = i;
        else if (resName.containsIgnoreCase ("smartphone_dock"))
            translationResIdx[3] = i;
        else if (resName.containsIgnoreCase ("boombox_bt"))
            translationResIdx[4] = i;
        else if (resName.containsIgnoreCase ("vintage_radio"))
            translationResIdx[5] = i;
        else if (resName.containsIgnoreCase ("megaphone_stand"))
            translationResIdx[6] = i;
        else if (resName.containsIgnoreCase ("frfr_guitar"))
            frfrGuitarResIdx = i;
        else if (resName.containsIgnoreCase ("frfr_bass"))
            frfrBassResIdx = i;
        else if (resName.containsIgnoreCase ("line_mono") || resName.containsIgnoreCase ("line_direct"))
            lineDirectResIdx = i;
        else if (resName.containsIgnoreCase ("src_vocals"))        sourceResIdx[0] = i;
        else if (resName.containsIgnoreCase ("src_drums"))         sourceResIdx[1] = i;
        else if (resName.containsIgnoreCase ("src_ensemble"))      sourceResIdx[2] = i;
        else if (resName.containsIgnoreCase ("src_monitors"))      sourceResIdx[3] = i;
        else if (resName.containsIgnoreCase ("src_guitar_mono"))   sourceResIdx[4] = i;
        else if (resName.containsIgnoreCase ("src_guitar_stereo")) sourceResIdx[5] = i;
        else if (resName.containsIgnoreCase ("src_bass"))          sourceResIdx[6] = i;
        else if (resName.containsIgnoreCase ("mic_far_l"))
        {
            if (auto img = loadBinaryResourceImage (i); img.isValid())
            { auto m = fitImageToMax (img, 460, 460); removeGreenScreen (m, false); farMicImgs[0] = m; }
        }
        else if (resName.containsIgnoreCase ("mic_far_r"))
        {
            if (auto img = loadBinaryResourceImage (i); img.isValid())
            { auto m = fitImageToMax (img, 460, 460); removeGreenScreen (m, false); farMicImgs[1] = m; }
        }
        else if (resName.containsIgnoreCase ("mic_main_mono"))
        {
            if (auto img = loadBinaryResourceImage (i); img.isValid())
            { auto m = fitImageToMax (img, 460, 460); removeGreenScreen (m, false); micImgs[0] = m; }
        }
        else if (resName.containsIgnoreCase ("mic_main_xy"))
        {
            if (auto img = loadBinaryResourceImage (i); img.isValid())
            { auto m = fitImageToMax (img, 460, 460); removeGreenScreen (m, false); micImgs[1] = m; }
        }
        else if (resName.containsIgnoreCase ("mic_stereo_pair"))
        {
            if (auto img = loadBinaryResourceImage (i); img.isValid())
            { auto m = fitImageToMax (img, 460, 460); removeGreenScreen (m, false); micImgs[2] = m; }
        }
    }
#endif
}

juce::Image SharedModernAssets::loadRoomRawTemp (int roomIdx) const
{
    const auto slot = static_cast<size_t> (std::clamp (roomIdx, 0, 1));
    if (roomResIdx[slot] >= 0)
    {
        if (auto img = loadBinaryResourceImage (roomResIdx[slot]); img.isValid())
            return fitImageToMax (img, 1400, 700);
    }
    return {};
}

const juce::Image& SharedModernAssets::getSourceImage (int idx)
{
    const auto u = static_cast<size_t> (std::clamp (idx, 0, 6));
    if (! sourceImgs[u].isValid() && sourceResIdx[u] >= 0)
    {
        if (auto img = loadBinaryResourceImage (sourceResIdx[u]); img.isValid())
        {
            const int maxD = (u < 4) ? 520 : 480;
            auto s = fitImageToMax (img, maxD, maxD);
            removeGreenScreen (s, u == 5);
            sourceImgs[u] = s;
        }
    }
    return sourceImgs[u];
}

const juce::Image& SharedModernAssets::getLineDirectImage()
{
    if (! lineDirectImg.isValid() && lineDirectResIdx >= 0)
    {
        if (auto img = loadBinaryResourceImage (lineDirectResIdx); img.isValid())
        {
            auto s = fitImageToMax (img, 480, 360);
            prepareSmartSourceCutout (s);
            lineDirectImg = s;
        }
    }
    return lineDirectImg;
}

const juce::Image& SharedModernAssets::getFrfrGuitarImage()
{
    if (! frfrGuitarImg.isValid() && frfrGuitarResIdx >= 0)
    {
        if (auto img = loadBinaryResourceImage (frfrGuitarResIdx); img.isValid())
        {
            auto s = fitImageToMax (img, 480, 480);
            prepareSmartSourceCutout (s);
            frfrGuitarImg = s;
        }
    }
    return frfrGuitarImg;
}

const juce::Image& SharedModernAssets::getFrfrBassImage()
{
    if (! frfrBassImg.isValid() && frfrBassResIdx >= 0)
    {
        if (auto img = loadBinaryResourceImage (frfrBassResIdx); img.isValid())
        {
            auto s = fitImageToMax (img, 480, 480);
            prepareSmartSourceCutout (s);
            frfrBassImg = s;
        }
    }
    return frfrBassImg;
}

const juce::Image& SharedModernAssets::getAudiophileImage()
{
    if (! audiophileImg.isValid() && audiophileResIdx >= 0)
    {
        if (auto img = loadBinaryResourceImage (audiophileResIdx); img.isValid())
        {
            auto s = fitImageToMax (img, 640, 640);
            prepareSmartSourceCutout (s);
            audiophileImg = s;
        }
    }
    return audiophileImg;
}

const juce::Image& SharedModernAssets::getTranslationImage (int idx)
{
    const auto u = static_cast<size_t> (std::clamp (idx, 0, 6));
    if (! translationImgs[u].isValid() && translationResIdx[u] >= 0)
    {
        if (auto img = loadBinaryResourceImage (translationResIdx[u]); img.isValid())
        {
            auto s = fitImageToMax (img, 640, 640);
            prepareSmartSourceCutout (s);
            translationImgs[u] = s;
        }
    }
    return translationImgs[u];
}

const juce::Image& SharedModernAssets::getOrCreateKnobCapCache (int diameterPx)
{
    const int d = std::clamp (diameterPx, 16, 160);
    auto it = knobCapCache.find (d);
    if (it != knobCapCache.end())
        return it->second;

    constexpr int scale = 2;
    const int pad = 6 * scale;
    const int imgSize = d * scale + pad * 2;
    juce::Image img (juce::Image::ARGB, imgSize, imgSize, true);

    const float cx = static_cast<float> (imgSize) * 0.5f;
    const float cy = static_cast<float> (imgSize) * 0.5f;
    const float R  = static_cast<float> (d * scale) * 0.5f;
    const float capR = R * 0.72f;

    {
        juce::Graphics g (img);
        for (int s = 3; s >= 1; --s)
        {
            const float spread = static_cast<float> (s) * 2.2f;
            const float alpha  = 0.14f * static_cast<float> (4 - s);
            g.setColour (juce::Colours::black.withAlpha (alpha));
            g.fillEllipse (cx - R + 1.0f, cy - R + 3.2f * scale + spread * 0.35f,
                           R * 2.0f + spread * 0.25f, R * 2.0f + spread * 0.25f);
        }

        juce::ColourGradient skirt (juce::Colour (0xff3a424d), cx - R * 0.55f, cy - R * 0.55f,
                                    juce::Colour (0xff10141a), cx + R * 0.65f, cy + R * 0.65f, true);
        g.setGradientFill (skirt);
        g.fillEllipse (cx - R, cy - R, R * 2.0f, R * 2.0f);

        g.setColour (juce::Colour (0xff788596).withAlpha (0.62f));
        g.drawEllipse (cx - R + 1.0f, cy - R + 1.0f, R * 2.0f - 2.0f, R * 2.0f - 2.0f, 1.5f);
    }

    {
        juce::Image::BitmapData bm (img, juce::Image::BitmapData::readWrite);
        const int x0 = std::max (0, static_cast<int> (std::floor (cx - capR - 2.0f)));
        const int x1 = std::min (imgSize - 1, static_cast<int> (std::ceil  (cx + capR + 2.0f)));
        const int y0 = std::max (0, static_cast<int> (std::floor (cy - capR - 2.0f)));
        const int y1 = std::min (imgSize - 1, static_cast<int> (std::ceil  (cy + capR + 2.0f)));

        for (int py = y0; py <= y1; ++py)
        {
            const float dy = static_cast<float> (py) - cy;
            for (int px = x0; px <= x1; ++px)
            {
                const float dx = static_cast<float> (px) - cx;
                const float dist = std::hypot (dx, dy);
                if (dist > capR + 1.0f) continue;

                const float ang = std::atan2 (dy, dx);
                const float c2 = std::cos (2.0f * (ang + 0.68f));
                const float c1 = std::cos (ang + 2.35f);
                const float rNorm = std::clamp (dist / capR, 0.0f, 1.0f);
                const float rings = 0.032f * std::sin (dist * 1.45f);

                float lum = 0.66f + 0.25f * c2 + 0.08f * c1 + rings;
                if (rNorm > 0.88f)
                    lum += (rNorm - 0.88f) * 1.15f * (0.4f + 0.6f * std::max (0.0f, c1));

                lum = std::clamp (lum, 0.24f, 0.96f);

                const auto rCol = static_cast<juce::uint8> (std::clamp (static_cast<int> (std::round (lum * 246.0f)), 0, 255));
                const auto gCol = static_cast<juce::uint8> (std::clamp (static_cast<int> (std::round (lum * 250.0f)), 0, 255));
                const auto bCol = static_cast<juce::uint8> (std::clamp (static_cast<int> (std::round (lum * 255.0f)), 0, 255));

                if (dist <= capR - 0.6f)
                {
                    bm.setPixelColour (px, py, juce::Colour::fromRGBA (rCol, gCol, bCol, 255));
                }
                else
                {
                    const float edgeAlpha = std::clamp (capR + 0.6f - dist, 0.0f, 1.0f);
                    const auto existing = bm.getPixelColour (px, py);
                    const auto blended = existing.interpolatedWith (juce::Colour::fromRGBA (rCol, gCol, bCol, 255), edgeAlpha);
                    bm.setPixelColour (px, py, blended);
                }
            }
        }
    }

    {
        juce::Graphics g (img);
        g.setColour (juce::Colour (0xff191e26).withAlpha (0.72f));
        g.drawEllipse (cx - capR, cy - capR, capR * 2.0f, capR * 2.0f, 1.5f);
    }

    auto res = knobCapCache.emplace (d, std::move (img));
    return res.first->second;
}

const juce::Image& SharedModernAssets::getOrCreateVuFaceplate (int width, int height, bool showGR)
{
    const int w = std::max (16, width);
    const int h = std::max (16, height);

    juce::Image& target = showGR ? vuFaceGr : vuFaceOut;
    int& cachedW = showGR ? vuGrW : vuOutW;
    int& cachedH = showGR ? vuGrH : vuOutH;

    if (target.isValid() && cachedW == w && cachedH == h)
        return target;

    constexpr int retinaScale = 2;
    target = juce::Image (juce::Image::RGB, w * retinaScale, h * retinaScale, true);
    juce::Graphics g (target);
    g.addTransform (juce::AffineTransform::scale (static_cast<float> (retinaScale)));

    g.fillAll (juce::Colour (0xff12171f));

    auto r = juce::Rectangle<float> (0.0f, 0.0f, static_cast<float> (w), static_cast<float> (h)).reduced (1.0f);
    g.setColour (juce::Colour (0xff10141b));
    g.fillRoundedRectangle (r, 5.0f);
    g.setColour (juce::Colour (0xff64758c));
    g.drawRoundedRectangle (r, 5.0f, 1.4f);

    auto glass = r.reduced (3.5f);
    juce::ColourGradient lamp (juce::Colour (0xffe8f4ff), glass.getCentreX(), glass.getBottom(),
                               juce::Colour (0xff8db2d6), glass.getCentreX(), glass.getY(), true);
    g.setGradientFill (lamp);
    g.fillRoundedRectangle (glass, 3.0f);

    const float pivotX = glass.getCentreX();
    const float pivotY = glass.getBottom() + 14.0f;
    const float rad = glass.getHeight() + 5.0f;

    juce::Path scaleArc;
    scaleArc.addCentredArc (pivotX, pivotY, rad * 0.86f, rad * 0.86f, 0.0f, -0.75f, 0.75f, true);
    g.setColour (juce::Colour (0xff131b24));
    g.strokePath (scaleArc, juce::PathStrokeType (1.4f));

    juce::Path redArc;
    redArc.addCentredArc (pivotX, pivotY, rad * 0.86f, rad * 0.86f, 0.0f, 0.35f, 0.75f, true);
    g.setColour (juce::Colour (0xffd93829));
    g.strokePath (redArc, juce::PathStrokeType (2.4f));

    g.setColour (juce::Colour (0xff131b24));
    g.setFont (juce::Font (juce::FontOptions (9.2f).withStyle ("Bold")));
    g.drawText (showGR ? "GR  dB" : "VU  OUT", glass.reduced (6.0f, 2.0f), juce::Justification::bottomLeft);
    g.drawText ("-20    -10    -5    0   +3", glass.reduced (8.0f, 3.0f), juce::Justification::centredTop);

    cachedW = w;
    cachedH = h;
    return target;
}

const juce::Image& SharedModernAssets::getOrCreateEditorBg (int width, int height, ModernViewMode viewMode)
{
    const int w = std::max (1, width);
    const int h = std::max (1, height);

    juce::Image& target = (viewMode == ModernViewMode::Rack)  ? bgRack
                        : (viewMode == ModernViewMode::Stage) ? bgExpanded
                                                              : bgNormal;
    int& cachedW = (viewMode == ModernViewMode::Rack)  ? bgRackW
                 : (viewMode == ModernViewMode::Stage) ? bgExpW
                                                       : bgNormW;
    int& cachedH = (viewMode == ModernViewMode::Rack)  ? bgRackH
                 : (viewMode == ModernViewMode::Stage) ? bgExpH
                                                       : bgNormH;

    if (target.isValid() && cachedW == w && cachedH == h)
        return target;

    constexpr int retinaScale = 2;
    target = juce::Image (juce::Image::RGB, w * retinaScale, h * retinaScale, true);
    juce::Graphics g (target);
    g.addTransform (juce::AffineTransform::scale (static_cast<float> (retinaScale)));
    g.setImageResamplingQuality (juce::Graphics::highResamplingQuality);

    juce::Rectangle<int> bounds (0, 0, w, h);

    juce::ColourGradient chassisBg (juce::Colour (0xff232933), 0.0f, 0.0f,
                                    juce::Colour (0xff0f1319), 0.0f, static_cast<float> (h), false);
    g.setGradientFill (chassisBg);
    g.fillRect (bounds);

    auto drawSideRail = [&] (juce::Rectangle<int> r)
    {
        juce::ColourGradient rail (juce::Colour (0xff2a323e), static_cast<float> (r.getX()), 0.0f,
                                   juce::Colour (0xff0d1117), static_cast<float> (r.getRight()), 0.0f, false);
        g.setGradientFill (rail);
        g.fillRect (r);
        g.setColour (juce::Colour (0xff526074).withAlpha (0.35f));
        g.drawVerticalLine (r.getX() + 1, 0.0f, static_cast<float> (h));
        g.drawVerticalLine (r.getRight() - 2, 0.0f, static_cast<float> (h));
    };
    drawSideRail (bounds.removeFromLeft (18));
    drawSideRail (bounds.removeFromRight (18));

    auto header = bounds.removeFromTop (68);
    juce::ColourGradient hdrGrad (juce::Colour (0xff171d26), 0.0f, 0.0f,
                                  juce::Colour (0xff0e1218), 0.0f, 68.0f, false);
    g.setGradientFill (hdrGrad);
    g.fillRect (header);
    g.setColour (juce::Colour (0xff48aef7).withAlpha (0.55f));
    g.drawHorizontalLine (header.getBottom() - 1, static_cast<float> (header.getX()), static_cast<float> (header.getRight()));

    {
        // Titulo cursiva dorada neon centrado verticalmente en header limpio (paridad Studios/Live)
        const auto installedFonts = juce::Font::findAllTypefaceNames();
        juce::String scriptName;
        float scriptSize = 33.0f;

        if (installedFonts.contains ("SignPainter", true))
        {
            scriptName = "SignPainter";
            scriptSize = 35.5f;
        }
        else if (installedFonts.contains ("Brush Script MT", true))
        {
            scriptName = "Brush Script MT";
            scriptSize = 34.0f;
        }
        else if (installedFonts.contains ("Snell Roundhand", true))
        {
            scriptName = "Snell Roundhand";
            scriptSize = 33.5f;
        }
        else if (installedFonts.contains ("Apple Chancery", true))
        {
            scriptName = "Apple Chancery";
            scriptSize = 28.5f;
        }

        juce::FontOptions titleOpts (scriptSize);
        if (scriptName.isNotEmpty())
        {
            titleOpts = titleOpts.withName (scriptName);
            if (scriptName == "Snell Roundhand")
                titleOpts = titleOpts.withStyle ("Bold");
        }
        else
        {
            titleOpts = juce::FontOptions (27.0f).withStyle ("Bold Italic");
        }
        juce::Font titleFont (titleOpts);
        titleFont.setExtraKerningFactor (0.02f);
        g.setFont (titleFont);

        const juce::String neonTitle ("Shangri-Lab Moderna");
        const auto titleRect = juce::Rectangle<float> (static_cast<float> (header.getX()) + 16.0f,
                                                       static_cast<float> (header.getY()) + 10.0f,
                                                       360.0f, 48.0f);

        juce::ColourGradient neonWash (juce::Colour (0xffffaa22).withAlpha (0.17f),
                                       titleRect.getX() + 145.0f, titleRect.getCentreY(),
                                       juce::Colour (0x00ffaa22),
                                       titleRect.getX() + 145.0f, titleRect.getY() - 16.0f, true);
        g.setGradientFill (neonWash);
        g.fillEllipse (titleRect.getX() - 10.0f, titleRect.getY() - 6.0f, 320.0f, 56.0f);

        g.setColour (juce::Colour (0xffff8e0d).withAlpha (0.075f));
        for (int k = 0; k < 12; ++k)
        {
            const float a = static_cast<float> (k) * (juce::MathConstants<float>::twoPi / 12.0f);
            g.drawText (neonTitle, titleRect.translated (std::cos (a) * 3.1f, std::sin (a) * 3.1f),
                        juce::Justification::centredLeft, false);
        }

        g.setColour (juce::Colour (0xffffc233).withAlpha (0.16f));
        for (int k = 0; k < 8; ++k)
        {
            const float a = static_cast<float> (k) * (juce::MathConstants<float>::twoPi / 8.0f);
            g.drawText (neonTitle, titleRect.translated (std::cos (a) * 1.7f, std::sin (a) * 1.7f),
                        juce::Justification::centredLeft, false);
        }

        g.setColour (juce::Colour (0xffffe680).withAlpha (0.36f));
        g.drawText (neonTitle, titleRect.translated ( 0.8f,  0.0f), juce::Justification::centredLeft, false);
        g.drawText (neonTitle, titleRect.translated (-0.8f,  0.0f), juce::Justification::centredLeft, false);
        g.drawText (neonTitle, titleRect.translated ( 0.0f,  0.8f), juce::Justification::centredLeft, false);
        g.drawText (neonTitle, titleRect.translated ( 0.0f, -0.8f), juce::Justification::centredLeft, false);

        g.setColour (juce::Colour (0xfffffae6));
        g.drawText (neonTitle, titleRect, juce::Justification::centredLeft, false);
    }

    auto presetBar = bounds.removeFromTop (32);
    g.setColour (juce::Colour (0xff171d26));
    g.fillRect (presetBar);
    g.setColour (juce::Colour (0xff3c4859));
    g.drawHorizontalLine (presetBar.getBottom() - 1, static_cast<float> (presetBar.getX()), static_cast<float> (presetBar.getRight()));

    auto drawTitaniumPanel = [&] (juce::Rectangle<int> r, const juce::String& title)
    {
        auto rf = r.toFloat();
        juce::ColourGradient metal (juce::Colour (0xffc5ccd4), rf.getX(), rf.getY(),
                                    juce::Colour (0xff808892), rf.getRight(), rf.getBottom(), false);
        metal.addColour (0.45, juce::Colour (0xffa9b1ba));
        g.setGradientFill (metal);
        g.fillRoundedRectangle (rf, 6.0f);

        for (int y = r.getY() + 4; y < r.getBottom() - 4; y += 2)
        {
            const float a = ((y % 4) == 0) ? 0.042f : 0.018f;
            g.setColour (((y % 6) == 0) ? juce::Colours::black.withAlpha (0.025f) : juce::Colours::white.withAlpha (a));
            g.drawHorizontalLine (y, rf.getX() + 4.0f, rf.getRight() - 4.0f);
        }

        g.setColour (juce::Colours::white.withAlpha (0.42f));
        g.drawHorizontalLine (r.getY() + 1, rf.getX() + 6.0f, rf.getRight() - 6.0f);
        g.setColour (juce::Colours::black.withAlpha (0.28f));
        g.drawHorizontalLine (r.getBottom() - 2, rf.getX() + 6.0f, rf.getRight() - 6.0f);

        g.setColour (juce::Colour (0xff2e3642));
        g.drawRoundedRectangle (rf, 6.0f, 1.25f);

        auto drawScrew = [&] (float sx, float sy)
        {
            g.setColour (juce::Colour (0xff262c35));
            g.fillEllipse (sx, sy, 5.5f, 5.5f);
            g.setColour (juce::Colour (0xff788494));
            g.drawEllipse (sx, sy, 5.5f, 5.5f, 0.7f);
        };
        drawScrew (rf.getX() + 6.0f, rf.getY() + 6.0f);
        drawScrew (rf.getRight() - 12.0f, rf.getY() + 6.0f);

        g.setColour (juce::Colour (0xff12171e));
        g.setFont (juce::Font (juce::FontOptions (10.0f).withStyle ("Bold")));
        g.drawText (title, r.reduced (18, 5).removeFromTop (16), juce::Justification::centredLeft);
    };

    auto drawDarkStagePanel = [&] (juce::Rectangle<int> r, const juce::String& title)
    {
        g.setColour (juce::Colour (0xff161b23));
        g.fillRoundedRectangle (r.toFloat(), 6.0f);
        g.setColour (juce::Colour (0xff4d5c70));
        g.drawRoundedRectangle (r.toFloat(), 6.0f, 1.2f);

        g.setColour (juce::Colour (0xff78c8ff));
        g.setFont (juce::Font (juce::FontOptions (10.2f).withStyle ("Bold")));
        g.drawText (title, r.reduced (14, 5).removeFromTop (16), juce::Justification::centredLeft);
    };

    if (viewMode == ModernViewMode::Rack)
    {
        drawTitaniumPanel ({ 24,   108, 178, 350 }, "PREAMP & MOTION");
        drawTitaniumPanel ({ 210,  108, 506, 350 }, "MODERN SURGICAL EQ (MAIN)");
        drawTitaniumPanel ({ 724,  108, 184, 350 }, "DYNAMICS");
        drawTitaniumPanel ({ 916,  108, 188, 350 }, "DELAY & PULSE");
        drawTitaniumPanel ({ 1112, 108, 124, 350 }, "MASTER");

        g.setColour (juce::Colour (0xff4c5563).withAlpha (0.42f));
        g.drawVerticalLine (635, 206.0f, 434.0f);
    }
    else if (viewMode == ModernViewMode::Stage)
    {
        drawDarkStagePanel ({ 24, 108, 1212, 668 }, "MODERN 3D STAGE");
    }
    else
    {
        drawTitaniumPanel  ({ 24,   108, 256, 450 }, "MICRO-MOTION & ROOM");
        drawDarkStagePanel ({ 292,  108, 656, 450 }, "MODERN 3D STAGE");
        drawTitaniumPanel  ({ 960,  108, 276, 450 }, "MODERN DELAY & CHAMBER");
        drawTitaniumPanel  ({ 24,   568, 576, 208 }, "MODERN SURGICAL EQ");
        drawTitaniumPanel  ({ 612,  568, 476, 208 }, "MODERN DYNAMICS & PARALLEL");
        drawTitaniumPanel  ({ 1100, 568, 136, 208 }, "MASTER");

        g.setColour (juce::Colour (0xff4c5563).withAlpha (0.55f));
        g.drawHorizontalLine (286, 36.0f, 268.0f);
        g.drawHorizontalLine (394, 36.0f, 268.0f);
        g.drawHorizontalLine (404, 972.0f, 1224.0f);
        g.drawVerticalLine (916, 598.0f, 766.0f);

        g.setColour (juce::Colours::white.withAlpha (0.34f));
        g.drawHorizontalLine (405, 972.0f, 1224.0f);

        g.setColour (juce::Colour (0xff12171e));
        g.setFont (juce::Font (juce::FontOptions (9.6f).withStyle ("Bold")));
        g.drawText ("GROOVE / PULSE", 974, 412, 124, 18, juce::Justification::centredLeft);
    }

    cachedW = w;
    cachedH = h;
    return target;
}

const juce::Image& SharedModernAssets::getOrCreateStageRoomBg (int roomIdx, int width, int height)
{
    const int r = std::clamp (roomIdx, 0, 1);
    const int w = std::max (1, width);
    const int h = std::max (1, height);
    const size_t sizeSlot = (w > 900) ? 1u : 0u;
    const size_t idx = static_cast<size_t> (r) * 2u + sizeSlot;

    if (stageRoomCache[idx].isValid() && stageRoomW[idx] == w && stageRoomH[idx] == h)
        return stageRoomCache[idx];

    juce::Image activeRoom = loadRoomRawTemp (r);
    if (! activeRoom.isValid())
        activeRoom = loadRoomRawTemp (1 - r);

    if (activeRoom.isValid())
    {
        constexpr int retinaScale = 2;
        stageRoomCache[idx] = juce::Image (juce::Image::RGB, w * retinaScale, h * retinaScale, false);
        juce::Graphics bgG (stageRoomCache[idx]);
        bgG.setImageResamplingQuality (juce::Graphics::highResamplingQuality);
        bgG.drawImage (activeRoom,
                       juce::Rectangle<float> (0.0f, 0.0f, static_cast<float> (w * retinaScale), static_cast<float> (h * retinaScale)),
                       juce::RectanglePlacement::fillDestination);
    }
    else
    {
        stageRoomCache[idx] = {};
    }

    stageRoomW[idx] = w;
    stageRoomH[idx] = h;
    return stageRoomCache[idx];
}

//==============================================================================
// ModernTitaniumLookAndFeel
//==============================================================================
ModernTitaniumLookAndFeel::ModernTitaniumLookAndFeel()
{
    setColour (juce::ComboBox::backgroundColourId, juce::Colour (0xff191e26));
    setColour (juce::ComboBox::textColourId, juce::Colour (0xfff0f5fa));
    setColour (juce::ComboBox::outlineColourId, juce::Colour (0xff4a5566));
    setColour (juce::PopupMenu::backgroundColourId, juce::Colour (0xff171c24));
    setColour (juce::PopupMenu::textColourId, juce::Colour (0xffedf3fa));
    setColour (juce::PopupMenu::highlightedBackgroundColourId, juce::Colour (0xff3898e8));
    setColour (juce::PopupMenu::highlightedTextColourId, juce::Colour (0xffffffff));
    setColour (juce::TextButton::textColourOffId, juce::Colour (0xffe6eef6));
    setColour (juce::TextButton::textColourOnId, juce::Colour (0xffffffff));
}

void ModernTitaniumLookAndFeel::drawRotarySlider (juce::Graphics& g, int x, int y, int width, int height,
                                                  float sliderPos, float rotaryStartAngle, float rotaryEndAngle,
                                                  juce::Slider& slider)
{
    auto bounds = juce::Rectangle<float> (static_cast<float> (x), static_cast<float> (y),
                                          static_cast<float> (width), static_cast<float> (height)).reduced (7.0f);
    const float radius = juce::jmin (bounds.getWidth(), bounds.getHeight()) * 0.5f;
    const float cx = bounds.getCentreX();
    const float cy = bounds.getCentreY();
    const float angle = rotaryStartAngle + sliderPos * (rotaryEndAngle - rotaryStartAngle);

    constexpr int numTicks = 11;
    const float tickR = radius + 4.3f;
    for (int i = 0; i < numTicks; ++i)
    {
        const float frac = static_cast<float> (i) / static_cast<float> (numTicks - 1);
        const float a = rotaryStartAngle + frac * (rotaryEndAngle - rotaryStartAngle);
        const float tx = cx + std::sin (a) * tickR;
        const float ty = cy - std::cos (a) * tickR;
        const bool lit = frac <= sliderPos + 0.01f;
        const float dotR = (i == 0 || i == 5 || i == 10) ? 1.55f : 1.10f;
        const bool isAmber = static_cast<bool> (slider.getProperties().getWithDefault ("amberKnob", false));
        const juce::Colour litCol = isAmber ? juce::Colour (0xfff2a640) : juce::Colour (0xff36a2f5);
        g.setColour (lit ? litCol : juce::Colour (0xff353d47));
        g.fillEllipse (tx - dotR, ty - dotR, dotR * 2.0f, dotR * 2.0f);
    }

    const int diamInt = std::max (16, static_cast<int> (std::round (radius * 2.0f)));
    const auto& capImg = assets->getOrCreateKnobCapCache (diamInt);
    const float drawSize = static_cast<float> (diamInt) + 12.0f;
    g.drawImage (capImg,
                 juce::Rectangle<float> (cx - drawSize * 0.5f, cy - drawSize * 0.5f, drawSize, drawSize),
                 juce::RectanglePlacement::stretchToFit);

    juce::Path pointer;
    pointer.addRoundedRectangle (-1.55f, -radius * 0.84f, 3.1f, radius * 0.46f, 1.3f);
    pointer.applyTransform (juce::AffineTransform::rotation (angle).translated (cx, cy));
    g.setColour (juce::Colour (0xff12161d));
    g.fillPath (pointer);

    juce::Path tip;
    tip.addRoundedRectangle (-0.65f, -radius * 0.80f, 1.3f, radius * 0.22f, 0.6f);
    tip.applyTransform (juce::AffineTransform::rotation (angle).translated (cx, cy));
    const bool isAmberTip = static_cast<bool> (slider.getProperties().getWithDefault ("amberKnob", false));
    g.setColour (isAmberTip ? juce::Colour (0xffffd482) : juce::Colour (0xff78d0ff));
    g.fillPath (tip);
}

void ModernTitaniumLookAndFeel::drawComboBox (juce::Graphics& g, int width, int height, bool,
                                              int, int, int, int, juce::ComboBox&)
{
    auto area = juce::Rectangle<float> (0.0f, 0.0f, static_cast<float> (width), static_cast<float> (height)).reduced (0.5f);
    g.setColour (juce::Colour (0xff181d25));
    g.fillRoundedRectangle (area, 4.0f);
    g.setColour (juce::Colour (0xff525f72));
    g.drawRoundedRectangle (area, 4.0f, 1.0f);

    juce::Path arrow;
    const float ax = static_cast<float> (width) - 13.0f;
    const float ay = static_cast<float> (height) * 0.5f - 2.0f;
    arrow.addTriangle (ax, ay, ax + 7.0f, ay, ax + 3.5f, ay + 4.5f);
    g.setColour (juce::Colour (0xff5cb8f5));
    g.fillPath (arrow);
}

void ModernTitaniumLookAndFeel::drawButtonBackground (juce::Graphics& g, juce::Button& button,
                                                      const juce::Colour&, bool isHighlighted, bool isDown)
{
    auto area = button.getLocalBounds().toFloat().reduced (0.5f);
    const bool toggled   = button.getToggleState();
    const bool isMiniLed = button.getProperties().getWithDefault ("miniModeLed", false);
    const bool isKeycap  = static_cast<bool> (button.getProperties().getWithDefault ("consoleKeycap", false));
    const bool isAmber   = static_cast<bool> (button.getProperties().getWithDefault ("amberLedBtn", false));
    const bool isAmberB  = static_cast<bool> (button.getProperties().getWithDefault ("amberAbBtn", false));

    if (isKeycap)
    {
        const int kcAcc = static_cast<int> (button.getProperties().getWithDefault ("keycapAccent", 0));
        const juce::Colour fillLit = (kcAcc == 1) ? juce::Colour (0xff241838)
                                   : ((kcAcc == 2) ? juce::Colour (0xff362812) : juce::Colour (0xff162938));
        const juce::Colour borderLit = (kcAcc == 1) ? juce::Colour (0xffce84ff)
                                     : ((kcAcc == 2) ? juce::Colour (0xfff5b642) : juce::Colour (0xff48aef7));
        const juce::Colour ledCore = (kcAcc == 1) ? juce::Colour (0xffe8baff)
                                   : ((kcAcc == 2) ? juce::Colour (0xffffdc90) : juce::Colour (0xff8cd6ff));

        const bool lit = toggled || isDown;
        g.setColour (lit ? fillLit : (isHighlighted ? juce::Colour (0xff212b38) : juce::Colour (0xff121720)));
        g.fillRoundedRectangle (area, 3.5f);
        g.setColour (lit ? borderLit : (isHighlighted ? juce::Colour (0xff586e86) : juce::Colour (0xff354354)));
        g.drawRoundedRectangle (area, 3.5f, lit ? 1.25f : 0.9f);

        const float ledW = std::min (area.getWidth() * 0.54f, 22.0f);
        const juce::Rectangle<float> ledBar (area.getCentreX() - ledW * 0.5f, area.getY() + 2.0f, ledW, 1.9f);
        if (lit)
        {
            g.setColour (borderLit.withAlpha (0.36f));
            g.fillRoundedRectangle (ledBar.expanded (1.8f, 0.9f), 1.4f);
            g.setColour (ledCore);
        }
        else
        {
            g.setColour (juce::Colour (0xff2a3544));
        }
        g.fillRoundedRectangle (ledBar, 1.0f);
        return;
    }

    if (isMiniLed)
    {
        if (button.getProperties().contains ("farModeState"))
        {
            const int fm = std::clamp (static_cast<int> (button.getProperties()["farModeState"]), 0, 3);
            juce::Colour fillC (0xff181e27), bordC (0xff4e5c70);
            if (fm == 1)      { fillC = juce::Colour (0xff124b6b); bordC = juce::Colour (0xff4cd4ff); }
            else if (fm == 2) { fillC = juce::Colour (0xff401c60); bordC = juce::Colour (0xffce84ff); }
            else if (fm == 3) { fillC = juce::Colour (0xff543810); bordC = juce::Colour (0xfff5b642); }
            else if (isHighlighted) { fillC = juce::Colour (0xff2b3340); }

            g.setColour (fillC);
            g.fillRoundedRectangle (area, 3.5f);
            g.setColour (bordC);
            g.drawRoundedRectangle (area, 3.5f, fm > 0 ? 1.35f : 1.0f);
            return;
        }

        const bool isDim = button.getProperties().getWithDefault ("isDimLed", false);
        const auto onFill   = isDim ? juce::Colour (0xff165245) : juce::Colour (0xff124b6b);
        const auto onBorder = isDim ? juce::Colour (0xff5ce6b8) : juce::Colour (0xff4cd4ff);
        g.setColour (toggled ? onFill : (isHighlighted ? juce::Colour (0xff2b3340) : juce::Colour (0xff181e27)));
        g.fillRoundedRectangle (area, 3.5f);
        g.setColour (toggled ? onBorder : juce::Colour (0xff4e5c70));
        g.drawRoundedRectangle (area, 3.5f, toggled ? 1.3f : 1.0f);
        return;
    }

    if (isAmber)
    {
        const bool isInst = static_cast<bool> (button.getProperties().getWithDefault ("isInstantGlide", false));
        g.setColour (isDown ? juce::Colour (0xff664416) : (isHighlighted ? juce::Colour (0xff443218) : juce::Colour (0xff322614)));
        g.fillRoundedRectangle (area, 4.0f);
        g.setColour (isInst ? juce::Colour (0xff78889a) : juce::Colour (0xfff2a640));
        g.drawRoundedRectangle (area, 4.0f, 1.2f);

        const float ledR = 2.8f;
        const float lx = area.getX() + 7.5f;
        const float ly = area.getCentreY();
        if (! isInst)
        {
            g.setColour (juce::Colour (0xfff2a640).withAlpha (0.38f));
            g.fillEllipse (lx - ledR * 1.8f, ly - ledR * 1.8f, ledR * 3.6f, ledR * 3.6f);
            g.setColour (juce::Colour (0xffffd278));
        }
        else
        {
            g.setColour (juce::Colour (0xff4c5868));
        }
        g.fillEllipse (lx - ledR, ly - ledR, ledR * 2.0f, ledR * 2.0f);
        return;
    }

    if (isAmberB && (toggled || isDown))
    {
        g.setColour (juce::Colour (0xff5c3e14));
        g.fillRoundedRectangle (area, 4.0f);
        g.setColour (juce::Colour (0xfff2a640));
        g.drawRoundedRectangle (area, 4.0f, 1.3f);
        return;
    }

    g.setColour (isDown || toggled ? juce::Colour (0xff2b8be0)
                                   : (isHighlighted ? juce::Colour (0xff2d3542) : juce::Colour (0xff1d232c)));
    g.fillRoundedRectangle (area, 4.0f);
    g.setColour (toggled ? juce::Colour (0xff78c8ff) : juce::Colour (0xff59687d));
    g.drawRoundedRectangle (area, 4.0f, toggled ? 1.25f : 1.0f);
}

void ModernTitaniumLookAndFeel::drawToggleButton (juce::Graphics& g, juce::ToggleButton& button,
                                                  bool isHighlighted, bool)
{
    auto area = button.getLocalBounds().toFloat().reduced (0.5f);
    const bool isOn = button.getToggleState();

    g.setColour (isOn ? juce::Colour (0xff1c3652) : (isHighlighted ? juce::Colour (0xff28303c) : juce::Colour (0xff1a2029)));
    g.fillRoundedRectangle (area, 4.0f);
    g.setColour (isOn ? juce::Colour (0xff48aef7) : juce::Colour (0xff4a5668));
    g.drawRoundedRectangle (area, 4.0f, isOn ? 1.35f : 1.0f);

    const float ledR = 3.5f;
    const float ledX = area.getX() + 8.5f;
    const float ledY = area.getCentreY();

    if (isOn)
    {
        g.setColour (juce::Colour (0xff4cb8ff).withAlpha (0.40f));
        g.fillEllipse (ledX - ledR * 1.8f, ledY - ledR * 1.8f, ledR * 3.6f, ledR * 3.6f);
        g.setColour (juce::Colour (0xff9ce0ff));
    }
    else
    {
        g.setColour (juce::Colour (0xff3c4654));
    }
    g.fillEllipse (ledX - ledR, ledY - ledR, ledR * 2.0f, ledR * 2.0f);

    g.setColour (isOn ? juce::Colour (0xfff4f9ff) : juce::Colour (0xff9aa8ba));
    g.setFont (juce::Font (juce::FontOptions (8.9f).withStyle ("Bold")));
    g.drawText (button.getButtonText(), area.withTrimmedLeft (15.0f).reduced (2.0f, 0.0f), juce::Justification::centredLeft);
}

//==============================================================================
// ModernMiniIconButton
//==============================================================================
void ModernMiniIconButton::paintButton (juce::Graphics& g, bool isOver, bool isDown)
{
    auto area = getLocalBounds().toFloat().reduced (0.5f);
    const bool en = isEnabled();

    g.setColour (isDown ? juce::Colour (0xff2b8be0)
                        : (isOver && en ? juce::Colour (0xff2a3442) : juce::Colour (0xff1a212b)));
    g.fillRoundedRectangle (area, 4.0f);
    g.setColour (en ? juce::Colour (0xff569fd4) : juce::Colour (0xff3a4554));
    g.drawRoundedRectangle (area, 4.0f, 1.0f);

    const float cx = area.getCentreX();
    const float cy = area.getCentreY();
    const juce::Colour col = isDown ? juce::Colour (0xffffffff)
                                    : (en ? juce::Colour (0xffe8f3fc) : juce::Colour (0xff5c6978));
    g.setColour (col);

    if (iconType == IconType::Prev || iconType == IconType::Next)
    {
        const float dir = (iconType == IconType::Next) ? 1.0f : -1.0f;
        juce::Path tri;
        tri.addTriangle (cx - dir * 3.0f, cy - 4.0f,
                         cx - dir * 3.0f, cy + 4.0f,
                         cx + dir * 3.8f, cy);
        g.fillPath (tri);
    }
    else
    {
        const bool isUndo = (iconType == IconType::Undo);
        juce::Path arc;
        if (isUndo)
        {
            arc.startNewSubPath (cx - 4.2f, cy - 1.4f);
            arc.quadraticTo     (cx + 0.8f, cy - 5.2f, cx + 4.4f, cy - 0.6f);
            arc.quadraticTo     (cx + 5.2f, cy + 3.4f, cx + 0.5f, cy + 4.0f);
            g.strokePath (arc, juce::PathStrokeType (1.45f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
            juce::Path tip;
            tip.startNewSubPath (cx - 4.8f, cy - 4.8f);
            tip.lineTo          (cx - 5.2f, cy - 0.8f);
            tip.lineTo          (cx - 1.0f, cy - 0.8f);
            g.strokePath (tip, juce::PathStrokeType (1.40f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
        }
        else
        {
            arc.startNewSubPath (cx + 4.2f, cy - 1.4f);
            arc.quadraticTo     (cx - 0.8f, cy - 5.2f, cx - 4.4f, cy - 0.6f);
            arc.quadraticTo     (cx - 5.2f, cy + 3.4f, cx - 0.5f, cy + 4.0f);
            g.strokePath (arc, juce::PathStrokeType (1.45f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
            juce::Path tip;
            tip.startNewSubPath (cx + 4.8f, cy - 4.8f);
            tip.lineTo          (cx + 5.2f, cy - 0.8f);
            tip.lineTo          (cx + 1.0f, cy - 0.8f);
            g.strokePath (tip, juce::PathStrokeType (1.40f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
        }
    }
}

//==============================================================================
// ModernSlotTabButton
//==============================================================================
void ModernSlotTabButton::paintButton (juce::Graphics& g, bool isOver, bool)
{
    auto r = getLocalBounds().toFloat().reduced (0.5f);
    g.setColour (selected ? juce::Colour (0xff192634) : (isOver ? juce::Colour (0xff27313d) : juce::Colour (0xff171d25)));
    g.fillRoundedRectangle (r, 4.0f);
    g.setColour (selected ? accent : juce::Colour (0xff4a5666));
    g.drawRoundedRectangle (r, 4.0f, selected ? 1.45f : 0.95f);

    const float ledR = 2.7f;
    const float ledX = r.getX() + 7.0f;
    const float ledY = r.getCentreY();
    if (moduleActive)
    {
        g.setColour (accent.withAlpha (0.44f));
        g.fillEllipse (ledX - ledR * 1.9f, ledY - ledR * 1.9f, ledR * 3.8f, ledR * 3.8f);
        g.setColour (accent.brighter (0.32f));
    }
    else
    {
        g.setColour (juce::Colour (0xff3c4654));
    }
    g.fillEllipse (ledX - ledR, ledY - ledR, ledR * 2.0f, ledR * 2.0f);

    g.setColour (selected ? juce::Colour (0xfff4faff) : juce::Colour (0xffb2c0d0));
    g.setFont (juce::Font (juce::FontOptions (8.1f).withStyle ("Bold")));
    g.drawText (getButtonText().isNotEmpty() ? getButtonText() : getName(),
                r.withTrimmedLeft (11.5f), juce::Justification::centred);
}

//==============================================================================
// ModernAnalogHpfKnob (Hardware HPF Titanio 420px)
//==============================================================================
ModernAnalogHpfKnob::ModernAnalogHpfKnob (juce::AudioProcessorValueTreeState& apvtsRef)
{
    rebindParameter (apvtsRef, "eqHpf");
    setMouseCursor (juce::MouseCursor::PointingHandCursor);
}

void ModernAnalogHpfKnob::rebindParameter (juce::AudioProcessorValueTreeState& apvtsRef, const juce::String& paramId)
{
    hpfAtt.reset();
    if (auto* p = apvtsRef.getParameter (paramId))
    {
        hpfAtt = std::make_unique<juce::ParameterAttachment> (*p, [this] (float v)
        {
            currentHz = std::clamp (v, 20.0f, 300.0f);
            repaint();
        }, apvtsRef.undoManager);
        hpfAtt->sendInitialUpdate();
    }
}

float ModernAnalogHpfKnob::valueToAngle (float hz) const noexcept
{
    constexpr float startA = -2.3561945f;
    constexpr float endA   =  2.3561945f;
    const float norm = std::clamp ((hz - 20.0f) / 280.0f, 0.0f, 1.0f);
    return startA + norm * (endA - startA);
}

void ModernAnalogHpfKnob::paint (juce::Graphics& g)
{
    auto b = getLocalBounds().toFloat();
    g.setColour (juce::Colour (0xff12171f));
    g.setFont (juce::Font (juce::FontOptions (9.0f).withStyle ("Bold")));
    g.drawText ("HPF", b.removeFromTop (14.0f), juce::Justification::centred);

    auto readoutArea = b.removeFromBottom (18.0f);
    const float cx = b.getCentreX();
    const float cy = b.getCentreY() + 2.0f;
    const bool compact = (getWidth() < 110);
    const float outerR = compact ? 24.5f : 27.5f;

    struct Mark { float hz; const char* lbl; };
    static constexpr std::array<Mark, 5> marks {{
        { 20.0f,  "OFF" },
        { 55.0f,  "55"  },
        { 110.0f, "110" },
        { 200.0f, "200" },
        { 300.0f, "300" }
    }};

    g.setFont (juce::Font (juce::FontOptions (7.9f).withStyle ("Bold")));
    for (const auto& m : marks)
    {
        const float a = valueToAngle (m.hz);
        const float sn = std::sin (a), cs = -std::cos (a);
        const bool active = (std::abs (currentHz - m.hz) < 12.0f);

        g.setColour (active ? juce::Colour (0xff0d6cc9) : juce::Colour (0xff3a4452));
        g.fillEllipse (cx + sn * (outerR + 5.5f) - 1.5f, cy + cs * (outerR + 5.5f) - 1.5f, 3.0f, 3.0f);

        const float lx = std::clamp (cx + sn * (outerR + (compact ? 14.5f : 16.5f)), 12.0f, static_cast<float> (getWidth()) - 12.0f);
        const float ly = cy + cs * (outerR + (compact ? 13.5f : 15.0f));
        g.setColour (active ? juce::Colour (0xff0a3c78) : juce::Colour (0xff1e2631));
        g.drawText (m.lbl, juce::Rectangle<float> (lx - 14.0f, ly - 6.0f, 28.0f, 12.0f), juce::Justification::centred);
    }

    g.setColour (juce::Colours::black.withAlpha (0.38f));
    g.fillEllipse (cx - outerR - 1.5f, cy - outerR + 1.5f, (outerR + 1.5f) * 2.0f, (outerR + 1.5f) * 2.0f);
    juce::ColourGradient bezel (juce::Colour (0xff3a4350), cx - outerR * 0.5f, cy - outerR * 0.5f,
                                juce::Colour (0xff12161d), cx + outerR * 0.6f, cy + outerR * 0.6f, true);
    g.setGradientFill (bezel);
    g.fillEllipse (cx - outerR, cy - outerR, outerR * 2.0f, outerR * 2.0f);
    g.setColour (isHovered ? juce::Colour (0xff3898e8) : juce::Colour (0xff4e5c6e));
    g.drawEllipse (cx - outerR, cy - outerR, outerR * 2.0f, outerR * 2.0f, isHovered ? 1.4f : 1.0f);

    const int capDiam = compact ? 38 : 42;
    const auto& capImg = assets->getOrCreateKnobCapCache (capDiam);
    const float drawSz = static_cast<float> (capDiam) + 12.0f;
    g.drawImage (capImg, juce::Rectangle<float> (cx - drawSz * 0.5f, cy - drawSz * 0.5f, drawSz, drawSz),
                 juce::RectanglePlacement::stretchToFit);

    const float ang = valueToAngle (currentHz);
    juce::Path ptr;
    ptr.addRoundedRectangle (-1.45f, -outerR * 0.84f, 2.9f, outerR * 0.48f, 1.2f);
    ptr.applyTransform (juce::AffineTransform::rotation (ang).translated (cx, cy));
    g.setColour (juce::Colour (0xff10151c));
    g.fillPath (ptr);

    juce::Path tip;
    tip.addRoundedRectangle (-0.7f, -outerR * 0.80f, 1.4f, outerR * 0.28f, 0.6f);
    tip.applyTransform (juce::AffineTransform::rotation (ang).translated (cx, cy));
    g.setColour (juce::Colour (0xff78d0ff));
    g.fillPath (tip);

    g.setColour (juce::Colour (0xff141b24));
    g.setFont (juce::Font (juce::FontOptions (8.8f).withStyle ("Bold")));
    const juce::String txt = (currentHz <= 21.5f) ? "OFF (20 Hz)" : (juce::String (static_cast<int> (std::round (currentHz))) + " Hz");
    g.drawText (txt, readoutArea, juce::Justification::centred);
}

void ModernAnalogHpfKnob::mouseMove (const juce::MouseEvent&) { if (! isHovered) { isHovered = true; repaint(); } }
void ModernAnalogHpfKnob::mouseExit (const juce::MouseEvent&) { if (isHovered) { isHovered = false; repaint(); } }

void ModernAnalogHpfKnob::mouseDown (const juce::MouseEvent& e)
{
    if (! hpfAtt) return;
    isDragging = true;
    dragStartHz = currentHz;
    dragStartY = e.position.y;
    hpfAtt->beginGesture();
}

void ModernAnalogHpfKnob::mouseDrag (const juce::MouseEvent& e)
{
    if (! isDragging || ! hpfAtt) return;
    const float sens = e.mods.isShiftDown() ? 900.0f : 420.0f;
    const float deltaNorm = (dragStartY - e.position.y) / sens;
    const float nextHz = std::clamp (dragStartHz + deltaNorm * 280.0f, 20.0f, 300.0f);
    hpfAtt->setValueAsPartOfGesture (nextHz);
    if (onUserValueChanged) onUserValueChanged (nextHz);
}

void ModernAnalogHpfKnob::mouseUp (const juce::MouseEvent&)
{
    if (isDragging && hpfAtt) hpfAtt->endGesture();
    isDragging = false;
}

void ModernAnalogHpfKnob::mouseDoubleClick (const juce::MouseEvent&)
{
    if (hpfAtt)
    {
        hpfAtt->setValueAsCompleteGesture (20.0f);
        if (onUserValueChanged) onUserValueChanged (20.0f);
    }
}

void ModernAnalogHpfKnob::mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel)
{
    if (! hpfAtt || std::abs (wheel.deltaY) < 1e-4f) return;
    const float nextHz = std::clamp (currentHz + (wheel.deltaY > 0.0f ? 6.0f : -6.0f), 20.0f, 300.0f);
    hpfAtt->setValueAsCompleteGesture (nextHz);
    if (onUserValueChanged) onUserValueChanged (nextHz);
}

//==============================================================================
// ModernDualConcentricEqKnob (Anillo Grafito 5 Frecuencias + Centro Titanio)
//==============================================================================
ModernDualConcentricEqKnob::ModernDualConcentricEqKnob (juce::AudioProcessorValueTreeState& apvtsRef,
                                                        const juce::String& titleText,
                                                        const juce::String& unitText,
                                                        const juce::String& gainParamId,
                                                        const juce::String& freqParamId,
                                                        const juce::StringArray& freqLabelsList)
    : title (titleText), unitLabel (unitText), freqLabels (freqLabelsList)
{
    rebindParameters (apvtsRef, gainParamId, freqParamId);
}

void ModernDualConcentricEqKnob::rebindParameters (juce::AudioProcessorValueTreeState& apvtsRef,
                                                   const juce::String& gainParamId,
                                                   const juce::String& freqParamId)
{
    gainAtt.reset();
    freqAtt.reset();

    if (auto* gp = apvtsRef.getParameter (gainParamId))
    {
        gainAtt = std::make_unique<juce::ParameterAttachment> (*gp, [this] (float v)
        {
            gainDb = std::clamp (v, -12.0f, 12.0f);
            repaint();
        }, apvtsRef.undoManager);
        gainAtt->sendInitialUpdate();
    }

    if (auto* fp = apvtsRef.getParameter (freqParamId))
    {
        freqAtt = std::make_unique<juce::ParameterAttachment> (*fp, [this] (float v)
        {
            const int maxIdx = std::max (0, freqLabels.size() - 1);
            freqIdx = std::clamp (static_cast<int> (std::round (v)), 0, maxIdx);
            repaint();
        }, apvtsRef.undoManager);
        freqAtt->sendInitialUpdate();
    }
}

void ModernDualConcentricEqKnob::setFreqLabels (const juce::StringArray& newLabels)
{
    if (freqLabels == newLabels) return;
    freqLabels = newLabels;
    const int maxIdx = std::max (0, freqLabels.size() - 1);
    freqIdx = std::clamp (freqIdx, 0, maxIdx);
    repaint();
}

juce::Point<float> ModernDualConcentricEqKnob::getDialCentre() const noexcept
{
    auto b = getLocalBounds().toFloat();
    b.removeFromTop (14.0f);
    b.removeFromBottom (18.0f);
    return { b.getCentreX(), b.getCentreY() + 2.0f };
}

float ModernDualConcentricEqKnob::getOuterRadius() const noexcept { return getWidth() < 110 ? 25.5f : 29.0f; }
float ModernDualConcentricEqKnob::getInnerRadius() const noexcept { return getWidth() < 110 ? 16.2f : 18.5f; }

float ModernDualConcentricEqKnob::freqIndexToAngle (int idx) const noexcept
{
    const int n = std::max (1, freqLabels.size());
    if (n == 1) return 0.0f;
    const float span = 2.18f;
    const float frac = static_cast<float> (std::clamp (idx, 0, n - 1)) / static_cast<float> (n - 1);
    return -span + frac * (2.0f * span);
}

int ModernDualConcentricEqKnob::findClickedFreqLabel (juce::Point<float> pt) const noexcept
{
    const auto c = getDialCentre();
    const float outerR = getOuterRadius();
    for (int i = 0; i < freqLabels.size(); ++i)
    {
        const float a = freqIndexToAngle (i);
        const float lx = c.x + std::sin (a) * (outerR + 16.0f);
        const float ly = c.y - std::cos (a) * (outerR + 14.5f);
        if (juce::Rectangle<float> (lx - 16.0f, ly - 8.5f, 32.0f, 17.0f).contains (pt))
            return i;
    }
    return -1;
}

void ModernDualConcentricEqKnob::paint (juce::Graphics& g)
{
    auto b = getLocalBounds().toFloat();
    g.setColour (juce::Colour (0xff12171f));
    g.setFont (juce::Font (juce::FontOptions (9.0f).withStyle ("Bold")));
    g.drawText (title, b.removeFromTop (14.0f), juce::Justification::centred);

    auto readoutArea = b.removeFromBottom (18.0f);
    const auto c = getDialCentre();
    const float outerR = getOuterRadius();
    const float innerR = getInnerRadius();

    g.setFont (juce::Font (juce::FontOptions (7.9f).withStyle ("Bold")));
    for (int i = 0; i < freqLabels.size(); ++i)
    {
        const float a = freqIndexToAngle (i);
        const float sn = std::sin (a), cs = -std::cos (a);
        const bool isSel = (i == freqIdx);

        g.setColour (isSel ? juce::Colour (0xff0d6cc9) : juce::Colour (0xff3a4452));
        const float dotR = isSel ? 2.0f : 1.3f;
        g.fillEllipse (c.x + sn * (outerR + 5.2f) - dotR, c.y + cs * (outerR + 5.2f) - dotR, dotR * 2.0f, dotR * 2.0f);

        const bool compact = (getWidth() < 110);
        const float lx = std::clamp (c.x + sn * (outerR + (compact ? 14.2f : 16.2f)), 13.0f, static_cast<float> (getWidth()) - 13.0f);
        const float ly = c.y + cs * (outerR + (compact ? 13.0f : 14.5f));
        g.setColour (isSel ? juce::Colour (0xff0a3c78) : juce::Colour (0xff1e2631));
        g.drawText (freqLabels[i], juce::Rectangle<float> (lx - 14.0f, ly - 6.0f, 28.0f, 12.0f), juce::Justification::centred);
    }

    g.setColour (juce::Colours::black.withAlpha (0.40f));
    g.fillEllipse (c.x - outerR + 1.0f, c.y - outerR + 2.5f, outerR * 2.0f, outerR * 2.0f);

    juce::ColourGradient outerGrad (juce::Colour (0xff414b57), c.x - outerR * 0.55f, c.y - outerR * 0.55f,
                                    juce::Colour (0xff12161c), c.x + outerR * 0.65f, c.y + outerR * 0.65f, true);
    g.setGradientFill (outerGrad);
    g.fillEllipse (c.x - outerR, c.y - outerR, outerR * 2.0f, outerR * 2.0f);

    constexpr int numNotches = 24;
    for (int k = 0; k < numNotches; ++k)
    {
        const float a = static_cast<float> (k) * (juce::MathConstants<float>::twoPi / static_cast<float> (numNotches));
        const float cs = std::cos (a), sn = std::sin (a);
        g.setColour ((std::cos (a + 2.35f) > 0.0f) ? juce::Colours::white.withAlpha (0.14f) : juce::Colours::black.withAlpha (0.36f));
        g.drawLine (c.x + cs * (innerR + 1.8f), c.y + sn * (innerR + 1.8f),
                    c.x + cs * (outerR - 1.4f), c.y + sn * (outerR - 1.4f), 1.3f);
    }

    const bool outerLit = (hoverTarget == DragTarget::OuterFreq || dragTarget == DragTarget::OuterFreq);
    g.setColour (outerLit ? juce::Colour (0xff3898e8) : juce::Colour (0xff526174));
    g.drawEllipse (c.x - outerR, c.y - outerR, outerR * 2.0f, outerR * 2.0f, outerLit ? 1.5f : 1.0f);

    const float freqAngle = freqIndexToAngle (freqIdx);
    juce::Path fin;
    fin.addRoundedRectangle (-2.5f, -outerR - 3.0f, 5.0f, 10.2f, 1.8f);
    fin.applyTransform (juce::AffineTransform::rotation (freqAngle).translated (c.x, c.y));
    g.setColour (juce::Colour (0xff19222c));
    g.fillPath (fin);
    g.setColour (juce::Colour (0xff48aef7));
    g.strokePath (fin, juce::PathStrokeType (0.95f));

    juce::Path finLine;
    finLine.addRoundedRectangle (-0.7f, -outerR - 1.8f, 1.4f, 6.8f, 0.6f);
    finLine.applyTransform (juce::AffineTransform::rotation (freqAngle).translated (c.x, c.y));
    g.setColour (juce::Colour (0xfff0f8ff));
    g.fillPath (finLine);

    const int innerDiam = static_cast<int> (std::round (innerR * 2.0f));
    const auto& capImg = assets->getOrCreateKnobCapCache (innerDiam);
    const float drawSz = static_cast<float> (innerDiam) + 12.0f;
    g.drawImage (capImg, juce::Rectangle<float> (c.x - drawSz * 0.5f, c.y - drawSz * 0.5f, drawSz, drawSz),
                 juce::RectanglePlacement::stretchToFit);

    const bool innerLit = (hoverTarget == DragTarget::InnerGain || dragTarget == DragTarget::InnerGain);
    if (innerLit)
    {
        g.setColour (juce::Colour (0xff3898e8).withAlpha (0.85f));
        g.drawEllipse (c.x - innerR, c.y - innerR, innerR * 2.0f, innerR * 2.0f, 1.3f);
    }

    constexpr float gainStart = -2.3561945f;
    constexpr float gainEnd   =  2.3561945f;
    const float gainNorm  = std::clamp ((gainDb + 12.0f) / 24.0f, 0.0f, 1.0f);
    const float gainAngle = gainStart + gainNorm * (gainEnd - gainStart);

    juce::Path gPtr;
    gPtr.addRoundedRectangle (-1.35f, -innerR * 0.86f, 2.7f, innerR * 0.52f, 1.0f);
    gPtr.applyTransform (juce::AffineTransform::rotation (gainAngle).translated (c.x, c.y));
    g.setColour (juce::Colour (0xff0e131a));
    g.fillPath (gPtr);

    juce::Path gTip;
    gTip.addRoundedRectangle (-0.65f, -innerR * 0.82f, 1.3f, innerR * 0.34f, 0.5f);
    gTip.applyTransform (juce::AffineTransform::rotation (gainAngle).translated (c.x, c.y));
    g.setColour (std::abs (gainDb) < 0.05f ? juce::Colour (0xfff2f8ff) : juce::Colour (0xff48aef7));
    g.fillPath (gTip);

    const juce::String signStr  = (gainDb > 0.04f ? "+" : "");
    const juce::String freqTxt  = (freqIdx >= 0 && freqIdx < freqLabels.size()) ? freqLabels[freqIdx] : "";
    const juce::String freqDisp = freqTxt.contains ("k") ? (freqTxt.replace ("k", " kHz")) : (freqTxt + " " + unitLabel);
    const juce::String readout  = signStr + juce::String (gainDb, 1) + " dB | " + freqDisp;
    g.setColour (juce::Colour (0xff141b24));
    g.setFont (juce::Font (juce::FontOptions (8.3f).withStyle ("Bold")));
    g.drawText (readout, readoutArea, juce::Justification::centred);
}

void ModernDualConcentricEqKnob::mouseMove (const juce::MouseEvent& e)
{
    const float d = e.position.getDistanceFrom (getDialCentre());
    DragTarget next = DragTarget::None;
    if (d <= getInnerRadius() + 1.5f)
        next = DragTarget::InnerGain;
    else if (d <= getOuterRadius() + 6.0f || findClickedFreqLabel (e.position) >= 0)
        next = DragTarget::OuterFreq;

    if (next != hoverTarget)
    {
        hoverTarget = next;
        setMouseCursor (hoverTarget != DragTarget::None ? juce::MouseCursor::PointingHandCursor : juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void ModernDualConcentricEqKnob::mouseExit (const juce::MouseEvent&)
{
    hoverTarget = DragTarget::None;
    setMouseCursor (juce::MouseCursor::NormalCursor);
    repaint();
}

void ModernDualConcentricEqKnob::mouseDown (const juce::MouseEvent& e)
{
    const int clickedLbl = findClickedFreqLabel (e.position);
    if (clickedLbl >= 0 && freqAtt)
    {
        freqAtt->setValueAsCompleteGesture (static_cast<float> (clickedLbl));
        if (onUserFreqChanged) onUserFreqChanged (clickedLbl);
        return;
    }

    const float d = e.position.getDistanceFrom (getDialCentre());
    dragStartX = e.position.x;
    dragStartY = e.position.y;

    if (d <= getInnerRadius() + 1.5f)
    {
        if (! gainAtt) return;
        dragTarget = DragTarget::InnerGain;
        dragStartGain = gainDb;
        gainAtt->beginGesture();
    }
    else if (d <= getOuterRadius() + 8.0f)
    {
        if (! freqAtt) return;
        dragTarget = DragTarget::OuterFreq;
        dragStartFreq = freqIdx;
        freqAtt->beginGesture();
    }
    repaint();
}

void ModernDualConcentricEqKnob::mouseDrag (const juce::MouseEvent& e)
{
    if (dragTarget == DragTarget::InnerGain && gainAtt)
    {
        const float sens = e.mods.isShiftDown() ? 920.0f : 420.0f;
        const float deltaDb = ((dragStartY - e.position.y) / sens) * 24.0f;
        float nextDb = std::clamp (dragStartGain + deltaDb, -12.0f, 12.0f);
        if (std::abs (nextDb) < 0.14f) nextDb = 0.0f;
        gainAtt->setValueAsPartOfGesture (nextDb);
        if (onUserGainChanged) onUserGainChanged (nextDb);
    }
    else if (dragTarget == DragTarget::OuterFreq && freqAtt)
    {
        const float deltaPx = (e.position.x - dragStartX) + (dragStartY - e.position.y);
        const int step = static_cast<int> (std::round (deltaPx / 26.0f));
        const int maxIdx = std::max (0, freqLabels.size() - 1);
        const int nextIdx = std::clamp (dragStartFreq + step, 0, maxIdx);
        if (nextIdx != freqIdx)
        {
            freqAtt->setValueAsPartOfGesture (static_cast<float> (nextIdx));
            if (onUserFreqChanged) onUserFreqChanged (nextIdx);
        }
    }
}

void ModernDualConcentricEqKnob::mouseUp (const juce::MouseEvent&)
{
    if (dragTarget == DragTarget::InnerGain && gainAtt) gainAtt->endGesture();
    else if (dragTarget == DragTarget::OuterFreq && freqAtt) freqAtt->endGesture();
    dragTarget = DragTarget::None;
    repaint();
}

void ModernDualConcentricEqKnob::mouseDoubleClick (const juce::MouseEvent& e)
{
    if (e.position.getDistanceFrom (getDialCentre()) <= getInnerRadius() + 2.0f && gainAtt)
    {
        gainAtt->setValueAsCompleteGesture (0.0f);
        if (onUserGainChanged) onUserGainChanged (0.0f);
    }
}

void ModernDualConcentricEqKnob::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
{
    if (std::abs (wheel.deltaY) < 1e-4f) return;
    if (e.position.getDistanceFrom (getDialCentre()) <= getInnerRadius() + 1.5f && gainAtt)
    {
        const float nextDb = std::clamp (gainDb + (wheel.deltaY > 0.0f ? 0.4f : -0.4f), -12.0f, 12.0f);
        gainAtt->setValueAsCompleteGesture (nextDb);
        if (onUserGainChanged) onUserGainChanged (nextDb);
    }
    else if (freqAtt)
    {
        const int maxIdx = std::max (0, freqLabels.size() - 1);
        const int nextIdx = std::clamp (freqIdx + (wheel.deltaY > 0.0f ? 1 : -1), 0, maxIdx);
        freqAtt->setValueAsCompleteGesture (static_cast<float> (nextIdx));
        if (onUserFreqChanged) onUserFreqChanged (nextIdx);
    }
}

//==============================================================================
// ModernVuMeter
//==============================================================================
ModernVuMeter::ModernVuMeter (ShangriLabModernProcessor& proc) : processor (proc)
{
    setOpaque (true);
    startTimerHz (24);
}

void ModernVuMeter::timerCallback()
{
    if (! isShowing())
        return;

    float target = 0.0f;
    if (showGR)
        target = 1.0f - (std::clamp (processor.getCompGrDb(), 0.0f, 20.0f) / 20.0f);
    else
        target = juce::jmap (std::clamp (processor.getOutputVuDb(), -36.0f, 3.0f), -36.0f, 3.0f, 0.0f, 1.0f);

    const float next = smoothedNeedle * 0.70f + target * 0.30f;
    smoothedNeedle = (std::abs (next - target) < 0.0005f) ? target : next;

    if (std::abs (smoothedNeedle - lastPaintedNeedle) > 0.0014f)
    {
        lastPaintedNeedle = smoothedNeedle;
        repaint (getLocalBounds().reduced (4));
    }
}

void ModernVuMeter::paint (juce::Graphics& g)
{
    const auto& face = assets->getOrCreateVuFaceplate (getWidth(), getHeight(), showGR);
    g.drawImage (face, getLocalBounds().toFloat(), juce::RectanglePlacement::stretchToFit);

    auto glass = getLocalBounds().toFloat().reduced (4.5f);
    const float pivotX = glass.getCentreX();
    const float pivotY = glass.getBottom() + 14.0f;
    const float rad = glass.getHeight() + 5.0f;
    const float needleAngle = juce::jmap (smoothedNeedle, 0.0f, 1.0f, -0.75f, 0.75f);

    g.saveState();
    g.reduceClipRegion (glass.toNearestInt());
    g.setColour (juce::Colour (0xff10161f));
    g.drawLine (pivotX, pivotY,
                pivotX + std::sin (needleAngle) * (rad * 0.92f),
                pivotY - std::cos (needleAngle) * (rad * 0.92f),
                1.8f);
    g.restoreState();
}

//==============================================================================
// ModernMorphBar (Barra VERSE A <-> CHORUS B con degradado + cursor en vivo)
//==============================================================================
ModernMorphBar::ModernMorphBar (ShangriLabModernProcessor& proc) : processor (proc)
{
    setMouseCursor (juce::MouseCursor::PointingHandCursor);
    setTooltip ("Morph A (Verse) <-> B (Chorus): Drag, double-click, or automate in DAW");
    if (auto* p = proc.apvts.getParameter ("morphAmount"))
    {
        morphAtt = std::make_unique<juce::ParameterAttachment> (*p, [this] (float v)
        {
            targetVal = std::clamp (v, 0.0f, 1.0f);
            repaint();
        }, proc.apvts.undoManager);
        morphAtt->sendInitialUpdate();
    }
    displayedVal = targetVal;
    startTimerHz (24);
}

void ModernMorphBar::timerCallback()
{
    if (! isShowing()) return;
    const float live = std::clamp (processor.getLiveMorphPos(), 0.0f, 1.0f);
    displayedVal = live;
    if (std::abs (displayedVal - lastPaintedVal) > 0.002f)
    {
        lastPaintedVal = displayedVal;
        repaint();
    }
}

void ModernMorphBar::paint (juce::Graphics& g)
{
    auto area = getLocalBounds().toFloat().reduced (0.5f);
    const float pct = std::clamp (displayedVal, 0.0f, 1.0f);

    const juce::Colour borderCol = (pct > 0.85f) ? juce::Colour (0xfff2a640)
                                 : ((pct < 0.15f) ? juce::Colour (0xff48aef7) : juce::Colour (0xff82a8c6));
    g.setColour (juce::Colour (0xff10151d));
    g.fillRoundedRectangle (area, 4.0f);

    auto inner = area.reduced (2.5f);
    const float fillW = inner.getWidth() * pct;
    if (fillW > 1.0f)
    {
        juce::ColourGradient grad (juce::Colour (0xff2a88da), inner.getX(), inner.getCentreY(),
                                   juce::Colour (0xffe8982a), inner.getRight(), inner.getCentreY(), false);
        g.setGradientFill (grad);
        g.fillRoundedRectangle (inner.withWidth (fillW), 2.5f);
    }

    // Playhead cursor blanco nitido
    const float hx = inner.getX() + inner.getWidth() * pct;
    g.setColour (juce::Colours::white.withAlpha (0.95f));
    g.drawLine (hx, area.getY() + 1.5f, hx, area.getBottom() - 1.5f, 1.8f);

    // Micro-capsula oscura centrada para legibilidad 100% sobre el degradado
    const int pctInt = static_cast<int> (std::round (pct * 100.0f));
    const juce::String txt = (pctInt <= 0) ? "VERSE (0%)"
                           : ((pctInt >= 100) ? "CHORUS (100%)" : ("MORPH " + juce::String (pctInt) + "%"));
    auto pill = juce::Rectangle<float> (area.getCentreX() - 36.0f, area.getCentreY() - 6.5f, 72.0f, 13.0f);
    g.setColour (juce::Colour (0xff0e131b).withAlpha (0.86f));
    g.fillRoundedRectangle (pill, 2.5f);

    g.setColour (juce::Colour (0xfff4faff));
    g.setFont (juce::Font (juce::FontOptions (7.6f).withStyle ("Bold")));
    g.drawText (txt, pill, juce::Justification::centred);

    g.setColour (borderCol);
    g.drawRoundedRectangle (area, 4.0f, 1.15f);
}

void ModernMorphBar::setFromX (float x)
{
    if (! morphAtt) return;
    const float innerW = std::max (1.0f, static_cast<float> (getWidth()) - 6.0f);
    const float norm = std::clamp ((x - 3.0f) / innerW, 0.0f, 1.0f);
    morphAtt->setValueAsPartOfGesture (norm);
}

void ModernMorphBar::mouseDown (const juce::MouseEvent& e)
{
    if (! morphAtt) return;
    isDragging = true;
    morphAtt->beginGesture();
    setFromX (e.position.x);
}

void ModernMorphBar::mouseDrag (const juce::MouseEvent& e)
{
    if (isDragging) setFromX (e.position.x);
}

void ModernMorphBar::mouseUp (const juce::MouseEvent&)
{
    if (isDragging && morphAtt) morphAtt->endGesture();
    isDragging = false;
}

void ModernMorphBar::mouseDoubleClick (const juce::MouseEvent&)
{
    if (! morphAtt) return;
    const float next = (targetVal < 0.5f) ? 1.0f : 0.0f;
    morphAtt->setValueAsCompleteGesture (next);
}

void ModernMorphBar::mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel)
{
    if (! morphAtt || std::abs (wheel.deltaY) < 1e-4f) return;
    const float next = std::clamp (targetVal + (wheel.deltaY > 0.0f ? 0.05f : -0.05f), 0.0f, 1.0f);
    morphAtt->setValueAsCompleteGesture (next);
}

//==============================================================================
// ModernPulseScope (Visor en vivo GROOVE / PULSE clavado al BPM)
//==============================================================================
ModernPulseScope::ModernPulseScope (ShangriLabModernProcessor& proc) : processor (proc)
{
    setOpaque (true);
    pPulseOn      = proc.apvts.getRawParameterValue ("pulseOn");
    pPulsePattern = proc.apvts.getRawParameterValue ("pulsePattern");
    pPulseDepth   = proc.apvts.getRawParameterValue ("pulseDepth");
    startTimerHz (24);
}

void ModernPulseScope::timerCallback()
{
    if (! isShowing()) return;
    const bool  on     = pPulseOn      != nullptr && (pPulseOn->load (std::memory_order_relaxed) >= 0.5f);
    const bool  active = processor.isPulseActive();
    const int   pat    = pPulsePattern != nullptr ? std::clamp (static_cast<int> (pPulsePattern->load (std::memory_order_relaxed)), 0, 3) : 0;
    const float dep    = pPulseDepth   != nullptr ? pPulseDepth->load (std::memory_order_relaxed) : 0.0f;
    const float ph     = processor.getPulseBarPhase();

    if (on != lastOn || active != lastActive || pat != lastPat || std::abs (dep - lastDepth) > 0.005f
        || (on && active && std::abs (ph - lastPhase) > 0.004f))
    {
        lastOn = on; lastActive = active; lastPat = pat; lastDepth = dep; lastPhase = ph;
        repaint();
    }
}

void ModernPulseScope::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat().reduced (0.5f);
    const bool  on  = pPulseOn      != nullptr && (pPulseOn->load (std::memory_order_relaxed) >= 0.5f);
    const int   pat = pPulsePattern != nullptr ? std::clamp (static_cast<int> (pPulsePattern->load (std::memory_order_relaxed)), 0, 3) : 0;
    const float dep = pPulseDepth   != nullptr ? pPulseDepth->load (std::memory_order_relaxed) : 0.6f;
    const float ph  = processor.getPulseBarPhase();

    g.fillAll (juce::Colour (0xff9fa7b0));
    g.setColour (juce::Colour (0xff10151d));
    g.fillRoundedRectangle (r, 4.0f);
    g.setColour (on ? juce::Colour (0xff488ec4) : juce::Colour (0xff425064));
    g.drawRoundedRectangle (r, 4.0f, 1.1f);

    const float x0 = r.getX() + 4.0f;
    const float x1 = r.getRight() - 4.0f;
    const float yTop = r.getY() + 5.0f;
    const float yBot = r.getBottom() - 13.0f;
    const float w = std::max (1.0f, x1 - x0);
    const float h = std::max (1.0f, yBot - yTop);

    for (int b = 1; b < 4; ++b)
    {
        const float gx = x0 + w * (static_cast<float> (b) * 0.25f);
        g.setColour (juce::Colour (0xff242e3c));
        g.drawVerticalLine (static_cast<int> (std::round (gx)), yTop, yBot);
    }

    const float effDepth = on ? std::max (0.12f, dep) : 0.45f;
    juce::Path strokePath, fillPath;
    constexpr int kSteps = 84;
    for (int i = 0; i <= kSteps; ++i)
    {
        const float u = static_cast<float> (i) / static_cast<float> (kSteps);
        const float env = GroovePulseMath::computeGain (pat, effDepth, static_cast<double> (u) * 4.0);
        const float px = x0 + u * w;
        const float py = yBot - std::clamp (env, 0.0f, 1.0f) * h;
        if (i == 0)
        {
            strokePath.startNewSubPath (px, py);
            fillPath.startNewSubPath (px, yBot);
            fillPath.lineTo (px, py);
        }
        else
        {
            strokePath.lineTo (px, py);
            fillPath.lineTo (px, py);
        }
    }
    fillPath.lineTo (x1, yBot);
    fillPath.closeSubPath();

    g.setColour ((on ? juce::Colour (0xff38a8f5) : juce::Colour (0xff566476)).withAlpha (on ? 0.24f : 0.14f));
    g.fillPath (fillPath);
    g.setColour (on ? juce::Colour (0xff58c8ff) : juce::Colour (0xff647488));
    g.strokePath (strokePath, juce::PathStrokeType (1.5f));

    const bool running = on && processor.isPulseActive();
    if (running)
    {
        const float phX = x0 + std::clamp (ph, 0.0f, 1.0f) * w;
        g.setColour (juce::Colour (0xffffc85c));
        g.drawLine (phX, yTop - 1.0f, phX, yBot, 1.3f);
    }

    const int activeBeat = std::clamp (static_cast<int> (std::floor (ph * 4.0f)), 0, 3);
    g.setFont (juce::Font (juce::FontOptions (7.6f).withStyle ("Bold")));
    for (int b = 0; b < 4; ++b)
    {
        const float bx = x0 + w * ((static_cast<float> (b) + 0.5f) * 0.25f);
        g.setColour ((running && b == activeBeat) ? juce::Colour (0xffffd26e) : juce::Colour (0xff7e94ac));
        g.drawText (juce::String (b + 1), juce::Rectangle<float> (bx - 8.0f, yBot + 1.0f, 16.0f, 11.0f), juce::Justification::centred);
    }
}

//==============================================================================
// ModernAirWeightBadge (Capsula dual A:32% | W:45%)
//==============================================================================
void ModernAirWeightBadge::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat().reduced (0.5f);
    g.setColour (juce::Colour (0xff181e26));
    g.fillRoundedRectangle (r, 3.0f);
    g.setColour (juce::Colour (0xff5c6a7c));
    g.drawRoundedRectangle (r, 3.0f, 0.85f);

    const float halfW = r.getWidth() * 0.5f;
    g.setFont (juce::Font (juce::FontOptions (7.4f).withStyle ("Bold")));
    g.setColour (airPct > 0 ? juce::Colour (0xff76d0ff) : juce::Colour (0xff728294));
    g.drawText ("A:" + juce::String (airPct) + "%",
                juce::Rectangle<float> (r.getX() + 1.0f, r.getY(), halfW - 1.0f, r.getHeight()),
                juce::Justification::centred);

    g.setColour (weightPct > 0 ? juce::Colour (0xffffc660) : juce::Colour (0xff728294));
    g.drawText ("W:" + juce::String (weightPct) + "%",
                juce::Rectangle<float> (r.getX() + halfW, r.getY(), halfW - 1.0f, r.getHeight()),
                juce::Justification::centred);
}

//==============================================================================
// Modern4MicStagePad (Capa estatica Retina 2x + Shift axis lock + 9 fuentes)
//==============================================================================
Modern4MicStagePad::Modern4MicStagePad (ShangriLabModernProcessor& proc)
    : processor (proc), apvts (proc.apvts)
{
    setOpaque (true);

    pRoomOn       = apvts.getRawParameterValue ("roomOn");
    pPhaseAlign   = apvts.getRawParameterValue ("phaseAlign");
    pMainStereo   = apvts.getRawParameterValue ("mainStereo");
    pMic2DimMode  = apvts.getRawParameterValue ("mic2DimMode");
    pFarShiftMode = apvts.getRawParameterValue ("farShiftMode");
    pMode         = apvts.getRawParameterValue ("mode");
    pRoom         = apvts.getRawParameterValue ("room");
    pWalls        = apvts.getRawParameterValue ("walls");
    pSource       = apvts.getRawParameterValue ("source");
    pMonitorType      = apvts.getRawParameterValue ("monitorType");
    pTranslationModel = apvts.getRawParameterValue ("translationModel");
    pPairSpread   = apvts.getRawParameterValue ("pairSpread");

    for (size_t i = 0; i < 4; ++i)
    {
        const juce::String pfx = "mic" + juce::String (static_cast<int> (i) + 1);
        pMicX[i]    = apvts.getRawParameterValue (pfx + "X");
        pMicY[i]    = apvts.getRawParameterValue (pfx + "Y");
        pMicGain[i] = apvts.getRawParameterValue (pfx + "Gain");
    }

    startTimerHz (15);
}

Modern4MicStagePad::~Modern4MicStagePad()
{
    endDragGesture();
}

void Modern4MicStagePad::beginDragGesture (int standIdx)
{
    endDragGesture();

    dragGestureStand  = std::clamp (standIdx, 0, 3);
    dragGestureLinked = linkFarMics && (dragGestureStand == 2 || dragGestureStand == 3);
    dragGestureActive = true;

    const juce::String pfx = "mic" + juce::String (dragGestureStand + 1);
    if (auto* pX = apvts.getParameter (pfx + "X")) pX->beginChangeGesture();
    if (auto* pY = apvts.getParameter (pfx + "Y")) pY->beginChangeGesture();

    if (dragGestureLinked)
    {
        const int partner = (dragGestureStand == 2) ? 3 : 2;
        const juce::String partnerPfx = "mic" + juce::String (partner + 1);
        if (auto* ppX = apvts.getParameter (partnerPfx + "X")) ppX->beginChangeGesture();
        if (auto* ppY = apvts.getParameter (partnerPfx + "Y")) ppY->beginChangeGesture();
    }
}

void Modern4MicStagePad::endDragGesture()
{
    if (! dragGestureActive) return;

    const juce::String pfx = "mic" + juce::String (dragGestureStand + 1);
    if (auto* pX = apvts.getParameter (pfx + "X")) pX->endChangeGesture();
    if (auto* pY = apvts.getParameter (pfx + "Y")) pY->endChangeGesture();

    if (dragGestureLinked)
    {
        const int partner = (dragGestureStand == 2) ? 3 : 2;
        const juce::String partnerPfx = "mic" + juce::String (partner + 1);
        if (auto* ppX = apvts.getParameter (partnerPfx + "X")) ppX->endChangeGesture();
        if (auto* ppY = apvts.getParameter (partnerPfx + "Y")) ppY->endChangeGesture();
    }

    dragGestureActive = false;
    dragGestureStand  = -1;
    dragGestureLinked = false;
}

Modern4MicStagePad::VisualSnapshot Modern4MicStagePad::captureSnapshot() const
{
    VisualSnapshot s;
    s.roomOn       = loadP (pRoomOn) >= 0.5f;
    s.phaseSafe    = loadP (pPhaseAlign) >= 0.5f;
    s.mainStereo   = loadP (pMainStereo) >= 0.5f;
    s.mic2DimMode  = loadP (pMic2DimMode) >= 0.5f;
    s.farMode = std::clamp (static_cast<int> (std::round (loadP (pFarShiftMode))), 0, 3);
    s.modeIdx      = static_cast<int> (loadP (pMode));
    s.roomIdx      = static_cast<int> (loadP (pRoom));
    s.wallsLive    = static_cast<int> (loadP (pWalls));
    s.sourceIdx    = static_cast<int> (loadP (pSource));
    s.monitorIdx   = static_cast<int> (loadP (pMonitorType));
    s.transIdx     = static_cast<int> (loadP (pTranslationModel));
    s.soloMask     = processor.getSoloMask();
    s.pairSpread   = loadP (pPairSpread);

    for (size_t i = 0; i < 4; ++i)
    {
        s.x[i] = loadP (pMicX[i]);
        s.y[i] = loadP (pMicY[i]);
        s.g[i] = loadP (pMicGain[i]);
    }
    return s;
}

void Modern4MicStagePad::timerCallback()
{
    if (! isShowing() || isDragging)
        return;

    const auto cur = captureSnapshot();
    if (cur.modeIdx == 0 && selectedStand == 0)
        setSelectedStand (1);

    if (! snapshotInitialized || cur.differsFrom (lastSnapshot))
    {
        lastSnapshot = cur;
        snapshotInitialized = true;
        stageStaticDirty = true;
        repaint();
    }
}

void Modern4MicStagePad::setSelectedStand (int idx)
{
    const int modeIdx = static_cast<int> (loadP (pMode));
    int clamped = std::clamp (idx, 0, 3);
    if (modeIdx == 0 && clamped == 0)
        clamped = 1;

    if (selectedStand != clamped)
    {
        selectedStand = clamped;
        stageStaticDirty = true;
        if (onSelectedStandChanged) onSelectedStandChanged (selectedStand);
        repaint();
    }
}

void Modern4MicStagePad::centerStand (int idx)
{
    const juce::String pfx = "mic" + juce::String (std::clamp (idx, 0, 3) + 1);
    if (auto* pX = apvts.getParameter (pfx + "X"))
    {
        pX->beginChangeGesture();
        pX->setValueNotifyingHost (0.5f);
        pX->endChangeGesture();
    }
    stageStaticDirty = true;
    repaint();
}

juce::Point<float> Modern4MicStagePad::getStandBasePos (int idx, juce::Rectangle<float> area) const
{
    const auto i = static_cast<size_t> (std::clamp (idx, 0, 3));
    const float mx = loadP (pMicX[i]);
    const float my = loadP (pMicY[i]);
    const int roomIdx = std::clamp (static_cast<int> (loadP (pRoom)), 0, 1);
    const auto geom = getModernRoomGeometry (roomIdx);

    const float yTop  = area.getY() + area.getHeight() * geom.yTopRatio;
    const float yBot  = area.getY() + area.getHeight() * geom.yBotRatio;
    const float sy    = juce::jmap (my, 0.0f, 1.0f, yTop, yBot);
    const float halfW = juce::jmap (my, 0.0f, 1.0f, area.getWidth() * geom.backHalfW, area.getWidth() * geom.frontHalfW);
    const float sx    = area.getCentreX() + mx * halfW;
    return { sx, sy };
}

float Modern4MicStagePad::getStandScale (int idx) const
{
    const auto i = static_cast<size_t> (std::clamp (idx, 0, 3));
    const float my = loadP (pMicY[i]);
    const int roomIdx = std::clamp (static_cast<int> (loadP (pRoom)), 0, 1);
    const auto geom = getModernRoomGeometry (roomIdx);
    return juce::jmap (my, 0.0f, 1.0f, geom.minScale, geom.maxScale);
}

float Modern4MicStagePad::getStandVisualHeight (int idx, float scale) const
{
    static constexpr std::array<float, 4> baseHeights { 116.0f, 138.0f, 146.0f, 146.0f };
    const float baseH = baseHeights[static_cast<size_t> (std::clamp (idx, 0, 3))];
    const float padFactor = std::clamp (static_cast<float> (getHeight()) / 360.0f, 0.88f, 1.48f);
    return baseH * scale * padFactor;
}

juce::Rectangle<float> Modern4MicStagePad::getStandTagRect (int idx, juce::Rectangle<float> area) const
{
    const auto base = getStandBasePos (idx, area);
    const float sc  = getStandScale (idx);
    const float vh  = getStandVisualHeight (idx, sc);
    const float tagW = (idx >= 2) ? 124.0f : 106.0f;
    const float tagH = 14.5f;
    const float tagX = std::clamp (base.x - tagW * 0.5f, area.getX() + 4.0f, area.getRight() - tagW - 4.0f);
    const float aboveY = std::max (area.getY() + 26.0f, base.y - vh - 13.0f);

    if (idx <= 1)
    {
        const float haloRy = 8.0f * sc;
        const float belowY = base.y + haloRy + 3.5f;
        const juce::Rectangle<float> cand (tagX, belowY, tagW, tagH);

        const juce::Rectangle<float> srcHudGuard (area.getX() + 4.0f, area.getBottom() - 32.0f, 170.0f, 28.0f);
        const juce::Rectangle<float> selHudGuard (area.getRight() - 196.0f, area.getBottom() - 46.0f, 192.0f, 42.0f);
        const bool collidesBottom = (cand.getBottom() > area.getBottom() - 6.0f)
                                 || cand.intersects (srcHudGuard)
                                 || cand.intersects (selHudGuard);

        if (collidesBottom)
        {
            const float floorAboveBaseY = std::clamp (base.y - haloRy - tagH - 3.5f, area.getY() + area.getHeight() * 0.66f, area.getBottom() - tagH - 6.0f);
            return { tagX, floorAboveBaseY, tagW, tagH };
        }
        return cand;
    }

    return { tagX, aboveY, tagW, tagH };
}

int Modern4MicStagePad::findTargetStand (juce::Point<float> pt, juce::Rectangle<float> area, float& outMinDist, bool preferSelected) const
{
    const int modeIdx = static_cast<int> (loadP (pMode));
    std::uint8_t effectiveMask = processor.getSoloMask();
    if (modeIdx == 0) effectiveMask &= static_cast<std::uint8_t> (~0x01u);
    const bool anySolo = (effectiveMask != 0);

    auto isStandVisible = [&] (int i)
    {
        if (modeIdx == 0 && i == 0) return false;
        if (anySolo && (((effectiveMask >> i) & 0x01u) == 0)) return false;
        return loadP (pMicGain[static_cast<size_t> (i)]) > 0.005f;
    };

    for (int i = 3; i >= 0; --i)
    {
        if (! isStandVisible (i)) continue;
        if (getStandTagRect (i, area).expanded (3.0f).contains (pt))
        {
            outMinDist = 0.0f;
            return i;
        }
    }

    auto distToStand = [&] (int i)
    {
        const auto base = getStandBasePos (i, area);
        const float sc  = getStandScale (i);
        const float vh  = getStandVisualHeight (i, sc);
        const juce::Point<float> topPt (base.x, base.y - vh * 0.82f);
        const juce::Point<float> midPt (base.x, base.y - vh * 0.42f);
        return std::min ({ pt.getDistanceFrom (base), pt.getDistanceFrom (topPt), pt.getDistanceFrom (midPt) });
    };

    if (preferSelected && isStandVisible (selectedStand))
    {
        const float selDist = distToStand (selectedStand);
        if (selDist < 36.0f)
        {
            outMinDist = selDist;
            return selectedStand;
        }
    }

    outMinDist = 1e9f;
    int best = (modeIdx == 0 && selectedStand == 0) ? 1 : selectedStand;
    for (int i = 0; i < 4; ++i)
    {
        if (! isStandVisible (i)) continue;
        const float d = distToStand (i);
        if (d < outMinDist)
        {
            outMinDist = d;
            best = i;
        }
    }
    return best;
}

void Modern4MicStagePad::drawWalnutStudioTable (juce::Graphics& g, float cx, float floorY,
                                                float frontW, float legH, float areaH, float alpha) const
{
    // Mesita de estudio en madera nogal con patas negras mate — perspectiva exacta con ModernRoomGeometry
    const float backW   = frontW * 0.84f;
    const float depthY  = std::clamp (areaH * 0.028f, 7.0f, 15.0f);
    const float lipH    = std::clamp (areaH * 0.014f, 3.8f, 7.2f);
    const float topMidY = floorY - legH;
    const float yBack   = topMidY - depthY * 0.50f;
    const float yFront  = topMidY + depthY * 0.50f;

    const float rearFloorY  = floorY - depthY * 0.30f;
    const float frontFloorY = floorY + depthY * 0.32f;

    // 1. Sombra suave proyectada en el piso bajo la mesita
    g.setColour (juce::Colours::black.withAlpha (0.36f * alpha));
    g.fillEllipse (cx - frontW * 0.52f, floorY - depthY * 0.38f, frontW * 1.04f, depthY * 1.25f);

    // 2. Patas traseras de acero negro mate (mas oscuras y remetidas al 86% del borde trasero)
    const float rearLegW = std::clamp (frontW * 0.024f, 2.2f, 4.2f);
    const float rearOffX = backW * 0.43f;
    auto drawLeg = [&] (float lx, float yTop, float yBot, float lw, bool isFront)
    {
        g.setColour (juce::Colours::black.withAlpha (0.45f * alpha));
        g.fillEllipse (lx - lw * 1.15f, yBot - 1.5f, lw * 2.3f, 3.4f);

        juce::ColourGradient legGrad (
            (isFront ? juce::Colour (0xff2b3038) : juce::Colour (0xff191c22)).withAlpha (alpha),
            lx - lw * 0.5f, yTop,
            (isFront ? juce::Colour (0xff111317) : juce::Colour (0xff0b0d10)).withAlpha (alpha),
            lx + lw * 0.5f, yTop, false);
        g.setGradientFill (legGrad);
        g.fillRoundedRectangle (lx - lw * 0.5f, yTop, lw, std::max (2.0f, yBot - yTop), 0.9f);

        if (isFront)
        {
            g.setColour (juce::Colours::white.withAlpha (0.14f * alpha));
            g.drawLine (lx - lw * 0.25f, yTop + 1.0f, lx - lw * 0.25f, yBot - 1.5f, 0.7f);
        }
    };

    drawLeg (cx - rearOffX, yFront + lipH * 0.5f, rearFloorY, rearLegW, false);
    drawLeg (cx + rearOffX, yFront + lipH * 0.5f, rearFloorY, rearLegW, false);

    // 3. Traviesa estructural oscura bajo el tablero (marco negro mate)
    const float apronH = std::clamp (lipH * 0.65f, 2.2f, 4.5f);
    g.setColour (juce::Colour (0xff12151a).withAlpha (0.94f * alpha));
    g.fillRect (cx - frontW * 0.44f, yFront + lipH - 0.5f, frontW * 0.88f, apronH);

    // 4. Patas delanteras de acero negro mate (88% del borde frontal)
    const float frontLegW = std::clamp (frontW * 0.028f, 2.6f, 4.8f);
    const float frontOffX = frontW * 0.44f;
    drawLeg (cx - frontOffX, yFront + lipH * 0.6f, frontFloorY, frontLegW, true);
    drawLeg (cx + frontOffX, yFront + lipH * 0.6f, frontFloorY, frontLegW, true);

    // 5. Tablero trapezoidal en perspectiva — Madera Nogal con veta sutil
    juce::Path topSurface;
    topSurface.startNewSubPath (cx - backW  * 0.5f, yBack);
    topSurface.lineTo          (cx + backW  * 0.5f, yBack);
    topSurface.lineTo          (cx + frontW * 0.5f, yFront);
    topSurface.lineTo          (cx - frontW * 0.5f, yFront);
    topSurface.closeSubPath();

    juce::ColourGradient walnutTop (juce::Colour (0xff4d301d).withAlpha (alpha), cx, yBack,
                                    juce::Colour (0xff784e31).withAlpha (alpha), cx, yFront, false);
    walnutTop.addColour (0.55, juce::Colour (0xff664026).withAlpha (alpha));
    g.setGradientFill (walnutTop);
    g.fillPath (topSurface);

    // Micro-vetas longitudinales de nogal recortadas al trapecio
    g.saveState();
    g.reduceClipRegion (topSurface);
    for (int k = 1; k <= 4; ++k)
    {
        const float frac = static_cast<float> (k) / 5.0f;
        const float gy = yBack + depthY * frac;
        g.setColour (((k & 1) == 0 ? juce::Colour (0xff2c190d) : juce::Colour (0xff9c6c46)).withAlpha (0.20f * alpha));
        g.drawHorizontalLine (static_cast<int> (std::round (gy)), cx - frontW * 0.5f, cx + frontW * 0.5f);
    }
    g.restoreState();

    // Borde superior trasero y laterales sutiles
    g.setColour (juce::Colour (0xff2b180c).withAlpha (0.72f * alpha));
    g.strokePath (topSurface, juce::PathStrokeType (0.85f));

    // 6. Canto frontal biselado en nogal oscuro + linea de brillo especular
    juce::Rectangle<float> frontLip (cx - frontW * 0.5f, yFront, frontW, lipH);
    juce::ColourGradient walnutLip (juce::Colour (0xff5c3a22).withAlpha (alpha), frontLip.getX(), frontLip.getY(),
                                    juce::Colour (0xff2f1b0e).withAlpha (alpha), frontLip.getX(), frontLip.getBottom(), false);
    g.setGradientFill (walnutLip);
    g.fillRoundedRectangle (frontLip, 1.2f);

    g.setColour (juce::Colour (0xffb8875a).withAlpha (0.45f * alpha));
    g.drawLine (frontLip.getX() + 1.0f, frontLip.getY() + 0.5f, frontLip.getRight() - 1.0f, frontLip.getY() + 0.5f, 0.9f);
    g.setColour (juce::Colours::black.withAlpha (0.55f * alpha));
    g.drawLine (frontLip.getX(), frontLip.getBottom(), frontLip.getRight(), frontLip.getBottom(), 0.9f);
}

void Modern4MicStagePad::drawAmpFallback (juce::Graphics& g, float cx, float floorY, int sourceIdx, int monitorIdx, bool mainStereo, float scale, float alpha) const
{
    auto drawCabinet = [&] (float x, float y, float w, float h, juce::Colour tolex, juce::Colour grille, int speakers)
    {
        g.setColour (tolex.withAlpha (alpha));
        g.fillRoundedRectangle (x - w * 0.5f, y - h, w, h, 3.0f * scale);
        g.setColour (juce::Colour (0xff8ab4d8).withAlpha (0.85f * alpha));
        g.drawRoundedRectangle (x - w * 0.5f, y - h, w, h, 3.0f * scale, 1.2f);
        g.setColour (grille.withAlpha (0.92f * alpha));
        g.fillRect (x - w * 0.43f, y - h * 0.88f, w * 0.86f, h * 0.78f);

        g.setColour (juce::Colour (0xff101318).withAlpha (0.55f * alpha));
        if (speakers == 1)
        {
            const float r = std::min (w, h) * 0.28f;
            g.fillEllipse (x - r, y - h * 0.48f - r, r * 2.0f, r * 2.0f);
        }
        else
        {
            const float r = std::min (w * 0.22f, h * 0.22f);
            g.fillEllipse (x - w * 0.22f - r, y - h * 0.48f - r, r * 2.0f, r * 2.0f);
            g.fillEllipse (x + w * 0.22f - r, y - h * 0.48f - r, r * 2.0f, r * 2.0f);
        }
    };

    if (sourceIdx == 4)
        drawCabinet (cx, floorY, 64.0f * scale, 54.0f * scale, juce::Colour (0xff1d2128), juce::Colour (0xff5d6978), 1);
    else if (sourceIdx == 5)
    {
        drawCabinet (cx - 42.0f * scale, floorY, 58.0f * scale, 48.0f * scale, juce::Colour (0xff1d2128), juce::Colour (0xff5d6978), 1);
        drawCabinet (cx + 42.0f * scale, floorY, 58.0f * scale, 48.0f * scale, juce::Colour (0xff1d2128), juce::Colour (0xff5d6978), 1);
    }
    else if (sourceIdx == 6)
    {
        drawCabinet (cx, floorY, 72.0f * scale, 66.0f * scale, juce::Colour (0xff171a20), juce::Colour (0xff363d47), 2);
    }
    else if (sourceIdx == 7)
    {
        const float w = 72.0f * scale, h = 24.0f * scale;
        g.setColour (juce::Colour (0xff161b22).withAlpha (alpha));
        g.fillRoundedRectangle (cx - w * 0.5f, floorY - h, w, h, 3.0f * scale);
        g.setColour (juce::Colour (0xff64c2f5).withAlpha (0.85f * alpha));
        g.drawRoundedRectangle (cx - w * 0.5f, floorY - h, w, h, 3.0f * scale, 1.1f);
        g.setColour (juce::Colour (0xffffb85c).withAlpha (0.95f * alpha));
        g.fillEllipse (cx + w * 0.28f, floorY - h * 0.65f, 4.5f * scale, 4.5f * scale);
    }
    else if (sourceIdx == 8)
    {
        const bool isBass15 = (monitorIdx == 1);
        const auto bodyCol = isBass15 ? juce::Colour (0xff1c2026) : juce::Colour (0xffe4e8ed);
        const float w = (isBass15 ? 72.0f : 62.0f) * scale;
        const float h = (isBass15 ? 62.0f : 52.0f) * scale;
        if (mainStereo)
        {
            drawCabinet (cx - 42.0f * scale, floorY, w * 0.90f, h * 0.92f, bodyCol, juce::Colour (0xff2b3038), 1);
            drawCabinet (cx + 42.0f * scale, floorY, w * 0.90f, h * 0.92f, bodyCol, juce::Colour (0xff2b3038), 1);
        }
        else
        {
            drawCabinet (cx, floorY, w, h, bodyCol, juce::Colour (0xff2b3038), 1);
        }
    }
}

void Modern4MicStagePad::drawTipsOverlay (juce::Graphics& g, juce::Rectangle<float> area, int sourceIdx) const
{
    const float w = std::min (314.0f, area.getWidth() * 0.52f);
    const float h = 152.0f;
    juce::Rectangle<float> card (area.getRight() - w - 10.0f, area.getY() + 30.0f, w, h);

    g.setColour (juce::Colour (0xff11161e).withAlpha (0.94f));
    g.fillRoundedRectangle (card, 6.0f);
    g.setColour (juce::Colour (0xff48aef7));
    g.drawRoundedRectangle (card, 6.0f, 1.3f);

    static const std::array<juce::String, 10> titles {
        "MODERN TIPS: POP VOCALS",
        "MODERN TIPS: MODERN DRUMS",
        "MODERN TIPS: GUITAR / PIANO / SYNTH",
        "MODERN TIPS: MONITORS & AUDIOPHILE",
        "MODERN TIPS: GUITAR MONO",
        "MODERN TIPS: GUITAR STEREO",
        "MODERN TIPS: MODERN BASS",
        "MODERN TIPS: LINE / DIRECT (NAM & SYNTH)",
        "MODERN TIPS: FRFR CAB (MODELERS)",
        "MODERN TIPS: TRANSLATION / LO-FI"
    };

    static const std::array<juce::String, 10> bodies {
        "1. MicroShift v3: [M] ON + push FX / WIDE > 1.00 to carve Mid for crystal MONO!\n"
        "2. Per-Mic EQ: Sculpt 3:SH L / 4:SH R (or 2:DIM) independently from Lead Vocal.\n"
        "3. STAGE ATTACK: Raise to let consonants punch clean before room/FX blooms.",

        "1. Punch: Turn [M] & [D] OFF for pure 3D Room Mics + OTT (SC FILTER OFF).\n"
        "2. Clean Kit: Raise STAGE ATTACK so snare crack stays upfront + wide room bloom.\n"
        "3. Close Crush: Try PAR ROUTE = Close Mic for NY punch with open Metro Glass.",

        "1. Organic Width: Enable [D] Dimension D v2 on Stand 2 (mono-safe SDD-320!).\n"
        "2. Micro-Motion: 'Wide Micro-Pan' adds silky stereo width & glide.\n"
        "3. Delay SYNC: Lock 1/8D or 1/4 to Logic BPM with auto-ducking.",

        "1. Audiophile Hi-End: Select 4th Monitor for B&W Diamond-style reference check.\n"
        "2. Phase Safe: Keeps 0ms mono-safe; turn OFF for speaker triangle ITD crossfeed.\n"
        "3. Studio Re-Mic: Turn [D] & [M] OFF to capture Metro / Glass room walls.",

        "1. DI / Raw Amp: Use EP-1 Glue + Low Rec + 1:CLOSE centered.\n"
        "2. Asymmetric Doubler: Unlink 3+4 in [M] MicroShift + EQ L vs R differently!\n"
        "3. OTT / Multi: Auto-Gain RMS keeps output locked to input level.",

        "1. Wide Wall: CLOSE STEREO ON + 2 [D] Dimension + 3+4 [M] MicroShift.\n"
        "2. Synced Bounce: Ping-Pong Clean with SYNC ON (1/8 or 1/8D).\n"
        "3. Balance: Pop Air EQ cleans low-mids automatically when boosting Low.",

        "1. Sub Core: EP-1 Glue + Low Rec focuses pick/mids while keeping subs.\n"
        "2. Safe Width: [M] MicroShift auto-protects subs below 320 Hz.\n"
        "3. Full Low-End: Keep SC FILTER OFF in OTT/Multipressor for weight.",

        "1. Zero Double-Cab: Flat 20Hz-20kHz path for NAM/IR, synths & mix buses.\n"
        "2. Mono or Stereo: Toggle CLOSE STEREO to match your synth or pedalboard.\n"
        "3. Pure Width: Use 2 [D] Dim D + 3+4 [M] MicroShift with per-mic EQ!",

        "1. Real Stage FRFR: Choose Guitar 12\", Bass 15\" or Studio Flat.\n"
        "2. Stereo FRFR Rig: Turn CLOSE STEREO ON for dual FRFR cabinets!\n"
        "3. Off-Axis Smooth: Drag 1:CLOSE sideways to soften digital fizz.",

        "1. Vinyl Stereo/Mono: CLOSE STEREO toggles LP 33 1/3 vs 45 RPM; GLUE adds subtle crackle.\n"
        "2. Car / Earbuds / Phone / Boombox: Instant mix translation checks (mono-safe in PHASE SAFE).\n"
        "3. Real Acoustics: Turn PHASE SAFE OFF for Car cabin ER, Phone desk & Megaphone horn!"
    };

    const size_t idx = static_cast<size_t> (std::clamp (sourceIdx, 0, 9));
    auto inner = card.reduced (9.0f, 7.0f);

    g.setColour (juce::Colour (0xff7fd4ff));
    g.setFont (juce::Font (juce::FontOptions (9.3f).withStyle ("Bold")));
    g.drawText (titles[idx], inner.removeFromTop (15.0f), juce::Justification::centredLeft);

    g.setColour (juce::Colour (0xffe0eaf5));
    g.setFont (juce::Font (juce::FontOptions (8.5f)));
    g.drawFittedText (bodies[idx], inner.toNearestInt(), juce::Justification::topLeft, 9);
}

void Modern4MicStagePad::renderStageScene (juce::Graphics& g, int cw, int ch)
{
    g.setImageResamplingQuality (juce::Graphics::mediumResamplingQuality);

    g.fillAll (juce::Colour (0xff161b23));

    auto area = juce::Rectangle<float> (0.0f, 0.0f, static_cast<float> (cw), static_cast<float> (ch)).reduced (2.0f);
    const bool roomIsOn     = loadP (pRoomOn) >= 0.5f;
    const int modeIdx       = static_cast<int> (loadP (pMode));
    const int roomIdx       = std::clamp (static_cast<int> (loadP (pRoom)), 0, 1);
    const int wallsLive     = static_cast<int> (loadP (pWalls));
    const int sourceIdx     = std::clamp (static_cast<int> (loadP (pSource)), 0, 9);
    const int monitorIdx    = std::clamp (static_cast<int> (loadP (pMonitorType)), 0, 2);
    const int transIdx      = std::clamp (static_cast<int> (loadP (pTranslationModel)), 0, 6);
    const bool phaseOk      = loadP (pPhaseAlign) >= 0.5f;
    const bool mainStereo   = loadP (pMainStereo) >= 0.5f;
    const bool mic2DimMode  = loadP (pMic2DimMode) >= 0.5f;
    const int  farMode      = std::clamp (static_cast<int> (std::round (loadP (pFarShiftMode))), 0, 3);
    const bool farShiftMode = (farMode >= 1);
    const float pairW       = loadP (pPairSpread);

    juce::Path clip;
    clip.addRoundedRectangle (area, 6.0f);
    g.saveState();
    g.reduceClipRegion (clip);

    const int targetW = std::max (1, static_cast<int> (std::round (area.getWidth())));
    const int targetH = std::max (1, static_cast<int> (std::round (area.getHeight())));
    const auto& roomBgImg = assets->getOrCreateStageRoomBg (roomIdx, targetW, targetH);

    if (roomBgImg.isValid())
    {
        g.drawImage (roomBgImg, area, juce::RectanglePlacement::stretchToFit);
        const float dimAlpha = ! roomIsOn ? 0.70f : (wallsLive ? 0.06f : 0.26f);
        g.setColour (juce::Colour (0xff0b1017).withAlpha (dimAlpha));
        g.fillRect (area);
    }
    else
    {
        juce::ColourGradient bg (roomIdx == 0 ? juce::Colour (0xff1e3248) : juce::Colour (0xff3a424d),
                                 area.getTopLeft(), juce::Colour (0xff10151c), area.getBottomRight(), false);
        g.setGradientFill (bg);
        g.fillRect (area);
    }

    const float stageAlpha = roomIsOn ? 1.0f : 0.35f;
    const float srcFloorX = area.getCentreX();
    const bool isCabinetSource = (sourceIdx >= 4);
    const float floorRatio = isCabinetSource ? 0.618f : 0.625f;
    const float srcFloorY = area.getY() + area.getHeight() * floorRatio;
    const float roomScale = 0.66f;

    const float tableFloorY = area.getY() + area.getHeight() * 0.625f;

    if (sourceIdx == 3 && monitorIdx == 2) // Monitors -> Audiophile Hi-End (directo en piso!)
    {
        const auto& audImg = assets->getAudiophileImage();
        if (audImg.isValid())
        {
            const float drawH  = area.getHeight() * 0.255f;
            const float aspect = static_cast<float> (audImg.getWidth()) / std::max (1.0f, static_cast<float> (audImg.getHeight()));
            const float drawW  = std::min (drawH * aspect, area.getWidth() * 0.34f);
            const float finalH = drawW / std::max (0.1f, aspect);

            const float shadowW = std::clamp (drawW * 0.92f, 36.0f, 128.0f);
            const float shadowH = std::clamp (shadowW * 0.11f, 4.5f, 9.5f);
            g.setColour (juce::Colours::black.withAlpha (0.40f * stageAlpha));
            g.fillEllipse (srcFloorX - shadowW * 0.5f, tableFloorY - shadowH * 0.45f, shadowW, shadowH);

            juce::Rectangle<float> dest (srcFloorX - drawW * 0.5f, tableFloorY - finalH, drawW, finalH);
            g.setOpacity (stageAlpha);
            g.drawImage (audImg, dest, juce::RectanglePlacement::stretchToFit);
            g.setOpacity (1.0f);
        }
        else
        {
            const auto& fallbackImg = assets->getSourceImage (3);
            if (fallbackImg.isValid())
            {
                const float drawH  = area.getHeight() * 0.31f * roomScale;
                const float aspect = static_cast<float> (fallbackImg.getWidth()) / std::max (1.0f, static_cast<float> (fallbackImg.getHeight()));
                const float drawW  = drawH * aspect;
                g.setOpacity (stageAlpha);
                g.drawImage (fallbackImg, juce::Rectangle<float> (srcFloorX - drawW * 0.5f, srcFloorY - drawH + drawH * 0.05f, drawW, drawH),
                             juce::RectanglePlacement::stretchToFit);
                g.setOpacity (1.0f);
            }
        }
    }
    else if (sourceIdx < 7)
    {
        const auto sIdx = static_cast<size_t> (sourceIdx);
        const auto& srcImg = assets->getSourceImage (sourceIdx);
        if (srcImg.isValid())
        {
            static constexpr std::array<float, 7> srcHeightRatios { 0.33f, 0.36f, 0.37f, 0.31f, 0.19f, 0.24f, 0.30f };
            static constexpr std::array<float, 7> srcBottomMargin { 0.04f, 0.05f, 0.10f, 0.05f, 0.15f, 0.27f, 0.06f };

            const float drawH  = area.getHeight() * srcHeightRatios[sIdx] * roomScale;
            const float aspect = static_cast<float> (srcImg.getWidth()) / std::max (1.0f, static_cast<float> (srcImg.getHeight()));
            const float drawW  = drawH * aspect;
            const float yNudge = drawH * srcBottomMargin[sIdx];

            const float shadowW = std::clamp (drawW * 0.62f, 26.0f, 108.0f);
            const float shadowH = std::clamp (shadowW * 0.10f, 4.0f, 9.0f);
            g.setColour (juce::Colours::black.withAlpha (0.32f * stageAlpha));
            g.fillEllipse (srcFloorX - shadowW * 0.5f, srcFloorY - shadowH * 0.45f, shadowW, shadowH);

            juce::Rectangle<float> srcDest (srcFloorX - drawW * 0.5f, srcFloorY - drawH + yNudge, drawW, drawH);
            g.setOpacity (stageAlpha);
            g.drawImage (srcImg, srcDest, juce::RectanglePlacement::stretchToFit);
            g.setOpacity (1.0f);
        }
        else if (sourceIdx >= 4)
        {
            g.setColour (juce::Colours::black.withAlpha (0.30f * stageAlpha));
            g.fillEllipse (srcFloorX - 42.0f * roomScale, srcFloorY - 4.0f, 84.0f * roomScale, 8.0f);
            drawAmpFallback (g, srcFloorX, srcFloorY + 4.0f, sourceIdx, monitorIdx, mainStereo, roomScale, stageAlpha);
        }
    }
    else if (sourceIdx == 7) // Line / Direct sobre mesita de nogal!
    {
        const float legH    = area.getHeight() * 0.108f;
        const float topY    = tableFloorY - legH;
        const auto& lineImg = assets->getLineDirectImage();
        const float drawH   = area.getHeight() * 0.070f;
        const float aspect  = lineImg.isValid()
            ? (static_cast<float> (lineImg.getWidth()) / std::max (1.0f, static_cast<float> (lineImg.getHeight())))
            : 1.333f;
        const float drawW     = std::min (drawH * aspect, area.getWidth() * 0.22f);
        const float finalH    = drawW / std::max (0.1f, aspect);
        const float tblFrontW = std::clamp (drawW * 1.16f + area.getWidth() * 0.018f,
                                            area.getWidth() * 0.088f, area.getWidth() * 0.30f);

        drawWalnutStudioTable (g, srcFloorX, tableFloorY, tblFrontW, legH, area.getHeight(), stageAlpha);

        g.setColour (juce::Colours::black.withAlpha (0.44f * stageAlpha));
        g.fillEllipse (srcFloorX - drawW * 0.50f, topY - 2.2f, drawW, 4.4f);

        if (lineImg.isValid())
        {
            g.setOpacity (stageAlpha);
            g.drawImage (lineImg, juce::Rectangle<float> (srcFloorX - drawW * 0.5f, topY - finalH + 1.0f, drawW, finalH),
                         juce::RectanglePlacement::stretchToFit);
            g.setOpacity (1.0f);
        }
        else
        {
            drawAmpFallback (g, srcFloorX, topY + 1.0f, 7, monitorIdx, mainStereo, roomScale * 0.58f, stageAlpha);
        }
    }
    else if (sourceIdx == 8) // FRFR Cab
    {
        const float deckY   = area.getY() + area.getHeight() * 0.616f;
        const bool isBass15 = (monitorIdx == 1);
        const auto& frfrImg = isBass15
            ? (assets->getFrfrBassImage().isValid() ? assets->getFrfrBassImage() : assets->getFrfrGuitarImage())
            : (assets->getFrfrGuitarImage().isValid() ? assets->getFrfrGuitarImage() : assets->getFrfrBassImage());
        if (frfrImg.isValid())
        {
            const float drawH  = area.getHeight() * (isBass15 ? 0.195f : 0.165f) * roomScale;
            const float aspect = static_cast<float> (frfrImg.getWidth()) / std::max (1.0f, static_cast<float> (frfrImg.getHeight()));
            const float drawW  = drawH * aspect;

            auto drawOneFrfr = [&] (float cxPos, float dw, float dh)
            {
                g.setColour (juce::Colours::black.withAlpha (0.44f * stageAlpha));
                g.fillEllipse (cxPos - dw * 0.52f, deckY - 3.6f, dw * 1.04f, 6.2f);
                g.setOpacity (stageAlpha);
                g.drawImage (frfrImg, juce::Rectangle<float> (cxPos - dw * 0.5f, deckY - dh, dw, dh),
                             juce::RectanglePlacement::stretchToFit);
                g.setOpacity (1.0f);
            };

            if (mainStereo)
            {
                const float gapX = drawW * 0.64f;
                drawOneFrfr (srcFloorX - gapX, drawW * 0.90f, drawH * 0.90f);
                drawOneFrfr (srcFloorX + gapX, drawW * 0.90f, drawH * 0.90f);
            }
            else
            {
                drawOneFrfr (srcFloorX, drawW, drawH);
            }
        }
        else
        {
            drawAmpFallback (g, srcFloorX, deckY, 8, monitorIdx, mainStereo, roomScale * 0.85f, stageAlpha);
        }
    }
    else if (sourceIdx == 9) // Translation / Lo-Fi (7 sistemas: Car en piso; resto sobre mesita nogal; Boombox compacto!)
    {
        const auto tIdx = static_cast<size_t> (transIdx);
        const auto& trImg = assets->getTranslationImage (transIdx);

        static constexpr std::array<bool, 7>  usesTable    { true,   false,  true,   true,   true,   true,   true   };
        static constexpr std::array<float, 7> objHeightRat { 0.132f, 0.265f, 0.122f, 0.114f, 0.092f, 0.135f, 0.134f };
        static constexpr std::array<float, 7> tableHeightR { 0.090f, 0.000f, 0.104f, 0.104f, 0.104f, 0.104f, 0.104f };
        static constexpr std::array<float, 7> tblWidthMul  { 1.08f,  1.00f,  1.45f,  1.50f,  1.44f,  1.16f,  1.42f  };
        static constexpr std::array<float, 7> tblExtraRat  { 0.012f, 0.000f, 0.024f, 0.024f, 0.018f, 0.018f, 0.024f };
        static constexpr std::array<float, 7> fallbackAsp  { 2.689f, 1.893f, 0.475f, 0.436f, 1.689f, 1.219f, 0.464f };

        const float aspect = trImg.isValid()
            ? (static_cast<float> (trImg.getWidth()) / std::max (1.0f, static_cast<float> (trImg.getHeight())))
            : fallbackAsp[tIdx];

        float drawH = area.getHeight() * objHeightRat[tIdx];
        float drawW = drawH * aspect;
        const float maxObjW = area.getWidth() * 0.34f;
        if (drawW > maxObjW)
        {
            drawW = maxObjW;
            drawH = drawW / std::max (0.1f, aspect);
        }

        float supportY = tableFloorY;
        if (usesTable[tIdx])
        {
            const float legH = area.getHeight() * tableHeightR[tIdx];
            const float tblFrontW = std::clamp (drawW * tblWidthMul[tIdx] + area.getWidth() * tblExtraRat[tIdx],
                                                area.getWidth() * 0.072f,
                                                area.getWidth() * 0.355f);
            drawWalnutStudioTable (g, srcFloorX, tableFloorY, tblFrontW, legH, area.getHeight(), stageAlpha);
            supportY = tableFloorY - legH + 1.5f;

            g.setColour (juce::Colours::black.withAlpha (0.42f * stageAlpha));
            const float csW = std::clamp (drawW * 0.88f, 14.0f, tblFrontW * 0.84f);
            g.fillEllipse (srcFloorX - csW * 0.5f, supportY - 2.6f, csW, 4.8f);
        }
        else
        {
            const float shW = std::clamp (drawW * 0.94f, 44.0f, area.getWidth() * 0.36f);
            const float shH = std::clamp (shW * 0.095f, 5.0f, 12.0f);
            g.setColour (juce::Colours::black.withAlpha (0.42f * stageAlpha));
            g.fillEllipse (srcFloorX - shW * 0.5f, supportY - shH * 0.45f, shW, shH);
        }

        if (trImg.isValid())
        {
            g.setOpacity (stageAlpha);
            g.drawImage (trImg, juce::Rectangle<float> (srcFloorX - drawW * 0.5f, supportY - drawH, drawW, drawH),
                         juce::RectanglePlacement::stretchToFit);
            g.setOpacity (1.0f);
        }
        else
        {
            g.setColour (juce::Colour (0xff1c222b).withAlpha (stageAlpha));
            g.fillRoundedRectangle (srcFloorX - drawW * 0.5f, supportY - drawH, drawW, drawH, 4.0f);
            g.setColour (juce::Colour (0xff56b8f5).withAlpha (0.85f * stageAlpha));
            g.drawRoundedRectangle (srcFloorX - drawW * 0.5f, supportY - drawH, drawW, drawH, 4.0f, 1.2f);
        }
    }

    static const std::array<juce::String, 10> srcLabels {
        "SOURCE: VOCALS", "SOURCE: DRUMS", "GUITAR / PIANO / SYNTH", "HI-FI MONITORS",
        "GUITAR CAB (MONO)", "GUITAR CAB (STEREO)", "BASS AMP (LOW END)",
        "LINE / DIRECT", "FRFR CAB", "TRANSLATION / LO-FI"
    };
    juce::String srcLbl = srcLabels[static_cast<size_t> (sourceIdx)];
    if (sourceIdx == 3)
    {
        static const std::array<juce::String, 3> monNames {
            "MONITORS: HI-FI REF", "MONITORS: NS-10", "MONITORS: AUDIOPHILE"
        };
        srcLbl = monNames[static_cast<size_t> (monitorIdx)];
    }
    else if (sourceIdx == 7)
        srcLbl = mainStereo ? "LINE / DIRECT (ST)" : "LINE / DIRECT (MONO)";
    else if (sourceIdx == 8)
    {
        static const std::array<juce::String, 3> frfrNames {
            "FRFR: GUITAR 12\"", "FRFR: BASS 15\"", "FRFR: STUDIO FLAT"
        };
        srcLbl = frfrNames[static_cast<size_t> (monitorIdx)];
    }
    else if (sourceIdx == 9)
    {
        static const std::array<juce::String, 7> trNames {
            "VINYL 33 RPM (ST)", "CAR CABIN (SUV)", "EARBUDS (IN-EAR)",
            "SMARTPHONE (ST)", "BOOMBOX (BT)", "VINTAGE RADIO AM", "MEGAPHONE HORN"
        };
        if (transIdx == 0)      srcLbl = mainStereo ? "VINYL 33 RPM (ST)" : "VINYL 45 RPM (MONO)";
        else if (transIdx == 3) srcLbl = mainStereo ? "SMARTPHONE (ST)"   : "SMARTPHONE (MONO)";
        else if (transIdx == 4) srcLbl = mainStereo ? "BOOMBOX BT (ST)"   : "BOOMBOX BT (MONO)";
        else                    srcLbl = trNames[static_cast<size_t> (transIdx)];
    }

    if (linkFarMics && roomIsOn)
    {
        if (loadP (pMicGain[2]) > 0.005f && loadP (pMicGain[3]) > 0.005f)
        {
            const auto p3 = getStandBasePos (2, area);
            const auto p4 = getStandBasePos (3, area);
            const juce::Colour farCol = (farMode == 2) ? juce::Colour (0xffce84ff)
                                      : ((farMode == 3) ? juce::Colour (0xfff5b642)
                                      : (farShiftMode ? juce::Colour (0xff4cd4ff) : juce::Colour (0xffa8dadc)));
            g.setColour (farCol.withAlpha (0.65f));
            float dash[2] = { 4.0f, 4.0f };
            g.drawDashedLine (juce::Line<float> (p3, p4), dash, 2, 1.3f);
        }
    }

    std::array<int, 4> order { 0, 1, 2, 3 };
    std::sort (order.begin(), order.end(), [this] (int a, int b)
    {
        return loadP (pMicY[static_cast<size_t> (a)]) < loadP (pMicY[static_cast<size_t> (b)]);
    });

    const juce::String s3Name = (farMode == 0) ? "FAR L"
                              : ((farMode == 1) ? "SHF L"
                              : ((farMode == 2) ? "FMT +" : "FMT -"));
    const juce::String s4Name = (farMode == 0) ? "FAR R"
                              : ((farMode == 1) ? "SHF R"
                              : ((farMode == 2) ? "FMT -" : "FMT +"));
    const juce::Colour farAccent = (farMode == 2) ? juce::Colour (0xffce84ff)
                                 : ((farMode == 3) ? juce::Colour (0xfff5b642) : juce::Colour (0xff4cd4ff));

    const std::array<juce::String, 4> standNames {
        "CLOSE",
        mic2DimMode ? "DIM D" : "ROOM PAIR",
        s3Name,
        s4Name
    };
    const std::array<juce::Colour, 4> cols {
        juce::Colour (0xff56b8f5),
        mic2DimMode ? juce::Colour (0xff5ce6b8) : juce::Colour (0xffd4b483),
        farShiftMode ? farAccent : juce::Colour (0xffa8dadc),
        farShiftMode ? farAccent : juce::Colour (0xfff0f5fa)
    };

    std::uint8_t effectiveMask = processor.getSoloMask();
    if (modeIdx == 0) effectiveMask &= static_cast<std::uint8_t> (~0x01u);
    const bool anySolo = (effectiveMask != 0);

    std::array<juce::Rectangle<float>, 4> placedTagRects {};
    int placedTagCount = 0;

    for (int idx : order)
    {
        const auto uIdx  = static_cast<size_t> (idx);
        const float gain = loadP (pMicGain[uIdx]);
        const bool mutedBySolo   = anySolo && (((effectiveMask >> idx) & 0x01u) == 0);
        const bool mutedByReverb = (modeIdx == 0 && idx == 0);

        if (gain <= 0.005f || mutedBySolo || mutedByReverb)
            continue;

        const auto base   = getStandBasePos (idx, area);
        const float sc    = getStandScale (idx);
        const float vh    = getStandVisualHeight (idx, sc);
        const float mx    = loadP (pMicX[uIdx]);
        const float my    = loadP (pMicY[uIdx]);
        const float distM = ModernAcousticEngine::computeStandDistanceMeters (roomIdx, mx, my);
        const float alpha = stageAlpha;
        const auto col    = cols[uIdx];
        const bool active = (idx == selectedStand || idx == hoveredStand) && roomIsOn;

        const float haloRx = (active ? 24.0f : 18.0f) * sc;
        const float haloRy = (active ? 8.0f  : 5.8f)  * sc;

        g.setColour (juce::Colours::black.withAlpha (0.52f * alpha));
        g.fillEllipse (base.x - 16.0f * sc, base.y - 4.0f * sc, 32.0f * sc, 9.0f * sc);

        g.setColour (col.withAlpha ((active ? 0.32f : 0.14f) * alpha));
        g.fillEllipse (base.x - haloRx, base.y - haloRy, haloRx * 2.0f, haloRy * 2.0f);
        g.setColour (col.withAlpha ((active ? 0.95f : 0.60f) * alpha));
        g.drawEllipse (base.x - haloRx, base.y - haloRy, haloRx * 2.0f, haloRy * 2.0f, active ? 1.8f : 1.1f);

        juce::Image mImg;
        float widthStretch = 1.0f;
        if (idx == 0)
        {
            mImg = mainStereo ? (assets->micImgs[1].isValid() ? assets->micImgs[1] : assets->micImgs[0])
                              : assets->micImgs[0];
        }
        else if (idx == 1)
        {
            mImg = assets->micImgs[2].isValid() ? assets->micImgs[2] : assets->micImgs[1];
            widthStretch = juce::jmap (pairW, 0.0f, 1.5f, 0.80f, 1.24f);
        }
        else if (idx == 2)
        {
            mImg = assets->farMicImgs[0].isValid() ? assets->farMicImgs[0] : assets->micImgs[0];
        }
        else
        {
            mImg = assets->farMicImgs[1].isValid() ? assets->farMicImgs[1] : assets->micImgs[0];
        }

        if (mImg.isValid())
        {
            const float aspect = static_cast<float> (mImg.getWidth()) / std::max (1.0f, static_cast<float> (mImg.getHeight()));
            const float drawW  = vh * aspect * widthStretch;
            const float baseYOffset = 4.0f * sc;
            juce::Rectangle<float> dest (base.x - drawW * 0.5f, base.y - vh + baseYOffset, drawW, vh);

            g.setOpacity (alpha);
            g.drawImage (mImg, dest, juce::RectanglePlacement::stretchToFit);
            g.setOpacity (1.0f);
        }

        juce::String tag = juce::String (idx + 1) + ":" + standNames[uIdx];
        if (idx == 0)
        {
            if (mainStereo) tag += " XY";
            tag += " " + juce::String (distM, 1) + "m";
        }
        else if (idx == 1)
        {
            if (mic2DimMode)
                tag += " " + juce::String (static_cast<int> (std::round (my * 100.0f))) + "%";
            else
                tag += " " + juce::String (distM, 1) + "m";
        }
        else
        {
            if (farShiftMode)
            {
                const float cents = juce::jmap (std::clamp (std::abs (mx), 0.0f, 1.0f), 0.0f, 1.0f, 3.0f, 11.5f);
                const float minMs = phaseOk ? 6.0f : 4.0f;
                const float maxMs = phaseOk ? 18.0f : 24.0f;
                const float msVal = juce::jmap (my, 0.0f, 1.0f, minMs, maxMs);
                const bool invSign = (farMode == 3);
                const bool isPlus  = (idx == 2) ? (! invSign) : invSign;
                tag += (isPlus ? " +" : " -")
                     + juce::String (static_cast<int> (std::round (cents))) + "c "
                     + juce::String (static_cast<int> (std::round (msVal))) + "ms";
            }
            else
            {
                tag += " " + juce::String (distM, 1) + "m";
            }
        }

        auto tagRect = getStandTagRect (idx, area);
        const float nudgeStep = (idx <= 1) ? 16.5f : -16.5f;
        for (int attempt = 0; attempt < 3; ++attempt)
        {
            bool hit = false;
            for (int p = 0; p < placedTagCount; ++p)
            {
                if (tagRect.expanded (2.0f, 1.0f).intersects (placedTagRects[static_cast<size_t> (p)]))
                {
                    hit = true;
                    break;
                }
            }
            if (! hit) break;

            const float nextY = tagRect.getY() + nudgeStep;
            if (nextY >= area.getY() + 25.0f && nextY + tagRect.getHeight() <= area.getBottom() - 6.0f)
                tagRect.setY (nextY);
            else
                tagRect.setY (std::clamp (tagRect.getY() - nudgeStep, area.getY() + 25.0f, area.getBottom() - tagRect.getHeight() - 6.0f));
        }
        if (placedTagCount < 4)
            placedTagRects[static_cast<size_t> (placedTagCount++)] = tagRect;

        g.setColour (juce::Colour (0xff0e131b).withAlpha ((active ? 0.92f : 0.84f) * stageAlpha));
        g.fillRoundedRectangle (tagRect, 3.0f);
        g.setColour (col.withAlpha (active ? 1.0f : 0.72f * alpha));
        g.drawRoundedRectangle (tagRect, 3.0f, active ? 1.35f : 0.80f);
        g.setFont (juce::Font (juce::FontOptions (8.0f).withStyle ("Bold")));
        g.drawText (tag, tagRect.toNearestInt(), juce::Justification::centred);
    }

    // Etiqueta SOURCE limpia en esquina inferior izquierda (despeja los ventanales!)
    {
        const juce::Rectangle<float> srcHud (area.getX() + 8.0f, area.getBottom() - 28.0f, 162.0f, 21.0f);
        g.setColour (juce::Colour (0xff0e131b).withAlpha (0.88f * stageAlpha));
        g.fillRoundedRectangle (srcHud, 4.0f);
        g.setColour (juce::Colour (0xff48aef7).withAlpha (0.82f * stageAlpha));
        g.drawRoundedRectangle (srcHud, 4.0f, 1.0f);
        g.setColour (juce::Colour (0xffeef6ff).withAlpha (0.96f * stageAlpha));
        g.setFont (juce::Font (juce::FontOptions (8.4f).withStyle ("Bold")));
        g.drawText (srcLbl, srcHud.toNearestInt(), juce::Justification::centred);
    }

    if (roomIsOn)
    {
        const int hudStand = (modeIdx == 0 && selectedStand == 0) ? 1 : selectedStand;
        const auto uHud = static_cast<size_t> (hudStand);
        const float selX = loadP (pMicX[uHud]);
        const float selY = loadP (pMicY[uHud]);
        const float selDist = ModernAcousticEngine::computeStandDistanceMeters (roomIdx, selX, selY);

        juce::String infoLine;
        if (hudStand == 1 && mic2DimMode)
        {
            const int dPct = static_cast<int> (std::round (selY * 100.0f));
            const int wPct = static_cast<int> (std::round (std::abs (selX) * 100.0f));
            infoLine = "DIM D v2 (NO ROOM) | D:" + juce::String (dPct) + "% W:" + juce::String (wPct) + "%";
        }
        else if ((hudStand == 2 || hudStand == 3) && farShiftMode)
        {
            const float cents = juce::jmap (std::clamp (std::abs (selX), 0.0f, 1.0f), 0.0f, 1.0f, 3.0f, 11.5f);
            const float minMs = phaseOk ? 6.0f : 4.0f;
            const float maxMs = phaseOk ? 18.0f : 24.0f;
            const float msVal = juce::jmap (selY, 0.0f, 1.0f, minMs, maxMs);
            const bool invSign = (farMode == 3);
            const bool isPlus  = (hudStand == 2) ? (! invSign) : invSign;
            infoLine = (selY < 0.45f ? "TIGHT " : "LUSH ")
                     + juce::String (static_cast<int> (std::round (msVal))) + "ms | "
                     + (isPlus ? "+" : "-") + juce::String (cents, 1) + "c";
            if (farMode >= 2)
                infoLine += isPlus ? " | FMT+" : " | FMT-";
        }
        else
        {
            juce::String panStr = "CENTER";
            const int panPct = std::clamp (static_cast<int> (std::round (std::abs (selX) * 100.0f)), 0, 100);
            if (selX < -0.02f && panPct > 0) panStr = juce::String (panPct) + "% L";
            else if (selX > 0.02f && panPct > 0) panStr = juce::String (panPct) + "% R";
            infoLine = "DIST: " + juce::String (selDist, 1) + "m  |  PAN: " + panStr;
        }

        juce::Rectangle<float> hud (area.getRight() - 210.0f, area.getBottom() - 42.0f, 202.0f, 35.0f);
        g.setColour (juce::Colour (0xff0e131b).withAlpha (0.88f));
        g.fillRoundedRectangle (hud, 4.0f);
        g.setColour (cols[uHud].withAlpha (0.85f));
        g.drawRoundedRectangle (hud, 4.0f, 1.0f);

        g.setFont (juce::Font (juce::FontOptions (8.4f).withStyle ("Bold")));
        g.drawText ("SELECTED: " + juce::String (hudStand + 1) + ":" + standNames[uHud],
                    hud.reduced (7.0f, 3.0f).removeFromTop (14.0f), juce::Justification::centredLeft);
        g.setColour (juce::Colour (0xffdce8f4));
        g.drawText (infoLine, hud.reduced (7.0f, 3.0f).removeFromBottom (14.0f), juce::Justification::centredLeft);
    }

    g.restoreState();

    g.setColour ((roomIsOn && wallsLive) ? juce::Colour (0xff48aef7) : juce::Colour (0xff4e5c6e));
    g.drawRoundedRectangle (area, 6.0f, (roomIsOn && wallsLive) ? 2.0f : 1.4f);

    auto topBar = area.reduced (8.0f).removeFromTop (16.0f);
    g.setColour (juce::Colour (0xff0e131b).withAlpha (0.86f));
    g.fillRoundedRectangle (topBar.expanded (4.0f, 2.0f), 3.0f);

    g.setColour (juce::Colour (0xff90d8ff).withAlpha (roomIsOn ? 1.0f : 0.55f));
    g.setFont (juce::Font (juce::FontOptions (9.6f).withStyle ("Bold")));
    juce::String roomTitle = (roomIdx == 0 ? "METRO / GLASS (HI-FI 28m)" : "MODERN DRY BOOTH (9.5m)");
    roomTitle += (wallsLive ? "  |  BRIGHT / OPEN" : "  |  TIGHT / CONTROLLED");
    if (modeIdx == 0) roomTitle += "  |  100% WET";
    g.drawText (roomTitle, topBar, juce::Justification::centredLeft);

    if (! roomIsOn)
    {
        g.setColour (juce::Colour (0xff94a3b8));
        g.drawText ("STAGE BYPASSED", topBar, juce::Justification::centredRight);
    }
    else
    {
        g.setColour (phaseOk ? juce::Colour (0xff7ee08c) : juce::Colour (0xfff2a65a));
        g.drawText (phaseOk ? "[OK] PHASE LOCKED" : "[!] FREE DELAY", topBar, juce::Justification::centredRight);
    }

}

void Modern4MicStagePad::rebuildStageStaticCache (int w, int h)
{
    const int cw = std::max (1, w);
    const int ch = std::max (1, h);
    constexpr int retinaScale = 2;

    if (! stageStaticCache.isValid() || stageStaticW != cw || stageStaticH != ch)
        stageStaticCache = juce::Image (juce::Image::RGB, cw * retinaScale, ch * retinaScale, false);

    juce::Graphics g (stageStaticCache);
    g.addTransform (juce::AffineTransform::scale (static_cast<float> (retinaScale)));
    renderStageScene (g, cw, ch);

    stageStaticW = cw;
    stageStaticH = ch;
    stageStaticDirty = false;
}

void Modern4MicStagePad::paint (juce::Graphics& g)
{
    const int w = getWidth();
    const int h = getHeight();
    if (w <= 0 || h <= 0) return;

    if (isDragging)
    {
        renderStageScene (g, w, h);
    }
    else
    {
        if (stageStaticDirty || ! stageStaticCache.isValid() || stageStaticW != w || stageStaticH != h)
            rebuildStageStaticCache (w, h);
        g.drawImage (stageStaticCache, getLocalBounds().toFloat(), juce::RectanglePlacement::stretchToFit);
    }

    if (showTipsOverlay)
    {
        auto area = getLocalBounds().toFloat().reduced (2.0f);
        const int sourceIdx = std::clamp (static_cast<int> (loadP (pSource)), 0, 9);
        drawTipsOverlay (g, area, sourceIdx);
    }
}

void Modern4MicStagePad::mouseMove (const juce::MouseEvent& e)
{
    auto area = getLocalBounds().toFloat().reduced (2.0f);
    float dist = 0.0f;
    const int nearest = findTargetStand (e.position, area, dist, true);
    const int newHover = (dist < 40.0f) ? nearest : -1;

    if (newHover != hoveredStand)
    {
        hoveredStand = newHover;
        stageStaticDirty = true;
        setMouseCursor (hoveredStand >= 0 ? juce::MouseCursor::PointingHandCursor : juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void Modern4MicStagePad::mouseExit (const juce::MouseEvent&)
{
    if (hoveredStand != -1) { hoveredStand = -1; stageStaticDirty = true; repaint(); }
    if (! isDragging) setMouseCursor (juce::MouseCursor::NormalCursor);
}

void Modern4MicStagePad::mouseDown (const juce::MouseEvent& e)
{
    auto area = getLocalBounds().toFloat().reduced (2.0f);
    float dist = 0.0f;
    const int target = findTargetStand (e.position, area, dist, true);
    if (dist >= 1e8f) return;

    setSelectedStand (target);
    isDragging = true;
    beginDragGesture (selectedStand);
    setMouseCursor (juce::MouseCursor::DraggingHandCursor);

    const auto currentBase = getStandBasePos (selectedStand, area);
    dragStartBase = currentBase;
    dragAxisLock = 0;

    if (dist < 48.0f)
        dragOffset = currentBase - e.position;
    else
    {
        dragOffset = { 0.0f, 0.0f };
        dragStartBase = e.position;
        updateStandFromBasePoint (selectedStand, e.position, area);
    }
    repaint();
}

void Modern4MicStagePad::mouseDoubleClick (const juce::MouseEvent& e)
{
    auto area = getLocalBounds().toFloat().reduced (2.0f);
    float dist = 0.0f;
    const int nearest = findTargetStand (e.position, area, dist, true);
    if (dist < 48.0f)
    {
        setSelectedStand (nearest);
        centerStand (nearest);
    }
}

void Modern4MicStagePad::mouseDrag (const juce::MouseEvent& e)
{
    if (! isDragging) return;
    auto area = getLocalBounds().toFloat().reduced (2.0f);
    auto targetBase = e.position + dragOffset;

    if (e.mods.isShiftDown())
    {
        const float dx = std::abs (targetBase.x - dragStartBase.x);
        const float dy = std::abs (targetBase.y - dragStartBase.y);
        if (dragAxisLock == 0 && (dx > 4.0f || dy > 4.0f))
            dragAxisLock = (dx >= dy) ? 1 : 2;
        if (dragAxisLock == 1)      targetBase.y = dragStartBase.y;
        else if (dragAxisLock == 2) targetBase.x = dragStartBase.x;
    }
    else
    {
        dragAxisLock = 0;
    }

    updateStandFromBasePoint (selectedStand, targetBase, area);
}

void Modern4MicStagePad::mouseUp (const juce::MouseEvent& e)
{
    isDragging = false;
    dragAxisLock = 0;
    endDragGesture();
    lastSnapshot = captureSnapshot();
    snapshotInitialized = true;
    stageStaticDirty = true;
    repaint();
    mouseMove (e);
}

void Modern4MicStagePad::updateStandFromBasePoint (int idx, juce::Point<float> targetBase, juce::Rectangle<float> area)
{
    const int roomIdx = std::clamp (static_cast<int> (loadP (pRoom)), 0, 1);
    const auto geom = getModernRoomGeometry (roomIdx);

    const float yTop = area.getY() + area.getHeight() * geom.yTopRatio;
    const float yBot = area.getY() + area.getHeight() * geom.yBotRatio;

    const float normY = juce::jlimit (0.0f, 1.0f, (targetBase.y - yTop) / std::max (1.0f, yBot - yTop));
    const float halfW = juce::jmap (normY, 0.0f, 1.0f, area.getWidth() * geom.backHalfW, area.getWidth() * geom.frontHalfW);
    float normX = juce::jlimit (0.0f, 1.0f, 0.5f + 0.5f * ((targetBase.x - area.getCentreX()) / std::max (1.0f, halfW)));

    if (snapToCenter && std::abs (normX - 0.5f) < 0.032f)
        normX = 0.5f;

    const juce::String pfx = "mic" + juce::String (idx + 1);
    if (auto* pX = apvts.getParameter (pfx + "X")) pX->setValueNotifyingHost (normX);
    if (auto* pY = apvts.getParameter (pfx + "Y")) pY->setValueNotifyingHost (normY);

    if (linkFarMics && (idx == 2 || idx == 3))
    {
        const int partner = (idx == 2) ? 3 : 2;
        const juce::String partnerPfx = "mic" + juce::String (partner + 1);
        if (auto* ppX = apvts.getParameter (partnerPfx + "X")) ppX->setValueNotifyingHost (1.0f - normX);
        if (auto* ppY = apvts.getParameter (partnerPfx + "Y")) ppY->setValueNotifyingHost (normY);
    }

    lastSnapshot = captureSnapshot();
    snapshotInitialized = true;
    if (! isDragging)
        stageStaticDirty = true;
    repaint();
}

//==============================================================================
// ShangriLabModernEditor (v2.3.0 — Paridad Total con Studios & Live!)
//==============================================================================
ShangriLabModernEditor::ShangriLabModernEditor (ShangriLabModernProcessor& p)
    : AudioProcessorEditor (&p), audioProcessor (p), vuMeter (p), roomPad (p),
      morphBar (p), pulseScope (p),
      eqHpfKnob      (p.apvts),
      eqLowDualKnob  (p.apvts, "LOW",  "Hz", "eqLow",  "eqLowFreq",  { "40", "60", "110", "180", "250" }),
      eqMidDualKnob  (p.apvts, "MID",  "Hz", "eqMid",  "eqMidFreq",  { "350", "700", "1.6k", "3.2k", "4.8k" }),
      eqHighDualKnob (p.apvts, "HIGH", "Hz", "eqHigh", "eqHighFreq", { "6k", "10k", "12k", "16k", "20k" })
{
    setOpaque (true);
    setLookAndFeel (&modernLAF);

    canvasRoot.onPaint = [this] (juce::Graphics& g)
    {
        const int logH = (viewMode == ModernViewMode::Rack) ? 470 : 790;
        const auto& bgImg = assets->getOrCreateEditorBg (1260, logH, viewMode);
        g.drawImage (bgImg, juce::Rectangle<float> (0.0f, 0.0f, 1260.0f, static_cast<float> (logH)), juce::RectanglePlacement::stretchToFit);
    };
    canvasRoot.setBounds (0, 0, 1260, 790);
    addAndMakeVisible (canvasRoot);

    pMode         = audioProcessor.apvts.getRawParameterValue ("mode");
    pSource       = audioProcessor.apvts.getRawParameterValue ("source");
    pRoom         = audioProcessor.apvts.getRawParameterValue ("room");
    pRoomOn       = audioProcessor.apvts.getRawParameterValue ("roomOn");
    pChamberType  = audioProcessor.apvts.getRawParameterValue ("chamberType");
    pDelaySync    = audioProcessor.apvts.getRawParameterValue ("delaySync");
    pMic2DimMode  = audioProcessor.apvts.getRawParameterValue ("mic2DimMode");
    pFarShiftMode = audioProcessor.apvts.getRawParameterValue ("farShiftMode");
    pMorphGlide   = audioProcessor.apvts.getRawParameterValue ("morphGlide");
    pEqAir        = audioProcessor.apvts.getRawParameterValue ("eqAir");
    pEqWeight     = audioProcessor.apvts.getRawParameterValue ("eqWeight");

    pEqSlotOn[0]   = audioProcessor.apvts.getRawParameterValue ("eqOn");
    pEqSlotType[0] = audioProcessor.apvts.getRawParameterValue ("eqType");
    for (int m = 2; m <= 4; ++m)
    {
        const auto sIdx = static_cast<size_t> (m - 1);
        const juce::String pfx = "eqMic" + juce::String (m);
        pEqSlotOn[sIdx]   = audioProcessor.apvts.getRawParameterValue (pfx + "On");
        pEqSlotType[sIdx] = audioProcessor.apvts.getRawParameterValue (pfx + "Type");
    }

    canvasRoot.addAndMakeVisible (vuMeter);
    canvasRoot.addAndMakeVisible (roomPad);

    roomPad.onSelectedStandChanged = [this] (int selIdx) { updateSelectedStandButtonsUI (selIdx); };

    presetLbl.setText ("PRESET", juce::dontSendNotification);
    presetLbl.setColour (juce::Label::textColourId, juce::Colour (0xff78c8ff));
    presetLbl.setFont (juce::Font (juce::FontOptions (9.4f).withStyle ("Bold")));
    canvasRoot.addAndMakeVisible (presetLbl);

    prevPresetBtn.onClick = [this] { stepPreset (-1); };
    nextPresetBtn.onClick = [this] { stepPreset (1); };
    presetMenuBtn.onClick = [this] { showPresetPackMenu(); };
    canvasRoot.addAndMakeVisible (prevPresetBtn);
    canvasRoot.addAndMakeVisible (presetBox);
    canvasRoot.addAndMakeVisible (nextPresetBtn);
    canvasRoot.addAndMakeVisible (presetMenuBtn);

    presetBox.onChange = [this]
    {
        const int id = presetBox.getSelectedId();
        if (id > 0)
            selectPresetByMenuId (id);
    };

    const juce::String savedPresetPath = audioProcessor.apvts.state.getProperty ("currentPresetPath").toString();
    const int savedPresetIdx = static_cast<int> (audioProcessor.apvts.state.getProperty ("currentPreset", 0));
    rebuildPresetMenu (savedPresetPath, savedPresetIdx);

    abABtn.setClickingTogglesState (false);
    abBBtn.setClickingTogglesState (false);
    abBBtn.getProperties().set ("amberAbBtn", true);
    abABtn.onClick    = [this] { audioProcessor.selectAbSlot (0); updateAbButtonsUI(); };
    abBBtn.onClick    = [this] { audioProcessor.selectAbSlot (1); updateAbButtonsUI(); };
    abCopyBtn.onClick = [this] { audioProcessor.copyActiveAbToOther(); updateAbButtonsUI(); };
    canvasRoot.addAndMakeVisible (abABtn);
    canvasRoot.addAndMakeVisible (morphBar);
    canvasRoot.addAndMakeVisible (abBBtn);
    canvasRoot.addAndMakeVisible (abCopyBtn);

    morphGlideBtn.getProperties().set ("amberLedBtn", true);
    morphGlideBtn.setTooltip ("Morph Glide Time when switching A <-> B (INST / 0.3s / 1 BAR / 2 BAR synced to BPM)");
    morphGlideBtn.onClick = [this]
    {
        if (auto* pg = audioProcessor.apvts.getParameter ("morphGlide"))
        {
            const int cur  = pMorphGlide != nullptr ? static_cast<int> (std::round (pMorphGlide->load (std::memory_order_relaxed))) : 2;
            const int next = (cur + 1) % 4;
            pg->beginChangeGesture();
            pg->setValueNotifyingHost (pg->convertTo0to1 (static_cast<float> (next)));
            pg->endChangeGesture();
            updateMorphGlideButtonText (next);
        }
    };
    canvasRoot.addAndMakeVisible (morphGlideBtn);

    undoBtn.onClick = [this] { audioProcessor.performUndo(); updateUndoRedoButtonsUI(); };
    redoBtn.onClick = [this] { audioProcessor.performRedo(); updateUndoRedoButtonsUI(); };
    canvasRoot.addAndMakeVisible (undoBtn);
    canvasRoot.addAndMakeVisible (redoBtn);

    const bool savedMono = static_cast<bool> (audioProcessor.apvts.state.getProperty ("monoCheck", false));
    monoCheckBtn.setToggleState (savedMono, juce::dontSendNotification);
    audioProcessor.setMonoCheck (savedMono);
    monoCheckBtn.onClick = [this]
    {
        const bool m = monoCheckBtn.getToggleState();
        audioProcessor.setMonoCheck (m);
        audioProcessor.apvts.state.setProperty ("monoCheck", m, nullptr);
    };
    canvasRoot.addAndMakeVisible (monoCheckBtn);

    const bool savedIoLock = static_cast<bool> (audioProcessor.apvts.state.getProperty ("ioLock", false));
    ioLockBtn.setToggleState (savedIoLock, juce::dontSendNotification);
    ioLockBtn.onClick = [this]
    {
        audioProcessor.apvts.state.setProperty ("ioLock", ioLockBtn.getToggleState(), nullptr);
    };
    canvasRoot.addAndMakeVisible (ioLockBtn);

    const bool savedSnap = static_cast<bool> (audioProcessor.apvts.state.getProperty ("snapCenter", true));
    snapCenterBtn.setToggleState (savedSnap, juce::dontSendNotification);
    roomPad.setSnapToCenter (savedSnap);
    snapCenterBtn.onClick = [this]
    {
        const bool st = snapCenterBtn.getToggleState();
        roomPad.setSnapToCenter (st);
        audioProcessor.apvts.state.setProperty ("snapCenter", st, nullptr);
    };
    canvasRoot.addAndMakeVisible (snapCenterBtn);

    const bool savedLink = static_cast<bool> (audioProcessor.apvts.state.getProperty ("link34", true));
    link34Btn.setToggleState (savedLink, juce::dontSendNotification);
    roomPad.setLinkFarMics (savedLink);
    link34Btn.onClick = [this]
    {
        const bool st = link34Btn.getToggleState();
        roomPad.setLinkFarMics (st);
        audioProcessor.apvts.state.setProperty ("link34", st, nullptr);
        updateEqSlotHeaderUI();
    };
    canvasRoot.addAndMakeVisible (link34Btn);

    centerSelBtn.onClick = [this] { roomPad.centerStand (roomPad.getSelectedStand()); };
    canvasRoot.addAndMakeVisible (centerSelBtn);

    hqModeBtn.onClick = [this] { updateHqModeButtonText(); };
    canvasRoot.addAndMakeVisible (hqModeBtn);

    tipsBtn.setClickingTogglesState (true);
    tipsBtn.onClick = [this] { roomPad.setShowTipsOverlay (tipsBtn.getToggleState()); };
    canvasRoot.addAndMakeVisible (tipsBtn);

    for (auto* vb : { &viewRackBtn, &viewStudioBtn, &viewStageBtn })
    {
        vb->getProperties().set ("consoleKeycap", true);
        vb->setColour (juce::TextButton::textColourOffId, juce::Colour (0xffb8c9dc));
        vb->setColour (juce::TextButton::textColourOnId,  juce::Colour (0xffeef7ff));
    }
    viewRackBtn.onClick   = [this] { setViewMode (ModernViewMode::Rack); };
    viewStudioBtn.onClick = [this] { setViewMode (ModernViewMode::Studio); };
    viewStageBtn.onClick  = [this] { setViewMode (ModernViewMode::Stage); };
    canvasRoot.addAndMakeVisible (viewRackBtn);
    canvasRoot.addAndMakeVisible (viewStudioBtn);
    canvasRoot.addAndMakeVisible (viewStageBtn);

    rackStageBtn.onClick = [this]
    {
        if (auto* p = audioProcessor.apvts.getParameter ("roomOn"))
        {
            p->beginChangeGesture();
            p->setValueNotifyingHost (rackStageBtn.getToggleState() ? 1.0f : 0.0f);
            p->endChangeGesture();
        }
        updateRackStageStatusUI();
    };
    canvasRoot.addAndMakeVisible (rackStageBtn);

    auto setupSolo = [this] (juce::TextButton& b, int idx)
    {
        b.setClickingTogglesState (true);
        b.onClick = [this, idx]
        {
            std::uint8_t mask = audioProcessor.getSoloMask();
            if (link34Btn.getToggleState() && (idx == 2 || idx == 3))
            {
                const bool bothOn = ((mask & 0x0Cu) == 0x0Cu);
                if (bothOn) mask = static_cast<std::uint8_t> (mask & ~0x0Cu);
                else        mask = static_cast<std::uint8_t> (mask | 0x0Cu);
            }
            else
            {
                mask = static_cast<std::uint8_t> (mask ^ (1u << idx));
            }
            audioProcessor.setSoloMask (mask);
            updateSoloButtonsUI();
            roomPad.invalidateStage();
        };
        canvasRoot.addAndMakeVisible (b);
    };
    setupSolo (solo1Btn, 0);
    setupSolo (solo2Btn, 1);
    setupSolo (solo3Btn, 2);
    setupSolo (solo4Btn, 3);

    mic2DimBtn.setClickingTogglesState (true);
    mic2DimBtn.getProperties().set ("miniModeLed", true);
    mic2DimBtn.getProperties().set ("isDimLed", true);
    mic2DimBtn.setTooltip ("Mic 2 Mode: ON = Dimension D v2 (No Room) | OFF = Room Pair");
    canvasRoot.addAndMakeVisible (mic2DimBtn);

    farShiftBtn.setClickingTogglesState (false);
    farShiftBtn.getProperties().set ("miniModeLed", true);
    farShiftBtn.getProperties().set ("farModeState", 1);
    farShiftBtn.setTooltip ("Mics 3+4 Cycle: FAR (Room) -> M (MicroShift v3) -> F (Formant +L/-R) -> F<-> (Formant Invert -L/+R)");
    farShiftBtn.onClick = [this]
    {
        if (auto* pf = audioProcessor.apvts.getParameter ("farShiftMode"))
        {
            const int cur  = pFarShiftMode != nullptr ? static_cast<int> (std::round (pFarShiftMode->load (std::memory_order_relaxed))) : 1;
            const int next = (cur + 1) % 4;
            pf->beginChangeGesture();
            pf->setValueNotifyingHost (pf->convertTo0to1 (static_cast<float> (next)));
            pf->endChangeGesture();
            updateStandModeLabels (lastMic2DimState, next);
        }
    };
    canvasRoot.addAndMakeVisible (farShiftBtn);

    canvasRoot.addAndMakeVisible (phaseAlignBtn);
    canvasRoot.addAndMakeVisible (phaseInvBtn);
    canvasRoot.addAndMakeVisible (motionOnBtn);
    canvasRoot.addAndMakeVisible (roomDeMudBtn);
    canvasRoot.addAndMakeVisible (mainStereoBtn);
    canvasRoot.addAndMakeVisible (roomOnBtn);
    canvasRoot.addAndMakeVisible (delaySyncBtn);
    canvasRoot.addAndMakeVisible (chamberOnBtn);
    canvasRoot.addAndMakeVisible (pulseOnBtn);
    canvasRoot.addAndMakeVisible (pulseStageBtn);
    canvasRoot.addAndMakeVisible (pulseScope);
    canvasRoot.addAndMakeVisible (eqOnBtn);
    canvasRoot.addAndMakeVisible (compOnBtn);
    canvasRoot.addAndMakeVisible (compScLinkBtn);
    canvasRoot.addAndMakeVisible (compScFiltBtn);
    canvasRoot.addAndMakeVisible (parCompOnBtn);

    vuModeBtn.onClick = [this]
    {
        const bool next = ! vuMeter.isShowingGainReduction();
        vuMeter.setShowGainReduction (next);
        vuModeBtn.setButtonText (next ? "VU: GR" : "VU: OUT");
    };
    canvasRoot.addAndMakeVisible (vuModeBtn);

    loadIRBtn.onClick = [this] { openIRFileChooser(); };
    canvasRoot.addAndMakeVisible (loadIRBtn);

    lastIrName = audioProcessor.getLoadedIRName();
    irNameLbl.setText (lastIrName, juce::dontSendNotification);
    irNameLbl.setJustificationType (juce::Justification::centredLeft);
    irNameLbl.setColour (juce::Label::textColourId, juce::Colour (0xff232a34));
    irNameLbl.setFont (juce::Font (juce::FontOptions (9.4f).withStyle ("Bold")));
    canvasRoot.addAndMakeVisible (irNameLbl);

    setupCombo (modeBox,        { "Reverb", "Modern Stage" }, modeLbl, "MODE", false);
    setupCombo (chainBox,       { "EQ-Comp -> Stage / FX", "Comp-EQ -> Stage / FX", "Stage -> EQ-Comp -> FX", "Stage -> Comp-EQ -> FX", "Stage / FX -> Comp-EQ" }, chainLbl, "ROUTING", false);

    setupCombo (motionRouteBox, { "Pre-Stage", "Post-Stage", "Wet Only" }, motionRouteLbl, "ROUTING", true);
    setupCombo (motionModeBox,  { "Vocal Drift", "Wide Micro-Pan", "Orbit AM+FM" }, motionModeLbl, "MOTION MODE", true);
    setupCombo (sourceBox,      { "Vocals", "Drums", "Keys / Synth", "Monitors", "Guitar Mono", "Guitar Stereo", "Bass Amp", "Line / Direct", "FRFR Cab", "Translation" }, sourceLbl, "STAGE SOURCE", true);
    setupCombo (monitorBox,     { "Hi-Fi Ref", "NS-10", "Audiophile" }, monitorLbl, "MONITOR", true);
    setupCombo (roomBox,        { "Metro / Glass", "Dry Booth" }, roomLbl, "MODERN ROOM", true);
    setupCombo (wallsBox,       { "Tight / Controlled", "Bright / Open" }, wallsLbl, "ACOUSTICS", true);
    setupCombo (preampBox,      { "EP-1 Glue + Low Rec", "EP-1 Glue", "Modern Clean", "Sub-Harmonic Bass" }, preampLbl, "PREAMP & GLUE", true);
    setupCombo (chamberBox,     { "Digital Delay Sync", "Ping-Pong Clean", "Modern Plate", "Glass Hall", "Custom WAV IR", "Delay + Reverb" }, chamberLbl, "DELAY / CHAMBER", true);
    setupCombo (pulsePatternBox,{ "Pump 1/4 (Sidechain)", "Pulse 1/8 (Modern)", "Gate 1/16 (Chop)", "Reverse Swell 1/2" }, pulsePatternLbl, "PATTERN (BPM LOCK)", true);
    setupCombo (eqTypeBox,      { "Modern Surgical (Pro)", "Modern Mastering", "Pop Air EQ", "Neve 1073", "Pultec EQP-1A", "API 550A", "SSL 4000E" }, eqTypeLbl, "EQ MODEL", true);
    setupCombo (compBox,        { "OTT (3-Band Up/Down)", "Multipressor (3-Band)", "Modern VCA (SSL Bus)" }, compLbl, "COMP MODEL", true);
    setupCombo (parRouteBox,    { "All Bus", "Stage Mics", "Delay / Ch", "Close Mic" }, parRouteLbl, "PAR ROUTE", true);

    eqSlotMainBtn.onClick = [this] { setActiveEqSlot (0); };
    eqSlotMic2Btn.onClick = [this] { setActiveEqSlot (1); };
    eqSlotMic3Btn.onClick = [this] { setActiveEqSlot (2); };
    eqSlotMic4Btn.onClick = [this] { setActiveEqSlot (3); };
    canvasRoot.addAndMakeVisible (eqSlotMainBtn);
    canvasRoot.addAndMakeVisible (eqSlotMic2Btn);
    canvasRoot.addAndMakeVisible (eqSlotMic3Btn);
    canvasRoot.addAndMakeVisible (eqSlotMic4Btn);

    airTabBtn.onClick    = [this] { setActiveAirWeightTab (false); };
    weightTabBtn.onClick = [this] { setActiveAirWeightTab (true); };
    canvasRoot.addAndMakeVisible (airTabBtn);
    canvasRoot.addAndMakeVisible (weightTabBtn);
    canvasRoot.addAndMakeVisible (airWeightBadge);

    eqSlotInfoLbl.setJustificationType (juce::Justification::centredRight);
    eqSlotInfoLbl.setFont (juce::Font (juce::FontOptions (8.6f).withStyle ("Bold")));
    canvasRoot.addAndMakeVisible (eqSlotInfoLbl);

    eqOnBtn.onClick = [this]
    {
        if (! isSwitchingEqSlot && ! isApplyingPreset)
            mirrorEqParamIfLinked ("On", eqOnBtn.getToggleState() ? 1.0f : 0.0f);
    };
    eqTypeBox.onChange = [this]
    {
        const int mIdx = std::clamp (eqTypeBox.getSelectedItemIndex(), 0, 6);
        updateEqFreqLabelsForModel (mIdx);
        if (! isSwitchingEqSlot && ! isApplyingPreset)
            mirrorEqParamIfLinked ("Type", static_cast<float> (mIdx));
    };

    eqHpfKnob.onUserValueChanged = [this] (float hz)
    {
        if (! isSwitchingEqSlot && ! isApplyingPreset)
            mirrorEqParamIfLinked ("Hpf", hz);
    };
    eqLowDualKnob.onUserGainChanged = [this] (float db)
    {
        if (! isSwitchingEqSlot && ! isApplyingPreset)
            mirrorEqParamIfLinked ("Low", db);
    };
    eqLowDualKnob.onUserFreqChanged = [this] (int idx)
    {
        if (! isSwitchingEqSlot && ! isApplyingPreset)
            mirrorEqParamIfLinked ("LowFreq", static_cast<float> (idx));
    };
    eqMidDualKnob.onUserGainChanged = [this] (float db)
    {
        if (! isSwitchingEqSlot && ! isApplyingPreset)
            mirrorEqParamIfLinked ("Mid", db);
    };
    eqMidDualKnob.onUserFreqChanged = [this] (int idx)
    {
        if (! isSwitchingEqSlot && ! isApplyingPreset)
            mirrorEqParamIfLinked ("MidFreq", static_cast<float> (idx));
    };
    eqHighDualKnob.onUserGainChanged = [this] (float db)
    {
        if (! isSwitchingEqSlot && ! isApplyingPreset)
            mirrorEqParamIfLinked ("High", db);
    };
    eqHighDualKnob.onUserFreqChanged = [this] (int idx)
    {
        if (! isSwitchingEqSlot && ! isApplyingPreset)
            mirrorEqParamIfLinked ("HighFreq", static_cast<float> (idx));
    };

    canvasRoot.addAndMakeVisible (eqHpfKnob);
    canvasRoot.addAndMakeVisible (eqLowDualKnob);
    canvasRoot.addAndMakeVisible (eqMidDualKnob);
    canvasRoot.addAndMakeVisible (eqHighDualKnob);

    setupKnob (motionRateSlider,  motionRateLbl,  "RATE (Hz)", true, 360);
    setupKnob (motionDepthSlider, motionDepthLbl, "DEPTH",     true, 360);
    setupKnob (inGainSlider,      inGainLbl,      "INPUT",     true, 360);
    setupKnob (glueDriveSlider,   glueDriveLbl,   "GLUE",      true, 360);

    setupStandKnob (mic1GainSlider, mic1SelBtn, "1: CLOSE", 0);
    setupStandKnob (mic2GainSlider, mic2SelBtn, "2: ROOM",  1);
    setupStandKnob (mic3GainSlider, mic3SelBtn, "3: SHF L", 2);
    setupStandKnob (mic4GainSlider, mic4SelBtn, "4: SHF R", 3);
    updateSelectedStandButtonsUI (0);

    auto beginFarLink = [this] (int standIdx, int partnerIdx)
    {
        roomPad.setSelectedStand (standIdx);
        endLinkedFarGesture();
        if (link34Btn.getToggleState())
        {
            const juce::String dstId = "mic" + juce::String (partnerIdx + 1) + "Gain";
            if (auto* pDst = audioProcessor.apvts.getParameter (dstId))
            {
                pDst->beginChangeGesture();
                linkedFarPartnerIdx = partnerIdx;
            }
        }
    };

    mic3GainSlider.onDragStart = [beginFarLink] { beginFarLink (2, 3); };
    mic4GainSlider.onDragStart = [beginFarLink] { beginFarLink (3, 2); };
    mic3GainSlider.onDragEnd   = [this] { endLinkedFarGesture(); };
    mic4GainSlider.onDragEnd   = [this] { endLinkedFarGesture(); };

    auto syncFarGain = [this] (int srcStand, int dstStand, juce::Slider& srcSlider, juce::Slider& dstSlider)
    {
        if (syncingFarGains || isApplyingPreset || ! link34Btn.getToggleState() || ! srcSlider.isMouseButtonDown())
            return;

        syncingFarGains = true;
        const juce::String srcId = "mic" + juce::String (srcStand + 1) + "Gain";
        const juce::String dstId = "mic" + juce::String (dstStand + 1) + "Gain";
        if (auto* pSrc = audioProcessor.apvts.getParameter (srcId))
        {
            if (auto* pDst = audioProcessor.apvts.getParameter (dstId))
            {
                const float normVal = pSrc->getValue();
                pDst->setValueNotifyingHost (normVal);
                dstSlider.setValue (pDst->convertFrom0to1 (normVal), juce::dontSendNotification);
            }
        }
        syncingFarGains = false;
    };

    mic3GainSlider.onValueChange = [this, syncFarGain] { syncFarGain (2, 3, mic3GainSlider, mic4GainSlider); };
    mic4GainSlider.onValueChange = [this, syncFarGain] { syncFarGain (3, 2, mic4GainSlider, mic3GainSlider); };

    setupKnob (pairWidthSlider,   pairWidthLbl,   "FX / WIDE",    false, 350);
    setupKnob (stageAttackSlider, stageAttackLbl, "STAGE ATTACK", false, 350);
    setupKnob (airTailSlider,     airTailLbl,     "AIR / TAIL",   false, 350);

    setupKnob (chMixSlider,     chMixLbl,     "SEND",      true, 360);
    setupKnob (chDecaySlider,   chDecayLbl,   "FEEDBACK",  true, 360);
    setupKnob (chPreSlider,     chPreLbl,     "NOTE",      true, 360);
    setupKnob (chWidthSlider,   chWidthLbl,   "WIDTH",     true, 360);
    setupKnob (pulseDepthSlider,pulseDepthLbl,"DEPTH",     true, 350);

    setupKnob (eqAirSlider,      eqAirLbl,      "AIR (2x)",  true, 380);
    setupKnob (compThreshSlider, compThreshLbl, "THRESHOLD", true, 400);
    setupKnob (compMixSlider,    compMixLbl,    "MIX",       true, 400);
    setupKnob (parAmtSlider,     parAmtLbl,     "PAR BLEND", true, 380);
    setupKnob (outGainSlider,    outGainLbl,    "OUTPUT",    true, 360);

    auto& v = audioProcessor.apvts;
    phaseAlignAtt = std::make_unique<ButtonAtt> (v, "phaseAlign", phaseAlignBtn);
    phaseInvAtt   = std::make_unique<ButtonAtt> (v, "phaseInvert", phaseInvBtn);
    hqModeAtt     = std::make_unique<ButtonAtt> (v, "hqMode", hqModeBtn);
    motionOnAtt   = std::make_unique<ButtonAtt> (v, "motionOn", motionOnBtn);
    roomDeMudAtt  = std::make_unique<ButtonAtt> (v, "roomDeMud", roomDeMudBtn);
    mainStereoAtt = std::make_unique<ButtonAtt> (v, "mainStereo", mainStereoBtn);
    roomOnAtt     = std::make_unique<ButtonAtt> (v, "roomOn", roomOnBtn);
    mic2DimAtt    = std::make_unique<ButtonAtt> (v, "mic2DimMode", mic2DimBtn);
    pulseOnAtt    = std::make_unique<ButtonAtt> (v, "pulseOn", pulseOnBtn);
    pulseStageAtt = std::make_unique<ButtonAtt> (v, "pulseStage", pulseStageBtn);
    delaySyncAtt  = std::make_unique<ButtonAtt> (v, "delaySync", delaySyncBtn);
    chamberOnAtt  = std::make_unique<ButtonAtt> (v, "chamberOn", chamberOnBtn);
    eqOnAtt       = std::make_unique<ButtonAtt> (v, "eqOn", eqOnBtn);
    compOnAtt     = std::make_unique<ButtonAtt> (v, "compOn", compOnBtn);
    compScLinkAtt = std::make_unique<ButtonAtt> (v, "compScLink", compScLinkBtn);
    compScFiltAtt = std::make_unique<ButtonAtt> (v, "compScFilter", compScFiltBtn);
    parCompOnAtt  = std::make_unique<ButtonAtt> (v, "parCompOn", parCompOnBtn);
    updateHqModeButtonText();

    modeAtt        = std::make_unique<ComboAtt> (v, "mode", modeBox);
    chainAtt       = std::make_unique<ComboAtt> (v, "chainOrder", chainBox);
    motionRouteAtt = std::make_unique<ComboAtt> (v, "motionRouting", motionRouteBox);
    motionModeAtt  = std::make_unique<ComboAtt> (v, "motionMode", motionModeBox);
    sourceAtt      = std::make_unique<ComboAtt> (v, "source", sourceBox);
    monitorAtt     = std::make_unique<ComboAtt> (v, "monitorType", monitorBox);
    roomAtt        = std::make_unique<ComboAtt> (v, "room", roomBox);
    wallsAtt       = std::make_unique<ComboAtt> (v, "walls", wallsBox);
    preampAtt      = std::make_unique<ComboAtt> (v, "preampCircuit", preampBox);
    chamberAtt     = std::make_unique<ComboAtt> (v, "chamberType", chamberBox);
    eqTypeAtt      = std::make_unique<ComboAtt> (v, "eqType", eqTypeBox);
    compAtt        = std::make_unique<ComboAtt> (v, "compType", compBox);
    parRouteAtt     = std::make_unique<ComboAtt> (v, "parCompRoute", parRouteBox);
    pulsePatternAtt = std::make_unique<ComboAtt> (v, "pulsePattern", pulsePatternBox);

    sourceBox.onUserPopupOpened = [this]
    {
        sourcePopupWasActive = true;
        sourceGraceTicks = 4;
    };

    sourceBox.onChange = [this]
    {
        const int srcIdx = sourceBox.getSelectedItemIndex();
        updateMonitorBoxForSource (srcIdx);

        if (! isApplyingPreset && (sourceBox.isPopupActive() || sourcePopupWasActive))
        {
            sourcePopupWasActive = false;
            sourceGraceTicks = 0;
            // En Line/Direct (7) y FRFR Cab (8) el usuario elige libremente CLOSE STEREO;
            // al entrar a Translation / Lo-Fi (9) habilita Stereo por defecto (Vinyl LP / Car / Club / Earbuds)
            if (srcIdx < 7 || srcIdx == 9)
            {
                const bool isMonoSource = (srcIdx == 0 || srcIdx == 4 || srcIdx == 6);
                if (auto* pMainSt = audioProcessor.apvts.getParameter ("mainStereo"))
                {
                    pMainSt->beginChangeGesture();
                    pMainSt->setValueNotifyingHost (isMonoSource ? 0.0f : 1.0f);
                    pMainSt->endChangeGesture();
                }
            }
        }
        roomPad.invalidateStage();
    };

    motionRateAtt  = std::make_unique<SliderAtt> (v, "motionRate", motionRateSlider);
    motionRateSlider.textFromValueFunction = [] (double val) { return juce::String (val, 2) + " Hz"; };
    motionRateSlider.updateText();

    motionDepthAtt = std::make_unique<SliderAtt> (v, "motionDepth", motionDepthSlider);
    inGainAtt      = std::make_unique<SliderAtt> (v, "inputGain", inGainSlider);
    glueDriveAtt   = std::make_unique<SliderAtt> (v, "glueDrive", glueDriveSlider);
    mic1GainAtt    = std::make_unique<SliderAtt> (v, "mic1Gain", mic1GainSlider);
    mic2GainAtt    = std::make_unique<SliderAtt> (v, "mic2Gain", mic2GainSlider);
    mic3GainAtt    = std::make_unique<SliderAtt> (v, "mic3Gain", mic3GainSlider);
    mic4GainAtt    = std::make_unique<SliderAtt> (v, "mic4Gain", mic4GainSlider);
    pairWidthAtt   = std::make_unique<SliderAtt> (v, "pairSpread", pairWidthSlider);
    stageAttackAtt = std::make_unique<SliderAtt> (v, "roomAttack", stageAttackSlider);
    airTailAtt     = std::make_unique<SliderAtt> (v, "roomAirTail", airTailSlider);
    chMixAtt       = std::make_unique<SliderAtt> (v, "chamberMix", chMixSlider);
    chDecayAtt     = std::make_unique<SliderAtt> (v, "chamberDecay", chDecaySlider);
    chPreAtt       = std::make_unique<SliderAtt> (v, "chamberPreDelay", chPreSlider);

    chPreSlider.textFromValueFunction = [this] (double val)
    {
        const int chIdx = pChamberType != nullptr ? static_cast<int> (pChamberType->load (std::memory_order_relaxed)) : 0;
        const bool isDelay = (chIdx == 0 || chIdx == 1 || chIdx == 5);
        const bool syncOn  = pDelaySync != nullptr && (pDelaySync->load (std::memory_order_relaxed) >= 0.5f);
        if (isDelay && syncOn)
        {
            const int divIdx = ModernDelayAndChamber::getSyncDivisionIndex (static_cast<float> (val));
            return juce::String (ModernDelayAndChamber::getSyncDivisionName (divIdx));
        }
        const int msVal = isDelay
            ? std::clamp (static_cast<int> (std::round (val)), 20, 600)
            : std::clamp (static_cast<int> (std::round (val)), 0, 180);
        return juce::String (msVal) + " ms";
    };

    chWidthAtt    = std::make_unique<SliderAtt> (v, "chamberWidth", chWidthSlider);
    pulseDepthAtt = std::make_unique<SliderAtt> (v, "pulseDepth", pulseDepthSlider);
    eqAirAtt      = std::make_unique<SliderAtt> (v, "eqAir", eqAirSlider);
    compThreshAtt = std::make_unique<SliderAtt> (v, "compThresh", compThreshSlider);
    compMixAtt    = std::make_unique<SliderAtt> (v, "compMix", compMixSlider);
    parAmtAtt     = std::make_unique<SliderAtt> (v, "parCompAmt", parAmtSlider);
    outGainAtt    = std::make_unique<SliderAtt> (v, "outputGain", outGainSlider);

    updateSoloButtonsUI();
    setActiveEqSlot (0);
    setActiveAirWeightTab (false);
    updateMonitorBoxForSource (pSource != nullptr ? static_cast<int> (pSource->load (std::memory_order_relaxed)) : 0);
    updateModeVisuals (pMode != nullptr ? static_cast<int> (pMode->load (std::memory_order_relaxed)) : 1);
    updateStandModeLabels (pMic2DimMode != nullptr && pMic2DimMode->load (std::memory_order_relaxed) >= 0.5f,
                           pFarShiftMode != nullptr ? static_cast<int> (std::round (pFarShiftMode->load (std::memory_order_relaxed))) : 1);
    updateMorphGlideButtonText (pMorphGlide != nullptr ? static_cast<int> (std::round (pMorphGlide->load (std::memory_order_relaxed))) : 2);
    updateRightRackLabels (pChamberType != nullptr ? static_cast<int> (pChamberType->load (std::memory_order_relaxed)) : 0,
                           pDelaySync != nullptr && pDelaySync->load (std::memory_order_relaxed) >= 0.5f);
    updateAbButtonsUI();
    updateUndoRedoButtonsUI();
    updateViewModeButtonsUI();
    updateRackStageStatusUI();
    lastStateRevision = audioProcessor.getStateRevision();
    layoutControls();

    const float savedScale = std::clamp (static_cast<float> (audioProcessor.apvts.state.getProperty ("uiScale", 1.0)), 0.75f, 1.35f);
    lastSavedUiScale = savedScale;
    pendingUiScale   = savedScale;
    setResizable (true, true);
    setResizeLimits (945, 593, 1701, 1066);
    if (auto* c = getConstrainer())
        c->setFixedAspectRatio (1260.0 / 790.0);
    setSize (static_cast<int> (std::round (1260.0f * savedScale)),
             static_cast<int> (std::round (790.0f * savedScale)));

    startTimerHz (12);
}

ShangriLabModernEditor::~ShangriLabModernEditor()
{
    endLinkedFarGesture();
    canvasRoot.removeAllChildren();
    setLookAndFeel (nullptr);
}

void ShangriLabModernEditor::endLinkedFarGesture()
{
    if (linkedFarPartnerIdx < 0) return;

    const juce::String dstId = "mic" + juce::String (linkedFarPartnerIdx + 1) + "Gain";
    if (auto* pDst = audioProcessor.apvts.getParameter (dstId))
        pDst->endChangeGesture();
    linkedFarPartnerIdx = -1;
}

void ShangriLabModernEditor::syncUiPrefsFromState()
{
    const auto rev = audioProcessor.getStateRevision();
    if (rev == lastStateRevision)
        return;
    lastStateRevision = rev;

    const bool savedSnap = static_cast<bool> (audioProcessor.apvts.state.getProperty ("snapCenter", true));
    snapCenterBtn.setToggleState (savedSnap, juce::dontSendNotification);
    roomPad.setSnapToCenter (savedSnap);

    const bool savedLink = static_cast<bool> (audioProcessor.apvts.state.getProperty ("link34", true));
    link34Btn.setToggleState (savedLink, juce::dontSendNotification);
    roomPad.setLinkFarMics (savedLink);
    updateEqSlotHeaderUI();

    const bool savedMono = static_cast<bool> (audioProcessor.apvts.state.getProperty ("monoCheck", false));
    monoCheckBtn.setToggleState (savedMono, juce::dontSendNotification);
    audioProcessor.setMonoCheck (savedMono);

    const bool savedIoLock = static_cast<bool> (audioProcessor.apvts.state.getProperty ("ioLock", false));
    ioLockBtn.setToggleState (savedIoLock, juce::dontSendNotification);

    const juce::String savedPresetPath = audioProcessor.apvts.state.getProperty ("currentPresetPath").toString();
    const int savedPreset = static_cast<int> (audioProcessor.apvts.state.getProperty ("currentPreset", 0));
    syncPresetBoxSelectionOnly (savedPresetPath, savedPreset);
    updateAbButtonsUI();
    updateUndoRedoButtonsUI();
}

void ShangriLabModernEditor::timerCallback()
{
    if (! isShowing())
        return;

    if (uiScaleDirty && ! juce::ModifierKeys::currentModifiers.isAnyMouseButtonDown())
    {
        uiScaleDirty = false;
        if (std::abs (pendingUiScale - lastSavedUiScale) > 0.005f)
        {
            lastSavedUiScale = pendingUiScale;
            audioProcessor.apvts.state.setProperty ("uiScale", static_cast<double> (pendingUiScale), nullptr);
        }
    }

    syncUiPrefsFromState();

    if (sourceBox.isPopupActive())
    {
        sourcePopupWasActive = true;
        sourceGraceTicks = 4;
    }
    else if (sourceGraceTicks > 0)
    {
        if (--sourceGraceTicks == 0)
            sourcePopupWasActive = false;
    }

    const bool hqState = hqModeBtn.getToggleState();
    if (hqState != lastHqBtnState)
        updateHqModeButtonText();

    const int modeIdx = pMode != nullptr ? static_cast<int> (pMode->load (std::memory_order_relaxed)) : 1;
    if (modeIdx != lastModeIdx)
        updateModeVisuals (modeIdx);

    const auto eqSlotU = static_cast<size_t> (std::clamp (activeEqSlot, 0, 3));
    const int eqM = pEqSlotType[eqSlotU] != nullptr ? static_cast<int> (pEqSlotType[eqSlotU]->load (std::memory_order_relaxed)) : 0;
    if (eqM != lastEqModelIdx)
        updateEqFreqLabelsForModel (eqM);

    eqSlotMainBtn.setModuleActive (pEqSlotOn[0] != nullptr && pEqSlotOn[0]->load (std::memory_order_relaxed) >= 0.5f);
    eqSlotMic2Btn.setModuleActive (pEqSlotOn[1] != nullptr && pEqSlotOn[1]->load (std::memory_order_relaxed) >= 0.5f);
    eqSlotMic3Btn.setModuleActive (pEqSlotOn[2] != nullptr && pEqSlotOn[2]->load (std::memory_order_relaxed) >= 0.5f);
    eqSlotMic4Btn.setModuleActive (pEqSlotOn[3] != nullptr && pEqSlotOn[3]->load (std::memory_order_relaxed) >= 0.5f);

    const int srcNow = pSource != nullptr ? static_cast<int> (pSource->load (std::memory_order_relaxed)) : 0;
    if (srcNow != lastSourceForMonIdx)
        updateMonitorBoxForSource (srcNow);

    const bool rmOnNow  = (pRoomOn == nullptr) || (pRoomOn->load (std::memory_order_relaxed) >= 0.5f);
    const int  rmIdxNow = pRoom != nullptr ? static_cast<int> (pRoom->load (std::memory_order_relaxed)) : 0;
    if (rmOnNow != lastRoomOnUi || rmIdxNow != lastRoomIdxUi)
        updateRackStageStatusUI();

    const bool dimState = pMic2DimMode  != nullptr && (pMic2DimMode->load (std::memory_order_relaxed) >= 0.5f);
    const int  fmState  = pFarShiftMode != nullptr ? std::clamp (static_cast<int> (std::round (pFarShiftMode->load (std::memory_order_relaxed))), 0, 3) : 1;
    if (dimState != lastMic2DimState || fmState != lastFarModeState)
        updateStandModeLabels (dimState, fmState);

    const int glIdx = pMorphGlide != nullptr ? std::clamp (static_cast<int> (std::round (pMorphGlide->load (std::memory_order_relaxed))), 0, 3) : 2;
    if (glIdx != lastMorphGlideIdx)
        updateMorphGlideButtonText (glIdx);

    const float curAir = pEqAir    != nullptr ? pEqAir->load (std::memory_order_relaxed)    : 0.0f;
    const float curWgt = pEqWeight != nullptr ? pEqWeight->load (std::memory_order_relaxed) : 0.0f;
    airTabBtn.setModuleActive    (curAir > 0.005f);
    weightTabBtn.setModuleActive (curWgt > 0.005f);
    airWeightBadge.setValues     (curAir, curWgt);

    const int chIdx = pChamberType != nullptr ? static_cast<int> (pChamberType->load (std::memory_order_relaxed)) : 0;
    const bool syncState = pDelaySync != nullptr && (pDelaySync->load (std::memory_order_relaxed) >= 0.5f);
    if (chIdx != lastChamberTypeIdx || syncState != lastDelaySyncState)
        updateRightRackLabels (chIdx, syncState);

    if (audioProcessor.canUndo() != lastCanUndo || audioProcessor.canRedo() != lastCanRedo)
        updateUndoRedoButtonsUI();

    if (audioProcessor.getActiveAbSlot() != lastAbSlotUi)
        updateAbButtonsUI();

    const auto curIrName = audioProcessor.getLoadedIRName();
    if (curIrName != lastIrName)
    {
        lastIrName = curIrName;
        irNameLbl.setText (lastIrName, juce::dontSendNotification);
    }
}

void ShangriLabModernEditor::updateStandModeLabels (bool mic2Dim, int farMode)
{
    lastMic2DimState = mic2Dim;
    lastFarModeState = std::clamp (farMode, 0, 3);

    mic2SelBtn.setButtonText (mic2Dim ? "2: DIM D" : "2: ROOM");

    const char* btnTxt = (lastFarModeState == 0) ? "FAR"
                       : ((lastFarModeState == 1) ? "M"
                       : ((lastFarModeState == 2) ? "F" : "FI"));
    farShiftBtn.setButtonText (btnTxt);
    farShiftBtn.getProperties().set ("farModeState", lastFarModeState);
    farShiftBtn.repaint();

    const int kcAcc = (lastFarModeState == 2) ? 1 : ((lastFarModeState == 3) ? 2 : 0);
    mic3SelBtn.getProperties().set ("keycapAccent", kcAcc);
    mic4SelBtn.getProperties().set ("keycapAccent", kcAcc);

    if (lastFarModeState == 0)
    {
        mic3SelBtn.setButtonText ("3: FAR L");
        mic4SelBtn.setButtonText ("4: FAR R");
        eqSlotMic3Btn.setButtonText ("3:FR L");
        eqSlotMic4Btn.setButtonText ("4:FR R");
        eqSlotMic3Btn.setAccentColour (juce::Colour (0xffa8dadc));
        eqSlotMic4Btn.setAccentColour (juce::Colour (0xffdbe8f5));
    }
    else if (lastFarModeState == 1)
    {
        mic3SelBtn.setButtonText ("3: SHF L");
        mic4SelBtn.setButtonText ("4: SHF R");
        eqSlotMic3Btn.setButtonText ("3:SH L");
        eqSlotMic4Btn.setButtonText ("4:SH R");
        eqSlotMic3Btn.setAccentColour (juce::Colour (0xff4cd4ff));
        eqSlotMic4Btn.setAccentColour (juce::Colour (0xff4cd4ff));
    }
    else if (lastFarModeState == 2)
    {
        mic3SelBtn.setButtonText ("3: FMT +");
        mic4SelBtn.setButtonText ("4: FMT -");
        eqSlotMic3Btn.setButtonText ("3:FM+");
        eqSlotMic4Btn.setButtonText ("4:FM-");
        eqSlotMic3Btn.setAccentColour (juce::Colour (0xffce84ff));
        eqSlotMic4Btn.setAccentColour (juce::Colour (0xffce84ff));
    }
    else
    {
        mic3SelBtn.setButtonText ("3: FMT -");
        mic4SelBtn.setButtonText ("4: FMT +");
        eqSlotMic3Btn.setButtonText ("3:FM-");
        eqSlotMic4Btn.setButtonText ("4:FM+");
        eqSlotMic3Btn.setAccentColour (juce::Colour (0xfff5b642));
        eqSlotMic4Btn.setAccentColour (juce::Colour (0xfff5b642));
    }

    eqSlotMic2Btn.setButtonText (mic2Dim ? "2:DIM" : "2:RM");
    eqSlotMic2Btn.setAccentColour (mic2Dim ? juce::Colour (0xff5ce6b8) : juce::Colour (0xffd4b483));
    mic3SelBtn.repaint();
    mic4SelBtn.repaint();
    updateEqSlotHeaderUI();
    roomPad.invalidateStage();
}

void ShangriLabModernEditor::updateMorphGlideButtonText (int glideIdx)
{
    lastMorphGlideIdx = std::clamp (glideIdx, 0, 3);
    static constexpr std::array<const char*, 4> names { "  INST", "  0.3s", "  1 BAR", "  2 BAR" };
    morphGlideBtn.setButtonText (names[static_cast<size_t> (lastMorphGlideIdx)]);
    morphGlideBtn.getProperties().set ("isInstantGlide", lastMorphGlideIdx == 0);
    morphGlideBtn.repaint();
}

void ShangriLabModernEditor::setActiveAirWeightTab (bool showWeight)
{
    showingWeightKnob = showWeight;
    airTabBtn.setSelected (! showWeight);
    weightTabBtn.setSelected (showWeight);

    eqAirAtt.reset();
    eqAirAtt = std::make_unique<SliderAtt> (audioProcessor.apvts,
                                            showWeight ? "eqWeight" : "eqAir",
                                            eqAirSlider);
    eqAirSlider.getProperties().set ("amberKnob", showWeight);
    eqAirLbl.setText (showWeight ? "SUB WEIGHT" : "FRESH AIR (2x)", juce::dontSendNotification);
    eqAirLbl.setColour (juce::Label::textColourId, showWeight ? juce::Colour (0xff74400a) : juce::Colour (0xff0c4c8c));
    eqAirSlider.repaint();
}

void ShangriLabModernEditor::updateHqModeButtonText()
{
    lastHqBtnState = hqModeBtn.getToggleState();
    hqModeBtn.setButtonText (lastHqBtnState ? "MIXING 2x HQ" : "TRACKING 0ms");
}

void ShangriLabModernEditor::updateRightRackLabels (int chamberIdx, bool syncOn)
{
    lastChamberTypeIdx = std::clamp (chamberIdx, 0, 5);
    lastDelaySyncState = syncOn;

    const bool isDelayMode = (lastChamberTypeIdx == 0 || lastChamberTypeIdx == 1 || lastChamberTypeIdx == 5);
    delaySyncBtn.setEnabled (isDelayMode);
    delaySyncBtn.setAlpha (isDelayMode ? 1.0f : 0.35f);

    if (lastChamberTypeIdx == 2) // Modern Plate (1.85s max)
    {
        chDecayLbl.setText ("DECAY (0.3-1.9s)", juce::dontSendNotification);
        chDecaySlider.textFromValueFunction = [] (double val)
        {
            const float sec = static_cast<float> (val) * 1.85f;
            return juce::String (sec, sec < 1.0f ? 2 : 1) + " s";
        };
    }
    else if (lastChamberTypeIdx == 3) // Glass Hall (3.40s max)
    {
        chDecayLbl.setText ("DECAY (0.5-3.4s)", juce::dontSendNotification);
        chDecaySlider.textFromValueFunction = [] (double val)
        {
            const float sec = static_cast<float> (val) * 3.40f;
            return juce::String (sec, sec < 1.0f ? 2 : 1) + " s";
        };
    }
    else if (lastChamberTypeIdx == 4) // Custom WAV IR
    {
        chDecayLbl.setText ("DECAY (IR)", juce::dontSendNotification);
        chDecaySlider.textFromValueFunction = [] (double val)
        {
            return juce::String (static_cast<int> (std::round (val * 100.0))) + "%";
        };
    }
    else // Delay / Ping-Pong / Delay+Reverb
    {
        chDecayLbl.setText (lastChamberTypeIdx == 5 ? "FB / DECAY" : "FEEDBACK", juce::dontSendNotification);
        chDecaySlider.textFromValueFunction = [] (double val)
        {
            return juce::String (static_cast<int> (std::round (val * 100.0))) + "%";
        };
    }
    chDecaySlider.updateText();

    chPreLbl.setText (isDelayMode ? (syncOn ? "NOTE (SYNC)" : "TIME (ms)") : "PRE-DELAY", juce::dontSendNotification);
    chPreSlider.updateText();
}

void ShangriLabModernEditor::updateEqFreqLabelsForModel (int eqModelIdx)
{
    lastEqModelIdx = std::clamp (eqModelIdx, 0, 6);
    switch (lastEqModelIdx)
    {
        case 0: // Modern Surgical (Pro)
            eqLowDualKnob.setFreqLabels  ({ "40", "60", "110", "180", "250" });
            eqMidDualKnob.setFreqLabels  ({ "350", "700", "1.6k", "3.2k", "4.8k" });
            eqHighDualKnob.setFreqLabels ({ "6k", "10k", "12k", "16k", "20k" });
            break;
        case 1: // Modern Mastering
            eqLowDualKnob.setFreqLabels  ({ "30", "55", "100", "160", "240" });
            eqMidDualKnob.setFreqLabels  ({ "250", "600", "1.4k", "2.8k", "5k" });
            eqHighDualKnob.setFreqLabels ({ "8k", "10k", "12k", "16k", "20k" });
            break;
        case 2: // Pop Air EQ
            eqLowDualKnob.setFreqLabels  ({ "45", "75", "110", "180", "260" });
            eqMidDualKnob.setFreqLabels  ({ "320", "750", "1.8k", "3.5k", "5.5k" });
            eqHighDualKnob.setFreqLabels ({ "6k", "8k", "12k", "16k", "20k" });
            break;
        case 3: // Neve 1073 (Studios)
            eqLowDualKnob.setFreqLabels  ({ "35", "60", "110", "220", "300" });
            eqMidDualKnob.setFreqLabels  ({ "360", "700", "1.6k", "3.2k", "4.8k" });
            eqHighDualKnob.setFreqLabels ({ "8k", "10k", "12k", "16k", "20k" });
            break;
        case 4: // Pultec EQP-1A (Studios)
            eqLowDualKnob.setFreqLabels  ({ "20", "30", "60", "100", "160" });
            eqMidDualKnob.setFreqLabels  ({ "200", "300", "500", "700", "1.5k" });
            eqHighDualKnob.setFreqLabels ({ "3k", "5k", "8k", "12k", "16k" });
            break;
        case 5: // API 550A (Studios)
            eqLowDualKnob.setFreqLabels  ({ "50", "100", "200", "300", "400" });
            eqMidDualKnob.setFreqLabels  ({ "400", "800", "1.5k", "3k", "5k" });
            eqHighDualKnob.setFreqLabels ({ "5k", "7k", "10k", "12.5k", "15k" });
            break;
        default: // 6: SSL 4000E (Studios)
            eqLowDualKnob.setFreqLabels  ({ "40", "80", "140", "240", "400" });
            eqMidDualKnob.setFreqLabels  ({ "350", "800", "1.8k", "3.5k", "6k" });
            eqHighDualKnob.setFreqLabels ({ "6k", "9k", "12k", "15k", "18k" });
            break;
    }
}

void ShangriLabModernEditor::setActiveEqSlot (int slotIdx)
{
    activeEqSlot = std::clamp (slotIdx, 0, 3);
    const juce::ScopedValueSetter<bool> switchGuard (isSwitchingEqSlot, true);

    auto& v = audioProcessor.apvts;
    const juce::String pfx = (activeEqSlot == 0) ? "eq" : ("eqMic" + juce::String (activeEqSlot + 1));

    eqOnAtt.reset();
    eqTypeAtt.reset();
    eqOnAtt   = std::make_unique<ButtonAtt> (v, pfx + "On",   eqOnBtn);
    eqTypeAtt = std::make_unique<ComboAtt>  (v, pfx + "Type", eqTypeBox);

    eqHpfKnob.rebindParameter       (v, pfx + "Hpf");
    eqLowDualKnob.rebindParameters  (v, pfx + "Low",  pfx + "LowFreq");
    eqMidDualKnob.rebindParameters  (v, pfx + "Mid",  pfx + "MidFreq");
    eqHighDualKnob.rebindParameters (v, pfx + "High", pfx + "HighFreq");

    const bool isMain = (activeEqSlot == 0);
    eqAirSlider.setEnabled   (isMain);
    airTabBtn.setEnabled     (isMain);
    weightTabBtn.setEnabled  (isMain);
    eqAirSlider.setAlpha     (isMain ? 1.0f : 0.32f);
    eqAirLbl.setAlpha        (isMain ? 1.0f : 0.36f);
    airTabBtn.setAlpha       (isMain ? 1.0f : 0.35f);
    weightTabBtn.setAlpha    (isMain ? 1.0f : 0.35f);
    airWeightBadge.setAlpha  (isMain ? 1.0f : 0.35f);

    const auto u = static_cast<size_t> (activeEqSlot);
    const int eqM = pEqSlotType[u] != nullptr ? static_cast<int> (pEqSlotType[u]->load (std::memory_order_relaxed)) : 0;
    lastEqModelIdx = -1;
    updateEqFreqLabelsForModel (eqM);
    updateEqSlotHeaderUI();
}

void ShangriLabModernEditor::updateEqSlotHeaderUI()
{
    const bool linked34 = link34Btn.getToggleState() && (activeEqSlot == 2 || activeEqSlot == 3);
    eqSlotMainBtn.setSelected (activeEqSlot == 0);
    eqSlotMic2Btn.setSelected (activeEqSlot == 1);
    eqSlotMic3Btn.setSelected (activeEqSlot == 2 || linked34);
    eqSlotMic4Btn.setSelected (activeEqSlot == 3 || linked34);

    if (activeEqSlot == 0)
    {
        eqSlotInfoLbl.setText ("MAIN CONSOLE  |  2x HQ", juce::dontSendNotification);
        eqSlotInfoLbl.setColour (juce::Label::textColourId, juce::Colour (0xff0d4d8c));
    }
    else if (activeEqSlot == 1)
    {
        eqSlotInfoLbl.setText (lastMic2DimState ? "MIC 2: DIM D v2  |  1x EQ" : "MIC 2: ROOM PAIR  |  1x EQ",
                               juce::dontSendNotification);
        eqSlotInfoLbl.setColour (juce::Label::textColourId, juce::Colour (0xff0d5948));
    }
    else if (linked34)
    {
        const juce::String modeStr = (lastFarModeState == 0) ? "MIC 3+4 FAR ROOM  |  LINKED 1x"
                                   : ((lastFarModeState == 1) ? "MIC 3+4 MICROSHIFT  |  LINKED 1x"
                                   : ((lastFarModeState == 2) ? "MIC 3+4 FORMANT  |  LINKED 1x"
                                                              : "MIC 3+4 FORMANT INV  |  LINKED 1x"));
        eqSlotInfoLbl.setText (modeStr, juce::dontSendNotification);
        eqSlotInfoLbl.setColour (juce::Label::textColourId, lastFarModeState == 2 ? juce::Colour (0xff582680) : juce::Colour (0xff0c527a));
    }
    else if (activeEqSlot == 2)
    {
        const juce::String s3 = (lastFarModeState == 0) ? "MIC 3: FAR L  |  1x EQ"
                              : ((lastFarModeState == 1) ? "MIC 3: SHF L  |  1x EQ"
                              : ((lastFarModeState == 2) ? "MIC 3: FMT +  |  1x EQ" : "MIC 3: FMT -  |  1x EQ"));
        eqSlotInfoLbl.setText (s3, juce::dontSendNotification);
        eqSlotInfoLbl.setColour (juce::Label::textColourId, juce::Colour (0xff0c527a));
    }
    else
    {
        const juce::String s4 = (lastFarModeState == 0) ? "MIC 4: FAR R  |  1x EQ"
                              : ((lastFarModeState == 1) ? "MIC 4: SHF R  |  1x EQ"
                              : ((lastFarModeState == 2) ? "MIC 4: FMT -  |  1x EQ" : "MIC 4: FMT +  |  1x EQ"));
        eqSlotInfoLbl.setText (s4, juce::dontSendNotification);
        eqSlotInfoLbl.setColour (juce::Label::textColourId, juce::Colour (0xff1a2838));
    }
}

void ShangriLabModernEditor::mirrorEqParamIfLinked (const juce::String& paramSuffix, float plainVal)
{
    if (! link34Btn.getToggleState() || (activeEqSlot != 2 && activeEqSlot != 3))
        return;

    const int partnerMic = (activeEqSlot == 2) ? 4 : 3;
    const juce::String dstId = "eqMic" + juce::String (partnerMic) + paramSuffix;
    if (auto* pDst = audioProcessor.apvts.getParameter (dstId))
    {
        pDst->beginChangeGesture();
        pDst->setValueNotifyingHost (pDst->convertTo0to1 (plainVal));
        pDst->endChangeGesture();
    }
}

void ShangriLabModernEditor::updateMonitorBoxForSource (int sourceIdx)
{
    lastSourceForMonIdx = sourceIdx;
    const bool rightBoxActive = (sourceIdx == 3 || sourceIdx == 8 || sourceIdx == 9);
    monitorBox.setEnabled (rightBoxActive);
    monitorBox.setAlpha   (rightBoxActive ? 1.0f : 0.42f);
    monitorLbl.setAlpha   (rightBoxActive ? 1.0f : 0.42f);

    const int nextMode = (sourceIdx == 9) ? 2 : ((sourceIdx == 8) ? 1 : 0);
    if (nextMode == lastMonitorComboMode)
        return;

    lastMonitorComboMode = nextMode;
    monitorAtt.reset();
    monitorBox.clear (juce::dontSendNotification);

    if (nextMode == 2) // Translation / Lo-Fi -> bound to translationModel (0..6)
    {
        monitorLbl.setText ("PLAYBACK SYSTEM", juce::dontSendNotification);
        monitorBox.addItemList ({
            "Vinyl Player", "Car Cabin", "Earbuds",
            "Smartphone", "Boombox BT", "Vintage AM", "Megaphone"
        }, 1);
        monitorAtt = std::make_unique<ComboAtt> (audioProcessor.apvts, "translationModel", monitorBox);
    }
    else if (nextMode == 1) // FRFR Cab -> bound to monitorType (0..2)
    {
        monitorLbl.setText ("FRFR CABINET", juce::dontSendNotification);
        monitorBox.addItemList ({
            "FRFR 12\" Gtr", "FRFR 15\" Bass", "FRFR Flat"
        }, 1);
        monitorAtt = std::make_unique<ComboAtt> (audioProcessor.apvts, "monitorType", monitorBox);
    }
    else // Monitors -> bound to monitorType (0..2)
    {
        monitorLbl.setText ("MONITOR", juce::dontSendNotification);
        monitorBox.addItemList ({
            "Hi-Fi Ref", "NS-10", "Audiophile"
        }, 1);
        monitorAtt = std::make_unique<ComboAtt> (audioProcessor.apvts, "monitorType", monitorBox);
    }
    monitorBox.repaint();
}

void ShangriLabModernEditor::updateModeVisuals (int modeIdx)
{
    lastModeIdx = modeIdx;
    const bool isReverb = (modeIdx == 0);
    const float mainAlpha = isReverb ? 0.35f : 1.0f;

    mic1SelBtn.setAlpha (mainAlpha);
    mic1GainSlider.setAlpha (mainAlpha);
    solo1Btn.setAlpha (mainAlpha);
    mainStereoBtn.setAlpha (mainAlpha);

    mic1SelBtn.setEnabled (! isReverb);
    mic1GainSlider.setEnabled (! isReverb);
    solo1Btn.setEnabled (! isReverb);
    mainStereoBtn.setEnabled (! isReverb);

    if (isReverb)
    {
        const auto m = audioProcessor.getSoloMask();
        if ((m & 0x01u) != 0)
        {
            audioProcessor.setSoloMask (static_cast<std::uint8_t> (m & ~0x01u));
            updateSoloButtonsUI();
        }
        if (roomPad.getSelectedStand() == 0)
            roomPad.setSelectedStand (1);
    }
}

void ShangriLabModernEditor::updateSoloButtonsUI()
{
    const auto mask = audioProcessor.getSoloMask();
    solo1Btn.setToggleState ((mask & 0x01u) != 0, juce::dontSendNotification);
    solo2Btn.setToggleState ((mask & 0x02u) != 0, juce::dontSendNotification);
    solo3Btn.setToggleState ((mask & 0x04u) != 0, juce::dontSendNotification);
    solo4Btn.setToggleState ((mask & 0x08u) != 0, juce::dontSendNotification);
}

void ShangriLabModernEditor::updateSelectedStandButtonsUI (int selIdx)
{
    mic1SelBtn.setToggleState (selIdx == 0, juce::dontSendNotification);
    mic2SelBtn.setToggleState (selIdx == 1, juce::dontSendNotification);
    mic3SelBtn.setToggleState (selIdx == 2, juce::dontSendNotification);
    mic4SelBtn.setToggleState (selIdx == 3, juce::dontSendNotification);
}

void ShangriLabModernEditor::applyFactoryPreset (int idx)
{
    const juce::ScopedValueSetter<bool> presetGuard (isApplyingPreset, true);
    sourcePopupWasActive = false;
    sourceGraceTicks = 0;
    audioProcessor.beginUndoTransaction ("Factory Preset");

    const bool keepIo = ioLockBtn.getToggleState();
    const float keptIn  = audioProcessor.apvts.getRawParameterValue ("inputGain")  != nullptr ? audioProcessor.apvts.getRawParameterValue ("inputGain")->load (std::memory_order_relaxed)  : 0.0f;
    const float keptOut = audioProcessor.apvts.getRawParameterValue ("outputGain") != nullptr ? audioProcessor.apvts.getRawParameterValue ("outputGain")->load (std::memory_order_relaxed) : 0.0f;

    auto setParam = [this] (const juce::String& id, float plainVal)
    {
        if (auto* param = audioProcessor.apvts.getParameter (id))
            param->setValueNotifyingHost (param->convertTo0to1 (plainVal));
    };

    auto setMics = [&] (float x1, float y1, float g1, float x2, float y2, float g2,
                        float x3, float y3, float g3, float x4, float y4, float g4)
    {
        setParam ("mic1X", x1); setParam ("mic1Y", y1); setParam ("mic1Gain", g1);
        setParam ("mic2X", x2); setParam ("mic2Y", y2); setParam ("mic2Gain", g2);
        setParam ("mic3X", x3); setParam ("mic3Y", y3); setParam ("mic3Gain", g3);
        setParam ("mic4X", x4); setParam ("mic4Y", y4); setParam ("mic4Gain", g4);
    };

    audioProcessor.setSoloMask (0);
    updateSoloButtonsUI();

    // Baseline defaults
    setParam ("motionOn", 0.0f);
    setParam ("motionRouting", 0.0f);
    setParam ("motionMode", 0.0f);
    setParam ("motionRate", 0.35f);
    setParam ("motionDepth", 0.25f);
    setParam ("roomOn", 1.0f);
    setParam ("roomDeMud", 0.0f);
    setParam ("roomAttack", 0.0f);
    setParam ("mic2DimMode", 0.0f);
    setParam ("farShiftMode", 1.0f);
    setParam ("mode", 1.0f);
    setParam ("chainOrder", 0.0f);
    setParam ("phaseAlign", 1.0f);
    setParam ("phaseInvert", 0.0f);
    setParam ("mainStereo", 0.0f);
    setParam ("monitorType", 0.0f);
    setParam ("translationModel", 0.0f);
    setParam ("pairSpread", 1.0f);
    setParam ("roomAirTail", 0.42f);
    setParam ("preampCircuit", 0.0f);
    setParam ("glueDrive", 0.25f);
    setParam ("chamberOn", 1.0f);
    setParam ("delaySync", 1.0f);
    setParam ("chamberType", 0.0f);
    setParam ("chamberMix", 0.16f);
    setParam ("chamberDecay", 0.48f);
    setParam ("chamberPreDelay", 350.0f);
    setParam ("chamberWidth", 1.0f);
    setParam ("parCompOn", 0.0f);
    setParam ("parCompAmt", 0.35f);
    setParam ("parCompRoute", 1.0f);
    setParam ("eqOn", 1.0f);
    setParam ("eqType", 0.0f);
    setParam ("eqHpf", 20.0f);
    setParam ("eqLowFreq", 2.0f);  setParam ("eqLow", 0.0f);
    setParam ("eqMidFreq", 2.0f);  setParam ("eqMid", 0.0f);
    setParam ("eqHighFreq", 2.0f); setParam ("eqHigh", 0.0f);
    setParam ("eqAir", 0.0f);
    setParam ("eqWeight", 0.0f);
    setParam ("pulseOn", 0.0f);
    setParam ("pulseStage", 0.0f);
    setParam ("pulsePattern", 0.0f);
    setParam ("pulseDepth", 0.60f);
    for (int m = 2; m <= 4; ++m)
    {
        const juce::String pfx = "eqMic" + juce::String (m);
        setParam (pfx + "On", 0.0f);
        setParam (pfx + "Type", 0.0f);
        setParam (pfx + "Hpf", 20.0f);
        setParam (pfx + "LowFreq", 2.0f);  setParam (pfx + "Low", 0.0f);
        setParam (pfx + "MidFreq", 2.0f);  setParam (pfx + "Mid", 0.0f);
        setParam (pfx + "HighFreq", 2.0f); setParam (pfx + "High", 0.0f);
    }
    setParam ("compOn", 1.0f);
    setParam ("compType", 0.0f);
    setParam ("compThresh", -16.0f);
    setParam ("compMix", 0.30f);
    setParam ("compScLink", 1.0f);
    setParam ("compScFilter", 0.0f);
    setParam ("inputGain",  keepIo ? keptIn  : 0.0f);
    setParam ("outputGain", keepIo ? keptOut : 0.0f);

    switch (idx)
    {
        // =====================================================================
        // 01. DEFAULT — BLANK CANVAS (Stage ON: 1:CLOSE + Far L/R sutiles, EQ & Comp ON en 0 dB)
        // =====================================================================
        case 0: // 01. Default - Blank Canvas
            setParam ("source", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setMics (0.0f, 0.16f, 1.00f, 0.00f, 0.46f, 0.00f, -0.58f, 0.72f, 0.18f, 0.58f, 0.72f, 0.18f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.0f);
            setParam ("chamberOn", 0.0f); setParam ("motionOn", 0.0f); setParam ("pulseOn", 0.0f);
            setParam ("eqOn", 1.0f); setParam ("eqType", 0.0f);
            setParam ("compOn", 1.0f); setParam ("compType", 0.0f); setParam ("compThresh", 0.0f); setParam ("compMix", 0.35f);
            break;

        // =====================================================================
        // A. POP & MODERN VOCALS (01..09)
        // =====================================================================
        case 1: // 01. Vocal - Pop Lead Pro (EP-1 + MicroShift + Delay+Reverb)
            setParam ("source", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("roomAttack", 0.18f); setParam ("pairSpread", 1.18f); setParam ("roomAirTail", 0.38f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 1.0f);
            setParam ("motionOn", 1.0f); setParam ("motionRouting", 0.0f); setParam ("motionMode", 0.0f); setParam ("motionRate", 0.28f); setParam ("motionDepth", 0.30f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.34f);
            setMics (0.0f, 0.14f, 1.0f, 0.0f, 0.46f, 0.20f, -0.48f, 0.32f, 0.28f, 0.48f, 0.32f, 0.28f);
            setParam ("chamberOn", 1.0f); setParam ("delaySync", 1.0f); setParam ("chamberType", 5.0f); setParam ("chamberMix", 0.18f); setParam ("chamberDecay", 0.52f); setParam ("chamberPreDelay", 350.0f);
            setParam ("eqType", 2.0f); setParam ("eqHpf", 88.0f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.6f); setParam ("eqHighFreq", 2.0f); setParam ("eqHigh", 1.3f); setParam ("eqAir", 0.32f);
            setParam ("compType", 0.0f); setParam ("compThresh", -17.0f); setParam ("compMix", 0.28f); setParam ("compScFilter", 1.0f);
            break;

        case 2: // 02. Vocal - Dry Booth Intimate (Dim D Silk + Plate)
            setParam ("source", 0.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("roomDeMud", 1.0f);
            setParam ("pairSpread", 1.15f); setParam ("roomAirTail", 0.32f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 0.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.32f);
            setMics (0.0f, 0.12f, 1.02f, 0.28f, 0.36f, 0.28f, -0.45f, 0.68f, 0.0f, 0.45f, 0.68f, 0.0f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 2.0f); setParam ("chamberMix", 0.14f); setParam ("chamberDecay", 0.50f); setParam ("chamberPreDelay", 24.0f);
            setParam ("eqType", 0.0f); setParam ("eqHpf", 92.0f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.8f); setParam ("eqHighFreq", 3.0f); setParam ("eqHigh", 1.2f); setParam ("eqAir", 0.26f);
            setParam ("compType", 1.0f); setParam ("compThresh", -18.0f); setParam ("compMix", 0.65f); setParam ("compScFilter", 1.0f);
            break;

        case 3: // 03. Vocal - Wide Chorus (Formant Double + Sculpted Sides EQ)
            setParam ("source", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("pairSpread", 1.38f); setParam ("roomAirTail", 0.42f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 2.0f);
            setMics (0.0f, 0.14f, 0.90f, 0.40f, 0.48f, 0.22f, -0.64f, 0.34f, 0.54f, 0.80f, 0.72f, 0.54f);
            setParam ("eqMic3On", 1.0f); setParam ("eqMic3Hpf", 240.0f); setParam ("eqMic3MidFreq", 3.0f); setParam ("eqMic3Mid", -2.2f); setParam ("eqMic3HighFreq", 3.0f); setParam ("eqMic3High", 1.6f);
            setParam ("eqMic4On", 1.0f); setParam ("eqMic4Hpf", 240.0f); setParam ("eqMic4MidFreq", 3.0f); setParam ("eqMic4Mid", -2.2f); setParam ("eqMic4HighFreq", 3.0f); setParam ("eqMic4High", 1.6f);
            setParam ("chamberOn", 1.0f); setParam ("delaySync", 1.0f); setParam ("chamberType", 5.0f); setParam ("chamberMix", 0.22f); setParam ("chamberDecay", 0.58f); setParam ("chamberPreDelay", 250.0f);
            setParam ("eqType", 2.0f); setParam ("eqHpf", 105.0f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.6f); setParam ("eqHighFreq", 3.0f); setParam ("eqHigh", 1.4f); setParam ("eqAir", 0.36f);
            setParam ("compType", 0.0f); setParam ("compThresh", -18.0f); setParam ("compMix", 0.32f); setParam ("compScFilter", 1.0f);
            break;

        case 4: // 04. Vocal - Modern R&B / Pop Silk (Dimension D v2 + Glass Hall)
            setParam ("source", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("roomAttack", 0.35f); setParam ("pairSpread", 1.28f); setParam ("roomAirTail", 0.52f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 1.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.26f);
            setParam ("farShiftMode", 2.0f);
            setMics (0.0f, 0.14f, 0.96f, 0.52f, 0.54f, 0.38f, -0.55f, 0.58f, 0.26f, 0.55f, 0.58f, 0.26f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 3.0f); setParam ("chamberMix", 0.24f); setParam ("chamberDecay", 0.72f); setParam ("chamberPreDelay", 34.0f);
            setParam ("eqType", 1.0f); setParam ("eqHpf", 85.0f); setParam ("eqHighFreq", 3.0f); setParam ("eqHigh", 1.5f); setParam ("eqAir", 0.38f);
            setParam ("compType", 1.0f); setParam ("compThresh", -17.0f); setParam ("compMix", 0.62f); setParam ("compScFilter", 1.0f);
            break;

        case 5: // 05. Vocal - Stage Attack Bloom (Consonants Dry + Lush Room)
            setParam ("source", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("roomAttack", 0.58f); setParam ("pairSpread", 1.24f); setParam ("roomAirTail", 0.56f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setMics (0.0f, 0.14f, 1.00f, 0.0f, 0.58f, 0.42f, -0.76f, 0.82f, 0.34f, 0.76f, 0.82f, 0.34f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 3.0f); setParam ("chamberMix", 0.20f); setParam ("chamberDecay", 0.78f); setParam ("chamberPreDelay", 38.0f);
            setParam ("eqType", 2.0f); setParam ("eqHpf", 95.0f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.8f); setParam ("eqAir", 0.30f);
            setParam ("compType", 0.0f); setParam ("compThresh", -16.5f); setParam ("compMix", 0.26f); setParam ("compScFilter", 1.0f);
            break;

        case 6: // 06. Vocal - Upfront Rap / Urban (EP-1 Pure + Close Mic Punch)
            setParam ("source", 0.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("roomDeMud", 1.0f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 1.0f);
            setParam ("preampCircuit", 1.0f); setParam ("glueDrive", 0.36f);
            setMics (0.0f, 0.10f, 1.04f, 0.0f, 0.32f, 0.14f, -0.45f, 0.24f, 0.16f, 0.45f, 0.24f, 0.16f);
            setParam ("chamberOn", 1.0f); setParam ("delaySync", 1.0f); setParam ("chamberType", 0.0f); setParam ("chamberMix", 0.12f); setParam ("chamberDecay", 0.38f); setParam ("chamberPreDelay", 250.0f);
            setParam ("eqType", 0.0f); setParam ("eqHpf", 95.0f); setParam ("eqMidFreq", 3.0f); setParam ("eqMid", 1.4f); setParam ("eqAir", 0.24f);
            setParam ("compType", 0.0f); setParam ("compThresh", -18.0f); setParam ("compMix", 0.34f); setParam ("compScFilter", 1.0f);
            setParam ("parCompOn", 1.0f); setParam ("parCompRoute", 3.0f); setParam ("parCompAmt", 0.30f);
            break;

        case 7: // 07. Vocal - Backing Stack Super Wide (MicroShift Lush + Carve Mid)
            setParam ("source", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("pairSpread", 1.46f); setParam ("roomAirTail", 0.50f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 1.0f);
            setMics (0.0f, 0.24f, 0.72f, 0.56f, 0.64f, 0.42f, -0.78f, 0.72f, 0.62f, 0.78f, 0.72f, 0.62f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 2.0f); setParam ("chamberMix", 0.22f); setParam ("chamberDecay", 0.68f); setParam ("chamberPreDelay", 28.0f);
            setParam ("eqType", 0.0f); setParam ("eqHpf", 145.0f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -2.4f); setParam ("eqAir", 0.28f);
            setParam ("compType", 1.0f); setParam ("compThresh", -18.0f); setParam ("compMix", 0.70f); setParam ("compScFilter", 1.0f);
            break;

        case 8: // 08. Vocal - Pure Parallel Delay + Reverb (Stage Bypassed)
            setParam ("roomOn", 0.0f); setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.24f);
            setParam ("chamberOn", 1.0f); setParam ("delaySync", 1.0f); setParam ("chamberType", 5.0f); setParam ("chamberMix", 0.26f); setParam ("chamberDecay", 0.58f); setParam ("chamberPreDelay", 350.0f);
            setParam ("eqType", 2.0f); setParam ("eqHpf", 90.0f); setParam ("eqAir", 0.28f);
            setParam ("compType", 1.0f); setParam ("compThresh", -16.0f); setParam ("compMix", 0.55f); setParam ("compScFilter", 1.0f);
            break;

        case 9: // 09. Vocal - Tight AMS Doubler (Phase Free Micro-Slap)
            setParam ("source", 0.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("phaseAlign", 0.0f); setParam ("roomDeMud", 1.0f);
            setParam ("pairSpread", 1.24f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 1.0f);
            setMics (0.0f, 0.12f, 1.00f, 0.0f, 0.36f, 0.0f, -0.44f, 0.18f, 0.44f, 0.44f, 0.22f, 0.44f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 6.0f); setParam ("eqHpf", 92.0f); setParam ("eqHighFreq", 2.0f); setParam ("eqHigh", 1.2f); setParam ("eqAir", 0.20f);
            setParam ("compType", 1.0f); setParam ("compThresh", -17.0f); setParam ("compMix", 0.60f); setParam ("compScFilter", 1.0f);
            break;

        // =====================================================================
        // B. MODERN DRUMS & PERCUSSION (10..17)
        // =====================================================================
        case 10: // 10. Drums - Modern Pop/Rock OTT Punch + Metro Room
            setParam ("chainOrder", 2.0f); setParam ("source", 1.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("pairSpread", 1.15f); setParam ("roomAttack", 0.24f); setParam ("roomAirTail", 0.38f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.28f);
            setMics (0.0f, 0.18f, 0.95f, 0.0f, 0.50f, 0.42f, -0.74f, 0.82f, 0.36f, 0.74f, 0.82f, 0.36f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 6.0f); setParam ("eqLowFreq", 1.0f); setParam ("eqLow", 1.8f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.8f); setParam ("eqHighFreq", 2.0f); setParam ("eqHigh", 1.2f); setParam ("eqAir", 0.18f);
            setParam ("compType", 0.0f); setParam ("compThresh", -20.0f); setParam ("compMix", 0.32f); setParam ("compScFilter", 0.0f);
            setParam ("parCompOn", 1.0f); setParam ("parCompRoute", 1.0f); setParam ("parCompAmt", 0.38f);
            break;

        case 11: // 11. Drums - Dry Booth Tight Electronic Kit (VCA Glue)
            setParam ("chainOrder", 2.0f); setParam ("source", 1.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("mainStereo", 1.0f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.24f);
            setMics (0.0f, 0.16f, 1.0f, 0.0f, 0.36f, 0.30f, -0.52f, 0.70f, 0.16f, 0.52f, 0.70f, 0.16f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 0.0f); setParam ("eqLowFreq", 1.0f); setParam ("eqLow", 1.5f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.6f); setParam ("eqAir", 0.20f);
            setParam ("compType", 2.0f); setParam ("compThresh", -16.0f); setParam ("compMix", 0.80f);
            break;

        case 12: // 12. Drums - Stage Attack Big Glass Room (Snare Crack + Bloom)
            setParam ("chainOrder", 2.0f); setParam ("source", 1.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("roomAttack", 0.62f); setParam ("pairSpread", 1.26f); setParam ("roomAirTail", 0.54f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setMics (0.0f, 0.14f, 0.98f, 0.0f, 0.56f, 0.56f, -0.80f, 0.86f, 0.48f, 0.80f, 0.86f, 0.48f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 6.0f); setParam ("eqLowFreq", 1.0f); setParam ("eqLow", 1.6f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.5f);
            setParam ("compType", 2.0f); setParam ("compThresh", -15.5f); setParam ("compMix", 0.72f); setParam ("compScFilter", 1.0f);
            setParam ("parCompOn", 1.0f); setParam ("parCompRoute", 1.0f); setParam ("parCompAmt", 0.42f);
            break;

        case 13: // 13. Drums - Close Mic NY Crush + Clean Metro
            setParam ("chainOrder", 2.0f); setParam ("source", 1.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("roomAttack", 0.32f); setParam ("roomAirTail", 0.42f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.30f);
            setMics (0.0f, 0.16f, 0.98f, 0.0f, 0.52f, 0.36f, -0.72f, 0.80f, 0.30f, 0.72f, 0.80f, 0.30f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 6.0f); setParam ("eqLowFreq", 1.0f); setParam ("eqLow", 2.0f); setParam ("eqHighFreq", 2.0f); setParam ("eqHigh", 1.4f);
            setParam ("compType", 2.0f); setParam ("compThresh", -16.0f); setParam ("compMix", 0.65f);
            setParam ("parCompOn", 1.0f); setParam ("parCompRoute", 3.0f); setParam ("parCompAmt", 0.44f);
            break;

        case 14: // 14. Drums - Overhead / Perc Dimension D Silk
            setParam ("source", 1.0f); setParam ("room", 1.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("pairSpread", 1.28f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 0.0f);
            setMics (0.0f, 0.16f, 0.94f, 0.44f, 0.48f, 0.36f, -0.68f, 0.76f, 0.24f, 0.68f, 0.76f, 0.24f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 1.0f); setParam ("eqHpf", 110.0f); setParam ("eqHighFreq", 3.0f); setParam ("eqHigh", 1.4f); setParam ("eqAir", 0.28f);
            setParam ("compType", 1.0f); setParam ("compThresh", -16.0f); setParam ("compMix", 0.45f);
            break;

        case 15: // 15. Drums - Snare Modern Plate + Parallel Chamber Punch
            setParam ("source", 1.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("roomAttack", 0.45f); setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setMics (0.0f, 0.14f, 1.00f, 0.0f, 0.50f, 0.34f, -0.70f, 0.78f, 0.24f, 0.70f, 0.78f, 0.24f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 2.0f); setParam ("chamberMix", 0.28f); setParam ("chamberDecay", 0.64f); setParam ("chamberPreDelay", 26.0f);
            setParam ("parCompOn", 1.0f); setParam ("parCompRoute", 2.0f); setParam ("parCompAmt", 0.45f);
            setParam ("eqType", 6.0f); setParam ("eqHpf", 75.0f); setParam ("eqMidFreq", 2.0f); setParam ("eqMid", 1.8f); setParam ("eqAir", 0.22f);
            setParam ("compType", 2.0f); setParam ("compThresh", -16.0f); setParam ("compMix", 0.70f);
            break;

        case 16: // 16. Drums - Drum Bus Modern VCA Glue (Warm + Sculpted Room EQ)
            setParam ("chainOrder", 2.0f); setParam ("source", 1.0f); setParam ("room", 0.0f); setParam ("walls", 0.0f); setParam ("mainStereo", 1.0f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.22f);
            setMics (0.0f, 0.18f, 0.96f, 0.0f, 0.48f, 0.34f, -0.68f, 0.76f, 0.26f, 0.68f, 0.76f, 0.26f);
            setParam ("eqMic2On", 1.0f); setParam ("eqMic2Hpf", 140.0f); setParam ("eqMic2MidFreq", 0.0f); setParam ("eqMic2Mid", -2.4f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 1.0f); setParam ("eqLowFreq", 1.0f); setParam ("eqLow", 1.4f); setParam ("eqHighFreq", 2.0f); setParam ("eqHigh", 1.2f);
            setParam ("compType", 2.0f); setParam ("compThresh", -14.5f); setParam ("compMix", 0.85f); setParam ("compScFilter", 1.0f);
            break;

        case 17: // 17. Drums - 808 & Electronic Percussion (Line Direct + OTT)
            setParam ("source", 7.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("mainStereo", 1.0f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setParam ("preampCircuit", 3.0f); setParam ("glueDrive", 0.26f);
            setMics (0.0f, 0.12f, 1.02f, 0.0f, 0.34f, 0.24f, -0.58f, 0.68f, 0.16f, 0.58f, 0.68f, 0.16f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 5.0f); setParam ("eqLowFreq", 0.0f); setParam ("eqLow", 1.4f); setParam ("eqAir", 0.20f); setParam ("eqWeight", 0.42f);
            setParam ("compType", 0.0f); setParam ("compThresh", -19.0f); setParam ("compMix", 0.30f);
            break;

        // =====================================================================
        // C. SYNTHS, KEYS, PIANO & PADS (18..25)
        // =====================================================================
        case 18: // 18. Keys / Synth - Dimension D v2 + 3D Far Room
            setParam ("source", 2.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("pairSpread", 1.22f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 0.0f);
            setParam ("motionOn", 1.0f); setParam ("motionRouting", 0.0f); setParam ("motionMode", 1.0f); setParam ("motionRate", 0.32f); setParam ("motionDepth", 0.36f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.22f);
            setMics (0.0f, 0.24f, 0.92f, 0.44f, 0.58f, 0.44f, -0.72f, 0.82f, 0.32f, 0.72f, 0.82f, 0.32f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 3.0f); setParam ("chamberMix", 0.20f); setParam ("chamberDecay", 0.76f); setParam ("chamberPreDelay", 26.0f);
            setParam ("eqType", 1.0f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.2f); setParam ("eqHighFreq", 3.0f); setParam ("eqHigh", 1.4f); setParam ("eqAir", 0.28f);
            setParam ("compType", 1.0f); setParam ("compThresh", -15.0f); setParam ("compMix", 0.55f); setParam ("compScFilter", 1.0f);
            break;

        case 19: // 19. Synth Pad - Dimension + MicroShift Lush Shimmer
            setParam ("source", 7.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("pairSpread", 1.42f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 1.0f);
            setParam ("motionOn", 1.0f); setParam ("motionRouting", 1.0f); setParam ("motionMode", 1.0f); setParam ("motionRate", 0.44f); setParam ("motionDepth", 0.65f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.18f);
            setMics (0.0f, 0.28f, 0.80f, 0.65f, 0.78f, 0.48f, -0.78f, 0.76f, 0.38f, 0.78f, 0.76f, 0.38f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 3.0f); setParam ("chamberMix", 0.32f); setParam ("chamberDecay", 0.86f); setParam ("chamberPreDelay", 35.0f);
            setParam ("pulseOn", 1.0f); setParam ("pulseStage", 1.0f); setParam ("pulsePattern", 0.0f); setParam ("pulseDepth", 0.62f);
            setParam ("eqType", 2.0f); setParam ("eqHighFreq", 3.0f); setParam ("eqHigh", 1.5f); setParam ("eqAir", 0.36f);
            setParam ("compType", 0.0f); setParam ("compThresh", -16.0f); setParam ("compMix", 0.24f);
            break;

        case 20: // 20. Piano - Modern Pop Metro Glass Room
            setParam ("source", 2.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("roomAttack", 0.26f); setParam ("roomAirTail", 0.48f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.18f);
            setMics (0.0f, 0.20f, 0.94f, 0.0f, 0.54f, 0.40f, -0.74f, 0.80f, 0.32f, 0.74f, 0.80f, 0.32f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 2.0f); setParam ("chamberMix", 0.16f); setParam ("chamberDecay", 0.68f); setParam ("chamberPreDelay", 24.0f);
            setParam ("eqType", 1.0f); setParam ("eqHpf", 55.0f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.4f); setParam ("eqHighFreq", 3.0f); setParam ("eqHigh", 1.2f); setParam ("eqAir", 0.22f);
            setParam ("compType", 2.0f); setParam ("compThresh", -15.0f); setParam ("compMix", 0.60f);
            break;

        case 21: // 21. Keys / EP - Rhodes Warm Tube + Dim D v2
            setParam ("source", 7.0f); setParam ("room", 1.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("pairSpread", 1.24f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 0.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.30f);
            setMics (0.0f, 0.16f, 0.96f, 0.50f, 0.56f, 0.46f, -0.60f, 0.72f, 0.18f, 0.60f, 0.72f, 0.18f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 2.0f); setParam ("chamberMix", 0.16f); setParam ("chamberDecay", 0.60f); setParam ("chamberPreDelay", 22.0f);
            setParam ("eqType", 1.0f); setParam ("eqLowFreq", 2.0f); setParam ("eqLow", 1.4f); setParam ("eqHighFreq", 2.0f); setParam ("eqHigh", 1.2f);
            setParam ("compType", 1.0f); setParam ("compThresh", -16.0f); setParam ("compMix", 0.50f);
            break;

        case 22: // 22. Synth - Orbit AM+FM Dream Motion (Line Direct)
            setParam ("source", 7.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("motionOn", 1.0f); setParam ("motionRouting", 1.0f); setParam ("motionMode", 2.0f); setParam ("motionRate", 0.55f); setParam ("motionDepth", 0.62f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 1.0f);
            setMics (0.0f, 0.22f, 0.88f, 0.48f, 0.60f, 0.36f, -0.72f, 0.64f, 0.32f, 0.72f, 0.64f, 0.32f);
            setParam ("chamberOn", 1.0f); setParam ("delaySync", 1.0f); setParam ("chamberType", 5.0f); setParam ("chamberMix", 0.26f); setParam ("chamberDecay", 0.64f); setParam ("chamberPreDelay", 250.0f);
            setParam ("eqType", 2.0f); setParam ("eqAir", 0.30f);
            setParam ("compType", 1.0f); setParam ("compThresh", -15.0f); setParam ("compMix", 0.45f);
            break;

        case 23: // 23. Synth Pluck / Arp - Synced Ping-Pong 1/8D
            setParam ("source", 7.0f); setParam ("room", 1.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("roomAttack", 0.28f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 1.0f);
            setMics (0.0f, 0.16f, 0.98f, 0.0f, 0.44f, 0.22f, -0.60f, 0.32f, 0.26f, 0.60f, 0.32f, 0.26f);
            setParam ("chamberOn", 1.0f); setParam ("delaySync", 1.0f); setParam ("chamberType", 1.0f); setParam ("chamberMix", 0.28f); setParam ("chamberDecay", 0.62f); setParam ("chamberPreDelay", 250.0f);
            setParam ("eqType", 0.0f); setParam ("eqHpf", 95.0f); setParam ("eqAir", 0.26f);
            setParam ("compType", 0.0f); setParam ("compThresh", -17.0f); setParam ("compMix", 0.28f);
            break;

        case 24: // 24. Synth Lead - Wide Micro-Pan + EP-1 Cut
            setParam ("source", 7.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("motionOn", 1.0f); setParam ("motionRouting", 0.0f); setParam ("motionMode", 1.0f); setParam ("motionRate", 0.42f); setParam ("motionDepth", 0.48f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.36f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 1.0f);
            setMics (0.0f, 0.14f, 0.96f, 0.0f, 0.46f, 0.20f, -0.62f, 0.38f, 0.38f, 0.62f, 0.38f, 0.38f);
            setParam ("chamberOn", 1.0f); setParam ("delaySync", 1.0f); setParam ("chamberType", 5.0f); setParam ("chamberMix", 0.24f); setParam ("chamberDecay", 0.56f); setParam ("chamberPreDelay", 350.0f);
            setParam ("eqType", 2.0f); setParam ("eqHpf", 110.0f); setParam ("eqMidFreq", 3.0f); setParam ("eqMid", 1.4f); setParam ("eqAir", 0.30f);
            setParam ("compType", 0.0f); setParam ("compThresh", -17.0f); setParam ("compMix", 0.32f);
            break;

        case 25: // 25. Synth / Acoustic - Wet-Only Micro-Motion Space
            setParam ("source", 2.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("motionOn", 1.0f); setParam ("motionRouting", 2.0f); setParam ("motionMode", 1.0f); setParam ("motionRate", 0.30f); setParam ("motionDepth", 0.55f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 0.0f);
            setMics (0.0f, 0.20f, 0.94f, 0.42f, 0.54f, 0.38f, -0.74f, 0.80f, 0.36f, 0.74f, 0.80f, 0.36f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 3.0f); setParam ("chamberMix", 0.24f); setParam ("chamberDecay", 0.80f); setParam ("chamberPreDelay", 30.0f);
            setParam ("eqType", 1.0f); setParam ("eqAir", 0.24f);
            setParam ("compType", 2.0f); setParam ("compThresh", -15.0f); setParam ("compMix", 0.55f);
            break;

        // =====================================================================
        // D. GUITARS — CABS, NAM / LINE & FRFR (26..33)
        // =====================================================================
        case 26: // 26. Guitar - Cab Mono EP-1 Focus + Tight MicroShift
            setParam ("chainOrder", 2.0f); setParam ("source", 4.0f); setParam ("room", 1.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("pairSpread", 1.24f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 1.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.38f);
            setMics (0.05f, 0.14f, 1.02f, 0.0f, 0.38f, 0.22f, -0.45f, 0.28f, 0.30f, 0.45f, 0.28f, 0.30f);
            setParam ("chamberOn", 1.0f); setParam ("delaySync", 1.0f); setParam ("chamberType", 0.0f); setParam ("chamberMix", 0.14f); setParam ("chamberDecay", 0.40f); setParam ("chamberPreDelay", 150.0f);
            setParam ("eqType", 0.0f); setParam ("eqHpf", 80.0f); setParam ("eqMidFreq", 2.0f); setParam ("eqMid", 1.4f); setParam ("eqAir", 0.16f);
            setParam ("compType", 1.0f); setParam ("compThresh", -18.0f); setParam ("compMix", 0.55f); setParam ("compScFilter", 1.0f);
            break;

        case 27: // 27. Guitar - Stereo Cab Wall (Dim D + MicroShift + Ping-Pong)
            setParam ("chainOrder", 2.0f); setParam ("source", 5.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.30f); setParam ("pairSpread", 1.34f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 1.0f);
            setMics (0.0f, 0.20f, 0.94f, 0.48f, 0.60f, 0.34f, -0.76f, 0.64f, 0.42f, 0.76f, 0.64f, 0.42f);
            setParam ("chamberOn", 1.0f); setParam ("delaySync", 1.0f); setParam ("chamberType", 1.0f); setParam ("chamberMix", 0.20f); setParam ("chamberDecay", 0.54f); setParam ("chamberPreDelay", 250.0f);
            setParam ("eqType", 2.0f); setParam ("eqHpf", 80.0f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.6f); setParam ("eqAir", 0.24f);
            setParam ("compType", 1.0f); setParam ("compThresh", -16.0f); setParam ("compMix", 0.50f); setParam ("compScFilter", 1.0f);
            break;

        case 28: // 28. Guitar - NAM / Pedalboard Line Direct Modern Room
            setParam ("source", 7.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("roomAttack", 0.26f); setParam ("pairSpread", 1.24f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 1.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.26f);
            setMics (0.0f, 0.16f, 1.00f, 0.0f, 0.48f, 0.32f, -0.64f, 0.38f, 0.30f, 0.64f, 0.38f, 0.30f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 2.0f); setParam ("chamberMix", 0.14f); setParam ("chamberDecay", 0.56f); setParam ("chamberPreDelay", 20.0f);
            setParam ("eqType", 0.0f); setParam ("eqHpf", 75.0f); setParam ("eqAir", 0.16f);
            setParam ("compType", 1.0f); setParam ("compThresh", -16.0f); setParam ("compMix", 0.50f);
            break;

        case 29: // 29. Guitar - NAM / Modeler FRFR White 12" Dry Booth
            setParam ("chainOrder", 2.0f); setParam ("source", 8.0f); setParam ("monitorType", 0.0f); setParam ("room", 1.0f); setParam ("walls", 1.0f);
            setParam ("mainStereo", 0.0f); setParam ("roomDeMud", 1.0f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 1.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.28f);
            setMics (0.08f, 0.14f, 1.02f, -0.24f, 0.42f, 0.28f, -0.54f, 0.34f, 0.26f, 0.54f, 0.34f, 0.26f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 0.0f); setParam ("eqHpf", 75.0f); setParam ("eqMidFreq", 2.0f); setParam ("eqMid", 1.2f);
            setParam ("compType", 1.0f); setParam ("compThresh", -17.0f); setParam ("compMix", 0.55f);
            break;

        case 30: // 30. Guitar - Dual Stereo FRFR Rig (Metro / Glass)
            setParam ("chainOrder", 2.0f); setParam ("source", 8.0f); setParam ("monitorType", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f);
            setParam ("mainStereo", 1.0f); setParam ("roomDeMud", 1.0f); setParam ("pairSpread", 1.28f); setParam ("roomAttack", 0.24f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 0.0f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.22f);
            setMics (0.0f, 0.18f, 0.96f, 0.46f, 0.50f, 0.34f, -0.74f, 0.80f, 0.30f, 0.74f, 0.80f, 0.30f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 2.0f); setParam ("chamberMix", 0.16f); setParam ("chamberDecay", 0.62f); setParam ("chamberPreDelay", 24.0f);
            setParam ("eqType", 0.0f); setParam ("eqHpf", 78.0f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.4f);
            setParam ("compType", 2.0f); setParam ("compThresh", -15.5f); setParam ("compMix", 0.65f);
            break;

        case 31: // 31. Guitar - Clean Indie Chorus (Dimension D v2 + Modern Plate)
            setParam ("source", 4.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("pairSpread", 1.32f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 0.0f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.20f);
            setMics (0.0f, 0.16f, 0.96f, 0.58f, 0.64f, 0.50f, -0.70f, 0.78f, 0.22f, 0.70f, 0.78f, 0.22f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 2.0f); setParam ("chamberMix", 0.24f); setParam ("chamberDecay", 0.72f); setParam ("chamberPreDelay", 28.0f);
            setParam ("eqType", 2.0f); setParam ("eqHpf", 85.0f); setParam ("eqHighFreq", 2.0f); setParam ("eqHigh", 1.4f); setParam ("eqAir", 0.24f);
            setParam ("compType", 1.0f); setParam ("compThresh", -16.5f); setParam ("compMix", 0.55f);
            break;

        case 32: // 32. Guitar - Lead Solo Throw (Delay + Reverb Synced 1/4)
            setParam ("source", 4.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("pairSpread", 1.26f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 1.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.36f);
            setMics (0.0f, 0.14f, 0.98f, 0.0f, 0.46f, 0.20f, -0.58f, 0.44f, 0.36f, 0.58f, 0.44f, 0.36f);
            setParam ("chamberOn", 1.0f); setParam ("delaySync", 1.0f); setParam ("chamberType", 5.0f); setParam ("chamberMix", 0.28f); setParam ("chamberDecay", 0.62f); setParam ("chamberPreDelay", 350.0f);
            setParam ("eqType", 0.0f); setParam ("eqHpf", 88.0f); setParam ("eqMidFreq", 2.0f); setParam ("eqMid", 1.8f);
            setParam ("compType", 1.0f); setParam ("compThresh", -17.0f); setParam ("compMix", 0.50f);
            break;

        case 33: // 33. Guitar - High-Gain Tight Booth (Asymmetric MicroShift EQ)
            setParam ("chainOrder", 2.0f); setParam ("source", 8.0f); setParam ("monitorType", 0.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f);
            setParam ("roomDeMud", 1.0f); setParam ("pairSpread", 1.36f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 1.0f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.28f);
            setMics (0.04f, 0.12f, 1.02f, 0.0f, 0.32f, 0.18f, -0.62f, 0.24f, 0.34f, 0.62f, 0.30f, 0.34f);
            setParam ("eqMic3On", 1.0f); setParam ("eqMic3Hpf", 180.0f); setParam ("eqMic3HighFreq", 1.0f); setParam ("eqMic3High", -2.0f);
            setParam ("eqMic4On", 1.0f); setParam ("eqMic4Hpf", 180.0f); setParam ("eqMic4HighFreq", 2.0f); setParam ("eqMic4High",  1.2f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 6.0f); setParam ("eqHpf", 82.0f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.4f);
            setParam ("compType", 1.0f); setParam ("compThresh", -17.0f); setParam ("compMix", 0.45f);
            break;

        // =====================================================================
        // E. BASS, MONITORS, MIX BUS & AUX (34..40)
        // =====================================================================
        case 34: // 34. Bass - Modern Amp Rig (EP-1 + Clean Sub)
            setParam ("chainOrder", 2.0f); setParam ("source", 6.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("roomAirTail", 0.18f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 1.0f);
            setParam ("preampCircuit", 3.0f); setParam ("glueDrive", 0.36f);
            setMics (0.0f, 0.14f, 1.04f, 0.0f, 0.28f, 0.18f, -0.48f, 0.35f, 0.0f, 0.48f, 0.35f, 0.0f);
            setParam ("chamberOn", 0.0f);
            
            setParam ("eqType", 4.0f); setParam ("eqHpf", 32.0f); setParam ("eqLowFreq", 2.0f); setParam ("eqLow", 2.0f); setParam ("eqMidFreq", 1.0f); setParam ("eqMid", -1.4f); setParam ("eqWeight", 0.38f);
            setParam ("compType", 1.0f); setParam ("compThresh", -18.0f); setParam ("compMix", 0.80f); setParam ("compScFilter", 0.0f);
            break;

        case 35: // 35. Bass - Modern FRFR 15" Punch (Sub-Safe MicroShift)
            setParam ("chainOrder", 2.0f); setParam ("source", 8.0f); setParam ("monitorType", 1.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f);
            setParam ("roomDeMud", 1.0f); setParam ("pairSpread", 1.24f); setParam ("roomAirTail", 0.22f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 1.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.32f);
            setMics (0.0f, 0.14f, 1.04f, 0.0f, 0.32f, 0.16f, -0.52f, 0.32f, 0.22f, 0.52f, 0.32f, 0.22f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 0.0f); setParam ("eqHpf", 30.0f); setParam ("eqLowFreq", 1.0f); setParam ("eqLow", 1.4f); setParam ("eqMidFreq", 1.0f); setParam ("eqMid", 1.4f); setParam ("eqWeight", 0.45f);
            setParam ("compType", 1.0f); setParam ("compThresh", -18.0f); setParam ("compMix", 0.78f); setParam ("compScFilter", 0.0f);
            break;

        case 36: // 36. Bass - Synth Bass Wide Top (Line Direct + Dim D v2)
            setParam ("source", 7.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("mainStereo", 1.0f);
            setParam ("pairSpread", 1.32f);
            setParam ("mic2DimMode", 1.0f); setParam ("farShiftMode", 1.0f);
            setParam ("preampCircuit", 3.0f); setParam ("glueDrive", 0.26f);
            setMics (0.0f, 0.12f, 1.02f, 0.45f, 0.46f, 0.34f, -0.56f, 0.34f, 0.22f, 0.56f, 0.34f, 0.22f);
            setParam ("eqMic2On", 1.0f); setParam ("eqMic2Hpf", 260.0f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 0.0f); setParam ("eqHpf", 28.0f); setParam ("eqLowFreq", 0.0f); setParam ("eqLow", 1.2f); setParam ("eqWeight", 0.50f);
            setParam ("compType", 1.0f); setParam ("compThresh", -17.0f); setParam ("compMix", 0.65f);
            break;

        case 37: // 37. Monitors - Hi-Fi Reference Studio Re-Mic
            setParam ("chainOrder", 2.0f); setParam ("source", 3.0f); setParam ("monitorType", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setParam ("motionOn", 1.0f); setParam ("motionRouting", 2.0f); setParam ("motionMode", 0.0f); setParam ("motionRate", 0.25f); setParam ("motionDepth", 0.34f);
            setMics (0.0f, 0.22f, 0.96f, 0.0f, 0.52f, 0.34f, -0.66f, 0.80f, 0.26f, 0.66f, 0.80f, 0.26f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 2.0f); setParam ("chamberMix", 0.14f); setParam ("chamberPreDelay", 24.0f);
            setParam ("eqType", 1.0f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.2f); setParam ("eqHighFreq", 3.0f); setParam ("eqHigh", 1.0f); setParam ("eqAir", 0.20f);
            setParam ("compType", 2.0f); setParam ("compThresh", -14.0f); setParam ("compMix", 0.75f);
            break;

        case 38: // 38. Monitors - NS-10 Nearfield Studio Check
            setParam ("chainOrder", 2.0f); setParam ("source", 3.0f); setParam ("monitorType", 1.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("mainStereo", 1.0f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setMics (0.0f, 0.18f, 1.00f, 0.0f, 0.42f, 0.22f, -0.56f, 0.68f, 0.12f, 0.56f, 0.68f, 0.12f);
            setParam ("chamberOn", 0.0f); setParam ("eqOn", 0.0f); setParam ("compOn", 0.0f);
            break;

        case 39: // 39. Mix Bus - Modern VCA Glue + Fresh Air (Line Direct)
            setParam ("roomOn", 0.0f); setParam ("source", 7.0f); setParam ("mainStereo", 1.0f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.14f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 1.0f); setParam ("eqHpf", 28.0f); setParam ("eqLowFreq", 1.0f); setParam ("eqLow", 0.8f); setParam ("eqHighFreq", 3.0f); setParam ("eqHigh", 0.8f); setParam ("eqAir", 0.18f);
            setParam ("compType", 2.0f); setParam ("compThresh", -13.0f); setParam ("compMix", 0.85f); setParam ("compScFilter", 1.0f);
            break;

        case 40: // 40. Aux 100% Wet - Glass Hall Modern Reverb Bus
            setParam ("mode", 0.0f); setParam ("source", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f); setParam ("roomAirTail", 0.62f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setMics (0.0f, 0.18f, 0.0f, 0.0f, 0.62f, 0.56f, -0.80f, 0.86f, 0.60f, 0.80f, 0.86f, 0.60f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 3.0f); setParam ("chamberMix", 0.34f); setParam ("chamberDecay", 0.86f); setParam ("chamberPreDelay", 28.0f);
            setParam ("eqOn", 1.0f); setParam ("eqHpf", 150.0f); setParam ("eqMidFreq", 0.0f); setParam ("eqMid", -1.5f); setParam ("eqAir", 0.26f); setParam ("compOn", 0.0f);
            break;

        // =====================================================================
        // F. REFERENCE, AUDIOPHILE & TRANSLATION / LO-FI (41..44)
        // =====================================================================
        case 41: // 41. Reference - Audiophile Hi-End (B&W Towers Check)
            setParam ("chainOrder", 2.0f); setParam ("source", 3.0f); setParam ("monitorType", 2.0f);
            setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f); setParam ("phaseAlign", 1.0f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f); setParam ("roomAirTail", 0.44f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.10f);
            setMics (0.0f, 0.20f, 0.96f, 0.0f, 0.50f, 0.24f, -0.64f, 0.78f, 0.16f, 0.64f, 0.78f, 0.16f);
            setParam ("chamberOn", 0.0f); setParam ("eqOn", 0.0f); setParam ("compOn", 0.0f);
            break;

        case 42: // 42. Translation - Car Cabin SUV Mix Check
            setParam ("chainOrder", 2.0f); setParam ("source", 9.0f); setParam ("translationModel", 1.0f);
            setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("mainStereo", 1.0f); setParam ("phaseAlign", 1.0f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f); setParam ("glueDrive", 0.18f);
            setMics (0.0f, 0.16f, 1.00f, 0.0f, 0.34f, 0.16f, -0.50f, 0.62f, 0.0f, 0.50f, 0.62f, 0.0f);
            setParam ("chamberOn", 0.0f); setParam ("eqOn", 0.0f); setParam ("compOn", 0.0f);
            break;

        case 43: // 43. Translation - Vinyl 33 RPM Warm Lo-Fi (Subtle Crackle)
            setParam ("chainOrder", 2.0f); setParam ("source", 9.0f); setParam ("translationModel", 0.0f);
            setParam ("room", 1.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f); setParam ("phaseAlign", 1.0f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.28f);
            setMics (0.0f, 0.18f, 0.98f, 0.0f, 0.42f, 0.20f, -0.58f, 0.70f, 0.10f, 0.58f, 0.70f, 0.10f);
            setParam ("chamberOn", 0.0f); setParam ("eqOn", 0.0f); setParam ("compOn", 0.0f);
            break;

        case 44: // 44. Creative - Vintage AM Radio / Megaphone
            setParam ("chainOrder", 2.0f); setParam ("source", 9.0f); setParam ("translationModel", 5.0f);
            setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("mainStereo", 0.0f); setParam ("phaseAlign", 1.0f);
            setParam ("mic2DimMode", 0.0f); setParam ("farShiftMode", 0.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.36f);
            setMics (0.0f, 0.16f, 1.02f, 0.0f, 0.38f, 0.20f, -0.52f, 0.68f, 0.0f, 0.52f, 0.68f, 0.0f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 2.0f); setParam ("chamberMix", 0.14f); setParam ("chamberDecay", 0.48f); setParam ("chamberPreDelay", 22.0f);
            setParam ("eqOn", 0.0f); setParam ("compOn", 0.0f);
            break;

        default: break;
    }

    const int finalSrc = pSource != nullptr ? static_cast<int> (pSource->load (std::memory_order_relaxed)) : 0;
    sourceBox.setSelectedItemIndex (finalSrc, juce::dontSendNotification);
    updateMonitorBoxForSource (finalSrc);
    const auto eqSlotU = static_cast<size_t> (std::clamp (activeEqSlot, 0, 3));
    const int finalEq = pEqSlotType[eqSlotU] != nullptr ? static_cast<int> (pEqSlotType[eqSlotU]->load (std::memory_order_relaxed)) : 0;
    lastEqModelIdx = -1;
    updateEqFreqLabelsForModel (finalEq);
    updateStandModeLabels (pMic2DimMode != nullptr && pMic2DimMode->load (std::memory_order_relaxed) >= 0.5f,
                           pFarShiftMode != nullptr ? static_cast<int> (std::round (pFarShiftMode->load (std::memory_order_relaxed))) : 1);
    updateRightRackLabels (pChamberType != nullptr ? static_cast<int> (pChamberType->load (std::memory_order_relaxed)) : 0,
                           pDelaySync != nullptr && pDelaySync->load (std::memory_order_relaxed) >= 0.5f);
    audioProcessor.syncActiveMorphSnapshotFromLive();
}

void ShangriLabModernEditor::rebuildPresetMenu (const juce::String& selectPathOrEmpty, int selectFactoryIdx)
{
    static const juce::StringArray factoryNames {
        "01. Default - Blank Canvas",
        "02. Vocal - Pop Lead Pro (EP-1 + MicroShift + Delay+Rev)",
        "03. Vocal - Dry Booth Intimate (Dim D Silk + Plate)",
        "04. Vocal - Wide Chorus (MicroShift Asymmetric + Side EQ)",
        "05. Vocal - Modern R&B / Pop Silk (Dim D v2 + Glass Hall)",
        "06. Vocal - Stage Attack Bloom (Dry Front + Lush Room)",
        "07. Vocal - Upfront Rap / Urban (EP-1 Glue + Close Punch)",
        "08. Vocal - Backing Stack Super Wide (Mid-Carve MicroShift)",
        "09. Vocal - Pure Parallel Delay + Reverb (No Stage)",
        "10. Vocal - Tight AMS Doubler (Phase Free Micro-Slap)",
        "11. Drums - Modern Pop/Rock OTT Punch + Metro Room",
        "12. Drums - Dry Booth Tight Electronic Kit (VCA Glue)",
        "13. Drums - Stage Attack Big Glass Room (Snare Bloom)",
        "14. Drums - Close Mic NY Crush + Clean Metro",
        "15. Drums - Overhead / Perc Dimension D Silk",
        "16. Drums - Snare Modern Plate + Parallel Chamber Punch",
        "17. Drums - Drum Bus Modern VCA Glue (Sculpted Room EQ)",
        "18. Drums - 808 & Electronic Kit (Sub-Harmonic Bass + OTT)",
        "19. Keys / Synth - Dimension D v2 + 3D Far Room",
        "20. Synth Pad - Dimension + MicroShift Lush Shimmer",
        "21. Piano - Modern Pop Metro Glass Room",
        "22. Keys / EP - Rhodes Warm EP-1 + Dim D v2",
        "23. Synth - Orbit AM+FM Dream Motion (Line Direct)",
        "24. Synth Pluck / Arp - Synced Ping-Pong 1/8D",
        "25. Synth Lead - Wide Micro-Pan + EP-1 Cut",
        "26. Synth / Acoustic - Wet-Only Micro-Motion Space",
        "27. Guitar - Cab Mono EP-1 Focus + Tight MicroShift",
        "28. Guitar - Stereo Cab Wall (Dim D + MicroShift + PP)",
        "29. Guitar - NAM / Pedalboard Line Direct Modern Room",
        "30. Guitar - NAM / Modeler FRFR White 12\" Dry Booth",
        "31. Guitar - Dual Stereo FRFR Rig (Metro / Glass)",
        "32. Guitar - Clean Indie Chorus (Dim D v2 + Plate)",
        "33. Guitar - Lead Solo Throw (Delay + Reverb 1/4)",
        "34. Guitar - High-Gain Tight Booth (Asymmetric Side EQ)",
        "35. Bass - Modern Amp Rig (Sub-Harmonic Bass)",
        "36. Bass - Modern FRFR 15\" Punch (Sub-Safe MicroShift)",
        "37. Bass - Synth Bass Wide Top (Sub-Harmonic + Dim D)",
        "38. Monitors - Hi-Fi Reference Studio Re-Mic",
        "39. Monitors - NS-10 Nearfield Studio Check",
        "40. Mix Bus - Modern VCA Glue + Fresh Air (Line Direct)",
        "41. Aux 100% Wet - Glass Hall Modern Reverb Bus",
        "42. Reference - Audiophile Hi-End (B&W Towers)",
        "43. Translation - Car Cabin SUV Mix Check",
        "44. Translation - Vinyl 33 RPM Warm Lo-Fi",
        "45. Creative - Vintage AM Radio / Megaphone"
    };

    presetEntries.clear();
    presetBox.clear (juce::dontSendNotification);

    presetBox.addSectionHeading ("FACTORY (45)");
    for (int i = 0; i < factoryNames.size(); ++i)
    {
        const int id = i + 1;
        presetBox.addItem (factoryNames[i], id);
        PresetEntry e;
        e.menuId      = id;
        e.isFactory   = true;
        e.factoryIdx  = i;
        e.bankName    = "Factory";
        e.displayName = factoryNames[i];
        presetEntries.push_back (e);
    }

    int nextId = 100;
    const auto rootDir = ShangriLabModernProcessor::getPresetsRootFolder();
    if (rootDir.isDirectory())
    {
        juce::Array<juce::File> rootFiles;
        rootDir.findChildFiles (rootFiles, juce::File::findFiles, false, "*.shpreset;*.xml");
        rootFiles.sort();
        if (! rootFiles.isEmpty())
        {
            presetBox.addSeparator();
            presetBox.addSectionHeading ("CUSTOM");
            for (const auto& f : rootFiles)
            {
                const int id = nextId++;
                const auto name = f.getFileNameWithoutExtension();
                presetBox.addItem (name, id);
                PresetEntry e;
                e.menuId      = id;
                e.isFactory   = false;
                e.bankName    = "Custom";
                e.displayName = name;
                e.file        = f;
                presetEntries.push_back (e);
            }
        }

        juce::Array<juce::File> bankDirs;
        rootDir.findChildFiles (bankDirs, juce::File::findDirectories, false);
        bankDirs.sort();

        std::vector<juce::File> orderedDirs;
        for (const auto& d : bankDirs)
            if (d.getFileName().equalsIgnoreCase ("User"))
                orderedDirs.push_back (d);
        for (const auto& d : bankDirs)
            if (! d.getFileName().equalsIgnoreCase ("User"))
                orderedDirs.push_back (d);

        for (const auto& dir : orderedDirs)
        {
            juce::Array<juce::File> files;
            dir.findChildFiles (files, juce::File::findFiles, false, "*.shpreset;*.xml");
            files.sort();
            if (files.isEmpty()) continue;

            presetBox.addSeparator();
            presetBox.addSectionHeading (dir.getFileName().toUpperCase());
            for (const auto& f : files)
            {
                const int id = nextId++;
                const auto name = f.getFileNameWithoutExtension();
                presetBox.addItem ("[" + dir.getFileName() + "] " + name, id);
                PresetEntry e;
                e.menuId      = id;
                e.isFactory   = false;
                e.bankName    = dir.getFileName();
                e.displayName = name;
                e.file        = f;
                presetEntries.push_back (e);
            }
        }
    }

    int targetMenuId = 1;
    bool matched = false;
    if (selectPathOrEmpty.isNotEmpty())
    {
        for (const auto& e : presetEntries)
        {
            if (! e.isFactory && e.file.getFullPathName() == selectPathOrEmpty)
            {
                targetMenuId = e.menuId;
                matched = true;
                break;
            }
        }
    }
    if (! matched && selectFactoryIdx >= 0 && selectFactoryIdx < factoryNames.size())
        targetMenuId = selectFactoryIdx + 1;

    activePresetMenuId = targetMenuId;
    presetBox.setSelectedId (targetMenuId, juce::dontSendNotification);
}

void ShangriLabModernEditor::syncPresetBoxSelectionOnly (const juce::String& selectPathOrEmpty, int selectFactoryIdx)
{
    if (presetEntries.empty())
    {
        rebuildPresetMenu (selectPathOrEmpty, selectFactoryIdx);
        return;
    }

    int targetMenuId = 1;
    bool matched = false;
    if (selectPathOrEmpty.isNotEmpty())
    {
        for (const auto& e : presetEntries)
        {
            if (! e.isFactory && e.file.getFullPathName() == selectPathOrEmpty)
            {
                targetMenuId = e.menuId;
                matched = true;
                break;
            }
        }
    }
    if (! matched && selectFactoryIdx >= 0 && selectFactoryIdx < 44)
        targetMenuId = selectFactoryIdx + 1;

    activePresetMenuId = targetMenuId;
    presetBox.setSelectedId (targetMenuId, juce::dontSendNotification);
}

void ShangriLabModernEditor::selectPresetByMenuId (int menuId)
{
    for (const auto& e : presetEntries)
    {
        if (e.menuId != menuId) continue;

        activePresetMenuId = menuId;
        if (e.isFactory)
        {
            audioProcessor.apvts.state.setProperty ("currentPreset", e.factoryIdx, nullptr);
            audioProcessor.apvts.state.removeProperty ("currentPresetPath", nullptr);
            applyFactoryPreset (e.factoryIdx);
        }
        else if (e.file.existsAsFile())
        {
            if (audioProcessor.loadPresetFromFile (e.file, ioLockBtn.getToggleState()))
            {
                lastStateRevision = audioProcessor.getStateRevision();
                const int finalSrc = pSource != nullptr ? static_cast<int> (pSource->load (std::memory_order_relaxed)) : 0;
                updateMonitorBoxForSource (finalSrc);
                updateStandModeLabels (pMic2DimMode != nullptr && pMic2DimMode->load (std::memory_order_relaxed) >= 0.5f,
                                       pFarShiftMode != nullptr ? static_cast<int> (std::round (pFarShiftMode->load (std::memory_order_relaxed))) : 1);
                updateRightRackLabels (pChamberType != nullptr ? static_cast<int> (pChamberType->load (std::memory_order_relaxed)) : 0,
                                       pDelaySync != nullptr && pDelaySync->load (std::memory_order_relaxed) >= 0.5f);
                updateUndoRedoButtonsUI();
                roomPad.invalidateStage();
            }
        }
        return;
    }
}

void ShangriLabModernEditor::stepPreset (int delta)
{
    if (presetEntries.empty()) return;
    int curPos = 0;
    for (size_t i = 0; i < presetEntries.size(); ++i)
    {
        if (presetEntries[i].menuId == activePresetMenuId)
        {
            curPos = static_cast<int> (i);
            break;
        }
    }
    const int n = static_cast<int> (presetEntries.size());
    const int nextPos = (curPos + delta + n) % n;
    const int nextId = presetEntries[static_cast<size_t> (nextPos)].menuId;
    presetBox.setSelectedId (nextId, juce::sendNotificationSync);
}

void ShangriLabModernEditor::showPresetPackMenu()
{
    bool canDeleteCurrent = false;
    juce::File currentUserFile;
    for (const auto& e : presetEntries)
    {
        if (e.menuId == activePresetMenuId && ! e.isFactory && e.file.existsAsFile())
        {
            canDeleteCurrent = true;
            currentUserFile = e.file;
            break;
        }
    }

    juce::PopupMenu menu;
    menu.addItem (1, "Save Preset As (.shpreset)...");
    menu.addItem (2, "Import Preset Pack (.zip / .shpreset)...");
    menu.addSeparator();
    menu.addItem (3, "Delete Current User Preset", canDeleteCurrent);
    menu.addItem (4, "Refresh Banks");
    menu.addItem (5, "Open Presets Folder in Finder");

    menu.showMenuAsync (juce::PopupMenu::Options().withTargetComponent (&presetMenuBtn),
                        [this, currentUserFile] (int result)
    {
        if (result == 1)      openSavePresetDialog();
        else if (result == 2) openImportPackDialog();
        else if (result == 3 && currentUserFile.existsAsFile())
        {
            currentUserFile.moveToTrash();
            audioProcessor.apvts.state.removeProperty ("currentPresetPath", nullptr);
            rebuildPresetMenu ({}, static_cast<int> (audioProcessor.apvts.state.getProperty ("currentPreset", 0)));
        }
        else if (result == 4)
        {
            rebuildPresetMenu (audioProcessor.apvts.state.getProperty ("currentPresetPath").toString(),
                               static_cast<int> (audioProcessor.apvts.state.getProperty ("currentPreset", 0)));
        }
        else if (result == 5)
        {
            auto dir = ShangriLabModernProcessor::getPresetsRootFolder().getChildFile ("User");
            dir.createDirectory();
            dir.getParentDirectory().revealToUser();
        }
    });
}

void ShangriLabModernEditor::openSavePresetDialog()
{
    auto userDir = ShangriLabModernProcessor::getPresetsRootFolder().getChildFile ("User");
    userDir.createDirectory();
    auto defaultFile = userDir.getChildFile ("My Shangri-Lab Moderna Preset.shpreset");

    fileChooser = std::make_unique<juce::FileChooser> ("Save Shangri-Lab Moderna Preset (.shpreset)", defaultFile, "*.shpreset");
    auto flags = juce::FileBrowserComponent::saveMode
               | juce::FileBrowserComponent::canSelectFiles
               | juce::FileBrowserComponent::warnAboutOverwriting;

    fileChooser->launchAsync (flags, [this] (const juce::FileChooser& fc)
    {
        auto target = fc.getResult();
        if (target == juce::File()) return;
        if (! target.hasFileExtension (".shpreset"))
            target = target.withFileExtension (".shpreset");

        if (audioProcessor.savePresetToFile (target))
        {
            audioProcessor.apvts.state.setProperty ("currentPresetPath", target.getFullPathName(), nullptr);
            rebuildPresetMenu (target.getFullPathName(), -1);
        }
    });
}

void ShangriLabModernEditor::openImportPackDialog()
{
    fileChooser = std::make_unique<juce::FileChooser> ("Import Preset Pack (.zip or .shpreset)", juce::File{}, "*.zip;*.shpreset");
    auto flags = juce::FileBrowserComponent::openMode
               | juce::FileBrowserComponent::canSelectFiles
               | juce::FileBrowserComponent::canSelectMultipleItems;

    fileChooser->launchAsync (flags, [this] (const juce::FileChooser& fc)
    {
        const auto results = fc.getResults();
        if (results.isEmpty()) return;

        auto rootDir = ShangriLabModernProcessor::getPresetsRootFolder();
        rootDir.createDirectory();
        juce::String firstImportedPath;

        for (const auto& f : results)
        {
            if (! f.existsAsFile()) continue;

            if (f.hasFileExtension (".zip"))
            {
                juce::ZipFile zip (f);
                auto bankDir = rootDir.getChildFile (f.getFileNameWithoutExtension());
                bankDir.createDirectory();

                for (int i = 0; i < zip.getNumEntries(); ++i)
                {
                    if (const auto* entry = zip.getEntry (i))
                    {
                        if (entry->isSymbolicLink || entry->filename.endsWithChar ('/')) continue;
                        if (entry->filename.contains ("__MACOSX") || entry->filename.startsWithChar ('.')) continue;

                        const juce::String rawName  = entry->filename.replaceCharacter ('\\', '/');
                        const juce::String safeName = rawName.fromLastOccurrenceOf ("/", false, false);
                        if (safeName.isEmpty() || safeName.startsWithChar ('.')) continue;
                        if (! safeName.endsWithIgnoreCase (".shpreset") && ! safeName.endsWithIgnoreCase (".xml"))
                            continue;

                        auto destFile = bankDir.getChildFile (safeName);
                        if (auto stream = std::unique_ptr<juce::InputStream> (zip.createStreamForEntry (i)))
                        {
                            destFile.deleteFile();
                            if (auto out = destFile.createOutputStream())
                            {
                                out->writeFromInputStream (*stream, -1);
                                out->flush();
                                if (firstImportedPath.isEmpty())
                                    firstImportedPath = destFile.getFullPathName();
                            }
                        }
                    }
                }
            }
            else if (f.hasFileExtension (".shpreset") || f.hasFileExtension (".xml"))
            {
                auto userDir = rootDir.getChildFile ("User");
                userDir.createDirectory();
                auto destFile = userDir.getChildFile (f.getFileName());
                if (f.copyFileTo (destFile) && firstImportedPath.isEmpty())
                    firstImportedPath = destFile.getFullPathName();
            }
        }

        rebuildPresetMenu (firstImportedPath.isNotEmpty()
                               ? firstImportedPath
                               : audioProcessor.apvts.state.getProperty ("currentPresetPath").toString(),
                           static_cast<int> (audioProcessor.apvts.state.getProperty ("currentPreset", 0)));
    });
}

void ShangriLabModernEditor::updateAbButtonsUI()
{
    lastAbSlotUi = audioProcessor.getActiveAbSlot();
    abABtn.setToggleState (lastAbSlotUi == 0, juce::dontSendNotification);
    abBBtn.setToggleState (lastAbSlotUi == 1, juce::dontSendNotification);
    abCopyBtn.setButtonText (lastAbSlotUi == 0 ? "A>B" : "B>A");
}

void ShangriLabModernEditor::updateUndoRedoButtonsUI()
{
    lastCanUndo = audioProcessor.canUndo();
    lastCanRedo = audioProcessor.canRedo();
    undoBtn.setEnabled (lastCanUndo);
    redoBtn.setEnabled (lastCanRedo);
    undoBtn.repaint();
    redoBtn.repaint();
}

void ShangriLabModernEditor::openIRFileChooser()
{
    fileChooser = std::make_unique<juce::FileChooser> ("Select Studio or Reverb IR (.wav)", juce::File{}, "*.wav;*.aiff;*.aif");
    auto flags = juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles;

    fileChooser->launchAsync (flags, [this] (const juce::FileChooser& fc)
    {
        auto file = fc.getResult();
        if (file.existsAsFile())
        {
            audioProcessor.loadCustomIR (file);
            lastIrName = audioProcessor.getLoadedIRName();
            irNameLbl.setText (lastIrName, juce::dontSendNotification);
            chamberBox.setSelectedItemIndex (4, juce::sendNotification);
        }
    });
}

void ShangriLabModernEditor::setupKnob (juce::Slider& slider, juce::Label& label, const juce::String& text, bool onLightPanel, int dragSensitivityPx)
{
    slider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
    slider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 56, 15);
    slider.setNumDecimalPlacesToDisplay (2);
    slider.setMouseDragSensitivity (std::max (160, dragSensitivityPx));
    slider.setVelocityBasedMode (false);
    // Cifras limpias y flotantes sin caja pesada (paridad visual Studios & Live!)
    slider.setColour (juce::Slider::textBoxBackgroundColourId, juce::Colours::transparentBlack);
    slider.setColour (juce::Slider::textBoxOutlineColourId,    juce::Colours::transparentBlack);
    slider.setColour (juce::Slider::textBoxTextColourId,
                      onLightPanel ? juce::Colour (0xff121821) : juce::Colour (0xffd8e6f4));
    canvasRoot.addAndMakeVisible (slider);

    label.setText (text, juce::dontSendNotification);
    label.setJustificationType (juce::Justification::centred);
    label.setColour (juce::Label::textColourId, onLightPanel ? juce::Colour (0xff151a22) : juce::Colour (0xff90d8ff));
    label.setFont (juce::Font (juce::FontOptions (8.8f).withStyle ("Bold")));
    canvasRoot.addAndMakeVisible (label);
}

void ShangriLabModernEditor::setupStandKnob (juce::Slider& slider, juce::TextButton& selectBtn, const juce::String& text, int standIdx)
{
    slider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
    slider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 54, 14);
    slider.setNumDecimalPlacesToDisplay (2);
    slider.setMouseDragSensitivity (350);
    slider.setVelocityBasedMode (false);
    slider.setColour (juce::Slider::textBoxBackgroundColourId, juce::Colours::transparentBlack);
    slider.setColour (juce::Slider::textBoxOutlineColourId,    juce::Colours::transparentBlack);
    slider.setColour (juce::Slider::textBoxTextColourId,       juce::Colour (0xffd8e6f4));
    slider.onDragStart = [this, standIdx] { roomPad.setSelectedStand (standIdx); };
    canvasRoot.addAndMakeVisible (slider);

    selectBtn.setButtonText (text);
    selectBtn.setClickingTogglesState (false);
    selectBtn.getProperties().set ("consoleKeycap", true);
    selectBtn.setColour (juce::TextButton::textColourOnId,  juce::Colour (0xfff0f9ff));
    selectBtn.setColour (juce::TextButton::textColourOffId, juce::Colour (0xffa2b6cc));
    selectBtn.onClick = [this, standIdx] { roomPad.setSelectedStand (standIdx); };
    canvasRoot.addAndMakeVisible (selectBtn);
}

void ShangriLabModernEditor::setupCombo (juce::ComboBox& box, const juce::StringArray& items, juce::Label& label, const juce::String& text, bool onLightPanel)
{
    box.addItemList (items, 1);
    canvasRoot.addAndMakeVisible (box);

    label.setText (text, juce::dontSendNotification);
    label.setJustificationType (juce::Justification::centredLeft);
    label.setColour (juce::Label::textColourId, onLightPanel ? juce::Colour (0xff181e27) : juce::Colour (0xffb5c7db));
    label.setFont (juce::Font (juce::FontOptions (8.8f).withStyle ("Bold")));
    canvasRoot.addAndMakeVisible (label);
}

void ShangriLabModernEditor::paint (juce::Graphics& g)
{
    g.fillAll (juce::Colour (0xff0e1218));
}

void ShangriLabModernEditor::setViewMode (ModernViewMode nextMode)
{
    if (viewMode == nextMode) return;
    const bool wasRack = (viewMode == ModernViewMode::Rack);
    viewMode = nextMode;
    const bool isRack = (viewMode == ModernViewMode::Rack);

    if (isRack && activeEqSlot != 0)
        setActiveEqSlot (0);

    updateViewModeButtonsUI();
    updateRackStageStatusUI();

    const int logH = isRack ? 470 : 790;

    (void) assets->getOrCreateEditorBg (1260, logH, viewMode);
    canvasRoot.setBounds (0, 0, 1260, logH);
    layoutControls();

    if (wasRack != isRack)
    {
        const juce::ScopedValueSetter<bool> switchGuard (isSwitchingViewMode, true);
        const float sc = std::clamp (uiScaleDirty ? pendingUiScale : lastSavedUiScale, 0.75f, 1.35f);
        const int targetW = static_cast<int> (std::round (1260.0f * sc));
        const int targetH = static_cast<int> (std::round (static_cast<float> (logH) * sc));

        canvasRoot.setTransform (juce::AffineTransform::scale (sc));

        if (auto* c = getConstrainer())
            c->setFixedAspectRatio (0.0);
        setResizeLimits (945, static_cast<int> (std::round (logH * 0.75f)),
                         1701, static_cast<int> (std::round (logH * 1.35f)));
        setSize (targetW, targetH);
        if (auto* c = getConstrainer())
            c->setFixedAspectRatio (1260.0 / static_cast<double> (logH));
    }

    repaint();
    canvasRoot.repaint();
}

void ShangriLabModernEditor::updateViewModeButtonsUI()
{
    viewRackBtn.setToggleState   (viewMode == ModernViewMode::Rack,   juce::dontSendNotification);
    viewStudioBtn.setToggleState (viewMode == ModernViewMode::Studio, juce::dontSendNotification);
    viewStageBtn.setToggleState  (viewMode == ModernViewMode::Stage,  juce::dontSendNotification);
}

void ShangriLabModernEditor::updateRackStageStatusUI()
{
    lastRoomOnUi  = (pRoomOn == nullptr) || (pRoomOn->load (std::memory_order_relaxed) >= 0.5f);
    lastRoomIdxUi = pRoom != nullptr ? std::clamp (static_cast<int> (pRoom->load (std::memory_order_relaxed)), 0, 1) : 0;
    rackStageBtn.setToggleState (lastRoomOnUi, juce::dontSendNotification);
    rackStageBtn.setButtonText  (lastRoomOnUi ? (lastRoomIdxUi == 0 ? "STAGE ON: METRO" : "STAGE ON: BOOTH")
                                              : "STAGE: BYPASSED");
}

void ShangriLabModernEditor::resized()
{
    const float scaleX = static_cast<float> (getWidth()) / 1260.0f;
    const float scale  = std::clamp (scaleX, 0.75f, 1.35f);
    const float offX   = std::max (0.0f, (static_cast<float> (getWidth()) - 1260.0f * scale) * 0.5f);
    canvasRoot.setTransform (juce::AffineTransform::scale (scale).translated (offX, 0.0f));

    if (! isSwitchingViewMode && std::abs (scale - pendingUiScale) > 0.003f)
    {
        pendingUiScale = scale;
        uiScaleDirty   = true;
    }
}

void ShangriLabModernEditor::layoutControls()
{
    modeLbl.setBounds       (382, 10, 118, 13); modeBox.setBounds       (382, 25, 122, 25);
    chainLbl.setBounds      (512, 10, 160, 13); chainBox.setBounds      (512, 25, 168, 25);
    phaseAlignBtn.setBounds (688, 9,  112, 23);
    phaseInvBtn.setBounds   (688, 36, 112, 23);
    vuMeter.setBounds       (812, 6,  312, 56);
    vuModeBtn.setBounds     (1134, 20, 94, 26);

    presetLbl.setBounds     (24,  73, 44,  22);
    prevPresetBtn.setBounds (70,  73, 20,  22);
    presetBox.setBounds     (92,  73, 166, 22);
    nextPresetBtn.setBounds (260, 73, 20,  22);
    presetMenuBtn.setBounds (284, 73, 40,  22);

    abABtn.setBounds        (334, 73, 21,  22);
    morphBar.setBounds      (358, 73, 98,  22);
    abBBtn.setBounds        (459, 73, 21,  22);
    abCopyBtn.setBounds     (483, 73, 38,  22);
    morphGlideBtn.setBounds (524, 73, 54,  22);

    undoBtn.setBounds       (584, 73, 21,  22);
    redoBtn.setBounds       (607, 73, 21,  22);

    snapCenterBtn.setBounds (638, 73, 90,  22);
    link34Btn.setBounds     (733, 73, 71,  22);
    centerSelBtn.setBounds  (809, 73, 79,  22);
    rackStageBtn.setBounds  (638, 73, 168, 22);

    hqModeBtn.setBounds     (902,  73, 118, 22);
    tipsBtn.setBounds       (1026, 73, 66,  22);
    viewRackBtn.setBounds   (1098, 73, 42,  22);
    viewStudioBtn.setBounds (1142, 73, 48,  22);
    viewStageBtn.setBounds  (1192, 73, 44,  22);

    const bool isRack   = (viewMode == ModernViewMode::Rack);
    const bool isStage  = (viewMode == ModernViewMode::Stage);
    const bool isStudio = (viewMode == ModernViewMode::Studio);

    snapCenterBtn.setVisible (! isRack);
    link34Btn.setVisible     (! isRack);
    centerSelBtn.setVisible  (! isRack);
    rackStageBtn.setVisible  (isRack);

    for (auto* c : std::initializer_list<juce::Component*> {
        &roomPad, &roomDeMudBtn, &mainStereoBtn, &roomOnBtn,
        &mic1SelBtn, &mic1GainSlider, &solo1Btn,
        &mic2SelBtn, &mic2GainSlider, &solo2Btn, &mic2DimBtn,
        &mic3SelBtn, &mic3GainSlider, &solo3Btn,
        &mic4SelBtn, &mic4GainSlider, &solo4Btn, &farShiftBtn,
        &pairWidthLbl, &pairWidthSlider, &stageAttackLbl, &stageAttackSlider, &airTailLbl, &airTailSlider
    })
    {
        c->setVisible (! isRack);
    }

    for (auto* c : std::initializer_list<juce::Component*> {
        &motionOnBtn, &preampBox, &inGainLbl, &inGainSlider, &glueDriveLbl, &glueDriveSlider,
        &eqOnBtn, &eqTypeBox, &eqHpfKnob, &eqLowDualKnob, &eqMidDualKnob, &eqHighDualKnob,
        &airTabBtn, &weightTabBtn, &eqAirLbl, &eqAirSlider, &airWeightBadge,
        &compOnBtn, &parCompOnBtn, &compBox, &compThreshLbl, &compThreshSlider, &compMixLbl, &compMixSlider,
        &chamberOnBtn, &delaySyncBtn, &chamberBox, &pulseOnBtn, &chMixLbl, &chMixSlider, &chDecayLbl, &chDecaySlider,
        &outGainLbl, &outGainSlider, &monoCheckBtn, &ioLockBtn
    })
    {
        c->setVisible (! isStage);
    }

    for (auto* c : std::initializer_list<juce::Component*> {
        &motionRouteLbl, &motionRouteBox, &motionModeLbl, &motionModeBox,
        &motionRateLbl, &motionRateSlider, &motionDepthLbl, &motionDepthSlider,
        &preampLbl, &sourceLbl, &monitorLbl, &roomLbl, &wallsLbl,
        &chamberLbl, &loadIRBtn, &irNameLbl, &chPreLbl, &chPreSlider, &chWidthLbl, &chWidthSlider,
        &pulseStageBtn, &pulsePatternLbl, &pulsePatternBox, &pulseScope, &pulseDepthLbl, &pulseDepthSlider,
        &eqSlotMainBtn, &eqSlotMic2Btn, &eqSlotMic3Btn, &eqSlotMic4Btn, &eqSlotInfoLbl, &eqTypeLbl,
        &compLbl, &compScLinkBtn, &compScFiltBtn, &parAmtLbl, &parAmtSlider, &parRouteLbl, &parRouteBox
    })
    {
        c->setVisible (isStudio);
    }

    for (auto* c : std::initializer_list<juce::Component*> { &sourceBox, &monitorBox, &roomBox, &wallsBox })
        c->setVisible (! isRack);

    if (isRack)
    {
        pulseOnBtn.setButtonText ("PULSE");

        motionOnBtn.setBounds    (36,  142, 154, 20);
        preampBox.setBounds      (36,  170, 154, 23);
        inGainLbl.setBounds      (65,  212, 96,  12); inGainSlider.setBounds    (75,  226, 76, 88);
        glueDriveLbl.setBounds   (65,  328, 96,  12); glueDriveSlider.setBounds (75,  342, 76, 88);

        eqOnBtn.setBounds        (224, 142, 76,  20);
        eqTypeBox.setBounds      (332, 166, 260, 24);
        eqHpfKnob.setBounds      (218, 214, 104, 178);
        eqLowDualKnob.setBounds  (322, 214, 104, 178);
        eqMidDualKnob.setBounds  (426, 214, 104, 178);
        eqHighDualKnob.setBounds (530, 214, 104, 178);

        airTabBtn.setBounds      (639, 216, 34,  19);
        weightTabBtn.setBounds   (675, 216, 34,  19);
        eqAirLbl.setBounds       (639, 244, 70,  12);
        eqAirSlider.setBounds    (641, 258, 66,  84);
        airWeightBadge.setBounds (639, 356, 70,  18);

        compOnBtn.setBounds      (736, 142, 76,  20);
        parCompOnBtn.setBounds   (818, 142, 78,  20);
        compBox.setBounds        (736, 170, 160, 23);
        compThreshLbl.setBounds  (768, 212, 96,  12); compThreshSlider.setBounds (778, 226, 76, 88);
        compMixLbl.setBounds     (768, 328, 96,  12); compMixSlider.setBounds    (778, 342, 76, 88);

        chamberOnBtn.setBounds   (928,  142, 46,  20);
        delaySyncBtn.setBounds   (978,  142, 54,  20);
        pulseOnBtn.setBounds     (1036, 142, 56,  20);
        chamberBox.setBounds     (928,  170, 164, 23);
        chMixLbl.setBounds       (962,  212, 96,  12); chMixSlider.setBounds      (972, 226, 76, 88);
        chDecayLbl.setBounds     (952,  328, 116, 12); chDecaySlider.setBounds    (972, 342, 76, 88);

        outGainLbl.setBounds     (1130, 206, 88,  12); outGainSlider.setBounds    (1131, 220, 86, 100);
        monoCheckBtn.setBounds   (1122, 370, 104, 22);
        ioLockBtn.setBounds      (1122, 400, 104, 22);
        return;
    }

    pulseOnBtn.setButtonText ("ON");

    if (isStage)
    {
        sourceBox.setBounds      (184, 113, 124, 20);
        monitorBox.setBounds     (314, 113, 124, 20);
        roomBox.setBounds        (444, 113, 112, 20);
        wallsBox.setBounds       (562, 113, 122, 20);

        roomDeMudBtn.setBounds   (928,  113, 80,  20);
        mainStereoBtn.setBounds  (1016, 113, 114, 20);
        roomOnBtn.setBounds      (1138, 113, 86,  20);
        roomPad.setBounds        (36,   138, 1188, 534);

        const int yBtn = 678, yKnb = 698;
        mic1SelBtn.setBounds     (72,   yBtn, 76, 17); mic1GainSlider.setBounds    (76,   yKnb, 68, 68); solo1Btn.setBounds (146, yKnb + 18, 22, 22);
        mic2SelBtn.setBounds     (228,  yBtn, 76, 17); mic2GainSlider.setBounds    (232,  yKnb, 68, 68); solo2Btn.setBounds (302, yKnb + 8,  22, 20); mic2DimBtn.setBounds  (302, yKnb + 32, 22, 20);
        mic3SelBtn.setBounds     (384,  yBtn, 76, 17); mic3GainSlider.setBounds    (388,  yKnb, 68, 68); solo3Btn.setBounds (458, yKnb + 18, 22, 22);
        mic4SelBtn.setBounds     (540,  yBtn, 76, 17); mic4GainSlider.setBounds    (544,  yKnb, 68, 68); solo4Btn.setBounds (614, yKnb + 8,  22, 20); farShiftBtn.setBounds (614, yKnb + 32, 24, 20);
        pairWidthLbl.setBounds   (696,  yBtn + 2, 92, 13); pairWidthSlider.setBounds   (708,  yKnb, 68, 68);
        stageAttackLbl.setBounds (848,  yBtn + 2, 98, 13); stageAttackSlider.setBounds (864,  yKnb, 68, 68);
        airTailLbl.setBounds     (1012, yBtn + 2, 92, 13); airTailSlider.setBounds     (1024, yKnb, 68, 68);
        return;
    }

    motionOnBtn.setBounds       (36,  132, 232, 22);
    motionRouteLbl.setBounds    (36,  158, 112, 12); motionRouteBox.setBounds    (36,  171, 112, 22);
    motionModeLbl.setBounds     (156, 158, 112, 12); motionModeBox.setBounds     (156, 171, 112, 22);
    motionRateLbl.setBounds     (46,  198, 92,  12); motionRateSlider.setBounds  (56,  211, 70,  68);
    motionDepthLbl.setBounds    (166, 198, 92,  12); motionDepthSlider.setBounds (176, 211, 70,  68);

    sourceLbl.setBounds   (36,  294, 112, 12); sourceBox.setBounds   (36,  307, 112, 22);
    monitorLbl.setBounds  (156, 294, 112, 12); monitorBox.setBounds  (156, 307, 112, 22);
    roomLbl.setBounds     (36,  337, 112, 12); roomBox.setBounds     (36,  350, 112, 22);
    wallsLbl.setBounds    (156, 337, 112, 12); wallsBox.setBounds    (156, 350, 112, 22);

    preampLbl.setBounds    (46,  402, 212, 12); preampBox.setBounds       (46,  415, 212, 22);
    inGainLbl.setBounds    (46,  444, 92,  12); inGainSlider.setBounds    (56,  458, 70,  82);
    glueDriveLbl.setBounds (166, 444, 92,  12); glueDriveSlider.setBounds (176, 458, 70,  82);

    roomDeMudBtn.setBounds  (640, 113, 80,  20);
    mainStereoBtn.setBounds (728, 113, 114, 20);
    roomOnBtn.setBounds     (850, 113, 86,  20);
    roomPad.setBounds       (304, 136, 632, 326);

    mic1SelBtn.setBounds     (306, 467, 68, 16); mic1GainSlider.setBounds    (308, 485, 60, 65); solo1Btn.setBounds (370, 501, 18, 18);
    mic2SelBtn.setBounds     (398, 467, 72, 16); mic2GainSlider.setBounds    (402, 485, 60, 65); solo2Btn.setBounds (464, 490, 18, 17); mic2DimBtn.setBounds  (464, 510, 18, 17);
    mic3SelBtn.setBounds     (494, 467, 68, 16); mic3GainSlider.setBounds    (496, 485, 60, 65); solo3Btn.setBounds (558, 501, 18, 18);
    mic4SelBtn.setBounds     (588, 467, 68, 16); mic4GainSlider.setBounds    (590, 485, 60, 65); solo4Btn.setBounds (652, 490, 22, 17); farShiftBtn.setBounds (652, 510, 22, 17);
    pairWidthLbl.setBounds   (680, 469, 78, 13); pairWidthSlider.setBounds   (689, 485, 60, 65);
    stageAttackLbl.setBounds (762, 469, 92, 13); stageAttackSlider.setBounds (778, 485, 60, 65);
    airTailLbl.setBounds     (858, 469, 76, 13); airTailSlider.setBounds     (866, 485, 60, 65);

    delaySyncBtn.setBounds (1112, 113, 56, 20);
    chamberOnBtn.setBounds (1174, 113, 50, 20);
    chamberLbl.setBounds   (972,  136, 160, 12); chamberBox.setBounds (972, 149, 252, 23);
    loadIRBtn.setBounds    (972,  178, 114, 22); irNameLbl.setBounds  (1092, 178, 132, 22);

    chMixLbl.setBounds   (992,  210, 88,  12); chMixSlider.setBounds   (1000, 223, 72, 74);
    chDecayLbl.setBounds (1102, 210, 116, 12); chDecaySlider.setBounds (1124, 223, 72, 74);
    chPreLbl.setBounds   (992,  304, 88,  12); chPreSlider.setBounds   (1000, 317, 72, 74);
    chWidthLbl.setBounds (1116, 304, 88,  12); chWidthSlider.setBounds (1124, 317, 72, 74);

    pulseOnBtn.setBounds      (1102, 411, 46,  20);
    pulseStageBtn.setBounds   (1154, 411, 70,  20);
    pulsePatternLbl.setBounds (972,  439, 140, 12);
    pulsePatternBox.setBounds (972,  452, 156, 22);
    pulseScope.setBounds      (972,  480, 156, 64);
    pulseDepthLbl.setBounds   (1142, 439, 78,  12);
    pulseDepthSlider.setBounds(1146, 454, 70,  86);

    eqSlotMainBtn.setBounds  (192, 573, 52,  20);
    eqSlotMic2Btn.setBounds  (248, 573, 58,  20);
    eqSlotMic3Btn.setBounds  (310, 573, 60,  20);
    eqSlotMic4Btn.setBounds  (374, 573, 60,  20);
    eqOnBtn.setBounds        (516, 573, 72,  21);
    eqTypeLbl.setBounds      (38,  596, 80,  12); eqTypeBox.setBounds (124, 594, 210, 21);
    eqSlotInfoLbl.setBounds  (342, 595, 246, 20);

    eqHpfKnob.setBounds      (32,  620, 114, 148);
    eqLowDualKnob.setBounds  (148, 620, 118, 148);
    eqMidDualKnob.setBounds  (268, 620, 118, 148);
    eqHighDualKnob.setBounds (388, 620, 118, 148);

    airTabBtn.setBounds      (510, 621, 41,  19);
    weightTabBtn.setBounds   (553, 621, 41,  19);
    eqAirLbl.setBounds       (510, 643, 84,  12);
    eqAirSlider.setBounds    (519, 657, 66,  80);
    airWeightBadge.setBounds (510, 742, 84,  17);

    compOnBtn.setBounds     (998, 573, 78, 21);
    compLbl.setBounds       (626, 595, 140, 12); compBox.setBounds       (626, 608, 152, 21);
    compScLinkBtn.setBounds (786, 595, 114, 19);
    compScFiltBtn.setBounds (786, 617, 114, 19);

    compThreshLbl.setBounds (632, 648, 86, 13); compThreshSlider.setBounds (638, 662, 74, 84);
    compMixLbl.setBounds    (762, 648, 86, 13); compMixSlider.setBounds    (768, 662, 74, 84);

    parCompOnBtn.setBounds  (930, 598, 144, 20);
    parAmtLbl.setBounds     (958, 624, 88,  12); parAmtSlider.setBounds (966, 637, 72, 78);
    parRouteLbl.setBounds   (934, 722, 136, 12); parRouteBox.setBounds  (934, 735, 136, 21);

    outGainLbl.setBounds    (1124, 598, 88,  13); outGainSlider.setBounds (1130, 612, 76, 88);
    monoCheckBtn.setBounds  (1114, 710, 108, 22);
    ioLockBtn.setBounds     (1114, 738, 108, 22);
}
