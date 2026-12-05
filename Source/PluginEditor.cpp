#include "PluginEditor.h"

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

    struct ModernRoomGeometry
    {
        float yTopRatio  = 0.62f;
        float yBotRatio  = 0.96f;
        float backHalfW  = 0.24f;
        float frontHalfW = 0.42f;
        float minScale   = 0.64f;
        float maxScale   = 1.15f;
    };

    ModernRoomGeometry getModernRoomGeometry (int /*roomIdx*/) noexcept
    {
        // Metro / Glass y Modern Dry Booth comparten exactamente la misma perspectiva 21:9
        return { 0.62f, 0.96f, 0.24f, 0.42f, 0.64f, 1.15f };
    }
}

//==============================================================================
// SharedModernAssets (Decodifica, reescala y limpia Chroma Key UNA sola vez)
//==============================================================================
SharedModernAssets::SharedModernAssets()
{
#if HAS_CUSTOM_ASSETS
    for (int i = 0; i < BinaryData::namedResourceListSize; ++i)
    {
        juce::String resName (BinaryData::namedResourceList[i]);
        int dataSize = 0;
        if (const char* data = BinaryData::getNamedResource (BinaryData::namedResourceList[i], dataSize))
        {
            auto img = juce::ImageFileFormat::loadFrom (data, static_cast<size_t> (dataSize));
            if (! img.isValid()) continue;

            if (resName.containsIgnoreCase ("room_metro") || resName.containsIgnoreCase ("metro"))
                metroImg = fitImageToMax (img, 1400, 700);
            else if (resName.containsIgnoreCase ("room_booth") || resName.containsIgnoreCase ("booth"))
                boothImg = fitImageToMax (img, 1400, 700);
            else if (resName.containsIgnoreCase ("src_vocals"))
            {
                auto s = fitImageToMax (img, 520, 520); removeGreenScreen (s, false); sourceImgs[0] = s;
            }
            else if (resName.containsIgnoreCase ("src_drums"))
            {
                auto s = fitImageToMax (img, 520, 520); removeGreenScreen (s, false); sourceImgs[1] = s;
            }
            else if (resName.containsIgnoreCase ("src_ensemble"))
            {
                auto s = fitImageToMax (img, 520, 520); removeGreenScreen (s, false); sourceImgs[2] = s;
            }
            else if (resName.containsIgnoreCase ("src_monitors"))
            {
                auto s = fitImageToMax (img, 520, 520); removeGreenScreen (s, false); sourceImgs[3] = s;
            }
            else if (resName.containsIgnoreCase ("src_guitar_mono"))
            {
                auto s = fitImageToMax (img, 480, 480); removeGreenScreen (s, false); sourceImgs[4] = s;
            }
            else if (resName.containsIgnoreCase ("src_guitar_stereo"))
            {
                auto s = fitImageToMax (img, 480, 480); removeGreenScreen (s, true); sourceImgs[5] = s;
            }
            else if (resName.containsIgnoreCase ("src_bass"))
            {
                auto s = fitImageToMax (img, 480, 480); removeGreenScreen (s, false); sourceImgs[6] = s;
            }
            else if (resName.containsIgnoreCase ("mic_far_l"))
            {
                auto m = fitImageToMax (img, 460, 460); removeGreenScreen (m, false); farMicImgs[0] = m;
            }
            else if (resName.containsIgnoreCase ("mic_far_r"))
            {
                auto m = fitImageToMax (img, 460, 460); removeGreenScreen (m, false); farMicImgs[1] = m;
            }
            else if (resName.containsIgnoreCase ("mic_main_mono"))
            {
                auto m = fitImageToMax (img, 460, 460); removeGreenScreen (m, false); micImgs[0] = m;
            }
            else if (resName.containsIgnoreCase ("mic_main_xy"))
            {
                auto m = fitImageToMax (img, 460, 460); removeGreenScreen (m, false); micImgs[1] = m;
            }
            else if (resName.containsIgnoreCase ("mic_stereo_pair"))
            {
                auto m = fitImageToMax (img, 460, 460); removeGreenScreen (m, false); micImgs[2] = m;
            }
        }
    }
#endif
}

//==============================================================================
// ModernTitaniumLookAndFeel (Aluminio Cepillado + Perillas Mecanizadas Hi-Fi)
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
                                                  juce::Slider&)
{
    auto bounds = juce::Rectangle<float> (static_cast<float> (x), static_cast<float> (y),
                                          static_cast<float> (width), static_cast<float> (height)).reduced (7.0f);
    const float radius = juce::jmin (bounds.getWidth(), bounds.getHeight()) * 0.5f;
    const float cx = bounds.getCentreX();
    const float cy = bounds.getCentreY();
    const float angle = rotaryStartAngle + sliderPos * (rotaryEndAngle - rotaryStartAngle);

    // 11 puntos LED perimetrales de precision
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
        g.setColour (lit ? juce::Colour (0xff36a2f5) : juce::Colour (0xff3a424d));
        g.fillEllipse (tx - dotR, ty - dotR, dotR * 2.0f, dotR * 2.0f);
    }

    // Sombra suave realista sobre el chasis
    g.setColour (juce::Colours::black.withAlpha (0.48f));
    g.fillEllipse (cx - radius + 1.2f, cy - radius + 3.4f, radius * 2.0f, radius * 2.0f);

    // Falda exterior en grafito anodizado oscuro (contraste Hi-Fi)
    juce::ColourGradient skirt (juce::Colour (0xff363d47), cx - radius * 0.55f, cy - radius * 0.55f,
                                juce::Colour (0xff12161c), cx + radius * 0.65f, cy + radius * 0.65f, true);
    g.setGradientFill (skirt);
    g.fillEllipse (cx - radius, cy - radius, radius * 2.0f, radius * 2.0f);

    // Bisel metalico fino exterior
    g.setColour (juce::Colour (0xff707d8f).withAlpha (0.72f));
    g.drawEllipse (cx - radius + 0.5f, cy - radius + 0.5f, radius * 2.0f - 1.0f, radius * 2.0f - 1.0f, 1.0f);

    // Tapa central de aluminio mecanizado cepillado (reflejo brillante arriba-izquierda)
    const float capR = radius * 0.69f;
    juce::ColourGradient cap (juce::Colour (0xfff2f6fa), cx - capR * 0.48f, cy - capR * 0.52f,
                              juce::Colour (0xff7d8794), cx + capR * 0.60f, cy + capR * 0.60f, true);
    g.setGradientFill (cap);
    g.fillEllipse (cx - capR, cy - capR, capR * 2.0f, capR * 2.0f);

    // Anillo biselado de la tapa
    g.setColour (juce::Colour (0xff2c333d).withAlpha (0.65f));
    g.drawEllipse (cx - capR, cy - capR, capR * 2.0f, capR * 2.0f, 1.0f);

    // Micro-surco concentrico sutil de torno
    const float innerR = capR * 0.72f;
    g.setColour (juce::Colours::white.withAlpha (0.28f));
    g.drawEllipse (cx - innerR, cy - innerR, innerR * 2.0f, innerR * 2.0f, 0.75f);

    // Puntero mecanizado en grafito oscuro con nucleo luminoso
    juce::Path pointer;
    pointer.addRoundedRectangle (-1.55f, -radius * 0.86f, 3.1f, radius * 0.48f, 1.3f);
    pointer.applyTransform (juce::AffineTransform::rotation (angle).translated (cx, cy));
    g.setColour (juce::Colour (0xff151a22));
    g.fillPath (pointer);

    juce::Path tip;
    tip.addRoundedRectangle (-0.75f, -radius * 0.82f, 1.5f, radius * 0.24f, 0.7f);
    tip.applyTransform (juce::AffineTransform::rotation (angle).translated (cx, cy));
    g.setColour (juce::Colour (0xff6cc6ff));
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
    const bool toggled = button.getToggleState();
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

    const float ledR = 3.6f;
    const float ledX = area.getX() + 9.0f;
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
    g.setFont (juce::Font (juce::FontOptions (9.1f).withStyle ("Bold")));
    g.drawText (button.getButtonText(), area.withTrimmedLeft (16.0f).reduced (2.0f, 0.0f), juce::Justification::centredLeft);
}

//==============================================================================
// ModernVuMeter (Iluminacion blanca-hielo Hi-Fi)
//==============================================================================
ModernVuMeter::ModernVuMeter (ShangriLabModernProcessor& proc) : processor (proc) { startTimerHz (30); }

void ModernVuMeter::timerCallback()
{
    float target = 0.0f;
    if (showGR)
        target = 1.0f - (std::clamp (processor.getCompGrDb(), 0.0f, 20.0f) / 20.0f);
    else
        target = juce::jmap (std::clamp (processor.getOutputVuDb(), -36.0f, 3.0f), -36.0f, 3.0f, 0.0f, 1.0f);

    const float next = smoothedNeedle * 0.72f + target * 0.28f;
    smoothedNeedle = (std::abs (next - target) < 0.0005f) ? target : next;

    if (std::abs (smoothedNeedle - lastPaintedNeedle) > 0.0012f)
    {
        lastPaintedNeedle = smoothedNeedle;
        repaint();
    }
}

void ModernVuMeter::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat().reduced (1.0f);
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

    const float needleAngle = juce::jmap (smoothedNeedle, 0.0f, 1.0f, -0.75f, 0.75f);
    juce::Path needle;
    needle.startNewSubPath (pivotX, pivotY);
    needle.lineTo (pivotX + std::sin (needleAngle) * (rad * 0.92f),
                   pivotY - std::cos (needleAngle) * (rad * 0.92f));
    g.setColour (juce::Colour (0xff10161f));
    g.strokePath (needle, juce::PathStrokeType (1.8f));
}

//==============================================================================
// Modern4MicStagePad (2 Salas Modernas + Solo Multiple + Mic 2 MicroShift 3D)
//==============================================================================
Modern4MicStagePad::Modern4MicStagePad (ShangriLabModernProcessor& proc)
    : processor (proc), apvts (proc.apvts)
{
    startTimerHz (24);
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
    s.roomOn     = apvts.getRawParameterValue ("roomOn")->load() >= 0.5f;
    s.phaseSafe  = apvts.getRawParameterValue ("phaseAlign")->load() >= 0.5f;
    s.mainStereo = apvts.getRawParameterValue ("mainStereo")->load() >= 0.5f;
    s.modeIdx    = static_cast<int> (apvts.getRawParameterValue ("mode")->load());
    s.roomIdx    = static_cast<int> (apvts.getRawParameterValue ("room")->load());
    s.wallsLive  = static_cast<int> (apvts.getRawParameterValue ("walls")->load());
    s.sourceIdx  = static_cast<int> (apvts.getRawParameterValue ("source")->load());
    s.monitorIdx = static_cast<int> (apvts.getRawParameterValue ("monitorType")->load());
    s.soloMask   = processor.getSoloMask();
    s.pairSpread = apvts.getRawParameterValue ("pairSpread")->load();

    s.x = { apvts.getRawParameterValue ("mic1X")->load(), apvts.getRawParameterValue ("mic2X")->load(),
            apvts.getRawParameterValue ("mic3X")->load(), apvts.getRawParameterValue ("mic4X")->load() };
    s.y = { apvts.getRawParameterValue ("mic1Y")->load(), apvts.getRawParameterValue ("mic2Y")->load(),
            apvts.getRawParameterValue ("mic3Y")->load(), apvts.getRawParameterValue ("mic4Y")->load() };
    s.g = { apvts.getRawParameterValue ("mic1Gain")->load(), apvts.getRawParameterValue ("mic2Gain")->load(),
            apvts.getRawParameterValue ("mic3Gain")->load(), apvts.getRawParameterValue ("mic4Gain")->load() };
    return s;
}

void Modern4MicStagePad::timerCallback()
{
    const auto cur = captureSnapshot();
    if (cur.modeIdx == 0 && selectedStand == 0)
        setSelectedStand (1);

    if (! snapshotInitialized || cur.differsFrom (lastSnapshot))
    {
        lastSnapshot = cur;
        snapshotInitialized = true;
        repaint();
    }
}

void Modern4MicStagePad::setSelectedStand (int idx)
{
    const int modeIdx = static_cast<int> (apvts.getRawParameterValue ("mode")->load());
    int clamped = std::clamp (idx, 0, 3);
    if (modeIdx == 0 && clamped == 0)
        clamped = 1;

    if (selectedStand != clamped)
    {
        selectedStand = clamped;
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
}

juce::Point<float> Modern4MicStagePad::getStandBasePos (int idx, juce::Rectangle<float> area) const
{
    const juce::String pfx = "mic" + juce::String (idx + 1);
    const float mx = apvts.getRawParameterValue (pfx + "X")->load();
    const float my = apvts.getRawParameterValue (pfx + "Y")->load();
    const int roomIdx = std::clamp (static_cast<int> (apvts.getRawParameterValue ("room")->load()), 0, 1);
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
    const float my = apvts.getRawParameterValue ("mic" + juce::String (idx + 1) + "Y")->load();
    const int roomIdx = std::clamp (static_cast<int> (apvts.getRawParameterValue ("room")->load()), 0, 1);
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
    const float tagW = (idx == 1) ? 128.0f : 112.0f;
    const float tagX = std::clamp (base.x - tagW * 0.5f, area.getX() + 4.0f, area.getRight() - tagW - 4.0f);
    const float tagY = std::max (area.getY() + 26.0f, base.y - vh - 12.0f);
    return { tagX, tagY, tagW, 15.0f };
}

int Modern4MicStagePad::findTargetStand (juce::Point<float> pt, juce::Rectangle<float> area, float& outMinDist, bool preferSelected) const
{
    const int modeIdx = static_cast<int> (apvts.getRawParameterValue ("mode")->load());
    std::uint8_t effectiveMask = processor.getSoloMask();
    if (modeIdx == 0) effectiveMask &= static_cast<std::uint8_t> (~0x01u);
    const bool anySolo = (effectiveMask != 0);

    auto isStandVisible = [&] (int i)
    {
        if (modeIdx == 0 && i == 0) return false;
        if (anySolo && (((effectiveMask >> i) & 0x01u) == 0)) return false;
        return apvts.getRawParameterValue ("mic" + juce::String (i + 1) + "Gain")->load() > 0.005f;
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

void Modern4MicStagePad::drawAmpFallback (juce::Graphics& g, float cx, float floorY, int sourceIdx, float scale, float alpha) const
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
    else
    {
        drawCabinet (cx, floorY, 72.0f * scale, 66.0f * scale, juce::Colour (0xff171a20), juce::Colour (0xff363d47), 2);
    }
}

void Modern4MicStagePad::drawTipsOverlay (juce::Graphics& g, juce::Rectangle<float> area, int sourceIdx) const
{
    const float w = std::min (285.0f, area.getWidth() * 0.48f);
    const float h = 142.0f;
    juce::Rectangle<float> card (area.getRight() - w - 10.0f, area.getY() + 30.0f, w, h);

    g.setColour (juce::Colour (0xff11161e).withAlpha (0.94f));
    g.fillRoundedRectangle (card, 6.0f);
    g.setColour (juce::Colour (0xff48aef7));
    g.drawRoundedRectangle (card, 6.0f, 1.3f);

    static const std::array<juce::String, 7> titles {
        "MODERN TIPS: POP VOCALS",
        "MODERN TIPS: MODERN DRUMS",
        "MODERN TIPS: GUITAR / PIANO / SYNTH",
        "MODERN TIPS: HI-FI MONITORS",
        "MODERN TIPS: GUITAR MONO",
        "MODERN TIPS: GUITAR STEREO",
        "MODERN TIPS: MODERN BASS"
    };

    static const std::array<juce::String, 7> bodies {
        "1. EP-1 Glue: Set Circuit to EP-1 Glue + Low Rec (25-45%) to lock vocals forward.\n"
        "2. MicroShift 3D: Pull 2:SHIFT close for tight body, or push back for wide chorus.\n"
        "3. Fresh Air: Add EQ AIR + OTT at 20-35% Mix for instant pop polish.",

        "1. Punch: Modern Dry Booth + OTT (3-Band) at 30% Mix + PAR PUNCH on Stage Mics.\n"
        "2. Wide Kit: Enable CLOSE STEREO + open 3:FAR L / 4:FAR R in Metro / Glass.\n"
        "3. Clean Cymbals: 4-band De-Harsh runs under the hood to keep room air silky.",

        "1. Organic Life: Enable MICRO-MOTION (Vocal Drift or Wide Orbit, Pre-Stage).\n"
        "2. Stereo Depth: Use 2:SHIFT PAIR mid-back + Ping-Pong Clean synced to BPM.\n"
        "3. Shimmer: Open EQ AIR slightly with Pop Air EQ.",

        "1. Studio Re-Mic: Choose Hi-Fi Reference or NS-10 in Metro / Glass.\n"
        "2. Wet Motion: Try MICRO-MOTION on 'Wet Only' to animate room air only.\n"
        "3. Glue: Blend Modern VCA (SSL Bus) at 50-100% Mix.",

        "1. Front Bite: EP-1 Glue + Low Rec at 35% + 1:CLOSE centered.\n"
        "2. Double Width: Raise 2:SHIFT PAIR close/mid for effortless stereo thickness.\n"
        "3. Clean Echo: Digital Delay Sync auto-ducks behind riffs.",

        "1. Wide Wall: CLOSE STEREO ON + 2:SHIFT PAIR loose + LINK 3+4 FAR mics.\n"
        "2. Lush Space: Glass Hall on right rack with DE-MUD enabled.\n"
        "3. Balance: Multipressor (3-Band) keeps palm-mutes and highs even.",

        "1. Sub Core: EP-1 Glue + Low Rec keeps low-end intact while focusing mids.\n"
        "2. Safe Width: 2:SHIFT PAIR auto-protects subs below 360 Hz.\n"
        "3. Tightness: Multipressor (3-Band) + SC FILTER ON."
    };

    const size_t idx = static_cast<size_t> (std::clamp (sourceIdx, 0, 6));
    auto inner = card.reduced (9.0f, 7.0f);

    g.setColour (juce::Colour (0xff7fd4ff));
    g.setFont (juce::Font (juce::FontOptions (9.4f).withStyle ("Bold")));
    g.drawText (titles[idx], inner.removeFromTop (15.0f), juce::Justification::centredLeft);

    g.setColour (juce::Colour (0xffe0eaf5));
    g.setFont (juce::Font (juce::FontOptions (8.7f)));
    g.drawFittedText (bodies[idx], inner.toNearestInt(), juce::Justification::topLeft, 9);
}

void Modern4MicStagePad::paint (juce::Graphics& g)
{
    auto area = getLocalBounds().toFloat().reduced (2.0f);
    const bool roomIsOn   = apvts.getRawParameterValue ("roomOn")->load() >= 0.5f;
    const int modeIdx     = static_cast<int> (apvts.getRawParameterValue ("mode")->load());
    const int roomIdx     = std::clamp (static_cast<int> (apvts.getRawParameterValue ("room")->load()), 0, 1);
    const int wallsLive   = static_cast<int> (apvts.getRawParameterValue ("walls")->load());
    const int sourceIdx   = static_cast<int> (apvts.getRawParameterValue ("source")->load());
    const int monitorIdx  = static_cast<int> (apvts.getRawParameterValue ("monitorType")->load());
    const bool phaseOk    = apvts.getRawParameterValue ("phaseAlign")->load() >= 0.5f;
    const bool mainStereo = apvts.getRawParameterValue ("mainStereo")->load() >= 0.5f;
    const float pairW     = apvts.getRawParameterValue ("pairSpread")->load();

    juce::Path clip;
    clip.addRoundedRectangle (area, 6.0f);
    g.saveState();
    g.reduceClipRegion (clip);

    const int targetW = std::max (1, static_cast<int> (std::round (area.getWidth())));
    const int targetH = std::max (1, static_cast<int> (std::round (area.getHeight())));

    if (! cachedRoomBg.isValid() || cachedRoomIdx != roomIdx || cachedBgW != targetW || cachedBgH != targetH)
    {
        juce::Image activeRoom = (roomIdx == 1)
            ? (assets->boothImg.isValid() ? assets->boothImg : assets->metroImg)
            : (assets->metroImg.isValid() ? assets->metroImg : assets->boothImg);

        if (activeRoom.isValid())
        {
            constexpr int retinaScale = 2;
            cachedRoomBg = juce::Image (juce::Image::RGB, targetW * retinaScale, targetH * retinaScale, false);
            juce::Graphics bgG (cachedRoomBg);
            bgG.setImageResamplingQuality (juce::Graphics::highResamplingQuality);
            bgG.drawImage (activeRoom,
                           juce::Rectangle<float> (0.0f, 0.0f, static_cast<float> (targetW * retinaScale), static_cast<float> (targetH * retinaScale)),
                           juce::RectanglePlacement::fillDestination);
        }
        else
        {
            cachedRoomBg = {};
        }

        cachedRoomIdx = roomIdx;
        cachedBgW     = targetW;
        cachedBgH     = targetH;
    }

    if (cachedRoomBg.isValid())
    {
        g.drawImage (cachedRoomBg, area, juce::RectanglePlacement::stretchToFit);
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

    const size_t sIdx = static_cast<size_t> (std::clamp (sourceIdx, 0, 6));
    const auto& srcImg = assets->sourceImgs[sIdx];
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
        drawAmpFallback (g, srcFloorX, srcFloorY + 4.0f, sourceIdx, roomScale, stageAlpha);
    }

    static const std::array<juce::String, 7> srcLabels {
        "SOURCE: VOCALS", "SOURCE: DRUMS", "GUITAR / PIANO / SYNTH", "HI-FI MONITORS",
        "GUITAR CAB (MONO)", "GUITAR CAB (STEREO)", "BASS AMP (LOW END)"
    };
    juce::String srcLbl = srcLabels[sIdx];
    if (sourceIdx == 3)
        srcLbl = (monitorIdx == 0 ? "MONITORS: HI-FI REF" : (monitorIdx == 1 ? "MONITORS: NS-10" : "MONITORS: CLUB SUB"));

    g.setColour (juce::Colour (0xff0e131b).withAlpha (0.86f * stageAlpha));
    g.fillRoundedRectangle (srcFloorX - 80.0f, area.getY() + 28.0f, 160.0f, 15.5f, 3.5f);
    g.setColour (juce::Colour (0xffc8dced).withAlpha (0.90f * stageAlpha));
    g.drawRoundedRectangle (srcFloorX - 80.0f, area.getY() + 28.0f, 160.0f, 15.5f, 3.5f, 0.9f);
    g.setFont (juce::Font (juce::FontOptions (8.4f).withStyle ("Bold")));
    g.drawText (srcLbl, static_cast<int> (srcFloorX - 80), static_cast<int> (area.getY() + 28), 160, 16, juce::Justification::centred);

    if (linkFarMics && roomIsOn)
    {
        const float g3 = apvts.getRawParameterValue ("mic3Gain")->load();
        const float g4 = apvts.getRawParameterValue ("mic4Gain")->load();
        if (g3 > 0.005f && g4 > 0.005f)
        {
            const auto p3 = getStandBasePos (2, area);
            const auto p4 = getStandBasePos (3, area);
            g.setColour (juce::Colour (0xff56b8f5).withAlpha (0.58f));
            float dash[2] = { 4.0f, 4.0f };
            g.drawDashedLine (juce::Line<float> (p3, p4), dash, 2, 1.3f);
        }
    }

    std::array<int, 4> order { 0, 1, 2, 3 };
    std::sort (order.begin(), order.end(), [this] (int a, int b)
    {
        const float ya = apvts.getRawParameterValue ("mic" + juce::String (a + 1) + "Y")->load();
        const float yb = apvts.getRawParameterValue ("mic" + juce::String (b + 1) + "Y")->load();
        return ya < yb;
    });

    static const std::array<juce::String, 4> baseNames { "CLOSE", "SHIFT PAIR", "FAR L", "FAR R" };
    static const std::array<juce::Colour, 4> cols {
        juce::Colour (0xff56b8f5),
        juce::Colour (0xff6ee7b7),
        juce::Colour (0xffa8dadc),
        juce::Colour (0xfff0f5fa)
    };

    const float roomD = (roomIdx == 0) ? 28.0f : 9.5f;
    std::uint8_t effectiveMask = processor.getSoloMask();
    if (modeIdx == 0) effectiveMask &= static_cast<std::uint8_t> (~0x01u);
    const bool anySolo = (effectiveMask != 0);

    for (int idx : order)
    {
        const float gain = apvts.getRawParameterValue ("mic" + juce::String (idx + 1) + "Gain")->load();
        const bool mutedBySolo   = anySolo && (((effectiveMask >> idx) & 0x01u) == 0);
        const bool mutedByReverb = (modeIdx == 0 && idx == 0);

        if (gain <= 0.005f || mutedBySolo || mutedByReverb)
            continue;

        const auto base   = getStandBasePos (idx, area);
        const float sc    = getStandScale (idx);
        const float vh    = getStandVisualHeight (idx, sc);
        const float my    = apvts.getRawParameterValue ("mic" + juce::String (idx + 1) + "Y")->load();
        const float distM = juce::jmap (my, 0.0f, 1.0f, 0.55f, roomD * 0.72f);
        const float alpha = stageAlpha;
        const auto col    = cols[static_cast<size_t> (idx)];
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

        juce::String tag = juce::String (idx + 1) + ":" + baseNames[static_cast<size_t> (idx)];
        if (idx == 0 && mainStereo) tag += " XY";
        else if (idx == 1)          tag += (my < 0.45f ? " TIGHT" : " LOOSE");
        tag += " " + juce::String (distM, 1) + "m";

        const auto tagRect = getStandTagRect (idx, area);
        g.setColour (juce::Colour (0xff0e131b).withAlpha (0.92f * stageAlpha));
        g.fillRoundedRectangle (tagRect, 3.0f);
        g.setColour (col.withAlpha (active ? 1.0f : 0.90f * alpha));
        g.drawRoundedRectangle (tagRect, 3.0f, active ? 1.4f : 0.85f);
        g.setFont (juce::Font (juce::FontOptions (8.2f).withStyle ("Bold")));
        g.drawText (tag, tagRect.toNearestInt(), juce::Justification::centred);
    }

    if (roomIsOn)
    {
        const int hudStand = (modeIdx == 0 && selectedStand == 0) ? 1 : selectedStand;
        const juce::String selPfx = "mic" + juce::String (hudStand + 1);
        const float selX = apvts.getRawParameterValue (selPfx + "X")->load();
        const float selY = apvts.getRawParameterValue (selPfx + "Y")->load();
        const float selDist = juce::jmap (selY, 0.0f, 1.0f, 0.55f, roomD * 0.72f);

        juce::String panStr = "CENTER (0.00)";
        if (selX < -0.02f) panStr = juce::String (std::abs (selX) * 100.0f, 0) + "% L";
        else if (selX > 0.02f) panStr = juce::String (selX * 100.0f, 0) + "% R";

        juce::Rectangle<float> hud (area.getRight() - 196.0f, area.getBottom() - 42.0f, 188.0f, 35.0f);
        g.setColour (juce::Colour (0xff0e131b).withAlpha (0.88f));
        g.fillRoundedRectangle (hud, 4.0f);
        g.setColour (cols[static_cast<size_t> (hudStand)].withAlpha (0.85f));
        g.drawRoundedRectangle (hud, 4.0f, 1.0f);

        g.setFont (juce::Font (juce::FontOptions (8.5f).withStyle ("Bold")));
        g.drawText ("SELECTED: " + juce::String (hudStand + 1) + ":" + baseNames[static_cast<size_t> (hudStand)],
                    hud.reduced (7.0f, 3.0f).removeFromTop (14.0f), juce::Justification::centredLeft);
        g.setColour (juce::Colour (0xffdce8f4));
        g.drawText ("DIST: " + juce::String (selDist, 1) + "m  |  PAN: " + panStr,
                    hud.reduced (7.0f, 3.0f).removeFromBottom (14.0f), juce::Justification::centredLeft);
    }

    if (showTipsOverlay)
        drawTipsOverlay (g, area, sourceIdx);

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

void Modern4MicStagePad::mouseMove (const juce::MouseEvent& e)
{
    auto area = getLocalBounds().toFloat().reduced (2.0f);
    float dist = 0.0f;
    const int nearest = findTargetStand (e.position, area, dist, true);
    const int newHover = (dist < 40.0f) ? nearest : -1;

    if (newHover != hoveredStand)
    {
        hoveredStand = newHover;
        setMouseCursor (hoveredStand >= 0 ? juce::MouseCursor::PointingHandCursor : juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void Modern4MicStagePad::mouseExit (const juce::MouseEvent&)
{
    hoveredStand = -1;
    if (! isDragging) setMouseCursor (juce::MouseCursor::NormalCursor);
    repaint();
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
    if (dist < 48.0f)
        dragOffset = currentBase - e.position;
    else
    {
        dragOffset = { 0.0f, 0.0f };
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
    updateStandFromBasePoint (selectedStand, e.position + dragOffset, area);
}

void Modern4MicStagePad::mouseUp (const juce::MouseEvent& e)
{
    isDragging = false;
    endDragGesture();
    mouseMove (e);
}

void Modern4MicStagePad::updateStandFromBasePoint (int idx, juce::Point<float> targetBase, juce::Rectangle<float> area)
{
    const int roomIdx = std::clamp (static_cast<int> (apvts.getRawParameterValue ("room")->load()), 0, 1);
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
}

//==============================================================================
// ShangriLabModernEditor
//==============================================================================
ShangriLabModernEditor::ShangriLabModernEditor (ShangriLabModernProcessor& p)
    : AudioProcessorEditor (&p), audioProcessor (p), vuMeter (p), roomPad (p)
{
    setLookAndFeel (&modernLAF);
    setSize (1260, 790);

    addAndMakeVisible (vuMeter);
    addAndMakeVisible (roomPad);

    roomPad.onSelectedStandChanged = [this] (int selIdx) { updateSelectedStandButtonsUI (selIdx); };

    presetLbl.setText ("PRESETS", juce::dontSendNotification);
    presetLbl.setColour (juce::Label::textColourId, juce::Colour (0xff78c8ff));
    presetLbl.setFont (juce::Font (juce::FontOptions (9.6f).withStyle ("Bold")));
    addAndMakeVisible (presetLbl);

    presetBox.addItemList ({
        "01. Pop Lead Vocal (EP-1 Glue + Fresh Air)",
        "02. Modern Dry Booth - Intimate Pop Vocal",
        "03. Vocal Wide Chorus (MicroShift Loose)",
        "04. Modern Pop/Rock Drums (OTT Punch)",
        "05. Dry Booth - Tight Electronic Drums",
        "06. Guitar / Piano / Synth - Wide Glass Room",
        "07. Synth Pad - Micro-Motion Wide Orbit",
        "08. Modern Guitar Cab Mono - Tight Focus",
        "09. Stereo Guitar Wall - MicroShift + Ping-Pong",
        "10. Modern Bass Rig - Clean Sub + EP-1",
        "11. Hi-Fi Reference Monitors - Studio Re-Mic",
        "12. Glass Hall - 100% Wet Modern Reverb Bus"
    }, 1);
    const int savedPreset = static_cast<int> (audioProcessor.apvts.state.getProperty ("currentPreset", 0));
    presetBox.setSelectedItemIndex (std::clamp (savedPreset, 0, presetBox.getNumItems() - 1), juce::dontSendNotification);
    presetBox.onChange = [this]
    {
        const int idx = presetBox.getSelectedItemIndex();
        audioProcessor.apvts.state.setProperty ("currentPreset", idx, nullptr);
        applyFactoryPreset (idx);
    };
    addAndMakeVisible (presetBox);

    snapCenterBtn.setToggleState (true, juce::dontSendNotification);
    snapCenterBtn.onClick = [this] { roomPad.setSnapToCenter (snapCenterBtn.getToggleState()); };
    addAndMakeVisible (snapCenterBtn);

    link34Btn.setToggleState (true, juce::dontSendNotification);
    link34Btn.onClick = [this] { roomPad.setLinkFarMics (link34Btn.getToggleState()); };
    addAndMakeVisible (link34Btn);

    centerSelBtn.onClick = [this] { roomPad.centerStand (roomPad.getSelectedStand()); };
    addAndMakeVisible (centerSelBtn);

    hqModeBtn.onClick = [this] { updateHqModeButtonText(); };
    addAndMakeVisible (hqModeBtn);

    tipsBtn.setClickingTogglesState (true);
    tipsBtn.onClick = [this] { roomPad.setShowTipsOverlay (tipsBtn.getToggleState()); };
    addAndMakeVisible (tipsBtn);

    expandStageBtn.setClickingTogglesState (true);
    expandStageBtn.onClick = [this]
    {
        stageExpanded = expandStageBtn.getToggleState();
        expandStageBtn.setButtonText (stageExpanded ? "SHOW RACKS" : "EXPAND STAGE");
        resized();
        repaint();
    };
    addAndMakeVisible (expandStageBtn);

    // Solo Multiple + Solo al unisono cuando LINK 3+4 esta activo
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
            roomPad.repaint();
        };
        addAndMakeVisible (b);
    };
    setupSolo (solo1Btn, 0);
    setupSolo (solo2Btn, 1);
    setupSolo (solo3Btn, 2);
    setupSolo (solo4Btn, 3);

    addAndMakeVisible (phaseAlignBtn);
    addAndMakeVisible (phaseInvBtn);
    addAndMakeVisible (motionOnBtn);
    addAndMakeVisible (roomDeMudBtn);
    addAndMakeVisible (mainStereoBtn);
    addAndMakeVisible (roomOnBtn);
    addAndMakeVisible (chamberOnBtn);
    addAndMakeVisible (eqOnBtn);
    addAndMakeVisible (compOnBtn);
    addAndMakeVisible (compScLinkBtn);
    addAndMakeVisible (compScFiltBtn);
    addAndMakeVisible (parCompOnBtn);

    vuModeBtn.onClick = [this]
    {
        const bool next = ! vuMeter.isShowingGainReduction();
        vuMeter.setShowGainReduction (next);
        vuModeBtn.setButtonText (next ? "VU: GR" : "VU: OUT");
    };
    addAndMakeVisible (vuModeBtn);

    loadIRBtn.onClick = [this] { openIRFileChooser(); };
    addAndMakeVisible (loadIRBtn);

    lastIrName = audioProcessor.getLoadedIRName();
    irNameLbl.setText (lastIrName, juce::dontSendNotification);
    irNameLbl.setJustificationType (juce::Justification::centredLeft);
    irNameLbl.setColour (juce::Label::textColourId, juce::Colour (0xff232a34));
    irNameLbl.setFont (juce::Font (juce::FontOptions (9.4f).withStyle ("Bold")));
    addAndMakeVisible (irNameLbl);

    // Header combos (sobre fondo oscuro)
    setupCombo (modeBox,        { "Reverb", "Modern Stage" }, modeLbl, "MODE", false);
    setupCombo (chainBox,       { "EQ-Comp -> Stage / FX", "Comp-EQ -> Stage / FX", "Stage -> EQ-Comp -> FX", "Stage -> Comp-EQ -> FX", "Stage / FX -> Comp-EQ" }, chainLbl, "ROUTING", false);

    // Paneles titanio claro (etiquetas en grafito oscuro)
    setupCombo (motionRouteBox, { "Pre-Stage", "Post-Stage", "Wet Only" }, motionRouteLbl, "ROUTING", true);
    setupCombo (motionModeBox,  { "Vocal Drift", "Wide Orbit", "Subtle AM+FM" }, motionModeLbl, "MOTION MODE", true);
    setupCombo (sourceBox,      { "Vocals", "Drums", "Guitar / Piano / Synth", "Monitors", "Guitar Cab (Mono)", "Guitar Cab (Stereo)", "Bass Amp (Low End)" }, sourceLbl, "STAGE SOURCE", true);
    setupCombo (monitorBox,     { "Hi-Fi Reference", "NS-10 Nearfield", "Club Sub-Monitor" }, monitorLbl, "MONITOR", true);
    setupCombo (roomBox,        { "Metro / Glass", "Modern Dry Booth" }, roomLbl, "MODERN ROOM", true);
    setupCombo (wallsBox,       { "Tight / Controlled", "Bright / Open" }, wallsLbl, "ACOUSTICS", true);
    setupCombo (preampBox,      { "EP-1 Glue + Low Rec", "EP-1 Pure (0ms)", "Modern Solid-State", "Hi-Fi Tube" }, preampLbl, "EP-1 GLUE & PREAMP", true);
    setupCombo (chamberBox,     { "Digital Delay Sync", "Ping-Pong Clean", "Modern Plate", "Glass Hall", "Custom WAV IR" }, chamberLbl, "DELAY / CHAMBER", true);
    setupCombo (eqTypeBox,      { "Modern Surgical (Pro)", "Modern Mastering", "Pop Air EQ", "SSL Clean" }, eqTypeLbl, "EQ MODEL", true);
    setupCombo (compBox,        { "OTT (3-Band Up/Down)", "Multipressor (3-Band)", "Modern VCA (SSL Bus)" }, compLbl, "COMP MODEL", true);
    setupCombo (parRouteBox,    { "All Bus", "Stage Mics" }, parRouteLbl, "PAR ROUTE", true);

    eqLowFreqBox.addItemList  ({ "60 Hz", "110 Hz", "220 Hz" }, 1);
    eqMidFreqBox.addItemList  ({ "700 Hz", "1.6 kHz", "3.2 kHz", "4.8 kHz" }, 1);
    eqHighFreqBox.addItemList ({ "10 kHz", "12 kHz", "16 kHz" }, 1);
    addAndMakeVisible (eqLowFreqBox);
    addAndMakeVisible (eqMidFreqBox);
    addAndMakeVisible (eqHighFreqBox);

    setupKnob (motionRateSlider,  motionRateLbl,  "RATE (Hz)", true);
    setupKnob (motionDepthSlider, motionDepthLbl, "DEPTH",     true);
    setupKnob (inGainSlider,      inGainLbl,      "INPUT",     true);
    setupKnob (glueDriveSlider,   glueDriveLbl,   "GLUE",      true);

    // Controles de atriles (sobre barra oscura del centro)
    setupStandKnob (mic1GainSlider, mic1SelBtn, "1: CLOSE", 0);
    setupStandKnob (mic2GainSlider, mic2SelBtn, "2: SHIFT", 1);
    setupStandKnob (mic3GainSlider, mic3SelBtn, "3: FAR L", 2);
    setupStandKnob (mic4GainSlider, mic4SelBtn, "4: FAR R", 3);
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

    setupKnob (pairWidthSlider, pairWidthLbl, "SHIFT WIDE", false);
    setupKnob (airTailSlider,   airTailLbl,   "AIR / TAIL", false);

    setupKnob (chMixSlider,     chMixLbl,     "SEND",      true);
    setupKnob (chDecaySlider,   chDecayLbl,   "FEEDBACK",  true);
    setupKnob (chPreSlider,     chPreLbl,     "TIME (ms)", true);
    setupKnob (chWidthSlider,   chWidthLbl,   "WIDTH",     true);

    setupKnob (eqHpfSlider,     eqHpfLbl,     "HPF",  true);
    setupKnob (eqLowSlider,     eqLowLbl,     "LOW",  true);
    setupKnob (eqMidSlider,     eqMidLbl,     "MID",  true);
    setupKnob (eqHighSlider,    eqHighLbl,    "HIGH", true);
    setupKnob (eqAirSlider,     eqAirLbl,     "AIR",  true);

    setupKnob (compThreshSlider, compThreshLbl, "THRESHOLD", true);
    setupKnob (compMixSlider,    compMixLbl,    "MIX",       true);
    setupKnob (parAmtSlider,     parAmtLbl,     "PAR BLEND", true);
    setupKnob (outGainSlider,    outGainLbl,    "OUTPUT",    true);

    auto& v = audioProcessor.apvts;
    phaseAlignAtt = std::make_unique<ButtonAtt> (v, "phaseAlign", phaseAlignBtn);
    phaseInvAtt   = std::make_unique<ButtonAtt> (v, "phaseInvert", phaseInvBtn);
    hqModeAtt     = std::make_unique<ButtonAtt> (v, "hqMode", hqModeBtn);
    motionOnAtt   = std::make_unique<ButtonAtt> (v, "motionOn", motionOnBtn);
    roomDeMudAtt  = std::make_unique<ButtonAtt> (v, "roomDeMud", roomDeMudBtn);
    mainStereoAtt = std::make_unique<ButtonAtt> (v, "mainStereo", mainStereoBtn);
    roomOnAtt     = std::make_unique<ButtonAtt> (v, "roomOn", roomOnBtn);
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
    eqLowFreqAtt   = std::make_unique<ComboAtt> (v, "eqLowFreq", eqLowFreqBox);
    eqMidFreqAtt   = std::make_unique<ComboAtt> (v, "eqMidFreq", eqMidFreqBox);
    eqHighFreqAtt  = std::make_unique<ComboAtt> (v, "eqHighFreq", eqHighFreqBox);
    compAtt        = std::make_unique<ComboAtt> (v, "compType", compBox);
    parRouteAtt    = std::make_unique<ComboAtt> (v, "parCompRoute", parRouteBox);

    sourceBox.onUserPopupOpened = [this]
    {
        sourcePopupWasActive = true;
        sourceGraceTicks = 4;
    };

    sourceBox.onChange = [this]
    {
        if (! isApplyingPreset && (sourceBox.isPopupActive() || sourcePopupWasActive))
        {
            sourcePopupWasActive = false;
            sourceGraceTicks = 0;
            const int srcIdx = sourceBox.getSelectedItemIndex();
            const bool isMonoSource = (srcIdx == 0 || srcIdx == 4 || srcIdx == 6);
            if (auto* pMainSt = audioProcessor.apvts.getParameter ("mainStereo"))
            {
                pMainSt->beginChangeGesture();
                pMainSt->setValueNotifyingHost (isMonoSource ? 0.0f : 1.0f);
                pMainSt->endChangeGesture();
            }
        }
        roomPad.repaint();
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
    airTailAtt     = std::make_unique<SliderAtt> (v, "roomAirTail", airTailSlider);
    chMixAtt       = std::make_unique<SliderAtt> (v, "chamberMix", chMixSlider);
    chDecayAtt     = std::make_unique<SliderAtt> (v, "chamberDecay", chDecaySlider);
    chPreAtt       = std::make_unique<SliderAtt> (v, "chamberPreDelay", chPreSlider);
    chPreSlider.textFromValueFunction = [] (double val) { return juce::String (static_cast<int> (std::round (val))) + " ms"; };
    chPreSlider.updateText();

    chWidthAtt     = std::make_unique<SliderAtt> (v, "chamberWidth", chWidthSlider);
    eqHpfAtt       = std::make_unique<SliderAtt> (v, "eqHpf", eqHpfSlider);
    eqLowAtt       = std::make_unique<SliderAtt> (v, "eqLow", eqLowSlider);
    eqMidAtt       = std::make_unique<SliderAtt> (v, "eqMid", eqMidSlider);
    eqHighAtt      = std::make_unique<SliderAtt> (v, "eqHigh", eqHighSlider);
    eqAirAtt       = std::make_unique<SliderAtt> (v, "eqAir", eqAirSlider);
    compThreshAtt  = std::make_unique<SliderAtt> (v, "compThresh", compThreshSlider);
    compMixAtt     = std::make_unique<SliderAtt> (v, "compMix", compMixSlider);
    parAmtAtt      = std::make_unique<SliderAtt> (v, "parCompAmt", parAmtSlider);
    outGainAtt     = std::make_unique<SliderAtt> (v, "outputGain", outGainSlider);

    updateSoloButtonsUI();
    updateModeVisuals (static_cast<int> (audioProcessor.apvts.getRawParameterValue ("mode")->load()));
    updateRightRackLabels (static_cast<int> (audioProcessor.apvts.getRawParameterValue ("chamberType")->load()));
    startTimerHz (15);
}

ShangriLabModernEditor::~ShangriLabModernEditor()
{
    endLinkedFarGesture();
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

void ShangriLabModernEditor::timerCallback()
{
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

    const int modeIdx = static_cast<int> (audioProcessor.apvts.getRawParameterValue ("mode")->load());
    if (modeIdx != lastModeIdx)
        updateModeVisuals (modeIdx);

    const int chIdx = static_cast<int> (audioProcessor.apvts.getRawParameterValue ("chamberType")->load());
    if (chIdx != lastChamberTypeIdx)
        updateRightRackLabels (chIdx);

    const auto curIrName = audioProcessor.getLoadedIRName();
    if (curIrName != lastIrName)
    {
        lastIrName = curIrName;
        irNameLbl.setText (lastIrName, juce::dontSendNotification);
    }
}

void ShangriLabModernEditor::updateHqModeButtonText()
{
    lastHqBtnState = hqModeBtn.getToggleState();
    hqModeBtn.setButtonText (lastHqBtnState ? "MIXING 4x HQ" : "TRACKING 0ms");
}

void ShangriLabModernEditor::updateRightRackLabels (int chamberIdx)
{
    lastChamberTypeIdx = chamberIdx;
    const bool isDelayMode = (chamberIdx == 0 || chamberIdx == 1);
    chDecayLbl.setText (isDelayMode ? "FEEDBACK" : "DECAY", juce::dontSendNotification);
    chPreLbl.setText   (isDelayMode ? "TIME (ms)" : "PRE-DELAY", juce::dontSendNotification);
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

    setParam ("motionOn", 0.0f);
    setParam ("motionRouting", 0.0f);
    setParam ("motionMode", 0.0f);
    setParam ("motionRate", 0.35f);
    setParam ("motionDepth", 0.25f);
    setParam ("roomOn", 1.0f);
    setParam ("roomDeMud", 0.0f);
    setParam ("mode", 1.0f);
    setParam ("chainOrder", 0.0f);
    setParam ("phaseAlign", 1.0f);
    setParam ("phaseInvert", 0.0f);
    setParam ("mainStereo", 0.0f);
    setParam ("monitorType", 0.0f);
    setParam ("pairSpread", 1.0f);
    setParam ("roomAirTail", 0.42f);
    setParam ("preampCircuit", 0.0f);
    setParam ("glueDrive", 0.25f);
    setParam ("chamberOn", 1.0f);
    setParam ("chamberType", 0.0f);
    setParam ("chamberMix", 0.16f);
    setParam ("chamberDecay", 0.48f);
    setParam ("chamberPreDelay", 250.0f);
    setParam ("chamberWidth", 1.0f);
    setParam ("parCompOn", 0.0f);
    setParam ("parCompAmt", 0.35f);
    setParam ("parCompRoute", 1.0f);
    setParam ("eqOn", 1.0f);
    setParam ("eqType", 0.0f);
    setParam ("eqHpf", 20.0f);
    setParam ("eqLowFreq", 1.0f);  setParam ("eqLow", 0.0f);
    setParam ("eqMidFreq", 1.0f);  setParam ("eqMid", 0.0f);
    setParam ("eqHighFreq", 1.0f); setParam ("eqHigh", 0.0f);
    setParam ("eqAir", 0.0f);
    setParam ("compOn", 1.0f);
    setParam ("compType", 0.0f);
    setParam ("compThresh", -16.0f);
    setParam ("compMix", 0.30f);
    setParam ("compScLink", 1.0f);
    setParam ("compScFilter", 0.0f);
    setParam ("inputGain", 0.0f);
    setParam ("outputGain", 0.0f);

    switch (idx)
    {
        case 0: // 01. Pop Lead Vocal (EP-1 Glue + Fresh Air)
            setParam ("source", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("motionOn", 1.0f); setParam ("motionRouting", 0.0f); setParam ("motionMode", 0.0f); setParam ("motionRate", 0.28f); setParam ("motionDepth", 0.22f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.38f);
            setMics (0.0f, 0.14f, 1.0f, 0.0f, 0.30f, 0.24f, -0.58f, 0.76f, 0.14f, 0.58f, 0.76f, 0.14f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 0.0f); setParam ("chamberMix", 0.18f); setParam ("chamberDecay", 0.45f); setParam ("chamberPreDelay", 250.0f);
            setParam ("eqType", 2.0f); setParam ("eqHpf", 88.0f); setParam ("eqHigh", 1.5f); setParam ("eqAir", 0.36f);
            setParam ("compType", 0.0f); setParam ("compThresh", -17.0f); setParam ("compMix", 0.28f);
            break;

        case 1: // 02. Modern Dry Booth - Intimate Pop Vocal
            setParam ("source", 0.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("roomDeMud", 1.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.34f);
            setMics (0.0f, 0.12f, 1.02f, 0.0f, 0.24f, 0.18f, -0.45f, 0.68f, 0.0f, 0.45f, 0.68f, 0.0f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 2.0f); setParam ("chamberMix", 0.14f); setParam ("chamberDecay", 0.52f); setParam ("chamberPreDelay", 22.0f);
            setParam ("eqType", 0.0f); setParam ("eqHpf", 92.0f); setParam ("eqAir", 0.28f);
            setParam ("compType", 1.0f); setParam ("compThresh", -18.0f); setParam ("compMix", 0.65f);
            break;

        case 2: // 03. Vocal Wide Chorus (MicroShift Loose)
            setParam ("source", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("motionOn", 1.0f); setParam ("motionRouting", 2.0f); setParam ("motionMode", 1.0f); setParam ("motionRate", 0.42f); setParam ("motionDepth", 0.40f);
            setParam ("pairSpread", 1.35f);
            setMics (0.0f, 0.18f, 0.85f, 0.0f, 0.82f, 0.56f, -0.78f, 0.84f, 0.32f, 0.78f, 0.84f, 0.32f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 1.0f); setParam ("chamberMix", 0.24f); setParam ("chamberDecay", 0.58f); setParam ("chamberPreDelay", 375.0f);
            setParam ("eqType", 2.0f); setParam ("eqHpf", 110.0f); setParam ("eqAir", 0.45f);
            setParam ("compType", 0.0f); setParam ("compThresh", -18.0f); setParam ("compMix", 0.34f);
            break;

        case 3: // 04. Modern Pop/Rock Drums (OTT Punch)
            setParam ("chainOrder", 2.0f); setParam ("source", 1.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.28f);
            setMics (0.0f, 0.20f, 0.95f, 0.0f, 0.50f, 0.45f, -0.74f, 0.82f, 0.40f, 0.74f, 0.82f, 0.40f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 3.0f); setParam ("eqLow", 1.8f); setParam ("eqHigh", 1.4f); setParam ("eqAir", 0.18f);
            setParam ("compType", 0.0f); setParam ("compThresh", -20.0f); setParam ("compMix", 0.32f);
            setParam ("parCompOn", 1.0f); setParam ("parCompRoute", 1.0f); setParam ("parCompAmt", 0.38f);
            break;

        case 4: // 05. Dry Booth - Tight Electronic Drums
            setParam ("chainOrder", 2.0f); setParam ("source", 1.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("mainStereo", 1.0f);
            setParam ("preampCircuit", 2.0f); setParam ("glueDrive", 0.24f);
            setMics (0.0f, 0.16f, 1.0f, 0.0f, 0.36f, 0.32f, -0.52f, 0.70f, 0.16f, 0.52f, 0.70f, 0.16f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 0.0f); setParam ("eqLow", 1.5f); setParam ("eqAir", 0.20f);
            setParam ("compType", 2.0f); setParam ("compThresh", -16.0f); setParam ("compMix", 0.80f);
            break;

        case 5: // 06. Guitar / Piano / Synth - Wide Glass Room
            setParam ("source", 2.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("motionOn", 1.0f); setParam ("motionRouting", 0.0f); setParam ("motionMode", 0.0f); setParam ("motionRate", 0.32f); setParam ("motionDepth", 0.28f);
            setParam ("preampCircuit", 3.0f); setParam ("glueDrive", 0.22f);
            setMics (0.0f, 0.24f, 0.92f, 0.0f, 0.62f, 0.44f, -0.72f, 0.82f, 0.36f, 0.72f, 0.82f, 0.36f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 3.0f); setParam ("chamberMix", 0.22f); setParam ("chamberDecay", 0.76f); setParam ("chamberPreDelay", 26.0f);
            setParam ("eqType", 1.0f); setParam ("eqAir", 0.30f);
            setParam ("compType", 1.0f); setParam ("compThresh", -15.0f); setParam ("compMix", 0.55f);
            break;

        case 6: // 07. Synth Pad - Micro-Motion Wide Orbit
            setParam ("source", 2.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("motionOn", 1.0f); setParam ("motionRouting", 1.0f); setParam ("motionMode", 1.0f); setParam ("motionRate", 0.52f); setParam ("motionDepth", 0.68f);
            setParam ("preampCircuit", 3.0f); setParam ("glueDrive", 0.18f);
            setMics (0.0f, 0.30f, 0.82f, 0.0f, 0.86f, 0.55f, -0.84f, 0.88f, 0.45f, 0.84f, 0.88f, 0.45f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 3.0f); setParam ("chamberMix", 0.34f); setParam ("chamberDecay", 0.88f); setParam ("chamberPreDelay", 35.0f);
            setParam ("eqType", 2.0f); setParam ("eqAir", 0.42f);
            setParam ("compType", 0.0f); setParam ("compThresh", -16.0f); setParam ("compMix", 0.24f);
            break;

        case 7: // 08. Modern Guitar Cab Mono - Tight Focus
            setParam ("chainOrder", 2.0f); setParam ("source", 4.0f); setParam ("room", 1.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.38f);
            setMics (0.05f, 0.14f, 1.04f, 0.0f, 0.32f, 0.34f, -0.56f, 0.72f, 0.14f, 0.56f, 0.72f, 0.14f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 0.0f); setParam ("chamberMix", 0.14f); setParam ("chamberDecay", 0.40f); setParam ("chamberPreDelay", 250.0f);
            setParam ("eqType", 0.0f); setParam ("eqMid", 1.4f); setParam ("eqAir", 0.16f);
            setParam ("compType", 1.0f); setParam ("compThresh", -18.0f); setParam ("compMix", 0.55f);
            break;

        case 8: // 09. Stereo Guitar Wall - MicroShift + Ping-Pong
            setParam ("chainOrder", 2.0f); setParam ("source", 5.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f); setParam ("roomDeMud", 1.0f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.30f); setParam ("pairSpread", 1.30f);
            setMics (0.0f, 0.20f, 0.94f, 0.0f, 0.76f, 0.50f, -0.80f, 0.84f, 0.36f, 0.80f, 0.84f, 0.36f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 1.0f); setParam ("chamberMix", 0.24f); setParam ("chamberDecay", 0.56f); setParam ("chamberPreDelay", 375.0f);
            setParam ("eqType", 2.0f); setParam ("eqAir", 0.25f);
            setParam ("compType", 1.0f); setParam ("compThresh", -16.0f); setParam ("compMix", 0.50f);
            break;

        case 9: // 10. Modern Bass Rig - Clean Sub + EP-1
            setParam ("chainOrder", 2.0f); setParam ("source", 6.0f); setParam ("room", 1.0f); setParam ("walls", 0.0f); setParam ("roomAirTail", 0.18f);
            setParam ("preampCircuit", 0.0f); setParam ("glueDrive", 0.40f);
            setMics (0.0f, 0.15f, 1.05f, 0.0f, 0.28f, 0.22f, -0.48f, 0.70f, 0.0f, 0.48f, 0.70f, 0.0f);
            setParam ("chamberOn", 0.0f);
            setParam ("eqType", 0.0f); setParam ("eqLow", 2.0f); setParam ("eqHpf", 32.0f);
            setParam ("compType", 1.0f); setParam ("compThresh", -18.0f); setParam ("compMix", 0.80f); setParam ("compScFilter", 1.0f);
            break;

        case 10: // 11. Hi-Fi Reference Monitors - Studio Re-Mic
            setParam ("chainOrder", 2.0f); setParam ("source", 3.0f); setParam ("monitorType", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("mainStereo", 1.0f);
            setParam ("motionOn", 1.0f); setParam ("motionRouting", 2.0f); setParam ("motionMode", 0.0f); setParam ("motionRate", 0.25f); setParam ("motionDepth", 0.30f);
            setMics (0.0f, 0.22f, 0.96f, 0.0f, 0.52f, 0.38f, -0.66f, 0.80f, 0.28f, 0.66f, 0.80f, 0.28f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 2.0f); setParam ("chamberMix", 0.14f); setParam ("chamberPreDelay", 24.0f);
            setParam ("eqType", 1.0f); setParam ("eqAir", 0.18f);
            setParam ("compType", 2.0f); setParam ("compThresh", -14.0f); setParam ("compMix", 0.75f);
            break;

        case 11: // 12. Glass Hall - 100% Wet Modern Reverb Bus
            setParam ("mode", 0.0f); setParam ("source", 0.0f); setParam ("room", 0.0f); setParam ("walls", 1.0f); setParam ("roomDeMud", 1.0f); setParam ("roomAirTail", 0.72f);
            setMics (0.0f, 0.18f, 0.0f, 0.0f, 0.68f, 0.60f, -0.80f, 0.86f, 0.66f, 0.80f, 0.86f, 0.66f);
            setParam ("chamberOn", 1.0f); setParam ("chamberType", 3.0f); setParam ("chamberMix", 0.36f); setParam ("chamberDecay", 0.86f); setParam ("chamberPreDelay", 28.0f);
            setParam ("eqOn", 1.0f); setParam ("eqHpf", 150.0f); setParam ("eqAir", 0.30f); setParam ("compOn", 0.0f);
            break;

        default: break;
    }

    const int finalSrc = static_cast<int> (audioProcessor.apvts.getRawParameterValue ("source")->load());
    sourceBox.setSelectedItemIndex (finalSrc, juce::dontSendNotification);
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

void ShangriLabModernEditor::setupKnob (juce::Slider& slider, juce::Label& label, const juce::String& text, bool onLightPanel)
{
    slider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
    slider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 54, 15);
    slider.setNumDecimalPlacesToDisplay (2);
    slider.setColour (juce::Slider::textBoxBackgroundColourId, juce::Colour (0xff171c24));
    slider.setColour (juce::Slider::textBoxTextColourId, juce::Colour (0xffedf4fc));
    slider.setColour (juce::Slider::textBoxOutlineColourId, juce::Colour (0xff3a4554));
    addAndMakeVisible (slider);

    label.setText (text, juce::dontSendNotification);
    label.setJustificationType (juce::Justification::centred);
    label.setColour (juce::Label::textColourId, onLightPanel ? juce::Colour (0xff1a2028) : juce::Colour (0xff90d8ff));
    label.setFont (juce::Font (juce::FontOptions (9.0f).withStyle ("Bold")));
    addAndMakeVisible (label);
}

void ShangriLabModernEditor::setupStandKnob (juce::Slider& slider, juce::TextButton& selectBtn, const juce::String& text, int standIdx)
{
    slider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
    slider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 54, 15);
    slider.setNumDecimalPlacesToDisplay (2);
    slider.setColour (juce::Slider::textBoxBackgroundColourId, juce::Colour (0xff141920));
    slider.setColour (juce::Slider::textBoxTextColourId, juce::Colour (0xffedf4fc));
    slider.setColour (juce::Slider::textBoxOutlineColourId, juce::Colour (0xff384454));
    slider.onDragStart = [this, standIdx] { roomPad.setSelectedStand (standIdx); };
    addAndMakeVisible (slider);

    selectBtn.setButtonText (text);
    selectBtn.setClickingTogglesState (false);
    selectBtn.onClick = [this, standIdx] { roomPad.setSelectedStand (standIdx); };
    addAndMakeVisible (selectBtn);
}

void ShangriLabModernEditor::setupCombo (juce::ComboBox& box, const juce::StringArray& items, juce::Label& label, const juce::String& text, bool onLightPanel)
{
    box.addItemList (items, 1);
    addAndMakeVisible (box);

    label.setText (text, juce::dontSendNotification);
    label.setJustificationType (juce::Justification::centredLeft);
    label.setColour (juce::Label::textColourId, onLightPanel ? juce::Colour (0xff1f2630) : juce::Colour (0xffb5c7db));
    label.setFont (juce::Font (juce::FontOptions (8.8f).withStyle ("Bold")));
    addAndMakeVisible (label);
}

void ShangriLabModernEditor::rebuildBackgroundCache()
{
    const int w = std::max (1, getWidth());
    const int h = std::max (1, getHeight());
    constexpr int retinaScale = 2;

    cachedBgImage = juce::Image (juce::Image::RGB, w * retinaScale, h * retinaScale, true);
    juce::Graphics g (cachedBgImage);
    g.addTransform (juce::AffineTransform::scale (static_cast<float> (retinaScale)));
    g.setImageResamplingQuality (juce::Graphics::highResamplingQuality);

    auto bounds = getLocalBounds();

    // Chasis exterior en grafito anodizado oscuro
    juce::ColourGradient chassisBg (juce::Colour (0xff202630), 0.0f, 0.0f,
                                    juce::Colour (0xff11151b), 0.0f, static_cast<float> (h), false);
    g.setGradientFill (chassisBg);
    g.fillRect (bounds);

    auto drawSideRail = [&] (juce::Rectangle<int> r)
    {
        juce::ColourGradient rail (juce::Colour (0xff28303b), static_cast<float> (r.getX()), 0.0f,
                                   juce::Colour (0xff0e1218), static_cast<float> (r.getRight()), 0.0f, false);
        g.setGradientFill (rail);
        g.fillRect (r);
        g.setColour (juce::Colour (0xff4e5c70).withAlpha (0.35f));
        g.drawVerticalLine (r.getX() + 1, 0.0f, static_cast<float> (h));
        g.drawVerticalLine (r.getRight() - 2, 0.0f, static_cast<float> (h));
    };
    drawSideRail (bounds.removeFromLeft (18));
    drawSideRail (bounds.removeFromRight (18));

    // Header oscuro Hi-Fi
    auto header = bounds.removeFromTop (68);
    g.setColour (juce::Colour (0xff12171f));
    g.fillRect (header);
    g.setColour (juce::Colour (0xff48aef7).withAlpha (0.55f));
    g.drawHorizontalLine (header.getBottom() - 1, static_cast<float> (header.getX()), static_cast<float> (header.getRight()));

    // Titulo vectorial luminoso SHANGRI-LAB MODERN
    g.setFont (juce::Font (juce::FontOptions (22.0f).withStyle ("Bold")));
    g.setColour (juce::Colour (0xff6cc6ff).withAlpha (0.28f));
    g.drawText ("SHANGRI-LAB MODERN", header.reduced (14, 7).removeFromTop (28).translated (0, 1), juce::Justification::centredLeft);
    g.setColour (juce::Colour (0xfff4f9ff));
    g.drawText ("SHANGRI-LAB MODERN", header.reduced (14, 7).removeFromTop (28), juce::Justification::centredLeft);

    g.setColour (juce::Colour (0xff78c8ff));
    g.setFont (juce::Font (juce::FontOptions (9.1f).withStyle ("Bold")));
    g.drawText ("HI-FI MODERN ROOMS  |  3D MICROSHIFT STAGE  |  EP-1 GLUE & OTT",
                header.reduced (14, 0).withTrimmedTop (39), juce::Justification::centredLeft);

    // Barra de presets oscura
    auto presetBar = bounds.removeFromTop (32);
    g.setColour (juce::Colour (0xff171d26));
    g.fillRect (presetBar);
    g.setColour (juce::Colour (0xff3c4859));
    g.drawHorizontalLine (presetBar.getBottom() - 1, static_cast<float> (presetBar.getX()), static_cast<float> (presetBar.getRight()));

    // Paneles de Titanio / Aluminio Cepillado Claro (como la simulacion aprobada)
    auto drawTitaniumPanel = [&] (juce::Rectangle<int> r, const juce::String& title)
    {
        juce::ColourGradient metal (juce::Colour (0xffcfd5dd), static_cast<float> (r.getX()), static_cast<float> (r.getY()),
                                    juce::Colour (0xff9aa2ad), static_cast<float> (r.getX()), static_cast<float> (r.getBottom()), false);
        g.setGradientFill (metal);
        g.fillRoundedRectangle (r.toFloat(), 6.0f);

        // Micro-lineas sutiles de aluminio cepillado horizontal
        g.setColour (juce::Colours::white.withAlpha (0.045f));
        for (int y = r.getY() + 4; y < r.getBottom() - 4; y += 3)
            g.drawHorizontalLine (y, static_cast<float> (r.getX() + 4), static_cast<float> (r.getRight() - 4));

        // Borde metalico limpio
        g.setColour (juce::Colour (0xffedf2f7).withAlpha (0.70f));
        g.drawRoundedRectangle (r.toFloat().reduced (0.5f), 6.0f, 1.0f);
        g.setColour (juce::Colour (0xff394352));
        g.drawRoundedRectangle (r.toFloat(), 6.0f, 1.2f);

        // Tornillos mecanizados
        g.setColour (juce::Colour (0xff3f4854));
        g.fillEllipse (static_cast<float> (r.getX() + 6), static_cast<float> (r.getY() + 6), 5.5f, 5.5f);
        g.fillEllipse (static_cast<float> (r.getRight() - 12), static_cast<float> (r.getY() + 6), 5.5f, 5.5f);

        g.setColour (juce::Colour (0xff141921));
        g.setFont (juce::Font (juce::FontOptions (10.2f).withStyle ("Bold")));
        g.drawText (title, r.reduced (18, 5).removeFromTop (16), juce::Justification::centredLeft);
    };

    // Panel central oscuro (enmarca el stage 3D y los 4 atriles)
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

    if (stageExpanded)
    {
        drawDarkStagePanel ({ 24, 108, 1212, 668 }, "MODERN 3D STAGE  (EXPANDED VIEW)");
    }
    else
    {
        drawTitaniumPanel  ({ 24,   108, 256, 450 }, "MICRO-MOTION & ROOM");
        drawDarkStagePanel ({ 292,  108, 656, 450 }, "MODERN 3D STAGE");
        drawTitaniumPanel  ({ 960,  108, 276, 450 }, "MODERN DELAY & CHAMBER");
        drawTitaniumPanel  ({ 24,   568, 576, 208 }, "MODERN SURGICAL EQ");
        drawTitaniumPanel  ({ 612,  568, 476, 208 }, "MODERN DYNAMICS & PARALLEL");
        drawTitaniumPanel  ({ 1100, 568, 136, 208 }, "MASTER");

        // Divisores limpios internos
        g.setColour (juce::Colour (0xff5c6675).withAlpha (0.55f));
        g.drawHorizontalLine (286, 36.0f, 268.0f);
        g.drawHorizontalLine (394, 36.0f, 268.0f);
        g.drawVerticalLine (916, 598.0f, 766.0f);
    }

    cachedBgExpanded = stageExpanded;
    cachedBgW = w;
    cachedBgH = h;
}

void ShangriLabModernEditor::paint (juce::Graphics& g)
{
    if (! cachedBgImage.isValid() || cachedBgExpanded != stageExpanded
        || cachedBgW != getWidth() || cachedBgH != getHeight())
    {
        rebuildBackgroundCache();
    }

    g.drawImage (cachedBgImage, getLocalBounds().toFloat(), juce::RectanglePlacement::stretchToFit);
}

void ShangriLabModernEditor::resized()
{
    modeLbl.setBounds       (390, 10, 96, 13);  modeBox.setBounds       (390, 25, 100, 25);
    chainLbl.setBounds      (500, 10, 165, 13); chainBox.setBounds      (500, 25, 176, 25);
    phaseAlignBtn.setBounds (688, 9,  112, 23);
    phaseInvBtn.setBounds   (688, 36, 112, 23);
    vuMeter.setBounds       (812, 6,  312, 56);
    vuModeBtn.setBounds     (1134, 20, 94, 26);

    presetLbl.setBounds     (32,  73, 58,  22);
    presetBox.setBounds     (92,  73, 250, 22);
    snapCenterBtn.setBounds (362, 73, 106, 22);
    link34Btn.setBounds     (476, 73, 86,  22);
    centerSelBtn.setBounds  (570, 73, 92,  22);
    hqModeBtn.setBounds     (896, 73, 132, 22);
    tipsBtn.setBounds       (1038, 73, 74,  22);
    expandStageBtn.setBounds(1120, 73, 110, 22);

    const bool showRacks = ! stageExpanded;
    for (auto* c : std::initializer_list<juce::Component*> {
        &motionOnBtn, &motionRouteLbl, &motionRouteBox, &motionModeLbl, &motionModeBox,
        &motionRateLbl, &motionRateSlider, &motionDepthLbl, &motionDepthSlider,
        &sourceLbl, &sourceBox, &monitorLbl, &monitorBox, &roomLbl, &roomBox, &wallsLbl, &wallsBox,
        &preampLbl, &preampBox, &inGainLbl, &inGainSlider, &glueDriveLbl, &glueDriveSlider,
        &chamberOnBtn, &chamberLbl, &chamberBox, &loadIRBtn, &irNameLbl,
        &chMixLbl, &chMixSlider, &chDecayLbl, &chDecaySlider, &chPreLbl, &chPreSlider, &chWidthLbl, &chWidthSlider,
        &eqOnBtn, &eqTypeLbl, &eqTypeBox,
        &eqHpfLbl, &eqHpfSlider, &eqLowLbl, &eqLowSlider, &eqLowFreqBox,
        &eqMidLbl, &eqMidSlider, &eqMidFreqBox, &eqHighLbl, &eqHighSlider, &eqHighFreqBox,
        &eqAirLbl, &eqAirSlider,
        &compOnBtn, &compLbl, &compBox, &compScLinkBtn, &compScFiltBtn,
        &compThreshLbl, &compThreshSlider, &compMixLbl, &compMixSlider,
        &parCompOnBtn, &parAmtLbl, &parAmtSlider, &parRouteLbl, &parRouteBox,
        &outGainLbl, &outGainSlider
    })
    {
        c->setVisible (showRacks);
    }

    if (stageExpanded)
    {
        roomDeMudBtn.setBounds  (928,  113, 80,  20);
        mainStereoBtn.setBounds (1016, 113, 114, 20);
        roomOnBtn.setBounds     (1138, 113, 86,  20);
        roomPad.setBounds       (36,   138, 1188, 534);

        const int yBtn = 678, yKnb = 698;
        mic1SelBtn.setBounds (130, yBtn, 76, 17); mic1GainSlider.setBounds (134, yKnb, 68, 68); solo1Btn.setBounds (204, yKnb + 18, 22, 22);
        mic2SelBtn.setBounds (310, yBtn, 76, 17); mic2GainSlider.setBounds (314, yKnb, 68, 68); solo2Btn.setBounds (384, yKnb + 18, 22, 22);
        mic3SelBtn.setBounds (490, yBtn, 76, 17); mic3GainSlider.setBounds (494, yKnb, 68, 68); solo3Btn.setBounds (564, yKnb + 18, 22, 22);
        mic4SelBtn.setBounds (670, yBtn, 76, 17); mic4GainSlider.setBounds (674, yKnb, 68, 68); solo4Btn.setBounds (744, yKnb + 18, 22, 22);
        pairWidthLbl.setBounds (840,  yBtn + 2, 96, 13); pairWidthSlider.setBounds (854,  yKnb, 68, 68);
        airTailLbl.setBounds   (1010, yBtn + 2, 96, 13); airTailSlider.setBounds   (1024, yKnb, 68, 68);
        return;
    }

    // Panel Izquierdo Arriba: MICRO-MOTION
    motionOnBtn.setBounds       (36,  132, 232, 22);
    motionRouteLbl.setBounds    (36,  158, 112, 12); motionRouteBox.setBounds    (36,  171, 112, 22);
    motionModeLbl.setBounds     (156, 158, 112, 12); motionModeBox.setBounds     (156, 171, 112, 22);
    motionRateLbl.setBounds     (46,  198, 92,  12); motionRateSlider.setBounds  (56,  211, 70,  68);
    motionDepthLbl.setBounds    (166, 198, 92,  12); motionDepthSlider.setBounds (176, 211, 70,  68);

    // Panel Izquierdo Medio: SOURCE / MONITOR / ROOM / ACOUSTICS
    sourceLbl.setBounds   (36,  294, 112, 12); sourceBox.setBounds   (36,  307, 112, 22);
    monitorLbl.setBounds  (156, 294, 112, 12); monitorBox.setBounds  (156, 307, 112, 22);
    roomLbl.setBounds     (36,  337, 112, 12); roomBox.setBounds     (36,  350, 112, 22);
    wallsLbl.setBounds    (156, 337, 112, 12); wallsBox.setBounds    (156, 350, 112, 22);

    // Panel Izquierdo Abajo: EP-1 GLUE & PREAMP
    preampLbl.setBounds    (46,  402, 212, 12); preampBox.setBounds       (46,  415, 212, 22);
    inGainLbl.setBounds    (46,  444, 92,  12); inGainSlider.setBounds    (56,  458, 70,  82);
    glueDriveLbl.setBounds (166, 444, 92,  12); glueDriveSlider.setBounds (176, 458, 70,  82);

    // Panel Central: MODERN 3D STAGE
    roomDeMudBtn.setBounds  (640, 113, 80,  20);
    mainStereoBtn.setBounds (728, 113, 114, 20);
    roomOnBtn.setBounds     (850, 113, 86,  20);
    roomPad.setBounds       (304, 136, 632, 326);

    mic1SelBtn.setBounds (308, 467, 72, 16); mic1GainSlider.setBounds (310, 484, 68, 66); solo1Btn.setBounds (379, 501, 20, 20);
    mic2SelBtn.setBounds (414, 467, 72, 16); mic2GainSlider.setBounds (416, 484, 68, 66); solo2Btn.setBounds (485, 501, 20, 20);
    mic3SelBtn.setBounds (520, 467, 72, 16); mic3GainSlider.setBounds (522, 484, 68, 66); solo3Btn.setBounds (591, 501, 20, 20);
    mic4SelBtn.setBounds (626, 467, 72, 16); mic4GainSlider.setBounds (628, 484, 68, 66); solo4Btn.setBounds (697, 501, 20, 20);
    pairWidthLbl.setBounds (728, 469, 98, 13); pairWidthSlider.setBounds (742, 484, 68, 66);
    airTailLbl.setBounds   (834, 469, 98, 13); airTailSlider.setBounds   (848, 484, 68, 66);

    // Panel Derecho: MODERN DELAY & CHAMBER
    chamberOnBtn.setBounds (1154, 113, 70, 20);
    chamberLbl.setBounds   (972, 140, 160, 13); chamberBox.setBounds (972, 154, 252, 24);
    loadIRBtn.setBounds    (972, 186, 114, 24); irNameLbl.setBounds  (1092, 186, 132, 24);

    chMixLbl.setBounds   (990,  238, 96, 13); chMixSlider.setBounds   (998,  253, 80, 88);
    chDecayLbl.setBounds (1110, 238, 96, 13); chDecaySlider.setBounds (1118, 253, 80, 88);
    chPreLbl.setBounds   (990,  384, 96, 13); chPreSlider.setBounds   (998,  399, 80, 88);
    chWidthLbl.setBounds (1110, 384, 96, 13); chWidthSlider.setBounds (1118, 399, 80, 88);

    // Panel Abajo Izquierda: MODERN SURGICAL EQ (5 Perillas: HPF, LOW, MID, HIGH, AIR)
    eqOnBtn.setBounds   (516, 573, 72, 21);
    eqTypeLbl.setBounds (38,  596, 80, 12); eqTypeBox.setBounds (124, 594, 214, 21);

    eqHpfLbl.setBounds  (50,  628, 84, 13); eqHpfSlider.setBounds  (56,  642, 72, 82);
    eqLowLbl.setBounds  (160, 628, 84, 13); eqLowSlider.setBounds  (166, 642, 72, 82); eqLowFreqBox.setBounds  (163, 738, 78, 20);
    eqMidLbl.setBounds  (270, 628, 84, 13); eqMidSlider.setBounds  (276, 642, 72, 82); eqMidFreqBox.setBounds  (273, 738, 78, 20);
    eqHighLbl.setBounds (380, 628, 84, 13); eqHighSlider.setBounds (386, 642, 72, 82); eqHighFreqBox.setBounds (383, 738, 78, 20);
    eqAirLbl.setBounds  (490, 628, 84, 13); eqAirSlider.setBounds  (496, 642, 72, 82);

    // Panel Abajo Centro: MODERN DYNAMICS & PARALLEL
    compOnBtn.setBounds     (998, 573, 78, 21);
    compLbl.setBounds       (626, 595, 140, 12); compBox.setBounds       (626, 608, 152, 21);
    compScLinkBtn.setBounds (786, 595, 114, 19);
    compScFiltBtn.setBounds (786, 617, 114, 19);

    compThreshLbl.setBounds (632, 648, 86, 13); compThreshSlider.setBounds (638, 662, 74, 84);
    compMixLbl.setBounds    (762, 648, 86, 13); compMixSlider.setBounds    (768, 662, 74, 84);

    parCompOnBtn.setBounds  (930, 598, 144, 20);
    parAmtLbl.setBounds     (958, 624, 88,  12); parAmtSlider.setBounds (966, 637, 72, 78);
    parRouteLbl.setBounds   (934, 722, 136, 12); parRouteBox.setBounds  (934, 735, 136, 21);

    // Master
    outGainLbl.setBounds    (1124, 636, 88, 13); outGainSlider.setBounds (1130, 650, 76, 94);
}
