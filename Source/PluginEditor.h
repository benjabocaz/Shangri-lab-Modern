#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include "PluginProcessor.h"
#include <array>
#include <cstdint>
#include <map>

//==============================================================================
// Cache compartido de graficos en RAM (1 sola copia para todas las instancias):
// Assets base, perillas titanio 2x, caratulas VU 2x, fondo chasis titanio 2x
// y fondos de las 2 salas (Metro / Glass y Dry Booth) en Retina 2x.
// Se libera 100% automaticamente al cerrar el ultimo editor abierto.
//==============================================================================
struct SharedModernAssets
{
    SharedModernAssets();

    const juce::Image& getOrCreateKnobCapCache (int diameterPx);
    const juce::Image& getOrCreateVuFaceplate (int width, int height, bool showGR);
    const juce::Image& getOrCreateEditorBg (int width, int height, bool stageExpanded);
    const juce::Image& getOrCreateStageRoomBg (int roomIdx, int width, int height);

    juce::Image metroImg, boothImg;
    std::array<juce::Image, 7> sourceImgs;
    std::array<juce::Image, 3> micImgs;    // 0: Main Mono, 1: Main X-Y, 2: Stereo Pair
    std::array<juce::Image, 2> farMicImgs; // 0: Far L, 1: Far R

private:
    std::map<int, juce::Image> knobCapCache;

    juce::Image vuFaceOut, vuFaceGr;
    int vuOutW = 0, vuOutH = 0;
    int vuGrW  = 0, vuGrH  = 0;

    juce::Image bgNormal, bgExpanded;
    int bgNormW = 0, bgNormH = 0;
    int bgExpW  = 0, bgExpH  = 0;

    std::array<juce::Image, 4> stageRoomCache;
    std::array<int, 4> stageRoomW { 0, 0, 0, 0 }, stageRoomH { 0, 0, 0, 0 };
};

//==============================================================================
// LookAndFeel Titanio / Aluminio Cepillado Hi-Fi (v2.0)
// Perillas compartidas en RAM Retina 2x via SharedModernAssets — 0% duplicacion
//==============================================================================
class ModernTitaniumLookAndFeel : public juce::LookAndFeel_V4
{
public:
    ModernTitaniumLookAndFeel();

    void drawRotarySlider (juce::Graphics& g, int x, int y, int width, int height,
                           float sliderPos, float rotaryStartAngle, float rotaryEndAngle,
                           juce::Slider& slider) override;

    void drawComboBox (juce::Graphics& g, int width, int height, bool isButtonDown,
                       int buttonX, int buttonY, int buttonW, int buttonH,
                       juce::ComboBox& box) override;

    void drawButtonBackground (juce::Graphics& g, juce::Button& button,
                               const juce::Colour& backgroundColour,
                               bool isHighlighted, bool isDown) override;

    void drawToggleButton (juce::Graphics& g, juce::ToggleButton& button,
                           bool isHighlighted, bool isDown) override;

private:
    juce::SharedResourcePointer<SharedModernAssets> assets;
};

class UserComboBox : public juce::ComboBox
{
public:
    std::function<void()> onUserPopupOpened;

    void showPopup() override
    {
        if (onUserPopupOpened) onUserPopupOpened();
        juce::ComboBox::showPopup();
    }
};

//==============================================================================
// ModernVuMeter (Caratula 2x compartida + solo redibuja aguja + pausa isShowing())
//==============================================================================
class ModernVuMeter : public juce::Component, private juce::Timer
{
public:
    explicit ModernVuMeter (ShangriLabModernProcessor& proc);
    void setShowGainReduction (bool gr) { showGR = gr; lastPaintedNeedle = -1.0f; repaint(); }
    bool isShowingGainReduction() const { return showGR; }

    void paint (juce::Graphics& g) override;

private:
    void timerCallback() override;
    ShangriLabModernProcessor& processor;
    juce::SharedResourcePointer<SharedModernAssets> assets;
    float smoothedNeedle = 0.0f;
    float lastPaintedNeedle = -1.0f;
    bool showGR = false;
};

//==============================================================================
// Modern4MicStagePad (Opaco + Punteros cacheados + 15 Hz + pausa isShowing()
// + Fondos de sala 2x compartidos en SharedModernAssets)
//==============================================================================
class Modern4MicStagePad : public juce::Component, private juce::Timer
{
public:
    explicit Modern4MicStagePad (ShangriLabModernProcessor& proc);
    ~Modern4MicStagePad() override;

    void setSnapToCenter (bool snap) { snapToCenter = snap; }
    void setLinkFarMics (bool link) { linkFarMics = link; repaint(); }
    bool isFarMicsLinked() const { return linkFarMics; }
    void setShowTipsOverlay (bool show) { showTipsOverlay = show; repaint(); }
    void setSelectedStand (int idx);
    int getSelectedStand() const { return selectedStand; }
    void centerStand (int idx);

    std::function<void (int)> onSelectedStandChanged;

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;

private:
    struct VisualSnapshot
    {
        bool roomOn = true, phaseSafe = true, mainStereo = false;
        bool mic2DimMode = false, farShiftMode = true;
        int modeIdx = 1, roomIdx = 0, wallsLive = 1, sourceIdx = 0, monitorIdx = 0;
        std::uint8_t soloMask = 0;
        float pairSpread = 1.0f;
        std::array<float, 4> x {}, y {}, g {};

        bool differsFrom (const VisualSnapshot& o) const noexcept
        {
            if (roomOn != o.roomOn || phaseSafe != o.phaseSafe || mainStereo != o.mainStereo
                || mic2DimMode != o.mic2DimMode || farShiftMode != o.farShiftMode
                || modeIdx != o.modeIdx || roomIdx != o.roomIdx || wallsLive != o.wallsLive
                || sourceIdx != o.sourceIdx || monitorIdx != o.monitorIdx || soloMask != o.soloMask
                || std::abs (pairSpread - o.pairSpread) > 0.001f)
                return true;

            for (size_t i = 0; i < 4; ++i)
            {
                if (std::abs (x[i] - o.x[i]) > 0.0005f
                    || std::abs (y[i] - o.y[i]) > 0.0005f
                    || std::abs (g[i] - o.g[i]) > 0.001f)
                    return true;
            }
            return false;
        }
    };

    inline float loadP (const std::atomic<float>* ptr) const noexcept
    {
        return ptr != nullptr ? ptr->load (std::memory_order_relaxed) : 0.0f;
    }

    void timerCallback() override;
    VisualSnapshot captureSnapshot() const;
    void beginDragGesture (int standIdx);
    void endDragGesture();
    juce::Point<float> getStandBasePos (int idx, juce::Rectangle<float> area) const;
    float getStandScale (int idx) const;
    float getStandVisualHeight (int idx, float scale) const;
    juce::Rectangle<float> getStandTagRect (int idx, juce::Rectangle<float> area) const;
    int findTargetStand (juce::Point<float> pt, juce::Rectangle<float> area, float& outMinDist, bool preferSelected) const;
    void updateStandFromBasePoint (int idx, juce::Point<float> targetBase, juce::Rectangle<float> area);
    void drawAmpFallback (juce::Graphics& g, float cx, float floorY, int sourceIdx, float scale, float alpha) const;
    void drawTipsOverlay (juce::Graphics& g, juce::Rectangle<float> area, int sourceIdx) const;

    ShangriLabModernProcessor& processor;
    juce::AudioProcessorValueTreeState& apvts;
    juce::SharedResourcePointer<SharedModernAssets> assets;

    // Punteros cacheados (cero busquedas de strings en timerCallback/paint/mouse!)
    std::atomic<float>* pRoomOn = nullptr;
    std::atomic<float>* pPhaseAlign = nullptr;
    std::atomic<float>* pMainStereo = nullptr;
    std::atomic<float>* pMic2DimMode = nullptr;
    std::atomic<float>* pFarShiftMode = nullptr;
    std::atomic<float>* pMode = nullptr;
    std::atomic<float>* pRoom = nullptr;
    std::atomic<float>* pWalls = nullptr;
    std::atomic<float>* pSource = nullptr;
    std::atomic<float>* pMonitorType = nullptr;
    std::atomic<float>* pPairSpread = nullptr;
    std::array<std::atomic<float>*, 4> pMicX {}, pMicY {}, pMicGain {};

    VisualSnapshot lastSnapshot;
    bool snapshotInitialized = false;
    bool snapToCenter = true;
    bool linkFarMics = true;
    bool showTipsOverlay = false;
    bool isDragging = false;
    bool dragGestureActive = false;
    int dragGestureStand = -1;
    bool dragGestureLinked = false;
    int selectedStand = 0;
    int hoveredStand = -1;
    juce::Point<float> dragOffset { 0.0f, 0.0f };
};

class ShangriLabModernEditor : public juce::AudioProcessorEditor,
                               private juce::Timer
{
public:
    explicit ShangriLabModernEditor (ShangriLabModernProcessor&);
    ~ShangriLabModernEditor() override;

    void paint (juce::Graphics&) override;
    void resized() override;

private:
    void timerCallback() override;
    void openIRFileChooser();
    void applyFactoryPreset (int idx);
    void updateSoloButtonsUI();
    void updateSelectedStandButtonsUI (int selIdx);
    void updateStandModeLabels (bool mic2Dim, bool farShift);
    void updateHqModeButtonText();
    void updateModeVisuals (int modeIdx);
    void updateRightRackLabels (int chamberIdx, bool syncOn);
    void endLinkedFarGesture();
    void setupKnob (juce::Slider& slider, juce::Label& label, const juce::String& text, bool onLightPanel = true);
    void setupStandKnob (juce::Slider& slider, juce::TextButton& selectBtn, const juce::String& text, int standIdx);
    void setupCombo (juce::ComboBox& box, const juce::StringArray& items, juce::Label& label, const juce::String& text, bool onLightPanel = true);

    ShangriLabModernProcessor& audioProcessor;
    juce::SharedResourcePointer<SharedModernAssets> assets;
    ModernTitaniumLookAndFeel modernLAF;
    ModernVuMeter vuMeter;
    Modern4MicStagePad roomPad;

    // Punteros cacheados en el editor (cero busquedas de strings en timerCallback)
    std::atomic<float>* pMode = nullptr;
    std::atomic<float>* pSource = nullptr;
    std::atomic<float>* pChamberType = nullptr;
    std::atomic<float>* pDelaySync = nullptr;
    std::atomic<float>* pMic2DimMode = nullptr;
    std::atomic<float>* pFarShiftMode = nullptr;

    std::unique_ptr<juce::FileChooser> fileChooser;
    bool stageExpanded = false;
    bool syncingFarGains = false;
    bool isApplyingPreset = false;
    bool sourcePopupWasActive = false;
    int sourceGraceTicks = 0;
    int linkedFarPartnerIdx = -1;
    int lastModeIdx = -1;
    int lastChamberTypeIdx = -1;
    bool lastDelaySyncState = true;
    bool lastMic2DimState = false;
    bool lastFarShiftState = true;
    bool lastHqBtnState = true;
    juce::String lastIrName;

    juce::Label presetLbl;
    juce::ComboBox presetBox;
    juce::ToggleButton snapCenterBtn { "SNAP CENTER" };
    juce::ToggleButton link34Btn     { "LINK 3+4" };
    juce::TextButton centerSelBtn    { "CENTER MIC" };
    juce::ToggleButton hqModeBtn     { "MIXING 2x HQ" };
    juce::TextButton tipsBtn         { "i TIPS" };
    juce::TextButton expandStageBtn  { "EXPAND STAGE" };

    juce::TextButton solo1Btn { "S" }, solo2Btn { "S" }, solo3Btn { "S" }, solo4Btn { "S" };
    juce::TextButton mic1SelBtn, mic2SelBtn, mic3SelBtn, mic4SelBtn;
    // Mini botones LED de modo paralelo (DIM en Atril 2, SHF en Atriles 3+4)
    juce::TextButton mic2DimBtn  { "D" };
    juce::TextButton farShiftBtn { "M" };

    juce::ToggleButton phaseAlignBtn { "PHASE SAFE" };
    juce::ToggleButton phaseInvBtn   { "POLARITY INV" };
    juce::ToggleButton motionOnBtn   { "MICRO-MOTION" };
    juce::ToggleButton roomDeMudBtn  { "DE-MUD" };
    juce::ToggleButton mainStereoBtn { "CLOSE STEREO" };
    juce::ToggleButton roomOnBtn     { "STAGE ON" };
    juce::ToggleButton delaySyncBtn  { "SYNC" };
    juce::ToggleButton chamberOnBtn  { "ON" };
    juce::ToggleButton eqOnBtn       { "EQ ON" };
    juce::ToggleButton compOnBtn     { "COMP ON" };
    juce::ToggleButton compScLinkBtn { "SC LINK" };
    juce::ToggleButton compScFiltBtn { "SC FILTER" };
    juce::ToggleButton parCompOnBtn  { "PAR PUNCH" };
    juce::TextButton vuModeBtn       { "VU: OUT" };
    juce::TextButton loadIRBtn       { "LOAD IR (.WAV)" };
    juce::Label irNameLbl;

    UserComboBox sourceBox;
    juce::ComboBox modeBox, chainBox, motionRouteBox, motionModeBox, monitorBox, roomBox, wallsBox, preampBox, chamberBox;
    juce::ComboBox eqTypeBox, eqLowFreqBox, eqMidFreqBox, eqHighFreqBox, compBox, parRouteBox;
    juce::Label modeLbl, chainLbl, motionRouteLbl, motionModeLbl, sourceLbl, monitorLbl, roomLbl, wallsLbl, preampLbl, chamberLbl;
    juce::Label eqTypeLbl, compLbl, parRouteLbl;

    juce::Slider motionRateSlider, motionDepthSlider, inGainSlider, glueDriveSlider;
    juce::Slider mic1GainSlider, mic2GainSlider, mic3GainSlider, mic4GainSlider;
    juce::Slider pairWidthSlider, airTailSlider;
    juce::Slider chMixSlider, chDecaySlider, chPreSlider, chWidthSlider;
    juce::Slider eqHpfSlider, eqLowSlider, eqMidSlider, eqHighSlider, eqAirSlider;
    juce::Slider compThreshSlider, compMixSlider, parAmtSlider, outGainSlider;

    juce::Label motionRateLbl, motionDepthLbl, inGainLbl, glueDriveLbl;
    juce::Label pairWidthLbl, airTailLbl;
    juce::Label chMixLbl, chDecayLbl, chPreLbl, chWidthLbl;
    juce::Label eqHpfLbl, eqLowLbl, eqMidLbl, eqHighLbl, eqAirLbl;
    juce::Label compThreshLbl, compMixLbl, parAmtLbl, outGainLbl;

    using SliderAtt = juce::AudioProcessorValueTreeState::SliderAttachment;
    using ComboAtt  = juce::AudioProcessorValueTreeState::ComboBoxAttachment;
    using ButtonAtt = juce::AudioProcessorValueTreeState::ButtonAttachment;

    std::unique_ptr<ButtonAtt> phaseAlignAtt, phaseInvAtt, hqModeAtt, motionOnAtt, roomDeMudAtt, mainStereoAtt, roomOnAtt, delaySyncAtt, chamberOnAtt;
    std::unique_ptr<ButtonAtt> mic2DimAtt, farShiftAtt;
    std::unique_ptr<ButtonAtt> eqOnAtt, compOnAtt, compScLinkAtt, compScFiltAtt, parCompOnAtt;
    std::unique_ptr<ComboAtt>  modeAtt, chainAtt, motionRouteAtt, motionModeAtt, sourceAtt, monitorAtt, roomAtt, wallsAtt, preampAtt, chamberAtt;
    std::unique_ptr<ComboAtt>  eqTypeAtt, eqLowFreqAtt, eqMidFreqAtt, eqHighFreqAtt, compAtt, parRouteAtt;
    std::unique_ptr<SliderAtt> motionRateAtt, motionDepthAtt, inGainAtt, glueDriveAtt;
    std::unique_ptr<SliderAtt> mic1GainAtt, mic2GainAtt, mic3GainAtt, mic4GainAtt;
    std::unique_ptr<SliderAtt> pairWidthAtt, airTailAtt;
    std::unique_ptr<SliderAtt> chMixAtt, chDecayAtt, chPreAtt, chWidthAtt;
    std::unique_ptr<SliderAtt> eqHpfAtt, eqLowAtt, eqMidAtt, eqHighAtt, eqAirAtt;
    std::unique_ptr<SliderAtt> compThreshAtt, compMixAtt, parAmtAtt, outGainAtt;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ShangriLabModernEditor)
};
