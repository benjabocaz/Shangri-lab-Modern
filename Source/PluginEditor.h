#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include "PluginProcessor.h"
#include <array>
#include <cstdint>
#include <map>
#include <vector>

//==============================================================================
// Cache compartido de graficos en RAM (1 sola copia para todas las instancias):
// Lazy Loading de salas (Metro / Dry Booth) y 9 fuentes (~70% menos RAM UI!)
// Se libera 100% automaticamente al cerrar el ultimo editor abierto.
//==============================================================================
enum class ModernViewMode : int
{
    Rack   = 0,
    Studio = 1,
    Stage  = 2
};

struct SharedModernAssets
{
    SharedModernAssets();

    const juce::Image& getOrCreateKnobCapCache (int diameterPx);
    const juce::Image& getOrCreateVuFaceplate (int width, int height, bool showGR);
    const juce::Image& getOrCreateEditorBg (int width, int height, ModernViewMode viewMode);
    const juce::Image& getOrCreateStageRoomBg (int roomIdx, int width, int height);

    const juce::Image& getSourceImage (int idx);
    const juce::Image& getLineDirectImage();
    const juce::Image& getFrfrGuitarImage();
    const juce::Image& getFrfrBassImage();
    const juce::Image& getAudiophileImage();
    const juce::Image& getTranslationImage (int idx);

    std::array<juce::Image, 3> micImgs;    // 0: Main Mono, 1: Main X-Y, 2: Stereo Pair
    std::array<juce::Image, 2> farMicImgs; // 0: Far L, 1: Far R

private:
    juce::Image loadRoomRawTemp (int roomIdx) const;
    static juce::Image loadBinaryResourceImage (int resIdx);

    std::array<int, 2> roomResIdx   { -1, -1 };
    std::array<int, 7> sourceResIdx { -1, -1, -1, -1, -1, -1, -1 };
    std::array<int, 7> translationResIdx { -1, -1, -1, -1, -1, -1, -1 };
    int lineDirectResIdx = -1, frfrGuitarResIdx = -1, frfrBassResIdx = -1, audiophileResIdx = -1;

    std::array<juce::Image, 7> sourceImgs;
    std::array<juce::Image, 7> translationImgs;
    juce::Image lineDirectImg, frfrGuitarImg, frfrBassImg, audiophileImg;
    std::map<int, juce::Image> knobCapCache;

    juce::Image vuFaceOut, vuFaceGr;
    int vuOutW = 0, vuOutH = 0;
    int vuGrW  = 0, vuGrH  = 0;

    juce::Image bgNormal, bgExpanded, bgRack;
    int bgNormW = 0, bgNormH = 0;
    int bgExpW  = 0, bgExpH  = 0;
    int bgRackW = 0, bgRackH = 0;

    std::array<juce::Image, 4> stageRoomCache;
    std::array<int, 4> stageRoomW { 0, 0, 0, 0 }, stageRoomH { 0, 0, 0, 0 };
};

//==============================================================================
// LookAndFeel Titanio / Aluminio Cepillado Hi-Fi (v2.3)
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
// ModernMiniIconButton (Flechas vectoriales nitidas <, >, Undo, Redo)
//==============================================================================
class ModernMiniIconButton : public juce::Button
{
public:
    enum class IconType { Prev, Next, Undo, Redo };

    ModernMiniIconButton (const juce::String& name, IconType type)
        : juce::Button (name), iconType (type)
    {
        setMouseCursor (juce::MouseCursor::PointingHandCursor);
    }

    void paintButton (juce::Graphics& g, bool isOver, bool isDown) override;

private:
    IconType iconType;
};

//==============================================================================
// ModernSlotTabButton (Pestana EQ por microfono con mini LED independiente)
//==============================================================================
class ModernSlotTabButton : public juce::Button
{
public:
    ModernSlotTabButton (const juce::String& name, juce::Colour accentCol)
        : juce::Button (name), accent (accentCol)
    {
        setMouseCursor (juce::MouseCursor::PointingHandCursor);
    }

    void setSelected (bool sel) { if (selected != sel) { selected = sel; repaint(); } }
    void setModuleActive (bool act) { if (moduleActive != act) { moduleActive = act; repaint(); } }
    void setAccentColour (juce::Colour col) { if (accent != col) { accent = col; repaint(); } }

    void paintButton (juce::Graphics& g, bool isMouseOverButton, bool) override;

private:
    juce::Colour accent;
    bool selected = false;
    bool moduleActive = false;
};

//==============================================================================
// ModernAnalogHpfKnob (Hardware HPF Titanio 420px)
//==============================================================================
class ModernAnalogHpfKnob : public juce::Component
{
public:
    explicit ModernAnalogHpfKnob (juce::AudioProcessorValueTreeState& apvtsRef);
    void rebindParameter (juce::AudioProcessorValueTreeState& apvtsRef, const juce::String& paramId);
    std::function<void (float)> onUserValueChanged;

    void paint (juce::Graphics& g) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;

private:
    float valueToAngle (float hz) const noexcept;

    juce::SharedResourcePointer<SharedModernAssets> assets;
    std::unique_ptr<juce::ParameterAttachment> hpfAtt;
    float currentHz = 20.0f;
    float dragStartHz = 20.0f;
    float dragStartY = 0.0f;
    bool isDragging = false;
    bool isHovered = false;
};

//==============================================================================
// ModernDualConcentricEqKnob (Perilla Concentrica Doble Titanio — 0 Menus!)
//==============================================================================
class ModernDualConcentricEqKnob : public juce::Component
{
public:
    ModernDualConcentricEqKnob (juce::AudioProcessorValueTreeState& apvtsRef,
                                const juce::String& titleText,
                                const juce::String& unitText,
                                const juce::String& gainParamId,
                                const juce::String& freqParamId,
                                const juce::StringArray& freqLabelsList);

    void setFreqLabels (const juce::StringArray& newLabels);
    void rebindParameters (juce::AudioProcessorValueTreeState& apvtsRef,
                           const juce::String& gainParamId,
                           const juce::String& freqParamId);
    std::function<void (float)> onUserGainChanged;
    std::function<void (int)>   onUserFreqChanged;

    void paint (juce::Graphics& g) override;
    void mouseMove (const juce::MouseEvent& e) override;
    void mouseExit (const juce::MouseEvent& e) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

private:
    enum class DragTarget { None, InnerGain, OuterFreq };

    juce::Point<float> getDialCentre() const noexcept;
    float getOuterRadius() const noexcept;
    float getInnerRadius() const noexcept;
    float freqIndexToAngle (int idx) const noexcept;
    int findClickedFreqLabel (juce::Point<float> pt) const noexcept;

    juce::SharedResourcePointer<SharedModernAssets> assets;
    juce::String title, unitLabel;
    juce::StringArray freqLabels;

    std::unique_ptr<juce::ParameterAttachment> gainAtt;
    std::unique_ptr<juce::ParameterAttachment> freqAtt;

    float gainDb = 0.0f;
    int freqIdx = 2;

    DragTarget dragTarget = DragTarget::None;
    DragTarget hoverTarget = DragTarget::None;
    float dragStartY = 0.0f;
    float dragStartX = 0.0f;
    float dragStartGain = 0.0f;
    int dragStartFreq = 2;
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
// Modern4MicStagePad (Opaco + Capa estatica 2x + Shift-axis lock + 9 fuentes)
//==============================================================================
class Modern4MicStagePad : public juce::Component, private juce::Timer
{
public:
    explicit Modern4MicStagePad (ShangriLabModernProcessor& proc);
    ~Modern4MicStagePad() override;

    void setSnapToCenter (bool snap) { snapToCenter = snap; }
    void setLinkFarMics (bool link) { linkFarMics = link; stageStaticDirty = true; repaint(); }
    bool isFarMicsLinked() const { return linkFarMics; }
    void setShowTipsOverlay (bool show) { showTipsOverlay = show; repaint(); }
    void invalidateStage() { stageStaticDirty = true; repaint(); }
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
        bool mic2DimMode = false; int farMode = 1;
        int modeIdx = 1, roomIdx = 0, wallsLive = 1, sourceIdx = 0, monitorIdx = 0, transIdx = 0;
        std::uint8_t soloMask = 0;
        float pairSpread = 1.0f;
        std::array<float, 4> x {}, y {}, g {};

        bool differsFrom (const VisualSnapshot& o) const noexcept
        {
            if (roomOn != o.roomOn || phaseSafe != o.phaseSafe || mainStereo != o.mainStereo
                || mic2DimMode != o.mic2DimMode || farMode != o.farMode
                || modeIdx != o.modeIdx || roomIdx != o.roomIdx || wallsLive != o.wallsLive
                || sourceIdx != o.sourceIdx || monitorIdx != o.monitorIdx || transIdx != o.transIdx || soloMask != o.soloMask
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
    void drawWalnutStudioTable (juce::Graphics& g, float cx, float floorY, float frontW, float legH, float areaH, float alpha) const;
    void drawAmpFallback (juce::Graphics& g, float cx, float floorY, int sourceIdx, int monitorIdx, bool mainStereo, float scale, float alpha) const;
    void drawTipsOverlay (juce::Graphics& g, juce::Rectangle<float> area, int sourceIdx) const;
    void renderStageScene (juce::Graphics& g, int cw, int ch);
    void rebuildStageStaticCache (int w, int h);

    ShangriLabModernProcessor& processor;
    juce::AudioProcessorValueTreeState& apvts;
    juce::SharedResourcePointer<SharedModernAssets> assets;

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
    std::atomic<float>* pTranslationModel = nullptr;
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
    juce::Point<float> dragStartBase { 0.0f, 0.0f };
    int dragAxisLock = 0;

    juce::Image stageStaticCache;
    int stageStaticW = 0, stageStaticH = 0;
    bool stageStaticDirty = true;
};

//==============================================================================
// ModernMorphBar (Barra VERSE A <-> CHORUS B con degradado celeste -> ambar)
//==============================================================================
class ModernMorphBar : public juce::Component,
                       public juce::SettableTooltipClient,
                       private juce::Timer
{
public:
    explicit ModernMorphBar (ShangriLabModernProcessor& proc);

    void paint (juce::Graphics& g) override;
    void mouseDown (const juce::MouseEvent& e) override;
    void mouseDrag (const juce::MouseEvent& e) override;
    void mouseUp (const juce::MouseEvent& e) override;
    void mouseDoubleClick (const juce::MouseEvent& e) override;
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

private:
    void timerCallback() override;
    void setFromX (float x);

    ShangriLabModernProcessor& processor;
    std::unique_ptr<juce::ParameterAttachment> morphAtt;
    float targetVal = 0.0f;
    float displayedVal = 0.0f;
    float lastPaintedVal = -1.0f;
    bool isDragging = false;
};

//==============================================================================
// ModernPulseScope (Visor en vivo GROOVE / PULSE clavado al compas BPM!)
//==============================================================================
class ModernPulseScope : public juce::Component, private juce::Timer
{
public:
    explicit ModernPulseScope (ShangriLabModernProcessor& proc);
    void paint (juce::Graphics& g) override;

private:
    void timerCallback() override;

    ShangriLabModernProcessor& processor;
    std::atomic<float>* pPulseOn = nullptr;
    std::atomic<float>* pPulsePattern = nullptr;
    std::atomic<float>* pPulseDepth = nullptr;
    float lastPhase = -1.0f;
    int lastPat = -1;
    float lastDepth = -1.0f;
    bool lastOn = false;
    bool lastActive = false;
};

//==============================================================================
// ModernAirWeightBadge (Capsula dual A:32% | W:45% bajo la 5a perilla del EQ)
//==============================================================================
class ModernAirWeightBadge : public juce::Component
{
public:
    void setValues (float airVal, float weightVal)
    {
        const int aP = std::clamp (static_cast<int> (std::round (airVal    * 100.0f)), 0, 100);
        const int wP = std::clamp (static_cast<int> (std::round (weightVal * 100.0f)), 0, 100);
        if (aP != airPct || wP != weightPct)
        {
            airPct = aP;
            weightPct = wP;
            repaint();
        }
    }

    void paint (juce::Graphics& g) override;

private:
    int airPct = 0, weightPct = 0;
};

//==============================================================================
// ScaledCanvasRoot (Contenedor logico 1260x790 escalable suavemente 0.75x..1.35x)
//==============================================================================
class ScaledCanvasRoot : public juce::Component
{
public:
    ScaledCanvasRoot() { setOpaque (true); }
    std::function<void (juce::Graphics&)> onPaint;
    void paint (juce::Graphics& g) override { if (onPaint) onPaint (g); }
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
    void layoutControls();
    void openIRFileChooser();
    void applyFactoryPreset (int idx);
    void rebuildPresetMenu (const juce::String& selectPathOrEmpty = {}, int selectFactoryIdx = -1);
    void syncPresetBoxSelectionOnly (const juce::String& selectPathOrEmpty, int selectFactoryIdx);
    void selectPresetByMenuId (int menuId);
    void stepPreset (int delta);
    void showPresetPackMenu();
    void openSavePresetDialog();
    void openImportPackDialog();
    void updateAbButtonsUI();
    void updateUndoRedoButtonsUI();
    void syncUiPrefsFromState();
    void updateSoloButtonsUI();
    void updateSelectedStandButtonsUI (int selIdx);
    void updateStandModeLabels (bool mic2Dim, int farMode);
    void updateMorphGlideButtonText (int glideIdx);
    void setActiveAirWeightTab (bool showWeight);
    void updateHqModeButtonText();
    void updateModeVisuals (int modeIdx);
    void setViewMode (ModernViewMode nextMode);
    void updateViewModeButtonsUI();
    void updateRackStageStatusUI();
    void updateRightRackLabels (int chamberIdx, bool syncOn);
    void updateEqFreqLabelsForModel (int eqModelIdx);
    void setActiveEqSlot (int slotIdx);
    void updateEqSlotHeaderUI();
    void mirrorEqParamIfLinked (const juce::String& paramSuffix, float plainVal);
    void updateMonitorBoxForSource (int sourceIdx);
    void endLinkedFarGesture();
    void setupKnob (juce::Slider& slider, juce::Label& label, const juce::String& text, bool onLightPanel = true, int dragSensitivityPx = 360);
    void setupStandKnob (juce::Slider& slider, juce::TextButton& selectBtn, const juce::String& text, int standIdx);
    void setupCombo (juce::ComboBox& box, const juce::StringArray& items, juce::Label& label, const juce::String& text, bool onLightPanel = true);

    ShangriLabModernProcessor& audioProcessor;
    juce::SharedResourcePointer<SharedModernAssets> assets;
    ModernTitaniumLookAndFeel modernLAF;
    ScaledCanvasRoot canvasRoot;
    ModernVuMeter vuMeter;
    Modern4MicStagePad roomPad;
    ModernMorphBar morphBar;
    ModernPulseScope pulseScope;
    ModernAirWeightBadge airWeightBadge;

    std::atomic<float>* pMode = nullptr;
    std::atomic<float>* pSource = nullptr;
    std::atomic<float>* pRoom = nullptr;
    std::atomic<float>* pRoomOn = nullptr;
    std::atomic<float>* pChamberType = nullptr;
    std::atomic<float>* pDelaySync = nullptr;
    std::atomic<float>* pMic2DimMode = nullptr;
    std::atomic<float>* pFarShiftMode = nullptr;
    std::atomic<float>* pMorphGlide = nullptr;
    std::atomic<float>* pEqAir = nullptr;
    std::atomic<float>* pEqWeight = nullptr;
    std::array<std::atomic<float>*, 4> pEqSlotOn {};
    std::array<std::atomic<float>*, 4> pEqSlotType {};

    std::unique_ptr<juce::FileChooser> fileChooser;
    ModernViewMode viewMode = ModernViewMode::Studio;
    float lastSavedUiScale = 1.0f;
    float pendingUiScale = 1.0f;
    bool  uiScaleDirty = false;
    bool  isSwitchingViewMode = false;
    bool  lastRoomOnUi = true;
    int   lastRoomIdxUi = -1;
    int activeEqSlot = 0;
    bool isSwitchingEqSlot = false;
    bool syncingFarGains = false;
    bool isApplyingPreset = false;
    bool sourcePopupWasActive = false;
    int sourceGraceTicks = 0;
    int linkedFarPartnerIdx = -1;
    int lastModeIdx = -1;
    int lastEqModelIdx = -1;
    int lastSourceForMonIdx = -1;
    int lastMonitorComboMode = -1;
    int lastChamberTypeIdx = -1;
    bool lastDelaySyncState = true;
    bool lastMic2DimState = false;
    int lastFarModeState = 1;
    int lastMorphGlideIdx = -1;
    bool showingWeightKnob = false;
    bool lastHqBtnState = true;
    bool lastCanUndo = false;
    bool lastCanRedo = false;
    int  lastAbSlotUi = -1;
    std::uint32_t lastStateRevision = 0;
    juce::String lastIrName;

    struct PresetEntry
    {
        int menuId = 1;
        bool isFactory = true;
        int factoryIdx = 0;
        juce::String bankName;
        juce::String displayName;
        juce::File file;
    };
    std::vector<PresetEntry> presetEntries;
    int activePresetMenuId = 1;

    juce::Label presetLbl;
    ModernMiniIconButton prevPresetBtn { "PrevPreset", ModernMiniIconButton::IconType::Prev };
    juce::ComboBox presetBox;
    ModernMiniIconButton nextPresetBtn { "NextPreset", ModernMiniIconButton::IconType::Next };
    juce::TextButton presetMenuBtn { "PACK" };
    juce::TextButton abABtn    { "A" };
    juce::TextButton abBBtn    { "B" };
    juce::TextButton abCopyBtn { "A>B" };
    juce::TextButton morphGlideBtn { "1 BAR" };
    ModernMiniIconButton undoBtn { "Undo", ModernMiniIconButton::IconType::Undo };
    ModernMiniIconButton redoBtn { "Redo", ModernMiniIconButton::IconType::Redo };
    juce::ToggleButton monoCheckBtn { "MONO" };
    juce::ToggleButton ioLockBtn    { "IN/OUT LOCK" };
    juce::ToggleButton snapCenterBtn { "SNAP CENTER" };
    juce::ToggleButton link34Btn     { "LINK 3+4" };
    juce::TextButton centerSelBtn    { "CENTER MIC" };
    juce::ToggleButton hqModeBtn     { "MIXING 2x HQ" };
    juce::TextButton tipsBtn         { "i TIPS" };
    juce::TextButton   viewRackBtn   { "RACK" };
    juce::TextButton   viewStudioBtn { "STUDIO" };
    juce::TextButton   viewStageBtn  { "STAGE" };
    juce::ToggleButton rackStageBtn  { "STAGE ON: METRO" };

    juce::TextButton solo1Btn { "S" }, solo2Btn { "S" }, solo3Btn { "S" }, solo4Btn { "S" };
    juce::TextButton mic1SelBtn, mic2SelBtn, mic3SelBtn, mic4SelBtn;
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
    juce::ToggleButton pulseOnBtn    { "ON" };
    juce::ToggleButton pulseStageBtn { "+STAGE" };
    juce::ToggleButton eqOnBtn       { "EQ ON" };
    juce::ToggleButton compOnBtn     { "COMP ON" };
    juce::ToggleButton compScLinkBtn { "SC LINK" };
    juce::ToggleButton compScFiltBtn { "SC FILTER" };
    juce::ToggleButton parCompOnBtn  { "PAR PUNCH" };
    juce::TextButton vuModeBtn       { "VU: OUT" };
    juce::TextButton loadIRBtn       { "LOAD IR (.WAV)" };
    juce::Label irNameLbl;

    // Selector de canal EQ por microfono (MAIN | 2:RM/DIM | 3:SH/FAR L | 4:SH/FAR R)
    ModernSlotTabButton eqSlotMainBtn { "MAIN",   juce::Colour (0xff48aef7) };
    ModernSlotTabButton eqSlotMic2Btn { "2:RM",   juce::Colour (0xff5ce6b8) };
    ModernSlotTabButton eqSlotMic3Btn { "3:SH L", juce::Colour (0xff4cd4ff) };
    ModernSlotTabButton eqSlotMic4Btn { "4:SH R", juce::Colour (0xffdbe8f5) };
    ModernSlotTabButton airTabBtn     { "AIR",    juce::Colour (0xff48aef7) };
    ModernSlotTabButton weightTabBtn  { "WGT",    juce::Colour (0xfff2a640) };
    juce::Label         eqSlotInfoLbl;

    // Hardware EQ Titanio (HPF + 3 Concentricas de 5 frecuencias + Fresh Air)
    ModernAnalogHpfKnob        eqHpfKnob;
    ModernDualConcentricEqKnob eqLowDualKnob;
    ModernDualConcentricEqKnob eqMidDualKnob;
    ModernDualConcentricEqKnob eqHighDualKnob;

    UserComboBox sourceBox;
    juce::ComboBox modeBox, chainBox, motionRouteBox, motionModeBox, monitorBox, roomBox, wallsBox, preampBox, chamberBox;
    juce::ComboBox eqTypeBox, compBox, parRouteBox, pulsePatternBox;
    juce::Label modeLbl, chainLbl, motionRouteLbl, motionModeLbl, sourceLbl, monitorLbl, roomLbl, wallsLbl, preampLbl, chamberLbl;
    juce::Label eqTypeLbl, compLbl, parRouteLbl, pulsePatternLbl, pulseDepthLbl;

    juce::Slider motionRateSlider, motionDepthSlider, inGainSlider, glueDriveSlider;
    juce::Slider mic1GainSlider, mic2GainSlider, mic3GainSlider, mic4GainSlider;
    juce::Slider pairWidthSlider, stageAttackSlider, airTailSlider;
    juce::Slider chMixSlider, chDecaySlider, chPreSlider, chWidthSlider, pulseDepthSlider;
    juce::Slider eqAirSlider;
    juce::Slider compThreshSlider, compMixSlider, parAmtSlider, outGainSlider;

    juce::Label motionRateLbl, motionDepthLbl, inGainLbl, glueDriveLbl;
    juce::Label pairWidthLbl, stageAttackLbl, airTailLbl;
    juce::Label chMixLbl, chDecayLbl, chPreLbl, chWidthLbl;
    juce::Label eqAirLbl;
    juce::Label compThreshLbl, compMixLbl, parAmtLbl, outGainLbl;

    using SliderAtt = juce::AudioProcessorValueTreeState::SliderAttachment;
    using ComboAtt  = juce::AudioProcessorValueTreeState::ComboBoxAttachment;
    using ButtonAtt = juce::AudioProcessorValueTreeState::ButtonAttachment;

    std::unique_ptr<ButtonAtt> phaseAlignAtt, phaseInvAtt, hqModeAtt, motionOnAtt, roomDeMudAtt, mainStereoAtt, roomOnAtt, delaySyncAtt, chamberOnAtt;
    std::unique_ptr<ButtonAtt> mic2DimAtt, pulseOnAtt, pulseStageAtt;
    std::unique_ptr<ButtonAtt> eqOnAtt, compOnAtt, compScLinkAtt, compScFiltAtt, parCompOnAtt;
    std::unique_ptr<ComboAtt>  modeAtt, chainAtt, motionRouteAtt, motionModeAtt, sourceAtt, monitorAtt, roomAtt, wallsAtt, preampAtt, chamberAtt;
    std::unique_ptr<ComboAtt>  eqTypeAtt, compAtt, parRouteAtt, pulsePatternAtt;
    std::unique_ptr<SliderAtt> motionRateAtt, motionDepthAtt, inGainAtt, glueDriveAtt;
    std::unique_ptr<SliderAtt> mic1GainAtt, mic2GainAtt, mic3GainAtt, mic4GainAtt;
    std::unique_ptr<SliderAtt> pairWidthAtt, stageAttackAtt, airTailAtt;
    std::unique_ptr<SliderAtt> chMixAtt, chDecayAtt, chPreAtt, chWidthAtt, pulseDepthAtt;
    std::unique_ptr<SliderAtt> eqAirAtt;
    std::unique_ptr<SliderAtt> compThreshAtt, compMixAtt, parAmtAtt, outGainAtt;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ShangriLabModernEditor)
};
