#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include "DSP/ModernModules.h"
#include "DSP/MicroMotionFX.h"
#include "DSP/ModernAcousticEngine.h"
#include <array>
#include <cstdint>

class ShangriLabModernProcessor : public juce::AudioProcessor
{
public:
    ShangriLabModernProcessor();
    ~ShangriLabModernProcessor() override = default;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 6.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

    void loadCustomIR (const juce::File& file);
    juce::String getLoadedIRName() const { return acousticEngine.getLoadedIRName(); }

    float getOutputVuDb() const    { return outputVuDb.load (std::memory_order_relaxed); }
    float getCompGrDb() const      { return consoleChain.getMainCompGrDb(); }
    float getPulseBarPhase() const { return pulseBarPhaseAtomic.load (std::memory_order_relaxed); }
    bool  isPulseActive() const    { return pulseActiveAtomic.load (std::memory_order_relaxed); }

    void setSoloMask (std::uint8_t mask) { soloMask.store (mask & 0x0Fu, std::memory_order_relaxed); }
    std::uint8_t getSoloMask() const     { return soloMask.load (std::memory_order_relaxed); }

    std::uint32_t getStateRevision() const noexcept { return stateRevision.load (std::memory_order_relaxed); }

    // Monitoreo MONO rapido en Master
    void setMonoCheck (bool mono) noexcept { monoCheckAtomic.store (mono, std::memory_order_relaxed); }
    bool isMonoCheck() const noexcept      { return monoCheckAtomic.load (std::memory_order_relaxed); }

    // Undo / Redo interno
    void beginUndoTransaction (const juce::String& name = {}) { undoManager.beginNewTransaction (name); }

    // Comparador A / B en memoria (0% CPU)
    int  getActiveAbSlot() const noexcept { return activeAbSlot; }
    void selectAbSlot (int slotIdx);
    void copyActiveAbToOther();

    // Gestor de Presets y Packs (.shpreset en ~/Library/Audio/Presets/Ben Bocaz Audio/Shangri-Lab Moderna)
    static juce::File getPresetsRootFolder();
    bool savePresetToFile (const juce::File& file);
    bool loadPresetFromFile (const juce::File& file, bool keepIoGains);

    // undoManager DEBE declararse antes que apvts para orden de construccion/destruccion seguro
    juce::UndoManager undoManager;
    juce::AudioProcessorValueTreeState apvts;

private:
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

    inline float loadParam (const std::atomic<float>* ptr) const noexcept
    {
        return ptr != nullptr ? ptr->load (std::memory_order_relaxed) : 0.0f;
    }


    void updateFiltersAndChain (bool force = false);
    void processSourceVoicingStage (juce::AudioBuffer<float>& buffer, bool roomOn);
    void processRoomStage (juce::AudioBuffer<float>& buffer, int modeIdx, bool roomOn,
                           double hostBpm, double ppqPosition, bool isPlaying,
                           juce::AudioBuffer<float>* mainTapOut = nullptr);
    void processConsoleStage (juce::AudioBuffer<float>& buffer, bool hqMode);
    void processMicroMotion (juce::AudioBuffer<float>& buffer, bool wetSideOnly);
    void processDelayChamberStage (const juce::AudioBuffer<float>& feedBuffer,
                                   juce::AudioBuffer<float>& outputBuffer,
                                   double hostBpm, double ppqPosition, bool isPlaying,
                                   float extraPreDelayMs);

    double currentSampleRate = 44100.0;

    MonitorVoicingStage monitorVoicing;
    CabinetVoicingStage cabVoicing;
    TranslationVoicingStage translationVoicing;

    MicroMotionFX microMotionFX;
    ModernConsoleChain consoleChain;
    ModernAcousticEngine acousticEngine;

    juce::AudioBuffer<float> chamberScratch;
    juce::AudioBuffer<float> dryTapBuffer;
    juce::AudioBuffer<float> sideMotionScratch;
    juce::SmoothedValue<float> smoothedInGain  { 1.0f };
    juce::SmoothedValue<float> smoothedOutGain { 1.0f };

    std::atomic<float> outputVuDb          { -60.0f };
    std::atomic<float> pulseBarPhaseAtomic { 0.0f };
    std::atomic<bool>  pulseActiveAtomic   { false };
    std::atomic<std::uint8_t> soloMask     { 0 };
    std::atomic<bool> monoCheckAtomic      { false };
    std::atomic<std::uint32_t> stateRevision { 0 };
    std::atomic<bool> needsFilterRefresh   { false };

    std::array<juce::ValueTree, 2> abSlots;
    int  activeAbSlot = 0;
    bool abInitialized = false;
    double freePulsePhase = 0.0;

    // Punteros cacheados de APVTS (cero busquedas de strings en el hilo de audio)
    std::atomic<float>* pMode = nullptr;
    std::atomic<float>* pChainOrder = nullptr;
    std::atomic<float>* pPhaseAlign = nullptr;
    std::atomic<float>* pPhaseInvert = nullptr;
    std::atomic<float>* pHqMode = nullptr;

    std::atomic<float>* pMotionOn = nullptr;
    std::atomic<float>* pMotionRouting = nullptr;
    std::atomic<float>* pMotionMode = nullptr;
    std::atomic<float>* pMotionRate = nullptr;
    std::atomic<float>* pMotionDepth = nullptr;

    std::atomic<float>* pRoomOn = nullptr;
    std::atomic<float>* pRoomDeMud = nullptr;
    std::atomic<float>* pMainStereo = nullptr;
    std::atomic<float>* pMic2DimMode = nullptr;
    std::atomic<float>* pFarShiftMode = nullptr;
    std::atomic<float>* pPairSpread = nullptr;
    std::atomic<float>* pRoomAttack = nullptr;
    std::atomic<float>* pRoomAirTail = nullptr;

    std::atomic<float>* pSource = nullptr;
    std::atomic<float>* pMonitorType = nullptr;
    std::atomic<float>* pTranslationModel = nullptr;
    std::atomic<float>* pRoom = nullptr;
    std::atomic<float>* pWalls = nullptr;
    std::atomic<float>* pPreampCircuit = nullptr;
    std::atomic<float>* pGlueDrive = nullptr;

    std::array<std::atomic<float>*, 4> pMicX {};
    std::array<std::atomic<float>*, 4> pMicY {};
    std::array<std::atomic<float>*, 4> pMicGain {};

    std::atomic<float>* pChamberOn = nullptr;
    std::atomic<float>* pDelaySync = nullptr;
    std::atomic<float>* pChamberType = nullptr;
    std::atomic<float>* pChamberMix = nullptr;
    std::atomic<float>* pChamberDecay = nullptr;
    std::atomic<float>* pChamberPreDelay = nullptr;
    std::atomic<float>* pChamberWidth = nullptr;

    std::atomic<float>* pPulseOn = nullptr;
    std::atomic<float>* pPulseStage = nullptr;
    std::atomic<float>* pPulsePattern = nullptr;
    std::atomic<float>* pPulseDepth = nullptr;

    std::atomic<float>* pEqOn = nullptr;
    std::atomic<float>* pEqType = nullptr;
    std::atomic<float>* pEqHpf = nullptr;
    std::atomic<float>* pEqLowFreq = nullptr;
    std::atomic<float>* pEqLow = nullptr;
    std::atomic<float>* pEqMidFreq = nullptr;
    std::atomic<float>* pEqMid = nullptr;
    std::atomic<float>* pEqHighFreq = nullptr;
    std::atomic<float>* pEqHigh = nullptr;
    std::atomic<float>* pEqAir = nullptr;
    std::atomic<float>* pEqWeight = nullptr;

    // EQ independiente por microfono (indices 0..2 = Mic 2, Mic 3, Mic 4)
    std::array<std::atomic<float>*, 3> pMicEqOn {}, pMicEqType {}, pMicEqHpf {};
    std::array<std::atomic<float>*, 3> pMicEqLowFreq {}, pMicEqLow {}, pMicEqMidFreq {}, pMicEqMid {}, pMicEqHighFreq {}, pMicEqHigh {};

    std::atomic<float>* pCompOn = nullptr;
    std::atomic<float>* pCompType = nullptr;
    std::atomic<float>* pCompThresh = nullptr;
    std::atomic<float>* pCompMix = nullptr;
    std::atomic<float>* pCompScLink = nullptr;
    std::atomic<float>* pCompScFilter = nullptr;

    std::atomic<float>* pParCompOn = nullptr;
    std::atomic<float>* pParCompAmt = nullptr;
    std::atomic<float>* pParCompRoute = nullptr;

    std::atomic<float>* pInputGain = nullptr;
    std::atomic<float>* pOutputGain = nullptr;

    int lastSrcIdx = -1, lastMonIdx = -1, lastTransModel = -1, lastPreampCircuit = -1;
    float lastDrvAmt = -1.0f;
    float lastOffAxis = -1.0f;
    bool lastMainStereo = false;
    bool lastPhaseSafeVoicing = true;
    int lastEqType = -1, lastLowF = -1, lastMidF = -1, lastHighF = -1;
    float lastHpf = -1.0f, lastLow = -99.0f, lastMid = -99.0f, lastHigh = -99.0f, lastAir = -1.0f, lastWeight = -1.0f;

    struct MicEqCache
    {
        bool on = false;
        int type = -1, lowF = -1, midF = -1, highF = -1;
        float hpf = -1.0f, low = -99.0f, mid = -99.0f, high = -99.0f;
    };
    std::array<MicEqCache, 3> lastMicEq {};

    int lastCompType = -1;
    float lastThresh = -99.0f;
    bool lastScLink = false, lastScFilter = false;
    bool lastHqMode = true;

    // Smart Auto-Sleep en silencios (0.0% CPU en pistas en reposo; 0 colas cortadas!)
    int  silentSamplesCount = 0;
    bool isSleeping = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ShangriLabModernProcessor)
};
