#include "PluginProcessor.h"
#include "PluginEditor.h"

ShangriLabModernProcessor::ShangriLabModernProcessor()
    : AudioProcessor (BusesProperties()
        .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
        .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      apvts (*this, nullptr, "Parameters", createParameterLayout())
{
    pMode            = apvts.getRawParameterValue ("mode");
    pChainOrder      = apvts.getRawParameterValue ("chainOrder");
    pPhaseAlign      = apvts.getRawParameterValue ("phaseAlign");
    pPhaseInvert     = apvts.getRawParameterValue ("phaseInvert");
    pHqMode          = apvts.getRawParameterValue ("hqMode");

    pMotionOn        = apvts.getRawParameterValue ("motionOn");
    pMotionRouting   = apvts.getRawParameterValue ("motionRouting");
    pMotionMode      = apvts.getRawParameterValue ("motionMode");
    pMotionRate      = apvts.getRawParameterValue ("motionRate");
    pMotionDepth     = apvts.getRawParameterValue ("motionDepth");

    pRoomOn          = apvts.getRawParameterValue ("roomOn");
    pRoomDeMud       = apvts.getRawParameterValue ("roomDeMud");
    pMainStereo      = apvts.getRawParameterValue ("mainStereo");
    pMic2DimMode     = apvts.getRawParameterValue ("mic2DimMode");
    pFarShiftMode    = apvts.getRawParameterValue ("farShiftMode");
    pPairSpread      = apvts.getRawParameterValue ("pairSpread");
    pRoomAirTail     = apvts.getRawParameterValue ("roomAirTail");

    pSource          = apvts.getRawParameterValue ("source");
    pMonitorType     = apvts.getRawParameterValue ("monitorType");
    pRoom            = apvts.getRawParameterValue ("room");
    pWalls           = apvts.getRawParameterValue ("walls");
    pPreampCircuit   = apvts.getRawParameterValue ("preampCircuit");
    pGlueDrive       = apvts.getRawParameterValue ("glueDrive");

    for (size_t i = 0; i < 4; ++i)
    {
        const juce::String pfx = "mic" + juce::String (static_cast<int> (i) + 1);
        pMicX[i]    = apvts.getRawParameterValue (pfx + "X");
        pMicY[i]    = apvts.getRawParameterValue (pfx + "Y");
        pMicGain[i] = apvts.getRawParameterValue (pfx + "Gain");
    }

    pChamberOn       = apvts.getRawParameterValue ("chamberOn");
    pDelaySync       = apvts.getRawParameterValue ("delaySync");
    pChamberType     = apvts.getRawParameterValue ("chamberType");
    pChamberMix      = apvts.getRawParameterValue ("chamberMix");
    pChamberDecay    = apvts.getRawParameterValue ("chamberDecay");
    pChamberPreDelay = apvts.getRawParameterValue ("chamberPreDelay");
    pChamberWidth    = apvts.getRawParameterValue ("chamberWidth");

    pEqOn            = apvts.getRawParameterValue ("eqOn");
    pEqType          = apvts.getRawParameterValue ("eqType");
    pEqHpf           = apvts.getRawParameterValue ("eqHpf");
    pEqLowFreq       = apvts.getRawParameterValue ("eqLowFreq");
    pEqLow           = apvts.getRawParameterValue ("eqLow");
    pEqMidFreq       = apvts.getRawParameterValue ("eqMidFreq");
    pEqMid           = apvts.getRawParameterValue ("eqMid");
    pEqHighFreq      = apvts.getRawParameterValue ("eqHighFreq");
    pEqHigh          = apvts.getRawParameterValue ("eqHigh");
    pEqAir           = apvts.getRawParameterValue ("eqAir");

    pCompOn          = apvts.getRawParameterValue ("compOn");
    pCompType        = apvts.getRawParameterValue ("compType");
    pCompThresh      = apvts.getRawParameterValue ("compThresh");
    pCompMix         = apvts.getRawParameterValue ("compMix");
    pCompScLink      = apvts.getRawParameterValue ("compScLink");
    pCompScFilter    = apvts.getRawParameterValue ("compScFilter");

    pParCompOn       = apvts.getRawParameterValue ("parCompOn");
    pParCompAmt      = apvts.getRawParameterValue ("parCompAmt");
    pParCompRoute    = apvts.getRawParameterValue ("parCompRoute");

    pInputGain       = apvts.getRawParameterValue ("inputGain");
    pOutputGain      = apvts.getRawParameterValue ("outputGain");
}

juce::AudioProcessorValueTreeState::ParameterLayout ShangriLabModernProcessor::createParameterLayout()
{
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> p;

    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "mode", "Mode", juce::StringArray { "Reverb", "Modern Stage" }, 1));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "chainOrder", "Routing", juce::StringArray {
            "EQ-Comp -> Stage / FX",
            "Comp-EQ -> Stage / FX",
            "Stage -> EQ-Comp -> FX",
            "Stage -> Comp-EQ -> FX",
            "Stage / FX -> Comp-EQ"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("phaseAlign", "Phase Safe Auto-Align", true));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("phaseInvert", "Polarity Invert", false));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("hqMode", "Mixing 2x HQ (OFF = Tracking 0ms)", true));

    // Micro-Motion (0: Vocal Drift, 1: Wide Micro-Pan, 2: Orbit AM+FM)
    p.push_back (std::make_unique<juce::AudioParameterBool> ("motionOn", "Micro-Motion ON", false));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "motionRouting", "Motion Routing", juce::StringArray {
            "Pre-Stage", "Post-Stage", "Wet Only"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "motionMode", "Motion Mode", juce::StringArray {
            "Vocal Drift", "Wide Micro-Pan", "Orbit AM+FM"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterFloat> (
        "motionRate", "Motion Rate (Hz)",
        juce::NormalisableRange<float> (0.05f, 6.0f, 0.01f, 0.45f), 0.35f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("motionDepth", "Motion Depth", 0.0f, 1.0f, 0.28f));

    // Sala Moderna 3D + Modos Duales en Atril 2 (DIM/ROOM) y Atriles 3+4 (SHIFT/FAR)
    p.push_back (std::make_unique<juce::AudioParameterBool> ("roomOn", "Stage Power", true));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("roomDeMud", "Stage De-Mud", false));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("mainStereo", "Close Stereo", false));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("mic2DimMode", "Mic 2 Dimension Mode (OFF = Room Pair)", false));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("farShiftMode", "Mics 3+4 MicroShift Mode (OFF = Far Room)", true));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("pairSpread", "FX / Pair Wide", 0.0f, 1.5f, 1.0f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("roomAirTail", "Room Air / Tail", 0.0f, 1.0f, 0.42f));

    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "source", "Source", juce::StringArray {
            "Vocals", "Drums", "Guitar / Piano / Synth", "Monitors",
            "Guitar Cab (Mono)", "Guitar Cab (Stereo)", "Bass Amp (Low End)"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "monitorType", "Monitor", juce::StringArray { "Hi-Fi Reference", "NS-10 Nearfield", "Club Sub-Monitor" }, 0));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "room", "Modern Room", juce::StringArray { "Metro / Glass", "Modern Dry Booth" }, 0));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "walls", "Acoustics", juce::StringArray { "Tight / Controlled", "Bright / Open" }, 1));

    // EP-1 Glue & Preamp (Bandpass potente + Low Rec LR2)
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "preampCircuit", "EP-1 Glue & Preamp", juce::StringArray {
            "EP-1 Glue + Low Rec", "EP-1 Pure (0ms)", "Modern Solid-State", "Hi-Fi Tube"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("glueDrive", "Glue / Drive", 0.0f, 1.0f, 0.25f));

    // 4 Atriles: 1:CLOSE, 2:ROOM / DIM, 3:SHF L / FAR L, 4:SHF R / FAR R
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic1X", "Close Stand X", -1.0f, 1.0f,  0.00f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic1Y", "Close Stand Y",  0.0f, 1.0f,  0.16f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic1Gain", "Close Level", 0.0f, 1.5f,  1.00f));

    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic2X", "Room / Dim X",  -1.0f, 1.0f,  0.00f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic2Y", "Room / Dim Y",   0.0f, 1.0f,  0.46f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic2Gain", "Room / Dim Level", 0.0f, 1.5f, 0.24f));

    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic3X", "Shift L / Far L X", -1.0f, 1.0f, -0.52f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic3Y", "Shift L / Far L Y",  0.0f, 1.0f,  0.45f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic3Gain", "Shift L / Far L Level", 0.0f, 1.5f, 0.24f));

    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic4X", "Shift R / Far R X", -1.0f, 1.0f,  0.52f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic4Y", "Shift R / Far R Y",  0.0f, 1.0f,  0.45f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic4Gain", "Shift R / Far R Level", 0.0f, 1.5f, 0.24f));

    // Modern Delay & Chamber (v2.2.0: suma "Delay + Reverb" en indice 5, preservando 0..4 intactos!)
    p.push_back (std::make_unique<juce::AudioParameterBool> ("chamberOn", "Delay / Chamber Power", true));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("delaySync", "Delay BPM Sync", true));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "chamberType", "Delay / Chamber", juce::StringArray {
            "Digital Delay Sync", "Ping-Pong Clean", "Modern Plate", "Glass Hall", "Custom WAV IR", "Delay + Reverb"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("chamberMix", "Send", 0.0f, 1.0f, 0.18f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("chamberDecay", "Decay / FB", 0.15f, 1.0f, 0.55f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("chamberPreDelay", "Time / Pre (ms)", 0.0f, 600.0f, 350.0f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("chamberWidth", "Width", 0.0f, 1.5f, 1.0f));

    // Modern Surgical EQ (5 Perillas)
    p.push_back (std::make_unique<juce::AudioParameterBool> ("eqOn", "EQ Power", true));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "eqType", "EQ Model", juce::StringArray {
            "Modern Surgical (Pro)", "Modern Mastering", "Pop Air EQ", "SSL Clean"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("eqHpf", "HPF (Hz)", 20.0f, 300.0f, 20.0f));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "eqLowFreq", "Low Freq", juce::StringArray { "60 Hz", "110 Hz", "220 Hz" }, 1));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("eqLow", "Low (dB)", -12.0f, 12.0f, 0.0f));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "eqMidFreq", "Mid Freq", juce::StringArray { "350 Hz", "700 Hz", "1.6 kHz", "3.2 kHz", "4.8 kHz" }, 2));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("eqMid", "Mid (dB)", -12.0f, 12.0f, 0.0f));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "eqHighFreq", "High Freq", juce::StringArray { "10 kHz", "12 kHz", "16 kHz" }, 1));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("eqHigh", "High (dB)", -12.0f, 12.0f, 0.0f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("eqAir", "Fresh Air", 0.0f, 1.0f, 0.0f));

    // Modern Dynamics (OTT / Multipressor con Auto-Gain RMS + Modern VCA)
    p.push_back (std::make_unique<juce::AudioParameterBool> ("compOn", "Compressor Power", true));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "compType", "Comp Model", juce::StringArray {
            "OTT (3-Band Up/Down)", "Multipressor (3-Band)", "Modern VCA (SSL Bus)"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("compThresh", "Threshold (dB)", -40.0f, 0.0f, -16.0f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("compMix", "Comp Mix", 0.0f, 1.0f, 0.35f));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("compScLink", "SC Stereo Link", true));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("compScFilter", "SC Low Protect / HPF", false));

    p.push_back (std::make_unique<juce::AudioParameterBool> ("parCompOn", "Parallel Punch ON", false));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("parCompAmt", "Parallel Blend", 0.0f, 1.0f, 0.35f));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "parCompRoute", "Parallel Target", juce::StringArray { "All Bus", "Stage Mics" }, 1));

    // Master Input & Output
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("inputGain",  "Input (dB)",  -18.0f, 18.0f, 0.0f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("outputGain", "Output (dB)", -18.0f, 12.0f, 0.0f));

    return { p.begin(), p.end() };
}

void ShangriLabModernProcessor::loadCustomIR (const juce::File& file)
{
    if (! file.existsAsFile()) return;
    acousticEngine.loadCustomIR (file);
    apvts.state.setProperty ("customIRPath", file.getFullPathName(), nullptr);
}

void ShangriLabModernProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    currentSampleRate = sampleRate;

    monitorVoicing.prepare (sampleRate);
    cabVoicing.prepare (sampleRate);

    microMotionFX.prepare (sampleRate);
    consoleChain.prepare (sampleRate, samplesPerBlock);
    acousticEngine.prepare (sampleRate, samplesPerBlock);

    // Pre-asignacion holgada para cero realocaciones en el hilo de audio ante bloques variables de Logic
    const int safeScratchSamples = std::max (4096, samplesPerBlock * 2);
    chamberScratch.setSize    (2, safeScratchSamples, false, false, true);
    dryTapBuffer.setSize      (2, safeScratchSamples, false, false, true);
    sideMotionScratch.setSize (2, safeScratchSamples, false, false, true);

    smoothedInGain.reset  (sampleRate, 0.020);
    smoothedInGain.setCurrentAndTargetValue  (AnalogDspFast::fastDbToGain (loadParam (pInputGain)));
    smoothedOutGain.reset (sampleRate, 0.020);
    smoothedOutGain.setCurrentAndTargetValue (AnalogDspFast::fastDbToGain (loadParam (pOutputGain)));

    const bool hqMode = loadParam (pHqMode) >= 0.5f;
    lastHqMode = hqMode;
    setLatencySamples (hqMode ? consoleChain.getOversampledLatencySamples() : 0);

    updateFiltersAndChain (true);
}

void ShangriLabModernProcessor::releaseResources() {}

bool ShangriLabModernProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    if (layouts.getMainOutputChannelSet() != juce::AudioChannelSet::stereo())
        return false;

    const auto inSet = layouts.getMainInputChannelSet();
    return inSet == juce::AudioChannelSet::stereo() || inSet == juce::AudioChannelSet::mono();
}

void ShangriLabModernProcessor::updateFiltersAndChain (bool force)
{
    const int srcIdx      = static_cast<int> (loadParam (pSource));
    const int monIdx      = static_cast<int> (loadParam (pMonitorType));
    const int preampCirc  = static_cast<int> (loadParam (pPreampCircuit));
    const float drvAmt    = loadParam (pGlueDrive);

    const float mic1X = loadParam (pMicX[0]);
    const float mic1Y = loadParam (pMicY[0]);
    const float offAxisAngle = std::atan2 (std::abs (mic1X), 0.25f + mic1Y);
    const float offAxisNorm  = std::clamp (offAxisAngle / (juce::MathConstants<float>::pi * 0.42f), 0.0f, 1.0f);

    if (force || preampCirc != lastPreampCircuit || std::abs (drvAmt - lastDrvAmt) > 0.002f)
    {
        consoleChain.updatePreamp (preampCirc, drvAmt);
        lastPreampCircuit = preampCirc;
    }

    if (force || srcIdx != lastSrcIdx || monIdx != lastMonIdx
        || std::abs (drvAmt - lastDrvAmt) > 0.002f || std::abs (offAxisNorm - lastOffAxis) > 0.01f)
    {
        monitorVoicing.configure (srcIdx == 3, monIdx, drvAmt, offAxisNorm);
        cabVoicing.configure (srcIdx, drvAmt, offAxisNorm);
        lastSrcIdx  = srcIdx;
        lastMonIdx  = monIdx;
        lastDrvAmt  = drvAmt;
        lastOffAxis = offAxisNorm;
    }

    const int eqType      = static_cast<int> (loadParam (pEqType));
    const float hpf       = loadParam (pEqHpf);
    const int lowFreqIdx  = static_cast<int> (loadParam (pEqLowFreq));
    const float low       = loadParam (pEqLow);
    const int midFreqIdx  = static_cast<int> (loadParam (pEqMidFreq));
    const float mid       = loadParam (pEqMid);
    const int highFreqIdx = static_cast<int> (loadParam (pEqHighFreq));
    const float high      = loadParam (pEqHigh);
    const float air       = loadParam (pEqAir);

    if (force || eqType != lastEqType
        || lowFreqIdx != lastLowF || midFreqIdx != lastMidF || highFreqIdx != lastHighF
        || std::abs (hpf - lastHpf) > 0.05f || std::abs (low - lastLow) > 0.01f
        || std::abs (mid - lastMid) > 0.01f || std::abs (high - lastHigh) > 0.01f
        || std::abs (air - lastAir) > 0.005f)
    {
        consoleChain.updateEq (eqType, hpf, lowFreqIdx, low, midFreqIdx, mid, highFreqIdx, high, air);
        lastEqType = eqType;
        lastLowF = lowFreqIdx; lastMidF = midFreqIdx; lastHighF = highFreqIdx;
        lastHpf = hpf; lastLow = low; lastMid = mid; lastHigh = high; lastAir = air;
    }

    const int compType  = static_cast<int> (loadParam (pCompType));
    const float thresh  = loadParam (pCompThresh);
    const bool scLink   = loadParam (pCompScLink) >= 0.5f;
    const bool scFilter = loadParam (pCompScFilter) >= 0.5f;

    if (force || compType != lastCompType || std::abs (thresh - lastThresh) > 0.02f
        || scLink != lastScLink || scFilter != lastScFilter)
    {
        consoleChain.configureComps (compType, thresh, scFilter, scLink);
        lastCompType = compType; lastThresh = thresh;
        lastScLink = scLink; lastScFilter = scFilter;
    }
}

void ShangriLabModernProcessor::processSourceVoicingStage (juce::AudioBuffer<float>& buffer, bool roomOn)
{
    if (! roomOn) return;
    monitorVoicing.processBuffer (buffer);
    cabVoicing.processBuffer (buffer);
}

void ShangriLabModernProcessor::processRoomStage (juce::AudioBuffer<float>& buffer, int modeIdx, bool roomOn, juce::AudioBuffer<float>* mainTapOut)
{
    if (! roomOn)
    {
        acousticEngine.notifyRoomBypassed();
        if (modeIdx == 0)
            buffer.clear();
        return;
    }

    const bool parOn   = loadParam (pParCompOn) >= 0.5f;
    const int parRoute = static_cast<int> (loadParam (pParCompRoute));

    ModernRoomConfig cfg;
    cfg.modeIdx           = modeIdx;
    cfg.sourceIdx         = static_cast<int> (loadParam (pSource));
    cfg.roomIdx           = static_cast<int> (loadParam (pRoom));
    cfg.wallsLive         = static_cast<int> (loadParam (pWalls));
    cfg.phaseSafe         = loadParam (pPhaseAlign) >= 0.5f;
    cfg.phaseInvert       = loadParam (pPhaseInvert) >= 0.5f;
    cfg.mainStereo        = loadParam (pMainStereo) >= 0.5f;
    cfg.deMudOn           = loadParam (pRoomDeMud) >= 0.5f;
    cfg.mic2DimMode       = loadParam (pMic2DimMode) >= 0.5f;
    cfg.farShiftMode      = loadParam (pFarShiftMode) >= 0.5f;
    cfg.soloMask          = soloMask.load (std::memory_order_relaxed);
    cfg.pairSpread        = loadParam (pPairSpread);
    cfg.roomAirTail       = loadParam (pRoomAirTail);
    cfg.roomParallelPunch = parOn && (parRoute == 1);
    cfg.roomParallelAmt   = loadParam (pParCompAmt);

    cfg.micX    = { loadParam (pMicX[0]), loadParam (pMicX[1]), loadParam (pMicX[2]), loadParam (pMicX[3]) };
    cfg.micY    = { loadParam (pMicY[0]), loadParam (pMicY[1]), loadParam (pMicY[2]), loadParam (pMicY[3]) };
    cfg.micGain = { loadParam (pMicGain[0]), loadParam (pMicGain[1]), loadParam (pMicGain[2]), loadParam (pMicGain[3]) };

    acousticEngine.processModernRoom (buffer, cfg, mainTapOut);
}

void ShangriLabModernProcessor::processConsoleStage (juce::AudioBuffer<float>& buffer, bool hqMode)
{
    const int order    = static_cast<int> (loadParam (pChainOrder));
    const bool parOn   = loadParam (pParCompOn) >= 0.5f;
    const int parRoute = static_cast<int> (loadParam (pParCompRoute));

    ModernConsoleChain::ChainSettings s;
    s.hqOversampling = hqMode;
    s.routingOrder   = (order == 1 || order == 3 || order == 4) ? 1 : 0;
    s.eqOn           = loadParam (pEqOn) >= 0.5f;
    s.compOn         = loadParam (pCompOn) >= 0.5f;
    s.compMix        = loadParam (pCompMix);
    s.parallelOn     = parOn && (parRoute == 0);
    s.parallelAmount = loadParam (pParCompAmt);
    s.preampCircuit  = static_cast<int> (loadParam (pPreampCircuit));
    s.glueDrive      = loadParam (pGlueDrive);

    consoleChain.processBlock (buffer, s);
}

void ShangriLabModernProcessor::processMicroMotion (juce::AudioBuffer<float>& buffer, bool wetSideOnly)
{
    const bool enabled = loadParam (pMotionOn) >= 0.5f;
    const int modeIdx  = static_cast<int> (loadParam (pMotionMode));
    const float rateHz = loadParam (pMotionRate);
    const float depth  = loadParam (pMotionDepth);

    if (! enabled || depth <= 0.001f)
    {
        microMotionFX.processBuffer (buffer, false, modeIdx, rateHz, depth, 1.0f);
        return;
    }

    const bool phaseSafe   = loadParam (pPhaseAlign) >= 0.5f;
    const bool shiftActive = (loadParam (pRoomOn) >= 0.5f)
                          && (loadParam (pFarShiftMode) >= 0.5f)
                          && (loadParam (pMicGain[2]) > 0.01f || loadParam (pMicGain[3]) > 0.01f);
    const float fmScale    = (phaseSafe && shiftActive && ! wetSideOnly) ? 0.65f : 1.0f;

    if (! wetSideOnly)
    {
        microMotionFX.processBuffer (buffer, true, modeIdx, rateHz, depth, fmScale);
        return;
    }

    const int numSamples = buffer.getNumSamples();
    if (sideMotionScratch.getNumChannels() < 2 || sideMotionScratch.getNumSamples() < numSamples)
        sideMotionScratch.setSize (2, numSamples, false, false, true);

    auto* L  = buffer.getWritePointer (0);
    auto* R  = buffer.getWritePointer (1);
    auto* sL = sideMotionScratch.getWritePointer (0);
    auto* sR = sideMotionScratch.getWritePointer (1);

    for (int i = 0; i < numSamples; ++i)
    {
        const float side = 0.5f * (L[i] - R[i]);
        sL[i] =  side;
        sR[i] = -side;
    }

    // Vista exacta de numSamples para no procesar el padding de pre-asignacion!
    juce::AudioBuffer<float> sideView (sideMotionScratch.getArrayOfWritePointers(), 2, numSamples);
    microMotionFX.processBuffer (sideView, true, modeIdx, rateHz, depth, 1.0f);

    for (int i = 0; i < numSamples; ++i)
    {
        const float mid = 0.5f * (L[i] + R[i]);
        L[i] = mid + sL[i];
        R[i] = mid + sR[i];
    }
}

void ShangriLabModernProcessor::processDelayChamberStage (const juce::AudioBuffer<float>& feedBuffer,
                                                          juce::AudioBuffer<float>& outputBuffer,
                                                          double hostBpm,
                                                          float extraPreDelayMs)
{
    const bool enabled  = loadParam (pChamberOn) >= 0.5f;
    const bool syncOn   = loadParam (pDelaySync) >= 0.5f;
    const int chType    = static_cast<int> (loadParam (pChamberType));
    const float chMix   = loadParam (pChamberMix);
    const float chDec   = loadParam (pChamberDecay);
    const float chPre   = loadParam (pChamberPreDelay);
    const float chWid   = loadParam (pChamberWidth);

    acousticEngine.processDelayAndChamber (feedBuffer, outputBuffer, chamberScratch,
                                           enabled, chType, chMix, chDec, chPre, chWid,
                                           syncOn, hostBpm, extraPreDelayMs);
}

void ShangriLabModernProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    const int numSamples = buffer.getNumSamples();
    if (numSamples <= 0) return;

    if (getTotalNumInputChannels() == 1 && buffer.getNumChannels() >= 2)
        buffer.copyFrom (1, 0, buffer, 0, 0, numSamples);

    const float targetInGain = AnalogDspFast::fastDbToGain (loadParam (pInputGain));
    smoothedInGain.setTargetValue (targetInGain);
    if (smoothedInGain.isSmoothing() || std::abs (targetInGain - 1.0f) > 1.0e-5f)
        smoothedInGain.applyGain (buffer, numSamples);

    const bool hqMode = loadParam (pHqMode) >= 0.5f;
    if (hqMode != lastHqMode)
    {
        lastHqMode = hqMode;
        setLatencySamples (hqMode ? consoleChain.getOversampledLatencySamples() : 0);
    }

    double hostBpm = 120.0;
    if (auto* ph = getPlayHead())
    {
        if (auto pos = ph->getPosition())
        {
            if (auto bpmOpt = pos->getBpm())
                if (*bpmOpt > 20.0 && *bpmOpt < 300.0)
                    hostBpm = *bpmOpt;
        }
    }

    updateFiltersAndChain (false);

    if (buffer.getNumChannels() >= 2)
    {
        const int modeIdx       = static_cast<int> (loadParam (pMode));
        const int order         = static_cast<int> (loadParam (pChainOrder));
        const bool roomOn       = loadParam (pRoomOn) >= 0.5f;
        const int motionRoute   = static_cast<int> (loadParam (pMotionRouting));
        const bool chamberActive = (loadParam (pChamberOn) >= 0.5f)
                                   && (loadParam (pChamberMix) > 0.001f);

        if (chamberActive && (dryTapBuffer.getNumChannels() < 2 || dryTapBuffer.getNumSamples() < numSamples))
            dryTapBuffer.setSize (2, numSamples, false, false, true);

        // En Modern Stage con STAGE ON, Delay & Chamber se alimenta del tap limpio de 1:CLOSE
        // (post-EQ/Comp/EP-1 + nivel/distancia/solo de 1:CLOSE, sin barro de los atriles 2/3/4).
        // En Reverb (100% Wet) o con STAGE OFF, toma el tap directo post-EQ/Comp.
        const bool useCloseMainTap = chamberActive && roomOn && (modeIdx == 1);

        if (order == 0 || order == 1)
        {
            processConsoleStage (buffer, hqMode);
            processSourceVoicingStage (buffer, roomOn);

            if (motionRoute == 0)
                processMicroMotion (buffer, false);

            if (chamberActive && ! useCloseMainTap)
            {
                dryTapBuffer.copyFrom (0, 0, buffer, 0, 0, numSamples);
                dryTapBuffer.copyFrom (1, 0, buffer, 1, 0, numSamples);
            }

            processRoomStage (buffer, modeIdx, roomOn, useCloseMainTap ? &dryTapBuffer : nullptr);
            processDelayChamberStage (dryTapBuffer, buffer, hostBpm, 0.0f);

            if (motionRoute == 1)
                processMicroMotion (buffer, false);
            else if (motionRoute == 2)
                processMicroMotion (buffer, true);
        }
        else if (order == 2 || order == 3)
        {
            processSourceVoicingStage (buffer, roomOn);

            if (motionRoute == 0)
                processMicroMotion (buffer, false);

            processRoomStage (buffer, modeIdx, roomOn, nullptr);
            processConsoleStage (buffer, hqMode);

            if (chamberActive)
            {
                dryTapBuffer.copyFrom (0, 0, buffer, 0, 0, numSamples);
                dryTapBuffer.copyFrom (1, 0, buffer, 1, 0, numSamples);
            }

            processDelayChamberStage (dryTapBuffer, buffer, hostBpm, 0.0f);

            if (motionRoute == 1)
                processMicroMotion (buffer, false);
            else if (motionRoute == 2)
                processMicroMotion (buffer, true);
        }
        else
        {
            processSourceVoicingStage (buffer, roomOn);

            if (motionRoute == 0)
                processMicroMotion (buffer, false);

            if (chamberActive && ! useCloseMainTap)
            {
                dryTapBuffer.copyFrom (0, 0, buffer, 0, 0, numSamples);
                dryTapBuffer.copyFrom (1, 0, buffer, 1, 0, numSamples);
            }

            processRoomStage (buffer, modeIdx, roomOn, useCloseMainTap ? &dryTapBuffer : nullptr);
            processDelayChamberStage (dryTapBuffer, buffer, hostBpm, 0.0f);
            processConsoleStage (buffer, hqMode);

            if (motionRoute == 1)
                processMicroMotion (buffer, false);
            else if (motionRoute == 2)
                processMicroMotion (buffer, true);
        }
    }

    const float targetOutGain = AnalogDspFast::fastDbToGain (loadParam (pOutputGain));
    smoothedOutGain.setTargetValue (targetOutGain);
    if (smoothedOutGain.isSmoothing() || std::abs (targetOutGain - 1.0f) > 1.0e-5f)
        smoothedOutGain.applyGain (buffer, numSamples);

    // Master Soft-Ceiling (-0.3 dBFS) + medicion RMS fusionados en 1 sola pasada sobre memoria
    constexpr float softThresh  = 0.89125f;
    constexpr float softCeiling = 0.96605f;
    constexpr float softHead    = softCeiling - softThresh;
    constexpr float invSoftHead = 1.0f / softHead;

    const int numCh = std::min (2, buffer.getNumChannels());
    float sumSqL = 0.0f;
    float sumSqR = 0.0f;

    if (numCh == 2)
    {
        auto* dataL = buffer.getWritePointer (0);
        auto* dataR = buffer.getWritePointer (1);
        for (int i = 0; i < numSamples; ++i)
        {
            float xL = dataL[i];
            const float axL = std::abs (xL);
            if (axL > softThresh)
            {
                const float sh = softThresh + softHead * AnalogDspFast::fastTanh ((axL - softThresh) * invSoftHead);
                xL = (xL >= 0.0f) ? sh : -sh;
                dataL[i] = xL;
            }
            sumSqL += xL * xL;

            float xR = dataR[i];
            const float axR = std::abs (xR);
            if (axR > softThresh)
            {
                const float sh = softThresh + softHead * AnalogDspFast::fastTanh ((axR - softThresh) * invSoftHead);
                xR = (xR >= 0.0f) ? sh : -sh;
                dataR[i] = xR;
            }
            sumSqR += xR * xR;
        }
    }
    else if (numCh == 1)
    {
        auto* dataL = buffer.getWritePointer (0);
        for (int i = 0; i < numSamples; ++i)
        {
            float xL = dataL[i];
            const float axL = std::abs (xL);
            if (axL > softThresh)
            {
                const float sh = softThresh + softHead * AnalogDspFast::fastTanh ((axL - softThresh) * invSoftHead);
                xL = (xL >= 0.0f) ? sh : -sh;
                dataL[i] = xL;
            }
            sumSqL += xL * xL;
        }
    }

    const float invN = 1.0f / static_cast<float> (numSamples);
    const float rms = 0.5f * (std::sqrt (sumSqL * invN) + std::sqrt (sumSqR * invN));
    outputVuDb.store (AnalogDspFast::fastGainToDb (rms + 1e-6f), std::memory_order_relaxed);
}

juce::AudioProcessorEditor* ShangriLabModernProcessor::createEditor()
{
    return new ShangriLabModernEditor (*this);
}

void ShangriLabModernProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    auto state = apvts.copyState();
    std::unique_ptr<juce::XmlElement> xml (state.createXml());
    copyXmlToBinary (*xml, destData);
}

void ShangriLabModernProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    std::unique_ptr<juce::XmlElement> xmlState (getXmlFromBinary (data, sizeInBytes));
    if (xmlState && xmlState->hasTagName (apvts.state.getType()))
    {
        apvts.replaceState (juce::ValueTree::fromXml (*xmlState));

        const juce::String irPath = apvts.state.getProperty ("customIRPath").toString();
        if (irPath.isNotEmpty())
        {
            const juce::File irFile (irPath);
            if (irFile.existsAsFile())
                acousticEngine.loadCustomIR (irFile);
        }

        updateFiltersAndChain (true);
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new ShangriLabModernProcessor();
}
