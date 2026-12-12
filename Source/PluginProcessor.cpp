#include "PluginProcessor.h"
#include "PluginEditor.h"

namespace
{
    static constexpr std::array<const char*, ShangriLabModernProcessor::kNumMorphParams> kMorphParamIds {
        "motionRate", "motionDepth",
        "pairSpread", "roomAttack", "roomAirTail", "glueDrive",
        "mic1X", "mic1Y", "mic1Gain",
        "mic2X", "mic2Y", "mic2Gain",
        "mic3X", "mic3Y", "mic3Gain",
        "mic4X", "mic4Y", "mic4Gain",
        "chamberMix", "chamberDecay", "chamberPreDelay", "chamberWidth",
        "eqHpf", "eqLow", "eqMid", "eqHigh", "eqAir", "eqWeight",
        "eqMic2Hpf", "eqMic2Low", "eqMic2Mid", "eqMic2High",
        "eqMic3Hpf", "eqMic3Low", "eqMic3Mid", "eqMic3High",
        "eqMic4Hpf", "eqMic4Low", "eqMic4Mid", "eqMic4High",
        "compThresh", "compMix", "parCompAmt", "pulseDepth"
    };

    juce::ValueTree makeCleanAbCopy (const juce::ValueTree& src)
    {
        auto copy = src.createCopy();
        for (int i = copy.getNumChildren() - 1; i >= 0; --i)
        {
            const auto t = copy.getChild (i).getType().toString();
            if (t == "MorphSlotA" || t == "MorphSlotB")
                copy.removeChild (i, nullptr);
        }
        return copy;
    }
}

ShangriLabModernProcessor::ShangriLabModernProcessor()
    : AudioProcessor (BusesProperties()
        .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
        .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      apvts (*this, &undoManager, "Parameters", createParameterLayout())
{
    pMode            = apvts.getRawParameterValue ("mode");
    pChainOrder      = apvts.getRawParameterValue ("chainOrder");
    pPhaseAlign      = apvts.getRawParameterValue ("phaseAlign");
    pPhaseInvert     = apvts.getRawParameterValue ("phaseInvert");
    pHqMode          = apvts.getRawParameterValue ("hqMode");

    pMorphAmount     = apvts.getRawParameterValue ("morphAmount");
    pMorphGlide      = apvts.getRawParameterValue ("morphGlide");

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
    pRoomAttack      = apvts.getRawParameterValue ("roomAttack");
    pRoomAirTail     = apvts.getRawParameterValue ("roomAirTail");

    pSource           = apvts.getRawParameterValue ("source");
    pMonitorType      = apvts.getRawParameterValue ("monitorType");
    pTranslationModel = apvts.getRawParameterValue ("translationModel");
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

    pPulseOn         = apvts.getRawParameterValue ("pulseOn");
    pPulseStage      = apvts.getRawParameterValue ("pulseStage");
    pPulsePattern    = apvts.getRawParameterValue ("pulsePattern");
    pPulseDepth      = apvts.getRawParameterValue ("pulseDepth");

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
    pEqWeight        = apvts.getRawParameterValue ("eqWeight");

    for (size_t m = 0; m < 3; ++m)
    {
        const juce::String pfx = "eqMic" + juce::String (static_cast<int> (m) + 2);
        pMicEqOn[m]       = apvts.getRawParameterValue (pfx + "On");
        pMicEqType[m]     = apvts.getRawParameterValue (pfx + "Type");
        pMicEqHpf[m]      = apvts.getRawParameterValue (pfx + "Hpf");
        pMicEqLowFreq[m]  = apvts.getRawParameterValue (pfx + "LowFreq");
        pMicEqLow[m]      = apvts.getRawParameterValue (pfx + "Low");
        pMicEqMidFreq[m]  = apvts.getRawParameterValue (pfx + "MidFreq");
        pMicEqMid[m]      = apvts.getRawParameterValue (pfx + "Mid");
        pMicEqHighFreq[m] = apvts.getRawParameterValue (pfx + "HighFreq");
        pMicEqHigh[m]     = apvts.getRawParameterValue (pfx + "High");
    }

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

    for (size_t i = 0; i < kNumMorphParams; ++i)
    {
        morphParamPtrs[i] = apvts.getRawParameterValue (kMorphParamIds[i]);
        const float val = loadParam (morphParamPtrs[i]);
        morphSnapA[i].store (val, std::memory_order_relaxed);
        morphSnapB[i].store (val, std::memory_order_relaxed);
        effectiveMorphVals[i] = val;
    }
    morphSnapshotsReady.store (true, std::memory_order_release);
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

    // MORPH Macro (VERSE A <-> CHORUS B — 100% automatizable y asignable a MIDI!)
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("morphAmount", "Morph (A/Verse <-> B/Chorus)", 0.0f, 1.0f, 0.0f));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "morphGlide", "Morph Glide Time", juce::StringArray { "INST", "0.3s", "1 BAR", "2 BAR" }, 2));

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

    p.push_back (std::make_unique<juce::AudioParameterBool> ("roomOn", "Stage Power", true));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("roomDeMud", "Stage De-Mud", false));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("mainStereo", "Close Stereo", false));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("mic2DimMode", "Mic 2 Dimension Mode (OFF = Room Pair)", false));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "farShiftMode", "Mics 3+4 Mode", juce::StringArray {
            "Far Room Mics", "MicroShift v3", "Formant Double", "Formant Invert"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("pairSpread", "FX / Pair Wide", 0.0f, 1.5f, 1.0f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("roomAttack", "Stage Attack (Mics 2-4)", 0.0f, 1.0f, 0.0f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("roomAirTail", "Room Air / Tail", 0.0f, 1.0f, 0.42f));

    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "source", "Source", juce::StringArray {
            "Vocals", "Drums", "Guitar / Piano / Synth", "Monitors",
            "Guitar Cab (Mono)", "Guitar Cab (Stereo)", "Bass Amp (Low End)",
            "Line / Direct", "FRFR Cab", "Translation / Lo-Fi"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "monitorType", "Monitor", juce::StringArray {
            "Hi-Fi Reference", "NS-10 Nearfield", "Audiophile Hi-End"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "translationModel", "Playback System", juce::StringArray {
            "Vinyl Player", "Car Cabin (SUV)", "Earbuds / In-Ear",
            "Smartphone Speaker", "Boombox / BT Speaker", "Vintage Radio (AM)", "Megaphone (Bullhorn)"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "room", "Modern Room", juce::StringArray { "Metro / Glass", "Modern Dry Booth" }, 0));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "walls", "Acoustics", juce::StringArray { "Tight / Controlled", "Bright / Open" }, 1));

    // 4 Preamps Modernos (0: EP-1 Glue + Low Rec | 1: EP-1 Glue | 2: Modern Clean | 3: Sub-Harmonic Bass)
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "preampCircuit", "Preamp & Glue", juce::StringArray {
            "EP-1 Glue + Low Rec", "EP-1 Glue", "Modern Clean", "Sub-Harmonic Bass"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("glueDrive", "Glue / Drive", 0.0f, 1.0f, 0.00f));

    // Default Blank Canvas: 1:CLOSE activo (1.00) + 3/4:FAR sutiles (0.18), 2:ROOM en 0.00
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic1X", "Close Stand X", -1.0f, 1.0f,  0.00f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic1Y", "Close Stand Y",  0.0f, 1.0f,  0.16f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic1Gain", "Close Level", 0.0f, 1.5f,  1.00f));

    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic2X", "Room / Dim X",  -1.0f, 1.0f,  0.00f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic2Y", "Room / Dim Y",   0.0f, 1.0f,  0.46f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic2Gain", "Room / Dim Level", 0.0f, 1.5f, 0.00f));

    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic3X", "Shift L / Far L X", -1.0f, 1.0f, -0.58f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic3Y", "Shift L / Far L Y",  0.0f, 1.0f,  0.72f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic3Gain", "Shift L / Far L Level", 0.0f, 1.5f, 0.18f));

    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic4X", "Shift R / Far R X", -1.0f, 1.0f,  0.58f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic4Y", "Shift R / Far R Y",  0.0f, 1.0f,  0.72f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("mic4Gain", "Shift R / Far R Level", 0.0f, 1.5f, 0.18f));

    p.push_back (std::make_unique<juce::AudioParameterBool> ("chamberOn", "Delay / Chamber Power", false));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("delaySync", "Delay BPM Sync", true));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "chamberType", "Delay / Chamber", juce::StringArray {
            "Digital Delay Sync", "Ping-Pong Clean", "Modern Plate", "Glass Hall", "Custom WAV IR", "Delay + Reverb"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("chamberMix", "Send", 0.0f, 1.0f, 0.18f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("chamberDecay", "Decay / FB", 0.15f, 1.0f, 0.55f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("chamberPreDelay", "Time / Pre (ms)", 0.0f, 600.0f, 350.0f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("chamberWidth", "Width", 0.0f, 1.5f, 1.0f));

    // GROOVE / PULSE ENGINE (clavado al compas via ppqPosition)
    p.push_back (std::make_unique<juce::AudioParameterBool> ("pulseOn", "Groove / Pulse ON", false));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("pulseStage", "Groove / Pulse +Stage Mics 2-4", false));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "pulsePattern", "Groove Pattern", juce::StringArray {
            "Pump 1/4 (Sidechain)", "Pulse 1/8 (Modern)", "Gate 1/16 (Chop)", "Reverse Swell 1/2"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("pulseDepth", "Groove Depth", 0.0f, 1.0f, 0.60f));

    // 7 EQs (3 Modernos + 4 Clasicos de Shangri-La Studios — 5 frecuencias por banda!)
    const juce::StringArray eqModelNames {
        "Modern Surgical (Pro)", "Modern Mastering", "Pop Air EQ",
        "Neve 1073", "Pultec EQP-1A", "API 550A", "SSL 4000E"
    };

    p.push_back (std::make_unique<juce::AudioParameterBool> ("eqOn", "EQ Power", true));
    p.push_back (std::make_unique<juce::AudioParameterChoice> ("eqType", "EQ Model", eqModelNames, 0));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("eqHpf", "HPF (Hz)", 20.0f, 300.0f, 20.0f));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "eqLowFreq", "Low Freq", juce::StringArray { "Pos 1 (Sub)", "Pos 2 (Low)", "Pos 3 (Warm)", "Pos 4 (Upper)", "Pos 5 (Body)" }, 2));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("eqLow", "Low (dB)", -12.0f, 12.0f, 0.0f));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "eqMidFreq", "Mid Freq", juce::StringArray { "Pos 1 (Low-Mid)", "Pos 2 (Warm-Mid)", "Pos 3 (Core)", "Pos 4 (Presence)", "Pos 5 (Bite)" }, 2));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("eqMid", "Mid (dB)", -12.0f, 12.0f, 0.0f));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "eqHighFreq", "High Freq", juce::StringArray { "Pos 1 (Presence)", "Pos 2 (Sheen)", "Pos 3 (Classic)", "Pos 4 (Air)", "Pos 5 (Ultra)" }, 2));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("eqHigh", "High (dB)", -12.0f, 12.0f, 0.0f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("eqAir", "Fresh Air (2x)", 0.0f, 1.0f, 0.0f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("eqWeight", "Modern Weight (Sub Harm)", 0.0f, 1.0f, 0.0f));

    // EQ independiente por microfono (Mic 2, Mic 3, Mic 4 — 7 modelos, OFF = 0.0% CPU!)
    for (int m = 2; m <= 4; ++m)
    {
        const juce::String pfx = "eqMic" + juce::String (m);
        const juce::String lbl = "Mic " + juce::String (m) + " EQ ";
        p.push_back (std::make_unique<juce::AudioParameterBool> (pfx + "On", lbl + "Power", false));
        p.push_back (std::make_unique<juce::AudioParameterChoice> (pfx + "Type", lbl + "Model", eqModelNames, 0));
        p.push_back (std::make_unique<juce::AudioParameterFloat> (pfx + "Hpf", lbl + "HPF (Hz)", 20.0f, 300.0f, 20.0f));
        p.push_back (std::make_unique<juce::AudioParameterChoice> (
            pfx + "LowFreq", lbl + "Low Freq", juce::StringArray { "Pos 1 (Sub)", "Pos 2 (Low)", "Pos 3 (Warm)", "Pos 4 (Upper)", "Pos 5 (Body)" }, 2));
        p.push_back (std::make_unique<juce::AudioParameterFloat> (pfx + "Low", lbl + "Low (dB)", -12.0f, 12.0f, 0.0f));
        p.push_back (std::make_unique<juce::AudioParameterChoice> (
            pfx + "MidFreq", lbl + "Mid Freq", juce::StringArray { "Pos 1 (Low-Mid)", "Pos 2 (Warm-Mid)", "Pos 3 (Core)", "Pos 4 (Presence)", "Pos 5 (Bite)" }, 2));
        p.push_back (std::make_unique<juce::AudioParameterFloat> (pfx + "Mid", lbl + "Mid (dB)", -12.0f, 12.0f, 0.0f));
        p.push_back (std::make_unique<juce::AudioParameterChoice> (
            pfx + "HighFreq", lbl + "High Freq", juce::StringArray { "Pos 1 (Presence)", "Pos 2 (Sheen)", "Pos 3 (Classic)", "Pos 4 (Air)", "Pos 5 (Ultra)" }, 2));
        p.push_back (std::make_unique<juce::AudioParameterFloat> (pfx + "High", lbl + "High (dB)", -12.0f, 12.0f, 0.0f));
    }

    p.push_back (std::make_unique<juce::AudioParameterBool> ("compOn", "Compressor Power", true));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "compType", "Comp Model", juce::StringArray {
            "OTT (3-Band Up/Down)", "Multipressor (3-Band)", "Modern VCA (SSL Bus)"
        }, 0));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("compThresh", "Threshold (dB)", -40.0f, 0.0f, 0.0f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("compMix", "Comp Mix", 0.0f, 1.0f, 0.35f));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("compScLink", "SC Stereo Link", true));
    p.push_back (std::make_unique<juce::AudioParameterBool> ("compScFilter", "SC Low Protect / HPF", false));

    p.push_back (std::make_unique<juce::AudioParameterBool> ("parCompOn", "Parallel Punch ON", false));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("parCompAmt", "Parallel Blend", 0.0f, 1.0f, 0.35f));
    p.push_back (std::make_unique<juce::AudioParameterChoice> (
        "parCompRoute", "Parallel Target", juce::StringArray { "All Bus", "Stage Mics", "Delay / Ch", "Close Mic" }, 1));

    p.push_back (std::make_unique<juce::AudioParameterFloat> ("inputGain",  "Input (dB)",  -18.0f, 18.0f, 0.0f));
    p.push_back (std::make_unique<juce::AudioParameterFloat> ("outputGain", "Output (dB)", -18.0f, 12.0f, 0.0f));

    return { p.begin(), p.end() };
}

void ShangriLabModernProcessor::captureLiveToMorphSlot (int slotIdx) noexcept
{
    auto& dst = (slotIdx == 1) ? morphSnapB : morphSnapA;
    for (size_t i = 0; i < kNumMorphParams; ++i)
        dst[i].store (loadParam (morphParamPtrs[i]), std::memory_order_relaxed);
}

void ShangriLabModernProcessor::captureValueTreeToMorphSlot (const juce::ValueTree& vt, int slotIdx) noexcept
{
    if (! vt.isValid()) return;
    auto& dst = (slotIdx == 1) ? morphSnapB : morphSnapA;
    for (size_t i = 0; i < kNumMorphParams; ++i)
    {
        const juce::String targetId (kMorphParamIds[i]);
        bool found = false;
        for (int c = 0; c < vt.getNumChildren(); ++c)
        {
            const auto child = vt.getChild (c);
            if (child.hasType ("PARAM") && child.getProperty ("id").toString() == targetId)
            {
                dst[i].store (static_cast<float> (child.getProperty ("value")), std::memory_order_relaxed);
                found = true;
                break;
            }
        }
        if (! found)
            dst[i].store (loadParam (morphParamPtrs[i]), std::memory_order_relaxed);
    }
}

void ShangriLabModernProcessor::syncActiveMorphSnapshotFromLive()
{
    captureLiveToMorphSlot (activeAbSlot);
    if (! abInitialized)
    {
        abSlots[0] = makeCleanAbCopy (apvts.copyState());
        abSlots[1] = makeCleanAbCopy (apvts.copyState());
        captureLiveToMorphSlot (1 - activeAbSlot);
        abInitialized = true;
    }
    else
    {
        abSlots[static_cast<size_t> (activeAbSlot)] = makeCleanAbCopy (apvts.copyState());
    }
}

void ShangriLabModernProcessor::updateMorphInterpolation (int numSamples, double hostBpm) noexcept
{
    const float targetMorph = std::clamp (loadParam (pMorphAmount), 0.0f, 1.0f);
    const int glideMode     = std::clamp (static_cast<int> (loadParam (pMorphGlide)), 0, 3);
    const double safeBpm    = std::clamp (hostBpm, 55.0, 220.0);

    if (glideMode == 0)
    {
        curMorphPos = targetMorph;
    }
    else
    {
        const double glideSec = (glideMode == 1) ? 0.30
                              : ((glideMode == 2) ? (240.0 / safeBpm) : (480.0 / safeBpm));
        const float maxStep = static_cast<float> (static_cast<double> (numSamples) / std::max (1.0, glideSec * currentSampleRate));
        const float diff = targetMorph - curMorphPos;
        if (std::abs (diff) <= maxStep)
            curMorphPos = targetMorph;
        else
            curMorphPos += (diff > 0.0f ? maxStep : -maxStep);
    }

    liveMorphPosAtomic.store (curMorphPos, std::memory_order_relaxed);

    const int curSlot = activeAbSlotAtomic.load (std::memory_order_relaxed);
    const bool ready  = morphSnapshotsReady.load (std::memory_order_acquire);

    if (! ready)
    {
        for (size_t i = 0; i < kNumMorphParams; ++i)
            effectiveMorphVals[i] = loadParam (morphParamPtrs[i]);
        return;
    }

    if (curMorphPos <= 0.0005f && curSlot == 0)
    {
        for (size_t i = 0; i < kNumMorphParams; ++i)
        {
            const float v = loadParam (morphParamPtrs[i]);
            effectiveMorphVals[i] = v;
            morphSnapA[i].store (v, std::memory_order_relaxed);
        }
    }
    else if (curMorphPos >= 0.9995f && curSlot == 1)
    {
        for (size_t i = 0; i < kNumMorphParams; ++i)
        {
            const float v = loadParam (morphParamPtrs[i]);
            effectiveMorphVals[i] = v;
            morphSnapB[i].store (v, std::memory_order_relaxed);
        }
    }
    else
    {
        const float t = curMorphPos;
        const float omt = 1.0f - t;
        for (size_t i = 0; i < kNumMorphParams; ++i)
        {
            const float a = morphSnapA[i].load (std::memory_order_relaxed);
            const float b = morphSnapB[i].load (std::memory_order_relaxed);
            effectiveMorphVals[i] = a * omt + b * t;
        }
    }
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
    translationVoicing.prepare (sampleRate);

    microMotionFX.prepare (sampleRate);
    consoleChain.prepare (sampleRate, samplesPerBlock);
    acousticEngine.prepare (sampleRate, samplesPerBlock);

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

    curMorphPos = std::clamp (loadParam (pMorphAmount), 0.0f, 1.0f);
    liveMorphPosAtomic.store (curMorphPos, std::memory_order_relaxed);
    updateMorphInterpolation (samplesPerBlock, 120.0);

    silentSamplesCount = 0;
    isSleeping = false;

    updateFiltersAndChain (true);
}

void ShangriLabModernProcessor::releaseResources()
{
    acousticEngine.reset();
    consoleChain.reset();
    microMotionFX.reset();
    monitorVoicing.reset();
    cabVoicing.reset();
    translationVoicing.reset();
    silentSamplesCount = 0;
    isSleeping = false;
}

bool ShangriLabModernProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    if (layouts.getMainOutputChannelSet() != juce::AudioChannelSet::stereo())
        return false;

    const auto inSet = layouts.getMainInputChannelSet();
    return inSet == juce::AudioChannelSet::stereo() || inSet == juce::AudioChannelSet::mono();
}

void ShangriLabModernProcessor::updateFiltersAndChain (bool force)
{
    const int srcIdx     = static_cast<int> (loadParam (pSource));
    const int monIdx     = static_cast<int> (loadParam (pMonitorType));
    const int transIdx   = static_cast<int> (loadParam (pTranslationModel));
    const int preampCirc = static_cast<int> (loadParam (pPreampCircuit));
    const float drvAmt   = getMorphed (M_GlueDrive);
    const bool mainSt    = loadParam (pMainStereo) >= 0.5f;
    const bool phaseSafe = loadParam (pPhaseAlign) >= 0.5f;

    const float mic1X = getMorphed (M_Mic1X);
    const float mic1Y = getMorphed (M_Mic1Y);
    const float offAxisAngle = std::atan2 (std::abs (mic1X), 0.25f + mic1Y);
    const float offAxisNorm  = std::clamp (offAxisAngle / (juce::MathConstants<float>::pi * 0.42f), 0.0f, 1.0f);

    if (force || preampCirc != lastPreampCircuit || std::abs (drvAmt - lastDrvAmt) > 0.002f)
    {
        consoleChain.updatePreamp (preampCirc, drvAmt);
        lastPreampCircuit = preampCirc;
    }

    const bool fullVoicingChanged = force || srcIdx != lastSrcIdx || monIdx != lastMonIdx
                                 || transIdx != lastTransModel || mainSt != lastMainStereo
                                 || phaseSafe != lastPhaseSafeVoicing
                                 || std::abs (drvAmt - lastDrvAmt) > 0.002f;
    if (fullVoicingChanged)
    {
        monitorVoicing.configure     (srcIdx == 3, monIdx, drvAmt, offAxisNorm, phaseSafe);
        cabVoicing.configure         (srcIdx, monIdx, drvAmt, offAxisNorm, mainSt);
        translationVoicing.configure (srcIdx == 9, transIdx, drvAmt, offAxisNorm, mainSt, phaseSafe);
        lastSrcIdx           = srcIdx;
        lastMonIdx           = monIdx;
        lastTransModel       = transIdx;
        lastDrvAmt           = drvAmt;
        lastOffAxis          = offAxisNorm;
        lastMainStereo       = mainSt;
        lastPhaseSafeVoicing = phaseSafe;
    }
    else if (std::abs (offAxisNorm - lastOffAxis) > 0.015f)
    {
        monitorVoicing.updateOffAxisOnly (offAxisNorm);
        cabVoicing.updateOffAxisOnly (offAxisNorm);
        translationVoicing.updateOffAxisOnly (offAxisNorm);
        lastOffAxis = offAxisNorm;
    }

    const int eqType      = static_cast<int> (loadParam (pEqType));
    const float hpf       = getMorphed (M_EqHpf);
    const int lowFreqIdx  = static_cast<int> (loadParam (pEqLowFreq));
    const float low       = getMorphed (M_EqLow);
    const int midFreqIdx  = static_cast<int> (loadParam (pEqMidFreq));
    const float mid       = getMorphed (M_EqMid);
    const int highFreqIdx = static_cast<int> (loadParam (pEqHighFreq));
    const float high      = getMorphed (M_EqHigh);
    const float air       = getMorphed (M_EqAir);
    const float weight    = getMorphed (M_EqWeight);

    if (force || eqType != lastEqType
        || lowFreqIdx != lastLowF || midFreqIdx != lastMidF || highFreqIdx != lastHighF
        || std::abs (hpf - lastHpf) > 0.05f || std::abs (low - lastLow) > 0.01f
        || std::abs (mid - lastMid) > 0.01f || std::abs (high - lastHigh) > 0.01f
        || std::abs (air - lastAir) > 0.005f || std::abs (weight - lastWeight) > 0.005f)
    {
        consoleChain.updateEq (eqType, hpf, lowFreqIdx, low, midFreqIdx, mid, highFreqIdx, high, air, weight);
        lastEqType = eqType;
        lastLowF = lowFreqIdx; lastMidF = midFreqIdx; lastHighF = highFreqIdx;
        lastHpf = hpf; lastLow = low; lastMid = mid; lastHigh = high;
        lastAir = air; lastWeight = weight;
    }

    static constexpr std::array<MorphParamId, 3> micHpfIds  { M_Mic2Hpf,  M_Mic3Hpf,  M_Mic4Hpf  };
    static constexpr std::array<MorphParamId, 3> micLowIds  { M_Mic2Low,  M_Mic3Low,  M_Mic4Low  };
    static constexpr std::array<MorphParamId, 3> micMidIds  { M_Mic2Mid,  M_Mic3Mid,  M_Mic4Mid  };
    static constexpr std::array<MorphParamId, 3> micHighIds { M_Mic2High, M_Mic3High, M_Mic4High };

    for (size_t m = 0; m < 3; ++m)
    {
        const bool  mOn    = loadParam (pMicEqOn[m]) >= 0.5f;
        const int   mType  = static_cast<int> (loadParam (pMicEqType[m]));
        const float mHpf   = getMorphed (micHpfIds[m]);
        const int   mLowF  = static_cast<int> (loadParam (pMicEqLowFreq[m]));
        const float mLow   = getMorphed (micLowIds[m]);
        const int   mMidF  = static_cast<int> (loadParam (pMicEqMidFreq[m]));
        const float mMid   = getMorphed (micMidIds[m]);
        const int   mHighF = static_cast<int> (loadParam (pMicEqHighFreq[m]));
        const float mHigh  = getMorphed (micHighIds[m]);
        auto& c = lastMicEq[m];

        if (force || mOn != c.on
            || (mOn && (mType != c.type || mLowF != c.lowF || mMidF != c.midF || mHighF != c.highF
                     || std::abs (mHpf - c.hpf) > 0.05f || std::abs (mLow - c.low) > 0.01f
                     || std::abs (mMid - c.mid) > 0.01f || std::abs (mHigh - c.high) > 0.01f)))
        {
            acousticEngine.updateMicEq (static_cast<int> (m) + 2, mOn, mType, mHpf, mLowF, mLow, mMidF, mMid, mHighF, mHigh);
            c.on = mOn; c.type = mType; c.lowF = mLowF; c.midF = mMidF; c.highF = mHighF;
            c.hpf = mHpf; c.low = mLow; c.mid = mMid; c.high = mHigh;
        }
    }

    const int compType  = static_cast<int> (loadParam (pCompType));
    const float thresh  = getMorphed (M_CompThresh);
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
    translationVoicing.processBuffer (buffer);
}

void ShangriLabModernProcessor::processRoomStage (juce::AudioBuffer<float>& buffer, int modeIdx, bool roomOn,
                                                  double hostBpm, double ppqPosition, bool isPlaying,
                                                  juce::AudioBuffer<float>* mainTapOut)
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
    cfg.monitorModel      = static_cast<int> (loadParam (pMonitorType));
    cfg.translationModel  = static_cast<int> (loadParam (pTranslationModel));
    cfg.roomIdx           = static_cast<int> (loadParam (pRoom));
    cfg.wallsLive         = static_cast<int> (loadParam (pWalls));
    cfg.phaseSafe         = loadParam (pPhaseAlign) >= 0.5f;
    cfg.phaseInvert       = loadParam (pPhaseInvert) >= 0.5f;
    cfg.mainStereo        = loadParam (pMainStereo) >= 0.5f;
    cfg.deMudOn           = loadParam (pRoomDeMud) >= 0.5f;
    cfg.mic2DimMode       = loadParam (pMic2DimMode) >= 0.5f;
    cfg.farMode           = std::clamp (static_cast<int> (std::round (loadParam (pFarShiftMode))), 0, 3);
    cfg.soloMask          = soloMask.load (std::memory_order_relaxed);
    cfg.pairSpread        = getMorphed (M_PairSpread);
    cfg.roomAttack        = getMorphed (M_RoomAttack);
    cfg.roomAirTail       = getMorphed (M_RoomAirTail);
    cfg.roomParallelPunch = parOn && (parRoute == 1);
    cfg.mainParallelPunch = parOn && (parRoute == 3);
    cfg.roomParallelAmt   = getMorphed (M_ParCompAmt);

    cfg.pulseStageOn      = (loadParam (pPulseOn) >= 0.5f) && (loadParam (pPulseStage) >= 0.5f);
    cfg.pulsePattern      = std::clamp (static_cast<int> (loadParam (pPulsePattern)), 0, 3);
    cfg.pulseDepth        = getMorphed (M_PulseDepth);
    cfg.hostBpm           = hostBpm;
    cfg.ppqPosition       = ppqPosition;
    cfg.isPlaying         = isPlaying;

    cfg.micX    = { getMorphed (M_Mic1X),    getMorphed (M_Mic2X),    getMorphed (M_Mic3X),    getMorphed (M_Mic4X) };
    cfg.micY    = { getMorphed (M_Mic1Y),    getMorphed (M_Mic2Y),    getMorphed (M_Mic3Y),    getMorphed (M_Mic4Y) };
    cfg.micGain = { getMorphed (M_Mic1Gain), getMorphed (M_Mic2Gain), getMorphed (M_Mic3Gain), getMorphed (M_Mic4Gain) };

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
    s.compMix        = getMorphed (M_CompMix);
    s.parallelOn     = parOn && (parRoute == 0);
    s.parallelAmount = getMorphed (M_ParCompAmt);
    s.preampCircuit  = static_cast<int> (loadParam (pPreampCircuit));
    s.glueDrive      = getMorphed (M_GlueDrive);

    consoleChain.processBlock (buffer, s);
}

void ShangriLabModernProcessor::processMicroMotion (juce::AudioBuffer<float>& buffer, bool wetSideOnly)
{
    const bool enabled = loadParam (pMotionOn) >= 0.5f;
    const int modeIdx  = static_cast<int> (loadParam (pMotionMode));
    const float rateHz = getMorphed (M_MotionRate);
    const float depth  = getMorphed (M_MotionDepth);

    if (! enabled || depth <= 0.001f)
    {
        microMotionFX.processBuffer (buffer, false, modeIdx, rateHz, depth, 1.0f);
        return;
    }

    const bool phaseSafe   = loadParam (pPhaseAlign) >= 0.5f;
    const int farMode      = static_cast<int> (std::round (loadParam (pFarShiftMode)));
    const bool shiftActive = (loadParam (pRoomOn) >= 0.5f)
                          && (farMode >= 1)
                          && (getMorphed (M_Mic3Gain) > 0.01f || getMorphed (M_Mic4Gain) > 0.01f);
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
                                                          double hostBpm, double ppqPosition, bool isPlaying,
                                                          float extraPreDelayMs)
{
    const bool enabled  = loadParam (pChamberOn) >= 0.5f;
    const bool syncOn   = loadParam (pDelaySync) >= 0.5f;
    const int chType    = static_cast<int> (loadParam (pChamberType));
    const float chMix   = getMorphed (M_ChMix);
    const float chDec   = getMorphed (M_ChDecay);
    const float chPre   = getMorphed (M_ChPre);
    const float chWid   = getMorphed (M_ChWidth);
    const bool parOn    = loadParam (pParCompOn) >= 0.5f;
    const int parRoute  = static_cast<int> (loadParam (pParCompRoute));
    const float parAmt  = getMorphed (M_ParCompAmt);

    const bool pulseOn  = loadParam (pPulseOn) >= 0.5f;
    const int pulsePat  = std::clamp (static_cast<int> (loadParam (pPulsePattern)), 0, 3);
    const float pulseD  = getMorphed (M_PulseDepth);

    acousticEngine.processDelayAndChamber (feedBuffer, outputBuffer, chamberScratch,
                                           enabled, chType, chMix, chDec, chPre, chWid,
                                           syncOn, hostBpm, extraPreDelayMs,
                                           parOn && (parRoute == 2), parAmt,
                                           pulseOn, pulsePat, pulseD, ppqPosition, isPlaying);
}

void ShangriLabModernProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    const int numSamples = buffer.getNumSamples();
    if (numSamples <= 0) return;

    const bool hqMode = loadParam (pHqMode) >= 0.5f;
    if (hqMode != lastHqMode)
    {
        lastHqMode = hqMode;
        setLatencySamples (hqMode ? consoleChain.getOversampledLatencySamples() : 0);
        isSleeping = false;
        silentSamplesCount = 0;
    }

    double hostBpm = 120.0;
    double ppqPos  = 0.0;
    bool isPlaying = false;
    if (auto* ph = getPlayHead())
    {
        if (auto pos = ph->getPosition())
        {
            if (auto bpmOpt = pos->getBpm())
                if (*bpmOpt > 20.0 && *bpmOpt < 300.0)
                    hostBpm = *bpmOpt;
            if (auto ppqOpt = pos->getPpqPosition())
                ppqPos = std::max (0.0, *ppqOpt);
            isPlaying = pos->getIsPlaying() || pos->getIsRecording();
        }
    }

    // Actualizar MORPH continuo antes del chequeo de Auto-Sleep para que la barra responda siempre
    updateMorphInterpolation (numSamples, hostBpm);

    // Smart Auto-Sleep detector (-100 dBFS = 1e-5)
    float maxInAbs = 0.0f;
    const int scanCh = std::min (2, buffer.getNumChannels());
    for (int ch = 0; ch < scanCh; ++ch)
    {
        const auto* rPtr = buffer.getReadPointer (ch);
        for (int i = 0; i < numSamples; ++i)
        {
            const float a = std::abs (rPtr[i]);
            if (a > maxInAbs) maxInAbs = a;
        }
    }

    if (maxInAbs > 1.0e-5f || needsFilterRefresh.load (std::memory_order_acquire))
    {
        isSleeping = false;
        silentSamplesCount = 0;
    }

    // Visor GROOVE / PULSE solo corre con transporte Play/Rec O senal viva (monitoreo/MIDI); en reposo -> 0% GPU!
    const bool pulseShouldRun = isPlaying || (maxInAbs > 1.0e-5f) || (! isSleeping);
    pulseActiveAtomic.store (pulseShouldRun, std::memory_order_relaxed);
    if (pulseShouldRun)
    {
        const double safeBpm = std::clamp (hostBpm, 55.0, 220.0);
        if (isPlaying)
            freePulsePhase = std::fmod (ppqPos, 4.0) * 0.25;
        else
            freePulsePhase = std::fmod (freePulsePhase + (safeBpm / (240.0 * currentSampleRate)) * static_cast<double> (numSamples), 1.0);
        pulseBarPhaseAtomic.store (static_cast<float> (freePulsePhase), std::memory_order_relaxed);
    }

    if (maxInAbs <= 1.0e-5f && isSleeping)
    {
        buffer.clear();
        outputVuDb.store (-60.0f, std::memory_order_relaxed);
        consoleChain.clearGr();
        return;
    }

    if (getTotalNumInputChannels() == 1 && buffer.getNumChannels() >= 2)
        buffer.copyFrom (1, 0, buffer, 0, 0, numSamples);

    const float targetInGain = AnalogDspFast::fastDbToGain (loadParam (pInputGain));
    smoothedInGain.setTargetValue (targetInGain);
    if (smoothedInGain.isSmoothing() || std::abs (targetInGain - 1.0f) > 1.0e-5f)
        smoothedInGain.applyGain (buffer, numSamples);

    const bool forceRefresh = needsFilterRefresh.exchange (false, std::memory_order_acq_rel);
    updateFiltersAndChain (forceRefresh);

    if (buffer.getNumChannels() >= 2)
    {
        const int modeIdx       = static_cast<int> (loadParam (pMode));
        const int order         = static_cast<int> (loadParam (pChainOrder));
        const bool roomOn       = loadParam (pRoomOn) >= 0.5f;
        const int motionRoute   = static_cast<int> (loadParam (pMotionRouting));
        const bool chamberActive = (loadParam (pChamberOn) >= 0.5f)
                                   && (getMorphed (M_ChMix) > 0.001f);

        if (chamberActive && (dryTapBuffer.getNumChannels() < 2 || dryTapBuffer.getNumSamples() < numSamples))
            dryTapBuffer.setSize (2, numSamples, false, false, true);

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

            processRoomStage (buffer, modeIdx, roomOn, hostBpm, ppqPos, isPlaying, useCloseMainTap ? &dryTapBuffer : nullptr);
            processDelayChamberStage (dryTapBuffer, buffer, hostBpm, ppqPos, isPlaying, 0.0f);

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

            processRoomStage (buffer, modeIdx, roomOn, hostBpm, ppqPos, isPlaying, nullptr);
            processConsoleStage (buffer, hqMode);

            if (chamberActive)
            {
                dryTapBuffer.copyFrom (0, 0, buffer, 0, 0, numSamples);
                dryTapBuffer.copyFrom (1, 0, buffer, 1, 0, numSamples);
            }

            processDelayChamberStage (dryTapBuffer, buffer, hostBpm, ppqPos, isPlaying, 0.0f);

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

            processRoomStage (buffer, modeIdx, roomOn, hostBpm, ppqPos, isPlaying, useCloseMainTap ? &dryTapBuffer : nullptr);
            processDelayChamberStage (dryTapBuffer, buffer, hostBpm, ppqPos, isPlaying, 0.0f);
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

    // Protector de salida transparente (-0.35 dBFS threshold -> -0.15 dBFS ceiling: cero coloracion en niveles normales!)
    constexpr float softThresh  = 0.9605f;
    constexpr float softCeiling = 0.9885f;
    constexpr float softHead    = softCeiling - softThresh;
    constexpr float invSoftHead = 1.0f / softHead;

    const int numCh = std::min (2, buffer.getNumChannels());
    float sumSqL = 0.0f;
    float sumSqR = 0.0f;
    float maxOutAbs = 0.0f;
    const bool doMonoCheck = monoCheckAtomic.load (std::memory_order_relaxed);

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
            }

            float xR = dataR[i];
            const float axR = std::abs (xR);
            if (axR > softThresh)
            {
                const float sh = softThresh + softHead * AnalogDspFast::fastTanh ((axR - softThresh) * invSoftHead);
                xR = (xR >= 0.0f) ? sh : -sh;
            }

            if (doMonoCheck)
            {
                const float mono = 0.5f * (xL + xR);
                xL = mono;
                xR = mono;
            }

            dataL[i] = xL;
            dataR[i] = xR;

            const float oL = std::abs (xL);
            const float oR = std::abs (xR);
            if (oL > maxOutAbs) maxOutAbs = oL;
            if (oR > maxOutAbs) maxOutAbs = oR;
            sumSqL += xL * xL;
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
            if (axL > maxOutAbs) maxOutAbs = axL;
            sumSqL += xL * xL;
        }
    }

    const float invN = 1.0f / static_cast<float> (numSamples);
    const float rms = 0.5f * (std::sqrt (sumSqL * invN) + std::sqrt (sumSqR * invN));
    outputVuDb.store (AnalogDspFast::fastGainToDb (rms + 1e-6f), std::memory_order_relaxed);

    if (maxInAbs <= 1.0e-5f && maxOutAbs <= 1.5e-5f)
    {
        silentSamplesCount += numSamples;
        if (silentSamplesCount >= static_cast<int> (currentSampleRate * 1.2))
            isSleeping = true;
    }
    else
    {
        silentSamplesCount = 0;
    }
}

juce::AudioProcessorEditor* ShangriLabModernProcessor::createEditor()
{
    return new ShangriLabModernEditor (*this);
}

void ShangriLabModernProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    auto state = makeCleanAbCopy (apvts.copyState());
    if (abInitialized)
    {
        abSlots[static_cast<size_t> (activeAbSlot)] = makeCleanAbCopy (apvts.copyState());
        juce::ValueTree wrapA ("MorphSlotA");
        wrapA.addChild (makeCleanAbCopy (abSlots[0]), 0, nullptr);
        juce::ValueTree wrapB ("MorphSlotB");
        wrapB.addChild (makeCleanAbCopy (abSlots[1]), 0, nullptr);
        state.addChild (wrapA, -1, nullptr);
        state.addChild (wrapB, -1, nullptr);
        state.setProperty ("activeAbSlot", activeAbSlot, nullptr);
    }
    std::unique_ptr<juce::XmlElement> xml (state.createXml());
    copyXmlToBinary (*xml, destData);
}

void ShangriLabModernProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    std::unique_ptr<juce::XmlElement> xmlState (getXmlFromBinary (data, sizeInBytes));
    if (xmlState && xmlState->hasTagName (apvts.state.getType()))
    {
        auto loadedTree = juce::ValueTree::fromXml (*xmlState);

        juce::ValueTree savedSlotA, savedSlotB;
        for (int i = loadedTree.getNumChildren() - 1; i >= 0; --i)
        {
            auto child = loadedTree.getChild (i);
            if (child.hasType ("MorphSlotA") && child.getNumChildren() > 0)
            {
                savedSlotA = child.getChild (0).createCopy();
                loadedTree.removeChild (i, nullptr);
            }
            else if (child.hasType ("MorphSlotB") && child.getNumChildren() > 0)
            {
                savedSlotB = child.getChild (0).createCopy();
                loadedTree.removeChild (i, nullptr);
            }
        }

        const int savedAb = std::clamp (static_cast<int> (loadedTree.getProperty ("activeAbSlot", 0)), 0, 1);
        apvts.replaceState (loadedTree);

        if (savedSlotA.isValid() && savedSlotB.isValid())
        {
            abSlots[0] = makeCleanAbCopy (savedSlotA);
            abSlots[1] = makeCleanAbCopy (savedSlotB);
            activeAbSlot = savedAb;
            activeAbSlotAtomic.store (activeAbSlot, std::memory_order_relaxed);
            captureValueTreeToMorphSlot (abSlots[0], 0);
            captureValueTreeToMorphSlot (abSlots[1], 1);
            abInitialized = true;
        }
        else
        {
            activeAbSlot = 0;
            activeAbSlotAtomic.store (0, std::memory_order_relaxed);
            abSlots[0] = makeCleanAbCopy (apvts.copyState());
            abSlots[1] = makeCleanAbCopy (apvts.copyState());
            captureLiveToMorphSlot (0);
            captureLiveToMorphSlot (1);
            abInitialized = true;
        }
        morphSnapshotsReady.store (true, std::memory_order_release);

        const juce::String irPath = apvts.state.getProperty ("customIRPath").toString();
        if (irPath.isNotEmpty())
        {
            const juce::File irFile (irPath);
            if (irFile.existsAsFile())
                acousticEngine.loadCustomIR (irFile);
        }

        monoCheckAtomic.store (static_cast<bool> (apvts.state.getProperty ("monoCheck", false)), std::memory_order_relaxed);
        undoManager.clearUndoHistory();

        curMorphPos = std::clamp (loadParam (pMorphAmount), 0.0f, 1.0f);
        liveMorphPosAtomic.store (curMorphPos, std::memory_order_relaxed);
        silentSamplesCount = 0;
        isSleeping = false;
        stateRevision.fetch_add (1, std::memory_order_relaxed);
        needsFilterRefresh.store (true, std::memory_order_release);
    }
}

void ShangriLabModernProcessor::performUndo()
{
    if (undoManager.undo())
    {
        captureLiveToMorphSlot (activeAbSlot);
        silentSamplesCount = 0;
        isSleeping = false;
        stateRevision.fetch_add (1, std::memory_order_relaxed);
        needsFilterRefresh.store (true, std::memory_order_release);
    }
}

void ShangriLabModernProcessor::performRedo()
{
    if (undoManager.redo())
    {
        captureLiveToMorphSlot (activeAbSlot);
        silentSamplesCount = 0;
        isSleeping = false;
        stateRevision.fetch_add (1, std::memory_order_relaxed);
        needsFilterRefresh.store (true, std::memory_order_release);
    }
}

void ShangriLabModernProcessor::selectAbSlot (int slotIdx)
{
    const int target = (slotIdx == 1) ? 1 : 0;
    if (! abInitialized)
    {
        abSlots[0] = makeCleanAbCopy (apvts.copyState());
        abSlots[1] = makeCleanAbCopy (apvts.copyState());
        captureLiveToMorphSlot (0);
        captureLiveToMorphSlot (1);
        abInitialized = true;
    }

    const float targetMorphVal = (target == 1) ? 1.0f : 0.0f;

    if (target == activeAbSlot)
    {
        if (auto* pm = apvts.getParameter ("morphAmount"))
        {
            pm->beginChangeGesture();
            pm->setValueNotifyingHost (targetMorphVal);
            pm->endChangeGesture();
        }
        return;
    }

    const auto curScale = apvts.state.getProperty ("uiScale", 1.0);
    const auto curMono  = apvts.state.getProperty ("monoCheck", false);
    const auto curLock  = apvts.state.getProperty ("ioLock", false);
    const float curGlidePlain = loadParam (pMorphGlide);

    // Guardar estado actual del slot saliente (y congelar su snapshot de morph!)
    abSlots[static_cast<size_t> (activeAbSlot)] = makeCleanAbCopy (apvts.copyState());
    captureLiveToMorphSlot (activeAbSlot);

    activeAbSlot = target;
    activeAbSlotAtomic.store (activeAbSlot, std::memory_order_relaxed);

    auto nextState = makeCleanAbCopy (abSlots[static_cast<size_t> (activeAbSlot)]);
    if (nextState.isValid())
    {
        captureValueTreeToMorphSlot (nextState, activeAbSlot);
        nextState.setProperty ("uiScale",   curScale, nullptr);
        nextState.setProperty ("monoCheck", curMono,  nullptr);
        nextState.setProperty ("ioLock",    curLock,  nullptr);
        apvts.replaceState (nextState);

        // Mantener el modo Glide y fijar morphAmount al slot destino (el audio hace Glide suave!)
        if (auto* pg = apvts.getParameter ("morphGlide"))
            pg->setValueNotifyingHost (pg->convertTo0to1 (curGlidePlain));
        if (auto* pm = apvts.getParameter ("morphAmount"))
            pm->setValueNotifyingHost (targetMorphVal);

        silentSamplesCount = 0;
        isSleeping = false;
        stateRevision.fetch_add (1, std::memory_order_relaxed);
        needsFilterRefresh.store (true, std::memory_order_release);
    }
}

void ShangriLabModernProcessor::copyActiveAbToOther()
{
    if (! abInitialized)
    {
        abSlots[0] = makeCleanAbCopy (apvts.copyState());
        abSlots[1] = makeCleanAbCopy (apvts.copyState());
        captureLiveToMorphSlot (0);
        captureLiveToMorphSlot (1);
        abInitialized = true;
        return;
    }
    const int other = 1 - activeAbSlot;
    abSlots[static_cast<size_t> (activeAbSlot)] = makeCleanAbCopy (apvts.copyState());
    abSlots[static_cast<size_t> (other)]        = makeCleanAbCopy (apvts.copyState());
    captureLiveToMorphSlot (activeAbSlot);
    captureLiveToMorphSlot (other);
}

juce::File ShangriLabModernProcessor::getPresetsRootFolder()
{
#if JUCE_MAC
    auto root = juce::File::getSpecialLocation (juce::File::userHomeDirectory)
                    .getChildFile ("Library/Audio/Presets/Ben Bocaz Audio/Shangri-Lab Moderna");
#else
    auto root = juce::File::getSpecialLocation (juce::File::userDocumentsDirectory)
                    .getChildFile ("Ben Bocaz Audio/Shangri-Lab Moderna/Presets");
#endif
    return root;
}

bool ShangriLabModernProcessor::savePresetToFile (const juce::File& file)
{
    auto state = makeCleanAbCopy (apvts.copyState());
    state.removeProperty ("uiScale", nullptr);
    state.removeProperty ("monoCheck", nullptr);
    state.removeProperty ("ioLock", nullptr);
    state.removeProperty ("currentPreset", nullptr);
    state.removeProperty ("currentPresetPath", nullptr);
    state.setProperty ("pluginName", "Shangri-Lab Moderna", nullptr);
    state.setProperty ("presetFormatVersion", 2, nullptr);

    if (auto xml = state.createXml())
    {
        file.getParentDirectory().createDirectory();
        return xml->writeTo (file);
    }
    return false;
}

bool ShangriLabModernProcessor::loadPresetFromFile (const juce::File& file, bool keepIoGains)
{
    if (! file.existsAsFile()) return false;
    auto xml = juce::XmlDocument::parse (file);
    if (! xml || ! xml->hasTagName (apvts.state.getType()))
        return false;

    const float savedIn  = loadParam (pInputGain);
    const float savedOut = loadParam (pOutputGain);
    const auto  curScale = apvts.state.getProperty ("uiScale", 1.0);
    const auto  curMono  = apvts.state.getProperty ("monoCheck", false);
    const auto  curLock  = apvts.state.getProperty ("ioLock", false);
    const auto  curSnap  = apvts.state.getProperty ("snapCenter", true);

    auto nextState = makeCleanAbCopy (juce::ValueTree::fromXml (*xml));
    nextState.setProperty ("uiScale",   curScale, nullptr);
    nextState.setProperty ("monoCheck", curMono,  nullptr);
    nextState.setProperty ("ioLock",    curLock,  nullptr);
    if (! nextState.hasProperty ("snapCenter"))
        nextState.setProperty ("snapCenter", curSnap, nullptr);
    nextState.setProperty ("currentPresetPath", file.getFullPathName(), nullptr);

    undoManager.beginNewTransaction ("Load Preset");
    apvts.replaceState (nextState);

    if (keepIoGains)
    {
        if (auto* pIn = apvts.getParameter ("inputGain"))
            pIn->setValueNotifyingHost (pIn->convertTo0to1 (savedIn));
        if (auto* pOut = apvts.getParameter ("outputGain"))
            pOut->setValueNotifyingHost (pOut->convertTo0to1 (savedOut));
    }

    syncActiveMorphSnapshotFromLive();

    const juce::String irPath = apvts.state.getProperty ("customIRPath").toString();
    if (irPath.isNotEmpty())
    {
        const juce::File irFile (irPath);
        if (irFile.existsAsFile())
            acousticEngine.loadCustomIR (irFile);
    }

    silentSamplesCount = 0;
    isSleeping = false;
    stateRevision.fetch_add (1, std::memory_order_relaxed);
    needsFilterRefresh.store (true, std::memory_order_release);
    return true;
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new ShangriLabModernProcessor();
}
