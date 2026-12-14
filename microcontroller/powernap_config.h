#pragma once

constexpr int kImageSize = 96;
constexpr int kImageChannels = 3;
constexpr int kSampleRate = 16000;
constexpr int kFrameLength = 480;
constexpr int kFrameStep = 320;
constexpr int kFftLength = 512;
constexpr int kNumMelBands = 40;
constexpr int kNumFrames = 49;
constexpr float kMelFminHz = 20.0f;
constexpr float kMelFmaxHz = 7600.0f;
constexpr float kImageInputScale = 1.00000000f;
constexpr int kImageInputZeroPoint = -128;
constexpr float kAudioInputScale = 0.07468159f;
constexpr int kAudioInputZeroPoint = 57;
constexpr int kPersonIndex = 1;
constexpr int kNumKeywordLabels = 4;
const char* const kKeywordLabels[] = {"_silence_", "_unknown_", "off", "on"};
