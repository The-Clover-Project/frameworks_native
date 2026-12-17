/*
 * Copyright 2025 The Android Open Source Project
 * Copyright 2025-2026 AxionOS
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#define ATRACE_TAG ATRACE_TAG_GRAPHICS

#include "GlassBlurFilter.h"
#include <SkAlphaType.h>
#include <SkBlendMode.h>
#include <SkCanvas.h>
#include <SkData.h>
#include <SkM44.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRuntimeEffect.h>
#include <SkShader.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <SkTileMode.h>
#include <SkSamplingOptions.h>
#include <android-base/properties.h>
#include <include/gpu/GpuTypes.h>
#include <include/gpu/ganesh/SkSurfaceGanesh.h>
#include <log/log.h>
#include <utils/Trace.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>

#include "RuntimeEffectManager.h"

namespace android {
namespace renderengine {
namespace skia {
namespace {

constexpr const char* kGlassInputScaleProperty = "persist.sys.sf.gb_scale";
constexpr const char* kGlassSaturationProperty = "debug.renderengine.blur_saturation";
constexpr float kDefaultSaturation = 1.2f;
constexpr float kMaxSaturation = 2.0f;
constexpr auto kSaturationReadInterval = std::chrono::seconds(1);
// The saturation boost ramps in over this radius so it doesn't pop in when a blur starts.
constexpr float kSaturationRampRadius = 32.0f;
// Upsample the blur back to the level where it is at least this many texels wide, so the final
// bilinear stretch to the screen can't show texel-sized blocks.
constexpr float kUpsampleTargetSigma = 4.0f;
// Variance per axis, in destination texels, that one 2x upsample pass adds: the bilinear 2x
// stretch (2/3) plus the half-res filter's diagonal taps (1/8).
constexpr float kUpsamplePassVariance = 0.79f;

constexpr float kLevelSigma = 1.5f;
constexpr float kMinPassSigma = 0.2f;
constexpr int kGaussianPairs = 6;
constexpr float kLevelBaseSigma[] = {0.4146f, 1.1924f, 2.5341f, 5.1402f, 10.3161f};

float readGlassInputScale() {
    const std::string value = base::GetProperty(kGlassInputScaleProperty, "");
    if (!value.empty()) {
        char* end = nullptr;
        const float scale = std::strtof(value.c_str(), &end);
        if (end != value.c_str() && std::isfinite(scale)) {
            return std::clamp(scale, 0.05f, 0.25f);
        }
    }
    return 0.25f;
}

float readSaturation() {
    const std::string value = base::GetProperty(kGlassSaturationProperty, "");
    if (!value.empty()) {
        char* end = nullptr;
        const float saturation = std::strtof(value.c_str(), &end);
        if (end != value.c_str() && std::isfinite(saturation)) {
            return std::clamp(saturation, 0.0f, kMaxSaturation);
        }
    }
    return kDefaultSaturation;
}

}

const SkString kEffectSource_GlassBlurFilter_GaussianEffect(
        "uniform shader child;\n"
        "uniform float2 in_dir;\n"
        "uniform float4 in_offsetsA;\n"
        "uniform float2 in_offsetsB;\n"
        "uniform float4 in_weightsA;\n"
        "uniform float2 in_weightsB;\n"
        "uniform float in_center;\n"
        "uniform float in_saturation;\n"
        "half4 main(float2 xy) {\n"
        "    half3 c = child." "ev" "al(xy).rgb * half(in_center);\n"
        "    float2 d = in_dir * in_offsetsA.x;\n"
        "    c += (child." "ev" "al(xy + d).rgb + child." "ev" "al(xy - d).rgb) * half(in_weightsA.x);\n"
        "    d = in_dir * in_offsetsA.y;\n"
        "    c += (child." "ev" "al(xy + d).rgb + child." "ev" "al(xy - d).rgb) * half(in_weightsA.y);\n"
        "    d = in_dir * in_offsetsA.z;\n"
        "    c += (child." "ev" "al(xy + d).rgb + child." "ev" "al(xy - d).rgb) * half(in_weightsA.z);\n"
        "    d = in_dir * in_offsetsA.w;\n"
        "    c += (child." "ev" "al(xy + d).rgb + child." "ev" "al(xy - d).rgb) * half(in_weightsA.w);\n"
        "    if (in_weightsB.x > 0.0) {\n"
        "        d = in_dir * in_offsetsB.x;\n"
        "        c += (child." "ev" "al(xy + d).rgb + child." "ev" "al(xy - d).rgb) * half(in_weightsB.x);\n"
        "        if (in_weightsB.y > 0.0) {\n"
        "            d = in_dir * in_offsetsB.y;\n"
        "            c += (child." "ev" "al(xy + d).rgb + child." "ev" "al(xy - d).rgb) * half(in_weightsB.y);\n"
        "        }\n"
        "    }\n"
        "    if (in_saturation != 1.0) {\n"
        "        half l = dot(c, half3(0.2126, 0.7152, 0.0722));\n"
        "        c = mix(half3(l), c, half(in_saturation));\n"
        "    }\n"
        "    return half4(c, half(1.0));\n"
        "}");

const SkString kEffectSource_GlassBlurFilter_UpSampleEffect(
        "uniform shader child;\n"
        "uniform float4 in_offsets;\n"
        "half4 main(float2 xy) {\n"
        "    float2 d0 = in_offsets.xy;\n"
        "    float2 d1 = in_offsets.zw;\n"
        "    half3 c = child." "ev" "al(xy).rgb * half(4.0);\n"
        "    c += child." "ev" "al(xy + d0).rgb;\n"
        "    c += child." "ev" "al(xy - d0).rgb;\n"
        "    c += child." "ev" "al(xy + d1).rgb;\n"
        "    c += child." "ev" "al(xy - d1).rgb;\n"
        "    return half4(c * half(0.125), half(1.0));\n"
        "}");

const SkString kEffectSource_GlassBlurFilter_FinalUpSampleEffect(
        "uniform shader child;\n"
        "uniform float4 in_offsets;\n"
        "half4 main(float2 xy) {\n"
        "    float2 d0 = in_offsets.xy;\n"
        "    float2 d1 = in_offsets.zw;\n"
        "    half3 c = child." "ev" "al(xy).rgb * half(4.0);\n"
        "    c += child." "ev" "al(xy + d0).rgb;\n"
        "    c += child." "ev" "al(xy - d0).rgb;\n"
        "    c += child." "ev" "al(xy + d1).rgb;\n"
        "    c += child." "ev" "al(xy - d1).rgb;\n"
        "    return half4(c * half(0.125), half(1.0));\n"
        "}");

const SkString kEffectSource_KawaseBlurEffect(
        "uniform shader child;"
        "uniform float in_blurOffset;"

        "half4 main(float2 xy) {"
        "half4 c = child.eval(xy);"
        "c += child.eval(xy + float2(+in_blurOffset, +in_blurOffset));"
        "c += child.eval(xy + float2(+in_blurOffset, -in_blurOffset));"
        "c += child.eval(xy + float2(-in_blurOffset, -in_blurOffset));"
        "c += child.eval(xy + float2(-in_blurOffset, +in_blurOffset));"
        "return half4(c.rgb * 0.2, 1.0);"
        "}");

const SkString kEffectSource_KawaseBlurDualFilterV2_QuarterResDownSampleBlurEffect(R"(
    uniform shader child;

    const float2 STEP_0 = float2( 0.25, 0.25);
    const float2 STEP_1 = float2( 0.25, -0.25);
    const float2 STEP_2 = float2(-0.25, -0.25);
    const float2 STEP_3 = float2(-0.25, 0.25);

    half4 main(float2 xy) {
        half3 c = child.eval(xy + STEP_0).rgb;
        c += child.eval(xy + STEP_1).rgb;
        c += child.eval(xy + STEP_2).rgb;
        c += child.eval(xy + STEP_3).rgb;

        return half4(c * 0.25, 1.0);
    }
)");

const SkString kEffectSource_KawaseBlurDualFilterV2_HalfResDownSampleBlurEffect(R"(
    uniform shader child;

    const float2 STEP_0 = float2( 0.5, 0.5);
    const float2 STEP_1 = float2( 0.5, -0.5);
    const float2 STEP_2 = float2(-0.5, -0.5);
    const float2 STEP_3 = float2(-0.5, 0.5);

    half4 main(float2 xy) {
        half3 c = child.eval(xy).rgb * 4.0;
        c += child.eval(xy + STEP_0).rgb;
        c += child.eval(xy + STEP_1).rgb;
        c += child.eval(xy + STEP_2).rgb;
        c += child.eval(xy + STEP_3).rgb;

        return half4(c * 0.125, 1.0);
    }
)");

const SkString kEffectSource_KawaseBlurDualFilterV2_UpSampleBlurEffect(R"(
    uniform shader child;
    uniform float in_blurOffset;
    uniform float in_crossFade;
    uniform float in_weightedCrossFade;

    const float2 STEP_0 = float2( 1.0, 0.0);
    const float2 STEP_1 = float2( 0.623489802,  0.781831482);
    const float2 STEP_2 = float2(-0.222520934,  0.974927912);
    const float2 STEP_3 = float2(-0.900968868,  0.433883739);
    const float2 STEP_4 = float2( 0.900968868, -0.433883739);
    const float2 STEP_5 = float2(-0.222520934, -0.974927912);
    const float2 STEP_6 = float2(-0.623489802, -0.781831482);

    half4 main(float2 xy) {
        half3 c = child.eval(xy).rgb;

        c += child.eval(xy + STEP_0 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_1 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_2 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_3 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_4 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_5 * in_blurOffset).rgb;
        c += child.eval(xy + STEP_6 * in_blurOffset).rgb;

        return half4(c * in_weightedCrossFade, in_crossFade);
    }
)");

GlassBlurFilter::GlassBlurFilter(RuntimeEffectManager& effectManager)
      : BlurFilter(effectManager, 0.0f, BlurFilter::kInputScale) {
    mQuarterResDownSampleBlurEffect =
            effectManager.mKnownEffects[kKawaseBlurDualFilterV2_QuarterResDownSampleBlurEffect];
    mHalfResDownSampleBlurEffect =
            effectManager.mKnownEffects[kKawaseBlurDualFilterV2_HalfResDownSampleBlurEffect];
    mGaussianEffect = effectManager.mKnownEffects[kGlassBlurFilter_GaussianEffect];
    mInputScale = readGlassInputScale();
}

uint32_t GlassBlurFilter::effectiveRadius(uint32_t radius) const {
    return radius;
}

sk_sp<SkSurface> GlassBlurFilter::obtainSurface(SkiaGpuContext* context, const SkImageInfo& info,
                                                int index) const {
    if (index < 0 || index >= kPoolCount || !context) {
        return nullptr;
    }

    auto& pool = mPools[index];
    size_t& count = mCounts[index];

    const uint64_t minAvailableFrame = mFrameCounter >= 2 ? mFrameCounter - 2 : 0;
    SurfaceSlot* candidate = nullptr;
    int staleSlotIndex = -1;
    for (size_t i = 0; i < count; ++i) {
        auto& slot = pool[i];
        if (!slot.surface || slot.context != context) continue;
        if (slot.info != info) {
            if (staleSlotIndex < 0 && slot.lastUsedFrame < minAvailableFrame) staleSlotIndex = i;
            continue;
        }
        if (slot.lastUsedFrame < minAvailableFrame) {
            slot.lastUsedFrame = mFrameCounter;
            return slot.surface;
        }
        if (!candidate) candidate = &slot;
    }
    if (candidate && count >= kPoolCapacity) {
        candidate->lastUsedFrame = mFrameCounter;
        return candidate->surface;
    }

    ATRACE_NAME("GlassBlurSurfaceCreate");
    sk_sp<SkSurface> surface = context->createRenderTarget(info);
    if (!surface) {
        return nullptr;
    }

    if (staleSlotIndex >= 0) {
        pool[staleSlotIndex] = {info, context, surface, mFrameCounter};
    } else if (count < kPoolCapacity) {
        pool[count] = {info, context, surface, mFrameCounter};
        ++count;
    } else {
        size_t lruIndex = 0;
        uint64_t oldest = pool[0].lastUsedFrame;
        for (size_t i = 1; i < count; ++i) {
            if (pool[i].lastUsedFrame < oldest) {
                oldest = pool[i].lastUsedFrame;
                lruIndex = i;
            }
        }
        pool[lruIndex] = {info, context, surface, mFrameCounter};
    }
    return surface;
}

static const SkSamplingOptions kLinearSampling(SkFilterMode::kLinear, SkMipmapMode::kNone);
static const SkMatrix kDownscaleMatrix = SkMatrix::Scale(0.5f, 0.5f);
static const SkMatrix kUpscaleMatrix = SkMatrix::Scale(2.0f, 2.0f);

void GlassBlurFilter::blurInto(const sk_sp<SkSurface>& drawSurface,
                                sk_sp<SkShader> input,
                                const sk_sp<const SkData>& uniforms,
                                const sk_sp<SkRuntimeEffect>& blurEffect) const {
    sk_sp<SkShader> children[1] = {std::move(input)};
    sk_sp<SkShader> shader = blurEffect->makeShader(uniforms, children, 1);
    if (!shader) {
        return;
    }
    SkPaint paint;
    paint.setShader(std::move(shader));
    paint.setBlendMode(SkBlendMode::kSrc);
    SkCanvas* canvas = drawSurface->getCanvas();
    canvas->discard();
    canvas->drawPaint(paint);
}

float GlassBlurFilter::saturation() const {
    const auto now = std::chrono::steady_clock::now();
    if (now >= mNextSaturationRead) {
        mSaturation = readSaturation();
        mNextSaturationRead = now + kSaturationReadInterval;
    }
    return mSaturation;
}

sk_sp<const SkData> GlassBlurFilter::gaussianUniforms(float sigma, float dirX, float dirY,
                                                      float saturation) const {
    for (const auto& entry : mGaussianCache) {
        if (entry.uniforms && entry.sigma == sigma && entry.dirX == dirX && entry.dirY == dirY &&
            entry.saturation == saturation) {
            return entry.uniforms;
        }
    }
    const int reach =
            std::clamp(static_cast<int>(std::ceil(3.0f * sigma)), 1, 2 * kGaussianPairs);
    float taps[2 * kGaussianPairs + 1] = {};
    float total = 0.0f;
    for (int i = 0; i <= reach; i++) {
        taps[i] = std::exp(-0.5f * static_cast<float>(i * i) / (sigma * sigma));
        total += i == 0 ? taps[i] : 2.0f * taps[i];
    }
    float offsets[kGaussianPairs] = {};
    float weights[kGaussianPairs] = {};
    for (int k = 0; k < kGaussianPairs; k++) {
        const int first = 2 * k + 1;
        const float sum = taps[first] + taps[first + 1];
        if (sum > 0.0f) {
            offsets[k] = (first * taps[first] + (first + 1) * taps[first + 1]) / sum;
            weights[k] = sum / total;
        }
    }
    SkRuntimeShaderBuilder builder(mGaussianEffect);
    builder.uniform("in_dir") = SkV2{dirX, dirY};
    builder.uniform("in_offsetsA") = SkV4{offsets[0], offsets[1], offsets[2], offsets[3]};
    builder.uniform("in_offsetsB") = SkV2{offsets[4], offsets[5]};
    builder.uniform("in_weightsA") = SkV4{weights[0], weights[1], weights[2], weights[3]};
    builder.uniform("in_weightsB") = SkV2{weights[4], weights[5]};
    builder.uniform("in_center") = taps[0] / total;
    builder.uniform("in_saturation") = saturation;
    sk_sp<const SkData> uniforms = builder.uniforms();
    const size_t slot = dirX != 0.0f ? 0 : 1;
    mGaussianCache[slot] = {sigma, dirX, dirY, saturation, uniforms};
    return uniforms;
}

sk_sp<SkImage> GlassBlurFilter::generateTemporaryImage(SkiaGpuContext* context,
                                                        const DisplaySettings& /*display*/,
                                                        const uint32_t radius,
                                                        const sk_sp<SkImage> blurInput,
                                                        const SkRect& blurRect) const {
    return generate(context, radius, blurInput, blurRect);
}

sk_sp<SkImage> GlassBlurFilter::generate(SkiaGpuContext* context, const uint32_t blurRadius,
                                          const sk_sp<SkImage> input,
                                          const SkRect& blurRect) const {
    if (!context || !input) {
        return nullptr;
    }
    const uint32_t effRadius = effectiveRadius(blurRadius);
    if (effRadius == 0 || blurRect.isEmpty()) {
        return input;
    }
    ++mFrameCounter;
    const float scale = mInputScale;

    SkIRect targetBlurRect;
    blurRect.roundOut(&targetBlurRect);

    const int rawW0 = std::max(1, static_cast<int>(std::round((targetBlurRect.width() + 4) * scale)));
    const int rawH0 = std::max(1, static_cast<int>(std::round((targetBlurRect.height() + 4) * scale)));
    const int w0 = std::max(32, (rawW0 + 31) & ~31);
    const int h0 = std::max(32, (rawH0 + 31) & ~31);

    int maxLevel = kMaxSurfaces - 1;
    while (maxLevel > 0 && ((w0 >> maxLevel) < 16 || (h0 >> maxLevel) < 16)) {
        --maxLevel;
    }

    const float sigma = effRadius * kRadiusToSigma;
    const float sigmaX = sigma * w0 / blurRect.width();
    const float sigmaY = sigma * h0 / blurRect.height();
    const float sigmaMin = std::min(sigmaX, sigmaY);
    const int level = sigmaMin < 2.0f * kLevelSigma
            ? 0
            : std::min(maxLevel, static_cast<int>(std::floor(std::log2(sigmaMin / kLevelSigma))));
    const float base = kLevelBaseSigma[level];
    const float levelScale = 1.0f / static_cast<float>(1 << level);
    // Stop the upsample passes at the level where the blur is kUpsampleTargetSigma texels wide;
    // from there the final stretch to the screen is already smooth.
    const int upsampleLevel = sigmaMin < 2.0f * kUpsampleTargetSigma
            ? 0
            : std::min(level,
                       static_cast<int>(std::floor(std::log2(sigmaMin / kUpsampleTargetSigma))));
    // The upsample passes blur a little too: take that out of the Gaussian (level-0 texels).
    float upsampleVariance = 0.0f;
    for (int i = upsampleLevel; i < level; i++) {
        upsampleVariance += kUpsamplePassVariance * static_cast<float>(1 << (2 * i));
    }
    const float passSigmas[2] = {
            std::sqrt(std::max(0.0f, sigmaX * sigmaX - base * base - upsampleVariance)) *
                    levelScale,
            std::sqrt(std::max(0.0f, sigmaY * sigmaY - base * base - upsampleVariance)) *
                    levelScale,
    };

    auto makeSurface = [&](int poolIndex, int surfaceLevel) -> sk_sp<SkSurface> {
        const int newW = w0 >> surfaceLevel;
        const int newH = h0 >> surfaceLevel;
        // 10 bits per channel in the bytes of 8888. With 8-bit targets every pass rounds the blur
        // to whole steps, and the final stretch turns those into visible bands.
        const SkImageInfo info = input->imageInfo()
                                         .makeWH(newW, newH)
                                         .makeAlphaType(kOpaque_SkAlphaType)
                                         .makeColorType(mIntermediateColorType);
        sk_sp<SkSurface> surface = obtainSurface(context, info, poolIndex);
        if (!surface && mIntermediateColorType != kRGBA_8888_SkColorType) {
            surface = obtainSurface(context, info.makeColorType(kRGBA_8888_SkColorType),
                                    poolIndex);
            if (surface) {
                ALOGW("GlassBlurFilter: no 1010102 render targets, using 8888");
                mIntermediateColorType = kRGBA_8888_SkColorType;
            }
        }
        return surface;
    };

    std::array<sk_sp<SkSurface>, kMaxSurfaces> surfaces = {};
    for (int i = 0; i <= level; i++) {
        surfaces[i] = makeSurface(i, i);
        if (!surfaces[i]) {
            return input;
        }
    }

    SkMatrix inputMatrix = SkMatrix::Translate(-blurRect.fLeft, -blurRect.fTop);
    inputMatrix.postScale(w0 / blurRect.width(), h0 / blurRect.height());
    blurInto(surfaces[0],
             input->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, kLinearSampling,
                               inputMatrix),
             nullptr, mQuarterResDownSampleBlurEffect);

    for (int i = 0; i < level; i++) {
        sk_sp<SkImage> tempImg = surfaces[i]->makeTemporaryImage();
        if (!tempImg) {
            return input;
        }
        blurInto(surfaces[i + 1],
                 tempImg->makeShader(SkTileMode::kClamp, SkTileMode::kClamp,
                                     kLinearSampling, kDownscaleMatrix),
                 nullptr, mHalfResDownSampleBlurEffect);
    }

    // Saturation is linear, so it rides on the last Gaussian pass at the smallest size.
    const int lastAxis = passSigmas[1] >= kMinPassSigma ? 1
            : (passSigmas[0] >= kMinPassSigma ? 0 : -1);
    const float boost = 1.0f +
            (saturation() - 1.0f) *
                    std::min(1.0f, static_cast<float>(effRadius) / kSaturationRampRadius);

    sk_sp<SkSurface> current = surfaces[level];
    sk_sp<SkSurface> other;
    for (int axis = 0; axis < 2; axis++) {
        if (passSigmas[axis] < kMinPassSigma) {
            continue;
        }
        if (!other) {
            other = makeSurface(kMaxSurfaces, level);
            if (!other) {
                return input;
            }
        }
        sk_sp<SkImage> tempImg = current->makeTemporaryImage();
        if (!tempImg) {
            return input;
        }
        blurInto(other,
                 tempImg->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, kLinearSampling),
                 gaussianUniforms(passSigmas[axis], axis == 0 ? 1.0f : 0.0f,
                                  axis == 0 ? 0.0f : 1.0f, axis == lastAxis ? boost : 1.0f),
                 mGaussianEffect);
        std::swap(current, other);
    }

    // Upsample back to upsampleLevel through the level surfaces, which are free again by now.
    for (int i = level - 1; i >= upsampleLevel; i--) {
        sk_sp<SkImage> tempImg = current->makeTemporaryImage();
        if (!tempImg) {
            return input;
        }
        blurInto(surfaces[i],
                 tempImg->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, kLinearSampling,
                                     kUpscaleMatrix),
                 nullptr, mHalfResDownSampleBlurEffect);
        current = surfaces[i];
    }

    sk_sp<SkImage> result = current->makeTemporaryImage();
    return result ? result : input;
}

} // namespace skia
} // namespace renderengine
} // namespace android
