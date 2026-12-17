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
#pragma once

#include <SkCanvas.h>
#include <SkColorType.h>
#include <SkData.h>
#include <SkImage.h>
#include <SkRuntimeEffect.h>
#include <SkSurface.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

#include "BlurFilter.h"
#include "RuntimeEffectManager.h"

namespace android {
namespace renderengine {
namespace skia {

class GlassBlurFilter : public BlurFilter {
public:
    explicit GlassBlurFilter(RuntimeEffectManager& effectManager);
    virtual ~GlassBlurFilter() {}

    sk_sp<SkImage> generateTemporaryImage(SkiaGpuContext* context, const DisplaySettings& display,
                                          const uint32_t radius, const sk_sp<SkImage> blurInput,
                                          const SkRect& blurRect) const override;
    sk_sp<SkImage> generate(SkiaGpuContext* context, const uint32_t radius,
                            const sk_sp<SkImage> blurInput, const SkRect& blurRect) const;
    uint32_t effectiveRadius(uint32_t radius) const override;

protected:
    float fadeInRadius() const override { return kFadeInRadius; }

private:
    sk_sp<SkRuntimeEffect> mQuarterResDownSampleBlurEffect;
    sk_sp<SkRuntimeEffect> mHalfResDownSampleBlurEffect;
    sk_sp<SkRuntimeEffect> mGaussianEffect;

    static constexpr float kRadiusToSigma = 0.577350269f;
    // Same range as the AOSP crossfade, but done with alpha so it needs no copy of the input.
    static constexpr float kFadeInRadius = 10.0f;
    float mInputScale = 0.25f;

    static constexpr int kMaxSurfaces = 5;
    static constexpr int kPoolCount = kMaxSurfaces + 1;
    static constexpr size_t kPoolCapacity = 3;

    struct SurfaceSlot {
        SkImageInfo info;
        SkiaGpuContext* context = nullptr;
        sk_sp<SkSurface> surface;
        uint64_t lastUsedFrame = 0;
    };

    struct GaussianUniformCacheEntry {
        float sigma = -1.0f;
        float dirX = 0.0f;
        float dirY = 0.0f;
        float saturation = 0.0f;
        sk_sp<const SkData> uniforms;
    };

    mutable std::array<std::array<SurfaceSlot, kPoolCapacity>, kPoolCount> mPools;
    mutable std::array<size_t, kPoolCount> mCounts = {};
    mutable std::array<GaussianUniformCacheEntry, 2> mGaussianCache;
    mutable uint64_t mFrameCounter = 0;
    mutable float mSaturation = 1.0f;
    // Falls back to 8888 for good if the GPU can't render to 1010102.
    mutable SkColorType mIntermediateColorType = kRGBA_1010102_SkColorType;
    mutable std::chrono::steady_clock::time_point mNextSaturationRead;

    sk_sp<SkSurface> obtainSurface(SkiaGpuContext* context, const SkImageInfo& info,
                                   int index) const;

    void blurInto(const sk_sp<SkSurface>& drawSurface, sk_sp<SkShader> input,
                  const sk_sp<const SkData>& uniforms,
                  const sk_sp<SkRuntimeEffect>& blurEffect) const;

    sk_sp<const SkData> gaussianUniforms(float sigma, float dirX, float dirY,
                                         float saturation) const;
    float saturation() const;
};

} // namespace skia
} // namespace renderengine
} // namespace android
