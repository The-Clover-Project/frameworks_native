/*
 * Copyright 2021 The Android Open Source Project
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
#include "BlurFilter.h"
#include <SkBlendMode.h>
#include <SkCanvas.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRuntimeEffect.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <SkTileMode.h>
#include <common/ThreadStateCrashLogger.h>
#include <common/trace.h>
#include <log/log.h>

#include "RuntimeEffectManager.h"

namespace android {
namespace renderengine {
namespace skia {

const SkString kEffectSource_BlurFilter_MixEffect(
        "uniform shader blurredInput;\n"
        "uniform shader originalInput;\n"
        "uniform float mixFactor;\n"
        "half4 main(float2 xy) {\n"
        "    return half4(mix(originalInput." "ev" "al(xy), blurredInput." "ev" "al(xy), mixFactor)).rgb1;\n"
        "}");

// Triangular noise of +-strength. The layer drawn over a blur (the shade's tint) is rounded to
// 8 bits on its own before the GPU blends it, so noise on that layer is lost; the blend then rounds
// the tinted blur into whole steps. Noise on the blur itself survives into that last rounding.
const SkString kEffectSource_BlurFilter_DitherEffect(
        "uniform shader blurredInput;\n"
        "uniform float strength;\n"
        "float hash(float2 p) {\n"
        "    float3 p3 = fract(float3(p.xyx) * 0.1031);\n"
        "    p3 += dot(p3, p3.yzx + 33.33);\n"
        "    return fract((p3.x + p3.y) * p3.z);\n"
        "}\n"
        "half4 main(float2 xy) {\n"
        "    half4 color = blurredInput." "ev" "al(xy);\n"
        "    float2 cell = floor(xy) + float2(131.0, 37.0);\n"
        "    float noise = hash(cell) + hash(cell + float2(57.0, 113.0)) - 1.0;\n"
        "    return half4(color.rgb + half(noise * strength), color.a);\n"
        "}");

// Two 8-bit steps: enough to dither the final rounding under a 50% tint.
static constexpr float kBlurDitherStrength = 2.0f / 255.0f;

static SkMatrix getShaderTransform(const SkCanvas* canvas, const SkRect& blurRect,
                                   const float scaleX, const float scaleY,
                                   const float zoomScale) {
    // 1. Apply the blur shader matrix, which scales up the blurred surface to its real size
    auto matrix = SkMatrix::Scale(scaleX, scaleY);
    // 2. Since the blurred surface has the size of the layer, we align it with the
    // top left corner of the layer position.
    matrix.postConcat(SkMatrix::Translate(blurRect.fLeft, blurRect.fTop));
    // 3. Apply the "zoom" effect as an extra scale + translate around the center of the blur.
    if (zoomScale != 1.0f) {
        matrix.postScale(zoomScale, zoomScale);
        matrix.postTranslate(
                blurRect.width() * (1 - zoomScale) / 2.0f,
                blurRect.height() * (1 - zoomScale) / 2.0f);
    }
    // 4. Finally, apply the inverse canvas matrix. The snapshot made in the BlurFilter is in the
    // original surface orientation. The inverse matrix has to be applied to align the blur
    // surface with the current orientation/position of the canvas.
    SkMatrix drawInverse;
    if (canvas != nullptr && canvas->getTotalMatrix().invert(&drawInverse)) {
        matrix.postConcat(drawInverse);
    }
    return matrix;
}

BlurFilter::BlurFilter(RuntimeEffectManager& effectManager, const float maxCrossFadeRadius,
                       const float inputScale)
      : mMaxCrossFadeRadius(maxCrossFadeRadius),
        mInputScale(inputScale),
        mInverseInputScale(1.0f / inputScale),
        mMixEffect(effectManager.mKnownEffects[kBlurFilter_MixEffect]),
        mDitherEffect(effectManager.mKnownEffects[kBlurFilter_DitherEffect]) {}

float BlurFilter::getMaxCrossFadeRadius() const {
    return mMaxCrossFadeRadius;
}

uint32_t BlurFilter::effectiveRadius(uint32_t radius) const {
    return radius;
}

float BlurFilter::inputScale() const {
    return mInputScale;
}

float BlurFilter::inverseInputScale() const {
    return mInverseInputScale;
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkRRect& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha,
                                const SkRect& blurRect, sk_sp<SkImage> blurredImage,
                                sk_sp<SkImage> input) {
    SFTRACE_CALL();

    // Small radii fade in instead of jumping straight from sharp to the downscaled blur.
    const float fadeIn = fadeInRadius();
    const float alpha = blurRadius < fadeIn ? blurAlpha * (blurRadius / fadeIn) : blurAlpha;
    if (alpha <= 0.0f || !blurredImage || blurRect.isEmpty()) {
        return;
    }

    SkPaint paint;
    paint.setAlphaf(alpha);

    auto blurMatrix =
            getShaderTransform(canvas, blurRect, blurRect.width() / blurredImage->width(),
                               blurRect.height() / blurredImage->height(), zoomScale);

    SkSamplingOptions linearSampling(SkFilterMode::kLinear, SkMipmapMode::kNone);
    const auto blurShader = blurredImage->makeShader(SkTileMode::kMirror, SkTileMode::kMirror,
                                                     linearSampling, &blurMatrix);

    if (blurRadius < mMaxCrossFadeRadius) {
        LOG_THREAD_STATE_AND_CRASH_IF(!input);

        // For sampling Skia's API expects the inverse of what logically seems appropriate. In this
        // case you might expect the matrix to simply be the canvas matrix.
        SkMatrix inputMatrix;
        if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
            ALOGE("matrix was unable to be inverted");
        }
        if (zoomScale != 1.0f) {
            inputMatrix.preTranslate(
                    blurRect.width() * (1 - zoomScale) / 2.0f,
                    blurRect.height() * (1 - zoomScale) / 2.0f);
            inputMatrix.preScale(zoomScale, zoomScale);
        }

        SkRuntimeShaderBuilder blurBuilder(mMixEffect);
        blurBuilder.child("blurredInput") = blurShader;
        blurBuilder.child("originalInput") =
                input->makeShader(SkTileMode::kMirror, SkTileMode::kMirror, linearSampling,
                                  inputMatrix);

        blurBuilder.uniform("mixFactor") = blurRadius / mMaxCrossFadeRadius;

        paint.setShader(blurBuilder.makeShader());
    } else {
        paint.setShader(blurShader);
    }

    SkRuntimeShaderBuilder ditherBuilder(mDitherEffect);
    ditherBuilder.child("blurredInput") = paint.refShader();
    ditherBuilder.uniform("strength") = kBlurDitherStrength;
    paint.setShader(ditherBuilder.makeShader());

    if (effectRegion.isRect()) {
        if (alpha == 1.0f) {
            paint.setBlendMode(SkBlendMode::kSrc);
        }
        canvas->drawRect(effectRegion.rect(), paint);
    } else {
        paint.setAntiAlias(true);
        canvas->drawRRect(effectRegion, paint);
    }
}

} // namespace skia
} // namespace renderengine
} // namespace android
