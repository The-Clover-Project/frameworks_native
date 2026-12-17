/*
 * Copyright (C) 2026 The Clover Project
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

#include "BlurGrainShaderFactory.h"

#include <SkString.h>
#include <android-base/properties.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>

namespace android::renderengine::skia {

namespace {

constexpr const char* kBlurGrainProperty = "debug.renderengine.blur_grain";
constexpr float kDefaultStrength = 2.0f;
constexpr float kMaxStrength = 8.0f;
constexpr auto kReadInterval = std::chrono::seconds(1);

float readStrength() {
    const std::string value = base::GetProperty(kBlurGrainProperty, "");
    if (!value.empty()) {
        char* end = nullptr;
        const float strength = std::strtof(value.c_str(), &end);
        if (end != value.c_str() && std::isfinite(strength)) {
            return std::clamp(strength, 0.0f, kMaxStrength);
        }
    }
    return kDefaultStrength;
}

} // namespace

const SkString kEffectSource_BlurGrainEffect(R"(
    uniform shader uContent;
    uniform float uStrength;
    uniform float uAlpha;

    float hash(vec2 p) {
        vec3 p3 = fract(vec3(p.xyx) * 0.1031);
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.x + p3.y) * p3.z);
    }

    half4 main(vec2 coord) {
        half4 color = uContent.eval(coord);
        half weight = clamp((half(1.0) - color.a * half(uAlpha)) * half(25.0), half(0.0), half(1.0));
        if (weight > half(0.0)) {
            vec2 cell = floor(coord);
            float noise = hash(cell) + hash(cell + vec2(57.0, 113.0)) - 1.0;
            color.rgb += half3(half(noise * uStrength) * weight);
        }
        return color;
    }
)");

BlurGrainShaderFactory::BlurGrainShaderFactory(RuntimeEffectManager& effectManager) {
    mEffect = effectManager.mKnownEffects[kBlurGrainEffect];
}

float BlurGrainShaderFactory::strength() {
    const auto now = std::chrono::steady_clock::now();
    if (now >= mNextRead) {
        mStrength = readStrength();
        mNextRead = now + kReadInterval;
    }
    return mStrength;
}

sk_sp<SkShader> BlurGrainShaderFactory::createSkShader(sk_sp<SkShader> inputShader,
                                                       float layerAlpha) {
    const float grain = strength();
    if (!inputShader || !mEffect || grain <= 0.0f) {
        return inputShader;
    }
    SkRuntimeShaderBuilder builder(mEffect);
    builder.child("uContent") = std::move(inputShader);
    builder.uniform("uStrength") = grain / 255.0f;
    builder.uniform("uAlpha") = layerAlpha;
    return builder.makeShader();
}
} // namespace android::renderengine::skia
