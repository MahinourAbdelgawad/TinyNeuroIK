#pragma once
// input i = (v - IN_MIN[i]) / (IN_MAX[i] - IN_MIN[i]) for v = x, y, z, pitch
// output j in -1..1 -> angle = JOINT_LO[j] + (out + 1)/2 * (JOINT_HI[j] - JOINT_LO[j])
constexpr float IN_MIN[4] = {0.00005644f, -318.42658317f, 0.00033494f, -1.57079633f};
constexpr float IN_MAX[4] = {319.53092215f, 319.23548542f, 419.03026441f, 1.57079633f};
constexpr float JOINT_LO[4] = {-1.57079633f, 0.00000000f, -2.61799388f, -1.57079633f};
constexpr float JOINT_HI[4] = {1.57079633f, 2.61799388f, 0.00000000f, 1.57079633f};
constexpr float INT8_IN_SCALE = 0.00391878048f;  constexpr int INT8_IN_ZERO = -128;
constexpr float INT8_OUT_SCALE = 0.008088320494f; constexpr int INT8_OUT_ZERO = -3;
