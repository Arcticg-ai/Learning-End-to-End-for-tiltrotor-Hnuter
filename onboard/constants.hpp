// Original controller values from sim/model_manifest.json. SI units.
#pragma once
#include <array>
namespace r18 {
inline constexpr std::array<double,4> trim{0.6369429497319002, -0.5678666148003135, 0.02947793382151193, 0.030105368353162482};
inline constexpr std::array<double,4> vel{4.7599888690754435, 4.7599888690754435, 5.454153912482279, 5.454153912482279};
inline constexpr std::array<double,4> lo{-3.141592653589793, -3.141592653589793, -3.141592653589793, -3.141592653589793};
inline constexpr std::array<double,4> hi{3.141592653589793, 3.141592653589793, 3.141592653589793, 3.141592653589793};
inline constexpr std::array<double,5> thrust{9.50403862070108, 9.50312109006052, 9.574753650741046, 9.550369841589356, 6.030695047452663};
inline constexpr std::array<double,5> min_n{0.0, 0.0, 0.0, 0.0, -85.4858};
inline constexpr std::array<double,5> max_n{85.4858, 85.4858, 85.4858, 85.4858, 85.4858};
}
