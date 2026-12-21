#import "theme.typ": *

#show: apply-presentation-theme

#title-slide()

// ========================================================================= //
// Основные слайды (ровно 7)
// ========================================================================= //
=

#include "slides/s01_problem.typ"
#include "slides/s02_physics.typ"
#include "slides/s03_first_attempt.typ"
#include "slides/s04_canonical_params.typ"
#include "slides/s05_architecture.typ"
#include "slides/s06_safety.typ"
#include "slides/s07_results.typ"

// ========================================================================= //
// Дополнительные слайды (Appendix)
// ========================================================================= //
= Приложение

#include "slides/h01_calibrator_rl_map.typ"

#include "slides/a01_multipole_failure.typ"
#include "slides/a02_catboost_failure.typ"
#include "slides/a03_canonical_details.typ"
#include "slides/a04_stress_geometry.typ"
#include "slides/a05_noise_and_b0.typ"
#include "slides/a06_training.typ"
#include "slides/a07_param_accuracy.typ"
#include "slides/a08_angle_maps.typ"
#include "slides/a09_cross_zone.typ"
#include "slides/a10_far_field_decay.typ"
#include "slides/a11_online_vs_offline.typ"
#include "slides/a12_glossary.typ"
