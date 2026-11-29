// arm.h - 5-DOF arm model shared by the benchmark.
// These numbers MUST match the notebook and the web simulator.
#pragma once
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ARM_D1 100.0f   // base height to shoulder axis (mm)
#define ARM_L2 120.0f   // upper arm (mm)
#define ARM_L3 120.0f   // forearm (mm)
#define ARM_L4  80.0f   // wrist pitch axis to gripper tip (mm)

#define N_SPECIAL 6     // S1..S6, same as the simulator
#define N_RANDOM  200   // random targets, same as the simulator's default
#define TEST_SEED 42u   // same as the simulator's default seed
#define N_TARGETS (N_SPECIAL + N_RANDOM)

typedef struct { float t[4]; } joints_t;                       // theta1..theta4 (rad)
typedef struct { char id[12]; float x, y, z, pitch; } target_t; // mm, rad

// Closed-form IK, elbow-up. Returns false if the target is out of reach.
bool ik_closed_form(const target_t *tg, joints_t *q);

// Forward kinematics: joint angles -> gripper position and pitch.
void fk(const joints_t *q, float *x, float *y, float *z, float *pitch);

// Fills out[N_TARGETS] with exactly the simulator's default test set. Returns the count.
int make_test_targets(target_t *out);

#ifdef __cplusplus
}
#endif
