// arm.c - closed-form IK, forward kinematics and the shared test targets.
#include "arm.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>

static const double LIM_DEG[4][2] = {{-90, 90}, {0, 150}, {-150, 0}, {-90, 90}};

bool ik_closed_form(const target_t *tg, joints_t *q)
{
    const float x = tg->x, y = tg->y, z = tg->z, phi = tg->pitch;
    const float t1 = atan2f(y, x);
    const float rw = sqrtf(x * x + y * y) - ARM_L4 * cosf(phi);   // wrist centre, arm plane
    const float zw = z - ARM_D1 - ARM_L4 * sinf(phi);
    const float c3 = (rw * rw + zw * zw - ARM_L2 * ARM_L2 - ARM_L3 * ARM_L3) / (2.0f * ARM_L2 * ARM_L3);
    if (c3 > 1.0f + 1e-6f || c3 < -1.0f - 1e-6f) return false;     // out of reach
    const float t3 = -acosf(fminf(1.0f, fmaxf(-1.0f, c3)));          // elbow-up
    const float t2 = atan2f(zw, rw) - atan2f(ARM_L3 * sinf(t3), ARM_L2 + ARM_L3 * cosf(t3));
    q->t[0] = t1;
    q->t[1] = t2;
    q->t[2] = t3;
    q->t[3] = phi - t2 - t3;
    return true;
}

void fk(const joints_t *q, float *x, float *y, float *z, float *pitch)
{
    const float a2 = q->t[1], a3 = q->t[1] + q->t[2], ph = a3 + q->t[3];
    const float r = ARM_L2 * cosf(a2) + ARM_L3 * cosf(a3) + ARM_L4 * cosf(ph);
    *z = ARM_D1 + ARM_L2 * sinf(a2) + ARM_L3 * sinf(a3) + ARM_L4 * sinf(ph);
    *x = r * cosf(q->t[0]);
    *y = r * sinf(q->t[0]);
    *pitch = ph;
}

/* ---- test targets: exact copy of the web simulator's generator (mulberry32, doubles) ---- */

static uint32_t rng_state;

static double rnd(void)
{
    rng_state += 0x6D2B79F5u;
    uint32_t t = (rng_state ^ (rng_state >> 15)) * (1u | rng_state);
    t = (t + (t ^ (t >> 7)) * (61u | t)) ^ t;
    return (double)(t ^ (t >> 14)) / 4294967296.0;
}

// double-precision FK used only to build targets (matches the simulator bit for bit in practice)
static void fk_d(const double q[4], double *x, double *y, double *z, double *ph, double *r, double *zmin)
{
    const double a3 = q[1] + q[2], p = q[1] + q[2] + q[3];
    const double rE = ARM_L2 * cos(q[1]), zE = ARM_D1 + ARM_L2 * sin(q[1]);
    const double rW = rE + ARM_L3 * cos(a3), zW = zE + ARM_L3 * sin(a3);
    const double rT = rW + ARM_L4 * cos(p), zT = zW + ARM_L4 * sin(p);
    *x = rT * cos(q[0]);
    *y = rT * sin(q[0]);
    *z = zT;
    *ph = p;
    *r = rT;
    *zmin = fmin(zE, fmin(zW, zT));
}

static void set_target(target_t *t, const char *id, double x, double y, double z, double pitch)
{
    snprintf(t->id, sizeof t->id, "%s", id);
    t->x = (float)x;
    t->y = (float)y;
    t->z = (float)z;
    t->pitch = (float)pitch;
}

int make_test_targets(target_t *out)
{
    const double DEG = M_PI / 180.0;
    static const double S[4][4] = {{0, 90, -90, 0}, {0, 0, 0, 0}, {30, 60, -100, -50}, {-45, 120, -140, -60}};
    int n = 0;
    char id[12];
    double x, y, z, ph, r, zmin, q[4];

    for (int k = 0; k < 4; k++) {                 // S1..S4: defined by joint angles
        for (int j = 0; j < 4; j++) q[j] = S[k][j] * DEG;
        fk_d(q, &x, &y, &z, &ph, &r, &zmin);
        snprintf(id, sizeof id, "S%d", k + 1);
        set_target(&out[n++], id, x, y, z, ph);
    }
    set_target(&out[n++], "S5", 200.0, 0.0, 100.0, M_PI / 2);   // needs theta4 outside limits
    set_target(&out[n++], "S6", 450.0, 0.0, 100.0, 0.0);        // unreachable

    rng_state = TEST_SEED;
    int k = 0, guard = 0;
    while (k < N_RANDOM && guard < N_RANDOM * 500) {
        guard++;
        for (int j = 0; j < 4; j++) q[j] = (LIM_DEG[j][0] + (LIM_DEG[j][1] - LIM_DEG[j][0]) * rnd()) * DEG;
        fk_d(q, &x, &y, &z, &ph, &r, &zmin);
        if (r < 20 || fabs(ph) > 90 * DEG || zmin < 0) continue;   // same rejection rules
        snprintf(id, sizeof id, "%d", k);
        set_target(&out[n++], id, x, y, z, ph);
        k++;
    }
    return n;
}
