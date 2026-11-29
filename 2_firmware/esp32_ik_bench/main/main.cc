// main.cc - ESP32-S3 inverse-kinematics test bench
//
// Compares three IK solvers on the chip:
//   closed_form : the exact formula (arm.c)
//   nn_f32      : Kamal-style 4-64-64-4 network, float32, TFLite Micro
//   nn_int8     : the same network, int8, TFLite Micro
// and measures, for each one:
//   1. accuracy on the simulator's 206 test targets (checked with forward kinematics)
//   2. latency of single calls (10,000 calls): min, mean, median, p99, p99.9, max, std
//   3. behaviour inside a real periodic control loop at 200 / 500 / 1000 Hz:
//      execution time, start jitter, response time, deadline misses
//   4. memory: model size in flash, tensor arena used, free heap, stack
//
// Everything is printed as CSV-style lines (INFO, ACC, PRED, LAT, LOOP, DONE).
// Save the serial output to a file and run tools/parse_log.py on it.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_cpu.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "esp_system.h"
#include "sdkconfig.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include "arm.h"
#include "kamal5_float32.h"
#include "kamal5_int8.h"
#include "kamal5_params.h"

// ------------------------------------------------------------------ settings
#define N_ISOLATED 10000 // single-call measurements per solver and condition
#define N_LOOP 2000      // control-loop iterations per solver, rate and condition
#define ARENA_BYTES (16 * 1024)

#if defined(CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ)
#define CPU_MHZ CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ
#else
#define CPU_MHZ 240
#endif

// ------------------------------------------------------------------ globals
static target_t T[N_TARGETS];
static const target_t *RANDOM_T = &T[N_SPECIAL]; // the 200 random targets (all reachable)
static volatile float sink;                      // keeps the compiler from removing work

static uint32_t samples[N_ISOLATED];
static uint32_t sorted_buf[N_ISOLATED];
static uint32_t loop_exec[N_LOOP];
static uint32_t loop_jitter[N_LOOP];

alignas(16) static uint8_t arena_f32[ARENA_BYTES];
alignas(16) static uint8_t arena_i8[ARENA_BYTES];
static tflite::MicroMutableOpResolver<1> resolver;
static tflite::MicroInterpreter *nn_f32 = nullptr, *nn_i8 = nullptr;
static TfLiteTensor *in_f32, *out_f32, *in_i8, *out_i8;
static float in_scale, out_scale;
static int in_zero, out_zero;

// Same pre/post-processing as make_inputs() / decode() in the notebook.
static inline void normalize(const target_t *t, float v[4])
{
    const float raw[4] = {t->x, t->y, t->z, t->pitch};
    for (int i = 0; i < 4; i++)
        v[i] = (raw[i] - IN_MIN[i]) / (IN_MAX[i] - IN_MIN[i]);
}

static inline void denormalize(const float o[4], joints_t *q)
{
    for (int j = 0; j < 4; j++)
        q->t[j] = JOINT_LO[j] + (o[j] + 1.0f) * 0.5f * (JOINT_HI[j] - JOINT_LO[j]);
}

static bool solve_closed_form(const target_t *t, joints_t *q) { return ik_closed_form(t, q); }

static bool solve_nn_f32(const target_t *t, joints_t *q)
{
    normalize(t, in_f32->data.f);
    if (nn_f32->Invoke() != kTfLiteOk)
        return false;
    denormalize(out_f32->data.f, q);
    return true;
}

static bool solve_nn_i8(const target_t *t, joints_t *q)
{
    float v[4], o[4];
    normalize(t, v);
    for (int i = 0; i < 4; i++)
    {
        int32_t s = (int32_t)lroundf(v[i] / in_scale) + in_zero;
        in_i8->data.int8[i] = (int8_t)(s < -128 ? -128 : (s > 127 ? 127 : s));
    }
    if (nn_i8->Invoke() != kTfLiteOk)
        return false;
    for (int j = 0; j < 4; j++)
        o[j] = (out_i8->data.int8[j] - out_zero) * out_scale;
    denormalize(o, q);
    return true;
}

// network only, without pre/post-processing (for the time breakdown)
static bool invoke_only_f32(const target_t *, joints_t *) { return nn_f32->Invoke() == kTfLiteOk; }
static bool invoke_only_i8(const target_t *, joints_t *) { return nn_i8->Invoke() == kTfLiteOk; }

struct Solver
{
    const char *name;
    bool (*solve)(const target_t *, joints_t *);
    bool full; // full solver (accuracy + control loops) or invoke-only timing
};

static const Solver SOLVERS[] = {
    {"closed_form", solve_closed_form, true},
    {"nn_f32", solve_nn_f32, true},
    {"nn_int8", solve_nn_i8, true},
    {"nn_f32_invoke_only", invoke_only_f32, false},
    {"nn_int8_invoke_only", invoke_only_i8, false},
};
static const int N_SOLVERS = sizeof SOLVERS / sizeof SOLVERS[0];

// ------------------------------------------------------------------ TFLite Micro setup
static tflite::MicroInterpreter *make_interpreter(const unsigned char *data, uint8_t *arena, const char *name)
{
    const tflite::Model *model = tflite::GetModel(data);
    if (model->version() != TFLITE_SCHEMA_VERSION)
    {
        printf("ERROR,schema_version,%s\n", name);
        return nullptr;
    }
    auto *it = new tflite::MicroInterpreter(model, resolver, arena, ARENA_BYTES);
    if (it->AllocateTensors() != kTfLiteOk)
    {
        printf("ERROR,allocate_tensors,%s (increase ARENA_BYTES)\n", name);
        return nullptr;
    }
    printf("INFO,arena_used,%s,%u\n", name, (unsigned)it->arena_used_bytes());
    return it;
}

static bool setup_models()
{
    tflite::InitializeTarget();
    resolver.AddFullyConnected(); // the Kamal-style model uses only FULLY_CONNECTED (ReLU is fused)
    nn_f32 = make_interpreter(kamal5_float32, arena_f32, "nn_f32");
    nn_i8 = make_interpreter(kamal5_int8, arena_i8, "nn_int8");
    if (!nn_f32 || !nn_i8)
        return false;
    in_f32 = nn_f32->input(0);
    out_f32 = nn_f32->output(0);
    in_i8 = nn_i8->input(0);
    out_i8 = nn_i8->output(0);
    if (in_f32->type != kTfLiteFloat32 || in_i8->type != kTfLiteInt8 || out_i8->type != kTfLiteInt8)
    {
        printf("ERROR,unexpected_tensor_types\n");
        return false;
    }
    in_scale = in_i8->params.scale;
    in_zero = in_i8->params.zero_point;
    out_scale = out_i8->params.scale;
    out_zero = out_i8->params.zero_point;
    printf("INFO,model_bytes,nn_f32,%u\n", kamal5_float32_len);
    printf("INFO,model_bytes,nn_int8,%u\n", kamal5_int8_len);
    printf("INFO,int8_io,%.10g,%d,%.10g,%d\n", in_scale, in_zero, out_scale, out_zero);
    return true;
}

// ------------------------------------------------------------------ statistics
static int cmp_u32(const void *a, const void *b)
{
    const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static uint32_t pct(const uint32_t *s, int n, double p) // s must be sorted
{
    int i = (int)ceil(p * n) - 1;
    return s[i < 0 ? 0 : (i >= n ? n - 1 : i)];
}

static inline float us(double cycles) { return (float)(cycles / CPU_MHZ); }

static void report_latency(const char *solver, const char *cond, const uint32_t *c, int n)
{
    memcpy(sorted_buf, c, n * sizeof(uint32_t));
    qsort(sorted_buf, n, sizeof(uint32_t), cmp_u32);
    double sum = 0, sq = 0;
    for (int i = 0; i < n; i++)
    {
        sum += c[i];
        sq += (double)c[i] * c[i];
    }
    const double mean = sum / n, sd = sqrt(fmax(0.0, sq / n - mean * mean));
    printf("LAT,%s,%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", solver, cond, n,
           us(sorted_buf[0]), us(mean), us(pct(sorted_buf, n, 0.5)), us(pct(sorted_buf, n, 0.99)),
           us(pct(sorted_buf, n, 0.999)), us(sorted_buf[n - 1]), us(sd));
}

// ------------------------------------------------------------------ 1. accuracy
static void run_accuracy(const Solver &s)
{
    static float err[N_RANDOM];
    int n = 0;
    float max_pitch = 0;
    for (int i = 0; i < N_TARGETS; i++)
    {
        joints_t q;
        const bool ok = s.solve(&T[i], &q);
        if (ok)
            printf("PRED,%s,%s,%.7f,%.7f,%.7f,%.7f\n", s.name, T[i].id, q.t[0], q.t[1], q.t[2], q.t[3]);
        else
            printf("PRED,%s,%s,nan,nan,nan,nan\n", s.name, T[i].id);
        if (i < N_SPECIAL || !ok)
            continue;
        float x, y, z, p;
        fk(&q, &x, &y, &z, &p);
        err[n++] = sqrtf((x - T[i].x) * (x - T[i].x) + (y - T[i].y) * (y - T[i].y) + (z - T[i].z) * (z - T[i].z));
        const float dp = fabsf(atan2f(sinf(p - T[i].pitch), cosf(p - T[i].pitch))) * 57.29578f;
        if (dp > max_pitch)
            max_pitch = dp;
    }
    float sum = 0, mx = 0;
    for (int i = 0; i < n; i++)
    {
        sum += err[i];
        if (err[i] > mx)
            mx = err[i];
    }
    // p95 via a sorted copy of the errors (scaled to integers for the shared sort)
    for (int i = 0; i < n; i++)
        sorted_buf[i] = (uint32_t)(err[i] * 1e4f);
    qsort(sorted_buf, n, sizeof(uint32_t), cmp_u32);
    printf("ACC,%s,%d,%.4f,%.4f,%.4f,%.4f\n", s.name, n, n ? sum / n : 0.0f,
           n ? pct(sorted_buf, n, 0.95) / 1e4f : 0.0f, mx, max_pitch);
}

// ------------------------------------------------------------------ 2. single-call latency
static void run_isolated(const Solver &s, const char *cond)
{
    joints_t q;
    for (int i = 0; i < 200; i++)
        s.solve(&RANDOM_T[i % N_RANDOM], &q); // warm the caches
    for (int i = 0; i < N_ISOLATED; i++)
    {
        const target_t *t = &RANDOM_T[i % N_RANDOM];
        const uint32_t c0 = esp_cpu_get_cycle_count();
        s.solve(t, &q);
        const uint32_t c1 = esp_cpu_get_cycle_count();
        samples[i] = c1 - c0;
        sink = sink + q.t[0];
        if ((i & 511) == 511)
            vTaskDelay(1); // let lower-priority tasks run, outside the timed part
    }
    report_latency(s.name, cond, samples, N_ISOLATED);
}

// ------------------------------------------------------------------ 3. periodic control loop
static void run_loop(const Solver &s, const char *cond, int hz)
{
    const TickType_t period_ticks = pdMS_TO_TICKS(1000 / hz);
    const int64_t period_us = 1000000 / hz;
    joints_t q;
    int misses = 0;
    int64_t max_response = 0;
    TickType_t last = xTaskGetTickCount();
    vTaskDelayUntil(&last, period_ticks);
    const int64_t t0 = esp_timer_get_time(); // first release
    for (int i = 0; i < N_LOOP; i++)
    {
        vTaskDelayUntil(&last, period_ticks);
        const int64_t wake = esp_timer_get_time();
        const uint32_t c0 = esp_cpu_get_cycle_count();
        s.solve(&RANDOM_T[i % N_RANDOM], &q); // the control step: one IK solve
        const uint32_t c1 = esp_cpu_get_cycle_count();
        const int64_t done = esp_timer_get_time();
        const int64_t release = t0 + (int64_t)(i + 1) * period_us; // when this step should start
        loop_exec[i] = c1 - c0;
        loop_jitter[i] = (uint32_t)llabs(wake - release);
        const int64_t response = done - release; // release -> result ready
        if (response > max_response)
            max_response = response;
        if (response > period_us)
            misses++;
        sink = sink + q.t[1];
    }
    memcpy(sorted_buf, loop_exec, sizeof loop_exec);
    qsort(sorted_buf, N_LOOP, sizeof(uint32_t), cmp_u32);
    double sum = 0;
    for (int i = 0; i < N_LOOP; i++)
        sum += loop_exec[i];
    const float e_mean = us(sum / N_LOOP), e_p99 = us(pct(sorted_buf, N_LOOP, 0.99)), e_max = us(sorted_buf[N_LOOP - 1]);
    memcpy(sorted_buf, loop_jitter, sizeof loop_jitter);
    qsort(sorted_buf, N_LOOP, sizeof(uint32_t), cmp_u32);
    printf("LOOP,%s,%s,%d,%d,%.3f,%.3f,%.3f,%u,%u,%lld,%d\n", s.name, cond, hz, N_LOOP, e_mean, e_p99, e_max,
           (unsigned)pct(sorted_buf, N_LOOP, 0.99), (unsigned)sorted_buf[N_LOOP - 1], (long long)max_response, misses);
}

// ------------------------------------------------------------------ the run
static void run_condition(const char *cond)
{
    printf("# condition: %s - single calls\n", cond);
    for (int i = 0; i < N_SOLVERS; i++)
        run_isolated(SOLVERS[i], cond);
    printf("# condition: %s - control loops\n", cond);
    const int rates[] = {200, 500, 1000};
    for (int i = 0; i < N_SOLVERS; i++)
    {
        if (!SOLVERS[i].full)
            continue;
        for (int r : rates)
            run_loop(SOLVERS[i], cond, r);
    }
}

static void bench_task(void *)
{
    printf("INFO,target,%s\n", CONFIG_IDF_TARGET);
    printf("INFO,idf_version,%s\n", esp_get_idf_version());
    printf("INFO,cpu_mhz,%d\n", CPU_MHZ);
    printf("INFO,heap_free_internal,start,%u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));

    const int n = make_test_targets(T);
    printf("INFO,targets,%d\n", n);
    if (n != N_TARGETS || !setup_models())
    {
        printf("ERROR,setup_failed\nDONE\n");
        vTaskDelete(nullptr);
    }
    printf("INFO,heap_free_internal,after_setup,%u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));

    printf("# accuracy\n");
    for (int i = 0; i < N_SOLVERS; i++)
        if (SOLVERS[i].full)
            run_accuracy(SOLVERS[i]);

    run_condition("baseline");

    printf("INFO,stack_free_min_bytes,%u\n", (unsigned)uxTaskGetStackHighWaterMark(nullptr));
    printf("DONE\n");
    vTaskDelete(nullptr);
}

extern "C" void app_main(void)
{
    vTaskDelay(pdMS_TO_TICKS(2000)); // time to open the serial monitor
    // core 1, high priority: most system tasks run on core 0
    xTaskCreatePinnedToCore(bench_task, "ik_bench", 16384, nullptr, 10, nullptr, 1);
}
