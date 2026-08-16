/* quench_core.c — CryoQuench's native tensor engine.
 *
 * Everything numeric lives here, in plain C, behind a flat ABI that Corros
 * drives through load_lib/lib_call (8 x i64 args, i64 return). Floats cross
 * the boundary as f32 bit patterns (Corros: f32_bits / f32_from_bits);
 * pointers cross as u64 bit patterns. C-allocated strings are freed by
 * q_free_str (never cstr_free — that is the Rust allocator).
 *
 * Design notes:
 *  - Tensors are dense float32 row-major arrays with an autograd DAG: every
 *    op result records its inputs + a kind, and q_backward runs reverse-mode
 *    over the recorded graph (consumers before producers).
 *  - Memory is intentionally not reclaimed per-op (a training session leaks
 *    its graph; tensors are small and the process is short-lived). q_free
 *    exists for the few large buffers (models, datasets).
 *  - matmul is tiled and threaded over output rows (pthreads).
 *  - Device abstraction: q_device() reports the backend. CPU only today;
 *    a CUDA build is guarded by QUENCH_CUDA.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <time.h>

typedef struct Tensor {
  int ndim, shape[8], size;
  float *data, *grad;
  int rg;                  /* requires_grad */
  int leaf;                /* created by q_new / q_clone (no backward) */
  int kind;                /* op kind, see K_* */
  int n_in;
  struct Tensor *in[4];
  float aux[8];            /* op scalars: p, eps, axis, stride, pad, ... */
  void *work;              /* op scratch: dropout mask, pool argmax */
  int mark;                /* topo-sort visited flag */
} Tensor;

/* op kinds (K_NONE = leaf) */
enum {
  K_NONE = 0,
  K_ADD, K_SUB, K_MUL, K_DIV, K_SCAL, K_POW,
  K_MM,
  K_RELU, K_SIGMOID, K_TANH, K_EXP, K_LOG, K_SQRT, K_ABS, K_NEG,
  K_SUM, K_MEAN,
  K_SOFTMAX,
  K_TRANSPOSE, K_CONCAT, K_SLICE, K_FLATTEN,
  K_DROPOUT, K_LAYERNORM,
  K_EMBED, K_BIAS,
  K_CONV2D, K_POOL2D,
  K_CE, K_MSE,
  K_NUM_KINDS
};

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static void rng_seed(uint64_t s) { rng_state = s ? s : 0x9E3779B97F4A7C15ULL; }
static uint64_t xorshift64(void) {
  uint64_t x = rng_state;
  x ^= x << 13; x ^= x >> 7; x ^= x << 17;
  return rng_state = x;
}
static float rng_uniform(void) { return (float)((double)xorshift64() / 18446744073709551616.0 * 2.0 - 1.0); }
static float rng_normal(void) {
  /* Box-Muller */
  double u1 = (double)xorshift64() / 18446744073709551616.0 + 1e-12;
  double u2 = (double)xorshift64() / 18446744073709551616.0;
  return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

static int t_size_of(const int *shape, int ndim) {
  int s = 1;
  for (int i = 0; i < ndim; i++) s *= shape[i];
  return s;
}

static Tensor *t_alloc(int ndim, const int *shape, int rg) {
  Tensor *t = calloc(1, sizeof(Tensor));
  t->ndim = ndim;
  for (int i = 0; i < ndim; i++) t->shape[i] = shape[i];
  t->size = t_size_of(shape, ndim);
  t->rg = rg;
  t->leaf = 1;
  t->kind = K_NONE;
  t->data = calloc(t->size > 0 ? t->size : 1, sizeof(float));
  return t;
}

static Tensor *t_node(int kind, int n_in, Tensor **ins, int ndim, const int *shape) {
  Tensor *t = t_alloc(ndim, shape, 1);
  t->kind = kind;
  t->n_in = n_in;
  for (int i = 0; i < n_in; i++) t->in[i] = ins[i];
  t->leaf = 0;
  return t;
}

static float *grad_of(Tensor *t) {
  if (!t->grad) t->grad = calloc(t->size > 0 ? t->size : 1, sizeof(float));
  return t->grad;
}

/* ------------------------------------------------------------------ */
/* generic broadcast elementwise (forward + backward accumulate)       */
/* ------------------------------------------------------------------ */

/* left-aligned coordinate of index i in shape (row-major) */
static void idx_coords(int i, const int *shape, int n, int *coords) {
  for (int d = n - 1; d >= 0; d--) {
    coords[d] = i % shape[d];
    i /= shape[d];
  }
}

/* map coords of the output (n dims) into a's flat index (a aligns right) */
static int map_to(const int *coords, int n, const int *shape, int an) {
  int idx = 0, stride = 1;
  for (int d = n - 1; d >= 0; d--) {
    int ad = (d < n - an) ? 1 : shape[d - (n - an)];
    if (ad != 1) idx += coords[d] * stride;
    stride *= ad;
  }
  return idx;
}

static int bcast_shape(const Tensor *a, const Tensor *b, int *out) {
  int n = a->ndim > b->ndim ? a->ndim : b->ndim;
  for (int i = 0; i < n; i++) {
    int da = (i < n - a->ndim) ? 1 : a->shape[i - (n - a->ndim)];
    int db = (i < n - b->ndim) ? 1 : b->shape[i - (n - b->ndim)];
    out[i] = da > db ? da : db;
  }
  return n;
}

static Tensor *op_binary(Tensor *a, Tensor *b, int kind) {
  int shape[8], n = bcast_shape(a, b, shape);
  Tensor *ins[2] = { a, b };
  Tensor *o = t_node(kind, 2, ins, n, shape);
  for (int i = 0; i < o->size; i++) {
    int co[8]; idx_coords(i, shape, n, co);
    int ia = map_to(co, n, shape, a->ndim);
    int ib = map_to(co, n, shape, b->ndim);
    float x = a->data[ia], y = b->data[ib];
    switch (kind) {
      case K_ADD: o->data[i] = x + y; break;
      case K_SUB: o->data[i] = x - y; break;
      case K_MUL: o->data[i] = x * y; break;
      case K_DIV: o->data[i] = x / y; break;
    }
  }
  return o;
}

static void bwd_binary(Tensor *t) {
  Tensor *a = t->in[0], *b = t->in[1];
  int shape[8], n = bcast_shape(a, b, shape);
  for (int i = 0; i < t->size; i++) {
    int co[8]; idx_coords(i, shape, n, co);
    int ia = map_to(co, n, shape, a->ndim);
    int ib = map_to(co, n, shape, b->ndim);
    float g = t->grad[i], x = a->data[ia], y = b->data[ib];
    switch (t->kind) {
      case K_ADD: grad_of(a)[ia] += g; grad_of(b)[ib] += g; break;
      case K_SUB: grad_of(a)[ia] += g; grad_of(b)[ib] -= g; break;
      case K_MUL: grad_of(a)[ia] += g * y; grad_of(b)[ib] += g * x; break;
      case K_DIV: grad_of(a)[ia] += g / y; grad_of(b)[ib] -= g * x / (y * y); break;
    }
  }
}

/* ------------------------------------------------------------------ */
/* matmul (tiled, threaded)                                            */
/* ------------------------------------------------------------------ */

static int g_threads = 0;

typedef struct {
  int tid, nt, M, N, K, ta, tb;
  const float *A, *B;
  float *C;
} MMJob;

/* one transpose combination; inner loop over n (B contiguous, FMA-friendly) */
static void mm_core(float *C, const float *A, const float *B,
                    int r0, int r1, int M, int N, int K, int ta, int tb) {
  if (!ta && !tb) {
    for (int m = r0; m < r1; m++)
      for (int k = 0; k < K; k++) {
        float av = A[m * K + k];
        for (int n = 0; n < N; n++) C[m * N + n] += av * B[k * N + n];
      }
  } else if (ta && !tb) {
    for (int m = r0; m < r1; m++)
      for (int k = 0; k < K; k++) {
        float av = A[k * M + m];
        for (int n = 0; n < N; n++) C[m * N + n] += av * B[k * N + n];
      }
  } else if (!ta && tb) {
    for (int m = r0; m < r1; m++)
      for (int k = 0; k < K; k++) {
        float av = A[m * K + k];
        for (int n = 0; n < N; n++) C[m * N + n] += av * B[n * K + k];
      }
  } else {
    for (int m = r0; m < r1; m++)
      for (int k = 0; k < K; k++) {
        float av = A[k * M + m];
        for (int n = 0; n < N; n++) C[m * N + n] += av * B[n * K + k];
      }
  }
}

static void *mm_thread(void *arg) {
  MMJob *j = arg;
  int r0 = (long long)j->tid * j->M / j->nt;
  int r1 = (long long)(j->tid + 1) * j->M / j->nt;
  mm_core(j->C, j->A, j->B, r0, r1, j->M, j->N, j->K, j->ta, j->tb);
  return NULL;
}

static void mm(float *C, const float *A, const float *B, int M, int N, int K, int ta, int tb) {
  memset(C, 0, (size_t)M * N * sizeof(float));
  int nt = g_threads;
  if (nt < 2 || M < 64 || (long long)M * N * K < 200000) {
    mm_core(C, A, B, 0, M, M, N, K, ta, tb);
    return;
  }
  pthread_t th[16];
  MMJob jobs[16];
  if (nt > 16) nt = 16;
  for (int t = 0; t < nt; t++) {
    jobs[t] = (MMJob){ t, nt, M, N, K, ta, tb, A, B, C };
    pthread_create(&th[t], NULL, mm_thread, &jobs[t]);
  }
  for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
}

static Tensor *op_mm(Tensor *a, Tensor *b) {
  if (a->ndim != 2 || b->ndim != 2 || a->shape[1] != b->shape[0]) {
    fprintf(stderr, "quench: matmul dim mismatch (%dx%d)x(%dx%d)\n",
            a->shape[0], a->shape[1], b->shape[0], b->shape[1]);
    return NULL;
  }
  int M = a->shape[0], K = a->shape[1], N = b->shape[1];
  int shape[2] = { M, N };
  Tensor *ins[2] = { a, b };
  Tensor *o = t_node(K_MM, 2, ins, 2, shape);
  mm(o->data, a->data, b->data, M, N, K, 0, 0);
  return o;
}

static void bwd_mm(Tensor *t) {
  Tensor *a = t->in[0], *b = t->in[1];
  int M = a->shape[0], K = a->shape[1], N = b->shape[1];
  float *ga = grad_of(a), *gb = grad_of(b);
  mm(ga, t->grad, b->data, M, K, N, 0, 1);   /* grad @ b^T */
  mm(gb, a->data, t->grad, K, N, M, 1, 0);   /* a^T @ grad */
}

/* ------------------------------------------------------------------ */
/* unary ops                                                           */
/* ------------------------------------------------------------------ */

static Tensor *op_unary(Tensor *a, int kind, float aux) {
  Tensor *ins[1] = { a };
  Tensor *o = t_node(kind, 1, ins, a->ndim, a->shape);
  o->aux[0] = aux;
  for (int i = 0; i < o->size; i++) {
    float x = a->data[i];
    switch (kind) {
      case K_RELU:    o->data[i] = x > 0 ? x : 0.0f; break;
      case K_SIGMOID: o->data[i] = 1.0f / (1.0f + expf(-x)); break;
      case K_TANH:    o->data[i] = tanhf(x); break;
      case K_EXP:     o->data[i] = expf(x); break;
      case K_LOG:     o->data[i] = logf(x > 0 ? x : 1e-12f); break;
      case K_SQRT:    o->data[i] = sqrtf(x > 0 ? x : 0.0f); break;
      case K_ABS:     o->data[i] = fabsf(x); break;
      case K_NEG:     o->data[i] = -x; break;
      case K_SCAL:    o->data[i] = x * aux; break;
      case K_POW:     o->data[i] = powf(x, aux); break;
    }
  }
  return o;
}

static void bwd_unary(Tensor *t) {
  Tensor *a = t->in[0];
  for (int i = 0; i < t->size; i++) {
    float g = t->grad[i], x = a->data[i], y = t->data[i];
    switch (t->kind) {
      case K_RELU:    grad_of(a)[i] += g * (x > 0 ? 1.0f : 0.0f); break;
      case K_SIGMOID: grad_of(a)[i] += g * y * (1.0f - y); break;
      case K_TANH:    grad_of(a)[i] += g * (1.0f - y * y); break;
      case K_EXP:     grad_of(a)[i] += g * y; break;
      case K_LOG:     grad_of(a)[i] += g / (x > 0 ? x : 1e-12f); break;
      case K_SQRT:    grad_of(a)[i] += g / (2.0f * (y > 0 ? y : 1e-12f)); break;
      case K_ABS:     grad_of(a)[i] += g * (x > 0 ? 1.0f : (x < 0 ? -1.0f : 0.0f)); break;
      case K_NEG:     grad_of(a)[i] -= g; break;
      case K_SCAL:    grad_of(a)[i] += g * t->aux[0]; break;
      case K_POW:     grad_of(a)[i] += g * t->aux[0] * powf(x, t->aux[0] - 1.0f); break;
    }
  }
}

/* ------------------------------------------------------------------ */
/* reductions: sum / mean over an axis (aux[0] = axis, -1 = all)       */
/* ------------------------------------------------------------------ */

static Tensor *op_reduce(Tensor *a, int axis, int kind) {
  int n = a->ndim;
  if (axis == -1) { /* reduce everything -> scalar [1] */
    Tensor *ins[1] = { a };
    int shape[1] = { 1 };
    Tensor *o = t_node(kind, 1, ins, 1, shape);
    o->aux[0] = -1;
    float s = 0.0f;
    for (int i = 0; i < a->size; i++) s += a->data[i];
    if (kind == K_MEAN) s /= (float)a->size;
    o->data[0] = s;
    return o;
  }
  int shape[8], nd = 0;
  if (n == 1) { shape[nd++] = 1; }
  else {
    for (int i = 0; i < n; i++) if (i != axis) shape[nd++] = a->shape[i];
    if (nd == 0) shape[nd++] = 1;
  }
  Tensor *ins[1] = { a };
  Tensor *o = t_node(kind, 1, ins, nd, shape);
  o->aux[0] = axis;
  /* naive: for each output element, sum the reduced slice */
  int red = a->shape[axis];
  int outer = 1, inner = 1;
  for (int i = 0; i < axis; i++) outer *= a->shape[i];
  for (int i = axis + 1; i < n; i++) inner *= a->shape[i];
  for (int oi = 0; oi < outer; oi++) {
    for (int ii = 0; ii < inner; ii++) {
      float s = 0.0f;
      for (int r = 0; r < red; r++) s += a->data[(oi * red + r) * inner + ii];
      if (kind == K_MEAN) s /= (float)red;
      o->data[oi * inner + ii] = s;
    }
  }
  return o;
}

static void bwd_reduce(Tensor *t) {
  Tensor *a = t->in[0];
  int n = a->ndim, axis = (int)t->aux[0];
  if (axis == -1) { /* broadcast the scalar grad over every element */
    float scale = (t->kind == K_MEAN) ? 1.0f / a->size : 1.0f;
    for (int i = 0; i < a->size; i++) grad_of(a)[i] += t->grad[0] * scale;
    return;
  }
  if (n == 1) axis = 0;
  int red = a->shape[axis];
  int outer = 1, inner = 1;
  for (int i = 0; i < axis; i++) outer *= a->shape[i];
  for (int i = axis + 1; i < n; i++) inner *= a->shape[i];
  float scale = (t->kind == K_MEAN) ? 1.0f / red : 1.0f;
  for (int oi = 0; oi < outer; oi++)
    for (int ii = 0; ii < inner; ii++)
      for (int r = 0; r < red; r++)
        grad_of(a)[(oi * red + r) * inner + ii] += t->grad[oi * inner + ii] * scale;
}

/* ------------------------------------------------------------------ */
/* softmax (axis: 1 = rows of 2D, 0 = 1D)                              */
/* ------------------------------------------------------------------ */

static Tensor *op_softmax(Tensor *a, int axis) {
  Tensor *ins[1] = { a };
  Tensor *o = t_node(K_SOFTMAX, 1, ins, a->ndim, a->shape);
  o->aux[0] = axis;
  int n = a->ndim;
  if (n == 1) {
    float m = -1e30f, s = 0.0f;
    for (int i = 0; i < a->size; i++) if (a->data[i] > m) m = a->data[i];
    for (int i = 0; i < a->size; i++) s += expf(a->data[i] - m);
    for (int i = 0; i < a->size; i++) o->data[i] = expf(a->data[i] - m) / s;
  } else {
    int rows = a->shape[0], cols = a->shape[1];
    for (int r = 0; r < rows; r++) {
      float m = -1e30f, s = 0.0f;
      for (int c = 0; c < cols; c++) if (a->data[r * cols + c] > m) m = a->data[r * cols + c];
      for (int c = 0; c < cols; c++) s += expf(a->data[r * cols + c] - m);
      for (int c = 0; c < cols; c++) o->data[r * cols + c] = expf(a->data[r * cols + c] - m) / s;
    }
  }
  return o;
}

static void bwd_softmax(Tensor *t) {
  Tensor *a = t->in[0];
  int n = t->ndim;
  if (n == 1) {
    float dot = 0.0f;
    for (int i = 0; i < t->size; i++) dot += t->grad[i] * t->data[i];
    for (int i = 0; i < t->size; i++) grad_of(a)[i] += t->data[i] * (t->grad[i] - dot);
  } else {
    int rows = t->shape[0], cols = t->shape[1];
    for (int r = 0; r < rows; r++) {
      float dot = 0.0f;
      for (int c = 0; c < cols; c++) dot += t->grad[r * cols + c] * t->data[r * cols + c];
      for (int c = 0; c < cols; c++)
        grad_of(a)[r * cols + c] += t->data[r * cols + c] * (t->grad[r * cols + c] - dot);
    }
  }
}

/* ------------------------------------------------------------------ */
/* shape ops                                                           */
/* ------------------------------------------------------------------ */

static Tensor *op_transpose(Tensor *a) {
  Tensor *ins[1] = { a };
  int shape[2] = { a->shape[1], a->shape[0] };
  Tensor *o = t_node(K_TRANSPOSE, 1, ins, 2, shape);
  for (int i = 0; i < a->shape[0]; i++)
    for (int j = 0; j < a->shape[1]; j++)
      o->data[j * a->shape[0] + i] = a->data[i * a->shape[1] + j];
  return o;
}

static void bwd_transpose(Tensor *t) {
  Tensor *a = t->in[0];
  for (int i = 0; i < t->size; i++) {
    int r = i / t->shape[1], c = i % t->shape[1];
    grad_of(a)[c * t->shape[0] + r] += t->grad[i];
  }
}

static Tensor *op_reshape(Tensor *a, int ndim, const int *shape) {
  Tensor *ins[1] = { a };
  int sh[8]; for (int i = 0; i < ndim; i++) sh[i] = shape[i];
  Tensor *o = t_node(K_FLATTEN, 1, ins, ndim, sh);
  memcpy(o->data, a->data, a->size * sizeof(float));
  return o;
}

static void bwd_flatten(Tensor *t) {
  Tensor *a = t->in[0];
  for (int i = 0; i < t->size; i++) grad_of(a)[i] += t->grad[i];
}

static Tensor *op_concat(Tensor *a, Tensor *b, int axis) {
  Tensor *ins[2] = { a, b };
  int shape[8], n = a->ndim;
  for (int i = 0; i < n; i++) shape[i] = a->shape[i];
  shape[axis] = a->shape[axis] + b->shape[axis];
  Tensor *o = t_node(K_CONCAT, 2, ins, n, shape);
  o->aux[0] = axis;
  int outer = 1, inner = 1;
  for (int i = 0; i < axis; i++) outer *= shape[i];
  for (int i = axis + 1; i < n; i++) inner *= shape[i];
  for (int oi = 0; oi < outer; oi++) {
    memcpy(o->data + (oi * shape[axis] + 0) * inner, a->data + oi * a->shape[axis] * inner,
           a->shape[axis] * inner * sizeof(float));
    memcpy(o->data + (oi * shape[axis] + a->shape[axis]) * inner, b->data + oi * b->shape[axis] * inner,
           b->shape[axis] * inner * sizeof(float));
  }
  return o;
}

static void bwd_concat(Tensor *t) {
  Tensor *a = t->in[0], *b = t->in[1];
  int axis = (int)t->aux[0];
  int outer = 1, inner = 1;
  for (int i = 0; i < axis; i++) outer *= t->shape[i];
  for (int i = axis + 1; i < t->ndim; i++) inner *= t->shape[i];
  for (int oi = 0; oi < outer; oi++) {
    for (int r = 0; r < a->shape[axis]; r++)
      for (int ii = 0; ii < inner; ii++)
        grad_of(a)[(oi * a->shape[axis] + r) * inner + ii] +=
            t->grad[(oi * t->shape[axis] + r) * inner + ii];
    for (int r = 0; r < b->shape[axis]; r++)
      for (int ii = 0; ii < inner; ii++)
        grad_of(b)[(oi * b->shape[axis] + r) * inner + ii] +=
            t->grad[(oi * t->shape[axis] + a->shape[axis] + r) * inner + ii];
  }
}

static Tensor *op_slice(Tensor *a, int r0, int r1) {
  Tensor *ins[1] = { a };
  int shape[8];
  for (int i = 0; i < a->ndim; i++) shape[i] = a->shape[i];
  shape[0] = r1 - r0;
  Tensor *o = t_node(K_SLICE, 1, ins, a->ndim, shape);
  o->aux[0] = r0;
  int row = a->size / a->shape[0];
  memcpy(o->data, a->data + (size_t)r0 * row, (size_t)(r1 - r0) * row * sizeof(float));
  return o;
}

static void bwd_slice(Tensor *t) {
  Tensor *a = t->in[0];
  int r0 = (int)t->aux[0];
  int row = a->size / a->shape[0];
  for (int i = 0; i < t->size; i++) grad_of(a)[(size_t)r0 * row + i] += t->grad[i];
}

/* ------------------------------------------------------------------ */
/* dropout / layernorm                                                 */
/* ------------------------------------------------------------------ */

static Tensor *op_dropout(Tensor *a, float p, uint64_t seed) {
  Tensor *ins[1] = { a };
  Tensor *o = t_node(K_DROPOUT, 1, ins, a->ndim, a->shape);
  o->aux[0] = p;
  float *mask = malloc(sizeof(float) * o->size);
  o->work = mask;
  uint64_t old = rng_state;
  if (seed > 0) rng_seed(seed);
  float scale = 1.0f / (1.0f - p);
  for (int i = 0; i < o->size; i++) {
    float keep = ((double)xorshift64() / 18446744073709551616.0) >= p ? 1.0f : 0.0f;
    mask[i] = keep * scale;
    o->data[i] = a->data[i] * mask[i];
  }
  if (seed > 0) rng_state = old;
  return o;
}

static void bwd_dropout(Tensor *t) {
  Tensor *a = t->in[0];
  float *mask = t->work;
  for (int i = 0; i < t->size; i++) grad_of(a)[i] += t->grad[i] * mask[i];
}

static Tensor *op_layernorm(Tensor *a, float eps) {
  Tensor *ins[1] = { a };
  Tensor *o = t_node(K_LAYERNORM, 1, ins, a->ndim, a->shape);
  o->aux[0] = eps;
  int rows = a->ndim == 1 ? 1 : a->shape[0];
  int cols = a->size / rows;
  for (int r = 0; r < rows; r++) {
    float m = 0.0f, v = 0.0f;
    for (int c = 0; c < cols; c++) m += a->data[r * cols + c];
    m /= cols;
    for (int c = 0; c < cols; c++) { float d = a->data[r * cols + c] - m; v += d * d; }
    v /= cols;
    float s = sqrtf(v + eps);
    for (int c = 0; c < cols; c++) o->data[r * cols + c] = (a->data[r * cols + c] - m) / s;
  }
  return o;
}

static void bwd_layernorm(Tensor *t) {
  Tensor *a = t->in[0];
  float eps = t->aux[0];
  int rows = t->ndim == 1 ? 1 : t->shape[0];
  int cols = t->size / rows;
  for (int r = 0; r < rows; r++) {
    float m = 0.0f, v = 0.0f;
    for (int c = 0; c < cols; c++) m += a->data[r * cols + c];
    m /= cols;
    for (int c = 0; c < cols; c++) { float d = a->data[r * cols + c] - m; v += d * d; }
    v /= cols;
    float s = sqrtf(v + eps);
    float dmean = 0.0f, dnorm = 0.0f;
    for (int c = 0; c < cols; c++) dmean += t->grad[r * cols + c];
    for (int c = 0; c < cols; c++) dnorm += t->grad[r * cols + c] * (a->data[r * cols + c] - m);
    dmean /= cols;
    dnorm /= cols; /* mean(dg * (x - m)) */
    for (int c = 0; c < cols; c++) {
      float x = a->data[r * cols + c];
      /* dx = (dg - mean(dg) - z*mean(dg*z)) / s  with z = (x-m)/s */
      grad_of(a)[r * cols + c] += (t->grad[r * cols + c] - dmean - (x - m) * dnorm / (s * s)) / s;
    }
  }
}

/* ------------------------------------------------------------------ */
/* embedding / bias                                                    */
/* ------------------------------------------------------------------ */

static Tensor *op_embed(Tensor *idx, Tensor *table) {
  Tensor *ins[2] = { idx, table };
  int shape[2] = { idx->size, table->shape[1] };
  Tensor *o = t_node(K_EMBED, 2, ins, 2, shape);
  int D = table->shape[1];
  for (int n = 0; n < idx->size; n++) {
    int i = (int)idx->data[n];
    memcpy(o->data + n * D, table->data + i * D, D * sizeof(float));
  }
  return o;
}

static void bwd_embed(Tensor *t) {
  Tensor *idx = t->in[0], *table = t->in[1];
  int D = table->shape[1];
  for (int n = 0; n < idx->size; n++) {
    int i = (int)idx->data[n];
    for (int d = 0; d < D; d++) grad_of(table)[i * D + d] += t->grad[n * D + d];
  }
}

static Tensor *op_bias(Tensor *x, Tensor *b) {
  Tensor *ins[2] = { x, b };
  Tensor *o = t_node(K_BIAS, 2, ins, x->ndim, x->shape);
  int rows = x->size / b->size;
  for (int r = 0; r < rows; r++)
    for (int d = 0; d < b->size; d++)
      o->data[r * b->size + d] = x->data[r * b->size + d] + b->data[d];
  return o;
}

static void bwd_bias(Tensor *t) {
  Tensor *x = t->in[0], *b = t->in[1];
  int rows = x->size / b->size;
  for (int r = 0; r < rows; r++) {
    for (int d = 0; d < b->size; d++) {
      grad_of(x)[r * b->size + d] += t->grad[r * b->size + d];
      grad_of(b)[d] += t->grad[r * b->size + d];
    }
  }
}

/* ------------------------------------------------------------------ */
/* conv2d / maxpool2d                                                  */
/* ------------------------------------------------------------------ */

/* x: (N,C,H,W)  w: (O,C,KH,KW)  ->  out: (N,O,OH,OW), stride s, pad p */
static Tensor *op_conv2d(Tensor *x, Tensor *w, int stride, int pad) {
  if (x->ndim != 4 || w->ndim != 4 || x->shape[1] != w->shape[1]) {
    fprintf(stderr, "quench: conv dim mismatch x(%d,%d,%d,%d) w(%d,%d,%d,%d)\n",
            x->shape[0], x->shape[1], x->shape[2], x->shape[3],
            w->shape[0], w->shape[1], w->shape[2], w->shape[3]);
    return NULL;
  }
  int N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
  int O = w->shape[0], KH = w->shape[2], KW = w->shape[3];
  int OH = (H + 2 * pad - KH) / stride + 1, OW = (W + 2 * pad - KW) / stride + 1;
  Tensor *ins[2] = { x, w };
  int shape[4] = { N, O, OH, OW };
  Tensor *o = t_node(K_CONV2D, 2, ins, 4, shape);
  o->aux[0] = stride; o->aux[1] = pad;
  for (int n = 0; n < N; n++)
    for (int oc = 0; oc < O; oc++)
      for (int oh = 0; oh < OH; oh++)
        for (int ow = 0; ow < OW; ow++) {
          float acc = 0.0f;
          for (int ic = 0; ic < C; ic++)
            for (int kh = 0; kh < KH; kh++)
              for (int kw = 0; kw < KW; kw++) {
                int ih = oh * stride + kh - pad, iw = ow * stride + kw - pad;
                if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                acc += x->data[((n * C + ic) * H + ih) * W + iw] *
                       w->data[((oc * C + ic) * KH + kh) * KW + kw];
              }
          o->data[((n * O + oc) * OH + oh) * OW + ow] = acc;
        }
  return o;
}

static void bwd_conv2d(Tensor *t) {
  Tensor *x = t->in[0], *w = t->in[1];
  int N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
  int O = w->shape[0], KH = w->shape[2], KW = w->shape[3];
  int stride = (int)t->aux[0], pad = (int)t->aux[1];
  int OH = t->shape[2], OW = t->shape[3];
  for (int n = 0; n < N; n++)
    for (int oc = 0; oc < O; oc++)
      for (int oh = 0; oh < OH; oh++)
        for (int ow = 0; ow < OW; ow++) {
          float g = t->grad[((n * O + oc) * OH + oh) * OW + ow];
          if (g == 0.0f) continue;
          for (int ic = 0; ic < C; ic++)
            for (int kh = 0; kh < KH; kh++)
              for (int kw = 0; kw < KW; kw++) {
                int ih = oh * stride + kh - pad, iw = ow * stride + kw - pad;
                if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                float xv = x->data[((n * C + ic) * H + ih) * W + iw];
                grad_of(w)[((oc * C + ic) * KH + kh) * KW + kw] += g * xv;
                grad_of(x)[((n * C + ic) * H + ih) * W + iw] +=
                    g * w->data[((oc * C + ic) * KH + kh) * KW + kw];
              }
        }
}

/* x: (N,C,H,W) -> (N,C,OH,OW), max over KH x KW windows, stride s */
static Tensor *op_pool2d(Tensor *x, int kh, int kw, int stride) {
  int N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
  int OH = (H - kh) / stride + 1, OW = (W - kw) / stride + 1;
  Tensor *ins[1] = { x };
  int shape[4] = { N, C, OH, OW };
  Tensor *o = t_node(K_POOL2D, 1, ins, 4, shape);
  o->aux[0] = kh; o->aux[1] = kw; o->aux[2] = stride;
  int *argmax = malloc(sizeof(int) * o->size);
  o->work = argmax;
  for (int n = 0; n < N; n++)
    for (int c = 0; c < C; c++)
      for (int oh = 0; oh < OH; oh++)
        for (int ow = 0; ow < OW; ow++) {
          float best = -1e30f; int bi = 0;
          for (int i = 0; i < kh; i++)
            for (int j = 0; j < kw; j++) {
              int ih = oh * stride + i, iw = ow * stride + j;
              int idx = ((n * C + c) * H + ih) * W + iw;
              if (x->data[idx] > best) { best = x->data[idx]; bi = idx; }
            }
          o->data[((n * C + c) * OH + oh) * OW + ow] = best;
          argmax[((n * C + c) * OH + oh) * OW + ow] = bi;
        }
  return o;
}

static void bwd_pool2d(Tensor *t) {
  Tensor *x = t->in[0];
  int *argmax = t->work;
  for (int i = 0; i < t->size; i++) grad_of(x)[argmax[i]] += t->grad[i];
}

/* ------------------------------------------------------------------ */
/* losses                                                              */
/* ------------------------------------------------------------------ */

static Tensor *op_mse(Tensor *p, Tensor *tg) {
  Tensor *ins[2] = { p, tg };
  int shape[1] = { 1 };
  Tensor *o = t_node(K_MSE, 2, ins, 1, shape);
  float s = 0.0f;
  for (int i = 0; i < p->size; i++) { float d = p->data[i] - tg->data[i]; s += d * d; }
  o->data[0] = s / p->size;
  return o;
}

static void bwd_mse(Tensor *t) {
  Tensor *p = t->in[0], *tg = t->in[1];
  float scale = 2.0f / p->size;
  for (int i = 0; i < p->size; i++) grad_of(p)[i] += t->grad[0] * (p->data[i] - tg->data[i]) * scale;
}

/* fused softmax + cross-entropy, mean over batch. tg: (N,) ints */
static Tensor *op_ce(Tensor *p, Tensor *tg) {
  Tensor *ins[2] = { p, tg };
  int shape[1] = { 1 };
  Tensor *o = t_node(K_CE, 2, ins, 1, shape);
  int rows = p->shape[0], cols = p->shape[1];
  float s = 0.0f;
  for (int r = 0; r < rows; r++) {
    float m = -1e30f, z = 0.0f;
    for (int c = 0; c < cols; c++) if (p->data[r * cols + c] > m) m = p->data[r * cols + c];
    for (int c = 0; c < cols; c++) z += expf(p->data[r * cols + c] - m);
    int ti = (int)tg->data[r];
    s += (m + logf(z)) - p->data[r * cols + ti];
  }
  o->data[0] = s / rows;
  return o;
}

static void bwd_ce(Tensor *t) {
  Tensor *p = t->in[0], *tg = t->in[1];
  int rows = p->shape[0], cols = p->shape[1];
  float scale = t->grad[0] / rows;
  for (int r = 0; r < rows; r++) {
    float m = -1e30f, z = 0.0f;
    for (int c = 0; c < cols; c++) if (p->data[r * cols + c] > m) m = p->data[r * cols + c];
    for (int c = 0; c < cols; c++) z += expf(p->data[r * cols + c] - m);
    int ti = (int)tg->data[r];
    for (int c = 0; c < cols; c++) {
      float prob = expf(p->data[r * cols + c] - m) / z;
      grad_of(p)[r * cols + c] += scale * (prob - (c == ti ? 1.0f : 0.0f));
    }
  }
}

static int acc_count(Tensor *p, Tensor *tg) {
  int rows = p->shape[0], cols = p->shape[1], hit = 0;
  for (int r = 0; r < rows; r++) {
    int best = 0; float bv = p->data[r * cols];
    for (int c = 1; c < cols; c++) if (p->data[r * cols + c] > bv) { bv = p->data[r * cols + c]; best = c; }
    if (best == (int)tg->data[r]) hit++;
  }
  return hit;
}

/* ------------------------------------------------------------------ */
/* autograd                                                            */
/* ------------------------------------------------------------------ */

static int topo_counter = 1;

static void collect(Tensor *t, Tensor **list, int *n, int cap) {
  if (!t || t->mark == topo_counter) return;
  t->mark = topo_counter;
  for (int i = 0; i < t->n_in; i++) collect(t->in[i], list, n, cap);
  list[(*n)++] = t;
}

static void run_bwd(Tensor *t) {
  if (t->leaf || t->kind == K_NONE) return;
  if (!t->grad) return; /* no gradient flows through this node */
  switch (t->kind) {
    case K_ADD: case K_SUB: case K_MUL: case K_DIV: bwd_binary(t); break;
    case K_SCAL: case K_POW: case K_RELU: case K_SIGMOID: case K_TANH:
    case K_EXP: case K_LOG: case K_SQRT: case K_ABS: case K_NEG: bwd_unary(t); break;
    case K_MM: bwd_mm(t); break;
    case K_SUM: case K_MEAN: bwd_reduce(t); break;
    case K_SOFTMAX: bwd_softmax(t); break;
    case K_TRANSPOSE: bwd_transpose(t); break;
    case K_CONCAT: bwd_concat(t); break;
    case K_SLICE: bwd_slice(t); break;
    case K_DROPOUT: bwd_dropout(t); break;
    case K_LAYERNORM: bwd_layernorm(t); break;
    case K_EMBED: bwd_embed(t); break;
    case K_BIAS: bwd_bias(t); break;
    case K_CONV2D: bwd_conv2d(t); break;
    case K_POOL2D: bwd_pool2d(t); break;
    case K_CE: bwd_ce(t); break;
    case K_MSE: bwd_mse(t); break;
    default: break;
  }
}

static int q_backward_impl(Tensor *loss) {
  static Tensor *list[8192];
  int n = 0;
  topo_counter++;
  /* seed the loss gradient (all elements = 1 -> "sum" semantics for a
     non-scalar; identical to dL/dL=1 for a true scalar loss) */
  for (int i = 0; i < loss->size; i++) grad_of(loss)[i] = 1.0f;
  collect(loss, list, &n, 8192);
  for (int i = n - 1; i >= 0; i--) run_bwd(list[i]);
  return 0;
}

/* ------------------------------------------------------------------ */
/* optimizers (over the registered parameter group)                    */
/* ------------------------------------------------------------------ */

static Tensor **params = NULL;
static int n_params = 0, cap_params = 0;
static float *mom_v = NULL;   /* SGD velocity */
static float *adam_m = NULL, *adam_v = NULL;
static long adam_t = 0;

static void reg_add(Tensor *t) {
  if (n_params == cap_params) {
    cap_params = cap_params ? cap_params * 2 : 64;
    params = realloc(params, cap_params * sizeof(Tensor *));
    mom_v = realloc(mom_v, cap_params * sizeof(float));
    adam_m = realloc(adam_m, cap_params * sizeof(float));
    adam_v = realloc(adam_v, cap_params * sizeof(float));
  }
  params[n_params] = t;
  mom_v[n_params] = 0.0f;
  adam_m[n_params] = 0.0f;
  adam_v[n_params] = 0.0f;
  n_params++;
}

static void reg_clear(void) {
  n_params = 0;
  adam_t = 0;
}

static void zero_params(void) {
  for (int i = 0; i < n_params; i++)
    if (params[i]->grad) memset(params[i]->grad, 0, params[i]->size * sizeof(float));
}

static void sgd_step(float lr, float momentum) {
  for (int i = 0; i < n_params; i++) {
    Tensor *p = params[i];
    if (!p->grad) continue;
    for (int j = 0; j < p->size; j++) {
      float g = p->grad[j];
      mom_v[i] = momentum * mom_v[i] + g;
      p->data[j] -= lr * mom_v[i];
    }
  }
}

static void adam_step(float lr, float b1, float b2, float eps) {
  adam_t++;
  float mh = 1.0f - powf(b1, (float)adam_t);
  float vh = 1.0f - powf(b2, (float)adam_t);
  for (int i = 0; i < n_params; i++) {
    Tensor *p = params[i];
    if (!p->grad) continue;
    for (int j = 0; j < p->size; j++) {
      float g = p->grad[j];
      adam_m[i] = b1 * adam_m[i] + (1.0f - b1) * g;
      adam_v[i] = b2 * adam_v[i] + (1.0f - b2) * g * g;
      float mhat = adam_m[i] / mh, vhat = adam_v[i] / vh;
      p->data[j] -= lr * mhat / (sqrtf(vhat) + eps);
    }
  }
}

/* ------------------------------------------------------------------ */
/* serialization / formatting                                          */
/* ------------------------------------------------------------------ */

static Tensor *from_csv(const char *s, int rows, int cols) {
  Tensor *t = t_alloc(2, (int[]){ rows, cols }, 0);
  const char *p = s;
  for (int i = 0; i < t->size; i++) {
    while (*p && (*p == ',' || *p == ';' || *p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) p++;
    t->data[i] = (float)strtod(p, (char **)&p);
  }
  return t;
}

static int save_tensor(Tensor *t, const char *path) {
  FILE *f = fopen(path, "wb");
  if (!f) return -1;
  fwrite(&t->ndim, sizeof(int), 1, f);
  fwrite(t->shape, sizeof(int), t->ndim, f);
  fwrite(t->data, sizeof(float), t->size, f);
  fclose(f);
  return 0;
}

static Tensor *load_tensor(const char *path, int ndim, const int *shape) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  int saved_ndim, saved_shape[8];
  if (fread(&saved_ndim, sizeof(int), 1, f) != 1) { fclose(f); return NULL; }
  fread(saved_shape, sizeof(int), saved_ndim, f);
  Tensor *t = t_alloc(ndim, shape, 0);
  fread(t->data, sizeof(float), t->size, f);
  fclose(f);
  return t;
}

/* formats a tensor as a compact string; caller frees with q_free_str */
static char *tostr(Tensor *t) {
  /* worst case: ~12 chars per element + brackets */
  size_t cap = t->size * 14 + 64;
  char *out = malloc(cap);
  size_t n = 0;
  n += (size_t)snprintf(out + n, cap - n, "[");
  for (int i = 0; i < t->size; i++) {
    if (i) n += (size_t)snprintf(out + n, cap - n, ", ");
    n += (size_t)snprintf(out + n, cap - n, "%.5g", t->data[i]);
    if (n > cap - 16) break;
  }
  snprintf(out + n, cap - n, "]");
  return out;
}

/* ------------------------------------------------------------------ */
/* the flat ABI (8 x long long args)                                   */
/* ------------------------------------------------------------------ */

typedef long long ll;
static inline float fb(ll x) { uint32_t u = (uint32_t)x; float f; memcpy(&f, &u, 4); return f; }
static inline ll bits(float f) { uint32_t u; memcpy(&u, &f, 4); return (ll)u; }
static inline Tensor *T(ll h) { return (Tensor *)(uintptr_t)h; }
static inline ll H(Tensor *t) { return (ll)(uintptr_t)t; }

ll q_version(ll a, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return 1; }
ll q_device(ll a, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;
#ifdef QUENCH_CUDA
  return 1;
#else
  return 0;
#endif
}
ll q_threads(ll n, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;
  int cores = (int)sysconf(_SC_NPROCESSORS_ONLN);
  if (cores < 1) cores = 1;
  if (n == 0) g_threads = cores > 4 ? 4 : cores;
  else if (n > 0 && n <= 16) g_threads = (int)n;
  return g_threads ? g_threads : (cores > 4 ? 4 : cores);
}
ll q_seed(ll s, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; rng_seed((uint64_t)s); return 0; }

ll q_new(ll n, ll init, ll seed, ll d, ll e, ll f, ll g, ll h) {
  (void)d;(void)e;(void)f;(void)g;(void)h;
  int shape[1] = { (int)n };
  Tensor *t = t_alloc(1, shape, 1);
  uint64_t old = rng_state;
  if (seed > 0) rng_seed((uint64_t)seed);
  for (int i = 0; i < t->size; i++) {
    switch (init) {
      case 1: t->data[i] = 1.0f; break;
      case 2: t->data[i] = rng_uniform(); break;
      case 3: t->data[i] = rng_normal(); break;
      default: t->data[i] = 0.0f; break;
    }
  }
  if (seed > 0) rng_state = old;
  return H(t);
}

ll q_reshape(ll t, ll ndim, ll d0, ll d1, ll d2, ll d3, ll d4, ll d5) {
  (void)d4;(void)d5;
  int sh[8] = { (int)d0, (int)d1, (int)d2, (int)d3 };
  return H(op_reshape(T(t), (int)ndim, sh));
}
ll q_clone(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) {
  (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;
  Tensor *src = T(t);
  Tensor *o = t_alloc(src->ndim, src->shape, 1);
  memcpy(o->data, src->data, src->size * sizeof(float));
  return H(o);
}
ll q_slice(ll t, ll r0, ll r1, ll d, ll e, ll f, ll g, ll h) { (void)d;(void)e;(void)f;(void)g;(void)h; return H(op_slice(T(t), (int)r0, (int)r1)); }
ll q_from_csv(ll s, ll rows, ll cols, ll d, ll e, ll f, ll g, ll h) { (void)d;(void)e;(void)f;(void)g;(void)h; return H(from_csv((const char *)(uintptr_t)s, (int)rows, (int)cols)); }
ll q_save(ll t, ll path, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return save_tensor(T(t), (const char *)(uintptr_t)path); }
ll q_load(ll path, ll ndim, ll d0, ll d1, ll d2, ll d3, ll d4, ll d5) {
  (void)d4;(void)d5;
  int sh[8] = { (int)d0, (int)d1, (int)d2, (int)d3 };
  Tensor *t = load_tensor((const char *)(uintptr_t)path, (int)ndim, sh);
  return t ? H(t) : 0;
}
ll q_tostr(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return (ll)(uintptr_t)tostr(T(t)); }
ll q_free_str(ll p, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; free((void *)(uintptr_t)p); return 0; }
ll q_free(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) {
  (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;
  Tensor *x = T(t);
  if (!x) return 0;
  free(x->data); free(x->grad); free(x->work); free(x);
  return 0;
}
ll q_get(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return bits(T(t)->data[0]); }
ll q_get_at(ll t, ll idx, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return bits(T(t)->data[(int)idx]); }
ll q_set_at(ll t, ll idx, ll v, ll d, ll e, ll f, ll g, ll h) { (void)d;(void)e;(void)f;(void)g;(void)h; T(t)->data[(int)idx] = fb(v); return 0; }
ll q_size(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return T(t)->size; }
ll q_shape(ll t, ll dim, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return (dim >= 0 && dim < T(t)->ndim) ? T(t)->shape[dim] : 0; }
ll q_ndim(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return T(t)->ndim; }

ll q_add(ll a, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_binary(T(a), T(b), K_ADD)); }
ll q_sub(ll a, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_binary(T(a), T(b), K_SUB)); }
ll q_mul(ll a, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_binary(T(a), T(b), K_MUL)); }
ll q_div(ll a, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_binary(T(a), T(b), K_DIV)); }
ll q_scal(ll t, ll s, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_unary(T(t), K_SCAL, fb(s))); }
ll q_pow(ll t, ll s, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_unary(T(t), K_POW, fb(s))); }
ll q_mm(ll a, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_mm(T(a), T(b))); }
ll q_relu(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_unary(T(t), K_RELU, 0)); }
ll q_sigmoid(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_unary(T(t), K_SIGMOID, 0)); }
ll q_tanh(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_unary(T(t), K_TANH, 0)); }
ll q_exp(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_unary(T(t), K_EXP, 0)); }
ll q_log(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_unary(T(t), K_LOG, 0)); }
ll q_sqrt(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_unary(T(t), K_SQRT, 0)); }
ll q_abs(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_unary(T(t), K_ABS, 0)); }
ll q_neg(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_unary(T(t), K_NEG, 0)); }
ll q_sum(ll t, ll axis, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_reduce(T(t), (int)axis, K_SUM)); }
ll q_mean(ll t, ll axis, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_reduce(T(t), (int)axis, K_MEAN)); }
ll q_softmax(ll t, ll axis, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_softmax(T(t), (int)axis)); }
ll q_transpose(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_transpose(T(t))); }
ll q_concat(ll a, ll b, ll axis, ll d, ll e, ll f, ll g, ll h) { (void)d;(void)e;(void)f;(void)g;(void)h; return H(op_concat(T(a), T(b), (int)axis)); }
ll q_dropout(ll t, ll p, ll seed, ll d, ll e, ll f, ll g, ll h) { (void)d;(void)e;(void)f;(void)g;(void)h; return H(op_dropout(T(t), fb(p), (uint64_t)seed)); }
ll q_layernorm(ll t, ll eps, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_layernorm(T(t), fb(eps))); }
ll q_embed(ll idx, ll table, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_embed(T(idx), T(table))); }
ll q_bias(ll x, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_bias(T(x), T(b))); }
ll q_conv2d(ll x, ll w, ll stride, ll pad, ll e, ll f, ll g, ll h) { (void)e;(void)f;(void)g;(void)h; return H(op_conv2d(T(x), T(w), (int)stride, (int)pad)); }
ll q_pool2d(ll x, ll kh, ll kw, ll stride, ll e, ll f, ll g, ll h) { (void)e;(void)f;(void)g;(void)h; return H(op_pool2d(T(x), (int)kh, (int)kw, (int)stride)); }
ll q_mse(ll p, ll t, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_mse(T(p), T(t))); }
ll q_ce(ll p, ll t, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return H(op_ce(T(p), T(t))); }
ll q_acc(ll p, ll t, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return bits((float)acc_count(T(p), T(t)) / T(p)->shape[0]); }
ll q_backward(ll loss, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; return q_backward_impl(T(loss)); }
ll q_grad(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) {
  (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;
  Tensor *src = T(t);
  if (!src->grad) return 0;
  Tensor *o = t_alloc(src->ndim, src->shape, 0);
  memcpy(o->data, src->grad, src->size * sizeof(float));
  return H(o);
}
ll q_zero_grad(ll a, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; zero_params(); return 0; }
ll q_reg_clear(ll a, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; reg_clear(); return 0; }
ll q_reg_add(ll t, ll b, ll c, ll d, ll e, ll f, ll g, ll h) { (void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h; reg_add(T(t)); return 0; }
ll q_sgd(ll lr, ll mom, ll c, ll d, ll e, ll f, ll g, ll h) { (void)c;(void)d;(void)e;(void)f;(void)g;(void)h; sgd_step(fb(lr), fb(mom)); return 0; }
ll q_adam(ll lr, ll b1, ll b2, ll eps, ll e, ll f, ll g, ll h) { (void)e;(void)f;(void)g;(void)h; adam_step(fb(lr), fb(b1), fb(b2), fb(eps)); return 0; }
ll q_bench_mm(ll m, ll n, ll k, ll reps, ll e, ll f, ll g, ll h) {
  (void)e;(void)f;(void)g;(void)h;
  int M = (int)m, N = (int)n, K = (int)k;
  float *A = malloc(sizeof(float) * M * K), *B = malloc(sizeof(float) * K * N), *C = malloc(sizeof(float) * M * N);
  for (int i = 0; i < M * K; i++) A[i] = rng_uniform();
  for (int i = 0; i < K * N; i++) B[i] = rng_uniform();
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  for (int r = 0; r < (int)reps; r++) mm(C, A, B, M, N, K, 0, 0);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / reps;
  free(A); free(B); free(C);
  return (ll)us;
}
