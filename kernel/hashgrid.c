/*
 * Inference kernel for a 2-D hash-encoded neural field: (x, y) -> RGB.
 *
 * Reads a model exported by ingp/export.py, evaluates it at the centre of every pixel of a
 * width x height image, and writes a binary PPM. Rows are evaluated in parallel with OpenMP.
 *
 *   gcc -O3 -march=native -fopenmp -o hashgrid hashgrid.c -lm
 *   ./hashgrid model.bin out.ppm 1280 854 [repeats]
 *
 * Prints one line: pixels, threads, best seconds over the repeats, megapixels per second.
 *
 * The arithmetic mirrors ingp/encoding.py and ingp/field.py exactly: same vertex indexing, same
 * hash, same interpolation order, 32-bit floats. tests/test_kernel.py checks the two agree.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAGIC 0x50474E49u /* "INGP" */
#define MAX_LEVELS 32
#define MAX_LAYERS 8
#define MAX_WIDTH 512

typedef struct {
    int32_t resolution, rows, dense;
    float *table; /* rows * features */
} Level;

typedef struct {
    int32_t in, out;
    float *weight;      /* in * out, transposed on load: weight[i * out + o] */
    float *weight_rows; /* out * in, as exported: weight_rows[o * in + i] */
    float *bias;   /* out */
} Layer;

typedef struct {
    int32_t levels, features, table_size, n_layers, interpolate;
    Level level[MAX_LEVELS];
    Layer layer[MAX_LAYERS];
} Model;

static void die(const char *message) {
    fprintf(stderr, "hashgrid: %s\n", message);
    exit(1);
}

static void read_exact(void *dst, size_t size, size_t count, FILE *f) {
    if (fread(dst, size, count, f) != count) die("model file is truncated");
}

static float *read_floats(size_t count, FILE *f) {
    float *p = malloc(count * sizeof(float));
    if (!p) die("out of memory");
    read_exact(p, sizeof(float), count, f);
    return p;
}

static Model load_model(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open model file");
    uint32_t magic;
    int32_t dim;
    Model m;
    read_exact(&magic, 4, 1, f);
    if (magic != MAGIC) die("not a model file (bad magic number)");
    read_exact(&dim, 4, 1, f);
    if (dim != 2) die("this kernel evaluates 2-D fields only");
    read_exact(&m.levels, 4, 1, f);
    read_exact(&m.features, 4, 1, f);
    read_exact(&m.table_size, 4, 1, f);
    read_exact(&m.n_layers, 4, 1, f);
    read_exact(&m.interpolate, 4, 1, f);
    if (m.levels < 1 || m.levels > MAX_LEVELS || m.n_layers < 1 || m.n_layers > MAX_LAYERS) die("unsupported model shape");
    for (int l = 0; l < m.levels; l++) {
        Level *lv = &m.level[l];
        read_exact(&lv->resolution, 4, 1, f);
        read_exact(&lv->rows, 4, 1, f);
        read_exact(&lv->dense, 4, 1, f);
        lv->table = read_floats((size_t)lv->rows * m.features, f);
    }
    for (int k = 0; k < m.n_layers; k++) {
        Layer *ly = &m.layer[k];
        read_exact(&ly->in, 4, 1, f);
        read_exact(&ly->out, 4, 1, f);
        if (ly->in > MAX_WIDTH || ly->out > MAX_WIDTH) die("layer too wide");
        float *row_major = read_floats((size_t)ly->in * ly->out, f); /* as exported: [o * in + i] */
        ly->weight = malloc((size_t)ly->in * ly->out * sizeof(float));
        if (!ly->weight) die("out of memory");
        for (int o = 0; o < ly->out; o++)
            for (int i = 0; i < ly->in; i++) ly->weight[(size_t)i * ly->out + o] = row_major[(size_t)o * ly->in + i];
        ly->weight_rows = row_major;
        ly->bias = read_floats((size_t)ly->out, f);
    }
    fclose(f);
    return m;
}

/* Table row of the grid vertex (vx, vy): direct index on dense levels, spatial hash otherwise. */
static inline uint32_t vertex_row(const Model *m, const Level *lv, int64_t vx, int64_t vy) {
    if (lv->dense) return (uint32_t)(vx + vy * (int64_t)(lv->resolution + 1));
    uint64_t h = (uint64_t)vx ^ ((uint64_t)vy * 2654435761ull);
    return (uint32_t)(h & (uint64_t)(m->table_size - 1));
}

static void encode(const Model *m, float x, float y, float *out) {
    const int F = m->features;
    for (int l = 0; l < m->levels; l++) {
        const Level *lv = &m->level[l];
        const float res = (float)lv->resolution, px = x * res, py = y * res;
        float *dst = out + l * F;
        if (!m->interpolate) {
            int64_t vx = (int64_t)nearbyintf(px), vy = (int64_t)nearbyintf(py);
            if (vx > lv->resolution) vx = lv->resolution;
            if (vy > lv->resolution) vy = lv->resolution;
            memcpy(dst, lv->table + (size_t)vertex_row(m, lv, vx, vy) * F, F * sizeof(float));
            continue;
        }
        float bx = floorf(px), by = floorf(py);
        if (bx > res - 1) bx = res - 1;
        if (by > res - 1) by = res - 1;
        const float fx = px - bx, fy = py - by;
        const int64_t ix = (int64_t)bx, iy = (int64_t)by;
        const float w[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
        const float *row[4] = {
            lv->table + (size_t)vertex_row(m, lv, ix, iy) * F,
            lv->table + (size_t)vertex_row(m, lv, ix + 1, iy) * F,
            lv->table + (size_t)vertex_row(m, lv, ix, iy + 1) * F,
            lv->table + (size_t)vertex_row(m, lv, ix + 1, iy + 1) * F,
        };
        for (int k = 0; k < F; k++) dst[k] = row[0][k] * w[0] + row[1][k] * w[1] + row[2][k] * w[2] + row[3][k] * w[3];
    }
}

/*
 * The MLP, one layer at a time, in two forms that compute the same thing.
 *
 * Default: weights are stored transposed (weight[i * out + o]) and the inner loop adds one input's
 * contribution to every output, dst[o] += w[o] * x. Each output has its own accumulator, so the compiler
 * can vectorise the loop without being allowed to reorder a floating-point sum. Inputs that are exactly
 * zero after ReLU are skipped.
 *
 * With -DTEXTBOOK_MLP: for each output, sum over the inputs (reading the weights row by row, so memory
 * access is just as sequential). That is one running sum per output which the compiler must keep in
 * order, so it stays scalar. It is kept so the benchmark can show the difference.
 */
static void mlp(const Model *m, const float *input, float *out) {
    float a[MAX_WIDTH], b[MAX_WIDTH];
    const float *src = input;
    for (int k = 0; k < m->n_layers; k++) {
        const Layer *ly = &m->layer[k];
        float *restrict dst = (k % 2 == 0) ? a : b;
        const int n_out = ly->out;
#ifdef TEXTBOOK_MLP
        for (int o = 0; o < n_out; o++) {
            float s = ly->bias[o];
            const float *w = ly->weight_rows + (size_t)o * ly->in;
            for (int i = 0; i < ly->in; i++) s += w[i] * src[i];
            dst[o] = s;
        }
#else
        memcpy(dst, ly->bias, n_out * sizeof(float));
        for (int i = 0; i < ly->in; i++) {
            const float x = src[i];
            if (x == 0.0f) continue;
            const float *restrict w = ly->weight + (size_t)i * n_out;
            for (int o = 0; o < n_out; o++) dst[o] += w[o] * x;
        }
#endif
        if (k != m->n_layers - 1)
            for (int o = 0; o < n_out; o++) dst[o] = dst[o] > 0 ? dst[o] : 0;
        src = dst;
    }
    memcpy(out, src, m->layer[m->n_layers - 1].out * sizeof(float));
}

static void render(const Model *m, int width, int height, unsigned char *pixels) {
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < height; row++) {
        float features[MAX_LEVELS * 8], rgb[MAX_WIDTH];
        const float y = (row + 0.5f) / height;
        for (int col = 0; col < width; col++) {
            encode(m, (col + 0.5f) / width, y, features);
            mlp(m, features, rgb);
            for (int c = 0; c < 3; c++) {
                float v = rgb[c] < 0 ? 0 : (rgb[c] > 1 ? 1 : rgb[c]);
                pixels[((size_t)row * width + col) * 3 + c] = (unsigned char)nearbyintf(v * 255.0f);
            }
        }
    }
}

static double now(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

int main(int argc, char **argv) {
    if (argc < 5) die("usage: hashgrid model.bin out.ppm width height [repeats]");
    const int width = atoi(argv[3]), height = atoi(argv[4]), repeats = argc > 5 ? atoi(argv[5]) : 1;
    if (width < 1 || height < 1 || repeats < 1) die("width, height and repeats must be positive");
    Model m = load_model(argv[1]);
    if (m.features > 8) die("at most 8 features per level");
    if (m.layer[m.n_layers - 1].out != 3) die("the field must output 3 channels");
    unsigned char *pixels = malloc((size_t)width * height * 3);
    if (!pixels) die("out of memory");
    double best = 1e30;
    for (int r = 0; r < repeats; r++) {
        const double t0 = now();
        render(&m, width, height, pixels);
        const double dt = now() - t0;
        if (dt < best) best = dt;
    }
    FILE *f = fopen(argv[2], "wb");
    if (!f) die("cannot open output file");
    fprintf(f, "P6\n%d %d\n255\n", width, height);
    fwrite(pixels, 1, (size_t)width * height * 3, f);
    fclose(f);
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    printf("pixels=%ld threads=%d seconds=%.6f mpix_per_s=%.3f\n", (long)width * height, threads, best, width * (double)height / best / 1e6);
    return 0;
}
