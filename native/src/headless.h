// Scene settings, frame buffers, system info, and headless CLI modes (--benchmark, --snapshot, --render).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "nvrtc_tracer.h"

#define CUDA_CHECK(call)                                                                                 \
  do {                                                                                                   \
    cudaError_t err_ = (call);                                                                           \
    if (err_ != cudaSuccess) {                                                                           \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
      std::exit(1);                                                                                      \
    }                                                                                                    \
  } while (0)

namespace rm_app {

constexpr double PI = 3.14159265358979323846;

enum class Sky { Stars, Grid, None };

struct Settings {
  std::string spacetime = "kerr";
  std::map<std::string, std::vector<double>> params;  // per metric, in declaration order
  double render_scale = 1.0;
  int max_steps = 300;
  double step_fraction = 0.03;
  bool disk = true;
  Sky sky = Sky::Stars;
  bool redshift = false;
  double exposure = 0.55;
  double disk_temp = 4500;
  double cam_radius = 26;  // in units of the metric's length scale
  double cam_yaw = 0.0;
  double cam_pitch = 0.1;
  double fov_degrees = 45;
  Precision precision = Precision::Float;
  int block_x = 16, block_y = 16;
};

inline const char* sky_name(Sky s) { return s == Sky::Stars ? "stars" : s == Sky::Grid ? "grid" : "none"; }


struct RayStats {
  double mean_steps = 0, p95_steps = 0;
  double fate_fraction[4] = {0, 0, 0, 0};  // escaped, captured, disk, unfinished
};


/** Device buffers for one resolution. */
struct FrameBuffers {
  int w = 0, h = 0;
  float* hdr = nullptr;
  unsigned* steps = nullptr;
  unsigned char* fate = nullptr;
  unsigned* rgba = nullptr;  // only for headless output

  void resize(int nw, int nh, bool with_rgba) {
    if (nw == w && nh == h && (rgba != nullptr) == with_rgba) return;
    release();
    w = nw;
    h = nh;
    size_t n = size_t(w) * h;
    CUDA_CHECK(cudaMalloc(&hdr, n * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&steps, n * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&fate, n));
    if (with_rgba) CUDA_CHECK(cudaMalloc(&rgba, n * sizeof(unsigned)));
  }
  void release() {
    cudaFree(hdr);
    cudaFree(steps);
    cudaFree(fate);
    cudaFree(rgba);
    hdr = nullptr;
    steps = nullptr;
    fate = nullptr;
    rgba = nullptr;
  }
};


struct SystemInfo {
  std::string gpu, arch, driver;
  int cuda_driver = 0, cuda_runtime = 0, nvrtc_major = 0, nvrtc_minor = 0;
  size_t vram_mb = 0;
};


const CatalogEntry* find_metric(const std::vector<CatalogEntry>& catalog, const std::string& id);
std::vector<double>& params_for(Settings& s, const CatalogEntry& m);
bool build_uniforms(NvrtcTracer& tracer, Settings& s, const CatalogEntry& m, int w, int h, double time, rm::FrameUniforms& u);
std::string scene_readout(Settings& s, const CatalogEntry& m, int w, int h);
RayStats ray_stats(const unsigned* d_steps, const unsigned char* d_fate, size_t n);
bool write_png(const std::string& path, const unsigned* d_rgba, int w, int h);
bool write_png_rgba(const std::string& path, int w, int h, const unsigned char* rgba, bool flip_y = false);
SystemInfo system_info(const NvrtcTracer& tracer);
std::string cuda_version(int v);

int run_benchmark(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, Settings base, const std::string& out_path);
int run_snapshot(NvrtcTracer& tracer, const CatalogEntry& m, Settings s, int w, int h, const std::string& path);
int run_render(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, Settings s, const std::string& scene_path,
               const std::string& out, int w_override, int h_override, int frames);

}  // namespace rm_app
