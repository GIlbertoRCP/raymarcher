// Headless CLI modes (--benchmark, --snapshot, --render), scene settings, and device buffers.

#include "headless.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include <nvml.h>
#include <nvrtc.h>

#include "rm/json.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace rm_app {

const CatalogEntry* find_metric(const std::vector<CatalogEntry>& catalog, const std::string& id) {
  for (const CatalogEntry& e : catalog)
    if (e.id == id) return &e;
  return nullptr;
}

std::vector<double>& params_for(Settings& s, const CatalogEntry& m) {
  auto it = s.params.find(m.id);
  if (it == s.params.end()) {
    std::vector<double> defaults;
    for (const ParamInfo& p : m.params) defaults.push_back(p.value);
    it = s.params.emplace(m.id, defaults).first;
  }
  return it->second;
}

/** tan of half the vertical field of view; the setting applies to the narrower side (uniforms.ts). */
double vertical_tan(double fov_degrees, double aspect) {
  return std::tan(fov_degrees * PI / 360.0) / std::min(1.0, aspect);
}

/** Builds the frame uniforms; returns false (and leaves u unchanged) when no static camera exists. */
bool build_uniforms(NvrtcTracer& tracer, Settings& s, const CatalogEntry& m, int w, int h, double time,
                    rm::FrameUniforms& u) {
  std::vector<double>& p = params_for(s, m);
  double params[rm::MAX_PARAMS] = {};
  std::copy(p.begin(), p.end(), params);
  rm::CameraFrame cam = tracer.camera(params, s.cam_radius, s.cam_yaw, s.cam_pitch);
  if (!cam.ok) return false;
  u.cam = cam;
  std::copy(params, params + rm::MAX_PARAMS, u.params);
  u.time = time;
  u.fov_scale = vertical_tan(s.fov_degrees, double(w) / h);
  u.step_fraction = s.step_fraction;
  u.escape_radius = std::max(2 * s.cam_radius, 60.0) * cam.length_scale;
  u.exposure = s.exposure;
  u.disk_temp = s.disk_temp;
  u.width = w;
  u.height = h;
  u.max_steps = s.max_steps;
  u.flags = (s.disk ? rm::FLAG_DISK : 0u) | (s.sky == Sky::Grid ? rm::FLAG_GRID : 0u) |
            (s.sky == Sky::Stars ? rm::FLAG_STARS : 0u) | (s.redshift ? rm::FLAG_REDSHIFT : 0u);
  return true;
}

/** One line with every scene parameter, comparable with the web app's settings. */
std::string scene_readout(Settings& s, const CatalogEntry& m, int w, int h) {
  std::string out = m.id;
  const std::vector<double>& p = params_for(s, m);
  char buf[512];
  for (size_t i = 0; i < m.params.size(); i++) {
    std::snprintf(buf, sizeof buf, " %s=%.3f", m.params[i].name.c_str(), p[i]);
    out += buf;
  }
  std::snprintf(buf, sizeof buf,
                "\ncamera r=%.2f M  yaw=%.2f deg  pitch=%.2f deg  fov=%.0f deg"
                "\nRK4 max steps=%d  step fraction=%.3f"
                "\ndisk=%s  sky=%s  redshift=%s  exposure=%.2f  disk temp=%.0f K"
                "\nimage %dx%d  %s",
                s.cam_radius, s.cam_yaw * 180 / PI, s.cam_pitch * 180 / PI, s.fov_degrees, s.max_steps,
                s.step_fraction, s.disk ? "on" : "off", sky_name(s.sky), s.redshift ? "on" : "off", s.exposure,
                s.disk_temp, w, h, s.precision == Precision::Double ? "fp64" : "fp32");
  return out + buf;
}


RayStats ray_stats(const unsigned* d_steps, const unsigned char* d_fate, size_t n) {
  std::vector<unsigned> steps(n);
  std::vector<unsigned char> fate(n);
  CUDA_CHECK(cudaMemcpy(steps.data(), d_steps, n * sizeof(unsigned), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(fate.data(), d_fate, n, cudaMemcpyDeviceToHost));
  RayStats r;
  r.mean_steps = std::accumulate(steps.begin(), steps.end(), 0.0) / double(n);
  std::nth_element(steps.begin(), steps.begin() + n * 95 / 100, steps.end());
  r.p95_steps = steps[n * 95 / 100];
  for (unsigned char f : fate) r.fate_fraction[std::min<int>(f, 3)] += 1.0 / double(n);
  return r;
}


bool write_png(const std::string& path, const unsigned* d_rgba, int w, int h) {
  std::vector<unsigned> px(size_t(w) * h);
  CUDA_CHECK(cudaMemcpy(px.data(), d_rgba, px.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
  return stbi_write_png(path.c_str(), w, h, 4, px.data(), w * 4) != 0;
}


bool write_png_rgba(const std::string& path, int w, int h, const unsigned char* rgba, bool flip_y) {
  stbi_flip_vertically_on_write(flip_y ? 1 : 0);
  const bool ok = stbi_write_png(path.c_str(), w, h, 4, rgba, w * 4) != 0;
  stbi_flip_vertically_on_write(0);
  return ok;
}

SystemInfo system_info(const NvrtcTracer& tracer) {
  SystemInfo s;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  s.gpu = prop.name;
  s.vram_mb = prop.totalGlobalMem / (1024 * 1024);
  s.arch = tracer.device_arch();
  cudaDriverGetVersion(&s.cuda_driver);
  cudaRuntimeGetVersion(&s.cuda_runtime);
  nvrtcVersion(&s.nvrtc_major, &s.nvrtc_minor);
  char version[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE] = "unknown";
  if (nvmlInit() == NVML_SUCCESS) {
    nvmlSystemGetDriverVersion(version, sizeof version);
    nvmlShutdown();
  }
  s.driver = version;
  return s;
}

std::string cuda_version(int v) { return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10); }

// --- Headless modes ---------------------------------------------------------------------

struct Timing {
  double median_ms, min_ms, max_ms;
};

Timing time_frames(NvrtcTracer& tracer, const rm::FrameUniforms& u, FrameBuffers& fb, int frames, int bx, int by) {
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  tracer.trace(u, fb.hdr, fb.steps, fb.fate, nullptr, bx, by);  // warm-up
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<double> ms;
  for (int i = 0; i < frames; i++) {
    CUDA_CHECK(cudaEventRecord(a));
    tracer.trace(u, fb.hdr, fb.steps, fb.fate, nullptr, bx, by);
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float t = 0;
    CUDA_CHECK(cudaEventElapsedTime(&t, a, b));
    ms.push_back(t);
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  std::sort(ms.begin(), ms.end());
  return {ms[ms.size() / 2], ms.front(), ms.back()};
}

/**
 * SIMT lane efficiency of the trace kernel for one frame: useful RK4 steps
 * divided by 32 x (the longest ray in each warp), summed over warps. A warp
 * runs until its longest ray finishes, so rays that end early leave lanes idle.
 */
double lane_efficiency(const unsigned* d_steps, int w, int h, int bx, int by) {
  std::vector<unsigned> steps(size_t(w) * h);
  CUDA_CHECK(cudaMemcpy(steps.data(), d_steps, steps.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
  double useful = 0, issued = 0;
  const int threads = bx * by;
  for (int y0 = 0; y0 < h; y0 += by) {
    for (int x0 = 0; x0 < w; x0 += bx) {
      for (int warp = 0; warp * 32 < threads; warp++) {
        unsigned longest = 0;
        for (int lane = 0; lane < 32; lane++) {
          const int t = warp * 32 + lane;
          const int x = x0 + t % bx, y = y0 + t / bx;
          if (t >= threads || x >= w || y >= h) continue;
          const unsigned s = steps[size_t(y) * w + x];
          useful += s;
          longest = std::max(longest, s);
        }
        issued += 32.0 * longest;
      }
    }
  }
  return issued > 0 ? useful / issued : 1;
}

int run_benchmark(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, Settings base, const std::string& out_path) {
  const SystemInfo sys = system_info(tracer);
  struct Res {
    const char* name;
    int w, h;
  };
  const Res resolutions[] = {{"1080p", 1920, 1080}, {"1440p", 2560, 1440}, {"4K", 3840, 2160}};
  const int blocks[][2] = {{16, 16}, {32, 8}, {8, 8}};
  const char* extra_flags = std::getenv("RM_NVRTC_FLAGS");

  std::printf("Benchmark on %s (%s), driver %s, CUDA driver %s, NVRTC %d.%d%s%s\n", sys.gpu.c_str(), sys.arch.c_str(),
              sys.driver.c_str(), cuda_version(sys.cuda_driver).c_str(), sys.nvrtc_major, sys.nvrtc_minor,
              extra_flags ? ", extra NVRTC flags: " : "", extra_flags ? extra_flags : "");
  std::printf("Scene: web defaults (camera r = %.0f M, yaw %.2f, pitch %.2f, fov %.0f deg, max %d steps, step fraction %.3f, disk on, stars)\n",
              base.cam_radius, base.cam_yaw, base.cam_pitch, base.fov_degrees, base.max_steps, base.step_fraction);
  std::printf(" Metric        | Prec Integ | Res   | Block | Trace ms (min-max)        | Mrays/s | Steps mean/p95 | Lanes | Regs Occ\n");

  std::FILE* json = std::fopen(out_path.c_str(), "w");
  if (!json) {
    std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
    return 1;
  }
  std::fprintf(json,
               "{\n  \"description\": \"NVRTC tracer (native/kernels/tracer.cu) on generated metrics, run via `raymarcher --benchmark`. "
               "Trace-kernel time only, measured with CUDA events: median of the timed frames after one warm-up frame. The kernel also writes per-pixel steps and fate buffers. "
               "lane_efficiency = useful steps / (32 x longest ray per warp), from the per-pixel step counts. occupancy = theoretical, from the register count (cuOccupancyMaxActiveBlocksPerMultiprocessor).\",\n");
  std::fprintf(json, "  \"hardware\": {\"gpu\": \"%s\", \"arch\": \"%s\", \"vram_mb\": %zu},\n", sys.gpu.c_str(), sys.arch.c_str(), sys.vram_mb);
  std::fprintf(json, "  \"software\": {\"driver\": \"%s\", \"cuda_driver_api\": \"%s\", \"cuda_runtime\": \"%s\", \"nvrtc\": \"%d.%d\", \"nvrtc_extra_flags\": \"%s\"},\n",
               sys.driver.c_str(), cuda_version(sys.cuda_driver).c_str(), cuda_version(sys.cuda_runtime).c_str(), sys.nvrtc_major,
               sys.nvrtc_minor, extra_flags ? extra_flags : "");
  std::fprintf(json,
               "  \"scene\": {\"source\": \"web/src/settings.ts defaults\", \"camera_radius_M\": %.3f, \"camera_yaw_rad\": %.4f, \"camera_pitch_rad\": %.4f, "
               "\"fov_degrees\": %.1f, \"max_steps\": %d, \"step_fraction\": %.4f, "
               "\"disk\": true, \"sky\": \"stars\", \"redshift\": false, \"time_s\": 0, \"params\": \"catalog defaults\"},\n",
               base.cam_radius, base.cam_yaw, base.cam_pitch, base.fov_degrees, base.max_steps, base.step_fraction);
  std::fprintf(json, "  \"runs\": [\n");

  FrameBuffers fb;
  bool first = true;
  auto run = [&](const CatalogEntry& m, Precision prec, bool rk45, const Res& res, int bx, int by, int frames) {
    Settings s = base;
    s.precision = prec;
    ModuleOptions options;
    options.rk45 = rk45;
    if (!tracer.select(m, prec, options)) {
      std::fprintf(stderr, "%s\n", tracer.error().c_str());
      std::exit(1);
    }
    const double compile_ms = tracer.last_compile_ms();
    fb.resize(res.w, res.h, false);
    rm::FrameUniforms u{};
    if (!build_uniforms(tracer, s, m, res.w, res.h, 0.0, u)) {
      std::fprintf(stderr, "%s: no static camera at r = %.1f\n", m.id.c_str(), s.cam_radius);
      std::exit(1);
    }
    if (rk45) {
      u.rtol = 1e-10;
      u.max_steps = 200000;
    }
    const Timing t = time_frames(tracer, u, fb, frames, bx, by);
    const RayStats st = ray_stats(fb.steps, fb.fate, size_t(res.w) * res.h);
    const double lanes = lane_efficiency(fb.steps, res.w, res.h, bx, by);
    const KernelInfo k = tracer.trace_kernel_info(bx * by);
    const double mrays = res.w * double(res.h) / (t.median_ms * 1e3);
    const char* pname = prec == Precision::Double ? "fp64" : "fp32";
    const char* iname = rk45 ? "RK45" : "RK4 ";
    std::printf(" %-13s | %s %s | %-5s | %2dx%-2d | %9.3f (%.3f-%.3f) | %7.1f | %5.1f / %4.0f   | %4.0f%% | %3d %3.0f%%\n",
                m.id.c_str(), pname, iname, res.name, bx, by, t.median_ms, t.min_ms, t.max_ms, mrays, st.mean_steps,
                st.p95_steps, 100 * lanes, k.registers, 100 * k.occupancy);
    std::fprintf(json,
                 "%s    {\"metric\": \"%s\", \"precision\": \"%s\", \"integrator\": \"%s\", \"resolution\": \"%s\", \"width\": %d, \"height\": %d, \"block\": [%d, %d], "
                 "\"frames\": %d, \"trace_ms_median\": %.4f, \"trace_ms_min\": %.4f, \"trace_ms_max\": %.4f, \"mrays_per_s\": %.2f, "
                 "\"steps_mean\": %.2f, \"steps_p95\": %.0f, \"lane_efficiency\": %.4f, \"registers\": %d, \"local_bytes\": %d, \"occupancy\": %.4f, "
                 "\"fate\": {\"escaped\": %.5f, \"captured\": %.5f, \"disk\": %.5f, \"unfinished\": %.5f}%s%s}",
                 first ? "" : ",\n", m.id.c_str(), pname, rk45 ? "RK45 rtol 1e-10" : "RK4", res.name, res.w, res.h, bx, by, frames,
                 t.median_ms, t.min_ms, t.max_ms, mrays, st.mean_steps, st.p95_steps, lanes, k.registers, k.local_bytes, k.occupancy,
                 st.fate_fraction[0], st.fate_fraction[1], st.fate_fraction[2], st.fate_fraction[3],
                 rk45 ? ", \"max_steps\": 200000" : "",
                 compile_ms > 0 ? (std::string(", \"nvrtc_compile_ms\": ") + std::to_string(compile_ms)).c_str() : "");
    first = false;
  };

  for (const CatalogEntry& m : catalog)
    for (const Res& res : resolutions)
      for (const auto& b : blocks) run(m, Precision::Float, false, res, b[0], b[1], 20);
  // Reference paths in fp64 (the 3070 runs double at 1/64 of the float rate), 1080p only.
  for (const CatalogEntry& m : catalog) run(m, Precision::Double, false, resolutions[0], 16, 16, 3);
  for (const CatalogEntry& m : catalog) run(m, Precision::Double, true, resolutions[0], 16, 16, 3);

  std::fprintf(json, "\n  ]\n}\n");
  std::fclose(json);
  fb.release();
  std::printf("Wrote %s\n", out_path.c_str());
  return 0;
}

int run_snapshot(NvrtcTracer& tracer, const CatalogEntry& m, Settings s, int w, int h, const std::string& path) {
  if (!tracer.select(m, s.precision)) {
    std::fprintf(stderr, "%s\n", tracer.error().c_str());
    return 1;
  }
  std::printf("NVRTC compile: %.0f ms\n", tracer.last_compile_ms());
  FrameBuffers fb;
  fb.resize(w, h, true);
  rm::FrameUniforms u{};
  if (!build_uniforms(tracer, s, m, w, h, 0.0, u)) {
    std::fprintf(stderr, "No static observer at the camera position.\n");
    return 1;
  }
  Timing t = time_frames(tracer, u, fb, 5, s.block_x, s.block_y);
  tracer.composite(fb.hdr, w, h, float(s.exposure), fb.rgba, false);
  RayStats st = ray_stats(fb.steps, fb.fate, size_t(w) * h);
  const bool ok = write_png(path, fb.rgba, w, h);
  std::printf("%s\n", scene_readout(s, m, w, h).c_str());
  std::printf("trace %.3f ms (median of 5) | steps mean %.1f, p95 %.0f | captured %.2f%%, disk %.2f%%, escaped %.2f%%, unfinished %.2f%%\n",
              t.median_ms, st.mean_steps, st.p95_steps, 100 * st.fate_fraction[1], 100 * st.fate_fraction[2],
              100 * st.fate_fraction[0], 100 * st.fate_fraction[3]);
  std::printf("%s %s\n", ok ? "Wrote" : "FAILED to write", path.c_str());
  fb.release();
  return ok ? 0 : 1;
}

/** Settings, size and time from a scene file (scenes/*.json, web/src/scene-file.ts). */
struct LoadedScene {
  std::string name;
  const CatalogEntry* metric;
  int width, height;
  double time;
};

LoadedScene load_scene(const std::string& path, const std::vector<CatalogEntry>& catalog, Settings& s) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  const rm::json::Value j = rm::json::parse(ss.str());
  LoadedScene scene;
  scene.name = j["name"].str();
  scene.metric = find_metric(catalog, j["spacetime"].str());
  if (!scene.metric) throw std::runtime_error("unknown spacetime " + j["spacetime"].str());
  std::vector<double> params;
  for (const ParamInfo& p : scene.metric->params) params.push_back(j["params"].has(p.name) ? j["params"][p.name].num() : p.value);
  for (const auto& [key, value] : j["params"].o) {
    (void)value;
    bool known = false;
    for (const ParamInfo& p : scene.metric->params) known = known || p.name == key;
    if (!known) throw std::runtime_error(scene.metric->id + " has no parameter " + key);
  }
  s.spacetime = scene.metric->id;
  s.params[scene.metric->id] = params;
  s.cam_radius = j["camera"]["radius"].num();
  s.cam_yaw = j["camera"]["yaw"].num();
  s.cam_pitch = j["camera"]["pitch"].num();
  s.fov_degrees = j["camera"]["fovDegrees"].num();
  scene.width = int(j["resolution"][0].num());
  scene.height = int(j["resolution"][1].num());
  const std::string sky = j["sky"].str();
  s.sky = sky == "grid" ? Sky::Grid : sky == "none" ? Sky::None : Sky::Stars;
  s.disk = j["disk"].b;
  s.redshift = j["redshift"].b;
  s.exposure = j["exposure"].num();
  s.disk_temp = j["diskTemp"].num();
  scene.time = j.has("time") ? j["time"].num() : 0.0;
  if (j["integrator"]["method"].str() != "rk4") throw std::runtime_error("only the rk4 integrator is implemented");
  s.max_steps = int(j["integrator"]["maxSteps"].num());
  s.step_fraction = j["integrator"]["stepFraction"].num();
  return scene;
}

template <typename T>
bool write_raw(const std::string& path, const T* d_src, size_t n) {
  std::vector<T> host(n);
  CUDA_CHECK(cudaMemcpy(host.data(), d_src, n * sizeof(T), cudaMemcpyDeviceToHost));
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(host.data()), std::streamsize(n * sizeof(T)));
  return bool(f);
}

/**
 * Headless render of a scene file. Writes, for the prefix <out>:
 *   <out>.hdr.f32    linear RGB, float32, rows top to bottom
 *   <out>.fate.u8    rm::RayFate per pixel (0 escaped, 1 captured, 2 disk, 3 unfinished)
 *   <out>.steps.u16  RK4 steps per pixel
 *   <out>.drift.f32  |H| / p_t^2 at the end of each ray
 *   <out>.png        the displayed image (bloom, tone mapping, grading)
 *   <out>.json       scene, hardware, timing and summary statistics
 */
int run_render(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, Settings s, const std::string& scene_path,
               const std::string& out, int size_w, int size_h, int frames) {
  const LoadedScene scene = load_scene(scene_path, catalog, s);
  const int w = size_w > 0 ? size_w : scene.width, h = size_h > 0 ? size_h : scene.height;
  const size_t n = size_t(w) * h;
  if (!tracer.select(*scene.metric, s.precision)) {
    std::fprintf(stderr, "%s\n", tracer.error().c_str());
    return 1;
  }
  FrameBuffers fb;
  fb.resize(w, h, true);
  float* d_drift = nullptr;
  CUDA_CHECK(cudaMalloc(&d_drift, n * sizeof(float)));
  rm::FrameUniforms u{};
  if (!build_uniforms(tracer, s, *scene.metric, w, h, scene.time, u)) {
    std::fprintf(stderr, "%s: no static observer at the camera position\n", scene.name.c_str());
    return 1;
  }
  Timing t = time_frames(tracer, u, fb, frames, s.block_x, s.block_y);
  tracer.trace(u, fb.hdr, fb.steps, fb.fate, d_drift, s.block_x, s.block_y);
  tracer.composite(fb.hdr, w, h, float(s.exposure), fb.rgba, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  const RayStats st = ray_stats(fb.steps, fb.fate, n);

  std::filesystem::path prefix(out);
  if (prefix.has_parent_path()) std::filesystem::create_directories(prefix.parent_path());
  std::vector<float> rgba(n * 4);
  CUDA_CHECK(cudaMemcpy(rgba.data(), fb.hdr, rgba.size() * sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<float> rgb(n * 3);
  for (size_t i = 0; i < n; i++)
    for (int c = 0; c < 3; c++) rgb[3 * i + c] = rgba[4 * i + c];
  std::ofstream(out + ".hdr.f32", std::ios::binary).write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size() * sizeof(float)));
  std::vector<unsigned> steps32(n);
  CUDA_CHECK(cudaMemcpy(steps32.data(), fb.steps, n * sizeof(unsigned), cudaMemcpyDeviceToHost));
  std::vector<unsigned short> steps16(n);
  for (size_t i = 0; i < n; i++) steps16[i] = (unsigned short)std::min(steps32[i], 65535u);
  std::ofstream(out + ".steps.u16", std::ios::binary).write(reinterpret_cast<const char*>(steps16.data()), std::streamsize(n * 2));
  bool ok = write_raw(out + ".fate.u8", fb.fate, n) && write_raw(out + ".drift.f32", d_drift, n) &&
            write_png(out + ".png", fb.rgba, w, h);

  // Constraint drift over rays that did not fall in (captured rays stop where dt/dlambda diverges).
  std::vector<float> drift(n);
  CUDA_CHECK(cudaMemcpy(drift.data(), d_drift, n * sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<unsigned char> fate(n);
  CUDA_CHECK(cudaMemcpy(fate.data(), fb.fate, n, cudaMemcpyDeviceToHost));
  std::vector<float> finite;
  for (size_t i = 0; i < n; i++)
    if (fate[i] != rm::FATE_CAPTURED && std::isfinite(drift[i])) finite.push_back(drift[i]);
  auto quantile = [&](double q) {
    if (finite.empty()) return 0.0;
    size_t k = std::min(finite.size() - 1, size_t(q * (finite.size() - 1)));
    std::nth_element(finite.begin(), finite.begin() + k, finite.end());
    return double(finite[k]);
  };
  const double drift_median = quantile(0.5), drift_p99 = quantile(0.99), drift_max = quantile(1.0);

  const SystemInfo sys = system_info(tracer);
  std::FILE* meta = std::fopen((out + ".json").c_str(), "w");
  if (meta) {
    std::fprintf(meta,
                 "{\n  \"backend\": \"cuda-nvrtc\",\n  \"scene\": \"%s\",\n  \"scene_file\": \"%s\",\n  \"precision\": \"%s\",\n"
                 "  \"width\": %d,\n  \"height\": %d,\n  \"gpu\": \"%s\",\n  \"driver\": \"%s\",\n  \"cuda_driver_api\": \"%s\",\n"
                 "  \"nvrtc\": \"%d.%d\",\n  \"timed_frames\": %d,\n  \"trace_ms_median\": %.4f,\n  \"steps_mean\": %.3f,\n  \"steps_p95\": %.0f,\n"
                 "  \"fate\": {\"escaped\": %.6f, \"captured\": %.6f, \"disk\": %.6f, \"unfinished\": %.6f},\n"
                 "  \"constraint_drift_uncaptured\": {\"median\": %.3e, \"p99\": %.3e, \"max\": %.3e},\n"
                 "  \"files\": [\"hdr.f32\", \"fate.u8\", \"steps.u16\", \"drift.f32\", \"png\"]\n}\n",
                 scene.name.c_str(), std::filesystem::path(scene_path).filename().string().c_str(),
                 s.precision == Precision::Double ? "fp64" : "fp32", w, h, sys.gpu.c_str(), sys.driver.c_str(),
                 cuda_version(sys.cuda_driver).c_str(), sys.nvrtc_major, sys.nvrtc_minor, frames, t.median_ms, st.mean_steps,
                 st.p95_steps, st.fate_fraction[0], st.fate_fraction[1], st.fate_fraction[2], st.fate_fraction[3],
                 drift_median, drift_p99, drift_max);
    std::fclose(meta);
  } else {
    ok = false;
  }
  std::printf("%-28s %s %dx%d  trace %.2f ms  captured %.2f%% disk %.2f%% escaped %.2f%% unfinished %.3f%%  drift p99 %.1e\n",
              scene.name.c_str(), s.precision == Precision::Double ? "fp64" : "fp32", w, h, t.median_ms,
              100 * st.fate_fraction[1], 100 * st.fate_fraction[2], 100 * st.fate_fraction[0], 100 * st.fate_fraction[3],
              drift_p99);
  cudaFree(d_drift);
  fb.release();
  return ok ? 0 : 1;
}


}  // namespace rm_app
