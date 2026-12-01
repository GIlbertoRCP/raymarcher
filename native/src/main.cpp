// Raymarcher native viewer: the generic NVRTC tracer (kernels/tracer.cu) on any
// metric in native/generated/catalog.json, with a GLFW + Dear ImGui window and
// CUDA/OpenGL PBO interop. Scene defaults match the web app (web/src/settings.ts).
//
//   raymarcher                         interactive viewer
//   raymarcher --benchmark [--out f]   time every catalog metric at 1080p, 1440p, 4K
//   raymarcher --render <scene.json> --out <prefix>
//                                      render a scene file: image, fate, steps and drift maps
//   raymarcher --validate [--out d]    fp64 validation suite on the GPU, results to validation/results/
//   raymarcher --bench-tangents [--out f]  plain vs symbolic vs dual tangent kernels (Phase 4)
//   raymarcher --image-gradients [--out f] flux-gradient measurement for the forward model (Phase 4)
//   raymarcher --gate1 [--out f]           Phase 4 gate 1: image-loss gradient vs supersampled FD
//   raymarcher --observables [--out f]     Phase 4 step 6: interferometric data products and their gradients
//   raymarcher --tracer-speed [--out f]    Phase 4 step 7: RK4 speed-ups vs a half-step reference
//   raymarcher --method-speed [--out f]    Phase 4 step 7: the gradient method, production tracer vs gate 1's
//   raymarcher --profile-rays              Phase 4 step 7: steps per ray and render times
//   raymarcher --observables-bias [--out f] Phase 4 step 6: forward-model MAP bias with a systematic budget, vs sample count
//   raymarcher --snapshot <id> <png>   render one frame headless (--size W H, --fp64,
//                                      --sky stars|grid|none, --no-disk, --radius/--yaw/--pitch)
//   raymarcher --capture <s> <png>     viewer: save the window (render + panel) after s seconds and exit

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>
#include <nvml.h>
#include <nvrtc.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "nvrtc_tracer.h"
#include "rm/json.h"
#include "validate.h"

#include "headless.h"

using namespace rm_app;

namespace {

// --- Interactive viewer ---------------------------------------------------------------------

// Atlas palette from DESIGN.md: ink ground, plate text, rule lines, one red accent.
void setup_imgui_style() {
  ImGuiStyle& style = ImGui::GetStyle();
  style.WindowRounding = 0;
  style.FrameRounding = 0;
  style.GrabRounding = 0;
  style.ScrollbarRounding = 0;
  style.WindowBorderSize = 1;
  style.FrameBorderSize = 1;
  style.WindowPadding = ImVec2(12, 12);
  style.ItemSpacing = ImVec2(8, 6);
  auto hex = [](unsigned rgb, float a = 1.0f) {
    return ImVec4(((rgb >> 16) & 255) / 255.0f, ((rgb >> 8) & 255) / 255.0f, (rgb & 255) / 255.0f, a);
  };
  const ImVec4 ink = hex(0x0a0f1c), plate = hex(0xdbe3ec), dim = hex(0x93a1b6), rule = hex(0x34465f),
               scale = hex(0x5b7090), red = hex(0xe4503f);
  ImVec4* c = style.Colors;
  c[ImGuiCol_WindowBg] = hex(0x0a0f1c, 0.92f);
  c[ImGuiCol_Border] = rule;
  c[ImGuiCol_Text] = plate;
  c[ImGuiCol_TextDisabled] = dim;
  c[ImGuiCol_FrameBg] = ink;
  c[ImGuiCol_FrameBgHovered] = hex(0x141c2e);
  c[ImGuiCol_FrameBgActive] = hex(0x1b2640);
  c[ImGuiCol_TitleBg] = ink;
  c[ImGuiCol_TitleBgActive] = ink;
  c[ImGuiCol_Header] = hex(0x141c2e);
  c[ImGuiCol_HeaderHovered] = hex(0x1b2640);
  c[ImGuiCol_HeaderActive] = hex(0x22304f);
  c[ImGuiCol_Button] = ink;
  c[ImGuiCol_ButtonHovered] = hex(0x1b2640);
  c[ImGuiCol_ButtonActive] = hex(0x22304f);
  c[ImGuiCol_SliderGrab] = scale;
  c[ImGuiCol_SliderGrabActive] = red;
  c[ImGuiCol_CheckMark] = red;
  c[ImGuiCol_Separator] = rule;
  c[ImGuiCol_PlotLines] = scale;
  c[ImGuiCol_PopupBg] = ink;
}

struct ViewerInput {
  Settings* s = nullptr;
  bool dragging = false;
  double last_x = 0, last_y = 0;
  bool snapshot = false;
};
ViewerInput g_input;

void mouse_button_callback(GLFWwindow* window, int button, int action, int) {
  if (ImGui::GetIO().WantCaptureMouse && action == GLFW_PRESS) return;
  if (button == GLFW_MOUSE_BUTTON_LEFT) {
    g_input.dragging = action == GLFW_PRESS;
    glfwGetCursorPos(window, &g_input.last_x, &g_input.last_y);
  }
}

// Orbit controls as in web/src/viewer.ts.
void cursor_callback(GLFWwindow*, double x, double y) {
  if (g_input.dragging) {
    g_input.s->cam_yaw -= (x - g_input.last_x) * 0.005;
    g_input.s->cam_pitch = std::clamp(g_input.s->cam_pitch + (y - g_input.last_y) * 0.005, -1.45, 1.45);
  }
  g_input.last_x = x;
  g_input.last_y = y;
}

void scroll_callback(GLFWwindow*, double, double yoffset) {
  if (ImGui::GetIO().WantCaptureMouse) return;
  // One wheel notch is ~100 px of deltaY in the browser: radius *= exp(0.1) per notch.
  g_input.s->cam_radius = std::clamp(g_input.s->cam_radius * std::exp(-yoffset * 0.1), 4.0, 80.0);
}

void key_callback(GLFWwindow* window, int key, int, int action, int) {
  if (action != GLFW_PRESS || ImGui::GetIO().WantCaptureKeyboard) return;
  if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(window, GLFW_TRUE);
  if (key == GLFW_KEY_P) g_input.snapshot = true;
}

// OpenGL 1.5 buffer entry points (no loader library).
#ifndef GL_PIXEL_UNPACK_BUFFER
#define GL_PIXEL_UNPACK_BUFFER 0x88EC
#endif
#ifndef GL_STREAM_DRAW
#define GL_STREAM_DRAW 0x88E0
#endif
typedef void(APIENTRY* GenBuffersFn)(GLsizei, GLuint*);
typedef void(APIENTRY* BindBufferFn)(GLenum, GLuint);
typedef void(APIENTRY* BufferDataFn)(GLenum, ptrdiff_t, const void*, GLenum);
typedef void(APIENTRY* DeleteBuffersFn)(GLsizei, const GLuint*);

int run_viewer(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, Settings& s, double capture_after,
               const std::string& capture_path) {
  const SystemInfo sys = system_info(tracer);
  if (!glfwInit()) {
    std::fprintf(stderr, "Failed to initialise GLFW\n");
    return 1;
  }
  GLFWwindow* window = glfwCreateWindow(1600, 900, "Raymarcher (CUDA)", nullptr, nullptr);
  if (!window) {
    std::fprintf(stderr, "Failed to create a window\n");
    glfwTerminate();
    return 1;
  }
  glfwMakeContextCurrent(window);
  glfwSwapInterval(0);  // measure the renderer, not the display
  auto glGenBuffers_ = (GenBuffersFn)glfwGetProcAddress("glGenBuffers");
  auto glBindBuffer_ = (BindBufferFn)glfwGetProcAddress("glBindBuffer");
  auto glBufferData_ = (BufferDataFn)glfwGetProcAddress("glBufferData");
  auto glDeleteBuffers_ = (DeleteBuffersFn)glfwGetProcAddress("glDeleteBuffers");
  if (!glGenBuffers_ || !glBindBuffer_ || !glBufferData_ || !glDeleteBuffers_) {
    std::fprintf(stderr, "OpenGL pixel buffer objects are not available\n");
    return 1;
  }

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGui::GetIO().IniFilename = nullptr;
  setup_imgui_style();
  ImGui_ImplGlfw_InitForOpenGL(window, true);
  ImGui_ImplOpenGL3_Init("#version 130");
  g_input.s = &s;
  glfwSetMouseButtonCallback(window, mouse_button_callback);
  glfwSetCursorPosCallback(window, cursor_callback);
  glfwSetScrollCallback(window, scroll_callback);
  glfwSetKeyCallback(window, key_callback);

  GLuint tex = 0, pbo = 0;
  glGenTextures(1, &tex);
  glGenBuffers_(1, &pbo);
  cudaGraphicsResource* pbo_resource = nullptr;
  int w = 0, h = 0;
  FrameBuffers fb;
  cudaEvent_t ev[3];
  for (cudaEvent_t& e : ev) CUDA_CHECK(cudaEventCreate(&e));

  const CatalogEntry* metric = find_metric(catalog, s.spacetime);
  Precision compiled_precision = s.precision;
  bool need_select = true;
  std::string status;
  double trace_ms = 0, composite_ms = 0, compile_ms = 0;
  RayStats stats;
  double last_stats = -1;
  float trace_history[120] = {};
  int history_index = 0;
  const auto t_start = std::chrono::steady_clock::now();
  rm::FrameUniforms u{};
  bool have_frame = false;

  while (!glfwWindowShouldClose(window)) {
    glfwPollEvents();
    const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    if (need_select || compiled_precision != s.precision) {
      if (tracer.select(*metric, s.precision)) {
        compile_ms = tracer.last_compile_ms() > 0 ? tracer.last_compile_ms() : compile_ms;
        status.clear();
      } else {
        status = tracer.error();
      }
      compiled_precision = s.precision;
      need_select = false;
      last_stats = -1;
    }

    int fw = 0, fh = 0;
    glfwGetFramebufferSize(window, &fw, &fh);
    const int rw = std::max(64, int(fw * s.render_scale)), rh = std::max(64, int(fh * s.render_scale));
    if (rw != w || rh != h) {
      w = rw;
      h = rh;
      if (pbo_resource) cudaGraphicsUnregisterResource(pbo_resource);
      glBindTexture(GL_TEXTURE_2D, tex);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
      glBindBuffer_(GL_PIXEL_UNPACK_BUFFER, pbo);
      glBufferData_(GL_PIXEL_UNPACK_BUFFER, ptrdiff_t(w) * h * 4, nullptr, GL_STREAM_DRAW);
      glBindBuffer_(GL_PIXEL_UNPACK_BUFFER, 0);
      CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&pbo_resource, pbo, cudaGraphicsRegisterFlagsWriteDiscard));
      fb.resize(w, h, false);
      last_stats = -1;
    }

    if (status.empty()) {
      if (build_uniforms(tracer, s, *metric, w, h, now, u)) {
        have_frame = true;
      } else {
        status = "No static observer at this camera position (inside an ergoregion); showing the last valid camera.";
        u.time = now;
      }
      if (have_frame) {
        unsigned* d_rgba = nullptr;
        size_t bytes = 0;
        CUDA_CHECK(cudaGraphicsMapResources(1, &pbo_resource));
        CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)&d_rgba, &bytes, pbo_resource));
        CUDA_CHECK(cudaEventRecord(ev[0]));
        tracer.trace(u, fb.hdr, fb.steps, fb.fate, nullptr, s.block_x, s.block_y);
        CUDA_CHECK(cudaEventRecord(ev[1]));
        tracer.composite(fb.hdr, w, h, float(s.exposure), d_rgba, true);
        CUDA_CHECK(cudaEventRecord(ev[2]));
        CUDA_CHECK(cudaEventSynchronize(ev[2]));
        float a = 0, b = 0;
        cudaEventElapsedTime(&a, ev[0], ev[1]);
        cudaEventElapsedTime(&b, ev[1], ev[2]);
        trace_ms = a;
        composite_ms = b;
        trace_history[history_index] = a;
        history_index = (history_index + 1) % 120;
        if (now - last_stats > 0.5) {
          stats = ray_stats(fb.steps, fb.fate, size_t(w) * h);
          last_stats = now;
        }
        if (g_input.snapshot) {
          g_input.snapshot = false;
          unsigned* d_png = nullptr;
          CUDA_CHECK(cudaMalloc(&d_png, size_t(w) * h * 4));
          tracer.composite(fb.hdr, w, h, float(s.exposure), d_png, false);
          const std::string name = "raymarcher_" + metric->id + "_" + std::to_string(std::time(nullptr)) + ".png";
          status = write_png(name, d_png, w, h) ? "Saved " + name : "Could not write " + name;
          cudaFree(d_png);
        }
        CUDA_CHECK(cudaGraphicsUnmapResources(1, &pbo_resource));
        glBindBuffer_(GL_PIXEL_UNPACK_BUFFER, pbo);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glBindBuffer_(GL_PIXEL_UNPACK_BUFFER, 0);
      }
    }

    glViewport(0, 0, fw, fh);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    if (have_frame) {
      glEnable(GL_TEXTURE_2D);
      glBindTexture(GL_TEXTURE_2D, tex);
      glBegin(GL_QUADS);
      glTexCoord2f(0, 0); glVertex2f(-1, -1);
      glTexCoord2f(1, 0); glVertex2f(1, -1);
      glTexCoord2f(1, 1); glVertex2f(1, 1);
      glTexCoord2f(0, 1); glVertex2f(-1, 1);
      glEnd();
      glDisable(GL_TEXTURE_2D);
    }

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(380, 0), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Raymarcher (CUDA)", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
      ImGui::TextUnformatted(metric->name.c_str());
      ImGui::PushTextWrapPos(360);
      ImGui::TextDisabled("%s", metric->description.c_str());
      ImGui::PopTextWrapPos();
      ImGui::Separator();

      if (ImGui::BeginCombo("Spacetime", metric->name.c_str())) {
        for (const CatalogEntry& e : catalog) {
          if (ImGui::Selectable(e.name.c_str(), &e == metric) && &e != metric) {
            metric = &e;
            s.spacetime = e.id;
            need_select = true;
          }
        }
        ImGui::EndCombo();
      }
      std::vector<double>& p = params_for(s, *metric);
      for (size_t i = 0; i < metric->params.size(); i++) {
        const ParamInfo& info = metric->params[i];
        float v = float(p[i]);
        if (ImGui::SliderFloat(info.label.c_str(), &v, float(info.min), float(info.max), "%.3f")) p[i] = v;
      }

      if (ImGui::CollapsingHeader("View", ImGuiTreeNodeFlags_DefaultOpen)) {
        float radius = float(s.cam_radius), fov = float(s.fov_degrees);
        if (ImGui::SliderFloat("Distance (M)", &radius, 4, 80, "%.1f")) s.cam_radius = radius;
        if (ImGui::SliderFloat("Field of view", &fov, 15, 90, "%.0f deg")) s.fov_degrees = fov;
        ImGui::Checkbox("Disk", &s.disk);
        ImGui::SameLine();
        ImGui::Checkbox("Redshift colours", &s.redshift);
        int sky = int(s.sky);
        ImGui::RadioButton("Stars", &sky, 0);
        ImGui::SameLine();
        ImGui::RadioButton("Grid", &sky, 1);
        ImGui::SameLine();
        ImGui::RadioButton("No sky", &sky, 2);
        s.sky = Sky(sky);
        float exposure = float(s.exposure), temp = float(s.disk_temp);
        if (ImGui::SliderFloat("Exposure", &exposure, 0.1f, 3.0f, "%.2f")) s.exposure = exposure;
        if (ImGui::SliderFloat("Peak disk temp", &temp, 2500, 12000, "%.0f K")) s.disk_temp = temp;
      }
      if (ImGui::CollapsingHeader("Quality", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderInt("Max steps", &s.max_steps, 50, 2000);
        float frac = float(s.step_fraction), rs = float(s.render_scale);
        if (ImGui::SliderFloat("Step fraction", &frac, 0.005f, 0.1f, "%.3f")) s.step_fraction = frac;
        if (ImGui::SliderFloat("Render scale", &rs, 0.25f, 1.0f, "%.2f")) s.render_scale = rs;
        bool fp64 = s.precision == Precision::Double;
        if (ImGui::Checkbox("fp64 reference (slow on GeForce)", &fp64)) s.precision = fp64 ? Precision::Double : Precision::Float;
        const char* blocks[] = {"16x16", "32x8", "8x8"};
        int bi = s.block_x == 32 ? 1 : s.block_x == 8 ? 2 : 0;
        if (ImGui::Combo("Block", &bi, blocks, 3)) {
          const int shapes[3][2] = {{16, 16}, {32, 8}, {8, 8}};
          s.block_x = shapes[bi][0];
          s.block_y = shapes[bi][1];
        }
      }
      if (ImGui::CollapsingHeader("Scene", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextUnformatted(scene_readout(s, *metric, w, h).c_str());
      }
      if (ImGui::CollapsingHeader("Measurements", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("%s (%s), driver %s", sys.gpu.c_str(), sys.arch.c_str(), sys.driver.c_str());
        ImGui::Text("Trace %.2f ms   composite %.2f ms", trace_ms, composite_ms);
        ImGui::PlotLines("##trace", trace_history, 120, history_index, "trace ms", 0.0f, 50.0f, ImVec2(-1, 36));
        ImGui::Text("%.0f Mrays/s   steps/ray mean %.1f, p95 %.0f", trace_ms > 0 ? w * double(h) / (trace_ms * 1e3) : 0.0,
                    stats.mean_steps, stats.p95_steps);
        ImGui::Text("Captured %.1f%%  disk %.1f%%  escaped %.1f%%  unfinished %.2f%%", 100 * stats.fate_fraction[1],
                    100 * stats.fate_fraction[2], 100 * stats.fate_fraction[0], 100 * stats.fate_fraction[3]);
        ImGui::Text("NVRTC compile of this module: %.0f ms", compile_ms);
      }
      ImGui::Separator();
      ImGui::PushTextWrapPos(360);
      ImGui::TextDisabled("Geometry, lensing, redshift and g^4 beaming are computed from the metric. The disk texture, bloom and colour grading are artistic.");
      ImGui::TextDisabled("Drag to orbit, scroll to zoom, P saves a PNG.");
      ImGui::PopTextWrapPos();
      if (!status.empty()) {
        ImGui::PushTextWrapPos(360);
        ImGui::TextColored(ImVec4(1.0f, 0.48f, 0.41f, 1.0f), "%s", status.c_str());
        ImGui::PopTextWrapPos();
      }
    }
    ImGui::End();
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    if (!capture_path.empty() && now >= capture_after) {
      // Read the finished back buffer, so the image holds exactly this window.
      std::vector<unsigned char> px(size_t(fw) * fh * 4);
      glPixelStorei(GL_PACK_ALIGNMENT, 1);
      glReadBuffer(GL_BACK);
      glReadPixels(0, 0, fw, fh, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
      const bool ok = write_png_rgba(capture_path, fw, fh, px.data(), true);
      std::printf("%s %s\n%s\n", ok ? "Captured" : "FAILED to capture", capture_path.c_str(),
                  scene_readout(s, *metric, w, h).c_str());
      std::printf("trace %.2f ms, composite %.2f ms, steps/ray mean %.1f\n", trace_ms, composite_ms, stats.mean_steps);
      glfwSetWindowShouldClose(window, GLFW_TRUE);
    }
    glfwSwapBuffers(window);

    // A failed camera only lasts until the camera moves somewhere valid.
    if (status.rfind("No static observer", 0) == 0) status.clear();
  }

  for (cudaEvent_t e : ev) cudaEventDestroy(e);
  if (pbo_resource) cudaGraphicsUnregisterResource(pbo_resource);
  fb.release();
  glDeleteBuffers_(1, &pbo);
  glDeleteTextures(1, &tex);
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  glfwDestroyWindow(window);
  glfwTerminate();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);  // progress of long validation runs shows up as it happens
  Settings s;
  bool benchmark = false, validate = false, bench_tangents = false, image_gradients = false, gate1 = false, gate1_diag = false, observables = false,
       observables_bias = false, profile_rays = false, tracer_speed = false,
       method_speed = false, emulator_probe = false,
       emulator_check = false, sample_budget = false,
       emulator_spacing = false, emulator_midcell = false, emulator_scan = false, emulator_axes = false, emulator_scan_spin = false, emulator_verify = false, emulator_verify_low = false, emulator_verify_high = false, emulator_build = false;
  int emulator_patch_model = 0;
  std::string bench_out = "benchmark_report.json";
  std::string render_scene;
  bool out_given = false;
  std::string snapshot_metric, snapshot_path, capture_path;
  double capture_after = 0;
  int snap_w = 1280, snap_h = 720, frames = 3;
  bool size_given = false;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&](int n = 1) { return i + n < argc; };
    if (a == "--benchmark" || a == "-b") benchmark = true;
    else if (a == "--validate") validate = true;
    else if (a == "--bench-tangents") bench_tangents = true;
    else if (a == "--image-gradients") image_gradients = true;
    else if (a == "--gate1") gate1 = true;
    else if (a == "--gate1-diag") gate1_diag = true;
    else if (a == "--observables") observables = true;
    else if (a == "--observables-bias") observables_bias = true;
    else if (a == "--profile-rays") profile_rays = true;
    else if (a == "--tracer-speed") tracer_speed = true;
    else if (a == "--method-speed") method_speed = true;
    else if (a == "--emulator-probe") emulator_probe = true;
    else if (a == "--emulator-check") emulator_check = true;
    else if (a == "--sample-budget") sample_budget = true;
    else if (a == "--emulator-spacing") emulator_spacing = true;
    else if (a == "--emulator-midcell") emulator_midcell = true;
    else if (a == "--emulator-scan") emulator_scan = true;
    else if (a == "--emulator-axes") emulator_axes = true;
    else if (a == "--emulator-scan-spin") emulator_scan_spin = true;
    else if (a == "--emulator-verify") emulator_verify = true;
    else if (a == "--emulator-verify-low") emulator_verify_low = true;
    else if (a == "--emulator-verify-high") emulator_verify_high = true;
    else if (a == "--emulator-build") emulator_build = true;
    else if (a == "--emulator-patch-model" && next()) emulator_patch_model = std::atoi(argv[++i]);
    else if (a == "--out" && next()) {
      bench_out = argv[++i];
      out_given = true;
    } else if (a == "--render" && next()) render_scene = argv[++i];
    else if (a == "--capture" && next(2)) {
      capture_after = std::atof(argv[++i]);
      capture_path = argv[++i];
    }
    else if (a == "--snapshot" && next(2)) {
      snapshot_metric = argv[++i];
      snapshot_path = argv[++i];
    } else if (a == "--size" && next(2)) {
      size_given = true;
      snap_w = std::atoi(argv[++i]);
      snap_h = std::atoi(argv[++i]);
    } else if (a == "--metric" && next()) s.spacetime = argv[++i];
    else if (a == "--fp64") s.precision = Precision::Double;
    else if (a == "--frames" && next()) frames = std::max(1, std::atoi(argv[++i]));
    else if (a == "--no-disk") s.disk = false;
    else if (a == "--sky" && next()) {
      const std::string v = argv[++i];
      s.sky = v == "grid" ? Sky::Grid : v == "none" ? Sky::None : Sky::Stars;
    } else if (a == "--radius" && next()) s.cam_radius = std::atof(argv[++i]);
    else if (a == "--yaw" && next()) s.cam_yaw = std::atof(argv[++i]);
    else if (a == "--pitch" && next()) s.cam_pitch = std::atof(argv[++i]);
    else if (a == "--steps" && next()) s.max_steps = std::atoi(argv[++i]);
    else if (a == "--param" && next(2)) {
      // --param <metric>:<index> <value>, e.g. --param kerr:1 0.95
      const std::string key = argv[++i];
      const double v = std::atof(argv[++i]);
      const size_t colon = key.find(':');
      if (colon != std::string::npos) {
        std::vector<double>& p = s.params[key.substr(0, colon)];
        const size_t idx = std::stoul(key.substr(colon + 1));
        if (p.size() <= idx) p.resize(idx + 1, std::nan(""));
        p[idx] = v;
      }
    } else {
      std::fprintf(stderr, "Unknown or incomplete argument: %s\n", a.c_str());
      return 2;
    }
  }

  try {
    const std::string exe_dir = std::filesystem::absolute(std::filesystem::path(argv[0])).parent_path().string();
    const SourcePaths paths = SourcePaths::locate(exe_dir);
    const std::vector<CatalogEntry> catalog = load_catalog(paths);
    // Fill in --param overrides with defaults for the indices not given.
    for (auto& [id, values] : s.params) {
      const CatalogEntry* m = find_metric(catalog, id);
      if (!m) {
        std::fprintf(stderr, "Unknown metric in --param: %s\n", id.c_str());
        return 2;
      }
      values.resize(m->params.size(), std::nan(""));
      for (size_t k = 0; k < values.size(); k++)
        if (std::isnan(values[k])) values[k] = m->params[k].value;
    }
    NvrtcTracer tracer(paths);
    std::printf("Sources: %s\n", paths.kernels.c_str());

    if (benchmark) return run_benchmark(tracer, catalog, s, bench_out);
    if (gate1_diag) return run_gate1_diag(tracer, catalog);
    if (profile_rays) return run_profile_rays(tracer, catalog);
    if (emulator_probe) return run_emulator_probe(tracer, catalog);
    if (sample_budget) return run_sample_budget(tracer, catalog);
    if (emulator_spacing) return run_emulator_spacing(tracer, catalog, out_given ? bench_out : ".");
    if (emulator_build) return run_emulator_build(tracer, catalog, out_given ? bench_out : ".");
    if (emulator_patch_model) return run_emulator_patch(tracer, catalog, out_given ? bench_out : ".", emulator_patch_model);
    if (emulator_verify) return run_emulator_verify(tracer, catalog, out_given ? bench_out : ".");
    if (emulator_verify_low) return run_emulator_verify(tracer, catalog, out_given ? bench_out : ".", 0.5, 30);
    if (emulator_verify_high) return run_emulator_verify(tracer, catalog, out_given ? bench_out : ".", 0.98, 20);
    if (emulator_scan) return run_emulator_scan(tracer, catalog);
    if (emulator_scan_spin) return run_emulator_scan(tracer, catalog, true, 58.75 * 3.14159265358979323846 / 180);
    if (emulator_midcell || emulator_axes) return run_emulator_midcell(tracer, catalog, out_given ? bench_out : ".", emulator_axes);
    if (validate || bench_tangents || image_gradients || gate1 || observables || observables_bias || tracer_speed || method_speed || emulator_check) {
      const SystemInfo info = system_info(tracer);
      const SystemStrings strings{info.gpu, info.arch, info.driver, cuda_version(info.cuda_driver),
                                  std::to_string(info.nvrtc_major) + "." + std::to_string(info.nvrtc_minor)};
      if (emulator_check) return run_emulator_check(tracer, catalog, strings, out_given ? bench_out : "validation/results/emulator.json");
      if (method_speed) return run_method_speed(tracer, catalog, strings, out_given ? bench_out : "validation/results/method-speed.json");
      if (tracer_speed) return run_tracer_speed(tracer, catalog, strings, out_given ? bench_out : "validation/results/tracer-speed.json");
      if (observables_bias)
        return run_observables_bias(tracer, catalog, strings, out_given ? bench_out : "validation/results/observables-bias.json");
      if (observables) return run_observables(tracer, catalog, strings, out_given ? bench_out : "validation/results/observables.json");
      if (gate1) return run_gate1(tracer, catalog, strings, out_given ? bench_out : "validation/results/image-gradient-gate.json");
      if (image_gradients)
        return run_image_gradients(tracer, catalog, strings, out_given ? bench_out : "validation/results/image-gradients.json");
      if (bench_tangents)
        return run_tangent_benchmark(tracer, catalog, strings, out_given ? bench_out : "docs/benchmarks/phase4-step3-tangents-3070.json");
      return run_validation(tracer, catalog, strings, out_given ? bench_out : "validation/results", paths.generated);
    }
    if (!render_scene.empty()) {
      const std::string prefix = out_given ? bench_out : std::filesystem::path(render_scene).stem().string();
      return run_render(tracer, catalog, s, render_scene, prefix, size_given ? snap_w : 0, size_given ? snap_h : 0, frames);
    }
    if (!snapshot_metric.empty()) {
      const CatalogEntry* m = find_metric(catalog, snapshot_metric);
      if (!m) {
        std::fprintf(stderr, "Unknown metric: %s\n", snapshot_metric.c_str());
        return 2;
      }
      return run_snapshot(tracer, *m, s, snap_w, snap_h, snapshot_path);
    }
    if (!find_metric(catalog, s.spacetime)) s.spacetime = catalog.front().id;
    return run_viewer(tracer, catalog, s, capture_after, capture_path);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}
