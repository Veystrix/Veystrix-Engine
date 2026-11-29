#include "veystrix_c.h"
#include "cuda/generic_model_cuda.hpp"
#include "generic/json_lite.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) {
  g_last_error = msg;
}

void clear_error() {
  g_last_error.clear();
}

bool is_fake_mode() {
  const char* v = std::getenv("VEYSTRIX_C_CPP_FAKE");
  return v && v[0] == '1';
}

int write_str(const std::string& s, char* buf, int cap, bool return_len = false) {
  if (!buf || cap <= 0) {
    set_error("invalid buffer");
    return VX_ERR_INVALID_ARGUMENT;
  }
  size_t n = std::min(s.size(), static_cast<size_t>(cap - 1));
  std::memcpy(buf, s.data(), n);
  buf[n] = '\0';
  return return_len ? static_cast<int>(s.size()) : VX_OK;
}

}  // namespace

struct vx_engine {
  bool fake = false;
  std::mutex mu;
  std::unique_ptr<veystrix::engine::cuda::GenericModelCuda> model;
};

struct vx_session {
  vx_engine* engine = nullptr;
  std::unique_ptr<veystrix::engine::cuda::CudaSessionState> state;
  int fake_step_idx = 0;
  int fake_tokens = 0;
  bool fake_cancelled = false;
  uint64_t seed = 0;
};

extern "C" {

VX_API int vx_abi_version(void) {
  return 2;
}

VX_API const char* vx_mode(void) {
  return is_fake_mode() ? "fake" : "live";
}

VX_API const char* vx_last_error(void) {
  return g_last_error.c_str();
}

VX_API vx_engine* vx_engine_open(const char* model_dir, const char* profile_json) {
  clear_error();
  try {
    auto eng = std::make_unique<vx_engine>();
    eng->fake = is_fake_mode();
    if (!eng->fake) {
      if (!model_dir || model_dir[0] == '\0') {
        set_error("model_dir is empty");
        return nullptr;
      }
      eng->model = std::make_unique<veystrix::engine::cuda::GenericModelCuda>();
      eng->model->open(model_dir, profile_json ? profile_json : "");
    }
    return eng.release();
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown error in vx_engine_open");
    return nullptr;
  }
}

VX_API void vx_engine_close(vx_engine* engine) {
  delete engine;
}

VX_API vx_session* vx_session_open(vx_engine* engine) {
  clear_error();
  if (!engine) {
    set_error("null engine");
    return nullptr;
  }
  try {
    auto sess = std::make_unique<vx_session>();
    sess->engine = engine;
    if (!engine->fake) {
      std::lock_guard<std::mutex> lk(engine->mu);
      sess->state = engine->model->create_session();
    }
    return sess.release();
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

VX_API void vx_session_close(vx_session* session) {
  delete session;
}

VX_API int vx_session_prefill(vx_session* session, const uint32_t* tokens, int n) {
  return vx_session_prefill_ex(session, tokens, n, VX_PREFILL_RESET);
}

VX_API int vx_session_prefill_ex(vx_session* s, const uint32_t* tokens, int n, uint32_t flags) {
  clear_error();
  if (!s || !s->engine || n < 0 || (n > 0 && !tokens)) {
    set_error("invalid argument to vx_session_prefill_ex");
    return VX_ERR_INVALID_ARGUMENT;
  }
  try {
    if (s->engine->fake) {
      if (flags == VX_PREFILL_RESET) s->fake_tokens = n;
      else s->fake_tokens += n;
      return VX_OK;
    }
    std::lock_guard<std::mutex> lk(s->engine->mu);
    s->engine->model->prefill(*s->state, tokens, n, flags == VX_PREFILL_APPEND);
    return VX_OK;
  } catch (const std::exception& e) {
    set_error(e.what());
    return VX_ERR_INTERNAL;
  }
}

VX_API int vx_session_step(vx_session* session, const char* sampler_json, uint32_t* out_token) {
  clear_error();
  if (!session || !session->engine || !out_token) {
    set_error("invalid argument to vx_session_step");
    return VX_ERR_INVALID_ARGUMENT;
  }
  try {
    if (session->engine->fake) {
      if (session->fake_cancelled) return VX_ERR_CANCELLED;
      uint32_t tok = static_cast<uint32_t>(100 + session->fake_step_idx++);
      if (sampler_json && sampler_json[0] != '\0') {
        auto j = veystrix::engine::generic::Json::parse(sampler_json);
        if (j.is_object() && j.has("fake_tokens") && j.at("fake_tokens").is_array()) {
          const auto& arr = j.at("fake_tokens").arr();
          if (!arr.empty()) {
            tok = static_cast<uint32_t>(arr[(session->fake_step_idx - 1) % arr.size()].i64());
          }
        }
      }
      *out_token = tok;
      ++session->fake_tokens;
      return VX_OK;
    }
    if (session->state->cancelled.load()) return VX_ERR_CANCELLED;
    std::lock_guard<std::mutex> lk(session->engine->mu);
    *out_token = session->engine->model->step(*session->state, sampler_json);
    return VX_OK;
  } catch (const std::exception& e) {
    set_error(e.what());
    return VX_ERR_INTERNAL;
  }
}

VX_API int vx_session_step_batch(vx_session** sessions, int n,
                                 const char** sampler_jsons, uint32_t* out_tokens) {
  clear_error();
  if (n < 1 || !sessions || !out_tokens) {
    set_error("invalid argument to vx_session_step_batch");
    return VX_ERR_INVALID_ARGUMENT;
  }
  vx_engine* eng = sessions[0] ? sessions[0]->engine : nullptr;
  if (!eng) return VX_ERR_INVALID_ARGUMENT;
  for (int i = 0; i < n; ++i) {
    if (!sessions[i] || sessions[i]->engine != eng) {
      set_error("mixed or null engines in vx_session_step_batch");
      return VX_ERR_INVALID_ARGUMENT;
    }
  }
  for (int i = 0; i < n; ++i) {
    const char* sj = sampler_jsons ? sampler_jsons[i] : nullptr;
    int rc = vx_session_step(sessions[i], sj, &out_tokens[i]);
    if (rc != VX_OK) return rc;
  }
  return VX_OK;
}

VX_API int vx_snapshot_save(vx_session* session, const char* dir) {
  clear_error();
  if (!session || !dir) return VX_ERR_INVALID_ARGUMENT;
  try {
    if (session->engine->fake) return VX_OK;
    std::lock_guard<std::mutex> lk(session->engine->mu);
    session->engine->model->save_snapshot(*session->state, dir);
    return VX_OK;
  } catch (const std::exception& e) {
    set_error(e.what());
    return VX_ERR_INTERNAL;
  }
}

VX_API int vx_snapshot_restore(vx_session* session, const char* dir) {
  clear_error();
  if (!session || !dir) return VX_ERR_INVALID_ARGUMENT;
  try {
    if (session->engine->fake) return VX_OK;
    std::lock_guard<std::mutex> lk(session->engine->mu);
    session->engine->model->restore_snapshot(*session->state, dir);
    return VX_OK;
  } catch (const std::exception& e) {
    set_error(e.what());
    return VX_ERR_INTERNAL;
  }
}

VX_API int vx_cancel(vx_session* session) {
  if (!session) return VX_ERR_INVALID_ARGUMENT;
  session->fake_cancelled = true;
  if (session->state) session->state->cancelled.store(true);
  return VX_OK;
}

VX_API int vx_engine_stats(vx_engine* engine, char* buf, int cap) {
  clear_error();
  if (!engine) return VX_ERR_INVALID_ARGUMENT;
  try {
    if (engine->fake) return write_str("{\"backend\":\"fake\"}", buf, cap);
    return write_str(engine->model->stats_json(), buf, cap);
  } catch (const std::exception& e) {
    set_error(e.what());
    return VX_ERR_INTERNAL;
  }
}

VX_API int vx_engine_capabilities(vx_engine* e, char* buf, int cap) {
  clear_error();
  if (!e) return VX_ERR_INVALID_ARGUMENT;
  try {
    if (e->fake) return write_str("{\"abi\":2,\"backend\":\"fake\"}", buf, cap);
    return write_str(e->model->capabilities_json(), buf, cap);
  } catch (const std::exception& e_ex) {
    set_error(e_ex.what());
    return VX_ERR_INTERNAL;
  }
}

VX_API int vx_session_seed(vx_session* s, uint64_t seed) {
  if (!s) return VX_ERR_INVALID_ARGUMENT;
  s->seed = seed;
  if (s->state) s->state->rng_seed = seed;
  return VX_OK;
}

VX_API int vx_session_last_digest(vx_session* s, char* buf, int cap) {
  if (!s || !s->state || s->state->last_logit_digest.empty()) return VX_ERR_NOT_WIRED;
  return write_str(s->state->last_logit_digest, buf, cap);
}

VX_API int vx_session_fork(vx_session* src, vx_session* dst) {
  if (!src || !dst || src->engine != dst->engine) return VX_ERR_INVALID_ARGUMENT;
  if (src->engine->fake) {
    dst->fake_tokens = src->fake_tokens;
    return VX_OK;
  }
  std::lock_guard<std::mutex> lk(src->engine->mu);
  src->engine->model->fork_session(*src->state, *dst->state);
  return VX_OK;
}

VX_API int vx_session_tokens(vx_session* s) {
  if (!s) return VX_ERR_INVALID_ARGUMENT;
  if (s->engine->fake) return s->fake_tokens;
  return static_cast<int>(s->state->tokens);
}

VX_API int vx_session_truncate(vx_session* s, uint32_t target_tokens) {
  if (!s) return VX_ERR_INVALID_ARGUMENT;
  if (s->engine->fake) {
    if (static_cast<int>(target_tokens) > s->fake_tokens) return VX_ERR_INVALID_ARGUMENT;
    s->fake_tokens = static_cast<int>(target_tokens);
    return VX_OK;
  }
  std::lock_guard<std::mutex> lk(s->engine->mu);
  return s->engine->model->truncate(*s->state, target_tokens) ? VX_OK : VX_ERR_INVALID_ARGUMENT;
}

VX_API int vx_generic_block_types(char* buf, int cap) {
  return write_str(veystrix::engine::cuda::GenericModelCuda::supported_block_types(), buf, cap, true);
}

VX_API int vx_selftest_throw(void) {
  clear_error();
  try {
    throw std::runtime_error("vx_selftest_throw deliberate exception");
  } catch (const std::exception& e) {
    set_error(e.what());
    return VX_ERR_INTERNAL;
  }
}

}  // extern "C"
