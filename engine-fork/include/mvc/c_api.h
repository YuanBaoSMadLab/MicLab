#pragma once

#include <stdint.h>

#ifdef _WIN32
#define MVC_API __declspec(dllexport)
#else
#define MVC_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MvcBundle MvcBundle;
typedef struct MvcVoice MvcVoice;
typedef struct MvcStream MvcStream;

MVC_API const char* mvc_version(void);
MVC_API const char* mvc_bundle_provider(MvcBundle* bundle);

MVC_API MvcBundle* mvc_bundle_create(const char* models_dir, int variant_ms, int threads, int int8,
                                     int cuda, char* err, int errcap);
MVC_API void mvc_bundle_destroy(MvcBundle* bundle);

MVC_API MvcVoice* mvc_voice_load(MvcBundle* bundle, const char* pack_path, char* err, int errcap);
MVC_API void mvc_voice_destroy(MvcVoice* voice);

MVC_API MvcStream* mvc_stream_create(MvcBundle* bundle, MvcVoice* voice, int steps,
                                     unsigned long long seed, char* err, int errcap);
MVC_API void mvc_stream_destroy(MvcStream* stream);
MVC_API void mvc_stream_reset(MvcStream* stream);

MVC_API int mvc_stream_process(MvcStream* stream, const float* input, int input_count, float* out,
                               int out_cap, int* out_count, char* err, int errcap);

MVC_API int mvc_convert_file(MvcBundle* bundle, MvcVoice* voice, const char* in_wav,
                             const char* out_wav, int steps, int seed, char* err, int errcap);

MVC_API int mvc_pack_create(const char* name, const char* family, const char* embedding_f32,
                            const char* gtm_k_f32, const char* gtm_v_f32, const char* dit_onnx,
                            const char* meta_json, const char* private_key, const char* out_path,
                            char* err, int errcap);

MVC_API int mvc_list_voices(const char* dir, char* out_json, int out_cap);

#ifdef __cplusplus
}
#endif
