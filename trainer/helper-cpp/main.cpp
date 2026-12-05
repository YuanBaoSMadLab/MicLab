#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include <objbase.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <wrl/client.h>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

static std::map<std::wstring, std::wstring> parse_args(int argc, wchar_t** argv) {
    std::map<std::wstring, std::wstring> out;
    for (int i = 1; i + 1 < argc; ++i) {
        std::wstring key = argv[i];
        if (key.rfind(L"--", 0) == 0) out[key.substr(2)] = argv[++i];
    }
    return out;
}

static std::wstring quote(const std::wstring& s) {
    std::wstring q = L"\"";
    for (wchar_t c : s) {
        if (c == L'"') q += L'\\';
        q += c;
    }
    q += L"\"";
    return q;
}

static bool decode_with_sndfile(const fs::path& path, std::vector<float>& mono, uint32_t& sample_rate) {
    struct SF_INFO {
        long long frames;
        int samplerate;
        int channels;
        int format;
        int sections;
        int seekable;
    };
    using OpenFn = void* (*)(const wchar_t*, int, SF_INFO*);
    using ReadFn = long long (*)(void*, float*, long long);
    using CloseFn = int (*)(void*);
    using ErrorFn = const char* (*)(void*);

    wchar_t exe[MAX_PATH];
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    fs::path dll = fs::path(exe).parent_path() / L"libsndfile_x64.dll";
    HMODULE lib = LoadLibraryW(dll.c_str());
    if (!lib) return false;
    auto open = reinterpret_cast<OpenFn>(GetProcAddress(lib, "sf_wchar_open"));
    auto read = reinterpret_cast<ReadFn>(GetProcAddress(lib, "sf_readf_float"));
    auto close = reinterpret_cast<CloseFn>(GetProcAddress(lib, "sf_close"));
    auto error = reinterpret_cast<ErrorFn>(GetProcAddress(lib, "sf_strerror"));
    if (!open || !read || !close) { FreeLibrary(lib); return false; }

    SF_INFO info{};
    void* sf = open(path.c_str(), 0x10, &info); // SFM_READ
    if (!sf || info.frames <= 0 || info.channels <= 0 || info.samplerate <= 0) {
        if (sf) close(sf);
        if (error) std::cerr << "[error] sndfile: " << error(nullptr) << "\n";
        FreeLibrary(lib);
        return false;
    }
    std::vector<float> interleaved(size_t(info.frames) * size_t(info.channels));
    long long got = read(sf, interleaved.data(), info.frames);
    close(sf);
    FreeLibrary(lib);
    if (got <= 0) return false;
    interleaved.resize(size_t(got) * size_t(info.channels));
    mono.clear();
    mono.reserve(size_t(got));
    for (size_t i = 0; i + size_t(info.channels) <= interleaved.size(); i += size_t(info.channels)) {
        float v = 0.0f;
        for (int c = 0; c < info.channels; ++c) v += interleaved[i + size_t(c)];
        mono.push_back(v / float(info.channels));
    }
    sample_rate = uint32_t(info.samplerate);
    if (sample_rate != 16000 && mono.size() > 2) {
        size_t n = size_t(std::llround(double(mono.size()) * 16000.0 / double(sample_rate)));
        std::vector<float> resampled(n);
        for (size_t i = 0; i < n; ++i) {
            double pos = double(i) * double(mono.size() - 1) / double(std::max<size_t>(1, n - 1));
            size_t a = size_t(pos);
            size_t b = std::min(a + 1, mono.size() - 1);
            double t = pos - double(a);
            resampled[i] = float(mono[a] * (1.0 - t) + mono[b] * t);
        }
        mono.swap(resampled);
        sample_rate = 16000;
    }
    return !mono.empty();
}

static bool decode_audio(const fs::path& path, std::vector<float>& mono, uint32_t& sample_rate) {
    if (decode_with_sndfile(path, mono, sample_rate)) return true;
    ComPtr<IMFSourceReader> reader;
    HRESULT hr = MFCreateSourceReaderFromURL(path.c_str(), nullptr, &reader);
    if (FAILED(hr)) return false;
    reader->SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS, FALSE);
    reader->SetStreamSelection(MF_SOURCE_READER_FIRST_AUDIO_STREAM, TRUE);

    ComPtr<IMFMediaType> out_type;
    MFCreateMediaType(&out_type);
    out_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
    out_type->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_Float);
    out_type->SetUINT32(MF_MT_AUDIO_NUM_CHANNELS, 1);
    out_type->SetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 16000);
    hr = reader->SetCurrentMediaType(MF_SOURCE_READER_FIRST_AUDIO_STREAM, nullptr, out_type.Get());
    if (FAILED(hr)) return false;

    ComPtr<IMFMediaType> current;
    hr = reader->GetCurrentMediaType(MF_SOURCE_READER_FIRST_AUDIO_STREAM, &current);
    if (FAILED(hr)) return false;
    uint32_t channels = 1, rate = 16000;
    current->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &channels);
    current->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &rate);

    mono.clear();
    for (;;) {
        DWORD flags = 0;
        LONGLONG timestamp = 0;
        ComPtr<IMFSample> sample;
        hr = reader->ReadSample(MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, nullptr, &flags,
                                &timestamp, &sample);
        if (FAILED(hr)) return false;
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) break;
        if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) {
            ComPtr<IMFMediaType> changed;
            if (SUCCEEDED(reader->GetCurrentMediaType(MF_SOURCE_READER_FIRST_AUDIO_STREAM, &changed))) {
                changed->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &channels);
                changed->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &rate);
            }
        }
        if (!sample) continue;
        ComPtr<IMFMediaBuffer> buffer;
        if (FAILED(sample->ConvertToContiguousBuffer(&buffer))) continue;
        BYTE* data = nullptr;
        DWORD bytes = 0;
        if (FAILED(buffer->Lock(&data, nullptr, &bytes))) continue;
        const float* f = reinterpret_cast<const float*>(data);
        size_t count = bytes / sizeof(float);
        for (size_t i = 0; i + channels <= count; i += channels) {
            float v = 0.0f;
            for (uint32_t c = 0; c < channels; ++c) v += f[i + c];
            mono.push_back(v / float(channels));
        }
        buffer->Unlock();
    }
    sample_rate = rate ? rate : 16000;

    if (sample_rate != 16000 && mono.size() > 2) {
        size_t n = size_t(std::llround(double(mono.size()) * 16000.0 / double(sample_rate)));
        std::vector<float> resampled(n);
        for (size_t i = 0; i < n; ++i) {
            double pos = double(i) * double(mono.size() - 1) / double(std::max<size_t>(1, n - 1));
            size_t a = size_t(pos);
            size_t b = std::min(a + 1, mono.size() - 1);
            double t = pos - double(a);
            resampled[i] = float(mono[a] * (1.0 - t) + mono[b] * t);
        }
        mono.swap(resampled);
        sample_rate = 16000;
    }
    return !mono.empty();
}

static void trim_normalize(std::vector<float>& wav) {
    if (wav.size() > 960) {
        const size_t frame = 320;
        std::vector<float> energy(wav.size(), 0.0f);
        for (size_t i = 0; i < wav.size(); ++i) {
            size_t a = i > frame ? i - frame : 0;
            size_t b = std::min(wav.size(), i + frame);
            double sum = 0.0;
            for (size_t j = a; j < b; ++j) sum += double(wav[j]) * wav[j];
            energy[i] = float(std::sqrt(sum / double(std::max<size_t>(1, b - a))));
        }
        float peak_energy = 0.0f;
        for (float e : energy) peak_energy = std::max(peak_energy, e);
        float thr = std::max(1e-5f, peak_energy * 0.02f);
        size_t first = 0, last = wav.size();
        for (size_t i = 0; i < energy.size(); ++i) if (energy[i] > thr) { first = i; break; }
        for (size_t i = energy.size(); i-- > 0;) if (energy[i] > thr) { last = i + 1; break; }
        if (last > first) {
            size_t a = first > 1600 ? first - 1600 : 0;
            size_t b = std::min(wav.size(), last + 1600);
            if (b > a) wav = std::vector<float>(wav.begin() + a, wav.begin() + b);
        }
    }
    float peak = 0.0f;
    for (float v : wav) peak = std::max(peak, std::fabs(v));
    if (peak > 1e-6f) for (float& v : wav) v *= 0.95f / peak;
}

static std::vector<float> run_single(Ort::Session& session, const char* input_name,
                                     std::vector<float>& data, const std::vector<int64_t>& shape) {
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(mem, data.data(), data.size(),
                                                       shape.data(), shape.size());
    auto output_name = session.GetOutputNameAllocated(0, Ort::AllocatorWithDefaultOptions());
    const char* out_name = output_name.get();
    const char* names[] = {input_name};
    auto outputs = session.Run(Ort::RunOptions{nullptr}, names, &input, 1, &out_name, 1);
    auto info = outputs[0].GetTensorTypeAndShapeInfo();
    size_t n = info.GetElementCount();
    const float* p = outputs[0].GetTensorData<float>();
    return std::vector<float>(p, p + n);
}

static bool write_f32(const fs::path& path, const std::vector<float>& data) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * sizeof(float)));
    return bool(f);
}

static bool ensure_local_key(const fs::path& key_dir, fs::path& private_key, fs::path& public_key) {
    std::error_code ec;
    fs::create_directories(key_dir, ec);
    private_key = key_dir / "local_private.bin";
    public_key = key_dir / "local_public.bin";

    if (fs::exists(private_key) && fs::file_size(private_key) == 96) {
        if (!fs::exists(public_key) || fs::file_size(public_key) != 64) {
            std::ifstream in(private_key, std::ios::binary);
            std::vector<uint8_t> priv((std::istreambuf_iterator<char>(in)), {});
            if (priv.size() == 96) {
                std::ofstream out(public_key, std::ios::binary | std::ios::trunc);
                out.write(reinterpret_cast<const char*>(priv.data()), 64);
            }
        }
        return true;
    }

    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_KEY_HANDLE key = nullptr;
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_ECDSA_P256_ALGORITHM, nullptr, 0) < 0) return false;
    if (BCryptGenerateKeyPair(alg, &key, 256, 0) < 0) { BCryptCloseAlgorithmProvider(alg, 0); return false; }
    if (BCryptFinalizeKeyPair(key, 0) < 0) { BCryptDestroyKey(key); BCryptCloseAlgorithmProvider(alg, 0); return false; }

    DWORD priv_len = 0;
    BCryptExportKey(key, nullptr, BCRYPT_ECCPRIVATE_BLOB, nullptr, 0, &priv_len, 0);
    std::vector<uint8_t> priv_blob(priv_len);
    if (BCryptExportKey(key, nullptr, BCRYPT_ECCPRIVATE_BLOB, priv_blob.data(), priv_len, &priv_len, 0) < 0) {
        BCryptDestroyKey(key); BCryptCloseAlgorithmProvider(alg, 0); return false;
    }
    DWORD pub_len = 0;
    BCryptExportKey(key, nullptr, BCRYPT_ECCPUBLIC_BLOB, nullptr, 0, &pub_len, 0);
    std::vector<uint8_t> pub_blob(pub_len);
    if (BCryptExportKey(key, nullptr, BCRYPT_ECCPUBLIC_BLOB, pub_blob.data(), pub_len, &pub_len, 0) < 0) {
        BCryptDestroyKey(key); BCryptCloseAlgorithmProvider(alg, 0); return false;
    }
    BCryptDestroyKey(key);
    BCryptCloseAlgorithmProvider(alg, 0);

    // BCRYPT_ECCKEY_BLOB: magic(4) + cbKey(4) + X(32) + Y(32) [+ d(32)]
    if (priv_blob.size() < 8 + 96 || pub_blob.size() < 8 + 64) return false;
    std::ofstream priv_out(private_key, std::ios::binary | std::ios::trunc);
    priv_out.write(reinterpret_cast<const char*>(priv_blob.data() + 8), 96);
    std::ofstream pub_out(public_key, std::ios::binary | std::ios::trunc);
    pub_out.write(reinterpret_cast<const char*>(pub_blob.data() + 8), 64);
    return bool(priv_out) && bool(pub_out);
}

static bool run_pack(const std::wstring& cli, const std::wstring& key, const fs::path& temp,
                     const fs::path& out) {
    fs::path emb = temp / "embedding.f32";
    fs::path k = temp / "gtm_k.f32";
    fs::path v = temp / "gtm_v.f32";
    fs::path target = temp / "voice.mvt";
    std::wstring meta = L"{\"name\":\"MicLab-Local\",\"created_by\":\"MicLab Trainer (local)\"}";
    std::wstring cmd = quote(cli) + L" pack --name \"MicLab-Local\" --family meanvc2-120ms-v1"
        + L" --embedding " + quote(emb.wstring())
        + L" --gtm-k " + quote(k.wstring())
        + L" --gtm-v " + quote(v.wstring())
        + L" --meta " + quote(meta)
        + L" --private-key " + quote(key)
        + L" --out " + quote(target.wstring());
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> buffer(cmd.begin(), cmd.end());
    buffer.push_back(L'\0');
    if (!CreateProcessW(nullptr, buffer.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                        nullptr, nullptr, &si, &pi)) {
        std::wcerr << L"[error] pack process failed to start\n";
        return false;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (code != 0) {
        std::wcerr << L"[error] meanvc_cli pack exit " << code << L"\n";
        return false;
    }
    std::error_code ec;
    fs::create_directories(out.parent_path(), ec);
    fs::copy_file(target, out, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        std::cerr << "[error] copy output: " << ec.message() << "\n";
        return false;
    }
    return true;
}

int wmain(int argc, wchar_t** argv) {
    auto args = parse_args(argc, argv);
    try {
        if (!args.count(L"audio") || !args.count(L"out") || !args.count(L"speaker-model") ||
            !args.count(L"gtm-model") || !args.count(L"cli") || !args.count(L"key-dir")) {
            std::wcerr << L"[error] missing arguments\n";
            return 2;
        }
        fs::path audio = args[L"audio"];
        fs::path out = args[L"out"];
        fs::path speaker = args[L"speaker-model"];
        fs::path gtm = args[L"gtm-model"];
        std::wstring cli = args[L"cli"];
        fs::path private_key, public_key;
        if (!ensure_local_key(args[L"key-dir"], private_key, public_key)) {
            std::cerr << "[error] cannot create local signing key\n";
            return 2;
        }

        if (args.count(L"ort-dir")) {
            SetDllDirectoryW(args[L"ort-dir"].c_str());
        } else {
            wchar_t exe[MAX_PATH];
            GetModuleFileNameW(nullptr, exe, MAX_PATH);
            SetDllDirectoryW((fs::path(exe).parent_path() / L"engine").c_str());
        }

        MFStartup(MF_VERSION);
        CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
        std::cout << "[stage] decode 5\n" << std::flush;
        std::vector<float> wav;
        uint32_t rate = 0;
        if (!decode_audio(audio, wav, rate)) {
            std::cerr << "[error] 无法解码音频（支持 WAV/MP3）\n";
            MFShutdown();
            return 3;
        }
        trim_normalize(wav);
        if (wav.size() < 16000) {
            std::cerr << "[error] 有效音频不足 1 秒\n";
            MFShutdown();
            return 3;
        }
        if (wav.size() > 25 * 16000) wav.resize(25 * 16000);
        MFShutdown();

        fs::path temp = fs::temp_directory_path() / (L"MicLabTrainer-" + std::to_wstring(GetCurrentProcessId()));
        fs::create_directories(temp);
        std::wstring temp_key = (temp / L"issuer_ec_private.bin").wstring();
        fs::copy_file(private_key, temp_key, fs::copy_options::overwrite_existing);

        std::cout << "[stage] embedding 30\n" << std::flush;
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "MicLabTrainer");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(8);
        opts.SetInterOpNumThreads(1);
        Ort::Session spk(env, speaker.c_str(), opts);
        auto in0 = spk.GetInputNameAllocated(0, Ort::AllocatorWithDefaultOptions());
        std::vector<float> emb = run_single(spk, in0.get(), wav, {1, int64_t(wav.size())});
        if (emb.size() != 256) {
            std::cerr << "[error] speaker output size " << emb.size() << "\n";
            return 4;
        }

        std::cout << "[stage] gtm 55\n" << std::flush;
        Ort::Session gtm_sess(env, gtm.c_str(), opts);
        auto gin = gtm_sess.GetInputNameAllocated(0, Ort::AllocatorWithDefaultOptions());
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::array<int64_t, 2> shape{1, 256};
        Ort::Value gtm_in = Ort::Value::CreateTensor<float>(mem, emb.data(), emb.size(),
                                                            shape.data(), shape.size());
        std::vector<const char*> gtm_in_names{gin.get()};
        auto gtm_out_count = gtm_sess.GetOutputCount();
        std::vector<Ort::AllocatedStringPtr> gtm_names;
        std::vector<const char*> gtm_out_names;
        for (size_t i = 0; i < gtm_out_count; ++i) {
            gtm_names.push_back(gtm_sess.GetOutputNameAllocated(i, Ort::AllocatorWithDefaultOptions()));
            gtm_out_names.push_back(gtm_names.back().get());
        }
        auto gtm_outputs = gtm_sess.Run(Ort::RunOptions{nullptr}, gtm_in_names.data(), &gtm_in, 1,
                                        gtm_out_names.data(), gtm_out_names.size());
        if (gtm_outputs.size() < 2) {
            std::cerr << "[error] gtm outputs " << gtm_outputs.size() << "\n";
            return 4;
        }
        auto k_info = gtm_outputs[0].GetTensorTypeAndShapeInfo();
        auto v_info = gtm_outputs[1].GetTensorTypeAndShapeInfo();
        std::vector<float> kv(gtm_outputs[0].GetTensorData<float>(),
                              gtm_outputs[0].GetTensorData<float>() + k_info.GetElementCount());
        std::vector<float> vv(gtm_outputs[1].GetTensorData<float>(),
                              gtm_outputs[1].GetTensorData<float>() + v_info.GetElementCount());

        if (!write_f32(temp / "embedding.f32", emb) || !write_f32(temp / "gtm_k.f32", kv) ||
            !write_f32(temp / "gtm_v.f32", vv)) {
            std::cerr << "[error] write temp failed\n";
            return 5;
        }

        std::cout << "[stage] pack 80\n" << std::flush;
        bool ok = run_pack(cli, temp_key, temp, out);
        std::error_code ec;
        fs::remove_all(temp, ec);
        if (!ok) return 6;
        std::cout << "[done] " << out.u8string() << "\n" << std::flush;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}
