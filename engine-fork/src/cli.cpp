#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>


#include "crypto.h"
#include "models.h"
#include "streaming.h"
#include "voice.h"
#include "wav.h"

using namespace mvc;

namespace {

struct Args {
    std::map<std::string, std::string> values;
    std::vector<std::string> flags;
    std::string pos;

    bool has(const std::string& k) const {
        return values.count(k) || std::find(flags.begin(), flags.end(), k) != flags.end();
    }
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = values.find(k);
        return it == values.end() ? def : it->second;
    }
};

Args ParseArgs(int argc, char** argv, int start) {
    Args a;
    for (int i = start; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--", 0) == 0) {
            std::string key = s.substr(2);
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                a.values[key] = argv[++i];
            } else {
                a.flags.push_back(key);
            }
        } else {
            a.pos = s;
        }
    }
    return a;
}

int CmdSelftest() {
    bool ok = true;
    // AES-GCM roundtrip.
    {
        std::vector<uint8_t> key(32), data(1000);
        crypto::RandomBytes(key.data(), key.size());
        crypto::RandomBytes(data.data(), data.size());
        uint8_t nonce[12];
        crypto::RandomBytes(nonce, sizeof(nonce));
        std::vector<uint8_t> aad = {'a', 'a', 'd'};
        std::vector<uint8_t> ct;
        uint8_t tag[16];
        bool e = crypto::AesGcmEncrypt(key, nonce, aad.data(), aad.size(), data.data(),
                                       data.size(), &ct, tag);
        std::vector<uint8_t> pt;
        bool d = e && crypto::AesGcmDecrypt(key, nonce, aad.data(), aad.size(), ct.data(),
                                            ct.size(), tag, &pt);
        if (!d || pt != data) {
            std::cerr << "AES-GCM roundtrip FAILED\n";
            ok = false;
        } else {
            std::cout << "AES-GCM roundtrip OK\n";
        }
        if (d) {
            ct[0] ^= 1;
            std::vector<uint8_t> bad;
            bool tamper_ok = !crypto::AesGcmDecrypt(key, nonce, aad.data(), aad.size(), ct.data(),
                                                    ct.size(), tag, &bad);
            if (!tamper_ok) {
                std::cerr << "AES-GCM tamper detection FAILED\n";
                ok = false;
            } else {
                std::cout << "AES-GCM tamper detection OK\n";
            }
        }
    }
    // ECDSA sign/verify.
    {
        std::vector<uint8_t> priv;
        std::string err;
        if (!ReadFileBytes("keys/issuer_ec_private.bin", &priv, &err)) {
            std::cerr << "read issuer key: " << err << "\n";
            ok = false;
        } else {
            std::vector<uint8_t> hash = crypto::Sha256("hello meanvc2", 14);
            std::vector<uint8_t> sig;
            bool s = crypto::EcdsaSign(priv, hash, &sig);
            auto pub = crypto::IssuerPublicKey();
            bool v = s && crypto::EcdsaVerify(pub.data(), hash, sig);
            if (!v) {
                std::cerr << "ECDSA sign/verify FAILED\n";
                ok = false;
            } else {
                std::cout << "ECDSA sign/verify OK (" << sig.size() << " bytes)\n";
                hash[0] ^= 1;
                if (crypto::EcdsaVerify(pub.data(), hash, sig)) {
                    std::cerr << "ECDSA tamper detection FAILED\n";
                    ok = false;
                } else {
                    std::cout << "ECDSA tamper detection OK\n";
                }
            }
        }
    }
    // Resampler.
    {
        std::vector<float> sine(48000);
        for (int i = 0; i < 48000; ++i)
            sine[i] = (float)std::sin(2.0 * 3.141592653589793 * 440.0 * i / 48000.0);
        auto out = Resample(sine, 48000, 16000);
        if (out.size() != 16000) {
            std::cerr << "resample length FAILED: " << out.size() << "\n";
            ok = false;
        } else {
            std::cout << "resampler OK (" << out.size() << " samples)\n";
        }
    }
    return ok ? 0 : 1;
}

int CmdInfo(const Args& a) {
    std::string dir = a.get("models", "models/120ms");
    int variant = std::stoi(a.get("variant", "120"));
    std::string err;
    ModelBundle bundle(dir, variant, 2, a.has("int8"), a.has("cuda"), &err);
    if (!bundle.valid()) {
        std::cerr << "load failed: " << err << "\n";
        return 1;
    }
    const auto& d = bundle.dims();
    std::cout << "models: " << dir << "\n";
    std::cout << "variant: " << d.variant_ms << "ms  chunk=" << d.chunk << " block=" << d.block
              << " asr_window=" << d.asr_window << " family=" << d.family << "\n";
    return 0;
}

int CmdVoices(const Args& a) {
    auto list = Voice::List(a.get("dir", "timbres"));
    for (auto& v : list) {
        std::cout << v.name << "  id=" << v.id << "  family=" << v.family
                  << "  kind=" << (v.kind == 1 ? "finetuned" : "zero-shot")
                  << "  bytes=" << v.payload_len << "\n";
    }
    std::cout << list.size() << " voice(s)\n";
    return 0;
}

int CmdPack(const Args& a) {
    std::string err;
    std::vector<float> emb, k, v;
    if (!ReadF32File(a.get("embedding"), &emb, &err) ||
        !ReadF32File(a.get("gtm-k"), &k, &err) || !ReadF32File(a.get("gtm-v"), &v, &err)) {
        std::cerr << err << "\n";
        return 1;
    }
    std::vector<uint8_t> dit;
    std::string dit_path = a.get("dit");
    if (!dit_path.empty() && !ReadFileBytes(dit_path, &dit, &err)) {
        std::cerr << err << "\n";
        return 1;
    }
    std::string meta = a.get("meta");
    if (!meta.empty() && meta[0] != '{') {
        std::ifstream mf(meta, std::ios::binary);
        if (mf) {
            std::ostringstream ss;
            ss << mf.rdbuf();
            meta = ss.str();
        }
    }
    std::vector<uint8_t> dit_steady;
    if (!a.get("dit-steady").empty()) {
        if (!ReadFileBytes(a.get("dit-steady"), &dit_steady, &err)) {
            std::cerr << "pack failed: " << err << "\n";
            return 1;
        }
    }
    if (!Voice::Create(a.get("name", "voice"), a.get("family", "meanvc2-120ms-v1"), emb, k, v, dit,
                       dit_steady, meta, a.get("private-key", "keys/issuer_ec_private.bin"),
                       a.get("out"), &err)) {
        std::cerr << "pack failed: " << err << "\n";
        return 1;
    }
    std::cout << "wrote " << a.get("out") << "\n";
    return 0;
}

int CmdSpeakerEmbed(const Args& a) {
    const std::string model_path = a.get("model", "models/speaker/speaker.onnx");
    const std::string out_dir = a.get("out-dir", "results/speaker_emb");
    const int threads = std::stoi(a.get("threads", "2"));
    std::string err;
    auto session = CreateSession(model_path, threads, a.has("cuda"), &err);
    if (!session) {
        std::cerr << "load speaker model failed: " << err << "\n";
        return 1;
    }
    std::ifstream list(a.get("list"));
    if (!list) {
        std::cerr << "--list is required\n";
        return 1;
    }
    std::filesystem::create_directories(out_dir);
    int done = 0, skipped = 0, failed = 0;
    std::string line;
    while (std::getline(list, line)) {
        const auto first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        const auto last = line.find_last_not_of(" \t\r\n");
        line = line.substr(first, last - first + 1);
        if (!line.empty() && line[0] == '#') continue;
        std::filesystem::path p(line);
        const std::string stem = p.stem().string();
        const std::filesystem::path dst = std::filesystem::path(out_dir) / (stem + ".f32");
        if (std::filesystem::exists(dst)) {
            ++skipped;
            continue;
        }
        Audio audio;
        if (!ReadWav(line, &audio, &err)) {
            std::cerr << "[skip] " << line << ": " << err << "\n";
            ++failed;
            continue;
        }
        if (audio.sample_rate != 16000) {
            audio.samples = Resample(audio.samples, audio.sample_rate, 16000);
            audio.sample_rate = 16000;
        }
        try {
            std::vector<Ort::Value> inputs;
            inputs.push_back(FloatTensor(audio.samples.data(), audio.samples.size(),
                                         {1, (int64_t)audio.samples.size()}));
            auto outs = Run(*session, {"wav"}, inputs, {"embedding"});
            auto emb = ReadFloat(outs[0]);
            std::ofstream f(dst, std::ios::binary);
            f.write((const char*)emb.data(), (std::streamsize)(emb.size() * sizeof(float)));
            ++done;
        } catch (const std::exception& e) {
            std::cerr << "[fail] " << line << ": " << e.what() << "\n";
            ++failed;
        }
        if ((done + failed) % 100 == 0) {
            std::cout << "[speaker] done=" << done << " skipped=" << skipped
                      << " failed=" << failed << "\n";
        }
    }
    std::cout << "[speaker] finished done=" << done << " skipped=" << skipped
              << " failed=" << failed << " -> " << out_dir << "\n";
    return failed == 0 ? 0 : 1;
}

int CmdConvert(const Args& a) {
    const std::string models_dir = a.get("models", "models/120ms");
    const int variant = std::stoi(a.get("variant", "120"));
    const int steps = std::stoi(a.get("steps", "3"));
    const int threads = std::stoi(a.get("threads", "2"));
    const uint64_t seed = (uint64_t)std::stoull(a.get("seed", "42"));
    std::string err;

    ModelBundle bundle(models_dir, variant, threads, a.has("int8"), a.has("cuda"), &err);
    if (!bundle.valid()) {
        std::cerr << "load models failed: " << err << "\n";
        return 1;
    }
    auto voice = Voice::Load(a.get("voice"), bundle.dims().family, threads,
#ifdef MVC_DML
                             bundle.dit_cuda(),
#else
                             bundle.cuda(),
#endif
                             &err);
    if (!voice) {
        std::cerr << "load voice failed: " << err << "\n";
        return 1;
    }
    Audio audio;
    if (!ReadWav(a.get("input"), &audio, &err)) {
        std::cerr << "read wav failed: " << err << "\n";
        return 1;
    }
    const int src_rate = audio.sample_rate;
    const double src_seconds = audio.samples.size() / (double)src_rate;
    if (audio.sample_rate != 16000) {
        audio.samples = Resample(audio.samples, audio.sample_rate, 16000);
        audio.sample_rate = 16000;
    }

    Ort::Session* dit = voice->has_dit() ? voice->dit_session() : &bundle.base_dit();
    StreamingVC vc(bundle, *dit, voice->data().embedding, voice->data().k_mem, voice->data().v_mem,
                   steps, seed, voice->dit_graph());
    std::vector<float> out;
    std::vector<double> times;
    const size_t step = 2560;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t pos = 0; pos < audio.samples.size(); pos += step) {
        const size_t n = std::min(step, audio.samples.size() - pos);
        std::vector<float> part;
        auto c0 = std::chrono::steady_clock::now();
        vc.Process(audio.samples.data() + pos, n, &part);
        auto c1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(c1 - c0).count());
        out.insert(out.end(), part.begin(), part.end());
    }
    std::vector<float> tail;
    vc.Flush(&tail);
    out.insert(out.end(), tail.begin(), tail.end());
    vc.PrintProfile();
    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (!WriteWav16(a.get("output", "out.wav"), out.data(), out.size(), 16000, &err)) {
        std::cerr << "write wav failed: " << err << "\n";
        return 1;
    }
    std::sort(times.begin(), times.end());
    double med = times.empty() ? 0 : times[times.size() / 2];
    double p95 = times.empty() ? 0 : times[std::min(times.size() - 1, (size_t)(times.size() * 0.95))];
    std::cout << "voice       : " << voice->data().name << " (" << voice->data().id << ")\n";
    std::cout << "input       : " << src_seconds << "s @" << src_rate << "Hz\n";
    std::cout << "output      : " << out.size() / 16000.0 << "s @16000Hz\n";
    std::cout << "steps       : " << steps << "  threads=" << threads << "\n";
    std::cout << "elapsed     : " << elapsed << "s  RTF=" << (elapsed / std::max(1e-9, src_seconds))
              << "\n";
    std::cout << "per chunk   : median=" << med << "ms p95=" << p95 << "ms\n";
    std::cout << "saved       : " << a.get("output", "out.wav") << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: meanvc_cli <convert|pack|voices|info|selftest> [options]\n";
        return 1;
    }
    std::string cmd = argv[1];
    Args a = ParseArgs(argc, argv, 2);
    if (cmd == "selftest") return CmdSelftest();
    if (cmd == "info") return CmdInfo(a);
    if (cmd == "voices") return CmdVoices(a);
    if (cmd == "pack") return CmdPack(a);
    if (cmd == "speaker-embed") return CmdSpeakerEmbed(a);
    if (cmd == "convert") return CmdConvert(a);
    std::cerr << "unknown command: " << cmd << "\n";
    return 1;
}
