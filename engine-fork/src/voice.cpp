#include "voice.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "crypto.h"
#include "embedded_keys.h"

namespace mvc {

namespace fs = std::filesystem;

namespace {

constexpr size_t kHeaderSize = 256;
constexpr size_t kAadSize = 168;  // header bytes before the GCM tag
constexpr size_t kPackIdOff = 12;
constexpr size_t kFamilyOff = 28;
constexpr size_t kNameOff = 60;
constexpr size_t kLocaleOff = 124;
constexpr size_t kCreatedOff = 140;
constexpr size_t kPayloadLenOff = 148;
constexpr size_t kMetaLenOff = 152;
constexpr size_t kNonceOff = 156;
constexpr size_t kTagOff = 168;
constexpr size_t kSigOff = 184;
constexpr uint16_t kPackVersion = 1;
constexpr char kPackMagic[4] = {'M', 'V', 'T', '1'};
constexpr char kPayloadMagic[4] = {'M', 'V', 'P', '1'};

uint32_t GetU32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}
uint64_t GetU64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
void PutU16(std::vector<uint8_t>& b, size_t off, uint16_t v) {
    b[off] = (uint8_t)(v & 0xff);
    b[off + 1] = (uint8_t)((v >> 8) & 0xff);
}
void PutU32(std::vector<uint8_t>& b, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) b[off + i] = (uint8_t)((v >> (8 * i)) & 0xff);
}
void PutU64(std::vector<uint8_t>& b, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) b[off + i] = (uint8_t)((v >> (8 * i)) & 0xff);
}
uint16_t GetU16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

std::string HexId(const uint8_t* p, size_t n) {
    std::ostringstream ss;
    ss << std::hex << std::setfill('0');
    for (size_t i = 0; i < n; ++i) ss << std::setw(2) << (unsigned)p[i];
    return ss.str();
}

void AppendU16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back((uint8_t)(v & 0xff));
    b.push_back((uint8_t)((v >> 8) & 0xff));
}
void AppendU32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t)((v >> (8 * i)) & 0xff));
}
void AppendBytes(std::vector<uint8_t>& b, const void* p, size_t n) {
    const uint8_t* q = (const uint8_t*)p;
    b.insert(b.end(), q, q + n);
}
void AppendFloats(std::vector<uint8_t>& b, const std::vector<float>& v) {
    AppendU32(b, (uint32_t)v.size());
    AppendBytes(b, v.data(), v.size() * sizeof(float));
}

std::vector<uint8_t> HeaderAad(const std::vector<uint8_t>& file) {
    return std::vector<uint8_t>(file.begin(), file.begin() + kAadSize);
}

bool ParsePayload(const std::vector<uint8_t>& p, VoiceData* out, std::string* err) {
    if (p.size() < 12 || std::memcmp(p.data(), kPayloadMagic, 4) != 0) {
        if (err) *err = "bad payload magic";
        return false;
    }
    const uint16_t version = GetU16(p.data() + 4);
    if (version != 1) {
        if (err) *err = "unsupported payload version";
        return false;
    }
    size_t pos = 8;
    auto read_u32 = [&](uint32_t* v) {
        if (pos + 4 > p.size()) return false;
        *v = GetU32(p.data() + pos);
        pos += 4;
        return true;
    };
    auto read_floats = [&](std::vector<float>* v) {
        uint32_t n = 0;
        if (!read_u32(&n)) return false;
        if (pos + (size_t)n * 4 > p.size()) return false;
        v->resize(n);
        std::memcpy(v->data(), p.data() + pos, (size_t)n * 4);
        pos += (size_t)n * 4;
        return true;
    };
    out->kind = GetU16(p.data() + 6);
    if (!read_floats(&out->embedding)) {
        if (err) *err = "truncated embedding";
        return false;
    }
    if (!read_floats(&out->k_mem) || !read_floats(&out->v_mem)) {
        if (err) *err = "truncated gtm";
        return false;
    }
    uint32_t dit_len = 0;
    if (!read_u32(&dit_len) || pos + dit_len > p.size()) {
        if (err) *err = "truncated dit";
        return false;
    }
    out->dit_onnx.assign(p.begin() + pos, p.begin() + pos + dit_len);
    pos += dit_len;
    uint32_t meta_len = 0;
    if (!read_u32(&meta_len) || pos + meta_len > p.size()) {
        if (err) *err = "truncated meta";
        return false;
    }
    out->meta_json.assign((const char*)p.data() + pos, meta_len);
    pos += meta_len;
    if (pos + 4 <= p.size()) {
        uint32_t steady_len = 0;
        if (!read_u32(&steady_len) || pos + steady_len > p.size()) {
            if (err) *err = "truncated steady dit";
            return false;
        }
        out->dit_steady_onnx.assign(p.begin() + pos, p.begin() + pos + steady_len);
    }
    if (out->embedding.size() != 256 || out->k_mem.size() != 8192 ||
        out->v_mem.size() != 8192) {
        if (err) *err = "unexpected tensor sizes";
        return false;
    }
    return true;
}

std::vector<uint8_t> BuildPayload(const std::vector<float>& embedding,
                                  const std::vector<float>& k_mem,
                                  const std::vector<float>& v_mem,
                                  const std::vector<uint8_t>& dit_onnx,
                                  const std::vector<uint8_t>& dit_steady_onnx,
                                  const std::string& meta_json, uint16_t kind) {
    std::vector<uint8_t> p;
    p.insert(p.end(), kPayloadMagic, kPayloadMagic + 4);
    AppendU16(p, 1);
    AppendU16(p, kind);
    AppendFloats(p, embedding);
    AppendFloats(p, k_mem);
    AppendFloats(p, v_mem);
    AppendU32(p, (uint32_t)dit_onnx.size());
    AppendBytes(p, dit_onnx.data(), dit_onnx.size());
    AppendU32(p, (uint32_t)meta_json.size());
    AppendBytes(p, meta_json.data(), meta_json.size());
    AppendU32(p, (uint32_t)dit_steady_onnx.size());
    AppendBytes(p, dit_steady_onnx.data(), dit_steady_onnx.size());
    return p;
}

std::vector<uint8_t> DeriveKey(const uint8_t pack_id[16], const std::string& family) {
    std::vector<uint8_t> salt_input;
    const std::string prefix = "MVT1|" + family + "|";
    salt_input.insert(salt_input.end(), prefix.begin(), prefix.end());
    salt_input.insert(salt_input.end(), pack_id, pack_id + 16);
    auto salt = crypto::Sha256(salt_input.data(), salt_input.size());
    return crypto::HkdfSha256(crypto::AppSecret(), salt, "meanvc-timbre-key-v1", 32);
}

}  // namespace

bool ReadFileBytes(const std::string& path, std::vector<uint8_t>* out, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    out->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

bool ReadF32File(const std::string& path, std::vector<float>* out, std::string* err) {
    std::vector<uint8_t> bytes;
    if (!ReadFileBytes(path, &bytes, err)) return false;
    if (bytes.size() % 4 != 0) {
        if (err) *err = "not float32: " + path;
        return false;
    }
    out->resize(bytes.size() / 4);
    std::memcpy(out->data(), bytes.data(), bytes.size());
    return true;
}

std::unique_ptr<Voice> Voice::Load(const std::string& path, const std::string& expected_family,
                                   int threads, bool cuda, std::string* err) {
    std::vector<uint8_t> file;
    if (!ReadFileBytes(path, &file, err)) return nullptr;
    if (file.size() < kHeaderSize) {
        if (err) *err = "pack too small";
        return nullptr;
    }
    if (std::memcmp(file.data(), kPackMagic, 4) != 0 || GetU16(file.data() + 4) != kPackVersion) {
        if (err) *err = "bad pack magic/version";
        return nullptr;
    }
    if (GetU32(file.data() + 8) != kHeaderSize) {
        if (err) *err = "bad header size";
        return nullptr;
    }
    const uint32_t payload_len = GetU32(file.data() + kPayloadLenOff);
    if (file.size() < kHeaderSize + payload_len) {
        if (err) *err = "truncated payload";
        return nullptr;
    }
    std::string family((const char*)file.data() + kFamilyOff, 16);
    family = family.c_str();
    if (!expected_family.empty() && family != expected_family) {
        if (err) *err = "voice pack is for model '" + family + "', engine is '" + expected_family +
                        "'";
        return nullptr;
    }

    // Signature covers AAD + ciphertext.
    std::vector<uint8_t> signed_data(file.begin(), file.begin() + kAadSize);
    signed_data.insert(signed_data.end(), file.begin() + kHeaderSize,
                       file.begin() + kHeaderSize + payload_len);
    auto digest = crypto::Sha256(signed_data.data(), signed_data.size());
    std::vector<uint8_t> sig(file.begin() + kSigOff, file.begin() + kSigOff + 64);
    std::vector<std::vector<uint8_t>> trusted;
    trusted.emplace_back(kIssuerPub, kIssuerPub + 64);
    trusted.emplace_back(kPublicTrustPub, kPublicTrustPub + 64);
    if (const char* appdata = std::getenv("APPDATA")) {
        std::ifstream local(std::string(appdata) + "\\MicLab\\keys\\local_public.bin",
                            std::ios::binary);
        std::vector<uint8_t> pub((std::istreambuf_iterator<char>(local)),
                                 std::istreambuf_iterator<char>());
        if (pub.size() == 64) trusted.push_back(std::move(pub));
    }
    bool verified = false;
    for (const auto& pub : trusted) {
        if (crypto::EcdsaVerify(pub.data(), digest, sig)) { verified = true; break; }
    }
    if (!verified) {
        if (err) *err = "bad voice-pack signature";
        return nullptr;
    }

    auto key = DeriveKey(file.data() + kPackIdOff, family);
    uint8_t nonce[12];
    std::memcpy(nonce, file.data() + kNonceOff, 12);
    uint8_t tag[16];
    std::memcpy(tag, file.data() + kTagOff, 16);
    std::vector<uint8_t> plain;
    if (!crypto::AesGcmDecrypt(key, nonce, file.data(), kAadSize, file.data() + kHeaderSize,
                               payload_len, tag, &plain)) {
        if (err) *err = "cannot decrypt voice pack (wrong app key or corrupted)";
        return nullptr;
    }

    auto voice = std::unique_ptr<Voice>(new Voice());
    if (!ParsePayload(plain, &voice->data_, err)) return nullptr;
    voice->data_.id = HexId(file.data() + kPackIdOff, 16);
    voice->data_.family = family;
    voice->data_.name.assign((const char*)file.data() + kNameOff,
                             strnlen((const char*)file.data() + kNameOff, 64));
    voice->data_.locale.assign((const char*)file.data() + kLocaleOff,
                               strnlen((const char*)file.data() + kLocaleOff, 16));
    voice->data_.created = GetU64(file.data() + kCreatedOff);

    if (voice->data_.kind == 1 && !voice->data_.dit_onnx.empty()) {
        std::string e;
        voice->dit_session_ = CreateSessionFromMemory(voice->data_.dit_onnx.data(),
                                                      voice->data_.dit_onnx.size(), threads, cuda,
                                                      &e);
        if (!voice->dit_session_) {
            if (err) *err = "cannot load finetuned DiT: " + e;
            return nullptr;
        }
        if (cuda && !voice->data_.dit_steady_onnx.empty()) {
            std::string ge;
            voice->dit_graph_ = CudaGraphDit::CreateFromMemory(
                voice->data_.dit_steady_onnx.data(), voice->data_.dit_steady_onnx.size(),
                threads, 16, 36, 36, 24, 24, &ge);
        }
    } else if (voice->data_.kind == 1) {
        if (err) *err = "finetuned voice has no DiT";
        return nullptr;
    }
    return voice;
}

bool Voice::Create(const std::string& name, const std::string& family,
                   const std::vector<float>& embedding, const std::vector<float>& k_mem,
                   const std::vector<float>& v_mem, const std::vector<uint8_t>& dit_onnx,
                   const std::vector<uint8_t>& dit_steady_onnx,
                   const std::string& meta_json, const std::string& private_key_path,
                   const std::string& out_path, std::string* err) {
    if (embedding.size() != 256 || k_mem.size() != 8192 || v_mem.size() != 8192) {
        if (err) *err = "embedding must be 256, gtm k/v must be 8192 floats";
        return false;
    }
    if (family.empty() || family.size() > 16) {
        if (err) *err = "family must be 1..16 bytes";
        return false;
    }
    std::vector<uint8_t> priv;
    if (!ReadFileBytes(private_key_path, &priv, err)) return false;
    if (priv.size() != 96) {
        if (err) *err = "issuer private key must be 96 bytes (x||y||d)";
        return false;
    }

    const uint16_t kind = dit_onnx.empty() ? 0 : 1;
    auto payload = BuildPayload(embedding, k_mem, v_mem, dit_onnx, dit_steady_onnx, meta_json, kind);

    std::vector<uint8_t> header(kHeaderSize, 0);
    std::memcpy(header.data(), kPackMagic, 4);
    PutU16(header, 4, kPackVersion);
    PutU16(header, 6, kind == 1 ? 1 : 0);
    PutU32(header, 8, (uint32_t)kHeaderSize);
    crypto::RandomBytes(header.data() + kPackIdOff, 16);
    std::memcpy(header.data() + kFamilyOff, family.data(), family.size());
    auto family_hash = crypto::Sha256(family.data(), family.size());
    std::memcpy(header.data() + 44, family_hash.data(), 16);
    std::string short_name = name.substr(0, 63);
    std::memcpy(header.data() + kNameOff, short_name.data(), short_name.size());
    const uint64_t created = (uint64_t)std::chrono::duration_cast<std::chrono::seconds>(
                                 std::chrono::system_clock::now().time_since_epoch())
                                 .count();
    PutU64(header, kCreatedOff, created);
    // locale default zh-CN
    std::memcpy(header.data() + kLocaleOff, "zh-CN", 5);
    PutU32(header, kPayloadLenOff, (uint32_t)payload.size());
    PutU32(header, kMetaLenOff, (uint32_t)meta_json.size());
    crypto::RandomBytes(header.data() + kNonceOff, 12);

    auto key = DeriveKey(header.data() + kPackIdOff, family);
    std::vector<uint8_t> cipher;
    uint8_t tag[16];
    if (!crypto::AesGcmEncrypt(key, header.data() + kNonceOff, header.data(), kAadSize,
                               payload.data(), payload.size(), &cipher, tag)) {
        if (err) *err = "AES-GCM encrypt failed";
        return false;
    }
    std::memcpy(header.data() + kTagOff, tag, 16);

    std::vector<uint8_t> signed_data(header.begin(), header.begin() + kAadSize);
    signed_data.insert(signed_data.end(), cipher.begin(), cipher.end());
    auto digest = crypto::Sha256(signed_data.data(), signed_data.size());
    std::vector<uint8_t> sig;
    if (!crypto::EcdsaSign(priv, digest, &sig) || sig.size() != 64) {
        if (err) *err = "ECDSA sign failed";
        return false;
    }
    std::memcpy(header.data() + kSigOff, sig.data(), 64);

    std::ofstream f(out_path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot write " + out_path;
        return false;
    }
    f.write((const char*)header.data(), (std::streamsize)header.size());
    f.write((const char*)cipher.data(), (std::streamsize)cipher.size());
    if (!f) {
        if (err) *err = "write failed " + out_path;
        return false;
    }
    return true;
}

std::vector<VoiceSummary> Voice::List(const std::string& dir) {
    std::vector<VoiceSummary> out;
    std::error_code ec;
    if (!fs::exists(dir, ec)) return out;
    for (auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() != ".mvt") continue;
        std::vector<uint8_t> file;
        std::string err;
        if (!ReadFileBytes(entry.path().string(), &file, &err)) continue;
        if (file.size() < kHeaderSize || std::memcmp(file.data(), kPackMagic, 4) != 0) continue;
        VoiceSummary s;
        s.path = entry.path().string();
        s.id = HexId(file.data() + kPackIdOff, 16);
        s.name.assign((const char*)file.data() + kNameOff,
                      strnlen((const char*)file.data() + kNameOff, 64));
        s.family.assign((const char*)file.data() + kFamilyOff,
                        strnlen((const char*)file.data() + kFamilyOff, 16));
        s.kind = GetU16(file.data() + 6);
        s.created = GetU64(file.data() + kCreatedOff);
        s.payload_len = GetU32(file.data() + kPayloadLenOff);
        out.push_back(std::move(s));
    }
    std::sort(out.begin(), out.end(),
              [](const VoiceSummary& a, const VoiceSummary& b) { return a.name < b.name; });
    return out;
}

}  // namespace mvc
