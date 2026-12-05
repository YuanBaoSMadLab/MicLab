#include "crypto.h"

#include <windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "embedded_keys.h"

namespace mvc::crypto {

namespace {

void Check(NTSTATUS status) {
    if (!BCRYPT_SUCCESS(status)) {
        throw std::runtime_error("BCrypt error 0x" + std::to_string((unsigned long)status));
    }
}

struct AlgHandle {
    BCRYPT_ALG_HANDLE h = nullptr;
    ~AlgHandle() {
        if (h) BCryptCloseAlgorithmProvider(h, 0);
    }
};

struct HashHandle {
    BCRYPT_HASH_HANDLE h = nullptr;
    ~HashHandle() {
        if (h) BCryptDestroyHash(h);
    }
};

struct KeyHandle {
    BCRYPT_KEY_HANDLE h = nullptr;
    ~KeyHandle() {
        if (h) BCryptDestroyKey(h);
    }
};

bool DerToRaw(const std::vector<uint8_t>& der, std::vector<uint8_t>* raw) {
    if (der.size() < 8 || der[0] != 0x30) return false;
    size_t pos = 2;
    if (der[1] & 0x80) {
        size_t n = der[1] & 0x7f;
        if (n == 0 || n > 2 || pos + n > der.size()) return false;
        pos += n;
    }
    if (pos + 2 > der.size() || der[pos] != 0x02) return false;
    size_t rlen = der[pos + 1];
    const size_t rpos = pos + 2;
    if (rpos + rlen + 2 > der.size() || der[rpos + rlen] != 0x02) return false;
    size_t slen = der[rpos + rlen + 1];
    const size_t spos = rpos + rlen + 2;
    if (spos + slen > der.size()) return false;
    const uint8_t* r = der.data() + rpos;
    const uint8_t* s = der.data() + spos;
    auto strip = [](const uint8_t* p, size_t n) {
        while (n > 1 && p[0] == 0) {
            ++p;
            --n;
        }
        return std::make_pair(p, n);
    };
    auto rr = strip(r, rlen);
    auto ss = strip(s, slen);
    if (rr.second > 32 || ss.second > 32) return false;
    raw->assign(64, 0);
    std::memcpy(raw->data() + 32 - rr.second, rr.first, rr.second);
    std::memcpy(raw->data() + 64 - ss.second, ss.first, ss.second);
    return true;
}

std::vector<uint8_t> MakeEccPrivateBlob(const std::vector<uint8_t>& d96) {
    BCRYPT_ECCKEY_BLOB header{};
    header.dwMagic = BCRYPT_ECDSA_PRIVATE_P256_MAGIC;
    header.cbKey = 32;
    std::vector<uint8_t> blob(sizeof(header) + 96);
    std::memcpy(blob.data(), &header, sizeof(header));
    std::memcpy(blob.data() + sizeof(header), d96.data(), 96);
    return blob;
}

std::vector<uint8_t> MakeEccPublicBlob(const uint8_t pub64[64]) {
    BCRYPT_ECCKEY_BLOB header{};
    header.dwMagic = BCRYPT_ECDSA_PUBLIC_P256_MAGIC;
    header.cbKey = 32;
    std::vector<uint8_t> blob(sizeof(header) + 64);
    std::memcpy(blob.data(), &header, sizeof(header));
    std::memcpy(blob.data() + sizeof(header), pub64, 64);
    return blob;
}

}  // namespace

std::vector<uint8_t> Sha256(const void* data, size_t size) {
    AlgHandle alg;
    Check(BCryptOpenAlgorithmProvider(&alg.h, BCRYPT_SHA256_ALGORITHM, nullptr, 0));
    HashHandle hash;
    Check(BCryptCreateHash(alg.h, &hash.h, nullptr, 0, nullptr, 0, 0));
    Check(BCryptHashData(hash.h, (PUCHAR)data, (ULONG)size, 0));
    std::vector<uint8_t> out(32);
    Check(BCryptFinishHash(hash.h, out.data(), 32, 0));
    return out;
}

std::vector<uint8_t> HmacSha256(const std::vector<uint8_t>& key, const void* data, size_t size) {
    AlgHandle alg;
    Check(BCryptOpenAlgorithmProvider(&alg.h, BCRYPT_SHA256_ALGORITHM, nullptr,
                                      BCRYPT_ALG_HANDLE_HMAC_FLAG));
    HashHandle hash;
    Check(BCryptCreateHash(alg.h, &hash.h, nullptr, 0, (PUCHAR)key.data(), (ULONG)key.size(), 0));
    Check(BCryptHashData(hash.h, (PUCHAR)data, (ULONG)size, 0));
    std::vector<uint8_t> out(32);
    Check(BCryptFinishHash(hash.h, out.data(), 32, 0));
    return out;
}

std::vector<uint8_t> HkdfSha256(const std::vector<uint8_t>& ikm,
                               const std::vector<uint8_t>& salt, const std::string& info,
                               size_t out_len) {
    std::vector<uint8_t> prk = HmacSha256(salt, ikm.data(), ikm.size());
    std::vector<uint8_t> okm;
    std::vector<uint8_t> t;
    uint8_t counter = 1;
    while (okm.size() < out_len) {
        std::vector<uint8_t> msg = t;
        msg.insert(msg.end(), info.begin(), info.end());
        msg.push_back(counter++);
        t = HmacSha256(prk, msg.data(), msg.size());
        okm.insert(okm.end(), t.begin(), t.end());
        if (counter == 0) break;
    }
    okm.resize(out_len);
    return okm;
}

bool AesGcmEncrypt(const std::vector<uint8_t>& key, const uint8_t nonce[12], const uint8_t* aad,
                   size_t aad_len, const uint8_t* plaintext, size_t plaintext_len,
                   std::vector<uint8_t>* ciphertext, uint8_t tag[16]) {
    try {
        AlgHandle alg;
        Check(BCryptOpenAlgorithmProvider(&alg.h, BCRYPT_AES_ALGORITHM, nullptr, 0));
        Check(BCryptSetProperty(alg.h, BCRYPT_CHAINING_MODE, (PUCHAR)BCRYPT_CHAIN_MODE_GCM,
                                sizeof(BCRYPT_CHAIN_MODE_GCM), 0));
        KeyHandle keyh;
        Check(BCryptGenerateSymmetricKey(alg.h, &keyh.h, nullptr, 0, (PUCHAR)key.data(),
                                         (ULONG)key.size(), 0));

        BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO info;
        BCRYPT_INIT_AUTH_MODE_INFO(info);
        info.pbNonce = (PUCHAR)nonce;
        info.cbNonce = 12;
        info.pbAuthData = (PUCHAR)aad;
        info.cbAuthData = (ULONG)aad_len;
        info.pbTag = tag;
        info.cbTag = 16;

        ciphertext->resize(plaintext_len);
        ULONG out_len = 0;
        Check(BCryptEncrypt(keyh.h, (PUCHAR)plaintext, (ULONG)plaintext_len, &info, nullptr, 0,
                            ciphertext->data(), (ULONG)ciphertext->size(), &out_len, 0));
        ciphertext->resize(out_len);
        return true;
    } catch (...) {
        return false;
    }
}

bool AesGcmDecrypt(const std::vector<uint8_t>& key, const uint8_t nonce[12], const uint8_t* aad,
                   size_t aad_len, const uint8_t* ciphertext, size_t ciphertext_len,
                   const uint8_t tag[16], std::vector<uint8_t>* plaintext) {
    try {
        AlgHandle alg;
        Check(BCryptOpenAlgorithmProvider(&alg.h, BCRYPT_AES_ALGORITHM, nullptr, 0));
        Check(BCryptSetProperty(alg.h, BCRYPT_CHAINING_MODE, (PUCHAR)BCRYPT_CHAIN_MODE_GCM,
                                sizeof(BCRYPT_CHAIN_MODE_GCM), 0));
        KeyHandle keyh;
        Check(BCryptGenerateSymmetricKey(alg.h, &keyh.h, nullptr, 0, (PUCHAR)key.data(),
                                         (ULONG)key.size(), 0));

        BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO info;
        BCRYPT_INIT_AUTH_MODE_INFO(info);
        info.pbNonce = (PUCHAR)nonce;
        info.cbNonce = 12;
        info.pbAuthData = (PUCHAR)aad;
        info.cbAuthData = (ULONG)aad_len;
        info.pbTag = (PUCHAR)tag;
        info.cbTag = 16;

        plaintext->resize(ciphertext_len);
        ULONG out_len = 0;
        Check(BCryptDecrypt(keyh.h, (PUCHAR)ciphertext, (ULONG)ciphertext_len, &info, nullptr, 0,
                            plaintext->data(), (ULONG)plaintext->size(), &out_len, 0));
        plaintext->resize(out_len);
        return true;
    } catch (...) {
        return false;
    }
}

bool EcdsaSign(const std::vector<uint8_t>& private_key_96, const std::vector<uint8_t>& hash32,
               std::vector<uint8_t>* signature64) {
    if (private_key_96.size() != 96 || hash32.size() != 32) return false;
    try {
        AlgHandle alg;
        Check(BCryptOpenAlgorithmProvider(&alg.h, BCRYPT_ECDSA_P256_ALGORITHM, nullptr, 0));
        auto blob = MakeEccPrivateBlob(private_key_96);
        KeyHandle key;
        Check(BCryptImportKeyPair(alg.h, nullptr, BCRYPT_ECCPRIVATE_BLOB, &key.h, blob.data(),
                                  (ULONG)blob.size(), 0));
        std::vector<uint8_t> sig(128);
        ULONG sig_len = 0;
        Check(BCryptSignHash(key.h, nullptr, (PUCHAR)hash32.data(), 32, sig.data(),
                             (ULONG)sig.size(), &sig_len, 0));
        sig.resize(sig_len);
        if (sig.size() == 64) {
            *signature64 = std::move(sig);
            return true;
        }
        return DerToRaw(sig, signature64);
    } catch (...) {
        return false;
    }
}

bool EcdsaVerify(const uint8_t public_key_64[64], const std::vector<uint8_t>& hash32,
                 const std::vector<uint8_t>& signature) {
    if (hash32.size() != 32) return false;
    std::vector<uint8_t> sig = signature;
    if (sig.size() != 64) {
        std::vector<uint8_t> raw;
        if (!DerToRaw(sig, &raw)) return false;
        sig = std::move(raw);
    }
    try {
        AlgHandle alg;
        Check(BCryptOpenAlgorithmProvider(&alg.h, BCRYPT_ECDSA_P256_ALGORITHM, nullptr, 0));
        auto blob = MakeEccPublicBlob(public_key_64);
        KeyHandle key;
        Check(BCryptImportKeyPair(alg.h, nullptr, BCRYPT_ECCPUBLIC_BLOB, &key.h, blob.data(),
                                  (ULONG)blob.size(), 0));
        NTSTATUS st = BCryptVerifySignature(key.h, nullptr, (PUCHAR)hash32.data(), 32,
                                            sig.data(), (ULONG)sig.size(), 0);
        return BCRYPT_SUCCESS(st);
    } catch (...) {
        return false;
    }
}

void RandomBytes(uint8_t* out, size_t size) {
    Check(BCryptGenRandom(nullptr, out, (ULONG)size, BCRYPT_USE_SYSTEM_PREFERRED_RNG));
}

std::vector<uint8_t> AppSecret() {
    std::vector<uint8_t> out(32);
    for (int i = 0; i < 32; ++i) out[i] = kAppSecretXor[i] ^ kAppSecretMask[i];
    return out;
}

std::vector<uint8_t> IssuerPublicKey() { return std::vector<uint8_t>(kIssuerPub, kIssuerPub + 64); }

}  // namespace mvc::crypto
