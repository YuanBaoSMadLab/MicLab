#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mvc::crypto {

std::vector<uint8_t> Sha256(const void* data, size_t size);
std::vector<uint8_t> HmacSha256(const std::vector<uint8_t>& key, const void* data, size_t size);
std::vector<uint8_t> HkdfSha256(const std::vector<uint8_t>& ikm,
                               const std::vector<uint8_t>& salt, const std::string& info,
                               size_t out_len);

bool AesGcmEncrypt(const std::vector<uint8_t>& key, const uint8_t nonce[12],
                   const uint8_t* aad, size_t aad_len, const uint8_t* plaintext,
                   size_t plaintext_len, std::vector<uint8_t>* ciphertext, uint8_t tag[16]);
bool AesGcmDecrypt(const std::vector<uint8_t>& key, const uint8_t nonce[12],
                   const uint8_t* aad, size_t aad_len, const uint8_t* ciphertext,
                   size_t ciphertext_len, const uint8_t tag[16], std::vector<uint8_t>* plaintext);

bool EcdsaSign(const std::vector<uint8_t>& private_key_96, const std::vector<uint8_t>& hash32,
               std::vector<uint8_t>* signature64);
bool EcdsaVerify(const uint8_t public_key_64[64], const std::vector<uint8_t>& hash32,
                 const std::vector<uint8_t>& signature);

void RandomBytes(uint8_t* out, size_t size);
std::vector<uint8_t> AppSecret();
std::vector<uint8_t> IssuerPublicKey();

}  // namespace mvc::crypto
