#include "bpe_tokenizer.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <stdexcept>

#include <nlohmann/json.hpp>

// ---------------- I/O helpers ----------------
std::vector<std::string> BpeTokenizer::LoadVocab(const std::string& vocab_path) {
    std::ifstream ifs(vocab_path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open vocab file: " + vocab_path);
    }

    std::string payload((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const auto first = std::find_if_not(payload.begin(), payload.end(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    });
    if (first != payload.end() && (*first == '{' || *first == '[')) {
        nlohmann::json vocab_json = nlohmann::json::parse(payload);
        if (vocab_json.is_array()) {
            std::vector<std::string> vocab;
            vocab.reserve(vocab_json.size());
            for (const auto& token : vocab_json) {
                if (!token.is_string()) {
                    throw std::runtime_error("BPE vocab JSON array must contain only strings: " + vocab_path);
                }
                vocab.push_back(token.get<std::string>());
            }
            return vocab;
        }
        if (vocab_json.is_object()) {
            int max_id = -1;
            for (auto it = vocab_json.begin(); it != vocab_json.end(); ++it) {
                if (!it.value().is_number_integer()) {
                    throw std::runtime_error("BPE vocab JSON object values must be integer ids: " + vocab_path);
                }
                max_id = std::max(max_id, it.value().get<int>());
            }
            if (max_id < 0) {
                return {};
            }
            std::vector<std::string> vocab(static_cast<size_t>(max_id) + 1);
            for (auto it = vocab_json.begin(); it != vocab_json.end(); ++it) {
                const int id = it.value().get<int>();
                if (id < 0) {
                    throw std::runtime_error("BPE vocab JSON object contains negative id: " + vocab_path);
                }
                vocab[static_cast<size_t>(id)] = it.key();
            }
            return vocab;
        }
        throw std::runtime_error("Unsupported BPE vocab JSON format: " + vocab_path);
    }

    std::istringstream lines(payload);
    std::vector<std::string> vocab;
    vocab.reserve(50000);
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.empty()) {
            if (line.back() == '\r') {
                line.pop_back(); // strip CR
            }
            vocab.push_back(line);
        }
    }
    return vocab;
}

std::unordered_map<std::string, int> BpeTokenizer::BuildTokenToId(const std::vector<std::string>& id_to_token) {
    std::unordered_map<std::string, int> m;
    m.reserve(id_to_token.size() * 2);
    for (size_t i = 0; i < id_to_token.size(); ++i) {
        m.emplace(id_to_token[i], static_cast<int>(i));
    }
    return m;
}

std::unordered_map<std::string, int> BpeTokenizer::LoadMergesRank(const std::string& merges_path) {
    std::ifstream ifs(merges_path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open merges file: " + merges_path);
    }
    std::unordered_map<std::string, int> merges;
    merges.reserve(50000);
    std::string line;
    int rank = 0;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string a, b;
        if (!(iss >> a >> b)) continue;
        merges.emplace(PairKey(a, b), rank++);
    }
    return merges;
}

// ---------------- UTF-8 utilities ----------------

bool BpeTokenizer::IsAsciiSpace(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

bool BpeTokenizer::IsUnicodeSpace(uint32_t cp) {
    if (cp <= 0x7F) return IsAsciiSpace(static_cast<unsigned char>(cp));
    switch (cp) {
        case 0x00A0: case 0x1680:
        case 0x2000: case 0x2001: case 0x2002: case 0x2003:
        case 0x2004: case 0x2005: case 0x2006: case 0x2007:
        case 0x2008: case 0x2009: case 0x200A:
        case 0x2028: case 0x2029:
        case 0x202F: case 0x205F: case 0x3000:
            return true;
        default:
            return false;
    }
}

bool BpeTokenizer::IsUnicodeLetter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;

    // Compact coverage for the scripts that Qwen2 byte-BPE commonly sees in
    // prompts. Characters outside these punctuation/space ranges are treated
    // as letters so byte-level BPE can still merge multilingual text.
    if ((cp >= 0x00C0 && cp <= 0x02AF) ||  // Latin extensions / IPA
        (cp >= 0x0370 && cp <= 0x03FF) ||  // Greek
        (cp >= 0x0400 && cp <= 0x052F) ||  // Cyrillic
        (cp >= 0x0590 && cp <= 0x05FF) ||  // Hebrew
        (cp >= 0x0600 && cp <= 0x06FF) ||  // Arabic
        (cp >= 0x0900 && cp <= 0x0D7F) ||  // Indic scripts
        (cp >= 0x3040 && cp <= 0x30FF) ||  // Hiragana / Katakana
        (cp >= 0x3130 && cp <= 0x318F) ||  // Hangul compatibility
        (cp >= 0x3400 && cp <= 0x4DBF) ||  // CJK ext A
        (cp >= 0x4E00 && cp <= 0x9FFF) ||  // CJK
        (cp >= 0xAC00 && cp <= 0xD7AF) ||  // Hangul syllables
        (cp >= 0xF900 && cp <= 0xFAFF) ||  // CJK compatibility
        (cp >= 0x20000 && cp <= 0x2EBEF) ||
        (cp >= 0x30000 && cp <= 0x3134F)) {
        return true;
    }

    if ((cp >= 0x2000 && cp <= 0x206F) ||  // General punctuation
        (cp >= 0x2190 && cp <= 0x27BF) ||  // Arrows / symbols / dingbats
        (cp >= 0x2E00 && cp <= 0x2E7F) ||
        (cp >= 0x3000 && cp <= 0x303F) ||  // CJK punctuation
        (cp >= 0xFE10 && cp <= 0xFE6F) ||
        (cp >= 0xFF00 && cp <= 0xFF65)) { // Fullwidth punctuation
        return false;
    }

    return !IsUnicodeSpace(cp);
}

bool BpeTokenizer::IsUnicodeNumber(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    return (cp >= 0x0660 && cp <= 0x0669) ||
           (cp >= 0x06F0 && cp <= 0x06F9) ||
           (cp >= 0x0966 && cp <= 0x096F) ||
           (cp >= 0xFF10 && cp <= 0xFF19);
}

bool BpeTokenizer::IsNewline(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

bool BpeTokenizer::NextUtf8(const std::string& s, size_t& i, uint32_t& cp, size_t& cp_len) {
    if (i >= s.size()) return false;
    unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80) {
        cp = c0; cp_len = 1; ++i; return true;
    } else if ((c0 >> 5) == 0x6) {
        if (i + 1 >= s.size()) return false;
        unsigned char c1 = static_cast<unsigned char>(s[i+1]);
        if ((c1 & 0xC0) != 0x80) return false;
        cp = ((c0 & 0x1F) << 6) | (c1 & 0x3F);
        cp_len = 2; i += 2; return true;
    } else if ((c0 >> 4) == 0xE) {
        if (i + 2 >= s.size()) return false;
        unsigned char c1 = static_cast<unsigned char>(s[i+1]);
        unsigned char c2 = static_cast<unsigned char>(s[i+2]);
        if (((c1 & 0xC0) != 0x80) || ((c2 & 0xC0) != 0x80)) return false;
        cp = ((c0 & 0x0F) << 12) |
             ((c1 & 0x3F) << 6) |
             (c2 & 0x3F);
        cp_len = 3; i += 3; return true;
    } else if ((c0 >> 3) == 0x1E) {
        if (i + 3 >= s.size()) return false;
        unsigned char c1 = static_cast<unsigned char>(s[i+1]);
        unsigned char c2 = static_cast<unsigned char>(s[i+2]);
        unsigned char c3 = static_cast<unsigned char>(s[i+3]);
        if (((c1 & 0xC0) != 0x80) || ((c2 & 0xC0) != 0x80) || ((c3 & 0xC0) != 0x80)) return false;
        cp = ((c0 & 0x07) << 18) |
             ((c1 & 0x3F) << 12) |
             ((c2 & 0x3F) << 6) |
             (c3 & 0x3F);
        cp_len = 4; i += 4; return true;
    }
    return false;
}

bool BpeTokenizer::PeekUtf8(const std::string& s, size_t i, uint32_t& cp, size_t& cp_len) {
    return NextUtf8(s, i, cp, cp_len);
}

std::vector<std::string> BpeTokenizer::Utf8Chars(const std::string& s) {
    std::vector<std::string> chars;
    chars.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        size_t start = i;
        uint32_t cp; size_t cp_len;
        if (!NextUtf8(s, i, cp, cp_len)) break;
        chars.emplace_back(s.substr(start, i - start));
    }
    return chars;
}

std::vector<std::string> BpeTokenizer::PretokenizeByteLevelQwen2(const std::string& text) {
    std::vector<std::string> pieces;
    pieces.reserve(text.size() / 4 + 4);

    auto push_piece = [&](size_t start, size_t end) {
        if (end > start) {
            pieces.emplace_back(text.substr(start, end - start));
        }
    };

    auto match_contraction = [&](size_t pos, size_t& end) -> bool {
        if (pos >= text.size() || text[pos] != '\'') return false;
        static const char* forms[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
        for (const char* form : forms) {
            const size_t len = std::strlen(form);
            if (pos + len > text.size()) continue;
            bool ok = true;
            for (size_t k = 0; k < len; ++k) {
                const unsigned char a = static_cast<unsigned char>(text[pos + k]);
                const unsigned char b = static_cast<unsigned char>(form[k]);
                if (std::tolower(a) != std::tolower(b)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                end = pos + len;
                return true;
            }
        }
        return false;
    };

    auto is_non_lf_prefix = [](uint32_t cp) {
        return cp != '\r' && cp != '\n' &&
               !BpeTokenizer::IsUnicodeLetter(cp) &&
               !BpeTokenizer::IsUnicodeNumber(cp);
    };

    size_t pos = 0;
    while (pos < text.size()) {
        size_t end = pos;
        if (match_contraction(pos, end)) {
            push_piece(pos, end);
            pos = end;
            continue;
        }

        uint32_t cp = 0;
        size_t len = 0;
        if (!PeekUtf8(text, pos, cp, len)) {
            push_piece(pos, pos + 1);
            ++pos;
            continue;
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        size_t letter_start = pos;
        size_t cursor = pos;
        if (is_non_lf_prefix(cp)) {
            uint32_t next_cp = 0;
            size_t next_len = 0;
            if (PeekUtf8(text, pos + len, next_cp, next_len) && IsUnicodeLetter(next_cp)) {
                cursor = pos + len;
                letter_start = cursor;
            }
        }
        if (letter_start == pos || cursor != pos) {
            uint32_t c = 0;
            size_t c_len = 0;
            if (PeekUtf8(text, cursor, c, c_len) && IsUnicodeLetter(c)) {
                cursor += c_len;
                while (PeekUtf8(text, cursor, c, c_len) && IsUnicodeLetter(c)) {
                    cursor += c_len;
                }
                push_piece(pos, cursor);
                pos = cursor;
                continue;
            }
        }

        // \p{N}
        if (IsUnicodeNumber(cp)) {
            push_piece(pos, pos + len);
            pos += len;
            continue;
        }

        //  ?[^\s\p{L}\p{N}]+[\r\n]*
        size_t punct_start = pos;
        size_t punct_cursor = pos;
        if (cp == ' ') {
            uint32_t next_cp = 0;
            size_t next_len = 0;
            if (PeekUtf8(text, pos + len, next_cp, next_len) &&
                !IsUnicodeSpace(next_cp) &&
                !IsUnicodeLetter(next_cp) &&
                !IsUnicodeNumber(next_cp)) {
                punct_cursor = pos + len;
            }
        }
        if (punct_cursor == pos &&
            !IsUnicodeSpace(cp) &&
            !IsUnicodeLetter(cp) &&
            !IsUnicodeNumber(cp)) {
            punct_cursor = pos;
        }
        if (punct_cursor != pos || (!IsUnicodeSpace(cp) && !IsUnicodeLetter(cp) && !IsUnicodeNumber(cp))) {
            uint32_t c = 0;
            size_t c_len = 0;
            bool consumed = false;
            while (PeekUtf8(text, punct_cursor, c, c_len) &&
                   !IsUnicodeSpace(c) &&
                   !IsUnicodeLetter(c) &&
                   !IsUnicodeNumber(c)) {
                punct_cursor += c_len;
                consumed = true;
            }
            while (PeekUtf8(text, punct_cursor, c, c_len) && IsNewline(c)) {
                punct_cursor += c_len;
            }
            if (consumed) {
                push_piece(punct_start, punct_cursor);
                pos = punct_cursor;
                continue;
            }
        }

        // \s*[\r\n]+, \s+(?!\S), \s+
        if (IsUnicodeSpace(cp)) {
            size_t ws_end = pos + len;
            bool has_newline = IsNewline(cp);
            uint32_t c = 0;
            size_t c_len = 0;
            while (PeekUtf8(text, ws_end, c, c_len) && IsUnicodeSpace(c)) {
                has_newline = has_newline || IsNewline(c);
                ws_end += c_len;
            }
            (void)has_newline;
            push_piece(pos, ws_end);
            pos = ws_end;
            continue;
        }

        push_piece(pos, pos + len);
        pos += len;
    }

    return pieces;
}

// ---------------- Byte Encoder/Decoder (New Logic) ----------------

void BpeTokenizer::InitByteMaps() {
    byte_encoder_.resize(256, 0);
    byte_decoder_.clear();

    // Logic based on GPT-2 byte encoder (map printable chars to themselves, others to 256+)
    auto is_printable = [](int b) {
        return (b >= '!' && b <= '~')     // '!' to '~'
                || (b >= 161 && b <= 172)  // '¡' to '¬'
                || (b >= 174 && b <= 255); // '®' to 'ÿ'
    };

    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (is_printable(b)) {
            byte_encoder_[b] = static_cast<uint32_t>(b);
        } else {
            byte_encoder_[b] = static_cast<uint32_t>(256 + n);
            n++;
        }
        // Build decoder map
        byte_decoder_[byte_encoder_[b]] = static_cast<uint8_t>(b);
    }
}

std::string BpeTokenizer::ByteEncode(const std::string& text) const {
    std::string out;
    out.reserve(text.size() * 2);

    for (unsigned char b : text) {
        uint32_t cp = byte_encoder_[b];
        // Append cp as UTF-8
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>((cp >> 6) | 0xC0);
            out += static_cast<char>((cp & 0x3F) | 0x80);
        } else if (cp < 0x10000) {
            out += static_cast<char>((cp >> 12) | 0xE0);
            out += static_cast<char>(((cp >> 6) & 0x3F) | 0x80);
            out += static_cast<char>((cp & 0x3F) | 0x80);
        } else {
            out += static_cast<char>((cp >> 18) | 0xF0);
            out += static_cast<char>(((cp >> 12) & 0x3F) | 0x80);
            out += static_cast<char>(((cp >> 6) & 0x3F) | 0x80);
            out += static_cast<char>((cp & 0x3F) | 0x80);
        }
    }
    return out;
}

std::string BpeTokenizer::ByteDecode(const std::string& text) const {
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    uint32_t cp; size_t len;
    while (i < text.size()) {
        if (!NextUtf8(text, i, cp, len)) break;

        auto it = byte_decoder_.find(cp);
        if (it != byte_decoder_.end()) {
            out += static_cast<char>(it->second);
        } else {
            // If codepoint is not in byte map, usually we ignore it or keep it
            // if it's part of a special token that wasn't filtered.
            // Here we ignore unmapped chars to ensure pure byte restoration.
        }
    }
    return out;
}

// ---------------- Pretokenizer ----------------
std::vector<std::string> BpeTokenizer::PretokenizeSentencePiece(const std::string& text) {
    static const std::string ws_mark = "▁";
    std::vector<std::string> out;
    std::string curr;
    curr.reserve(text.size());

    size_t i = 0;
    while (i < text.size()) {
        uint32_t cp; size_t len;
        if (!NextUtf8(text, i, cp, len)) break;
        if (IsUnicodeSpace(cp)) {
            if (!curr.empty()) {
                out.push_back(ws_mark + curr);
                curr.clear();
            }
        } else {
            curr.append(text, i - len, len);
        }
    }
    if (!curr.empty()) {
        out.push_back(ws_mark + curr);
    }
    return out;
}

// ---------------- BPE core ----------------

std::string BpeTokenizer::PairKey(const std::string& a, const std::string& b) {
    std::string key;
    key.reserve(a.size() + 1 + b.size());
    key.append(a);
    key.push_back('\t');
    key.append(b);
    return key;
}

const std::vector<std::string>& BpeTokenizer::BpeForPieceCached(const std::string& piece) const {
    {
        std::lock_guard<std::mutex> g(cache_mu_);
        auto it = bpe_cache_.find(piece);
        if (it != bpe_cache_.end()) return it->second;
    }
    auto tokens = BpeForPiece(piece);
    {
        std::lock_guard<std::mutex> g(cache_mu_);
        auto [it, _] = bpe_cache_.emplace(piece, std::move(tokens));
        return it->second;
    }
}

std::vector<std::string> BpeTokenizer::BpeForPiece(const std::string& piece) const {
    std::vector<std::string> symbols = Utf8Chars(piece);
    if (symbols.size() <= 1) return symbols;

    while (symbols.size() >= 2) {
        int best_rank = std::numeric_limits<int>::max();
        int best_i = -1;

        for (int i = 0; i + 1 < static_cast<int>(symbols.size()); ++i) {
            std::string key = PairKey(symbols[i], symbols[i + 1]);
            auto it = merges_rank_.find(key);
            if (it != merges_rank_.end()) {
                int r = it->second;
                if (r < best_rank) {
                    best_rank = r;
                    best_i = i;
                }
            }
        }
        if (best_i < 0) break;

        symbols[best_i] += symbols[best_i + 1];
        symbols.erase(symbols.begin() + best_i + 1);
    }
    return symbols;
}

void BpeTokenizer::TokensToIds(const std::vector<std::string>& tokens, std::vector<int>& out) const {
    for (const auto& t : tokens) {
        auto it = token_to_id_.find(t);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        } else if (fallback_to_chars_) {
            auto chars = Utf8Chars(t);
            for (const auto& ch : chars) {
                auto it2 = token_to_id_.find(ch);
                if (it2 != token_to_id_.end()) {
                    out.push_back(it2->second);
                } else if (special_ids_.unk_id >= 0) {
                    out.push_back(special_ids_.unk_id);
                }
            }
        } else if (special_ids_.unk_id >= 0) {
            out.push_back(special_ids_.unk_id);
        }
    }
}

// ---------------- Move semantics ----------------
BpeTokenizer::BpeTokenizer(BpeTokenizer&& other) noexcept
    : id_to_token_(std::move(other.id_to_token_)),
      token_to_id_(std::move(other.token_to_id_)),
      merges_rank_(std::move(other.merges_rank_)),
      special_ids_(other.special_ids_),
      fallback_to_chars_(other.fallback_to_chars_),
      additional_special_tokens_(std::move(other.additional_special_tokens_)),
      additional_special_token_ids_(std::move(other.additional_special_token_ids_)),
      additional_special_token_to_id_(std::move(other.additional_special_token_to_id_)),
      additional_special_id_set_(std::move(other.additional_special_id_set_)),
      use_byte_encoder_(other.use_byte_encoder_),
      byte_encoder_(std::move(other.byte_encoder_)),
      byte_decoder_(std::move(other.byte_decoder_)) {
    // 迁移缓存（为安全起见加锁）
    std::lock_guard<std::mutex> lk(other.cache_mu_);
    bpe_cache_ = std::move(other.bpe_cache_);
    // cache_mu_ 自身是新构造的 mutex
}

BpeTokenizer& BpeTokenizer::operator=(BpeTokenizer&& other) noexcept {
    if (this != &other) {
        // 同时锁两边，避免数据竞争
        std::scoped_lock lk(cache_mu_, other.cache_mu_);
        id_to_token_ = std::move(other.id_to_token_);
        token_to_id_ = std::move(other.token_to_id_);
        merges_rank_ = std::move(other.merges_rank_);
        special_ids_ = other.special_ids_;
        fallback_to_chars_ = other.fallback_to_chars_;
        additional_special_tokens_ = std::move(other.additional_special_tokens_);
        additional_special_token_ids_ = std::move(other.additional_special_token_ids_);
        additional_special_token_to_id_ = std::move(other.additional_special_token_to_id_);
        additional_special_id_set_ = std::move(other.additional_special_id_set_);
        use_byte_encoder_ = other.use_byte_encoder_;
        byte_encoder_ = std::move(other.byte_encoder_);
        byte_decoder_ = std::move(other.byte_decoder_);
        bpe_cache_ = std::move(other.bpe_cache_);
        // cache_mu_ 仍为当前对象自己的 mutex
    }
    return *this;
}

// ---------------- Public APIs ----------------
BpeTokenizer BpeTokenizer::LoadFromFiles(const std::string& vocab_path,
                                         const std::string& merges_path,
                                         const SpecialTokensConfig& spec,
                                         bool add_special_if_missing,
                                         bool fallback_to_chars,
                                         bool use_byte_encoder) {
    BpeTokenizer tok;
    tok.id_to_token_ = LoadVocab(vocab_path);
    if (tok.id_to_token_.empty()) {
        throw std::runtime_error("Vocab is empty: " + vocab_path);
    }
    tok.token_to_id_ = BuildTokenToId(tok.id_to_token_);
    tok.merges_rank_ = LoadMergesRank(merges_path);
    tok.fallback_to_chars_ = fallback_to_chars;
    tok.use_byte_encoder_ = use_byte_encoder;

    if (tok.use_byte_encoder_) {
        tok.InitByteMaps();
    }

    tok.EnsureSpecialTokens(spec, add_special_if_missing);
    // 显式移动，避免 MSVC 尝试拷贝
    return std::move(tok);
}

void BpeTokenizer::EnsureSpecialTokens(const SpecialTokensConfig& spec, bool add_if_missing) {
    auto ensure = [&](const std::optional<std::string>& name, int& id_slot) {
        if (!name.has_value()) { id_slot = -1; return; }
        auto it = token_to_id_.find(*name);
        if (it != token_to_id_.end()) {
            id_slot = it->second;
            return;
        }
        if (!add_if_missing) {
            id_slot = -1;
            return;
        }
        id_slot = static_cast<int>(id_to_token_.size());
        id_to_token_.push_back(*name);
        token_to_id_.emplace(*name, id_slot);
    };

    ensure(spec.bos_token, special_ids_.bos_id);
    ensure(spec.eos_token, special_ids_.eos_id);
    ensure(spec.unk_token, special_ids_.unk_id);
    ensure(spec.sep_token, special_ids_.sep_id);
    ensure(spec.pad_token, special_ids_.pad_id);
    ensure(spec.cls_token, special_ids_.cls_id);
    ensure(spec.mask_token, special_ids_.mask_id);
}

void BpeTokenizer::AddAdditionalSpecialToken(const std::string& token,
                                             bool add_if_missing) {
    if (token.empty()) return;

    // 已经是 additional_special_token 的话直接返回
    auto it_exist = additional_special_token_to_id_.find(token);
    if (it_exist != additional_special_token_to_id_.end()) {
        return;
    }

    int id = -1;
    auto it = token_to_id_.find(token);
    if (it != token_to_id_.end()) {
        id = it->second;
    } else if (add_if_missing) {
        id = static_cast<int>(id_to_token_.size());
        id_to_token_.push_back(token);
        token_to_id_.emplace(token, id);
    } else {
        // 既不在 vocab 中，也不允许新增，直接忽略
        return;
    }

    additional_special_tokens_.push_back(token);
    additional_special_token_ids_.push_back(id);
    additional_special_token_to_id_.emplace(token, id);
    additional_special_id_set_.insert(id);
}

void BpeTokenizer::AddAddedToken(const std::string& token,
                                 int id,
                                 bool special) {
    if (token.empty() || id < 0) return;

    auto it_exist = additional_special_token_to_id_.find(token);
    if (it_exist != additional_special_token_to_id_.end()) {
        if (special) {
            additional_special_id_set_.insert(it_exist->second);
        }
        return;
    }

    const size_t slot = static_cast<size_t>(id);
    if (slot >= id_to_token_.size()) {
        id_to_token_.resize(slot + 1);
    }
    if (!id_to_token_[slot].empty() && id_to_token_[slot] != token) {
        throw std::runtime_error("Added token id collides with existing vocab token: " + token);
    }
    id_to_token_[slot] = token;
    token_to_id_[token] = id;

    additional_special_tokens_.push_back(token);
    additional_special_token_ids_.push_back(id);
    additional_special_token_to_id_.emplace(token, id);
    if (special) {
        additional_special_id_set_.insert(id);
    }
}

void BpeTokenizer::SetAdditionalSpecialTokens(const std::vector<std::string>& tokens,
                                              bool add_if_missing) {
    additional_special_tokens_.clear();
    additional_special_token_ids_.clear();
    additional_special_token_to_id_.clear();
    additional_special_id_set_.clear();

    for (const auto& t : tokens) {
        AddAdditionalSpecialToken(t, add_if_missing);
    }
}

std::vector<int> BpeTokenizer::encode(const std::string& text,
                                      bool add_bos,
                                      bool add_eos,
                                      bool add_cls,
                                      bool add_sep) const {
    std::vector<int> ids;
    ids.reserve(text.size() / 2 + 8);

    if (add_cls && special_ids_.cls_id >= 0) ids.push_back(special_ids_.cls_id);
    if (add_bos && special_ids_.bos_id >= 0) ids.push_back(special_ids_.bos_id);

    // 先在原始串中按子串匹配 additional_special_tokens；
    // 命中时：
    //   1) flush 之前累积的普通文本（走 SentencePiece+BPE）
    //   2) 直接输出 special id
    std::string buffer;
    buffer.reserve(text.size());

    auto flush_buffer = [&]() {
        if (buffer.empty()) return;

        if (use_byte_encoder_) {
            for (const auto& piece : PretokenizeByteLevelQwen2(buffer)) {
                std::string encoded_s = ByteEncode(piece);
                const auto& toks = BpeForPieceCached(encoded_s);
                TokensToIds(toks, ids);
            }
        } else {
            auto pieces = PretokenizeSentencePiece(buffer);
            for (const auto& p : pieces) {
                const auto& toks = BpeForPieceCached(p);
                TokensToIds(toks, ids);
            }
        }
        buffer.clear();
    };

    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        int matched_index = -1;
        size_t matched_len = 0;

        // longest match：若多个 special token 共享前缀，选择更长的那个
        if (!additional_special_tokens_.empty()) {
            for (size_t k = 0; k < additional_special_tokens_.size(); ++k) {
                const std::string& sp = additional_special_tokens_[k];
                if (sp.empty()) continue;
                size_t len = sp.size();
                if (len <= matched_len) continue;
                if (i + len <= n && text.compare(i, len, sp) == 0) {
                    matched_index = static_cast<int>(k);
                    matched_len = len;
                }
            }
        }

        if (matched_index >= 0) {
            flush_buffer();
            ids.push_back(additional_special_token_ids_[matched_index]);
            i += matched_len;
            continue;
        }

        buffer.push_back(text[i]);
        ++i;
    }

    flush_buffer();

    if (add_sep && special_ids_.sep_id >= 0) ids.push_back(special_ids_.sep_id);
    if (add_eos && special_ids_.eos_id >= 0) ids.push_back(special_ids_.eos_id);
    return ids;
}

std::string BpeTokenizer::decode(const std::vector<int>& ids, bool skip_special_tokens) const {
    std::string s;
    s.reserve(ids.size() * 3);
    for (int id : ids) {
        if (id < 0 || id >= static_cast<int>(id_to_token_.size())) continue;
        const std::string& tok = id_to_token_[id];

        bool is_special =
            id == special_ids_.bos_id || id == special_ids_.eos_id ||
            id == special_ids_.unk_id || id == special_ids_.sep_id ||
            id == special_ids_.pad_id || id == special_ids_.cls_id ||
            id == special_ids_.mask_id ||
            (additional_special_id_set_.find(id) != additional_special_id_set_.end());

        if (skip_special_tokens && is_special) continue;

        if (tok == "\\t")
            s += '\t';
        else if (tok == "\\n")
            s += '\n';
        else if (tok == "\\r")
            s += '\r';
        else
            s += tok;
    }

    if (!s.empty()) {
        // Branch based on encoding mode
        if (use_byte_encoder_) {
            return ByteDecode(s);
        } else {
            std::string out;
            out.reserve(s.size());
            size_t i = 0;
            while (i < s.size()) {
                uint32_t cp; size_t len;
                if (!NextUtf8(s, i, cp, len)) break;
                if (cp == 0x2581) {
                    out.push_back(' ');
                } else {
                    out.append(s, i - len, len);
                }
            }
            size_t b = 0;
            while (b < out.size() && out[b] == ' ') ++b;
            if (b > 0) out.erase(0, b);
            return out;
        }
    }
    return s;
}
