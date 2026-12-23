#pragma once

#include <cstring>
#include <fstream>
#include <limits>
#include <variant>
#include "inference_task/inference_process.h"
#include "lattisense/cxx_sdk_v2/cxx_fhe_task.h"

extern "C" int64_t WritePackedPlaintext(uint64_t, uint64_t*, int64_t, double*);
extern "C" uint64_t ReadPackedPlaintext(uint64_t, int64_t, int64_t, double, uint64_t*, int64_t);

namespace packed_model {
using namespace cxx_sdk_v2;

// The pinned signature defines the order, type, shape and level of every
// plaintext. Store just its double scale and uint64 limbs, in native x86 order.
constexpr char magic[] = "CryptoFace-CKKS-v1";

struct Packing : InitInferenceProcess {
    using InitInferenceProcess::InitInferenceProcess;
    std::filesystem::path destination;
};

inline json signature(const InitInferenceProcess& model) {
    auto entries = read_json(model.project_path / "task_signature.json").at("online");
    json result = json::array();
    for (const auto& entry : entries) {
        if (entry.at("type") != "ct") result.push_back(entry);
    }
    return result;
}

inline size_t count(const json& entry) {
    size_t size = 1;
    for (const auto& dimension : entry.at("size")) {
        const auto extent = dimension.get<size_t>();
        if (!extent || extent > std::numeric_limits<size_t>::max() / size)
            throw std::runtime_error("Invalid plaintext shape");
        size *= extent;
    }
    return size;
}

inline size_t word_count(const json& entry, const CkksParameter& param) {
    const auto level = entry.at("level").get<int>();
    if (level < 0 || level >= 32 || (entry.at("type") == "pt_ringt" && level != 0))
        throw std::runtime_error("Invalid packed plaintext level");
    return size_t(param.get_n()) * (level + 1);
}

inline void save(const InitInferenceProcess& model, const std::vector<CxxVectorArgument>& args,
                 const std::filesystem::path& destination) {
    std::map<std::string, const CxxVectorArgument*> named;
    for (const auto& arg : args) {
        if (!named.emplace(arg.arg_id, &arg).second)
            throw std::runtime_error("Duplicate model argument " + arg.arg_id);
    }
    const std::map<CxxArgumentType, std::string> types{
        {CxxArgumentType::PLAINTEXT_RINGT, "pt_ringt"},
        {CxxArgumentType::PLAINTEXT, "pt"},
        {CxxArgumentType::PLAINTEXT_MUL, "pt_mul"},
    };
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(destination, std::ios::binary | std::ios::trunc);
    out.write(magic, sizeof(magic));
    for (const auto& entry : signature(model)) {
        const auto id = entry.at("id").get<std::string>();
        const auto& arg = *named.at(id);
        if (types.at(arg.type) != entry.at("type") || arg.level != entry.at("level") ||
            arg.flat_handles.size() != count(entry))
            throw std::runtime_error("Packed model signature mismatch for " + id);
        std::vector<uint64_t> words(word_count(entry, *model.ckks_parameters.at("param0")));
        for (auto* handle : arg.flat_handles) {
            double scale;
            if (!WritePackedPlaintext(handle->get(), words.data(), words.size(), &scale))
                throw std::runtime_error("Cannot export " + id);
            out.write(reinterpret_cast<const char*>(&scale), sizeof(scale));
            out.write(reinterpret_cast<const char*>(words.data()), words.size() * sizeof(uint64_t));
        }
        named.erase(id);
    }
    if (!named.empty()) throw std::runtime_error("Unbound plaintext argument");
    out.close();
}

struct Loaded : InitInferenceProcess {
    using InitInferenceProcess::InitInferenceProcess;
    using Group = std::variant<std::vector<CkksPlaintextRingt>, std::vector<CkksPlaintext>,
                               std::vector<CkksPlaintextMul>>;
    std::vector<Group> groups;
    std::vector<CxxVectorArgument> arguments;

    template<class Plaintext>
    void load_group(std::ifstream& input, const json& entry, int kind) {
        auto& param = *ckks_parameters.at("param0");
        std::vector<uint64_t> words(word_count(entry, param));
        auto& values = std::get<std::vector<Plaintext>>(groups.emplace_back(std::vector<Plaintext>{}));
        const auto size = count(entry);
        values.reserve(size);
        for (size_t i = 0; i < size; ++i) {
            double scale;
            input.read(reinterpret_cast<char*>(&scale), sizeof(scale));
            input.read(reinterpret_cast<char*>(words.data()), words.size() * sizeof(uint64_t));
            auto handle = ReadPackedPlaintext(param.get(), kind, entry.at("level").get<int>(),
                                              scale, words.data(), words.size());
            if (!handle) throw std::runtime_error("Invalid packed plaintext");
            values.emplace_back(std::move(handle));
        }
        arguments.emplace_back(entry.at("id").get<std::string>(), &values);
    }

    void load_model_prepare() override {
        std::ifstream input;
        input.exceptions(std::ios::failbit | std::ios::badbit);
        input.open(project_path / "packed.bin", std::ios::binary);
        char header[sizeof(magic)];
        input.read(header, sizeof(header));
        if (std::memcmp(header, magic, sizeof(magic)) != 0)
            throw std::runtime_error("Invalid packed model header");
        const auto entries = signature(*this);
        groups.reserve(entries.size());
        for (const auto& entry : entries) {
            const auto& type = entry.at("type");
            if (type == "pt_ringt") load_group<CkksPlaintextRingt>(input, entry, 1);
            else if (type == "pt") load_group<CkksPlaintext>(input, entry, 2);
            else if (type == "pt_mul") load_group<CkksPlaintextMul>(input, entry, 3);
            else throw std::runtime_error("Unknown packed plaintext type");
        }
        if (input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Trailing data in packed model");
    }
};
}  // namespace packed_model
